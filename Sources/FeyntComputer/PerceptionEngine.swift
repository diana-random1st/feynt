import AppKit
import ApplicationServices
import FeyntComputerCore

/// Builds `<screen>` observations of the app the user is working in — an Accessibility element
/// list with ids `#1…N`, optionally a JPEG of its display, plus cursor and app context — and
/// resolves those ids for the action executor.
///
/// All AX IPC runs on a dedicated background queue; screenshots come from a warm
/// ScreenCaptureKit stream (or a one-shot capture) and are encoded off the main thread.
/// Never prompts for permissions: missing permissions just degrade the observation.
@MainActor
final class PerceptionEngine: Perceiving, ElementResolving {
    private(set) var currentCanvas: Canvas = .unknown
    private(set) var lastObservation: ScreenObservation?

    /// Element budget for the whole observation, measured from the start of `observe`.
    private static let traversalBudgetNanos: UInt64 = 180_000_000
    /// Upper bound for a single AX request, so a hung app can't stall perception.
    private static let messagingTimeoutSeconds: Float = 0.25

    private let settings: AppSettings
    private let axWorker = PerceptionAXWorker()
    private let capture = PerceptionScreenCapture()
    private let ownPID = ProcessInfo.processInfo.processIdentifier

    /// The most recently activated app that isn't Freefall (the target while Freefall is frontmost).
    private var lastExternalApp: NSRunningApplication?
    private var resolvedElements: [Int: ResolvedElement] = [:]
    private var observers: [(center: NotificationCenter, token: NSObjectProtocol)] = []
    private var isStarted = false
    private var messagingTimeoutConfigured = false
    private var warmUpTask: Task<Void, Never>?
    /// Observations may overlap; only the most recently started one is published.
    private var issuedObservations = 0
    private var publishedObservation = 0

    init(settings: AppSettings) {
        self.settings = settings
    }

    // MARK: - Lifecycle

    func start() {
        guard !isStarted else { return }
        isStarted = true
        configureMessagingTimeout()

        let workspaceCenter = NSWorkspace.shared.notificationCenter
        let activation = workspaceCenter.addObserver(forName: NSWorkspace.didActivateApplicationNotification,
                                                     object: nil, queue: .main) { [weak self] note in
            let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication
            MainActor.assumeIsolated { self?.applicationDidActivate(app) }
        }
        let termination = workspaceCenter.addObserver(forName: NSWorkspace.didTerminateApplicationNotification,
                                                      object: nil, queue: .main) { [weak self] note in
            let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication
            MainActor.assumeIsolated { self?.applicationDidTerminate(app) }
        }
        let screens = NotificationCenter.default.addObserver(forName: NSApplication.didChangeScreenParametersNotification,
                                                             object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.capture.invalidateDisplays() }
        }
        observers = [(workspaceCenter, activation), (workspaceCenter, termination), (NotificationCenter.default, screens)]

        applicationDidActivate(NSWorkspace.shared.frontmostApplication)

        capture.start()
        if CGPreflightScreenCaptureAccess(), settings.screenshotPolicy != .never {
            warmUpTask = Task { [weak self] in await self?.warmUpCapture() }
        }
    }

    /// Applies to every AX request this process makes (set on the system-wide element).
    private func configureMessagingTimeout() {
        guard !messagingTimeoutConfigured else { return }
        messagingTimeoutConfigured = true
        AXUIElementSetMessagingTimeout(AXUIElementCreateSystemWide(), Self.messagingTimeoutSeconds)
    }

    func stop() {
        guard isStarted else { return }
        isStarted = false
        for observer in observers {
            observer.center.removeObserver(observer.token)
        }
        observers.removeAll()
        warmUpTask?.cancel()
        warmUpTask = nil
        capture.stop()
    }

    // MARK: - ElementResolving

    func resolve(elementID: Int) -> ResolvedElement? {
        resolvedElements[elementID]
    }

    // MARK: - Perceiving

    func observe(includeScreenshot: Bool) async -> ScreenObservation {
        await observe(screenshot: includeScreenshot ? .always : .never)
    }

    /// One pass: the tree is read once and a screenshot is captured only if `needsScreenshot` asks for it,
    /// for the display and canvas this pass worked out.
    func observe(screenshotIf needsScreenshot: @escaping @Sendable (ScreenObservation) -> Bool) async -> ScreenObservation {
        await observe(screenshot: .ifNeeded(needsScreenshot))
    }

    private func observe(screenshot: ScreenshotDecision) async -> ScreenObservation {
        let cancel = PerceptionCancelFlag()
        return await withTaskCancellationHandler {
            await buildObservation(screenshot: screenshot, cancel: cancel)
        } onCancel: {
            cancel.cancel()
        }
    }

    /// `ObservationFormatter` text of a fresh observation (for `--dump-screen`).
    func debugDump() async -> String {
        ObservationFormatter.format(await observe(includeScreenshot: false))
    }

    // MARK: - Observation

    private func buildObservation(screenshot decision: ScreenshotDecision, cancel: PerceptionCancelFlag) async -> ScreenObservation {
        let startNanos = DispatchTime.now().uptimeNanoseconds
        issuedObservations += 1
        let sequence = issuedObservations

        let app = targetApplication()
        if let app { yieldActivationIfFreefallIsActive(to: app) }
        let screens = NSScreen.screens
        let screenFrames = screens.map(ScreenGeometry.quartzFrame(of:))
        let cursor = CGEvent(source: nil)?.location ?? ScreenGeometry.quartzPoint(fromCocoa: NSEvent.mouseLocation)
        let accessibilityAvailable = AXIsProcessTrusted()
        let screenRecordingAvailable = CGPreflightScreenCaptureAccess()

        var appState: PerceptionAXAppState?
        if accessibilityAvailable, let app {
            configureMessagingTimeout()
            appState = await axWorker.readApp(pid: app.processIdentifier, bundleID: app.bundleIdentifier)
        }

        let display = displayTarget(windowFrame: appState?.windowFrame, cursor: cursor, screens: screens, frames: screenFrames)
        let canvas = Canvas.fitting(display: display.frame, maxWidth: settings.screenshotWidth)

        let appName = app.flatMap { $0.localizedName ?? $0.bundleIdentifier } ?? "Unknown"
        // A screenshot wanted up front is captured and encoded while the element tree is walked. One that
        // depends on the tree is decided after the walk (below), unless the tree is sure to be empty.
        let treeWillBeEmpty = appState.map { !$0.responsive } ?? true
        let captureAlongside = decision.captureAlongsideWalk(
            treeWillBeEmpty: treeWillBeEmpty, recordingAllowed: screenRecordingAvailable,
            emptyScreen: ScreenObservation(appName: appName, bundleID: app?.bundleIdentifier, canvas: canvas,
                                           accessibilityAvailable: accessibilityAvailable,
                                           screenRecordingAvailable: screenRecordingAvailable))
        async let screenshot = screenshotJPEG(wanted: captureAlongside, displayID: display.id, canvas: canvas,
                                              notBefore: startNanos)
        var result = PerceptionAXResult()
        if let appState {
            if appState.responsive {
                result = await axWorker.traverse(appState, display: display.frame, screens: screenFrames,
                                                 deadline: startNanos + Self.traversalBudgetNanos, cancel: cancel)
            } else {
                result.truncated = true
            }
        }
        let jpeg = await screenshot

        var observation = ScreenObservation(
            appName: appName,
            bundleID: app?.bundleIdentifier,
            pid: app?.processIdentifier ?? 0,
            windowTitle: appState?.windowTitle,
            canvas: canvas,
            elements: result.elements.map(\.info),
            cursor: cursor,
            screenshotJPEG: jpeg,
            runningApps: runningAppNames(target: app),
            truncated: result.truncated,
            accessibilityAvailable: accessibilityAvailable,
            screenRecordingAvailable: screenRecordingAvailable,
            captureMilliseconds: 0,
            timestamp: Date()
        )
        if !captureAlongside, decision.captureAfterWalk(observation, cancelled: cancel.isCancelled) {
            // Any frame since this pass started matches the tree; the warm stream usually has one already,
            // so this costs about one encode.
            observation.screenshotJPEG = await screenshotJPEG(wanted: true, displayID: display.id, canvas: canvas,
                                                              notBefore: startNanos)
        }
        observation.captureMilliseconds = Int((DispatchTime.now().uptimeNanoseconds - startNanos) / 1_000_000)

        if sequence > publishedObservation {
            publishedObservation = sequence
            lastObservation = observation
            currentCanvas = canvas
            let pid = app?.processIdentifier ?? 0
            var resolved: [Int: ResolvedElement] = [:]
            resolved.reserveCapacity(result.elements.count)
            for element in result.elements {
                resolved[element.info.id] = ResolvedElement(info: element.info, axElement: element.element, pid: pid)
            }
            resolvedElements = resolved
        }
        return observation
    }

    private func screenshotJPEG(wanted: Bool, displayID: CGDirectDisplayID?, canvas: Canvas, notBefore: UInt64) async -> Data? {
        guard wanted, let displayID else { return nil }
        return await capture.jpeg(displayID: displayID, canvas: canvas, notBefore: notBefore)
    }

    /// The frontmost app unless it is Freefall itself; then the last other app that was active.
    private func targetApplication() -> NSRunningApplication? {
        let workspace = NSWorkspace.shared
        if let front = workspace.frontmostApplication, front.processIdentifier != ownPID, !front.isTerminated {
            return front
        }
        if let last = lastExternalApp, !last.isTerminated {
            return last
        }
        return workspace.runningApplications.first { $0.bundleIdentifier == "com.apple.finder" }
    }

    /// Freefall can stay the active app after onboarding or Settings (`NSApp.activate()`), and then
    /// the observation describes another app (see `targetApplication`) while `key` and `type` would
    /// land in Freefall. Hand activation to the observed app so the keyboard goes where the model
    /// looks. Asynchronous: it settles long before the model's first command can arrive.
    private func yieldActivationIfFreefallIsActive(to app: NSRunningApplication) {
        guard app.processIdentifier != ownPID, !app.isTerminated,
              NSWorkspace.shared.frontmostApplication?.processIdentifier == ownPID else { return }
        if app.isHidden { app.unhide() }
        NSApplication.shared.yieldActivation(to: app)
        app.activate()
    }

    /// The display holding the center of the focused window (else the one it overlaps most),
    /// else the display under the mouse, else the main display.
    private func displayTarget(windowFrame: CGRect?, cursor: CGPoint, screens: [NSScreen],
                               frames: [CGRect]) -> (frame: CGRect, id: CGDirectDisplayID?) {
        guard !frames.isEmpty else { return (Canvas.unknown.displayFrame, nil) }
        var index: Int?
        if let window = windowFrame, window.width > 0, window.height > 0 {
            let center = CGPoint(x: window.midX, y: window.midY)
            index = frames.firstIndex { $0.contains(center) }
            if index == nil {
                var bestArea: CGFloat = 0
                for (candidate, frame) in frames.enumerated() {
                    let overlap = frame.intersection(window)
                    guard !overlap.isNull else { continue }
                    let area = overlap.width * overlap.height
                    if area > bestArea {
                        bestArea = area
                        index = candidate
                    }
                }
            }
        }
        if index == nil {
            index = frames.firstIndex { $0.insetBy(dx: -1, dy: -1).contains(cursor) }
        }
        if index == nil, let main = NSScreen.main {
            index = screens.firstIndex { $0 == main }
        }
        let chosen = index ?? 0
        return (frames[chosen], ScreenGeometry.displayID(of: screens[chosen]))
    }

    /// Regular apps' names (excluding Freefall), the target app first.
    private func runningAppNames(target: NSRunningApplication?) -> [String] {
        var names: [String] = []
        var seen = Set<String>()
        func add(_ app: NSRunningApplication) {
            guard let name = app.localizedName, !name.isEmpty, seen.insert(name).inserted else { return }
            names.append(name)
        }
        if let target, target.processIdentifier != ownPID {
            add(target)
        }
        for app in NSWorkspace.shared.runningApplications
        where app.activationPolicy == .regular && app.processIdentifier != ownPID && !app.isTerminated {
            add(app)
        }
        return names
    }

    // MARK: - Events

    private func applicationDidActivate(_ app: NSRunningApplication?) {
        guard let app, app.processIdentifier != ownPID else { return }
        lastExternalApp = app
        // Switch on Chromium/Electron web accessibility now, so the tree is built by the first observe.
        if AXIsProcessTrusted() {
            axWorker.prepare(pid: app.processIdentifier, bundleID: app.bundleIdentifier)
        }
    }

    private func applicationDidTerminate(_ app: NSRunningApplication?) {
        guard let app else { return }
        axWorker.forget(pid: app.processIdentifier)
        if lastExternalApp?.processIdentifier == app.processIdentifier {
            lastExternalApp = nil
        }
    }

    /// Starts the capture stream for the current target display so the first screenshot is fast.
    private func warmUpCapture() async {
        var windowFrame: CGRect?
        if AXIsProcessTrusted(), let app = targetApplication() {
            windowFrame = await axWorker.readApp(pid: app.processIdentifier, bundleID: app.bundleIdentifier).windowFrame
        }
        guard isStarted, !Task.isCancelled, CGPreflightScreenCaptureAccess() else { return }
        let screens = NSScreen.screens
        let cursor = CGEvent(source: nil)?.location ?? ScreenGeometry.quartzPoint(fromCocoa: NSEvent.mouseLocation)
        let display = displayTarget(windowFrame: windowFrame, cursor: cursor, screens: screens,
                                    frames: screens.map(ScreenGeometry.quartzFrame(of:)))
        guard let displayID = display.id else { return }
        capture.prepare(displayID: displayID,
                        canvas: Canvas.fitting(display: display.frame, maxWidth: settings.screenshotWidth))
    }
}
