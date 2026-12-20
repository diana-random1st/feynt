import AppKit
import SwiftUI
import FeyntComputerCore

// Shared pieces for Freefall's windows: editing shortcuts, permission polling, Claude Code
// status, and small reusable SwiftUI views. Everything here is prefixed `UI` to stay clear
// of other components in the module.

extension Color {
    /// Freefall's accent, for the few places it is used.
    static let uiAccent = Color(nsColor: Brand.accent)
}

extension NSAppearance {
    /// Whether this appearance is a dark one (for colors that differ between light and dark).
    var uiIsDark: Bool { bestMatch(from: [.darkAqua, .aqua]) == .darkAqua }
}

// MARK: - Editing shortcuts

/// Cut/copy/paste/select-all/undo for windows of an accessory app, which may have no Edit
/// menu to supply those key equivalents.
@MainActor
enum UIEditingShortcuts {
    static func perform(_ event: NSEvent) -> Bool {
        guard event.type == .keyDown, let key = event.charactersIgnoringModifiers?.lowercased() else { return false }
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask).subtracting([.capsLock, .numericPad, .function])
        let action: Selector?
        if flags == .command {
            switch key {
            case "x": action = #selector(NSText.cut(_:))
            case "c": action = #selector(NSText.copy(_:))
            case "v": action = #selector(NSText.paste(_:))
            case "a": action = #selector(NSText.selectAll(_:))
            case "z": action = Selector(("undo:"))
            default: action = nil
            }
        } else if flags == [.command, .shift], key == "z" {
            action = Selector(("redo:"))
        } else {
            action = nil
        }
        guard let action else { return false }
        return NSApp.sendAction(action, to: nil, from: nil)
    }
}

// MARK: - Freefall's own input

/// Recognizes keyboard and mouse events Freefall posted itself (stamped with
/// `SyntheticInput.eventTag`). Freefall's windows drop them: the agent must never type into,
/// submit, approve or click its own panel or settings, whichever window is key or under the pointer.
@MainActor
enum UISyntheticInputFilter {
    static func isSynthetic(_ event: NSEvent) -> Bool {
        switch event.type {
        case .keyDown, .keyUp, .flagsChanged,
             .leftMouseDown, .leftMouseUp, .leftMouseDragged,
             .rightMouseDown, .rightMouseUp, .rightMouseDragged,
             .otherMouseDown, .otherMouseUp, .otherMouseDragged, .scrollWheel:
            return event.cgEvent?.getIntegerValueField(.eventSourceUserData) == SyntheticInput.eventTag
        default:
            return false
        }
    }
}

// MARK: - Agent pointer

/// The overlay announces every point the agent's pointer heads for (the executor moves the cursor
/// badge there before it clicks, drags or scrolls), so the command panel can let those clicks
/// through to the app below it. Posted synchronously on the main thread.
enum UIAgentPointer {
    static let willMoveNotification = Notification.Name("app.freefall.ui.agentPointerWillMove")

    static func postWillMove(to point: CGPoint, duration: TimeInterval) {
        NotificationCenter.default.post(name: willMoveNotification, object: nil, userInfo: [
            "point": NSValue(point: point),
            "duration": duration,
        ])
    }

    /// The target (Quartz global) and glide duration of a `willMoveNotification`.
    static func move(from notification: Notification) -> (point: CGPoint, duration: TimeInterval)? {
        guard let value = notification.userInfo?["point"] as? NSValue else { return nil }
        return (value.pointValue, notification.userInfo?["duration"] as? TimeInterval ?? 0)
    }
}

// MARK: - Activation

/// Hands activation back to the app the user was working in. Settings, onboarding and a normal
/// launch can leave Freefall active; while it is, every keystroke (the agent's included) goes to
/// Freefall instead of the app the agent operates (the same app perception targets).
@MainActor
enum UIActivation {
    private static let ownPID = ProcessInfo.processInfo.processIdentifier
    private static var lastExternalApp: NSRunningApplication?
    private static var observer: NSObjectProtocol?

    /// Starts remembering the most recently activated app that isn't Freefall. Idempotent.
    static func startTracking() {
        guard observer == nil else { return }
        observer = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didActivateApplicationNotification, object: nil, queue: .main
        ) { note in
            let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication
            MainActor.assumeIsolated { UIActivation.remember(app) }
        }
        remember(NSWorkspace.shared.frontmostApplication)
    }

    private static func remember(_ app: NSRunningApplication?) {
        guard let app, app.processIdentifier != ownPID else { return }
        lastExternalApp = app
    }

    /// If Freefall is the active app, activates the last other app (Finder if none is known).
    static func yieldToPreviousApp() {
        guard NSApp.isActive else { return }
        let previous = lastExternalApp.flatMap { $0.isTerminated ? nil : $0 }
            ?? NSWorkspace.shared.runningApplications.first { $0.bundleIdentifier == "com.apple.finder" }
        guard let previous else {
            NSApp.deactivate()
            return
        }
        NSApp.yieldActivation(to: previous)
        previous.activate()
    }
}

extension NSWindow {
    /// Debug (`--panel-snapshot`): renders the content view to a PNG and describes its size.
    func uiDebugSnapshot(to url: URL) -> String {
        guard let view = contentView,
              let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { return "no content view" }
        view.layoutSubtreeIfNeeded()
        view.cacheDisplay(in: view.bounds, to: rep)
        // The content may be transparent (the window draws its background): put it on that background,
        // or light text on a transparent PNG is invisible.
        var background = NSColor.windowBackgroundColor
        effectiveAppearance.performAsCurrentDrawingAppearance {
            // Resolve the dynamic color for this window's light/dark appearance.
            background = (backgroundColor ?? .windowBackgroundColor).usingColorSpace(.sRGB) ?? .gray
        }
        let image = NSImage(size: view.bounds.size)
        image.lockFocus()
        background.setFill()
        NSRect(origin: .zero, size: view.bounds.size).fill()
        rep.draw(in: NSRect(origin: .zero, size: view.bounds.size), from: .zero, operation: .sourceOver,
                 fraction: 1, respectFlipped: false, hints: nil)
        image.unlockFocus()
        guard let tiff = image.tiffRepresentation, let flattened = NSBitmapImageRep(data: tiff),
              let png = flattened.representation(using: .png, properties: [:]), (try? png.write(to: url)) != nil else {
            return "could not write \(url.path)"
        }
        return "window \(frame) view \(view.bounds)"
    }
}

/// A standard titled window that supports editing shortcuts and ⌘W without an app menu.
final class UIEditableWindow: NSWindow {
    override func sendEvent(_ event: NSEvent) {
        if UISyntheticInputFilter.isSynthetic(event) { return }
        super.sendEvent(event)
    }

    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        if UISyntheticInputFilter.isSynthetic(event) { return true }
        if super.performKeyEquivalent(with: event) { return true }
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask).subtracting([.capsLock, .numericPad, .function])
        if flags == .command, event.charactersIgnoringModifiers?.lowercased() == "w", styleMask.contains(.closable) {
            performClose(nil)
            return true
        }
        return UIEditingShortcuts.perform(event)
    }
}

// MARK: - Permissions

/// Polls TCC permission states once a second while active (TCC posts no change notifications).
@MainActor
final class UIPermissionMonitor: ObservableObject {
    @Published private(set) var states: [PermissionKind: PermissionState] = [:]
    @Published private(set) var requesting: Set<PermissionKind> = []

    private let permissions: PermissionsProviding
    private var pollTask: Task<Void, Never>?

    init(permissions: PermissionsProviding) {
        self.permissions = permissions
        refresh()
    }

    func state(_ kind: PermissionKind) -> PermissionState { states[kind] ?? .notDetermined }

    func refresh() {
        var next: [PermissionKind: PermissionState] = [:]
        for kind in PermissionKind.allCases { next[kind] = permissions.state(kind) }
        if next != states { states = next }
    }

    /// Starts or stops the 1 s polling loop (call with the owning window's visibility).
    func setActive(_ active: Bool) {
        if active {
            refresh()
            guard pollTask == nil else { return }
            pollTask = Task { @MainActor [weak self] in
                while !Task.isCancelled {
                    do { try await Task.sleep(for: .seconds(1)) } catch { return }
                    self?.refresh()
                }
            }
        } else {
            pollTask?.cancel()
            pollTask = nil
        }
    }

    func request(_ kind: PermissionKind) {
        guard !requesting.contains(kind) else { return }
        requesting.insert(kind)
        Task { @MainActor [weak self] in
            guard let self else { return }
            _ = await self.permissions.request(kind)
            self.requesting.remove(kind)
            self.refresh()
        }
    }

    /// Requests several permissions one after another (e.g. microphone, then speech).
    func requestInOrder(_ kinds: [PermissionKind]) {
        let pending = kinds.filter { state($0) != .granted && !requesting.contains($0) }
        guard !pending.isEmpty else { return }
        requesting.formUnion(pending)
        Task { @MainActor [weak self] in
            for kind in pending {
                guard let self else { return }
                _ = await self.permissions.request(kind)
                self.requesting.remove(kind)
                self.refresh()
            }
        }
    }

    func openSystemSettings(_ kind: PermissionKind) {
        permissions.openSystemSettings(kind)
    }
}

// MARK: - Claude Code status

/// Fetches `ClaudeStatus` on demand; a newer check supersedes one in flight.
@MainActor
final class UIClaudeStatusModel: ObservableObject {
    @Published private(set) var status: ClaudeStatus?
    @Published private(set) var isChecking = false

    private let fetch: () async -> ClaudeStatus
    private var task: Task<Void, Never>?

    init(fetch: @escaping () async -> ClaudeStatus) {
        self.fetch = fetch
    }

    var isReady: Bool { status.map { $0.isInstalled && $0.loggedIn } ?? false }

    func recheck() {
        task?.cancel()
        isChecking = true
        task = Task { @MainActor [weak self] in
            guard let fetch = self?.fetch else { return }
            let result = await fetch()
            guard let self, !Task.isCancelled else { return }
            self.status = result
            self.isChecking = false
        }
    }
}

// MARK: - Views

/// A short shell command in monospace with a copy button.
struct UICommandSnippet: View {
    let command: String
    @State private var copied = false
    @State private var resetTask: Task<Void, Never>?

    var body: some View {
        HStack(spacing: 6) {
            Text(command)
                .font(.system(size: 12, design: .monospaced))
                .textSelection(.enabled)
                .lineLimit(1)
            Button {
                let pasteboard = NSPasteboard.general
                pasteboard.clearContents()
                pasteboard.setString(command, forType: .string)
                copied = true
                resetTask?.cancel()
                resetTask = Task { @MainActor in
                    do { try await Task.sleep(for: .seconds(1.5)) } catch { return }
                    copied = false
                }
            } label: {
                Image(systemName: copied ? "checkmark" : "doc.on.doc")
                    .font(.system(size: 11, weight: .medium))
                    .frame(width: 14, height: 14)
            }
            .buttonStyle(.borderless)
            .help(copied ? "Copied" : "Copy command")
            .accessibilityLabel(copied ? "Copied" : "Copy \(command)")
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(RoundedRectangle(cornerRadius: 6, style: .continuous).fill(Color.primary.opacity(0.07)))
    }
}

/// A permission's state with Grant / Open System Settings actions.
struct UIPermissionRow: View {
    let title: String
    let detail: String
    let state: PermissionState
    let isRequesting: Bool
    let onGrant: () -> Void
    let onOpenSettings: () -> Void

    var body: some View {
        HStack(alignment: .center, spacing: 10) {
            UIStateIcon(state: state)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 13, weight: .medium))
                Text(detail).font(.system(size: 11.5)).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 8)
            if state == .granted {
                Text("Granted").font(.system(size: 12)).foregroundStyle(.secondary)
            } else {
                HStack(spacing: 6) {
                    Button("Open System Settings", action: onOpenSettings)
                        .buttonStyle(.link)
                        .font(.system(size: 11.5))
                    Button(action: onGrant) {
                        if isRequesting {
                            ProgressView().controlSize(.small)
                        } else {
                            Text("Grant")
                        }
                    }
                    .disabled(isRequesting)
                }
            }
        }
    }
}

/// Granted (green check), denied (red), or pending (hollow circle).
struct UIStateIcon: View {
    let state: PermissionState

    var body: some View {
        Group {
            switch state {
            case .granted:
                Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
            case .denied:
                Image(systemName: "xmark.circle.fill").foregroundStyle(.red)
            case .notDetermined:
                Image(systemName: "circle").foregroundStyle(.secondary)
            }
        }
        .font(.system(size: 15))
        .frame(width: 18)
        .accessibilityLabel(state == .granted ? "Granted" : state == .denied ? "Not granted" : "Not set up")
    }
}

extension PermissionState {
    /// The combined state of several permissions (granted only when all are).
    static func uiCombined(_ states: [PermissionState]) -> PermissionState {
        if states.allSatisfy({ $0 == .granted }) { return .granted }
        if states.contains(.denied) { return .denied }
        return .notDetermined
    }
}
