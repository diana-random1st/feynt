import CoreGraphics
import XCTest
@testable import FeyntComputerCore

@MainActor
final class MockSession: ClaudeSessioning {
    var eventHandler: ((ClaudeEvent) -> Void)?
    var terminationHandler: ((String?) -> Void)?
    var isRunning = false
    var startError: Error?
    private(set) var sent: [(text: String, image: Data?)] = []
    private(set) var interrupts = 0
    private(set) var restarts = 0
    private(set) var starts = 0

    var sentTexts: [String] { sent.map(\.text) }

    func start() throws {
        if let startError { throw startError }
        if !isRunning { starts += 1 }
        isRunning = true
    }

    func send(text: String, imageJPEG: Data?, priority: MessagePriority?) throws {
        try start()
        sent.append((text, imageJPEG))
    }

    func interrupt() { interrupts += 1 }

    func restart(config: ClaudeLaunchConfig?) throws {
        if let startError { throw startError }
        restarts += 1
        isRunning = true
    }

    func shutdown() { isRunning = false }

    func push(_ events: ClaudeEvent...) {
        for event in events { eventHandler?(event) }
    }

    /// A complete streamed reply: message_start, one delta per chunk, message_stop, assistant copy, result.
    func reply(_ chunks: String..., result: TurnResult = .ok) {
        push(.messageStart)
        for chunk in chunks { push(.textDelta(chunk)) }
        push(.messageStop, .assistant(text: chunks.joined(), synthetic: false), .result(result))
    }
}

extension TurnResult {
    static let ok = TurnResult(isError: false, subtype: "success", text: "", durationMs: 10)
    static let interrupted = TurnResult(isError: true, subtype: "error_during_execution", terminalReason: "interrupted")
}

@MainActor
final class MockPerception: Perceiving {
    var elementCount = 20
    var menuItems = 0
    /// Labels by element id (default "Button N").
    var labels: [Int: String] = [:]
    /// Ids of elements shown as disabled.
    var disabled: Set<Int> = []
    var accessibilityAvailable = true
    var screenRecordingAvailable = true
    /// The front app every observation reports.
    var appName = "TestApp"
    var pid: Int32 = 0
    /// When set, every observation has this window title (so a screen can look unchanged).
    var fixedWindowTitle: String?
    /// When set, the window title of the nth observation (1-based), e.g. to change the screen on a later look.
    var windowTitleForCall: ((Int) -> String)?
    /// `includeScreenshot` of every call.
    private(set) var calls: [Bool] = []
    /// When true, `observe(screenshotIf:)` is one pass that decides on the screenshot after reading, as the
    /// real perception layer does (its call is recorded as whether it took one). Otherwise the protocol's
    /// default (a second observation with a screenshot) runs.
    var singlePassScreenshotIf = false
    /// Calls whose task had been cancelled by the time they returned.
    private(set) var cancelledCalls = 0
    /// When true, the next observe() suspends until `release()`.
    var holdNext = false
    private var held: CheckedContinuation<Void, Never>?

    var isHolding: Bool { held != nil }

    func observe(includeScreenshot: Bool) async -> ScreenObservation {
        calls.append(includeScreenshot)
        let n = calls.count
        if holdNext {
            holdNext = false
            await withCheckedContinuation { held = $0 }
        }
        if Task.isCancelled { cancelledCalls += 1 }
        var menu: [UIElementInfo] = []
        for index in 0..<menuItems {
            let frame = CGRect(x: CGFloat(10 * index), y: 0, width: 10, height: 10)
            menu.append(UIElementInfo(id: 100 + index, role: "AXMenuBarItem", label: "Menu\(index)", frame: frame, isMenuBarItem: true))
        }
        var rest: [UIElementInfo] = []
        for index in 0..<elementCount {
            let id: Int = index + 1
            let label: String = labels[id] ?? "Button \(id)"
            let frame = CGRect(x: 20, y: CGFloat(30 * index), width: 40, height: 20)
            let enabled: Bool = !disabled.contains(id)
            rest.append(UIElementInfo(id: id, role: "AXButton", label: label, frame: frame, enabled: enabled))
        }
        let title: String = windowTitleForCall?(n) ?? fixedWindowTitle ?? "Window \(n)"
        return ScreenObservation(appName: appName, pid: pid, windowTitle: title, canvas: .unknown,
                                 elements: menu + rest,
                                 screenshotJPEG: includeScreenshot && screenRecordingAvailable ? Data([0xFF, 0xD8, 0xFF]) : nil,
                                 accessibilityAvailable: accessibilityAvailable,
                                 screenRecordingAvailable: screenRecordingAvailable)
    }

    func observe(screenshotIf needsScreenshot: @escaping @Sendable (ScreenObservation) -> Bool) async -> ScreenObservation {
        guard singlePassScreenshotIf else {
            let first = await observe(includeScreenshot: false)
            guard first.screenRecordingAvailable, needsScreenshot(first) else { return first }
            return await observe(includeScreenshot: true)
        }
        var observation = await observe(includeScreenshot: false)
        if screenRecordingAvailable, needsScreenshot(observation) {
            calls[calls.count - 1] = true
            observation.screenshotJPEG = Data([0xFF, 0xD8, 0xFF])
        }
        return observation
    }

    func release() {
        held?.resume()
        held = nil
    }
}

@MainActor
final class MockExecutor: ActionExecuting {
    weak var delegate: ActionExecutorDelegate?
    var isPaused = false
    /// Every action ever enqueued, in order.
    private(set) var enqueued: [Action] = []
    /// Actions actually performed during drain().
    private(set) var performed: [Action] = []
    private(set) var cancelCount = 0
    private var queue: [Action] = []
    var pendingFeedback: [String] = []
    /// What the executor reports as the app its last `open` brought forward.
    var openedAppPID: Int32?
    /// The next action that touches the UI fails with this message, and the rest of the batch is
    /// dropped as the real executor does (`BatchDrop`).
    var failNext: String?
    private var batchDrop = BatchDrop()

    func enqueue(_ action: Action) {
        enqueued.append(action)
        if batchDrop.isDropping {
            batchDrop.drop(action)
            return
        }
        queue.append(action)
    }

    /// Runs the queue immediately (confirm asks the delegate; say reports to it).
    func drain() async {
        while !queue.isEmpty {
            let action = queue.removeFirst()
            delegate?.executorWillPerform(action, description: action.shortDescription)
            switch action {
            case let .confirm(message):
                let approved = await delegate?.executorNeedsConfirmation(message) ?? false
                guard approved else {
                    queue.removeAll()
                    return
                }
            case let .say(text):
                delegate?.executorDidSay(text)
            default:
                if action.touchesUI, let message = failNext {
                    failNext = nil
                    pendingFeedback.append(message)
                    batchDrop.start(.failed(action.shortDescription), dropping: queue)
                    queue.removeAll()
                    delegate?.executorDidFail(action, error: message)
                    continue
                }
            }
            performed.append(action)
        }
    }

    func cancelAll() {
        cancelCount += 1
        queue.removeAll()
        batchDrop = BatchDrop()
    }

    func takeFeedback() -> [String] {
        if let note = batchDrop.takeNote() { pendingFeedback.append(note) }
        defer { pendingFeedback.removeAll() }
        return pendingFeedback
    }
}

@MainActor
final class MockUI: AgentUI {
    private(set) var phases: [AgentPhase] = []
    private(set) var activities: [String?] = []
    private(set) var said: [String] = []
    private(set) var errors: [String] = []
    private(set) var metrics: [TurnMetrics] = []
    private(set) var tasks: [String] = []
    private(set) var questions: [String] = []
    var confirmAnswer = true

    func agentPhaseChanged(_ phase: AgentPhase) { phases.append(phase) }
    func agentActivity(_ text: String?) { activities.append(text) }
    func agentSaid(_ text: String) { said.append(text) }
    func agentError(_ text: String) { errors.append(text) }
    func agentConfirm(_ question: String) async -> Bool {
        questions.append(question)
        return confirmAnswer
    }
    func agentMetrics(_ metrics: TurnMetrics) { self.metrics.append(metrics) }
    func agentTaskStarted(_ instruction: String) { tasks.append(instruction) }
}

/// Polls `condition` while letting main-actor tasks and main-queue blocks run.
@MainActor
func waitUntil(timeout: TimeInterval = 3, _ message: @autoclosure () -> String = "condition",
               file: StaticString = #filePath, line: UInt = #line, _ condition: () -> Bool) async {
    let deadline = Date().addingTimeInterval(timeout)
    while !condition() {
        if Date() > deadline {
            XCTFail("Timed out waiting for \(message())", file: file, line: line)
            return
        }
        try? await Task.sleep(for: .milliseconds(2))
    }
}

/// Lets queued main-actor work run (to check that something did *not* happen).
@MainActor
func settle(_ milliseconds: Int = 30) async {
    try? await Task.sleep(for: .milliseconds(milliseconds))
}
