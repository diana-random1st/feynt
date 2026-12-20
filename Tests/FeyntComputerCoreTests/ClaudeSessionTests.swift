import XCTest
@testable import FeyntComputerCore

/// Runs `ClaudeSession` against `Fixtures/fake-claude.py`, a scripted stand-in for the CLI.
@MainActor
final class ClaudeSessionTests: XCTestCase {

    private static let fakeCLI = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .appendingPathComponent("Fixtures/fake-claude.py").path

    private var session: ClaudeSession!
    private var events: [ClaudeEvent] = []
    private var terminations: [String?] = []
    private var config: ClaudeLaunchConfig?

    override func setUp() async throws {
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: Self.fakeCLI)
        config = makeConfig()
        events = []
        terminations = []
    }

    override func tearDown() async throws {
        session?.shutdown()
        session = nil
    }

    private func makeConfig(model: String = "fake-model") -> ClaudeLaunchConfig {
        ClaudeLaunchConfig(executablePath: Self.fakeCLI, model: model, effort: "low",
                           systemPrompt: SystemPrompt.build(), workingDirectory: NSTemporaryDirectory())
    }

    private func makeSession(prewarm: Bool) -> ClaudeSession {
        let session = ClaudeSession(configProvider: { [unowned self] in self.config }, prewarmStandby: prewarm,
                                    standbyDelayAfterInit: .milliseconds(30),
                                    standbyDelayAfterPromotion: .milliseconds(30))
        session.eventHandler = { [unowned self] in self.events.append($0) }
        session.terminationHandler = { [unowned self] in self.terminations.append($0) }
        self.session = session
        return session
    }

    private var results: [TurnResult] {
        events.compactMap { if case let .result(r) = $0 { return r } else { return nil } }
    }

    private func deltas(after index: Int = 0) -> String {
        events.dropFirst(index).compactMap { if case let .textDelta(t) = $0 { return t } else { return nil } }.joined()
    }

    private func isAlive(_ pid: Int32) -> Bool { kill(pid, 0) == 0 }

    // MARK: Tests

    func testSpawnAndOrderedStreaming() async throws {
        let session = makeSession(prewarm: false)
        XCTAssertFalse(session.isRunning)
        try session.send(text: "hello world", imageJPEG: nil, priority: nil)
        XCTAssertTrue(session.isRunning)
        await waitUntil("result") { results.count == 1 }

        XCTAssertEqual(deltas(), "say \"hello\"\ndone")
        guard case let .initialized(sessionID, model)? = events.first else { return XCTFail("init first") }
        XCTAssertEqual(model, "fake-model")
        XCTAssertEqual(sessionID, "fake-\(try XCTUnwrap(session.activePID))")
        func index(_ match: (ClaudeEvent) -> Bool) -> Int { events.firstIndex(where: match) ?? -1 }
        let start = index { $0 == .messageStart }
        let firstDelta = index { if case .textDelta = $0 { return true } else { return false } }
        let stop = index { $0 == .messageStop }
        let assistant = index { if case .assistant = $0 { return true } else { return false } }
        let result = index { if case .result = $0 { return true } else { return false } }
        XCTAssertTrue(0 < start && start < firstDelta && firstDelta < assistant && assistant < stop && stop < result,
                      "events arrive in order: \(events)")
        XCTAssertEqual(results.first?.isError, false)
        XCTAssertNil(session.standbyPID, "no standby without prewarming")
        XCTAssertTrue(terminations.isEmpty)
    }

    func testMessagesStayInOrderAndImagesAndHugeLinesWork() async throws {
        let session = makeSession(prewarm: false)
        let image = Data((0..<300_000).map { UInt8($0 & 0xFF) })
        try session.send(text: "BIG first", imageJPEG: image, priority: nil)
        try session.send(text: "second", imageJPEG: nil, priority: nil)
        await waitUntil("two results") { results.count == 2 }
        XCTAssertTrue(events.contains(.other(type: "big_payload")), "a 3 MB line is decoded")
        XCTAssertEqual(deltas(), "say \"BIG +image\"\ndonesay \"second\"\ndone")
    }

    func testInterrupt() async throws {
        let session = makeSession(prewarm: false)
        try session.send(text: "SLOW please", imageJPEG: nil, priority: nil)
        await waitUntil("first delta") { !deltas().isEmpty }
        session.interrupt()
        await waitUntil("interrupted result") { results.count == 1 }
        XCTAssertEqual(results.first?.terminalReason, "interrupted")
        XCTAssertEqual(results.first?.subtype, "error_during_execution")
        XCTAssertTrue(events.contains { if case .controlResponse(_, true, _) = $0 { return true } else { return false } })
        XCTAssertFalse(deltas().contains("step 39"), "the turn stopped early")
        XCTAssertTrue(session.isRunning)
    }

    func testControlRequestsAreDeclinedAutomaticallyAndForwarded() async throws {
        let session = makeSession(prewarm: false)
        try session.send(text: "CONTROL", imageJPEG: nil, priority: nil)
        await waitUntil("result") { results.count == 1 }
        XCTAssertTrue(events.contains(.controlRequest(requestID: "req-1", subtype: "can_use_tool")))
        XCTAssertEqual(deltas(), "say \"got error\"\ndone")
    }

    func testRestartPromotesTheWarmStandby() async throws {
        let session = makeSession(prewarm: true)
        try session.start()
        await waitUntil("standby ready") { session.standbyIsInitialized }
        let firstPID = try XCTUnwrap(session.activePID)
        let standbyPID = try XCTUnwrap(session.standbyPID)
        XCTAssertNotEqual(firstPID, standbyPID)
        XCTAssertEqual(events.filter { if case .initialized = $0 { return true } else { return false } }.count, 1,
                       "the standby's events are not forwarded")

        let mark = events.count
        try session.restart(config: nil)
        XCTAssertEqual(session.activePID, standbyPID, "promoted instantly")
        await waitUntil("re-emitted init") { events.count > mark }
        XCTAssertEqual(events[mark], .initialized(sessionID: "fake-\(standbyPID)", model: "fake-model"))
        await waitUntil("old process gone") { !isAlive(firstPID) }

        try session.send(text: "promoted", imageJPEG: nil, priority: nil)
        await waitUntil("result") { results.count == 1 }
        XCTAssertEqual(deltas(after: mark), "say \"promoted\"\ndone")

        await waitUntil("next standby") { session.standbyPID != nil && session.standbyPID != standbyPID }
        XCTAssertTrue(terminations.isEmpty, "intentional restarts are not reported")
    }

    func testRestartWithDifferentConfigLaunchesFresh() async throws {
        let session = makeSession(prewarm: true)
        try session.start()
        await waitUntil("standby ready") { session.standbyIsInitialized }
        let standbyPID = try XCTUnwrap(session.standbyPID)
        config = makeConfig(model: "other-model")
        try session.restart(config: nil)
        XCTAssertNotEqual(session.activePID, standbyPID)
        await waitUntil("stale standby gone") { !isAlive(standbyPID) }
        await waitUntil("new init") { events.contains(.initialized(sessionID: "fake-\(session.activePID ?? 0)", model: "other-model")) }
        XCTAssertTrue(terminations.isEmpty)
    }

    func testShutdownTerminatesEverything() async throws {
        let session = makeSession(prewarm: true)
        try session.start()
        await waitUntil("standby ready") { session.standbyIsInitialized }
        let pids = [try XCTUnwrap(session.activePID), try XCTUnwrap(session.standbyPID)]
        session.shutdown()
        XCTAssertFalse(session.isRunning)
        XCTAssertNil(session.standbyPID)
        await waitUntil("processes exit") { pids.allSatisfy { !isAlive($0) } }
        await settle(50)
        XCTAssertTrue(terminations.isEmpty, "shutdown is not reported as a crash")
    }

    func testUnexpectedExitReportsStderrAndRelaunches() async throws {
        let session = makeSession(prewarm: false)
        try session.send(text: "CRASH now", imageJPEG: nil, priority: nil)
        await waitUntil("termination") { terminations.count == 1 }
        XCTAssertTrue(terminations[0]?.contains("fake crash: something went wrong") == true)
        XCTAssertFalse(session.isRunning)

        try session.send(text: "again", imageJPEG: nil, priority: nil)
        await waitUntil("result after relaunch") { results.count == 1 }
        XCTAssertEqual(results.first?.isError, false)
    }

    func testMissingCLI() {
        config = nil
        let session = makeSession(prewarm: false)
        XCTAssertThrowsError(try session.send(text: "hi", imageJPEG: nil, priority: nil)) { error in
            XCTAssertEqual(error as? ClaudeSessionError, .cliNotFound)
        }
        XCTAssertThrowsError(try session.restart(config: nil))
        var bad = makeConfig()
        bad.executablePath = "/nonexistent/claude"
        XCTAssertThrowsError(try session.restart(config: bad)) { error in
            guard case .launchFailed? = error as? ClaudeSessionError else { return XCTFail("\(error)") }
        }
        XCTAssertFalse(session.isRunning)
        session.interrupt() // No-op when nothing runs.
    }
}
