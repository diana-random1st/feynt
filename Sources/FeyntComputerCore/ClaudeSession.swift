import Foundation
import os

public enum ClaudeSessionError: Error, LocalizedError, Equatable {
    /// The configuration provider returned nil (the CLI isn't installed or can't be found).
    case cliNotFound
    case launchFailed(String)
    case notRunning

    public var errorDescription: String? {
        switch self {
        case .cliNotFound:
            return "Claude Code CLI not found. Install Claude Code, then run claude auth login in Terminal."
        case let .launchFailed(reason):
            return "Couldn't start Claude Code: \(reason)"
        case .notRunning:
            return "Claude Code isn't running."
        }
    }
}

private let claudeLog = Logger(subsystem: "app.freefall", category: "claude")

/// Writing to a pipe whose reader died must fail with EPIPE instead of killing Freefall.
private let claudeIgnoreSIGPIPE: Void = { signal(SIGPIPE, SIG_IGN) }()

/// The model backend: a long-lived `claude -p --input-format stream-json` process, plus (optionally)
/// a pre-warmed standby process so that starting a new conversation costs no CLI startup time.
///
/// All public API is main-actor only. Stdout is read and decoded on a background thread; events are
/// delivered to `eventHandler` on the main actor, in order. Writes happen on a per-process serial
/// queue, so sending a large screenshot never blocks the main thread.
@MainActor
public final class ClaudeSession: ClaudeSessioning {
    public var eventHandler: ((ClaudeEvent) -> Void)?
    public var terminationHandler: ((String?) -> Void)?

    public var isRunning: Bool { active?.isRunning ?? false }

    private let configProvider: @MainActor () -> ClaudeLaunchConfig?
    private let prewarmStandby: Bool
    private let standbyDelayAfterInit: Duration
    private let standbyDelayAfterPromotion: Duration

    private var active: ClaudeChildProcess?
    private var standby: ClaudeChildProcess?
    private var standbyLaunchTask: Task<Void, Never>?
    private var nextProcessID: UInt64 = 0
    /// Active processes that died and were replaced by `start()` before their exit was delivered.
    private var unreportedExits: Set<UInt64> = []

    /// - Parameters:
    ///   - configProvider: Called whenever a process must be launched; nil means the CLI wasn't found.
    ///   - prewarmStandby: Keep a spare process running so `restart` is instant.
    public convenience init(configProvider: @escaping @MainActor () -> ClaudeLaunchConfig?, prewarmStandby: Bool = true) {
        self.init(configProvider: configProvider, prewarmStandby: prewarmStandby,
                  standbyDelayAfterInit: .seconds(2), standbyDelayAfterPromotion: .milliseconds(1500))
    }

    /// Designated initializer with adjustable standby timing (tests use short delays).
    init(configProvider: @escaping @MainActor () -> ClaudeLaunchConfig?, prewarmStandby: Bool,
         standbyDelayAfterInit: Duration, standbyDelayAfterPromotion: Duration) {
        _ = claudeIgnoreSIGPIPE
        self.configProvider = configProvider
        self.prewarmStandby = prewarmStandby
        self.standbyDelayAfterInit = standbyDelayAfterInit
        self.standbyDelayAfterPromotion = standbyDelayAfterPromotion
    }

    // MARK: ClaudeSessioning

    public func start() throws {
        if let active {
            if active.isRunning { return }
            // It died; its exit notification may still be in flight. Report it when it lands.
            unreportedExits.insert(active.id)
            self.active = nil
        }
        guard let config = configProvider() else { throw ClaudeSessionError.cliNotFound }
        try activate(config: config)
    }

    public func send(text: String, imageJPEG: Data?, priority: MessagePriority?) throws {
        try start()
        guard let active else { throw ClaudeSessionError.notRunning }
        // Base64 + JSON encoding of a screenshot takes milliseconds: do it on the writer queue.
        active.write { ClaudeStreamEncoder.userMessage(text: text, imageJPEG: imageJPEG, priority: priority) }
    }

    public func interrupt() {
        guard let active, active.isRunning else { return }
        let requestID = "freefall-interrupt-\(UUID().uuidString)"
        active.write { ClaudeStreamEncoder.interrupt(requestID: requestID) }
    }

    public func restart(config: ClaudeLaunchConfig?) throws {
        guard let wanted = config ?? configProvider() else { throw ClaudeSessionError.cliNotFound }
        let old = active
        active = nil
        // Retire the old process only after its replacement is up, so the swap is as quick as possible.
        defer { old?.terminate() }
        try activate(config: wanted)
    }

    public func shutdown() {
        standbyLaunchTask?.cancel()
        standbyLaunchTask = nil
        unreportedExits.removeAll()
        let processes = [active, standby]
        active = nil
        standby = nil
        for process in processes { process?.terminate() }
    }

    // MARK: Test hooks

    /// Process id of the active / standby child (nil when there is none).
    var activePID: Int32? { active?.pid }
    var standbyPID: Int32? { standby?.pid }
    /// True once the standby process reported `system/init`.
    var standbyIsInitialized: Bool { standby?.initInfo != nil }

    // MARK: Process management

    /// Makes a process running `config` the active one: promotes a matching standby (instant) or launches anew.
    private func activate(config: ClaudeLaunchConfig) throws {
        standbyLaunchTask?.cancel()
        standbyLaunchTask = nil
        if let spare = standby, spare.isRunning, spare.config == config {
            standby = nil
            active = spare
            claudeLog.info("Promoted standby claude (pid \(spare.pid, privacy: .public))")
            if let info = spare.initInfo {
                // Its init was swallowed while it was a standby. Re-emit asynchronously (not from inside
                // this call) and only if it is still the active process by then.
                let id = spare.id
                DispatchQueue.main.async { [weak self] in
                    MainActor.assumeIsolated {
                        guard let self, self.active?.id == id else { return }
                        self.eventHandler?(.initialized(sessionID: info.sessionID, model: info.model))
                    }
                }
            }
            // Don't let the next spare compete with the first turn of the promoted one.
            scheduleStandby(after: standbyDelayAfterPromotion)
        } else {
            standby?.terminate()
            standby = nil
            active = try launch(config: config)
            // The next standby is scheduled once this process reports `system/init`.
        }
    }

    private func launch(config: ClaudeLaunchConfig) throws -> ClaudeChildProcess {
        nextProcessID += 1
        let id = nextProcessID
        let child = try ClaudeChildProcess.launch(
            id: id, config: config,
            onEvents: { [weak self] events in self?.receive(events, fromProcess: id) },
            onExit: { [weak self] status, stderrTail in
                self?.processExited(id: id, status: status, stderrTail: stderrTail)
            }
        )
        claudeLog.info("Launched claude (pid \(child.pid, privacy: .public), model \(config.model, privacy: .public))")
        return child
    }

    private func scheduleStandby(after delay: Duration) {
        guard prewarmStandby else { return }
        standbyLaunchTask?.cancel()
        standbyLaunchTask = Task { [weak self] in
            try? await Task.sleep(for: delay)
            guard !Task.isCancelled else { return }
            self?.launchStandbyIfNeeded()
        }
    }

    private func launchStandbyIfNeeded() {
        standbyLaunchTask = nil
        guard prewarmStandby, standby == nil, let active, active.isRunning else { return }
        do {
            standby = try launch(config: active.config)
        } catch {
            claudeLog.error("Couldn't launch a standby claude: \(error.localizedDescription, privacy: .public)")
        }
    }

    private func receive(_ events: [ClaudeEvent], fromProcess id: UInt64) {
        for event in events {
            if let active, active.id == id {
                if case let .initialized(sessionID, model) = event {
                    active.initInfo = ClaudeInitInfo(sessionID: sessionID, model: model)
                    if standby == nil, standbyLaunchTask == nil {
                        scheduleStandby(after: standbyDelayAfterInit)
                    }
                }
                // The handler may restart or shut down the session; re-checked for every event.
                eventHandler?(event)
            } else if let standby, standby.id == id {
                // A standby's output is never forwarded; just note that it is ready.
                if case let .initialized(sessionID, model) = event {
                    standby.initInfo = ClaudeInitInfo(sessionID: sessionID, model: model)
                    claudeLog.debug("Standby claude (pid \(standby.pid, privacy: .public)) is ready")
                }
            } else {
                return // A retired process.
            }
        }
    }

    private func processExited(id: UInt64, status: Int32, stderrTail: String?) {
        if let active, active.id == id {
            self.active = nil
            claudeLog.error("claude (pid \(active.pid, privacy: .public)) exited unexpectedly, status \(status, privacy: .public)")
            terminationHandler?(stderrTail)
        } else if unreportedExits.remove(id) != nil {
            claudeLog.error("claude exited unexpectedly, status \(status, privacy: .public)")
            terminationHandler?(stderrTail)
        } else if let standby, standby.id == id {
            self.standby = nil
            claudeLog.error("Standby claude (pid \(standby.pid, privacy: .public)) exited, status \(status, privacy: .public)")
        }
    }
}

// MARK: - Child process

private struct ClaudeInitInfo: Sendable {
    var sessionID: String
    var model: String
}

/// One `claude` child process: its pipes, a stdout reader thread that decodes events, a stderr
/// reader that keeps the last lines, and a serial writer for stdin.
private final class ClaudeChildProcess: @unchecked Sendable {
    let id: UInt64
    let config: ClaudeLaunchConfig
    private let process: Process
    private let stdin: FileHandle
    private let writeQueue: DispatchQueue
    /// Only touched on `writeQueue` (or in `deinit`, when nothing else can).
    private var stdinClosed = false

    /// Set once the process reported `system/init`.
    @MainActor var initInfo: ClaudeInitInfo?

    var isRunning: Bool { process.isRunning }
    var pid: Int32 { process.processIdentifier }

    private init(id: UInt64, config: ClaudeLaunchConfig, process: Process, stdin: FileHandle) {
        self.id = id
        self.config = config
        self.process = process
        self.stdin = stdin
        self.writeQueue = DispatchQueue(label: "app.freefall.claude.stdin.\(id)", qos: .userInteractive)
    }

    deinit {
        // Closing stdin makes the CLI exit by itself (e.g. if the session was released without shutdown()).
        if !stdinClosed { try? stdin.close() }
    }

    static func launch(id: UInt64, config: ClaudeLaunchConfig,
                       onEvents: @escaping @MainActor @Sendable ([ClaudeEvent]) -> Void,
                       onExit: @escaping @MainActor @Sendable (Int32, String?) -> Void) throws -> ClaudeChildProcess {
        guard ClaudeCLI.isExecutableFile(config.executablePath) else {
            throw ClaudeSessionError.launchFailed("\(config.executablePath) is not an executable file")
        }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: config.executablePath)
        process.arguments = config.arguments()
        process.currentDirectoryURL = URL(fileURLWithPath: config.workingDirectory, isDirectory: true)
        process.environment = ClaudeLaunchConfig.sanitizedEnvironment(ProcessInfo.processInfo.environment)
        process.qualityOfService = .userInteractive
        let stdinPipe = Pipe()
        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        process.standardInput = stdinPipe
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe

        let child = ClaudeChildProcess(id: id, config: config, process: process, stdin: stdinPipe.fileHandleForWriting)
        let stdoutDone = DispatchSemaphore(value: 0)
        let stderrDone = DispatchSemaphore(value: 0)
        let stderrTail = ClaudeStderrTail(capacity: 40)

        process.terminationHandler = { finished in
            let status = finished.terminationStatus
            // Report the exit only after the readers delivered everything the process wrote.
            DispatchQueue.global(qos: .utility).async {
                _ = stdoutDone.wait(timeout: .now() + 2)
                _ = stderrDone.wait(timeout: .now() + 0.5)
                let tail = stderrTail.text
                DispatchQueue.main.async { MainActor.assumeIsolated { onExit(status, tail) } }
            }
        }

        do {
            try process.run()
        } catch {
            try? stdinPipe.fileHandleForWriting.close()
            try? stdoutPipe.fileHandleForReading.close()
            try? stderrPipe.fileHandleForReading.close()
            throw ClaudeSessionError.launchFailed(error.localizedDescription)
        }

        child.startStdoutReader(stdoutPipe.fileHandleForReading, onEvents: onEvents, done: stdoutDone)
        Self.startStderrReader(stderrPipe.fileHandleForReading, tail: stderrTail, done: stderrDone, id: id)
        return child
    }

    /// Queues a line for stdin. `makeLine` runs on the writer queue (so heavy encoding stays off the
    /// main thread); lines are written in the order they were queued.
    func write(_ makeLine: @escaping @Sendable () -> String) {
        writeQueue.async { [self] in
            guard !stdinClosed else { return }
            do {
                try stdin.write(contentsOf: Data(makeLine().utf8))
            } catch {
                // The process is gone or going; its exit is reported separately.
                claudeLog.error("Writing to claude (pid \(self.pid, privacy: .public)) failed: \(error.localizedDescription, privacy: .public)")
                closeStdin()
            }
        }
    }

    /// Ends the process: stdin EOF (after queued writes), SIGTERM now, SIGKILL after 1 s if still alive.
    func terminate() {
        writeQueue.async { [self] in closeStdin() }
        guard process.isRunning else { return }
        process.terminate()
        let process = self.process
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 1) {
            if process.isRunning { kill(process.processIdentifier, SIGKILL) }
        }
    }

    private func closeStdin() {
        guard !stdinClosed else { return }
        stdinClosed = true
        try? stdin.close()
    }

    private func startStdoutReader(_ handle: FileHandle, onEvents: @escaping @MainActor @Sendable ([ClaudeEvent]) -> Void,
                                   done: DispatchSemaphore) {
        // Holds the child weakly: a reader must not keep stdin open (and the CLI alive) on its own.
        let thread = Thread { [weak self] in
            var splitter = ClaudeLineSplitter()
            func deliver(_ lines: [String]) {
                var events: [ClaudeEvent] = []
                events.reserveCapacity(lines.count)
                for line in lines {
                    guard let event = ClaudeStreamDecoder.decode(line: line) else { continue }
                    if case let .controlRequest(requestID, subtype) = event {
                        // We run without tools, so nothing should ask; decline at once so the CLI never waits.
                        self?.write {
                            ClaudeStreamEncoder.controlError(requestID: requestID,
                                                             message: "\(ComputerIdentity.name) doesn't support \(subtype.isEmpty ? "this request" : subtype)")
                        }
                    }
                    events.append(event)
                }
                guard !events.isEmpty else { return }
                let batch = events
                DispatchQueue.main.async { MainActor.assumeIsolated { onEvents(batch) } }
            }
            ClaudePipeReading.readUntilEOF(handle) { chunk in
                deliver(splitter.append(chunk))
            }
            if let last = splitter.finish() { deliver([last]) }
            try? handle.close()
            done.signal()
        }
        thread.name = "app.freefall.claude.stdout.\(id)"
        thread.qualityOfService = .userInteractive
        thread.start()
    }

    private static func startStderrReader(_ handle: FileHandle, tail: ClaudeStderrTail, done: DispatchSemaphore, id: UInt64) {
        let thread = Thread {
            ClaudePipeReading.readUntilEOF(handle, bufferSize: 16 * 1024) { tail.append($0) }
            try? handle.close()
            done.signal()
        }
        thread.name = "app.freefall.claude.stderr.\(id)"
        thread.qualityOfService = .utility
        thread.start()
    }
}

/// The last N lines a process wrote to stderr (thread-safe).
private final class ClaudeStderrTail: Sendable {
    private struct State {
        var lines: [String] = []
        var partial = ""
    }

    private let capacity: Int
    private let state = OSAllocatedUnfairLock(initialState: State())

    init(capacity: Int) {
        self.capacity = capacity
    }

    func append(_ bytes: UnsafeRawBufferPointer) {
        let text = String(decoding: bytes, as: UTF8.self)
        let capacity = self.capacity
        state.withLock { s in
            var pieces = (s.partial + text).split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
            s.partial = pieces.isEmpty ? "" : String(pieces.removeLast())
            s.lines += pieces.map(String.init).filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
            if s.lines.count > capacity { s.lines.removeFirst(s.lines.count - capacity) }
            // Bound a runaway line without newlines.
            if s.partial.count > 4_000 { s.partial = String(s.partial.suffix(4_000)) }
        }
    }

    /// The collected lines, or nil if the process wrote nothing.
    var text: String? {
        state.withLock { s in
            var lines = s.lines
            if !s.partial.trimmingCharacters(in: .whitespaces).isEmpty { lines.append(s.partial) }
            let joined = lines.suffix(capacity).joined(separator: "\n")
            return joined.isEmpty ? nil : joined
        }
    }
}

// MARK: - Line splitting

/// Splits a byte stream into lines. Each byte is scanned once (with `memchr`), so a line of several
/// megabytes arriving in many small reads costs linear time. Empty lines are dropped; a trailing CR is removed.
struct ClaudeLineSplitter {
    private var buffer: [UInt8] = []
    /// Bytes at the start of `buffer` already known to contain no newline.
    private var scanned = 0

    mutating func append(_ chunk: UnsafeRawBufferPointer) -> [String] {
        guard !chunk.isEmpty else { return [] }
        buffer.append(contentsOf: chunk)
        var lines: [String] = []
        var lineStart = 0
        buffer.withUnsafeBufferPointer { bytes in
            guard let base = bytes.baseAddress else { return }
            var searchFrom = scanned
            while searchFrom < bytes.count,
                  let hit = memchr(base + searchFrom, 0x0A, bytes.count - searchFrom) {
                let newline = UnsafeRawPointer(base).distance(to: UnsafeRawPointer(hit))
                if let line = Self.line(bytes, from: lineStart, to: newline) { lines.append(line) }
                lineStart = newline + 1
                searchFrom = lineStart
            }
        }
        if lineStart > 0 { buffer.removeFirst(lineStart) }
        scanned = buffer.count
        return lines
    }

    /// The unterminated remainder, if any (call at EOF).
    mutating func finish() -> String? {
        defer {
            buffer.removeAll()
            scanned = 0
        }
        return buffer.withUnsafeBufferPointer { Self.line($0, from: 0, to: $0.count) }
    }

    private static func line(_ bytes: UnsafeBufferPointer<UInt8>, from start: Int, to end: Int) -> String? {
        var end = end
        if end > start, bytes[end - 1] == 0x0D { end -= 1 }
        guard end > start else { return nil }
        return String(decoding: UnsafeBufferPointer(rebasing: bytes[start..<end]), as: UTF8.self)
    }
}
