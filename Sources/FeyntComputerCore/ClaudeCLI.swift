import Foundation
import os

/// Finds the user's Claude Code CLI, reports whether it is installed and signed in, and builds
/// the launch configuration for the agent's backend process.
public enum ClaudeCLI {

    // MARK: Locating the binary

    /// The `claude` binary to run: `override` (with `~` expanded) when it names an executable file,
    /// otherwise an auto-detected install. Returns nil when Claude Code can't be found.
    ///
    /// Auto-detection checks the usual install locations first (cheap `stat` calls) and only then
    /// asks a login shell, which can take seconds. The shell is never asked on the main thread: there
    /// this only finds a cached or well-known install, so await ``resolve(override:)`` first (and
    /// after a nil) when a login shell may be needed. Results are cached for later calls.
    public static func locate(override: String) -> String? {
        let trimmed = override.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            let path = (trimmed as NSString).expandingTildeInPath
            if isExecutableFile(path) { return path }
        }
        return autoDetect(allowLoginShell: !Thread.isMainThread)
    }

    /// ``locate(override:)`` off the main thread, including the login-shell lookup if needed. Later
    /// calls (on any thread) find the result in the cache.
    public static func resolve(override: String) async -> String? {
        await runOffMain { locate(override: override) }
    }

    /// Searches the cache and the usual install locations, then (if allowed) a login shell's PATH.
    static func autoDetect(allowLoginShell: Bool) -> String? {
        if let found = cachedOrWellKnown() { return found }
        guard allowLoginShell, !shellRecentlyMissed() else { return nil }
        // One lookup at a time: a caller that waited here usually finds the answer already cached.
        return shellLookupQueue.sync {
            if let found = cachedOrWellKnown() { return found }
            guard !shellRecentlyMissed() else { return nil }
            if let found = loginShellLookup() {
                detectionCache.withLock { $0.path = found; $0.lastShellMiss = nil }
                return found
            }
            detectionCache.withLock { $0.lastShellMiss = Date() }
            return nil
        }
    }

    /// The cached path if it is still there, else the first well-known install location (`stat` only).
    private static func cachedOrWellKnown() -> String? {
        if let cached = detectionCache.withLock({ $0.path }) {
            if isExecutableFile(cached) { return cached }
            detectionCache.withLock { $0.path = nil }
        }
        if let found = candidatePaths().first(where: isExecutableFile) {
            detectionCache.withLock { $0.path = found }
            return found
        }
        return nil
    }

    /// A login shell is slow; don't ask again for a while after it came up empty.
    private static func shellRecentlyMissed() -> Bool {
        detectionCache.withLock { cache in
            cache.lastShellMiss.map { Date().timeIntervalSince($0) < shellMissCacheInterval } ?? false
        }
    }

    /// Well-known install locations, most common first.
    static func candidatePaths(home: String = NSHomeDirectory()) -> [String] {
        var paths = [
            "\(home)/.local/bin/claude",
            "\(home)/.claude/local/claude",
            "/opt/homebrew/bin/claude",
            "/usr/local/bin/claude",
            "\(home)/.npm-global/bin/claude",
            "\(home)/.bun/bin/claude",
        ]
        paths += nvmCandidates(home: home)
        return paths
    }

    /// `~/.nvm/versions/node/*/bin/claude`, newest Node version first.
    static func nvmCandidates(home: String) -> [String] {
        let root = "\(home)/.nvm/versions/node"
        guard let versions = try? FileManager.default.contentsOfDirectory(atPath: root) else { return [] }
        return versions
            .filter { !$0.hasPrefix(".") }
            .map { (name: $0, version: versionComponents($0)) }
            .sorted { $1.version.lexicographicallyPrecedes($0.version) }
            .map { "\(root)/\($0.name)/bin/claude" }
    }

    /// "v20.11.1" → [20, 11, 1]. Non-numeric parts count as 0.
    static func versionComponents(_ name: String) -> [Int] {
        let trimmed = name.hasPrefix("v") ? String(name.dropFirst()) : name
        return trimmed.split(separator: ".").map { Int($0.prefix(while: \.isNumber)) ?? 0 }
    }

    /// Asks `zsh -l` where `claude` is, for installs that only a login shell's PATH knows about.
    private static func loginShellLookup() -> String? {
        let env = ClaudeLaunchConfig.sanitizedEnvironment(ProcessInfo.processInfo.environment)
        guard let output = ClaudeProcessRunner.run("/bin/zsh", ["-lc", "command -v claude"],
                                                   environment: env, timeout: 3),
              !output.timedOut, output.status == 0
        else { return nil }
        // Shell startup files may print noise; the answer is the last absolute path.
        return output.stdout
            .split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .last { $0.hasPrefix("/") && isExecutableFile($0) }
    }

    static func isExecutableFile(_ path: String) -> Bool {
        var isDirectory: ObjCBool = false
        return FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory)
            && !isDirectory.boolValue
            && FileManager.default.isExecutableFile(atPath: path)
    }

    private struct DetectionCache: Sendable {
        var path: String?
        var lastShellMiss: Date?
    }

    private static let detectionCache = OSAllocatedUnfairLock(initialState: DetectionCache())
    private static let shellMissCacheInterval: TimeInterval = 60
    private static let shellLookupQueue = DispatchQueue(label: "app.freefall.claude.locate", qos: .userInitiated)

    // MARK: Status

    /// Whether the CLI is installed and signed in. Runs `claude --version` and `claude auth status`
    /// concurrently off the main thread (5 s timeout each). Never throws; problems end up in `detail`.
    public static func status(override: String) async -> ClaudeStatus {
        // Off the main thread, so the login-shell lookup may run (and fill the cache).
        let (located, cwd) = await runOffMain { (locate(override: override), defaultWorkingDirectory()) }
        guard let path = located else {
            return ClaudeStatus(detail: "Claude Code isn't installed. Install it, then run claude auth login in Terminal.")
        }
        let env = ClaudeLaunchConfig.sanitizedEnvironment(ProcessInfo.processInfo.environment)
        async let version = runOffMain {
            ClaudeProcessRunner.run(path, ["--version"], environment: env, workingDirectory: cwd, timeout: 5)
        }
        async let auth = runOffMain {
            ClaudeProcessRunner.run(path, ["auth", "status"], environment: env, workingDirectory: cwd, timeout: 5)
        }
        async let saved = runOffMain { hasSavedLogin() }
        let apiKey = env["ANTHROPIC_API_KEY"]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return interpretStatus(path: path, version: await version, auth: await auth, hasAPIKey: !apiKey.isEmpty,
                               hasSavedLogin: await saved)
    }

    /// Whether Claude Code has a stored sign-in on this Mac: its Keychain item (looked up by name only;
    /// the secret is never read), a credentials file, or an account in ~/.claude.json. `claude auth status`
    /// can say "not logged in" when it can't read the Keychain from where it was started, even though the
    /// same CLI works in the user's Terminal, so a stored login counts as signed in. A real auth failure
    /// still shows up as an error on the first request.
    static func hasSavedLogin() -> Bool {
        let fm = FileManager.default
        let home = fm.homeDirectoryForCurrentUser.path
        let configDir = ProcessInfo.processInfo.environment["CLAUDE_CONFIG_DIR"].flatMap { $0.isEmpty ? nil : $0 }
            ?? home + "/.claude"
        if fm.fileExists(atPath: configDir + "/.credentials.json") { return true }
        let lookup = ClaudeProcessRunner.run("/usr/bin/security",
                                             ["find-generic-password", "-s", "Claude Code-credentials"],
                                             environment: ProcessInfo.processInfo.environment,
                                             workingDirectory: home, timeout: 3)
        if let lookup, !lookup.timedOut, lookup.status == 0 { return true }
        if let data = fm.contents(atPath: home + "/.claude.json"),
           let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
           let account = obj["oauthAccount"] as? [String: Any], !account.isEmpty {
            return true
        }
        return false
    }

    /// Builds a `ClaudeStatus` from the two commands' output (pure; unit-tested).
    static func interpretStatus(path: String, version: ClaudeProcessOutput?, auth: ClaudeProcessOutput?,
                                hasAPIKey: Bool, hasSavedLogin: Bool = false) -> ClaudeStatus {
        var status = ClaudeStatus(cliPath: path)
        if let version, !version.timedOut, version.status == 0 {
            status.version = parseVersion(version.stdout)
        }
        let parsed = auth.flatMap { $0.timedOut ? nil : parseAuthStatus(stdout: $0.stdout, stderr: $0.stderr) }
        status.loggedIn = parsed?.loggedIn ?? false
        status.authMethod = parsed?.authMethod
        if !status.loggedIn && hasAPIKey {
            status.loggedIn = true
            status.authMethod = "api_key"
        }
        if !status.loggedIn && hasSavedLogin {
            status.loggedIn = true
            status.authMethod = "claude.ai"
            status.detail = "Using your Claude Code sign-in"
            return status
        }
        if status.loggedIn {
            status.detail = describeSignIn(method: status.authMethod, provider: parsed?.apiProvider)
        } else if parsed?.loggedIn == false {
            status.detail = "Claude Code isn't signed in. Run claude in Terminal once and sign in there."
        } else if auth?.timedOut == true {
            status.detail = "Couldn't check the sign-in status (claude auth status timed out)."
        } else if version == nil || version?.timedOut == true || version?.status != 0 {
            status.detail = "Found Claude Code at \(path), but it didn't run. Try reinstalling it."
        } else {
            status.detail = "Couldn't check the sign-in status. Run claude auth login in Terminal if \(ComputerIdentity.name) can't reach Claude."
        }
        return status
    }

    /// "2.1.337 (Claude Code)" → "2.1.337". Falls back to the first line.
    static func parseVersion(_ output: String) -> String? {
        guard let line = output.split(whereSeparator: \.isNewline)
            .map({ $0.trimmingCharacters(in: .whitespaces) })
            .first(where: { !$0.isEmpty })
        else { return nil }
        if let token = line.split(separator: " ").first(where: { $0.first?.isNumber == true }) {
            return String(token)
        }
        return String(line.prefix(40))
    }

    struct AuthInfo: Equatable {
        var loggedIn: Bool?
        var authMethod: String?
        var apiProvider: String?
    }

    /// Reads `claude auth status` output: JSON (possibly surrounded by noise), else plain text.
    static func parseAuthStatus(stdout: String, stderr: String) -> AuthInfo? {
        if let start = stdout.firstIndex(of: "{"), let end = stdout.lastIndex(of: "}"), start < end,
           let obj = (try? JSONSerialization.jsonObject(with: Data(stdout[start...end].utf8))) as? [String: Any] {
            var info = AuthInfo()
            switch obj["loggedIn"] {
            case let b as Bool: info.loggedIn = b
            case let s as String: info.loggedIn = ["true", "yes", "1"].contains(s.lowercased())
            default: break
            }
            info.authMethod = (obj["authMethod"] as? String).flatMap { $0.isEmpty ? nil : $0 }
            info.apiProvider = obj["apiProvider"] as? String
            return info
        }
        let text = (stdout + "\n" + stderr).lowercased()
        if text.contains("not logged in") || text.contains("not signed in") || text.contains("logged out") {
            return AuthInfo(loggedIn: false)
        }
        if text.contains("logged in") || text.contains("signed in") {
            return AuthInfo(loggedIn: true)
        }
        return nil
    }

    static func describeSignIn(method: String?, provider: String?) -> String {
        if let provider, !provider.isEmpty, provider.lowercased() != "firstparty" {
            let names = ["bedrock": "Amazon Bedrock", "vertex": "Google Vertex AI", "foundry": "Microsoft Foundry"]
            return "Using \(names[provider.lowercased()] ?? provider)"
        }
        let m = (method ?? "").lowercased()
        if m.contains("claude.ai") || m.contains("claudeai") || m.contains("oauth") || m.contains("subscription") {
            return "Signed in with claude.ai"
        }
        if m.contains("api") {
            return "Using an Anthropic API key"
        }
        if m.contains("console") {
            return "Signed in with the Anthropic Console"
        }
        return m.isEmpty || m == "none" ? "Signed in" : "Signed in (\(method ?? ""))"
    }

    // MARK: Launch configuration

    /// `~/Library/Application Support/Freefall/workspace`, created on demand. The CLI runs here so
    /// it never picks up a project's CLAUDE.md or settings.
    public static func defaultWorkingDirectory() -> String {
        let fm = FileManager.default
        let base = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        let dir = base.appendingPathComponent("Freefall/workspace", isDirectory: true)
        do {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            return dir.path
        } catch {
            claudeCLILog.error("Couldn't create the workspace directory: \(error.localizedDescription, privacy: .public)")
            return NSTemporaryDirectory()
        }
    }

    /// The launch configuration for `settings`, or nil when the CLI can't be found. On the main thread
    /// it never runs the login-shell lookup (see ``locate(override:)``); await ``resolve(override:)``
    /// first when that may be needed.
    public static func makeLaunchConfig(settings: AgentSettings) -> ClaudeLaunchConfig? {
        makeLaunchConfig(settings: settings, workingDirectory: defaultWorkingDirectory)
    }

    static func makeLaunchConfig(settings: AgentSettings, workingDirectory: () -> String) -> ClaudeLaunchConfig? {
        guard let path = locate(override: settings.claudePath) else { return nil }
        let model = settings.model.trimmingCharacters(in: .whitespacesAndNewlines)
        let effort = settings.effort.trimmingCharacters(in: .whitespacesAndNewlines)
        return ClaudeLaunchConfig(
            executablePath: path,
            model: model.isEmpty ? "haiku" : model,
            effort: effort.isEmpty ? "low" : effort,
            systemPrompt: SystemPrompt.build(customInstructions: settings.customInstructions),
            workingDirectory: workingDirectory()
        )
    }

    // MARK: Helpers

    private static func runOffMain<T: Sendable>(_ work: @escaping @Sendable () -> T) async -> T {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async { continuation.resume(returning: work()) }
        }
    }
}

private let claudeCLILog = Logger(subsystem: "app.freefall", category: "claude")

// MARK: - Short-lived subprocesses

/// Output of a finished (or timed-out) command.
struct ClaudeProcessOutput: Sendable, Equatable {
    var status: Int32
    var stdout: String
    var stderr: String
    var timedOut: Bool
}

/// Runs short helper commands (`claude --version`, a login shell) with a hard timeout.
enum ClaudeProcessRunner {
    /// Runs `executable` synchronously and returns its output, or nil if it couldn't be started.
    /// Blocks the calling thread for at most about `timeout` + 2.5 s; never call it on the main thread.
    static func run(_ executable: String, _ arguments: [String], environment: [String: String]? = nil,
                    workingDirectory: String? = nil, timeout: TimeInterval) -> ClaudeProcessOutput? {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        if let environment { process.environment = environment }
        if let workingDirectory { process.currentDirectoryURL = URL(fileURLWithPath: workingDirectory, isDirectory: true) }
        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe

        let exited = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in exited.signal() }
        do {
            try process.run()
        } catch {
            claudeCLILog.error("Couldn't run \(executable, privacy: .public): \(error.localizedDescription, privacy: .public)")
            return nil
        }
        let stdout = ClaudePipeCollector(stdoutPipe.fileHandleForReading)
        let stderr = ClaudePipeCollector(stderrPipe.fileHandleForReading)

        var timedOut = false
        if exited.wait(timeout: .now() + timeout) == .timedOut {
            timedOut = true
            process.terminate()
            if exited.wait(timeout: .now() + 1) == .timedOut {
                if process.isRunning { kill(process.processIdentifier, SIGKILL) }
                _ = exited.wait(timeout: .now() + 1)
            }
        }
        // A grandchild could keep the pipes open; don't wait for EOF forever.
        let out = stdout.collect(waitingUpTo: 0.25)
        let err = stderr.collect(waitingUpTo: 0.25)
        let status: Int32 = process.isRunning ? -1 : process.terminationStatus
        return ClaudeProcessOutput(status: status, stdout: out, stderr: err, timedOut: timedOut)
    }
}

/// Drains a pipe on a background thread into memory.
private final class ClaudePipeCollector: @unchecked Sendable {
    private let state = OSAllocatedUnfairLock(initialState: Data())
    private let finished = DispatchSemaphore(value: 0)

    init(_ handle: FileHandle) {
        DispatchQueue.global(qos: .userInitiated).async { [state, finished] in
            ClaudePipeReading.readUntilEOF(handle) { chunk in
                let data = Data(chunk)
                state.withLock { $0.append(data) }
            }
            try? handle.close()
            finished.signal()
        }
    }

    func collect(waitingUpTo seconds: TimeInterval) -> String {
        _ = finished.wait(timeout: .now() + seconds)
        return state.withLock { String(decoding: $0, as: UTF8.self) }
    }
}

/// Blocking pipe reads with POSIX `read(2)`: returns as soon as any bytes arrive (unlike
/// `FileHandle.read(upToCount:)`, which waits for the full count) and never raises Objective-C exceptions.
enum ClaudePipeReading {
    static func readUntilEOF(_ handle: FileHandle, bufferSize: Int = 64 * 1024,
                             _ onChunk: (UnsafeRawBufferPointer) -> Void) {
        withExtendedLifetime(handle) {
            let fd = handle.fileDescriptor
            let buffer = UnsafeMutableRawBufferPointer.allocate(byteCount: bufferSize, alignment: 16)
            defer { buffer.deallocate() }
            while true {
                let n = read(fd, buffer.baseAddress, bufferSize)
                if n > 0 {
                    onChunk(UnsafeRawBufferPointer(rebasing: buffer[0..<n]))
                } else if n < 0 && errno == EINTR {
                    continue
                } else {
                    return
                }
            }
        }
    }
}
