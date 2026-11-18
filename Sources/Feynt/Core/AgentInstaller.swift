import Foundation

/// Registers Feynt's MCP endpoint with the coding agents' own CLIs, the way each documents:
/// no config file is edited by hand, so a format change on their side cannot be broken by
/// this app writing a stale shape.
enum AgentCLI: String, CaseIterable, Identifiable {
    case claude, codex, grok

    var id: String { rawValue }

    var title: String {
        switch self {
        case .claude: return "Claude Code"
        case .codex: return "Codex"
        case .grok: return "Grok"
        }
    }

    /// The command that adds (or for Codex and Grok, updates) the `feynt` server for every
    /// project of this user.
    func addArguments(url: String) -> [String] {
        switch self {
        case .claude: return ["mcp", "add", "--scope", "user", "--transport", "http", "feynt", url]
        case .codex: return ["mcp", "add", "feynt", "--url", url]
        case .grok: return ["mcp", "add", "--scope", "user", "--transport", "http", "feynt", url]
        }
    }

    /// Claude Code refuses to add a name that exists, so a changed port needs this first.
    var removeArguments: [String]? {
        self == .claude ? ["mcp", "remove", "--scope", "user", "feynt"] : nil
    }

    func command(url: String) -> String {
        ([rawValue] + addArguments(url: url)).joined(separator: " ")
    }

    /// Where the binary lives. An app started from Finder gets launchd's PATH, not the
    /// shell's, so the usual install locations are searched as well.
    var executable: URL? {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        var dirs = (ProcessInfo.processInfo.environment["PATH"] ?? "").split(separator: ":").map(String.init)
        dirs += ["\(home)/.local/bin", "/opt/homebrew/bin", "/usr/local/bin", "\(home)/.claude/local",
                 "\(home)/.npm-global/bin", "\(home)/.bun/bin", "\(home)/.cargo/bin"]
        return dirs.lazy.map { URL(fileURLWithPath: $0).appending(component: rawValue) }
            .first { FileManager.default.isExecutableFile(atPath: $0.path) }
    }

    /// Runs the CLI and returns its own words, success or not.
    func install(url: String) async -> (ok: Bool, message: String) {
        guard let executable else { return (false, "\(rawValue) not found; run: \(command(url: url))") }
        return await Task.detached {
            if let remove = removeArguments { _ = Self.run(executable, remove) }
            let (status, output) = Self.run(executable, addArguments(url: url))
            let text = output.trimmingCharacters(in: .whitespacesAndNewlines)
            return status == 0
                ? (true, "\(title): added feynt → \(url)")
                : (false, "\(title) failed (\(status)): \(text.isEmpty ? command(url: url) : text)")
        }.value
    }

    private static func run(_ executable: URL, _ arguments: [String]) -> (Int32, String) {
        let process = Process()
        process.executableURL = executable
        process.arguments = arguments
        // Node-based CLIs (Claude Code) find `node` through PATH.
        var environment = ProcessInfo.processInfo.environment
        environment["PATH"] = [executable.deletingLastPathComponent().path, "/opt/homebrew/bin", "/usr/local/bin",
                               environment["PATH"] ?? "/usr/bin:/bin"].joined(separator: ":")
        process.environment = environment
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        process.standardInput = FileHandle.nullDevice
        do { try process.run() } catch { return (-1, error.localizedDescription) }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        return (process.terminationStatus, String(decoding: data, as: UTF8.self))
    }
}
