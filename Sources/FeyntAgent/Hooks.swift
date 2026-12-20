import CryptoKit
import Foundation

// @s5d:component comp.agent-harness

/// Commands the user wants run around the agent's work: before a tool call (and able to
/// stop it), after one, and when a session starts.
///
/// `~/.feynt/hooks.json` and the project's `.feynt/hooks.json`, both in this shape:
///
///     {"hooks": {
///       "PreToolUse":   [{"matcher": "bash|edit_file", "command": "./check.sh"}],
///       "PostToolUse":  [{"matcher": "edit_file|write_file", "command": "./lint.sh"}],
///       "SessionStart": [{"command": "git status --short"}]
///     }}
///
/// A hook reads a JSON description of the event on standard input and runs in the same
/// sandbox as the agent's commands. Exit 2 from a PreToolUse hook stops the call, and the
/// hook's output is what the model is told instead. Other output of PreToolUse and
/// PostToolUse hooks is added to the tool's result; SessionStart output becomes part of the
/// system prompt.
public struct Hooks: Sendable {
    public enum Event: String, Sendable, CaseIterable {
        case preToolUse = "PreToolUse"
        case postToolUse = "PostToolUse"
        case sessionStart = "SessionStart"
    }

    public struct Entry: Sendable, Equatable {
        public let matcher: String?
        public let command: String
        /// Where the entry was read: hooks of a project the user has not trusted do not run.
        public let source: String
    }

    public private(set) var entries: [Event: [Entry]] = [:]
    public var isEmpty: Bool { entries.values.allSatisfy(\.isEmpty) }

    public init() {}

    public struct Invalid: LocalizedError {
        let file: String
        let reason: String
        public var errorDescription: String? { "\(file): \(reason)" }
    }

    public static func parse(_ data: Data, source: String) throws -> Hooks {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw Invalid(file: source, reason: "not a JSON object")
        }
        let table = root["hooks"] as? [String: Any] ?? root
        var hooks = Hooks()
        for (key, value) in table {
            guard let event = Event(rawValue: key) else {
                throw Invalid(file: source, reason: "unknown event \(key); the events are PreToolUse, PostToolUse, SessionStart")
            }
            guard let list = value as? [[String: Any]] else {
                throw Invalid(file: source, reason: "\(key) must be a list of {\"command\": …}")
            }
            for item in list {
                guard let command = item["command"] as? String, !command.isEmpty else {
                    throw Invalid(file: source, reason: "an entry of \(key) has no command")
                }
                let matcher = (item["matcher"] as? String).flatMap { $0.isEmpty || $0 == "*" ? nil : $0 }
                if let matcher, (try? NSRegularExpression(pattern: "^(?:\(matcher))$")) == nil {
                    throw Invalid(file: source, reason: "matcher \(matcher) is not a regular expression")
                }
                hooks.entries[event, default: []].append(Entry(matcher: matcher, command: command, source: source))
            }
        }
        return hooks
    }

    /// The user's hooks, then the project's.
    public static func load(user: URL, project: URL) throws -> (user: Hooks, project: Hooks) {
        func read(_ url: URL) throws -> Hooks {
            guard let data = FileManager.default.contents(atPath: url.path) else { return Hooks() }
            return try parse(data, source: url.path)
        }
        return (try read(user), try read(project))
    }

    public mutating func merge(_ other: Hooks) {
        for (event, list) in other.entries { entries[event, default: []] += list }
    }

    public func matching(_ event: Event, tool: String? = nil) -> [Entry] {
        (entries[event] ?? []).filter { entry in
            guard let matcher = entry.matcher, let tool else { return true }
            return tool.range(of: "^(?:\(matcher))$", options: .regularExpression) != nil
        }
    }
}

/// Runs hooks in the agent's sandbox.
public struct HookRunner: Sendable {
    public let hooks: Hooks
    let sandbox: @Sendable () -> Sandbox
    static let timeout: TimeInterval = 60

    public init(hooks: Hooks, sandbox: @escaping @Sendable () -> Sandbox) {
        self.hooks = hooks
        self.sandbox = sandbox
    }

    public struct Result: Sendable, Equatable {
        /// A PreToolUse hook exited 2.
        public var blocked = false
        /// What the hooks printed, each piece labelled with its command.
        public var output = ""
    }

    public func run(_ event: Hooks.Event, tool: String? = nil, payload: [String: Any] = [:]) async -> Result {
        var result = Result()
        let entries = hooks.matching(event, tool: tool)
        guard !entries.isEmpty else { return result }
        var body = payload
        body["event"] = event.rawValue
        if let tool { body["tool"] = tool }
        let input = (try? JSONSerialization.data(withJSONObject: body, options: [.sortedKeys])) ?? Data("{}".utf8)
        var box = sandbox()
        box.timeout = Self.timeout
        for entry in entries {
            let ran = try? await Task.detached { [box] in try box.run(entry.command, input: input) }.value
            let text = (ran?.output ?? "the hook could not start").trimmingCharacters(in: .whitespacesAndNewlines)
            if event == .preToolUse, ran?.status == 2 {
                result.blocked = true
                result.output = "Stopped by the hook `\(entry.command)`" + (text.isEmpty ? "." : ":\n\(text)")
                return result
            }
            if !text.isEmpty {
                result.output += (result.output.isEmpty ? "" : "\n") + "[hook \(entry.command)]\n" + AgentTools.clipped(text)
            }
        }
        return result
    }
}

/// Project hooks run commands the moment a session starts, and a cloned repository brings
/// its own `.feynt/hooks.json`: they run only after the user has said yes to that file's
/// exact content, which is remembered in `~/.feynt/trusted-hooks.json`.
public struct HookTrust: Sendable {
    let file: URL
    public init(home: URL = FeyntHome.user) { file = home.appendingPathComponent("trusted-hooks.json") }

    static func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private func table() -> [String: String] {
        guard let data = FileManager.default.contents(atPath: file.path),
            let table = try? JSONSerialization.jsonObject(with: data) as? [String: String]
        else { return [:] }
        return table
    }

    public func isTrusted(_ hooksFile: URL) -> Bool {
        guard let data = FileManager.default.contents(atPath: hooksFile.path) else { return true }
        return table()[hooksFile.standardizedFileURL.path] == Self.digest(data)
    }

    public func trust(_ hooksFile: URL) throws {
        guard let data = FileManager.default.contents(atPath: hooksFile.path) else { return }
        var current = table()
        current[hooksFile.standardizedFileURL.path] = Self.digest(data)
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: current, options: [.sortedKeys, .prettyPrinted])
            .write(to: file, options: .atomic)
    }
}
