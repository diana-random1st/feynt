import Foundation
import Testing

@testable import FeyntAgent

// @s5d:component comp.subagents

/// A small model that plays back replies and records the requests: messages, tools, model.
final class SubagentModel: @unchecked Sendable {
    private let lock = NSLock()
    private var replies: [(String, [AgentToolCall])]
    private(set) var requests: [(messages: [[String: Any]], tools: [String], model: String)] = []

    init(_ replies: [(String, [AgentToolCall])]) { self.replies = replies }

    func complete(_ messages: [[String: Any]], _ tools: [[String: Any]], _ model: String)
        -> AsyncThrowingStream<AgentEvent, Error>
    {
        let reply: (String, [AgentToolCall]) = lock.withLock {
            requests.append((messages, tools.map(AgentTools.name(of:)), model))
            return replies.isEmpty ? ("", []) : replies.removeFirst()
        }
        return AsyncThrowingStream { continuation in
            if !reply.0.isEmpty { continuation.yield(.text(reply.0)) }
            continuation.yield(.finished(reply.1, AgentUsage()))
            continuation.finish()
        }
    }
}

@Suite struct SubagentTests {
    let root: URL

    init() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("feynt-subagent-\(UUID().uuidString)").resolvingSymlinksInPath()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try "let limit = 42\n".write(to: root.appendingPathComponent("Config.swift"), atomically: true, encoding: .utf8)
    }

    func call(_ id: String, _ name: String, _ arguments: [String: Any]) -> AgentToolCall {
        AgentToolCall(
            id: id, name: name,
            argumentsJSON: String(decoding: try! JSONSerialization.data(withJSONObject: arguments), as: UTF8.self))
    }

    /// The subtask runs on the named model with only the reading tools and comes back as one result.
    @Test func aSubtaskRunsOnTheSmallModelWithReadingTools() async throws {
        let model = SubagentModel([
            ("", [call("g", "grep", ["pattern": "limit"])]),
            ("limit is 42, in Config.swift line 1.", []),
        ])
        let tool = SubagentTool(workspace: Workspace(root), model: "small", complete: model.complete)
        let outcome = try await tool.run(["task": "Where is limit set and to what?"])
        #expect(outcome.text == "limit is 42, in Config.swift line 1." && !outcome.isError)
        #expect(outcome.note == "small, 2 requests")
        #expect(model.requests.count == 2 && model.requests.allSatisfy { $0.model == "small" })
        #expect(model.requests[0].tools.sorted() == ["grep", "list_files", "read_file"])
        // Its own conversation: the task alone, after its own prompt.
        let first = model.requests[0].messages
        #expect(first.count == 2 && (first[1]["content"] as? String)?.hasPrefix("Where is limit set and to what?") == true)
        #expect((first[0]["content"] as? String)?.contains("cannot change files") == true)
        // The grep ran in the folder and its result reached the second request.
        let result = model.requests[1].messages.last?["content"] as? String ?? ""
        #expect(result.contains("Config.swift:1:"))
    }

    /// A writing call the small model makes anyway is refused, and the file stays as it was.
    @Test func aSubagentCannotWrite() async throws {
        let model = SubagentModel([
            ("", [call("w", "write_file", ["path": "Config.swift", "content": "gone"])]),
            ("I could not change it.", []),
        ])
        let tool = SubagentTool(workspace: Workspace(root), model: "small", complete: model.complete)
        _ = try await tool.run(["task": "Empty Config.swift"])
        let refused = model.requests[1].messages.last?["content"] as? String ?? ""
        #expect(refused.contains("there is no tool named write_file"))
        #expect(try String(contentsOf: root.appendingPathComponent("Config.swift"), encoding: .utf8) == "let limit = 42\n")
    }

    /// Stopped before an answer (here the repeat guard, at most the request limit), it returns
    /// what it has and says it stopped.
    @Test func theTurnLimitReturnsAPartialAnswer() async throws {
        let replies = (0 ..< SubagentTool.maxTurns).map { index in
            ("Still looking.", [call("l\(index)", "list_files", ["pattern": "dir\(index)"])])
        }
        let model = SubagentModel(replies)
        let tool = SubagentTool(workspace: Workspace(root), model: "tiny", complete: model.complete)
        let outcome = try await tool.run(["task": "Find everything"])
        // The session sends one closing request after its last turn, asking for what it has.
        #expect(model.requests.count <= SubagentTool.maxTurns + 1, "\(model.requests.count) requests")
        #expect(outcome.text.contains("stopped before it finished"))
    }

    @Test func anEmptyTaskIsAnError() async {
        let tool = SubagentTool(workspace: Workspace(root), model: "small", complete: SubagentModel([]).complete)
        await #expect(throws: (any Error).self) { try await tool.run(["task": "  "]) }
    }
}
