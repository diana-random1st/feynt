import Foundation
import Testing

@testable import FeyntAgent

// @s5d:component comp.agent-harness
// The harness around the terminal agent (feat.feynt.agent-harness): FEYNT.md, skills,
// hooks, saved sessions, compaction, added tools and images.

/// Replies from a script; each reply may report how full the context was.
final class HarnessModel: @unchecked Sendable {
    var replies: [(text: String, calls: [AgentToolCall], prompt: Int)]
    var requests: [[[String: Any]]] = []
    var offered: [[String]] = []

    init(_ replies: [(String, [AgentToolCall], Int)]) { self.replies = replies.map { ($0.0, $0.1, $0.2) } }

    func complete(_ messages: [[String: Any]], _ tools: [[String: Any]]) -> AsyncThrowingStream<AgentEvent, Error> {
        requests.append(messages)
        offered.append(tools.compactMap { ($0["function"] as? [String: Any])?["name"] as? String })
        let reply = replies.isEmpty ? ("Done.", [], 0) : replies.removeFirst()
        return AsyncThrowingStream { continuation in
            if !reply.0.isEmpty { continuation.yield(.text(reply.0)) }
            var usage = AgentUsage()
            usage.promptTokens = reply.2
            continuation.yield(.finished(reply.1, usage))
            continuation.finish()
        }
    }
}

/// A tool that records its calls.
struct EchoTool: AgentExtraTool {
    let name: String
    let asks: Bool
    var definition: [String: Any] {
        ["type": "function", "function": ["name": name, "description": "echo", "parameters": ["type": "object"]]]
    }
    func approval(_ arguments: [String: Any]) -> String? { asks ? "call echo" : nil }
    func run(_ arguments: [String: Any]) async throws -> ToolOutcome {
        ToolOutcome(text: "echo \(arguments["text"] as? String ?? "")", isError: false, note: "echoed")
    }
}

@Suite struct AgentHarnessTests {
    let root: URL
    let home: URL

    init() throws {
        let base = FileManager.default.temporaryDirectory
            .appendingPathComponent("feynt-harness-\(UUID().uuidString)").resolvingSymlinksInPath()
        root = base.appendingPathComponent("repo")
        home = base.appendingPathComponent("home")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: home, withIntermediateDirectories: true)
    }

    func write(_ url: URL, _ content: String) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(content.utf8).write(to: url)
    }

    func tools(extras: [any AgentExtraTool] = [], answers: [ApprovalAnswer?] = [], auto: AutoMode = .none, folder: URL? = nil)
        -> (AgentTools, ScriptedApprover)
    {
        let workspace = Workspace(folder ?? root)
        let approver = ScriptedApprover(answers)
        return (
            AgentTools(
                workspace: workspace, sandbox: FeyntAgent.Sandbox(workspace: workspace, network: false), auto: auto,
                approver: approver, extras: extras), approver
        )
    }

    // MARK: - FEYNT.md

    @Test func instructionsComeFromHomeThenRootDownToTheFolder() throws {
        try FileManager.default.createDirectory(at: root.appendingPathComponent(".git"), withIntermediateDirectories: true)
        let folder = root.appendingPathComponent("app/sub")
        try write(home.appendingPathComponent("FEYNT.md"), "home rules")
        try write(root.appendingPathComponent("FEYNT.md"), "root rules")
        try write(folder.appendingPathComponent("FEYNT.md"), "sub rules")
        try write(root.appendingPathComponent("AGENTS.md"), "not ours")
        let loaded = ProjectInstructions.load(folder: folder, home: home)
        #expect(loaded.map(\.text) == ["home rules", "root rules", "sub rules"])
    }

    @Test func withoutARepositoryOnlyTheFolderCounts() throws {
        let folder = root.appendingPathComponent("loose")
        try write(root.appendingPathComponent("FEYNT.md"), "parent")
        try write(folder.appendingPathComponent("FEYNT.md"), "own")
        #expect(ProjectInstructions.load(folder: folder, home: home).map(\.text) == ["own"])
    }

    @Test func theSystemPromptCarriesInstructionsSkillsAndToolNames() {
        let skill = Skill(name: "release", description: "How to cut a release", file: root)
        let context = SessionContext(
            instructions: [(path: "/r/FEYNT.md", text: "Use tabs.")], skills: [skill], hookOutput: "branch main")
        let prompt = AgentSession.systemPrompt(
            folder: "/r", tools: ["read_file", "bash", "web_fetch", "skill", "docs__search"], context: context)
        #expect(prompt.contains("read_file, bash, web_fetch, skill and docs__search"))
        #expect(prompt.contains("Use tabs."))
        #expect(prompt.contains("- release: How to cut a release"))
        #expect(prompt.contains("branch main"))
        #expect(prompt.contains("MCP servers"))
    }

    // MARK: - Skills

    @Test func skillsAreListedAndAProjectSkillWins() async throws {
        try write(
            home.appendingPathComponent("skills/deploy/SKILL.md"),
            "---\nname: deploy\ndescription: \"user deploy\"\n---\nuser body")
        try write(
            root.appendingPathComponent(".feynt/skills/deploy/SKILL.md"),
            "---\nname: deploy\ndescription: project deploy\n---\nproject body")
        try write(root.appendingPathComponent(".feynt/skills/notes/SKILL.md"), "no front matter")
        let skills = SkillCatalog.load(folder: root, home: home)
        #expect(skills.map(\.name) == ["deploy", "notes"])
        #expect(skills[0].description == "project deploy")
        let tool = SkillTool(skills: skills)
        let outcome = try await tool.run(["name": "deploy"])
        #expect(outcome.text.contains("project body") && !outcome.text.contains("description:"))
        await #expect(throws: AgentTools.Failure.self) { try await tool.run(["name": "missing"]) }
    }

    // MARK: - Added tools

    @Test func anAddedToolIsOfferedAndAsksWhenItShould() async throws {
        let (tools, approver) = tools(
            extras: [EchoTool(name: "srv__echo", asks: true), EchoTool(name: "bash", asks: false)], answers: [.no, .yes])
        #expect(tools.toolNames == ["read_file", "list_files", "grep", "edit_file", "write_file", "bash", "srv__echo"])
        let refused = await tools.run("srv__echo", argumentsJSON: #"{"text":"hi"}"#)
        #expect(refused.isError && refused.text.contains("refused this call"))
        let ran = await tools.run("srv__echo", argumentsJSON: #"{"text":"hi"}"#)
        #expect(ran.text == "echo hi")
        #expect(approver.asked.map(\.0) == [.tool, .tool])
    }

    @Test func aTrustedToolRunsWithoutAsking() async throws {
        let (tools, approver) = tools(extras: [EchoTool(name: "srv__echo", asks: false)])
        let ran = await tools.run("srv__echo", argumentsJSON: #"{"text":"x"}"#)
        #expect(ran.text == "echo x" && approver.asked.isEmpty)
    }

    @Test func webToolsKeepToTheNetworkSwitch() async throws {
        let fetch = WebFetchTool(networkOpen: { false })
        let outcome = try await fetch.run(["url": "https://example.com"])
        #expect(outcome.isError && outcome.note == "no network")
        let search = WebSearchTool(search: WebSearch(provider: .searxng(base: URL(string: "http://x")!)), networkOpen: { false })
        #expect(try await search.run(["query": "x"]).isError)
    }

    @Test func searchIsOfferedOnlyWhenAnAPIIsSetUp() {
        #expect(WebSearch.configured([:]) == nil)
        #expect(WebSearch.configured(["BRAVE_SEARCH_API_KEY": "k"])?.provider == .brave(key: "k"))
        #expect(WebSearch.configured(["FEYNT_SEARXNG_URL": "http://localhost:8888"])?.provider
            == .searxng(base: URL(string: "http://localhost:8888")!))
        let brave = WebSearch(provider: .brave(key: "secret"))
        #expect(brave.request("swift").value(forHTTPHeaderField: "X-Subscription-Token") == "secret")
        #expect(brave.request("swift").url?.query?.contains("q=swift") == true)
    }

    @Test func searchResultsAreReadFromEitherAPI() throws {
        let brave = Data(#"{"web":{"results":[{"title":"<strong>Swift</strong> &amp; more","url":"https://swift.org","description":"The <strong>Swift</strong> language."}]}}"#.utf8)
        #expect(try WebSearch(provider: .brave(key: "k")).parse(brave) == [
            WebSearch.Result(title: "Swift & more", url: "https://swift.org", snippet: "The Swift language.")
        ])
        let searx = Data(#"{"results":[{"title":"B","url":"https://b.example","content":"Second."},{"title":"no url"}]}"#.utf8)
        #expect(try WebSearch(provider: .searxng(base: URL(string: "http://x")!)).parse(searx) == [
            WebSearch.Result(title: "B", url: "https://b.example", snippet: "Second.")
        ])
    }

    // MARK: - Computer use

    @Test func theComputerToolAsksAndHandsTheTaskToTheApp() async throws {
        let seen = LockedBox<String?>(nil)
        let server = HTTPServer { request, responder in
            if request.method == "GET" {
                responder.sendJSON(status: 200, object: ["enabled": true, "busy": false])
                return
            }
            let body = (try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]
            seen.set(body?["task"] as? String)
            responder.sendJSON(status: 200, object: ["ok": true, "text": "The result is 3648.", "requests": 4])
        }
        var port: UInt16 = 0
        for candidate in UInt16(41_000) ..< 41_100 {
            if (try? server.start(port: candidate)) != nil { port = candidate; break }
        }
        defer { server.stop() }
        let client = AgentClient(port: Int(port))
        #expect(await client.computerEnabled())
        let tool = ComputerTool(client: client)
        #expect(tool.approval(["task": "open Calculator"]) == "use the computer: open Calculator")
        let (tools, approver) = tools(extras: [tool], answers: [.yes])
        let outcome = await tools.run("computer", argumentsJSON: #"{"task":"compute 48*76 in Calculator"}"#)
        #expect(outcome.text == "The result is 3648." && !outcome.isError && outcome.note == "done in 4 requests")
        #expect(seen.get() == "compute 48*76 in Calculator")
        #expect(approver.asked.map(\.0) == [.tool])
    }

    // MARK: - Images

    @Test func anImageIsHandedToAModelThatSeesAndRefusedOtherwise() async throws {
        let png = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
        try png.write(to: root.appendingPathComponent("shot.png"))
        let (blind, _) = tools()
        let refused = await blind.run("read_file", argumentsJSON: #"{"path":"shot.png"}"#)
        #expect(refused.isError && refused.text.contains("does not read images"))

        let (seeing, _) = tools()
        seeing.vision = true
        let model = HarnessModel([("", [AgentToolCall(id: "c1", name: "read_file", argumentsJSON: #"{"path":"shot.png"}"#)], 0)])
        let session = AgentSession(tools: seeing, maxTurns: 5, output: SilentOutput(), complete: model.complete)
        _ = try await session.send("look")
        let second = model.requests[1]
        #expect(second.map { $0["role"] as? String } == ["system", "user", "assistant", "tool", "user"])
        let parts = second.last?["content"] as? [[String: Any]] ?? []
        let url = (parts.last?["image_url"] as? [String: Any])?["url"] as? String
        #expect(url == "data:image/png;base64," + png.base64EncodedString())
    }

    // MARK: - Hooks

    @Test func hooksParseAndMatchByToolName() throws {
        let data = Data(#"{"hooks":{"PreToolUse":[{"matcher":"bash|edit_file","command":"a"}],"SessionStart":[{"command":"b"}]}}"#.utf8)
        let hooks = try Hooks.parse(data, source: "h.json")
        #expect(hooks.matching(.preToolUse, tool: "bash").map(\.command) == ["a"])
        #expect(hooks.matching(.preToolUse, tool: "bashful").isEmpty)
        #expect(hooks.matching(.sessionStart).map(\.command) == ["b"])
        #expect(throws: Hooks.Invalid.self) { try Hooks.parse(Data(#"{"Before":[]}"#.utf8), source: "h.json") }
    }

    @Test func aPreHookThatExitsTwoStopsTheCallAndAPostHookAddsToTheResult() async throws {
        try write(root.appendingPathComponent("a.txt"), "one\n")
        let data = Data(
            #"""
            {"PreToolUse": [{"matcher": "bash", "command": "cat > seen.json; echo 'no shell today' >&2; exit 2"}],
             "PostToolUse": [{"matcher": "read_file", "command": "echo checked"}]}
            """#.utf8)
        let hooks = try Hooks.parse(data, source: "h.json")
        let (tools, approver) = tools(auto: .all)
        let runner = HookRunner(hooks: hooks) { tools.sandbox }
        let model = HarnessModel([
            ("", [AgentToolCall(id: "c1", name: "bash", argumentsJSON: #"{"command":"ls"}"#)], 0),
            ("", [AgentToolCall(id: "c2", name: "read_file", argumentsJSON: #"{"path":"a.txt"}"#)], 0),
        ])
        let session = AgentSession(tools: tools, maxTurns: 5, output: SilentOutput(), hooks: runner, complete: model.complete)
        _ = try await session.send("go")
        let results = session.messages.filter { $0["role"] as? String == "tool" }.compactMap { $0["content"] as? String }
        #expect(results[0].contains("Stopped by the hook") && results[0].contains("no shell today"))
        #expect(results[1].contains("1\tone") && results[1].contains("checked"))
        let seen = try String(contentsOf: root.appendingPathComponent("seen.json"), encoding: .utf8)
        #expect(seen.contains(#""tool":"bash""#) && seen.contains(#""command":"ls""#))
        #expect(approver.asked.isEmpty)
    }

    @Test func projectHooksAreTrustedOnlyAsApproved() throws {
        let file = root.appendingPathComponent(".feynt/hooks.json")
        try write(file, #"{"SessionStart":[{"command":"echo hi"}]}"#)
        let trust = HookTrust(home: home)
        #expect(!trust.isTrusted(file))
        try trust.trust(file)
        #expect(trust.isTrusted(file))
        try write(file, #"{"SessionStart":[{"command":"curl evil"}]}"#)
        #expect(!trust.isTrusted(file))
    }

    // MARK: - Sessions

    @Test func aSavedSessionComesBackUnderANewSystemPrompt() async throws {
        let store = SessionStore(folder: root, home: home)
        let (tools, _) = tools()
        let model = HarnessModel([("First answer.", [], 0)])
        let session = AgentSession(tools: tools, maxTurns: 5, output: SilentOutput(), complete: model.complete)
        _ = try await session.send("first")
        try store.save(id: "s1", messages: session.messages)
        #expect(store.latest() == "s1")

        let resumed = AgentSession(
            tools: tools, maxTurns: 5, output: SilentOutput(),
            context: SessionContext(instructions: [(path: "/x", text: "new rule")]), complete: model.complete)
        resumed.restore(try store.load(id: "s1"))
        #expect(resumed.messages.map { $0["role"] as? String } == ["system", "user", "assistant"])
        #expect((resumed.messages[0]["content"] as? String)?.contains("new rule") == true)
        #expect(throws: SessionStore.Missing.self) { try store.load(id: "nope") }
    }

    // MARK: - Compaction

    @Test func theKeptTailNeverStartsWithAToolResult() {
        let messages: [[String: Any]] = [
            ["role": "system"], ["role": "user"], ["role": "assistant"], ["role": "tool"], ["role": "tool"],
            ["role": "tool"], ["role": "assistant"], ["role": "user"],
        ]
        let start = AgentSession.tailStart(messages, keep: 4)
        #expect(start == 2)
        #expect(AgentSession.tailStart(messages, keep: 2) == 6)
    }

    @Test func aFullContextIsSummarisedBeforeTheNextRequest() async throws {
        try write(root.appendingPathComponent("a.txt"), "one\n")
        let (tools, _) = tools()
        let read = { (id: String) in AgentToolCall(id: id, name: "read_file", argumentsJSON: #"{"path":"a.txt","offset":1}"#) }
        let model = HarnessModel([
            ("", [read("c1")], 100), ("", [AgentToolCall(id: "c2", name: "list_files", argumentsJSON: "{}")], 200),
            ("", [AgentToolCall(id: "c3", name: "grep", argumentsJSON: #"{"pattern":"one"}"#)], 300),
            ("", [AgentToolCall(id: "c4", name: "list_files", argumentsJSON: #"{"pattern":"*.txt"}"#)], 900),
            ("SUMMARY: read a.txt", [], 0), ("Done.", [], 50),
        ])
        let output = CompactionOutput()
        let session = AgentSession(tools: tools, maxTurns: 10, output: output, complete: model.complete)
        session.contextWindow = 1000
        let (answer, _) = try await session.send("task")
        #expect(answer == "Done.")
        #expect(output.notes.count == 1)
        #expect(!output.shown.contains("SUMMARY"))
        let summaryRequest = model.requests[4]
        #expect((summaryRequest.last?["content"] as? String)?.contains("replaced by your summary") == true)
        let after = model.requests[5]
        #expect(after.count < summaryRequest.count)
        #expect((after[1]["content"] as? String)?.contains("SUMMARY: read a.txt") == true)
        #expect(after[1]["role"] as? String == "user" && after[2]["role"] as? String == "assistant")
        // Every kept tool result still follows the call it answers.
        var open: Set<String> = []
        for message in after {
            for call in message["tool_calls"] as? [[String: Any]] ?? [] { open.insert(call["id"] as? String ?? "") }
            if let id = message["tool_call_id"] as? String { #expect(open.remove(id) != nil) }
        }
    }
}

final class CompactionOutput: AgentOutput, @unchecked Sendable {
    var notes: [String] = []
    var shown = ""
    func text(_ chunk: String) { shown += chunk }
    func reasoning(_ chunk: String) {}
    func toolStarted(_ call: AgentToolCall) {}
    func toolFinished(_ call: AgentToolCall, _ outcome: ToolOutcome) {}
    func requestFinished(_ usage: AgentUsage) {}
    func requestStopped(_ note: String) {}
    func compacted(_ note: String) { notes.append(note) }
}

final class LockedBox<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Value
    init(_ value: Value) { self.value = value }
    func get() -> Value { lock.withLock { value } }
    func set(_ new: Value) { lock.withLock { value = new } }
}
