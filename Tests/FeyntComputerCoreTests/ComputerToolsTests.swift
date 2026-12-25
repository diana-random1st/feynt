import XCTest
@testable import FeyntComputerCore

/// Computer-use commands sent as OpenAI tools: every call must become the action its command line stands
/// for, bad calls must reach the model as parse errors, and the history must carry the calls back.
final class ComputerToolsTests: XCTestCase {
    private func action(_ name: String, _ arguments: String) -> ParseResult? {
        ActionParser.parse(line: ComputerTools.commandLine(name: name, arguments: arguments))
    }

    func testEveryToolBecomesItsAction() {
        let cases: [(String, String, Action)] = [
            ("click", ##"{"target":"#12"}"##, .click(.element(12), button: .left, count: 1, modifiers: [])),
            ("click", ##"{"target":12,"clicks":2,"button":"right","modifiers":["cmd","shift"]}"##,
             .click(.element(12), button: .right, count: 2, modifiers: [.command, .shift])),
            ("click", ##"{"target":"640, 400","clicks":3}"##,
             .click(.point(CGPoint(x: 640, y: 400)), button: .left, count: 3, modifiers: [])),
            ("move", ##"{"target":"#3"}"##, .move(.element(3))),
            ("drag", ##"{"from":"#3","to":"#9"}"##, .drag(from: .element(3), to: .element(9))),
            ("scroll", ##"{"target":"#2","direction":"up","amount":4}"##, .scroll(.element(2), dx: 0, dy: -4)),
            ("scroll", ##"{"direction":"down"}"##, .scroll(nil, dx: 0, dy: 5)),
            ("type", ##"{"text":"58*39="}"##, .type("58*39=")),
            ("set", ##"{"target":"#7","text":"Sam"}"##, .set(.element(7), "Sam")),
            ("key", ##"{"keys":"cmd+shift+t enter"}"##,
             .key([KeyCombo(modifiers: [.command, .shift], key: "t"), KeyCombo(key: "return")])),
            ("key", ##"{"keys":["escape"]}"##, .key([KeyCombo(key: "escape")])),
            ("open", ##"{"app_or_url":"Calculator"}"##, .open("Calculator")),
            ("wait", ##"{"milliseconds":800}"##, .wait(milliseconds: 800)),
            ("look", "{}", .look(screenshot: false)),
            ("look", ##"{"screenshot":true}"##, .look(screenshot: true)),
            ("say", ##"{"text":"The result is 2262."}"##, .say("The result is 2262.")),
            ("confirm", ##"{"question":"Send the email to Sam?"}"##, .confirm("Send the email to Sam?")),
            ("circle", ##"{"target":"#4","label":"here","color":"red"}"##,
             .annotate(Annotation(kind: .circle, target: .element(4), label: "here", color: "red"))),
            ("arrow", ##"{"target":"#5"}"##, .annotate(Annotation(kind: .arrow, target: .element(5)))),
            ("box", ##"{"target":"#6"}"##, .annotate(Annotation(kind: .box, target: .element(6)))),
            ("highlight", ##"{"target":"#7"}"##, .annotate(Annotation(kind: .highlight, target: .element(7)))),
            ("note", ##"{"text":"Click here","target":"#8"}"##,
             .annotate(Annotation(kind: .note, target: .element(8), label: "Click here"))),
            ("clear", "{}", .clearAnnotations),
            ("done", "{}", .done),
        ]
        for (name, arguments, expected) in cases {
            XCTAssertEqual(action(name, arguments), .action(expected), "\(name) \(arguments)")
        }
    }

    func testEveryDefinedToolIsMapped() {
        let names = ComputerTools.definitions.compactMap { ($0["function"] as? [String: Any])?["name"] as? String }
        XCTAssertEqual(names.count, 19)
        for name in names {
            let line = ComputerTools.commandLine(name: name, arguments: "{}")
            if case let .invalid(_, reason) = ActionParser.parse(line: line) {
                XCTAssertFalse(reason.hasPrefix("unknown command"), "\(name) is not mapped: \(line)")
            }
        }
        XCTAssertTrue(JSONSerialization.isValidJSONObject(["tools": ComputerTools.definitions]))
    }

    func testTextSurvivesQuotingExactly() {
        let text = "He said \"hi\"\\ then\nnew line\tand «ёлка» 'x'"
        let arguments = String(data: try! JSONSerialization.data(withJSONObject: ["text": text]), encoding: .utf8)!
        XCTAssertEqual(action("type", arguments), .action(.type(text)))
    }

    func testBadCallsReachTheModelAsParseErrors() {
        for (name, arguments) in [("click", "{}"), ("click", "not json"), ("drag", ##"{"from":"#1"}"##),
                                  ("type", ##"{"text":""}"##), ("key", "{}"), ("fly", "{}")] {
            guard case .invalid = action(name, arguments) else {
                return XCTFail("\(name) \(arguments) → \(String(describing: action(name, arguments)))")
            }
        }
    }

    func testAssemblerReleasesACallAsSoonAsItIsWhole() {
        var assembler = ToolCallAssembler()
        XCTAssertEqual(assembler.feed(index: 0, id: "a", name: "click", arguments: ##"{"target":"#3"}"##),
                       HTTPToolCall(id: "a", name: "click", arguments: ##"{"target":"#3"}"##))
        XCTAssertNil(assembler.feed(index: 1, id: "b", name: "type", arguments: ##"{"text":""##))
        XCTAssertEqual(assembler.feed(index: 1, id: nil, name: nil, arguments: ##"hi"}"##),
                       HTTPToolCall(id: "b", name: "type", arguments: ##"{"text":"hi"}"##))
        XCTAssertNil(assembler.feed(index: 2, id: nil, name: "done", arguments: ""))
        XCTAssertEqual(assembler.finish(), [HTTPToolCall(id: "call_2", name: "done", arguments: "{}")])
        XCTAssertEqual(assembler.finish(), [])
    }

    func testToolsPromptAsksForCallsAndDropsTheTextExamples() {
        let prompt = SystemPrompt.build(assistant: "Feynt", tools: true)
        XCTAssertTrue(prompt.hasPrefix("You are Feynt,"))
        XCTAssertTrue(prompt.contains("calling the tools"))
        XCTAssertTrue(prompt.contains("# How to work"))
        XCTAssertTrue(prompt.contains("# Safety"))
        XCTAssertFalse(prompt.contains("# Examples"))
        XCTAssertFalse(prompt.contains("Every line you write is exactly one command"))
        XCTAssertEqual(SystemPrompt.build(assistant: "Feynt"), SystemPrompt.build(assistant: "Feynt", tools: false))
    }
}

@MainActor
final class ComputerToolsSessionTests: XCTestCase {
    private var server: StubServer!
    private var session: HTTPModelSession?
    private var events: [ClaudeEvent] = []

    override func setUp() async throws {
        server = StubServer()
        events = []
    }

    override func tearDown() async throws {
        session?.shutdown()
        session = nil
        server.unregister()
    }

    private func call(_ index: Int, _ id: String, _ name: String, _ arguments: String) -> String {
        OAI.chunk(["tool_calls": [["index": index, "id": id, "type": "function",
                                   "function": ["name": name, "arguments": arguments]]]])
    }

    private var results: [TurnResult] {
        events.compactMap { if case let .result(r) = $0 { return r } else { return nil } }
    }

    private var deltas: String {
        events.compactMap { if case let .textDelta(t) = $0 { return t } else { return nil } }.joined()
    }

    func testCopiesOfOneReplyLeaveTheHistory() async throws {
        var config = HTTPModelConfig(backend: .openAI, baseURL: URL(string: "http://127.0.0.1:19234/v1")!,
                                     model: "local", systemPrompt: SystemPrompt.build(tools: true))
        config.computerTools = true
        let session = HTTPModelSession(configProvider: { config }, urlSession: server.makeURLSession(),
                                       effortStore: .inMemoryOnly)
        session.retryPolicy = .none
        session.eventHandler = { [unowned self] in self.events.append($0) }
        self.session = session
        let targets = ["#2", "#5", "#5", "#5", "#7"]
        for (turn, target) in targets.enumerated() {
            server.enqueueChat(.sse(OAI.role + call(0, "c\(turn)", "click", "{\"target\":\"\(target)\"}")
                + OAI.finish("tool_calls") + OAI.done))
            try session.send(text: "screen \(turn)", imageJPEG: nil, priority: nil)
            await waitUntil("result \(turn)") { self.results.count == turn + 1 }
        }
        XCTAssertEqual(server.chatRequests[3].messages.filter { $0["role"] as? String == "user" }.count, 4,
                       "two copies are not a loop yet")
        let stuck = try XCTUnwrap(server.chatRequests.last)
        XCTAssertEqual(stuck.messages.filter { $0["role"] as? String == "user" }.map { $0["content"] as? String },
                       ["screen 0", "screen 1", "screen 4"])
        XCTAssertEqual(stuck.messages.compactMap { $0["tool_call_id"] as? String }, ["c0", "c3"])
    }

    func testAnEmptyReplyIsAskedAgainOnceWithoutThinking() async throws {
        var config = HTTPModelConfig(backend: .openAI, baseURL: URL(string: "http://127.0.0.1:19234/v1")!,
                                     model: "local", systemPrompt: SystemPrompt.build(tools: true))
        config.computerTools = true
        config.reasoningEffort = "low"
        let session = HTTPModelSession(configProvider: { config }, urlSession: server.makeURLSession(),
                                       effortStore: .inMemoryOnly)
        session.retryPolicy = .none
        session.eventHandler = { [unowned self] in self.events.append($0) }
        self.session = session
        let empty = OAI.role + OAI.finish("stop") + OAI.done
        server.enqueueChat(.sse(empty))
        server.enqueueChat(.sse(OAI.role + call(0, "c", "done", "{}") + OAI.finish("tool_calls") + OAI.done))
        server.enqueueChat(.sse(empty))
        server.enqueueChat(.sse(empty))
        try session.send(text: "screen", imageJPEG: nil, priority: nil)
        await waitUntil("result") { self.results.count == 1 }
        XCTAssertEqual(results.first?.isError, false)
        XCTAssertEqual(deltas, "done\n")
        XCTAssertEqual(server.chatRequests.map { $0.json["reasoning_effort"] as? String }, ["low", "none"])
        XCTAssertEqual(server.chatRequests[0].json["max_tokens"] as? Int, 2048)
        XCTAssertEqual(server.chatRequests[1].messages.count, 2, "the same question, not a new one")

        try session.send(text: "next", imageJPEG: nil, priority: nil)
        await waitUntil("second result") { self.results.count == 2 }
        XCTAssertEqual(results.last?.isError, true, "empty again: reported, not asked for ever")
    }

    func testAnAnswerStartingWithANumberIsSaid() {
        XCTAssertEqual(ActionParser.parse(line: "48 × 29 = 1392"), .prose("48 × 29 = 1392"))
    }

    func testScrollsAreNotCollapsed() {
        let scroll = HTTPChatMessage(role: .assistant, blocks: [.toolCall(HTTPToolCall(id: "s", name: "scroll", arguments: "{}"))])
        let history = [HTTPChatMessage.user([.text("a")]), scroll, .user([.text("b")]), scroll, .user([.text("c")]), scroll,
                       .user([.text("d")])]
        XCTAssertNil(HTTPModelHistory.collapsingRepeats(history))
    }

    func testToolCallsRunAsCommandLinesAndComeBackInTheHistory() async throws {
        var config = HTTPModelConfig(backend: .openAI, baseURL: URL(string: "http://127.0.0.1:19234/v1")!,
                                     model: "local", systemPrompt: SystemPrompt.build(tools: true))
        config.computerTools = true
        config.exampleUser = SystemPrompt.exampleUser
        config.exampleReply = SystemPrompt.exampleReply
        let session = HTTPModelSession(configProvider: { config }, urlSession: server.makeURLSession(),
                                       effortStore: .inMemoryOnly)
        session.retryPolicy = .none
        session.eventHandler = { [unowned self] in self.events.append($0) }
        self.session = session

        server.enqueueChat(.sse(OAI.role + OAI.text("Clearing first.") + call(0, "c1", "key", ##"{"keys":"escape"}"##)
            + call(1, "c2", "type", ##"{"text":"58*39="}"##) + call(2, "c3", "look", "{}")
            + OAI.finish("tool_calls") + OAI.done))
        server.enqueueChat(.sse(OAI.reply(["fine"])))

        try session.send(text: "compute 58*39", imageJPEG: nil, priority: nil)
        await waitUntil("first result") { self.results.count >= 1 }
        XCTAssertEqual(deltas, "Clearing first.\nkey escape\ntype \"58*39=\"\nlook\n")
        XCTAssertEqual(results.first?.isError, false)

        try session.send(text: "next screen", imageJPEG: nil, priority: nil)
        await waitUntil("second result") { self.results.count >= 2 }

        let first = try XCTUnwrap(server.chatRequests.first).json
        let tools = try XCTUnwrap(first["tools"] as? [[String: Any]])
        XCTAssertEqual(tools.count, 19)
        let firstMessages = try XCTUnwrap(server.chatRequests.first).messages
        XCTAssertEqual(firstMessages.map { $0["role"] as? String }, ["system", "user"], "no text-format example")

        let messages = try XCTUnwrap(server.chatRequests.last).messages
        XCTAssertEqual(messages.map { $0["role"] as? String }, ["system", "user", "assistant", "tool", "tool", "tool", "user"])
        let assistant = messages[2]
        XCTAssertEqual(assistant["content"] as? String, "Clearing first.")
        let calls = try XCTUnwrap(assistant["tool_calls"] as? [[String: Any]])
        XCTAssertEqual(calls.map { $0["id"] as? String }, ["c1", "c2", "c3"])
        XCTAssertEqual((calls[1]["function"] as? [String: Any])?["arguments"] as? String, ##"{"text":"58*39="}"##)
        XCTAssertEqual(messages[3...5].map { $0["tool_call_id"] as? String }, ["c1", "c2", "c3"])
        XCTAssertEqual(messages[3]["content"] as? String, ComputerTools.resultNote)
    }
}
