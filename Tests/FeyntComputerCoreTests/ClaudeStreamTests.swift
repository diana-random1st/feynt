import XCTest
@testable import FeyntComputerCore

final class ClaudeStreamDecoderTests: XCTestCase {

    // Real CLI output samples.
    static let initLine = #"{"type":"system","subtype":"init","cwd":"/tmp","session_id":"6ed7f3c0-7eb0-40cf-8bf4-77ffb19644a4","tools":[],"mcp_servers":[],"model":"claude-haiku-5-5","permissionMode":"default","apiKeySource":"none"}"#
    static let deltaLine = #"{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"click #3\n"}}}"#
    static let syntheticLine = #"{"type":"assistant","message":{"id":"x","model":"<synthetic>","role":"assistant","content":[{"type":"text","text":"Not logged in · Please run /login"}],"stop_reason":"stop_sequence"}}"#
    static let authErrorResultLine = #"{"type":"result","subtype":"success","is_error":true,"duration_ms":161,"duration_api_ms":0,"result":"Not logged in · Please run /login","stop_reason":"stop_sequence","session_id":"e","total_cost_usd":0,"usage":{"input_tokens":0,"output_tokens":0,"cache_read_input_tokens":0},"terminal_reason":"api_error"}"#

    func testRealSamples() {
        XCTAssertEqual(ClaudeStreamDecoder.decode(line: Self.initLine),
                       .initialized(sessionID: "6ed7f3c0-7eb0-40cf-8bf4-77ffb19644a4", model: "claude-haiku-5-5"))
        XCTAssertEqual(ClaudeStreamDecoder.decode(line: Self.deltaLine), .textDelta("click #3\n"))
        XCTAssertEqual(ClaudeStreamDecoder.decode(line: Self.syntheticLine),
                       .assistant(text: "Not logged in · Please run /login", synthetic: true))
        guard case let .result(result)? = ClaudeStreamDecoder.decode(line: Self.authErrorResultLine) else {
            return XCTFail("expected a result")
        }
        XCTAssertTrue(result.isError)
        XCTAssertEqual(result.subtype, "success")
        XCTAssertEqual(result.text, "Not logged in · Please run /login")
        XCTAssertEqual(result.durationMs, 161)
        XCTAssertEqual(result.apiDurationMs, 0)
        XCTAssertEqual(result.costUSD, 0)
        XCTAssertEqual(result.inputTokens, 0)
        XCTAssertEqual(result.outputTokens, 0)
        XCTAssertEqual(result.cacheReadTokens, 0)
        XCTAssertEqual(result.terminalReason, "api_error")
        XCTAssertTrue(result.looksLikeAuthError)
    }

    func testStreamEvents() {
        XCTAssertEqual(ClaudeStreamDecoder.decode(line: #"{"type":"stream_event","event":{"type":"message_start","message":{}}}"#), .messageStart)
        XCTAssertEqual(ClaudeStreamDecoder.decode(line: #"{"type":"stream_event","event":{"type":"message_stop"}}"#), .messageStop)
        XCTAssertEqual(ClaudeStreamDecoder.decode(line: #"{"type":"stream_event","event":{"type":"content_block_start","index":0,"content_block":{"type":"thinking"}}}"#),
                       .blockStart(type: "thinking"))
        XCTAssertEqual(ClaudeStreamDecoder.decode(line: #"{"type":"stream_event","event":{"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"hm"}}}"#),
                       .other(type: "stream_event/content_block_delta"))
        XCTAssertEqual(ClaudeStreamDecoder.decode(line: #"{"type":"stream_event","event":{"type":"message_delta"}}"#),
                       .other(type: "stream_event/message_delta"))
    }

    func testAssistantJoinsTextBlocksOnly() {
        let line = #"{"type":"assistant","message":{"model":"claude-haiku-5-5","content":[{"type":"thinking","thinking":"x"},{"type":"text","text":"click #1\n"},{"type":"text","text":"done"}]}}"#
        XCTAssertEqual(ClaudeStreamDecoder.decode(line: line), .assistant(text: "click #1\ndone", synthetic: false))
    }

    func testSuccessResultAndErrorsArray() {
        let ok = #"{"type":"result","subtype":"success","is_error":false,"duration_ms":1200,"result":"done","total_cost_usd":0.0021,"usage":{"input_tokens":12,"output_tokens":3,"cache_read_input_tokens":900},"terminal_reason":"completed"}"#
        guard case let .result(r)? = ClaudeStreamDecoder.decode(line: ok) else { return XCTFail() }
        XCTAssertFalse(r.isError)
        XCTAssertEqual(r.costUSD ?? 0, 0.0021, accuracy: 1e-12)
        XCTAssertEqual(r.cacheReadTokens, 900)
        XCTAssertNil(r.cacheCreationTokens)
        XCTAssertEqual(r.conversationTokens, 915)
        XCTAssertFalse(r.looksLikeAuthError)
        let cached = #"{"type":"result","subtype":"success","is_error":false,"usage":{"input_tokens":5,"output_tokens":10,"cache_read_input_tokens":100,"cache_creation_input_tokens":2000}}"#
        guard case let .result(c)? = ClaudeStreamDecoder.decode(line: cached) else { return XCTFail() }
        XCTAssertEqual(c.cacheCreationTokens, 2000)
        XCTAssertEqual(c.conversationTokens, 2115)

        let interrupted = #"{"type":"result","subtype":"error_during_execution","errors":["aborted","by user"],"terminal_reason":"interrupted"}"#
        guard case let .result(i)? = ClaudeStreamDecoder.decode(line: interrupted) else { return XCTFail() }
        XCTAssertTrue(i.isError, "is_error falls back to the error_ subtype")
        XCTAssertEqual(i.text, "aborted; by user")
        XCTAssertEqual(i.terminalReason, "interrupted")
    }

    func testControlMessages() {
        XCTAssertEqual(ClaudeStreamDecoder.decode(line: #"{"type":"control_response","response":{"subtype":"success","request_id":"r1"}}"#),
                       .controlResponse(requestID: "r1", success: true, error: nil))
        XCTAssertEqual(ClaudeStreamDecoder.decode(line: #"{"type":"control_response","response":{"subtype":"error","request_id":"r2","error":"nope"}}"#),
                       .controlResponse(requestID: "r2", success: false, error: "nope"))
        XCTAssertEqual(ClaudeStreamDecoder.decode(line: #"{"type":"control_request","request_id":"q1","request":{"subtype":"can_use_tool"}}"#),
                       .controlRequest(requestID: "q1", subtype: "can_use_tool"))
    }

    func testJunkAndUnknownLines() {
        XCTAssertNil(ClaudeStreamDecoder.decode(line: ""))
        XCTAssertNil(ClaudeStreamDecoder.decode(line: "   \n"))
        XCTAssertNil(ClaudeStreamDecoder.decode(line: "Warning: something"))
        XCTAssertNil(ClaudeStreamDecoder.decode(line: "[1,2,3]"))
        XCTAssertNil(ClaudeStreamDecoder.decode(line: #"{"no_type":1}"#))
        XCTAssertEqual(ClaudeStreamDecoder.decode(line: #"{"type":"rate_limit_event"}"#), .other(type: "rate_limit_event"))
        XCTAssertEqual(ClaudeStreamDecoder.decode(line: #"{"type":"system","subtype":"status"}"#), .other(type: "system/status"))
    }
}

final class ClaudeStreamEncoderTests: XCTestCase {

    private func json(_ line: String) throws -> [String: Any] {
        XCTAssertTrue(line.hasSuffix("\n"))
        XCTAssertEqual(line.filter { $0 == "\n" }.count, 1, "exactly one line")
        return try XCTUnwrap(JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
    }

    func testTextMessage() throws {
        let obj = try json(ClaudeStreamEncoder.userMessage(text: "line one\nline \"two\""))
        XCTAssertEqual(obj["type"] as? String, "user")
        XCTAssertTrue(obj["parent_tool_use_id"] is NSNull)
        XCTAssertNil(obj["priority"])
        let message = try XCTUnwrap(obj["message"] as? [String: Any])
        XCTAssertEqual(message["role"] as? String, "user")
        let content = try XCTUnwrap(message["content"] as? [[String: Any]])
        XCTAssertEqual(content.count, 1)
        XCTAssertEqual(content[0]["type"] as? String, "text")
        XCTAssertEqual(content[0]["text"] as? String, "line one\nline \"two\"")
    }

    func testImageGoesFirstAndPriority() throws {
        let jpeg = Data([0xFF, 0xD8, 0xFF, 0xE0, 0x00])
        let obj = try json(ClaudeStreamEncoder.userMessage(text: "look", imageJPEG: jpeg, priority: .now))
        XCTAssertEqual(obj["priority"] as? String, "now")
        let content = try XCTUnwrap((obj["message"] as? [String: Any])?["content"] as? [[String: Any]])
        XCTAssertEqual(content.map { $0["type"] as? String }, ["image", "text"])
        let source = try XCTUnwrap(content[0]["source"] as? [String: Any])
        XCTAssertEqual(source["type"] as? String, "base64")
        XCTAssertEqual(source["media_type"] as? String, "image/jpeg")
        XCTAssertEqual(source["data"] as? String, jpeg.base64EncodedString())
    }

    func testControlLines() throws {
        let interrupt = try json(ClaudeStreamEncoder.interrupt(requestID: "abc"))
        XCTAssertEqual(interrupt["type"] as? String, "control_request")
        XCTAssertEqual(interrupt["request_id"] as? String, "abc")
        XCTAssertEqual((interrupt["request"] as? [String: Any])?["subtype"] as? String, "interrupt")

        let declined = try json(ClaudeStreamEncoder.controlError(requestID: "q1", message: "no tools"))
        XCTAssertEqual(declined["type"] as? String, "control_response")
        let response = try XCTUnwrap(declined["response"] as? [String: Any])
        XCTAssertEqual(response["subtype"] as? String, "error")
        XCTAssertEqual(response["request_id"] as? String, "q1")
        XCTAssertEqual(response["error"] as? String, "no tools")
    }

    func testRoundTripThroughDecoderForControlResponse() {
        let line = ClaudeStreamEncoder.controlError(requestID: "q9", message: "x")
        XCTAssertEqual(ClaudeStreamDecoder.decode(line: line), .controlResponse(requestID: "q9", success: false, error: "x"))
    }
}

final class ClaudeLaunchConfigTests: XCTestCase {

    func testArguments() {
        let config = ClaudeLaunchConfig(executablePath: "/x/claude", model: "haiku", effort: "low",
                                        systemPrompt: "PROMPT", workingDirectory: "/tmp", extraArguments: ["--debug"])
        let args = config.arguments()
        func value(after flag: String) -> String? {
            guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
            return args[i + 1]
        }
        XCTAssertEqual(args.first, "-p")
        XCTAssertEqual(value(after: "--input-format"), "stream-json")
        XCTAssertEqual(value(after: "--output-format"), "stream-json")
        XCTAssertTrue(args.contains("--include-partial-messages"))
        XCTAssertTrue(args.contains("--verbose"))
        XCTAssertEqual(value(after: "--model"), "haiku")
        XCTAssertEqual(value(after: "--effort"), "low")
        XCTAssertEqual(value(after: "--tools"), "")
        XCTAssertEqual(value(after: "--system-prompt"), "PROMPT")
        XCTAssertTrue(args.contains("--no-session-persistence"))
        XCTAssertEqual(args.last, "--debug")
    }

    func testSanitizedEnvironment() {
        let env = ClaudeLaunchConfig.sanitizedEnvironment([
            "HOME": "/Users/me", "PATH": "/usr/bin:/bin", "CLAUDECODE": "1", "CLAUDE_CODE_ENTRYPOINT": "cli",
            "CLAUDE_AGENT_SDK_VERSION": "1", "CLAUDE_EFFORT": "max", "ANTHROPIC_API_KEY": "k", "LANG": "en_US.UTF-8",
        ])
        XCTAssertNil(env["CLAUDECODE"])
        XCTAssertNil(env["CLAUDE_CODE_ENTRYPOINT"])
        XCTAssertNil(env["CLAUDE_AGENT_SDK_VERSION"])
        XCTAssertNil(env["CLAUDE_EFFORT"])
        XCTAssertEqual(env["ANTHROPIC_API_KEY"], "k")
        XCTAssertEqual(env["LANG"], "en_US.UTF-8")
        // A parent session's own variables go; the user's provider and credentials stay.
        let provider = ClaudeLaunchConfig.sanitizedEnvironment([
            "CLAUDE_CODE_SESSION_ID": "s", "CLAUDE_CODE_SSE_PORT": "1234", "CLAUDE_CODE_USE_BEDROCK": "1",
            "CLAUDE_CODE_USE_VERTEX": "1", "CLAUDE_CODE_SKIP_BEDROCK_AUTH": "1", "CLAUDE_CODE_OAUTH_TOKEN": "t",
            "CLAUDE_CODE_CLIENT_CERT": "/c.pem", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "AWS_REGION": "us-east-1",
        ])
        XCTAssertNil(provider["CLAUDE_CODE_SESSION_ID"])
        XCTAssertNil(provider["CLAUDE_CODE_SSE_PORT"])
        for key in ["CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_SKIP_BEDROCK_AUTH",
                    "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_CLIENT_CERT", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "AWS_REGION"] {
            XCTAssertNotNil(provider[key], key)
        }
        XCTAssertEqual(env["PATH"], "/Users/me/.local/bin:/Users/me/.claude/local:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin")
        // No duplicates when PATH already has them.
        let again = ClaudeLaunchConfig.sanitizedEnvironment(["HOME": "/h", "PATH": "/opt/homebrew/bin:/usr/bin"])
        XCTAssertEqual(again["PATH"], "/h/.local/bin:/h/.claude/local:/usr/local/bin:/opt/homebrew/bin:/usr/bin")
    }

    func testSystemPromptAndTurnMessages() {
        XCTAssertEqual(SystemPrompt.build(assistant: "Diana"), SystemPrompt.base)
        XCTAssertEqual(SystemPrompt.build(customInstructions: "  \n ", assistant: "Diana"), SystemPrompt.base)
        XCTAssertTrue(SystemPrompt.build(assistant: "Feynt").hasPrefix("You are Feynt,"))
        XCTAssertTrue(SystemPrompt.build(customInstructions: "Be brief").hasSuffix("# The user's preferences\nBe brief"))
        XCTAssertEqual(TurnMessage.task("go", observation: "<screen/>"), "<screen/>\n\n<user>go</user>")
        let steer = TurnMessage.steer("stop", observation: "<s/>")
        XCTAssertTrue(steer.contains("New instruction while you were working"))
        XCTAssertTrue(steer.hasSuffix("\n<user>stop</user>"))
        XCTAssertTrue(SystemPrompt.base.contains("inside <user> tags"))
        XCTAssertTrue(SystemPrompt.base.contains("key shift+enter"))
        XCTAssertTrue(TurnMessage.continuation(observation: "<s/>").hasPrefix("<s/>\n\nContinue the task."))
        let reminder = TurnMessage.formatReminder(observation: "<s/>", problems: ["a", "b", "c", "d"])
        XCTAssertTrue(reminder.contains("(a; b; c)"))
        XCTAssertFalse(reminder.contains("d)"))
    }
}

final class ClaudeLineSplitterTests: XCTestCase {

    private func feed(_ splitter: inout ClaudeLineSplitter, _ s: String) -> [String] {
        Array(s.utf8).withUnsafeBytes { splitter.append($0) }
    }

    func testSplitsAcrossChunksAndStripsCR() {
        var splitter = ClaudeLineSplitter()
        XCTAssertEqual(feed(&splitter, "{\"a\":1}\n{\"b\""), ["{\"a\":1}"])
        XCTAssertEqual(feed(&splitter, ":2}\r\n\n"), ["{\"b\":2}"])
        XCTAssertEqual(feed(&splitter, "tail"), [])
        XCTAssertEqual(splitter.finish(), "tail")
        XCTAssertNil(splitter.finish())
    }

    func testMultiByteCharactersSplitAcrossChunks() {
        var splitter = ClaudeLineSplitter()
        let bytes = Array("héllo · wörld\n".utf8)
        var lines: [String] = []
        for b in bytes { lines += [b].withUnsafeBytes { splitter.append($0) } }
        XCTAssertEqual(lines, ["héllo · wörld"])
    }

    func testLargeLineInManySmallChunks() {
        var splitter = ClaudeLineSplitter()
        let big = String(repeating: "x", count: 3 * 1024 * 1024)
        let data = Array((big + "\nnext\n").utf8)
        var lines: [String] = []
        var i = 0
        while i < data.count {
            let end = min(i + 4096, data.count)
            lines += data[i..<end].withUnsafeBytes { splitter.append($0) }
            i = end
        }
        XCTAssertEqual(lines.count, 2)
        XCTAssertEqual(lines.first?.utf8.count, big.utf8.count)
        XCTAssertEqual(lines.last, "next")
    }
}
