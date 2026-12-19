import Foundation
import Testing
@testable import Feynt

@Suite struct AnthropicMessagesTests {
    private func request(_ object: [String: Any]) throws -> AnthropicRequest {
        try AnthropicRequest(body: JSONSerialization.data(withJSONObject: object))
    }

    @Test func aToolLoopBecomesEngineTurns() throws {
        let parsed = try request([
            "model": "claude-sonnet-4-5", "max_tokens": 1000,
            "system": [["type": "text", "text": "Be brief.", "cache_control": ["type": "ephemeral"]]],
            "messages": [
                ["role": "user", "content": "List the files."],
                ["role": "assistant", "content": [
                    ["type": "thinking", "thinking": "use ls", "signature": "x"],
                    ["type": "text", "text": "Listing."],
                    ["type": "tool_use", "id": "toolu_1", "name": "bash", "input": ["command": "ls"]],
                ]],
                ["role": "user", "content": [
                    ["type": "tool_result", "tool_use_id": "toolu_1", "content": [["type": "text", "text": "a.txt"]]],
                    ["type": "text", "text": "Now count them."],
                ]],
            ],
            "tools": [
                ["name": "bash", "description": "Run a command",
                 "input_schema": ["type": "object", "properties": ["command": ["type": "string"]]]],
                ["type": "web_search_20250305", "name": "web_search"],
            ],
        ])
        #expect(parsed.turns.map(\.role) == [.system, .user, .assistant, .tool, .user])
        #expect(parsed.turns[0].content == "Be brief.")
        #expect(parsed.turns[2].content == "Listing.")
        #expect(parsed.turns[2].toolCalls == [EngineToolCall(id: "toolu_1", name: "bash", argumentsJSON: #"{"command":"ls"}"#)])
        #expect(parsed.turns[3].toolCallID == "toolu_1" && parsed.turns[3].toolName == "bash")
        #expect(parsed.turns[3].content == "a.txt")
        #expect(parsed.turns[4].content == "Now count them.")
        // Only the client tool; the server tool has no schema and nothing here would run it.
        #expect(parsed.tools?.count == 1)
        let function = parsed.tools?.first?["function"] as? [String: any Sendable]
        #expect(function?["name"] as? String == "bash")
        #expect(function?["parameters"] != nil)
        #expect(parsed.model == "claude-sonnet-4-5" && parsed.maxTokens == 1000 && !parsed.stream)
    }

    @Test func thinkingSettingsMapToEffort() throws {
        let base: [String: Any] = ["max_tokens": 10, "messages": [["role": "user", "content": "hi"]]]
        func with(_ extra: [String: Any]) throws -> AnthropicRequest {
            try request(base.merging(extra) { $1 })
        }
        let none = try with([:])
        #expect(none.thinking == nil && none.reasoningEffort == nil)
        let off = try with(["thinking": ["type": "disabled"]])
        #expect(off.thinking == false && off.reasoningEffort == nil)
        #expect(try with(["thinking": ["type": "enabled", "budget_tokens": 2048]]).reasoningEffort == "low")
        #expect(try with(["thinking": ["type": "enabled", "budget_tokens": 10000]]).reasoningEffort == "high")
        #expect(try with(["thinking": ["type": "enabled", "budget_tokens": 31999]]).reasoningEffort == "xhigh")
        let adaptive = try with(["thinking": ["type": "adaptive"], "output_config": ["effort": "max"]])
        #expect(adaptive.thinking == true && adaptive.reasoningEffort == "xhigh")
    }

    @Test func badRequestsSayWhy() {
        #expect(throws: AnthropicRequest.Invalid.self) { try request(["messages": []]) }
        #expect(throws: AnthropicRequest.Invalid.self) {
            try request(["messages": [["role": "tool", "content": "x"]]])
        }
        #expect(throws: AnthropicRequest.Invalid.self) {
            try request(["messages": [["role": "user", "content": [
                ["type": "image", "source": ["type": "url", "url": "http://127.0.0.1/x.png"]],
            ]]]])
        }
    }

    @Test func toolChoiceNoneOffersNoTools() throws {
        let parsed = try request([
            "max_tokens": 10, "messages": [["role": "user", "content": "hi"]],
            "tools": [["name": "bash", "input_schema": ["type": "object"]]],
            "tool_choice": ["type": "none"],
        ])
        #expect(parsed.tools == nil)
    }

    @Test func aStopSequenceSplitAcrossChunksIsNeverSent() {
        var scanner = StopSequenceScanner(["</answer>"])
        var sent = scanner.feed("The result is 4</ans")
        #expect(scanner.matched == nil)
        sent += scanner.feed("wer> and more")
        #expect(scanner.matched == "</answer>")
        #expect(sent == "The result is 4")
        #expect(scanner.feed("later") == "" && scanner.flush() == "")

        var plain = StopSequenceScanner(["STOP"])
        let text = plain.feed("no stop he") + plain.feed("re") + plain.flush()
        #expect(text == "no stop here" && plain.matched == nil)
    }

    private func names(_ events: [String]) -> [String] {
        events.compactMap { $0.split(separator: "\n").first.map { String($0.dropFirst("event: ".count)) } }
    }

    private func payload(_ event: String) -> [String: Any] {
        let line = event.split(separator: "\n")[1].dropFirst("data: ".count)
        return (try? JSONSerialization.jsonObject(with: Data(line.utf8))) as? [String: Any] ?? [:]
    }

    @Test func aStreamedReplyFollowsAnthropicsEventOrder() {
        var builder = AnthropicMessageBuilder(id: "msg_1", model: "claude-x")
        var events = builder.start()
        events += builder.reasoning("think")
        events += builder.reasoning("ing")
        events += builder.text("Hello")
        events += builder.text(" there")
        events += builder.toolUse(EngineToolCall(id: "toolu_9", name: "bash", argumentsJSON: #"{"command":"ls"}"#))
        let usage: [String: Any] = ["input_tokens": 3, "output_tokens": 5]
        events += builder.finish(stopReason: "tool_use", stopSequence: nil, usage: usage)
        #expect(names(events) == [
            "message_start", "ping",
            "content_block_start", "content_block_delta", "content_block_delta",
            "content_block_delta", "content_block_stop",
            "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
            "content_block_start", "content_block_delta", "content_block_stop",
            "message_delta", "message_stop",
        ])
        // The thinking block ends with its signature, before it stops.
        let signature = payload(events[5])["delta"] as? [String: Any]
        #expect(signature?["type"] as? String == "signature_delta")
        let indices = events.map { payload($0)["index"] as? Int }
        #expect(indices[2...6].allSatisfy { $0 == 0 })
        #expect(indices[7...10].allSatisfy { $0 == 1 })
        #expect(indices[11...13].allSatisfy { $0 == 2 })
        let json = payload(events[12])["delta"] as? [String: Any]
        #expect(json?["partial_json"] as? String == #"{"command":"ls"}"#)
        let delta = payload(events[14])["delta"] as? [String: Any]
        #expect(delta?["stop_reason"] as? String == "tool_use")

        let message = builder.message(stopReason: "tool_use", stopSequence: nil, usage: usage)
        let content = message["content"] as? [[String: Any]] ?? []
        #expect(content.map { $0["type"] as? String } == ["thinking", "text", "tool_use"])
        #expect(content[1]["text"] as? String == "Hello there")
        #expect((content[2]["input"] as? [String: Any])?["command"] as? String == "ls")
        #expect(message["model"] as? String == "claude-x")
    }
}
