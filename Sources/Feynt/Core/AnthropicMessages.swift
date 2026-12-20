import Foundation
import FeyntAgent

// @s5d:component comp.anthropic-messages-api
/// Anthropic's Messages API (`POST /v1/messages`) on the engine behind the OpenAI route, so
/// Claude Code (`ANTHROPIC_BASE_URL`) and the Anthropic SDKs reach the local model without a
/// translating proxy. Only the wire format differs: the request becomes the same
/// ``EngineTurn`` list and ``GenerationOptions``, and the reply is built from the same
/// ``EngineEvent`` stream, so the prefix cache, the tool-call parser and the generation gate
/// are shared with `/v1/chat/completions`.
struct AnthropicRequest {
    struct Invalid: Error {
        let message: String
        init(_ message: String) { self.message = message }
    }

    let turns: [EngineTurn]
    let maxTokens: Int
    let temperature: Float
    let stream: Bool
    /// Nil when the request does not say, so the app's default applies.
    let thinking: Bool?
    let reasoningEffort: String?
    let model: String?
    /// Client tools in the OpenAI shape the chat templates read.
    let tools: [[String: any Sendable]]?
    let stopSequences: [String]

    init(body: Data) throws {
        guard let root = try? JSONSerialization.jsonObject(with: body) as? [String: Any] else {
            throw Invalid("the body is not a JSON object")
        }
        guard let messages = root["messages"] as? [[String: Any]], !messages.isEmpty else {
            throw Invalid("messages: expected a non-empty array")
        }
        var turns: [EngineTurn] = []
        if let system = Self.text(from: root["system"]), !system.isEmpty {
            turns.append(EngineTurn(role: .system, content: system))
        }
        // A tool_result names only the call's id; the chat template wants the tool's name too.
        var toolNames: [String: String] = [:]
        for message in messages {
            let blocks = Self.blocks(message["content"])
            switch message["role"] as? String {
            case "assistant":
                var text: [String] = []
                var calls: [EngineToolCall] = []
                for block in blocks {
                    switch block["type"] as? String {
                    case "text":
                        text.append(block["text"] as? String ?? "")
                    case "tool_use":
                        let id = block["id"] as? String ?? "toolu_\(UUID().uuidString.prefix(24))"
                        let name = block["name"] as? String ?? ""
                        toolNames[id] = name
                        calls.append(EngineToolCall(
                            id: id, name: name, argumentsJSON: Self.json(block["input"] ?? [String: Any]())))
                    default:
                        // Thinking blocks come back with their signatures; the chat template
                        // drops earlier reasoning anyway, so they are not replayed.
                        break
                    }
                }
                if !text.isEmpty || !calls.isEmpty {
                    turns.append(EngineTurn(role: .assistant, content: text.joined(), toolCalls: calls))
                }
            case "user":
                var text: [String] = []
                var images: [Data] = []
                for block in blocks {
                    switch block["type"] as? String {
                    case "text":
                        text.append(block["text"] as? String ?? "")
                    case "image":
                        images.append(try Self.image(block))
                    case "tool_result":
                        let id = block["tool_use_id"] as? String
                        var content = Self.text(from: block["content"]) ?? ""
                        if block["is_error"] as? Bool == true { content = "Error: " + content }
                        turns.append(EngineTurn(
                            role: .tool, content: content, toolCallID: id,
                            toolName: id.flatMap { toolNames[$0] }))
                    default:
                        break
                    }
                }
                if !text.isEmpty || !images.isEmpty {
                    turns.append(EngineTurn(role: .user, content: text.joined(separator: "\n"), images: images))
                }
            default:
                throw Invalid("messages: role must be user or assistant")
            }
        }
        guard turns.contains(where: { $0.role != .system }) else {
            throw Invalid("messages: no text, image or tool result to answer")
        }
        self.turns = turns

        maxTokens = root["max_tokens"] as? Int ?? 4096
        // Greedy unless asked otherwise, as on the OpenAI route: the speculative loop
        // verifies greedily.
        temperature = (root["temperature"] as? NSNumber).map { $0.floatValue } ?? 0
        stream = root["stream"] as? Bool ?? false
        model = root["model"] as? String

        let config = root["thinking"] as? [String: Any]
        var effort = GenerationOptions.effort((root["output_config"] as? [String: Any])?["effort"] as? String)
        var thinking: Bool?
        switch config?["type"] as? String {
        case "disabled":
            thinking = false
            effort = nil
        case "enabled":
            thinking = true
            effort = effort ?? Self.effort(budget: config?["budget_tokens"] as? Int)
        case "adaptive":
            thinking = true
        default:
            thinking = effort.map { _ in true }
        }
        if effort == "off" {
            thinking = false
            effort = nil
        }
        self.thinking = thinking
        reasoningEffort = effort

        let choice = (root["tool_choice"] as? [String: Any])?["type"] as? String
        // Server tools (web search, code execution) carry a `type` and no schema: Anthropic
        // runs those itself, and here nothing would, so they are not offered to the model.
        let declared = (root["tools"] as? [[String: Any]] ?? []).compactMap { tool -> [String: any Sendable]? in
            guard let name = tool["name"] as? String,
                let schema = tool["input_schema"] as? [String: any Sendable]
            else { return nil }
            var function: [String: any Sendable] = ["name": name, "parameters": schema]
            if let description = tool["description"] as? String { function["description"] = description }
            return ["type": "function", "function": function]
        }
        tools = declared.isEmpty || choice == "none" ? nil : declared
        stopSequences = (root["stop_sequences"] as? [String] ?? []).filter { !$0.isEmpty }
    }

    /// Anthropic sizes thinking in tokens, Qwen4's template in levels. The bounds follow the
    /// budgets clients send for "think", "think hard" and beyond.
    static func effort(budget: Int?) -> String? {
        guard let budget else { return nil }
        if budget <= 4096 { return "low" }
        if budget <= 16384 { return "high" }
        return "xhigh"
    }

    /// Content as a list of blocks: a bare string is one text block.
    private static func blocks(_ content: Any?) -> [[String: Any]] {
        if let text = content as? String { return [["type": "text", "text": text]] }
        return content as? [[String: Any]] ?? []
    }

    /// The text of a string or of a block list's text blocks; nil when there is none.
    static func text(from content: Any?) -> String? {
        if let text = content as? String { return text }
        guard let blocks = content as? [[String: Any]] else { return nil }
        let pieces = blocks.compactMap { $0["type"] as? String == "text" ? $0["text"] as? String : nil }
        return pieces.isEmpty ? nil : pieces.joined(separator: "\n")
    }

    /// Inline images only, as on the OpenAI route: fetching a URL a client names would let
    /// it reach whatever that URL points at.
    private static func image(_ block: [String: Any]) throws -> Data {
        let source = block["source"] as? [String: Any] ?? [:]
        guard source["type"] as? String == "base64", let data = source["data"] as? String else {
            throw Invalid("image: only base64 sources are accepted; Feynt does not fetch image URLs")
        }
        do {
            return try ImageInput.decode(base64: data)
        } catch {
            throw Invalid("image: \(error.localizedDescription)")
        }
    }

    private static func json(_ value: Any) -> String {
        guard JSONSerialization.isValidJSONObject(value),
            let data = try? JSONSerialization.data(withJSONObject: value, options: [.sortedKeys]),
            let text = String(data: data, encoding: .utf8)
        else { return "{}" }
        return text
    }
}

/// Holds back the tail of the text that could still become a stop sequence, so a client
/// never receives the start of one. The engine has no stop strings of its own.
struct StopSequenceScanner {
    let sequences: [String]
    private var held = ""
    private(set) var matched: String?

    init(_ sequences: [String]) { self.sequences = sequences }

    /// The text that is safe to send; empty after a match.
    mutating func feed(_ chunk: String) -> String {
        guard matched == nil else { return "" }
        guard !sequences.isEmpty else { return chunk }
        held += chunk
        var earliest: (range: Range<String.Index>, sequence: String)?
        for sequence in sequences {
            if let range = held.range(of: sequence),
                earliest.map({ range.lowerBound < $0.range.lowerBound }) ?? true
            {
                earliest = (range, sequence)
            }
        }
        if let earliest {
            matched = earliest.sequence
            defer { held = "" }
            return String(held[..<earliest.range.lowerBound])
        }
        let keep = min(held.count, (sequences.map(\.count).max() ?? 1) - 1)
        let cut = held.index(held.endIndex, offsetBy: -keep)
        defer { held = String(held[cut...]) }
        return String(held[..<cut])
    }

    /// What was held back, once the reply ended without a match.
    mutating func flush() -> String {
        defer { held = "" }
        return matched == nil ? held : ""
    }
}

/// Builds one assistant message from engine events: the server-sent events of a streamed
/// reply as it goes, and the content blocks of a whole one at the end.
struct AnthropicMessageBuilder {
    private enum Block {
        case text(String)
        case thinking(String)
        case toolUse(EngineToolCall)
    }

    let id: String
    let model: String
    private var blocks: [Block] = []
    /// Whether the last block is still open for deltas.
    private var open = false

    init(id: String = "msg_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(24))", model: String) {
        self.id = id
        self.model = model
    }

    /// Thinking blocks carry a signature that clients send back with the block; there is
    /// nothing to verify here, so it only has to be present.
    static let signature = "feynt"

    var hasToolUse: Bool {
        blocks.contains { if case .toolUse = $0 { return true } else { return false } }
    }

    func start() -> [String] {
        [
            Self.event("message_start", [
                "type": "message_start",
                "message": [
                    "id": id, "type": "message", "role": "assistant", "model": model,
                    "content": [Any](), "stop_reason": NSNull(), "stop_sequence": NSNull(),
                    "usage": ["input_tokens": 0, "output_tokens": 0],
                ] as [String: Any],
            ]),
            Self.event("ping", ["type": "ping"]),
        ]
    }

    mutating func text(_ chunk: String) -> [String] {
        guard !chunk.isEmpty else { return [] }
        var events: [String] = []
        if case .text(let sofar) = blocks.last, open {
            blocks[blocks.count - 1] = .text(sofar + chunk)
        } else {
            events += close()
            blocks.append(.text(chunk))
            open = true
            events.append(startEvent(["type": "text", "text": ""]))
        }
        events.append(delta(["type": "text_delta", "text": chunk]))
        return events
    }

    mutating func reasoning(_ chunk: String) -> [String] {
        guard !chunk.isEmpty else { return [] }
        var events: [String] = []
        if case .thinking(let sofar) = blocks.last, open {
            blocks[blocks.count - 1] = .thinking(sofar + chunk)
        } else {
            events += close()
            blocks.append(.thinking(chunk))
            open = true
            events.append(startEvent(["type": "thinking", "thinking": "", "signature": ""]))
        }
        events.append(delta(["type": "thinking_delta", "thinking": chunk]))
        return events
    }

    /// A call arrives whole, so it streams as one block with its input in a single delta.
    mutating func toolUse(_ call: EngineToolCall) -> [String] {
        var events = close()
        blocks.append(.toolUse(call))
        events.append(startEvent([
            "type": "tool_use", "id": call.id, "name": call.name, "input": [String: Any](),
        ]))
        events.append(delta(["type": "input_json_delta", "partial_json": call.argumentsJSON]))
        events.append(Self.event("content_block_stop", ["type": "content_block_stop", "index": blocks.count - 1]))
        return events
    }

    mutating func finish(stopReason: String, stopSequence: String?, usage: [String: Any]) -> [String] {
        var events = close()
        events.append(Self.event("message_delta", [
            "type": "message_delta",
            "delta": ["stop_reason": stopReason, "stop_sequence": stopSequence as Any? ?? NSNull()],
            "usage": usage,
        ]))
        events.append(Self.event("message_stop", ["type": "message_stop"]))
        return events
    }

    func message(stopReason: String, stopSequence: String?, usage: [String: Any]) -> [String: Any] {
        [
            "id": id, "type": "message", "role": "assistant", "model": model,
            "content": blocks.map(Self.json),
            "stop_reason": stopReason, "stop_sequence": stopSequence as Any? ?? NSNull(),
            "usage": usage,
        ]
    }

    private mutating func close() -> [String] {
        guard open else { return [] }
        open = false
        var events: [String] = []
        if case .thinking = blocks.last {
            events.append(delta(["type": "signature_delta", "signature": Self.signature]))
        }
        events.append(Self.event("content_block_stop", ["type": "content_block_stop", "index": blocks.count - 1]))
        return events
    }

    private func startEvent(_ block: [String: Any]) -> String {
        Self.event("content_block_start", [
            "type": "content_block_start", "index": blocks.count - 1, "content_block": block,
        ])
    }

    private func delta(_ delta: [String: Any]) -> String {
        Self.event("content_block_delta", [
            "type": "content_block_delta", "index": blocks.count - 1, "delta": delta,
        ])
    }

    private static func json(_ block: Block) -> [String: Any] {
        switch block {
        case .text(let text):
            return ["type": "text", "text": text]
        case .thinking(let thinking):
            return ["type": "thinking", "thinking": thinking, "signature": signature]
        case .toolUse(let call):
            let input = call.argumentsJSON.data(using: .utf8)
                .flatMap { try? JSONSerialization.jsonObject(with: $0) } ?? [String: Any]()
            return ["type": "tool_use", "id": call.id, "name": call.name, "input": input]
        }
    }

    static func event(_ name: String, _ payload: [String: Any]) -> String {
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
            let json = String(data: data, encoding: .utf8)
        else { return "" }
        return "event: \(name)\ndata: \(json)\n\n"
    }
}

extension APIServer {
    /// Anthropic's error envelope, which its SDKs parse into typed errors.
    func sendAnthropicError(_ responder: HTTPResponder, status: Int, type: String, _ message: String) {
        responder.sendJSON(
            status: status,
            object: ["type": "error", "error": ["type": type, "message": message]])
    }

    /// Clients name Claude models; any name this server does not know is the selected
    /// model, since a client like Claude Code cannot be told to ask for a local one.
    private func anthropicModel(_ name: String?) -> ModelSpec {
        resolveModel(name) ?? settings.selectedModel
    }

    func handleMessages(_ request: HTTPRequest, _ responder: HTTPResponder) {
        let parsed: AnthropicRequest
        do {
            parsed = try AnthropicRequest(body: request.body)
        } catch {
            let message = (error as? AnthropicRequest.Invalid)?.message ?? error.localizedDescription
            sendAnthropicError(responder, status: 400, type: "invalid_request_error", message)
            return
        }
        let spec = anthropicModel(parsed.model)
        guard engine.isInstalled(spec) else {
            sendAnthropicError(responder, status: 404, type: "not_found_error", "\(spec.title) is not downloaded")
            return
        }
        countRequest()
        let task = Task { [weak self] in
            guard let self else { return }
            await self.gate.acquire()
            defer { Task { await self.gate.release() } }
            await self.runMessages(parsed, spec: spec, responder: responder)
        }
        responder.onPeerClosed = { task.cancel() }
    }

    /// An estimate, about four characters a token: the exact count needs the chat template
    /// and the tokenizer inside the engine, and clients use this number to budget context,
    /// not to bill.
    func handleCountTokens(_ request: HTTPRequest, _ responder: HTTPResponder) {
        do {
            let parsed = try AnthropicRequest(body: request.body)
            var characters = parsed.turns.reduce(0) { sum, turn in
                sum + turn.content.count + turn.toolCalls.reduce(0) { $0 + $1.name.count + $1.argumentsJSON.count }
            }
            if let tools = parsed.tools,
                let data = try? JSONSerialization.data(withJSONObject: tools)
            {
                characters += data.count
            }
            responder.sendJSON(status: 200, object: ["input_tokens": max(1, characters / 4)])
        } catch {
            let message = (error as? AnthropicRequest.Invalid)?.message ?? error.localizedDescription
            sendAnthropicError(responder, status: 400, type: "invalid_request_error", message)
        }
    }

    private func runMessages(_ request: AnthropicRequest, spec: ModelSpec, responder: HTTPResponder) async {
        guard await engine.ensureLoaded(spec) else {
            sendAnthropicError(responder, status: 503, type: "overloaded_error", "no model loaded")
            return
        }
        var options = GenerationOptions(
            maxTokens: request.maxTokens, temperature: request.temperature,
            thinking: request.thinking ?? settings.thinkingByDefault, tools: request.tools)
        options.reasoningEffort = request.reasoningEffort

        let stream: AsyncStream<EngineEvent>
        do {
            stream = try await engine.generate(turns: request.turns, options: options)
        } catch {
            sendAnthropicError(responder, status: 400, type: "invalid_request_error", error.localizedDescription)
            return
        }

        // The name the client sent, which is the one it checks the reply against.
        var builder = AnthropicMessageBuilder(model: request.model ?? spec.repo)
        var scanner = StopSequenceScanner(request.stopSequences)
        var stats: GenerationStats?
        let write: ([String]) -> Void = { events in
            guard request.stream else { return }
            for event in events { responder.writeEvent(event) }
        }
        if request.stream {
            responder.beginEventStream()
            write(builder.start())
        }

        events: for await event in stream {
            switch event {
            case .text(let chunk):
                write(builder.text(scanner.feed(chunk)))
                // Leaving the loop ends the stream, which cancels the generation.
                if scanner.matched != nil { break events }
            case .reasoning(let chunk):
                write(builder.reasoning(chunk))
            case .toolCall(let call):
                write(builder.text(scanner.flush()))
                write(builder.toolUse(call))
            case .finished(let value):
                stats = value
            }
        }
        write(builder.text(scanner.flush()))
        recordGeneration(stats)

        let stopReason: String
        if scanner.matched != nil {
            stopReason = "stop_sequence"
        } else if builder.hasToolUse {
            stopReason = "tool_use"
        } else if let stats, stats.generatedTokens >= request.maxTokens {
            stopReason = "max_tokens"
        } else {
            stopReason = "end_turn"
        }
        let prompt = stats?.promptTokens ?? 0
        let cached = stats?.cachedPromptTokens ?? 0
        // Anthropic counts cache reads apart from `input_tokens`, which is what was prefilled.
        let usage: [String: Any] = [
            "input_tokens": max(0, prompt - cached),
            "cache_read_input_tokens": cached,
            "cache_creation_input_tokens": 0,
            "output_tokens": stats?.generatedTokens ?? 0,
        ]
        if request.stream {
            write(builder.finish(stopReason: stopReason, stopSequence: scanner.matched, usage: usage))
            responder.finish()
        } else {
            responder.sendJSON(
                status: 200,
                object: builder.message(stopReason: stopReason, stopSequence: scanner.matched, usage: usage))
        }
    }
}
