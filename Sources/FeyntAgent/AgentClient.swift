import Foundation

// @s5d:component comp.agent-cli

/// A tool call the model made, whole.
public struct AgentToolCall: Sendable, Equatable {
    public let id: String
    public let name: String
    public let argumentsJSON: String
}

public struct AgentUsage: Sendable, Equatable {
    public var promptTokens = 0
    public var cachedTokens = 0
    public var completionTokens = 0
    /// What the server measured: the prefill of the uncached part, and the decode rate.
    public var prefillMilliseconds = 0.0
    public var tokensPerSecond = 0.0
    /// The reply stopped because `max_tokens` was exhausted (`finish_reason == "length"`, or
    /// `completion_tokens >= maxTokens` without tool calls on servers that still report `"stop"`).
    public var reachedLimit = false

    public init() {}
}

public enum AgentEvent: Sendable {
    case text(String)
    case reasoning(String)
    /// The reply is over: the calls it asked for, and what it cost.
    case finished([AgentToolCall], AgentUsage)
}

/// The running app's OpenAI-compatible API, as much of it as the agent uses.
public struct AgentClient: Sendable {
    public let base: URL
    private let session: URLSession

    public struct Failure: LocalizedError {
        public let message: String
        public var errorDescription: String? { message }
    }

    public init(port: Int) {
        base = URL(string: "http://127.0.0.1:\(port)")!
        let configuration = URLSessionConfiguration.ephemeral
        // A long prompt is prefilled before the first byte comes back.
        configuration.timeoutIntervalForRequest = 900
        configuration.timeoutIntervalForResource = 3600
        session = URLSession(configuration: configuration)
    }

    public func isHealthy() async -> Bool {
        var request = URLRequest(url: base.appendingPathComponent("health"))
        request.timeoutInterval = 2
        guard let (_, response) = try? await session.data(for: request) else { return false }
        return (response as? HTTPURLResponse)?.statusCode == 200
    }

    /// Whether the user has turned on computer use in the app. False from an older app.
    public func computerEnabled() async -> Bool {
        var request = URLRequest(url: base.appendingPathComponent("computer"))
        request.timeoutInterval = 5
        guard let (data, response) = try? await session.data(for: request),
            (response as? HTTPURLResponse)?.statusCode == 200,
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return false }
        return root["enabled"] as? Bool ?? false
    }

    /// Hands a task to the app's computer use and waits for it to end.
    public func runComputer(_ task: String) async throws -> (text: String, ok: Bool, requests: Int) {
        var request = URLRequest(url: base.appendingPathComponent("computer"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: ["task": task])
        request.timeoutInterval = 900
        let (data, response) = try await session.data(for: request)
        let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            let message = (root["error"] as? [String: Any])?["message"] as? String ?? "the app refused the task"
            throw Failure(message: message)
        }
        return (root["text"] as? String ?? "", root["ok"] as? Bool ?? false, root["requests"] as? Int ?? 0)
    }

    public struct ModelInfo: Sendable, Equatable {
        public var contextLength: Int?
        public var vision = false
    }

    /// The context window and image support of `model`, or of the model the app serves
    /// when nil. Nil when the app is older and does not say.
    public func modelInfo(_ model: String?) async -> ModelInfo? {
        var request = URLRequest(url: base.appendingPathComponent("v1/models"))
        request.timeoutInterval = 5
        guard let (data, _) = try? await session.data(for: request),
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let entries = root["data"] as? [[String: Any]]
        else { return nil }
        let wanted = model ?? "local"
        guard let entry = entries.first(where: { $0["id"] as? String == wanted }) ?? entries.first,
            entry["context_length"] != nil || entry["vision"] != nil
        else { return nil }
        return ModelInfo(contextLength: entry["context_length"] as? Int, vision: entry["vision"] as? Bool ?? false)
    }

    /// The id under which the app lists an installed model, for a name like `small`, `tiny`, a
    /// repo or its last part; nil when the model is not on disk.
    public func installedModel(_ name: String) async -> String? {
        let aliases = ["small": "mlx-community/Qwen3.5-4B-MLX-4bit", "tiny": "mlx-community/Qwen3.5-2B-MLX-4bit"]
        let wanted = (aliases[name.lowercased()] ?? name).lowercased()
        var request = URLRequest(url: base.appendingPathComponent("v1/models"))
        request.timeoutInterval = 5
        guard let (data, _) = try? await session.data(for: request),
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let entries = root["data"] as? [[String: Any]]
        else { return nil }
        return entries.compactMap { $0["id"] as? String }.first {
            $0.lowercased() == wanted || $0.lowercased().hasSuffix("/" + wanted)
        }
    }

    /// Has the app load the model and prefill `messages` and `tools` - the session's system
    /// prompt and tool definitions - without waiting for it, so both are done while the user
    /// types: on Qwen4 the prompt and six tools are 1,090 tokens, 1.4 s of the first request.
    ///
    /// It is an ordinary completion after a placeholder user message that asks for one word.
    /// The app snapshots a conversation where its first user message starts, which is the
    /// prefix every later request of the session shares; a prompt sent before it has
    /// finished queues behind it and then finds the snapshot. `maxTokens` is the session's
    /// own limit, not the word's: the app sizes its decoder by it, and a warm-up that asked
    /// for one token left the first real request to build a larger one, 1.1 s of the 1.4.
    public func warm(messages: [[String: Any]], tools: [[String: Any]], model: String?, maxTokens: Int) {
        var body: [String: Any] = [
            "messages": messages + [["role": "user", "content": "Reply with the one word: ok"]],
            "tools": tools, "temperature": 0, "max_tokens": maxTokens,
            "chat_template_kwargs": ["enable_thinking": false],
        ]
        if let model { body["model"] = model }
        var request = URLRequest(url: base.appendingPathComponent("v1/chat/completions"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        session.dataTask(with: request).resume()
    }

    /// The reasoning levels a request can ask for, least to most.
    public static let reasoningLevels = ["low", "high", "xhigh"]

    /// One streamed completion. `messages` and `tools` are OpenAI's JSON shapes;
    /// `reasoning` is one of `reasoningLevels`, or nil to answer without reasoning.
    public func complete(
        messages: [[String: Any]], tools: [[String: Any]], model: String?, reasoning: String?, maxTokens: Int
    ) -> AsyncThrowingStream<AgentEvent, Error> {
        var body: [String: Any] = [
            "messages": messages, "tools": tools, "stream": true, "temperature": 0,
            "max_tokens": maxTokens, "stream_options": ["include_usage": true],
            "chat_template_kwargs": ["enable_thinking": reasoning != nil],
        ]
        if let reasoning { body["reasoning_effort"] = reasoning }
        if let model { body["model"] = model }
        var request = URLRequest(url: base.appendingPathComponent("v1/chat/completions"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        let prepared = request
        let session = self.session

        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let (bytes, response) = try await session.bytes(for: prepared)
                    let status = (response as? HTTPURLResponse)?.statusCode ?? 0
                    guard status == 200 else {
                        var data = Data()
                        for try await byte in bytes.prefix(4096) { data.append(byte) }
                        throw Failure(message: Self.errorMessage(status: status, body: data))
                    }
                    var assembler = Assembler(maxTokens: maxTokens)
                    // Split on the line feed alone. `bytes.lines` also breaks at U+2028 and
                    // U+0085, which JSON leaves unescaped inside a string: a file content
                    // with one would arrive as two halves, and the call would be lost.
                    var line = Data()
                    read: for try await byte in bytes {
                        guard byte == 0x0A else {
                            line.append(byte)
                            continue
                        }
                        let text = String(decoding: line, as: UTF8.self)
                        line.removeAll(keepingCapacity: true)
                        guard text.hasPrefix("data:") else { continue }
                        let payload = text.dropFirst(5).trimmingCharacters(in: .whitespaces)
                        if payload == "[DONE]" { break read }
                        for event in assembler.take(payload) { continuation.yield(event) }
                    }
                    continuation.yield(.finished(assembler.calls, assembler.usage))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    static func errorMessage(status: Int, body: Data) -> String {
        let object = try? JSONSerialization.jsonObject(with: body) as? [String: Any]
        let message = (object?["error"] as? [String: Any])?["message"] as? String
        return message ?? "the app answered HTTP \(status)"
    }

    /// Puts streamed chunks together: text passes through, tool calls arrive as indexed
    /// pieces - whole from Feynt, in fragments from other servers - and are joined.
    struct Assembler {
        let maxTokens: Int
        private var pieces: [Int: (id: String, name: String, arguments: String)] = [:]
        private var finishReason: String?
        private var rawUsage = AgentUsage()

        init(maxTokens: Int = 0) {
            self.maxTokens = maxTokens
        }

        var calls: [AgentToolCall] {
            // A stream cut off with `finish_reason == "length"` can carry a half-streamed tool
            // call whose JSON arguments were truncated mid-string; never surface it to run.
            if finishReason == "length" { return [] }
            return pieces.keys.sorted().compactMap { index in
                guard let piece = pieces[index], !piece.name.isEmpty else { return nil }
                return AgentToolCall(
                    id: piece.id.isEmpty ? "call_\(index)" : piece.id, name: piece.name,
                    argumentsJSON: piece.arguments.isEmpty ? "{}" : piece.arguments)
            }
        }

        var usage: AgentUsage {
            var result = rawUsage
            if finishReason == "length" {
                result.reachedLimit = true
            } else if finishReason != "tool_calls", maxTokens > 0, result.completionTokens >= maxTokens, pieces.isEmpty {
                result.reachedLimit = true
            }
            return result
        }

        mutating func take(_ payload: String) -> [AgentEvent] {
            guard let chunk = try? JSONSerialization.jsonObject(with: Data(payload.utf8)) as? [String: Any]
            else { return [] }
            if let reported = chunk["usage"] as? [String: Any] {
                rawUsage.promptTokens = reported["prompt_tokens"] as? Int ?? 0
                rawUsage.completionTokens = reported["completion_tokens"] as? Int ?? 0
                rawUsage.cachedTokens =
                    (reported["prompt_tokens_details"] as? [String: Any])?["cached_tokens"] as? Int ?? 0
                let timings = reported["timings"] as? [String: Any]
                rawUsage.prefillMilliseconds = (timings?["prompt_ms"] as? NSNumber)?.doubleValue ?? 0
                rawUsage.tokensPerSecond = (timings?["predicted_per_second"] as? NSNumber)?.doubleValue ?? 0
            }
            let choice = (chunk["choices"] as? [[String: Any]])?.first
            if let reason = choice?["finish_reason"] as? String, !reason.isEmpty {
                finishReason = reason
            }
            guard let delta = choice?["delta"] as? [String: Any]
            else { return [] }
            var events: [AgentEvent] = []
            if let text = delta["reasoning_content"] as? String, !text.isEmpty { events.append(.reasoning(text)) }
            if let text = delta["content"] as? String, !text.isEmpty { events.append(.text(text)) }
            for call in delta["tool_calls"] as? [[String: Any]] ?? [] {
                let index = call["index"] as? Int ?? pieces.count
                var piece = pieces[index] ?? ("", "", "")
                if let id = call["id"] as? String { piece.id = id }
                let function = call["function"] as? [String: Any]
                if let name = function?["name"] as? String { piece.name += name }
                if let arguments = function?["arguments"] as? String { piece.arguments += arguments }
                pieces[index] = piece
            }
            return events
        }
    }
}
