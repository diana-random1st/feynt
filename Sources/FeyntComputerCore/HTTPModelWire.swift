import Foundation
import os

private let modelLog = Logger(subsystem: "app.freefall", category: "model-http")

// MARK: - Conversation

/// One message of the conversation `HTTPModelSession` keeps (backend-neutral).
struct HTTPChatMessage: Sendable, Equatable {
    enum Role: String, Sendable {
        case user, assistant
    }

    enum Block: Sendable, Equatable {
        case text(String)
        case jpeg(Data)
        /// A tool call in an assistant message (`HTTPModelConfig.computerTools`). Sent back as the
        /// message's `tool_calls`, each answered by a `tool` message with `ComputerTools.resultNote`.
        case toolCall(HTTPToolCall)
    }

    var role: Role
    var blocks: [Block]

    static func user(_ blocks: [Block]) -> HTTPChatMessage { HTTPChatMessage(role: .user, blocks: blocks) }
    static func assistant(_ text: String) -> HTTPChatMessage { HTTPChatMessage(role: .assistant, blocks: [.text(text)]) }

    /// The text blocks joined (Ollama messages carry a single string).
    var joinedText: String {
        blocks.compactMap { if case let .text(t) = $0 { return t } else { return nil } }.joined(separator: "\n\n")
    }

    var images: [Data] {
        blocks.compactMap { if case let .jpeg(d) = $0 { return d } else { return nil } }
    }

    var toolCalls: [HTTPToolCall] {
        blocks.compactMap { if case let .toolCall(call) = $0 { return call } else { return nil } }
    }
}

/// One complete tool call from the model: OpenAI's `id`, function `name` and `arguments` (a JSON string).
struct HTTPToolCall: Sendable, Equatable {
    var id: String
    var name: String
    var arguments: String
}

/// History rules: only the newest user message keeps its screenshot, roles always alternate (a user
/// message after a turn that produced no assistant text is merged into the previous one), and the
/// history is bounded.
enum HTTPModelHistory {
    static let omittedScreenshotNote = "[earlier screenshot omitted]"
    static let omittedElementsNote = "elements: (omitted from this earlier screen)"
    /// Replaces screenshots for models that can't read images.
    static let imageUnsupportedNote = "(A screenshot was taken but this model can't see images; use the element list.)"

    /// `blocks` with every screenshot replaced by `imageUnsupportedNote`.
    static func withoutImages(_ blocks: [HTTPChatMessage.Block]) -> [HTTPChatMessage.Block] {
        blocks.map { if case .jpeg = $0 { return .text(imageUnsupportedNote) } else { return $0 } }
    }

    /// `history` with every screenshot replaced by `imageUnsupportedNote`.
    static func withoutImages(_ history: [HTTPChatMessage]) -> [HTTPChatMessage] {
        history.map { HTTPChatMessage(role: $0.role, blocks: withoutImages($0.blocks)) }
    }

    /// Appends a user message: older screenshots become a short note (and older screens are compacted when
    /// asked), then the blocks are appended as a new message, or merged into the last one if it is a user
    /// message too (the previous turn failed or was interrupted before any output).
    static func appendingUser(_ blocks: [HTTPChatMessage.Block], to history: [HTTPChatMessage],
                              compactOlderScreens: Bool) -> [HTTPChatMessage] {
        var result = history
        for index in result.indices where result[index].role == .user {
            result[index].blocks = result[index].blocks.map { block in
                switch block {
                case .jpeg: return .text(omittedScreenshotNote)
                case let .text(text): return compactOlderScreens ? .text(compactScreens(in: text)) : block
                case .toolCall: return block
                }
            }
        }
        if let last = result.indices.last, result[last].role == .user {
            result[last].blocks += blocks
        } else {
            result.append(.user(blocks))
        }
        return result
    }

    /// How many identical replies in a row count as the model copying itself.
    static let repeatLimit = 3

    /// `history` (ending in a user message) without the copies, when its last `repeatLimit` or more replies
    /// made exactly the same calls; nil when they did not. The newest copy stays, with the screen it led to.
    ///
    /// A model copies such a run for ever: with four identical clicks in the history Qwen4-35B, answering
    /// without thinking, clicked on until the turn limit, even when told to stop. Without the copies it goes
    /// on to another step. Scrolling is left alone: there the same call is how a page is read.
    static func collapsingRepeats(_ history: [HTTPChatMessage]) -> [HTTPChatMessage]? {
        func signature(_ message: HTTPChatMessage) -> [String] {
            message.toolCalls.filter { $0.name != "look" }.map { $0.name + " " + $0.arguments }
        }
        let replies = history.indices.filter { history[$0].role == .assistant }
        guard let last = replies.last, last < history.count - 1 else { return nil }
        let repeated = signature(history[last])
        guard !repeated.isEmpty, !repeated.allSatisfy({ $0.hasPrefix("scroll ") }) else { return nil }
        let copies = replies.reversed().prefix { signature(history[$0]) == repeated }
        guard copies.count >= repeatLimit, let first = copies.last else { return nil }
        return Array(history[..<first] + history[last...])
    }

    /// Drops the oldest user/assistant pairs once there are more than `maxTurns` user messages, down to
    /// `targetTurns` (dropping in batches keeps the cached prefix stable between trims).
    static func trimmed(_ history: [HTTPChatMessage], maxTurns: Int, targetTurns: Int) -> [HTTPChatMessage] {
        let userCount = history.reduce(0) { $1.role == .user ? $0 + 1 : $0 }
        guard userCount > maxTurns else { return history }
        var toDrop = userCount - max(1, min(targetTurns, maxTurns))
        var slice = history[...]
        while toDrop > 0, slice.first != nil {
            slice = slice.dropFirst()
            while slice.first?.role == .assistant { slice = slice.dropFirst() }
            toDrop -= 1
        }
        return Array(slice)
    }

    /// Keeps the history within `budgetTokens`: under budget nothing changes (the cached prefix stays valid);
    /// over budget, every screen but the newest is compacted, and if that is not enough the oldest turns go.
    static func budgeted(_ history: [HTTPChatMessage], budgetTokens: Int) -> [HTTPChatMessage] {
        guard estimatedTokens(history) > budgetTokens else { return history }
        var compacted = history
        if let newestUser = compacted.lastIndex(where: { $0.role == .user }) {
            for index in compacted.indices where index < newestUser && compacted[index].role == .user {
                compacted[index].blocks = compacted[index].blocks.map { block in
                    if case let .text(text) = block { return .text(compactScreens(in: text)) }
                    return block
                }
            }
        }
        return fitted(compacted, budgetTokens: budgetTokens)
    }

    /// Drops the oldest pairs while the estimated prompt exceeds `budgetTokens`, down to ~75% of it, always
    /// keeping the newest user message.
    static func fitted(_ history: [HTTPChatMessage], budgetTokens: Int) -> [HTTPChatMessage] {
        guard budgetTokens > 0, estimatedTokens(history) > budgetTokens else { return history }
        let target = budgetTokens * 3 / 4
        var slice = history[...]
        while estimatedTokens(slice) > target, slice.count > 1 {
            slice = slice.dropFirst()
            while slice.first?.role == .assistant { slice = slice.dropFirst() }
        }
        return Array(slice)
    }

    /// A deliberately pessimistic token estimate (screens are dense: ids, numbers, punctuation).
    static func estimatedTokens<C: Collection>(_ messages: C) -> Int where C.Element == HTTPChatMessage {
        messages.reduce(0) { total, message in
            total + message.blocks.reduce(4) { sum, block in
                switch block {
                case let .text(text): return sum + estimatedTokens(text)
                case .jpeg: return sum + 1_500
                case let .toolCall(call): return sum + estimatedTokens(call.name + call.arguments) + 40
                }
            }
        }
    }

    static func estimatedTokens(_ text: String) -> Int { text.utf8.count / 3 + 1 }

    /// Removes the element list, menu line and running-app list from every `<screen>` block, keeping the
    /// header (app, window), the results of the last commands and everything outside the block.
    static func compactScreens(in text: String) -> String {
        guard text.contains("<screen") else { return text }
        var output: [Substring] = []
        var inScreen = false
        var inFeedback = false
        var omitted = false
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            if !inScreen {
                if line.hasPrefix("<screen") {
                    inScreen = true
                    inFeedback = false
                    omitted = false
                }
                output.append(line)
                continue
            }
            if line.hasPrefix("</screen>") {
                inScreen = false
                output.append(line)
                continue
            }
            if inFeedback {
                output.append(line)
                continue
            }
            if line.hasPrefix("results of your last commands:") {
                inFeedback = true
                output.append(line)
                continue
            }
            let isElementLine = line.hasPrefix("#") || line == "elements:" || line.hasPrefix("menu: ")
                || line.hasPrefix("running apps: ") || line.hasPrefix("… (list truncated")
            if isElementLine {
                if !omitted, !line.hasPrefix("running apps: ") {
                    output.append(Substring(omittedElementsNote))
                    omitted = true
                }
                continue
            }
            output.append(line)
        }
        return output.joined(separator: "\n")
    }
}

// MARK: - Requests

/// One request to make: a snapshot of the configuration and the conversation.
struct HTTPModelRequestPlan: Sendable {
    var config: HTTPModelConfig
    var messages: [HTTPChatMessage]
    /// Optional features left out of the request (the server rejected them, or the model can't use them).
    var disabledFeatures: Set<HTTPModelFeature> = []

    init(config: HTTPModelConfig, messages: [HTTPChatMessage], disabledFeatures: Set<HTTPModelFeature> = []) {
        self.config = config
        self.messages = messages
        self.disabledFeatures = disabledFeatures
        if !config.sendsImages { self.disabledFeatures.insert(.images) }
    }

    /// The backend's "don't think" setting goes out (Anthropic `thinking`, Ollama `think`).
    var sendsThinkingField: Bool {
        config.disableThinking && config.backend != .openAI && !disabledFeatures.contains(.thinkingSetting)
    }

    /// `reasoning_effort` goes out (OpenAI-compatible APIs).
    var sendsReasoningField: Bool {
        config.backend == .openAI && !(config.reasoningEffort ?? "").isEmpty && !disabledFeatures.contains(.reasoningEffort)
    }

    /// Screenshots go out as images (otherwise as `HTTPModelHistory.imageUnsupportedNote`).
    var sendsImages: Bool { !disabledFeatures.contains(.images) }

    /// The output limit goes out as `max_tokens` (OpenAI-compatible APIs; otherwise `max_completion_tokens`).
    /// OpenAI's own API always gets `max_completion_tokens` (its reasoning models reject `max_tokens`).
    var sendsMaxTokensField: Bool {
        config.backend == .openAI && !HTTPModelWire.isOpenAIHost(config.baseURL)
            && !disabledFeatures.contains(.maxTokensField)
    }

    /// The output limit to request: `config.maxTokens`, raised to `reasoningOutputTokens` when the model
    /// may reason first (reasoning tokens count against the same limit, and a small one ends the reply
    /// before or in the middle of its commands).
    var outputTokenLimit: Int {
        let base = max(1, config.maxTokens)
        guard mayReason else { return base }
        return max(base, config.computerTools ? Self.stepReasoningTokens : Self.reasoningOutputTokens)
    }

    /// The output limit used while the model may reason.
    static let reasoningOutputTokens = 8192
    /// The same for one computer-use step on a local model: past this it is going in circles, and 8192
    /// tokens of that took over a minute before the reply came back empty.
    static let stepReasoningTokens = 2048

    /// The model may spend output tokens on reasoning with this request: an OpenAI-compatible request with
    /// a reasoning effort other than "none" (or whose effort the server rejected, so the model reasons at its
    /// default), or an Anthropic-compatible one that leaves thinking on, can only lower the effort
    /// (Claude Opus 5.5) or whose server rejected the "don't think" setting (Kimi coding models). Local
    /// servers (Ollama, LM Studio, …) keep their limit: their context windows are small.
    var mayReason: Bool {
        switch config.backend {
        case .openAI:
            guard let effort = config.reasoningEffort?.lowercased(), !effort.isEmpty else { return false }
            return effort != "none" || disabledFeatures.contains(.reasoningEffort)
        case .anthropicAPI:
            guard sendsThinkingField else { return true }
            return HTTPModelWire.noThinkingSettings(model: config.model).thinking == nil
        case .ollama, .claudeCode, .openCode:
            return false
        }
    }
}

enum HTTPModelWire {
    static let anthropicVersion = "2023-06-01"

    /// `{base}/v1/messages`, tolerating a base that already ends in `/v1` or `/v1/messages`.
    static func anthropicMessagesURL(_ base: URL) -> URL {
        var string = base.absoluteString
        while string.hasSuffix("/") { string.removeLast() }
        if string.hasSuffix("/v1/messages") { return URL(string: string) ?? base }
        if string.hasSuffix("/v1") { return URL(string: string + "/messages") ?? base }
        return URL(string: string + "/v1/messages") ?? base
    }

    /// `{base}{path}` for Ollama's native API, tolerating a base that ends in `/api` or `/v1` (the
    /// OpenAI-compatible root people often paste).
    static func ollamaURL(_ base: URL, path: String) -> URL {
        var string = base.absoluteString
        while string.hasSuffix("/") { string.removeLast() }
        for suffix in ["/api", "/v1"] where string.hasSuffix(suffix) {
            string.removeLast(suffix.count)
        }
        return URL(string: string + path) ?? base
    }

    /// `{base}/chat/completions`, tolerating a base that already ends in `/chat/completions`; a bare host
    /// (`http://localhost:1234`) gets `/v1`.
    static func openAIChatURL(_ base: URL) -> URL {
        URL(string: openAIRoot(base) + "/chat/completions") ?? base
    }

    /// `{base}/models` (OpenAI-format model list), with the same normalization as `openAIChatURL`.
    static func openAIModelsURL(_ base: URL) -> URL {
        URL(string: openAIRoot(base) + "/models") ?? base
    }

    /// `{base}/v1/models` (Anthropic-format model list).
    static func anthropicModelsURL(_ base: URL) -> URL {
        let messages = anthropicMessagesURL(base).absoluteString
        return URL(string: String(messages.dropLast("/messages".count)) + "/models") ?? base
    }

    /// The OpenAI API root: the base without a trailing slash, `/chat/completions` or `/models`.
    private static func openAIRoot(_ base: URL) -> String {
        var string = base.absoluteString
        while string.hasSuffix("/") { string.removeLast() }
        for suffix in ["/chat/completions", "/models"] where string.hasSuffix(suffix) {
            string.removeLast(suffix.count)
        }
        while string.hasSuffix("/") { string.removeLast() }
        if let url = URL(string: string), url.path.isEmpty || url.path == "/" { string += "/v1" }
        return string
    }

    static func chatRequest(for plan: HTTPModelRequestPlan) throws -> URLRequest {
        var plan = plan
        let config = plan.config
        if !config.exampleUser.isEmpty, !config.exampleReply.isEmpty, !config.computerTools {
            plan.messages = [.user([.text(config.exampleUser)]), .assistant(config.exampleReply)] + plan.messages
        }
        if !plan.sendsImages { plan.messages = HTTPModelHistory.withoutImages(plan.messages) }
        switch plan.config.backend {
        case .ollama: return try ollamaChatRequest(plan)
        case .openAI: return try openAIChatRequest(plan)
        case .anthropicAPI, .claudeCode, .openCode: return try anthropicMessagesRequest(plan)
        }
    }

    // MARK: Headers

    /// Header names `extraHeaders` can't set (authentication and content negotiation).
    private static let reservedHeaders: Set<String> = [
        "authorization", "x-api-key", "anthropic-version", "content-type", "accept", "content-length", "host",
    ]

    /// Adds `config.extraHeaders` (minus reserved names) to `request`.
    static func applyExtraHeaders(_ config: HTTPModelConfig, to request: inout URLRequest) {
        for (name, value) in config.extraHeaders.sorted(by: { $0.key < $1.key })
        where !reservedHeaders.contains(name.lowercased()) && !name.isEmpty {
            request.setValue(value, forHTTPHeaderField: name)
        }
    }

    /// Adds the API key (nothing when it is empty) in `style`. Anthropic's own API only ever gets
    /// `x-api-key`: it must never receive an `Authorization` header.
    static func applyAPIKey(_ config: HTTPModelConfig, style: APIKeyHeader, url: URL, to request: inout URLRequest) {
        let key = config.trimmedAPIKey
        guard !key.isEmpty else { return }
        let style = HTTPModelConfig.isAnthropicHost(url) ? .xAPIKey : style
        if style == .xAPIKey || style == .both { request.setValue(key, forHTTPHeaderField: "x-api-key") }
        if style == .bearer || style == .both { request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
    }

    static func anthropicMessagesRequest(_ plan: HTTPModelRequestPlan) throws -> URLRequest {
        let config = plan.config
        var request = URLRequest(url: anthropicMessagesURL(config.baseURL),
                                 cachePolicy: .reloadIgnoringLocalAndRemoteCacheData,
                                 timeoutInterval: config.requestTimeout)
        request.httpMethod = "POST"
        applyExtraHeaders(config, to: &request)
        applyAPIKey(config, style: config.apiKeyHeader, url: anthropicMessagesURL(config.baseURL), to: &request)
        request.setValue(anthropicVersion, forHTTPHeaderField: "anthropic-version")
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.setValue("text/event-stream", forHTTPHeaderField: "accept")
        request.httpBody = try encode(anthropicBody(plan))
        return request
    }

    static func ollamaChatRequest(_ plan: HTTPModelRequestPlan) throws -> URLRequest {
        let config = plan.config
        var request = URLRequest(url: ollamaURL(config.baseURL, path: "/api/chat"),
                                 cachePolicy: .reloadIgnoringLocalAndRemoteCacheData,
                                 timeoutInterval: config.requestTimeout)
        request.httpMethod = "POST"
        applyExtraHeaders(config, to: &request)
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.setValue("application/x-ndjson", forHTTPHeaderField: "accept")
        request.httpBody = try encode(ollamaBody(plan))
        return request
    }

    static func openAIChatRequest(_ plan: HTTPModelRequestPlan) throws -> URLRequest {
        let config = plan.config
        let url = openAIChatURL(config.baseURL)
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalAndRemoteCacheData,
                                 timeoutInterval: config.requestTimeout)
        request.httpMethod = "POST"
        applyExtraHeaders(config, to: &request)
        applyAPIKey(config, style: .bearer, url: url, to: &request)
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.setValue("text/event-stream", forHTTPHeaderField: "accept")
        request.httpBody = try encode(openAIBody(plan))
        return request
    }

    /// True for OpenAI's own API (`api.openai.com`).
    static func isOpenAIHost(_ url: URL) -> Bool {
        HTTPModelConfig.normalizedHost(url) == "api.openai.com"
    }

    /// OpenAI Chat Completions body. `max_completion_tokens` for OpenAI itself (its reasoning models reject
    /// `max_tokens`) and for servers that rejected `max_tokens`, `max_tokens` elsewhere;
    /// `stream_options.include_usage` only where it is known to work.
    static func openAIBody(_ plan: HTTPModelRequestPlan) -> [String: Any] {
        let config = plan.config
        let host = HTTPModelConfig.normalizedHost(config.baseURL)
        let isOpenAI = isOpenAIHost(config.baseURL)
        var messages: [[String: Any]] = []
        if !config.systemPrompt.isEmpty { messages.append(["role": "system", "content": config.systemPrompt]) }
        for message in plan.messages {
            switch message.role {
            case .assistant:
                let text = message.joinedText
                let calls = message.toolCalls
                guard !calls.isEmpty else {
                    messages.append(["role": "assistant", "content": text.isEmpty ? "…" : text])
                    continue
                }
                messages.append(["role": "assistant", "content": text, "tool_calls": calls.map { call in
                    ["id": call.id, "type": "function", "function": ["name": call.name, "arguments": call.arguments]]
                }])
                for call in calls {
                    messages.append(["role": "tool", "tool_call_id": call.id, "content": ComputerTools.resultNote])
                }
            case .user:
                messages.append(["role": "user", "content": openAIUserContent(message.blocks)])
            }
        }
        var body: [String: Any] = ["model": config.model, "stream": true, "messages": messages]
        if config.computerTools { body["tools"] = ComputerTools.definitions }
        body[plan.sendsMaxTokensField ? "max_tokens" : "max_completion_tokens"] = plan.outputTokenLimit
        if isOpenAI || host == "openrouter.ai" || host.hasSuffix(".openrouter.ai") {
            body["stream_options"] = ["include_usage": true]
        }
        if plan.sendsReasoningField, let effort = config.reasoningEffort { body["reasoning_effort"] = effort }
        if let temperature = config.temperature, temperature.isFinite { body["temperature"] = temperature }
        return body
    }

    /// A plain string when there is no image; otherwise content parts with the images first (as data URLs).
    private static func openAIUserContent(_ blocks: [HTTPChatMessage.Block]) -> Any {
        let hasImage = blocks.contains { if case .jpeg = $0 { return true } else { return false } }
        guard hasImage else {
            let text = HTTPChatMessage(role: .user, blocks: blocks).joinedText
            return text.isEmpty ? "…" : text
        }
        let images: [[String: Any]] = blocks.compactMap {
            guard case let .jpeg(data) = $0 else { return nil }
            return ["type": "image_url", "image_url": ["url": "data:image/jpeg;base64," + data.base64EncodedString()]]
        }
        let texts: [[String: Any]] = blocks.compactMap {
            guard case let .text(text) = $0, !text.isEmpty else { return nil }
            return ["type": "text", "text": text]
        }
        return images + (texts.isEmpty ? [["type": "text", "text": "…"]] : texts)
    }

    static func anthropicBody(_ plan: HTTPModelRequestPlan) -> [String: Any] {
        let config = plan.config
        var body: [String: Any] = ["model": config.model, "max_tokens": plan.outputTokenLimit, "stream": true]
        if !config.systemPrompt.isEmpty {
            if config.promptCaching {
                body["system"] = [["type": "text", "text": config.systemPrompt, "cache_control": ["type": "ephemeral"]]]
            } else {
                body["system"] = config.systemPrompt
            }
        }
        let lastUser = plan.messages.lastIndex { $0.role == .user }
        body["messages"] = plan.messages.enumerated().map { index, message -> [String: Any] in
            var content: [[String: Any]] = message.blocks.compactMap { block in
                switch block {
                case let .text(text):
                    return text.isEmpty ? nil : ["type": "text", "text": text]
                case let .jpeg(data):
                    return ["type": "image",
                            "source": ["type": "base64", "media_type": "image/jpeg", "data": data.base64EncodedString()]]
                case .toolCall:
                    return nil // Tools are only sent on the OpenAI backend.
                }
            }
            if content.isEmpty { content = [["type": "text", "text": "…"]] }
            if config.promptCaching, index == lastUser {
                content[content.count - 1]["cache_control"] = ["type": "ephemeral"]
            }
            return ["role": message.role.rawValue, "content": content]
        }
        if plan.sendsThinkingField {
            let settings = noThinkingSettings(model: config.model)
            if let thinking = settings.thinking { body["thinking"] = ["type": thinking] }
            if let effort = settings.effort { body["output_config"] = ["effort": effort] }
        }
        if let temperature = config.temperature, temperature.isFinite { body["temperature"] = temperature }
        return body
    }

    /// How to ask an Anthropic-compatible model not to think. Most models (DeepSeek-Flash, MiniMax, Claude
    /// Haiku 5.5) take `thinking: {type: "disabled"}`; Claude Sonnet 5.5 rejects that and uses
    /// `between_tools`; Claude Opus 5.5 / Fable / Mythos can't turn thinking off, so the lowest effort is
    /// requested instead. Unknown models that reject `disabled` are retried without it automatically.
    /// Dotted ids (OpenRouter's `anthropic/claude-opus-5.5`) match like hyphenated ones.
    static func noThinkingSettings(model: String) -> (thinking: String?, effort: String?) {
        let id = model.lowercased().replacingOccurrences(of: ".", with: "-")
        if id.contains("opus-5-5") || id.contains("fable") || id.contains("mythos") { return (nil, "low") }
        if id.contains("sonnet-5-5") { return ("between_tools", nil) }
        return ("disabled", nil)
    }

    static func ollamaBody(_ plan: HTTPModelRequestPlan) -> [String: Any] {
        let config = plan.config
        var messages: [[String: Any]] = []
        if !config.systemPrompt.isEmpty { messages.append(["role": "system", "content": config.systemPrompt]) }
        for message in plan.messages {
            var entry: [String: Any] = ["role": message.role.rawValue, "content": message.joinedText]
            let images = message.images
            if !images.isEmpty { entry["images"] = images.map { $0.base64EncodedString() } }
            messages.append(entry)
        }
        var options: [String: Any] = ["num_ctx": config.ollamaContextLength, "num_predict": plan.outputTokenLimit]
        if let temperature = config.temperature, temperature.isFinite { options["temperature"] = temperature }
        var body: [String: Any] = ["model": config.model, "messages": messages, "stream": true,
                                   "keep_alive": config.ollamaKeepAlive, "options": options]
        if plan.sendsThinkingField { body["think"] = false }
        return body
    }

    /// A request that opens (or keeps open) the connection without costing anything: a bodiless `HEAD` to
    /// the messages / chat completions endpoint (no API key; any status is fine), or for Ollama a
    /// prompt-less `/api/generate` that loads the model into memory.
    static func warmUpRequest(for config: HTTPModelConfig) -> URLRequest? {
        switch config.backend {
        case .anthropicAPI, .openAI:
            let url = config.backend == .openAI ? openAIChatURL(config.baseURL) : anthropicMessagesURL(config.baseURL)
            var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalAndRemoteCacheData, timeoutInterval: 10)
            request.httpMethod = "HEAD"
            return request
        case .ollama:
            var request = URLRequest(url: ollamaURL(config.baseURL, path: "/api/generate"),
                                     cachePolicy: .reloadIgnoringLocalAndRemoteCacheData, timeoutInterval: 300)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "content-type")
            request.httpBody = try? encode(["model": config.model, "keep_alive": config.ollamaKeepAlive])
            return request
        case .claudeCode, .openCode:
            return nil
        }
    }

    // MARK: Model lists

    /// `GET` for the provider's model list (see `HTTPModelSession.listModels`). Carries the key (when there is
    /// one) and the extra headers.
    static func modelsRequest(for config: HTTPModelConfig, modelsURL: URL?) -> URLRequest {
        let url: URL
        let style: APIKeyHeader
        switch (modelsURL, config.backend) {
        case let (explicit?, _):
            url = explicit
            style = .bearer
        case (nil, .anthropicAPI), (nil, .claudeCode), (nil, .openCode):
            url = anthropicModelsURL(config.baseURL)
            style = config.apiKeyHeader
        case (nil, .openAI):
            url = openAIModelsURL(config.baseURL)
            style = .bearer
        case (nil, .ollama):
            url = ollamaURL(config.baseURL, path: "/api/tags")
            style = .bearer
        }
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalAndRemoteCacheData, timeoutInterval: 15)
        request.httpMethod = "GET"
        applyExtraHeaders(config, to: &request)
        if config.backend != .ollama || modelsURL != nil { applyAPIKey(config, style: style, url: url, to: &request) }
        if modelsURL == nil, config.backend == .anthropicAPI {
            request.setValue(anthropicVersion, forHTTPHeaderField: "anthropic-version")
        }
        request.setValue("application/json", forHTTPHeaderField: "accept")
        return request
    }

    /// Model names in a list response: OpenAI / Anthropic `{"data":[{"id"}]}`, Ollama / Gemini
    /// `{"models":[{"name"|"model"|"id"}]}`, or a bare array of objects or strings. Gemini's `models/` prefix
    /// is dropped. nil when the body isn't a model list.
    static func modelNames(inListBody data: Data) -> [String]? {
        guard let json = try? JSONSerialization.jsonObject(with: data) else { return nil }
        let entries: [Any]
        if let object = json as? [String: Any] {
            guard let list = object["data"] as? [Any] ?? object["models"] as? [Any] else { return nil }
            entries = list
        } else if let list = json as? [Any] {
            entries = list
        } else {
            return nil
        }
        return entries.compactMap { entry -> String? in
            let raw: String?
            if let name = entry as? String {
                raw = name
            } else if let object = entry as? [String: Any] {
                raw = object["id"] as? String ?? object["name"] as? String ?? object["model"] as? String
            } else {
                raw = nil
            }
            guard var name = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !name.isEmpty else { return nil }
            if name.hasPrefix("models/") { name.removeFirst("models/".count) }
            return name.isEmpty ? nil : name
        }
    }

    static func encode(_ object: [String: Any]) throws -> Data {
        // JSONSerialization raises an Objective-C exception (not a Swift error) for invalid objects.
        guard JSONSerialization.isValidJSONObject(object) else { throw HTTPModelFailure.invalidRequest }
        return try JSONSerialization.data(withJSONObject: object, options: [.withoutEscapingSlashes, .sortedKeys])
    }
}

// MARK: - Streaming

/// What a streaming response tells the session, in order.
enum HTTPStreamEvent: Sendable, Equatable {
    /// The reply started (`message_start`, or Ollama's first chunk).
    case started
    /// Visible text (thinking is never surfaced).
    case text(String)
    /// A piece of a streamed OpenAI tool call (`delta.tool_calls[i]`); only the stream readers see these,
    /// and they assemble them into `toolCall`.
    case toolCallFragment(index: Int, id: String?, name: String?, arguments: String)
    /// A complete tool call, delivered as soon as its arguments are whole.
    case toolCall(HTTPToolCall)
    case usage(HTTPUsage)
    case stopReason(String)
    /// The reply is complete (`message_stop`, or Ollama's `done: true`).
    case finished
    /// The server rejected an optional feature (thinking setting, `reasoning_effort`, images); the request
    /// was retried without it.
    case featureRejected(HTTPModelFeature)
    /// The server rejected the `reasoning_effort` sent; the request was retried with this next step of
    /// `ReasoningEffortLadder`.
    case effortLowered(String)
}

struct HTTPUsage: Sendable, Equatable {
    var input: Int?
    var output: Int?
    var cacheRead: Int?

    /// Later reports win (Anthropic repeats cumulative counts in `message_delta`).
    mutating func merge(_ other: HTTPUsage) {
        if let value = other.input { input = value }
        if let value = other.output { output = value }
        if let value = other.cacheRead { cacheRead = value }
    }

    init(input: Int? = nil, output: Int? = nil, cacheRead: Int? = nil) {
        self.input = input
        self.output = output
        self.cacheRead = cacheRead
    }

    init(anthropic usage: [String: Any]) {
        self.init(input: jsonInt(usage["input_tokens"]), output: jsonInt(usage["output_tokens"]),
                  cacheRead: jsonInt(usage["cache_read_input_tokens"]))
    }

    /// OpenAI `usage` (`prompt_tokens_details.cached_tokens`, or DeepSeek's `prompt_cache_hit_tokens`).
    init(openAI usage: [String: Any]) {
        let cached = jsonInt((usage["prompt_tokens_details"] as? [String: Any])?["cached_tokens"])
            ?? jsonInt(usage["prompt_cache_hit_tokens"])
        self.init(input: jsonInt(usage["prompt_tokens"]), output: jsonInt(usage["completion_tokens"]), cacheRead: cached)
    }
}

func jsonInt(_ any: Any?) -> Int? {
    if let n = any as? NSNumber { return n.intValue }
    if let i = any as? Int { return i }
    if let d = any as? Double, d.isFinite { return Int(d) }
    return nil
}

func jsonObject(_ text: String) -> [String: Any]? {
    guard let data = text.data(using: .utf8) else { return nil }
    return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
}

/// Splits a byte stream into lines (LF or CRLF), keeping empty lines (they end SSE events). Lines are only
/// decoded as UTF-8 once complete, so multi-byte characters split across network reads are safe.
struct HTTPLineSplitter {
    private var buffer: [UInt8] = []

    /// Feeds one byte; returns a line when `byte` ends it.
    mutating func push(_ byte: UInt8) -> String? {
        guard byte == 0x0A else {
            buffer.append(byte)
            return nil
        }
        defer { buffer.removeAll(keepingCapacity: true) }
        return Self.decode(buffer)
    }

    mutating func push<S: Sequence>(contentsOf bytes: S) -> [String] where S.Element == UInt8 {
        var lines: [String] = []
        for byte in bytes {
            if let line = push(byte) { lines.append(line) }
        }
        return lines
    }

    /// The unterminated remainder at end of stream, if any.
    mutating func finish() -> String? {
        guard !buffer.isEmpty else { return nil }
        defer { buffer.removeAll() }
        return Self.decode(buffer)
    }

    private static func decode(_ bytes: [UInt8]) -> String {
        var end = bytes.count
        if end > 0, bytes[end - 1] == 0x0D { end -= 1 }
        return String(decoding: bytes[0..<end], as: UTF8.self)
    }
}

/// A server-sent events parser (fields `event` and `data`; comments, `id` and `retry` are ignored).
struct SSEParser {
    struct Message: Sendable, Equatable {
        var event: String?
        var data: String
    }

    private var event: String?
    private var data: [String] = []
    private var hasData = false

    /// Feeds one line (without its terminator). Returns a message when the line completes one.
    mutating func feed(line: String) -> Message? {
        if line.isEmpty { return dispatch() }
        if line.hasPrefix(":") { return nil }
        let field: Substring
        var value: Substring
        if let colon = line.firstIndex(of: ":") {
            field = line[..<colon]
            value = line[line.index(after: colon)...]
            if value.hasPrefix(" ") { value = value.dropFirst() }
        } else {
            field = Substring(line)
            value = ""
        }
        switch field {
        case "event":
            // A new event while data is pending means the blank separator line was missing.
            let pending = hasData ? dispatch() : nil
            event = String(value)
            return pending
        case "data":
            data.append(String(value))
            hasData = true
            return nil
        default:
            return nil
        }
    }

    /// Any event still pending at end of stream.
    mutating func finish() -> Message? { dispatch() }

    private mutating func dispatch() -> Message? {
        defer {
            event = nil
            data.removeAll()
            hasData = false
        }
        guard hasData else { return nil }
        return Message(event: event, data: data.joined(separator: "\n"))
    }
}

/// Decodes the Anthropic Messages streaming events.
enum AnthropicStreamDecoder {
    static func decode(_ message: SSEParser.Message) throws -> [HTTPStreamEvent] {
        guard let object = jsonObject(message.data) else { return [] }
        let type = object["type"] as? String ?? message.event ?? ""
        switch type {
        case "message_start":
            var events: [HTTPStreamEvent] = [.started]
            if let usage = (object["message"] as? [String: Any])?["usage"] as? [String: Any] {
                events.append(.usage(HTTPUsage(anthropic: usage)))
            }
            return events
        case "content_block_start":
            if let block = object["content_block"] as? [String: Any], block["type"] as? String == "text",
               let text = block["text"] as? String, !text.isEmpty {
                return [.text(text)]
            }
            return []
        case "content_block_delta":
            // thinking_delta, signature_delta, input_json_delta… are not shown.
            guard let delta = object["delta"] as? [String: Any], delta["type"] as? String == "text_delta",
                  let text = delta["text"] as? String, !text.isEmpty else { return [] }
            return [.text(text)]
        case "message_delta":
            var events: [HTTPStreamEvent] = []
            if let reason = (object["delta"] as? [String: Any])?["stop_reason"] as? String {
                events.append(.stopReason(reason))
            }
            if let usage = object["usage"] as? [String: Any] { events.append(.usage(HTTPUsage(anthropic: usage))) }
            return events
        case "message_stop":
            return [.finished]
        case "error":
            throw HTTPModelErrors.failure(json: object, status: nil)
                ?? HTTPModelFailure.api(status: nil, type: nil, message: nil, code: nil)
        default:
            return [] // ping, content_block_stop, unknown events
        }
    }
}

/// Decodes Ollama's NDJSON `/api/chat` stream.
enum OllamaStreamDecoder {
    static func decode(line: String) throws -> [HTTPStreamEvent] {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty, let object = jsonObject(trimmed) else { return [] }
        if object["error"] != nil {
            throw HTTPModelErrors.failure(json: object, status: nil)
                ?? HTTPModelFailure.api(status: nil, type: nil, message: nil, code: nil)
        }
        var events: [HTTPStreamEvent] = []
        // `message.thinking` is never shown.
        if let message = object["message"] as? [String: Any], let content = message["content"] as? String, !content.isEmpty {
            events.append(.text(content))
        }
        if object["done"] as? Bool == true {
            events.append(.usage(HTTPUsage(input: jsonInt(object["prompt_eval_count"]), output: jsonInt(object["eval_count"]))))
            if let reason = object["done_reason"] as? String { events.append(.stopReason(reason)) }
            events.append(.finished)
        }
        return events
    }
}

/// Decodes OpenAI Chat Completions streaming chunks (`data: {…}` … `data: [DONE]`).
enum OpenAIStreamDecoder {
    static func decode(_ message: SSEParser.Message) throws -> [HTTPStreamEvent] {
        let data = message.data.trimmingCharacters(in: .whitespaces)
        if data == "[DONE]" { return [.finished] }
        guard let object = jsonObject(data) else { return [] }
        return try decode(chunk: object)
    }

    /// One chunk object. Reasoning (`delta.reasoning_content`, `delta.reasoning`) is never surfaced.
    static func decode(chunk object: [String: Any]) throws -> [HTTPStreamEvent] {
        if object["error"] is [String: Any] || object["error"] is String {
            throw HTTPModelErrors.failure(json: object, status: nil)
                ?? HTTPModelFailure.api(status: nil, type: nil, message: nil, code: nil)
        }
        var events: [HTTPStreamEvent] = []
        let choices = object["choices"] as? [[String: Any]] ?? []
        if object["choices"] != nil || object["object"] as? String == "chat.completion.chunk" {
            events.append(.started)
        }
        if let choice = choices.first(where: { jsonInt($0["index"]) == 0 }) ?? choices.first {
            let delta = choice["delta"] as? [String: Any] ?? choice["message"] as? [String: Any] ?? [:]
            if let text = contentText(delta["content"]), !text.isEmpty { events.append(.text(text)) }
            for (position, call) in (delta["tool_calls"] as? [[String: Any]] ?? []).enumerated() {
                let function = call["function"] as? [String: Any] ?? [:]
                events.append(.toolCallFragment(index: jsonInt(call["index"]) ?? position, id: call["id"] as? String,
                                                name: function["name"] as? String,
                                                arguments: function["arguments"] as? String ?? ""))
            }
            if let reason = choice["finish_reason"] as? String { events.append(.stopReason(normalizedStopReason(reason))) }
        }
        if let usage = object["usage"] as? [String: Any] { events.append(.usage(HTTPUsage(openAI: usage))) }
        return events
    }

    /// `content` as a string, or the text parts of a content array (some servers send parts).
    static func contentText(_ content: Any?) -> String? {
        if let text = content as? String { return text }
        guard let parts = content as? [[String: Any]] else { return nil }
        let text = parts.compactMap { ($0["type"] as? String ?? "text") == "text" ? $0["text"] as? String : nil }.joined()
        return text.isEmpty ? nil : text
    }

    /// OpenAI finish reasons in the Anthropic vocabulary the session understands (`length` → `max_tokens`,
    /// `content_filter` → `refusal`, `stop` → `end_turn`).
    static func normalizedStopReason(_ reason: String) -> String {
        switch reason {
        case "length": return "max_tokens"
        case "content_filter": return "refusal"
        case "stop": return "end_turn"
        default: return reason
        }
    }
}

/// Puts streamed tool-call pieces back together. A call is released as soon as it has a name and its
/// arguments parse as a JSON object, so its command runs while the model is still writing the next one
/// (Feynt's server sends every call whole, in one piece). Calls still incomplete at the end of the reply
/// are released then, in order; their arguments may be broken, which the command parser reports.
struct ToolCallAssembler {
    private struct Pending {
        var id = ""
        var name = ""
        var arguments = ""
        var released = false
    }

    private var pending: [Int: Pending] = [:]

    mutating func feed(index: Int, id: String?, name: String?, arguments: String) -> HTTPToolCall? {
        var call = pending[index] ?? Pending()
        if let id, !id.isEmpty { call.id = id }
        if let name, !name.isEmpty { call.name += name }
        call.arguments += arguments
        defer { pending[index] = call }
        guard !call.released, !call.name.isEmpty,
              let data = call.arguments.data(using: .utf8),
              (try? JSONSerialization.jsonObject(with: data)) is [String: Any] else { return nil }
        call.released = true
        return Self.complete(call, index: index)
    }

    mutating func finish() -> [HTTPToolCall] {
        let rest = pending.filter { !$0.value.released && !$0.value.name.isEmpty }.sorted { $0.key < $1.key }
        pending = [:]
        return rest.map { Self.complete($0.value, index: $0.key) }
    }

    private static func complete(_ call: Pending, index: Int) -> HTTPToolCall {
        HTTPToolCall(id: call.id.isEmpty ? "call_\(index)" : call.id, name: call.name,
                     arguments: call.arguments.isEmpty ? "{}" : call.arguments)
    }
}

/// Hides reasoning that OpenAI-compatible servers put inline in `content` as `<think>…</think>` (Groq's raw
/// reasoning format, vLLM or llama.cpp without a reasoning parser, MiniMax M-series), even when a tag is
/// split across chunks: reasoning must never reach the command parser, where a line like `click #4` in it
/// would run.
///
/// When `holdsUntaggedStart` is set, a reply that doesn't open with `<think>` is held back until `</think>`
/// (everything before it was reasoning: the opening tag was part of the prompt template, as with DeepSeek R1
/// templates) or the end of the reply (it was all visible). That costs streaming, so it is only used for
/// models known to do this and for complete (non-streamed) replies.
struct ThinkTagFilter {
    static let openTag = "<think>"
    static let closeTag = "</think>"

    private enum State {
        /// Nothing visible yet: leading whitespace and a possibly partial `<think>` are held.
        case start
        case thinking
        /// Held back until `</think>` or the end shows whether it was reasoning.
        case undecided
        case visible
    }

    private let holdsUntaggedStart: Bool
    private var state = State.start
    private var pending = ""
    /// Just after `</think>`: the blank lines that separate reasoning from the reply are dropped.
    private var dropsLeadingWhitespace = false

    init(holdsUntaggedStart: Bool = false) {
        self.holdsUntaggedStart = holdsUntaggedStart
    }

    /// The visible part of `text` that can be released now.
    mutating func feed(_ text: String) -> String {
        pending += text
        var output = ""
        while true {
            switch state {
            case .start:
                let trimmed = pending.drop(while: \.isWhitespace)
                if trimmed.isEmpty || (Self.openTag.hasPrefix(trimmed) && trimmed.count < Self.openTag.count) {
                    return output
                }
                if trimmed.hasPrefix(Self.openTag) {
                    pending = String(trimmed.dropFirst(Self.openTag.count))
                    state = .thinking
                } else {
                    state = holdsUntaggedStart ? .undecided : .visible
                }
            case .thinking:
                guard let close = pending.range(of: Self.closeTag) else {
                    // Keep what could be the start of a split `</think>`; the rest is reasoning.
                    pending = String(pending.suffix(Self.closeTag.count - 1))
                    return output
                }
                pending = String(pending[close.upperBound...])
                dropsLeadingWhitespace = true
                state = .visible
            case .undecided:
                guard let close = pending.range(of: Self.closeTag) else { return output }
                pending = String(pending[close.upperBound...])
                dropsLeadingWhitespace = true
                state = .visible
            case .visible:
                if dropsLeadingWhitespace {
                    pending = String(pending.drop(while: \.isWhitespace))
                    guard !pending.isEmpty else { return output }
                    dropsLeadingWhitespace = false
                }
                if let open = pending.range(of: Self.openTag) {
                    output += pending[..<open.lowerBound]
                    pending = String(pending[open.upperBound...])
                    state = .thinking
                    continue
                }
                // A stray closing tag (its reasoning was already shown, or never was) is dropped.
                pending = pending.replacingOccurrences(of: Self.closeTag, with: "")
                let held = Self.partialTagSuffixLength(pending)
                output += pending.dropLast(held)
                pending = String(pending.suffix(held))
                return output
            }
        }
    }

    /// Whatever visible text is still held at the end of the reply (an unclosed `<think>` stays hidden).
    mutating func finish() -> String {
        defer { pending = "" }
        switch state {
        case .thinking: return ""
        case .start, .undecided, .visible: return pending
        }
    }

    /// The length of the longest suffix of `text` that may be the beginning of a tag.
    private static func partialTagSuffixLength(_ text: String) -> Int {
        let maxLength = min(text.count, closeTag.count - 1)
        guard maxLength > 0 else { return 0 }
        for length in stride(from: maxLength, through: 1, by: -1) {
            let suffix = text.suffix(length)
            if openTag.hasPrefix(suffix) || closeTag.hasPrefix(suffix) { return length }
        }
        return 0
    }

    /// Models whose prompt template opens the reasoning itself, so their streamed reply may start inside
    /// it with only `</think>` showing (DeepSeek R1 and its distills, QwQ, "reasoner" / "thinking" models).
    static func mayOpenUntagged(model: String) -> Bool {
        let id = model.lowercased()
        if id.contains("think") || id.contains("reasoner") || id.contains("qwq") { return true }
        let parts = id.split(whereSeparator: { !$0.isLetter && !$0.isNumber })
        return parts.contains("r1")
    }
}

// MARK: - Transport

/// Runs streaming requests. Everything here is nonisolated: it runs on a background task, and the
/// session receives the events on the main actor.
enum HTTPModelTransport {
    /// Sends `plan` and reports every event to `emit`, in order. Returns after the server closed a complete
    /// reply; throws `HTTPModelFailure` (or `CancellationError` when the task was cancelled).
    ///
    /// A rejected optional feature is dropped (a rejected `reasoning_effort` first steps down
    /// `ReasoningEffortLadder`) and the request sent again. A transient failure is sent again as `retry`
    /// allows, but only while no visible text has been emitted: after that a line may already have run. Nor
    /// once the reply was reported finished: the session has already ended the turn (an empty reply), and
    /// a failure reading the last bytes after that must not send a second, billed request.
    /// - Parameter sleep: Waits before a retry (tests record the waits instead).
    static func run(_ initialPlan: HTTPModelRequestPlan, session: URLSession, retry: HTTPRetryPolicy = .standard,
                    sleep: @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) },
                    emit: (HTTPStreamEvent) -> Void) async throws {
        var plan = initialPlan
        var committed = false
        var retries = 0
        let clock = ContinuousClock()
        let started = clock.now
        func forward(_ event: HTTPStreamEvent) {
            switch event {
            case .text, .toolCall, .finished: committed = true
            default: break
            }
            emit(event)
        }
        while true {
            try Task.checkCancellation()
            let request = try HTTPModelWire.chatRequest(for: plan)
            var retryAfter: Duration?
            do {
                do {
                    try await send(request, plan: plan, session: session, retryAfter: &retryAfter, emit: forward)
                    return
                } catch let error as URLError {
                    if error.code == .cancelled || Task.isCancelled { throw CancellationError() }
                    throw HTTPModelFailure.transport(code: error.code.rawValue)
                }
            } catch let failure as HTTPModelFailure {
                if !committed, let feature = failure.rejectedFeature(in: plan) {
                    // Each feature is dropped at most once and the ladder only moves down, so this loop ends.
                    if feature == .reasoningEffort, !failure.rejectsParameterItself,
                       let next = ReasoningEffortLadder.next(after: plan.config.reasoningEffort) {
                        plan.config.reasoningEffort = next
                        emit(.effortLowered(next))
                    } else {
                        plan.disabledFeatures.insert(feature)
                        emit(.featureRejected(feature))
                    }
                    continue
                }
                guard !committed else { throw failure }
                let decision = retry.decision(for: failure, retryAfter: retryAfter, attempt: retries,
                                              elapsed: started.duration(to: clock.now),
                                              serverIsLocal: plan.config.isLoopbackHost)
                guard case let .retry(delay) = decision else { throw failure }
                retries += 1
                modelLog.info("Retrying \(plan.config.providerName, privacy: .public) after a transient failure (attempt \(retries + 1), wait \(String(describing: delay), privacy: .public))")
                if delay > .zero { try await sleep(delay) }
            }
        }
    }

    /// One attempt: sends `request` and reads the reply. A non-2xx answer is thrown as a failure (with its
    /// `Retry-After` in `retryAfter`).
    private static func send(_ request: URLRequest, plan: HTTPModelRequestPlan, session: URLSession,
                             retryAfter: inout Duration?, emit: (HTTPStreamEvent) -> Void) async throws {
        let (bytes, response) = try await session.bytes(for: request, delegate: HTTPRedirectGuard.shared)
        guard let http = response as? HTTPURLResponse else { throw HTTPModelFailure.invalidResponse }
        if let failure = HTTPRedirectGuard.failure(for: http, request: request) { throw failure }
        guard (200..<300).contains(http.statusCode) else {
            retryAfter = HTTPRetryPolicy.retryAfter(header: http.value(forHTTPHeaderField: "Retry-After"))
            let body = try await readBody(bytes, limit: 64 * 1024)
            throw HTTPModelErrors.failure(status: http.statusCode, body: body)
        }
        let isJSON = (http.value(forHTTPHeaderField: "Content-Type") ?? "").lowercased().contains("json")
        if plan.config.backend == .ollama {
            try await readOllama(bytes, emit: emit)
        } else if plan.config.backend == .openAI {
            if isJSON {
                try await readOpenAIJSON(bytes, emit: emit)
            } else {
                let holds = ThinkTagFilter.mayOpenUntagged(model: plan.config.model)
                try await readOpenAISSE(bytes, thinkFilter: ThinkTagFilter(holdsUntaggedStart: holds), emit: emit)
            }
        } else if isJSON {
            try await readAnthropicJSON(bytes, emit: emit)
        } else {
            try await readAnthropicSSE(bytes, emit: emit)
        }
    }

    static func readBody(_ bytes: URLSession.AsyncBytes, limit: Int) async throws -> String {
        var data = Data()
        for try await byte in bytes {
            data.append(byte)
            if data.count >= limit { break }
        }
        return String(decoding: data, as: UTF8.self)
    }

    private static func readAnthropicSSE(_ bytes: URLSession.AsyncBytes, emit: (HTTPStreamEvent) -> Void) async throws {
        var splitter = HTTPLineSplitter()
        var parser = SSEParser()
        var finished = false
        var strayJSON = ""
        func handle(_ line: String) throws {
            if let message = parser.feed(line: line) {
                for event in try AnthropicStreamDecoder.decode(message) {
                    if event == .finished { finished = true }
                    emit(event)
                }
            } else if line.hasPrefix("{"), strayJSON.utf8.count < 64 * 1024 {
                // Not SSE: some gateways answer a streaming request with a plain JSON error body.
                strayJSON += line
            }
        }
        for try await byte in bytes {
            if let line = splitter.push(byte) { try handle(line) }
        }
        if let line = splitter.finish() { try handle(line) }
        if let message = parser.finish() {
            for event in try AnthropicStreamDecoder.decode(message) {
                if event == .finished { finished = true }
                emit(event)
            }
        }
        if !finished {
            if let object = jsonObject(strayJSON), let failure = HTTPModelErrors.failure(json: object, status: nil) {
                throw failure
            }
            throw HTTPModelFailure.truncated
        }
    }

    /// A non-streaming JSON answer: an error body (sometimes sent with status 200) or a complete message
    /// from a server that ignored `stream: true`.
    private static func readAnthropicJSON(_ bytes: URLSession.AsyncBytes, emit: (HTTPStreamEvent) -> Void) async throws {
        let body = try await readBody(bytes, limit: 8 * 1024 * 1024)
        guard let object = jsonObject(body) else { throw HTTPModelFailure.invalidResponse }
        if let failure = HTTPModelErrors.failure(json: object, status: nil) { throw failure }
        guard let content = object["content"] as? [[String: Any]] else { throw HTTPModelFailure.invalidResponse }
        emit(.started)
        if let usage = object["usage"] as? [String: Any] { emit(.usage(HTTPUsage(anthropic: usage))) }
        let text = content.compactMap { $0["type"] as? String == "text" ? $0["text"] as? String : nil }.joined()
        if !text.isEmpty { emit(.text(text)) }
        if let reason = object["stop_reason"] as? String { emit(.stopReason(reason)) }
        emit(.finished)
    }

    /// OpenAI SSE: text from `choices[0].delta.content` until `data: [DONE]`. A stream that ends without
    /// `[DONE]` still counts as complete once a finish reason arrived (some servers omit it). Inline
    /// `<think>` reasoning is removed by `thinkFilter`.
    private static func readOpenAISSE(_ bytes: URLSession.AsyncBytes, thinkFilter: ThinkTagFilter,
                                      emit: (HTTPStreamEvent) -> Void) async throws {
        var splitter = HTTPLineSplitter()
        var parser = SSEParser()
        var filter = thinkFilter
        var calls = ToolCallAssembler()
        var finished = false
        var sawStopReason = false
        var strayJSON = ""
        func flushFilter() {
            let rest = filter.finish()
            if !rest.isEmpty { emit(.text(rest)) }
            for call in calls.finish() { emit(.toolCall(call)) }
        }
        func deliver(_ message: SSEParser.Message) throws {
            guard !finished else { return }
            for event in try OpenAIStreamDecoder.decode(message) {
                switch event {
                case let .text(text):
                    let visible = filter.feed(text)
                    if !visible.isEmpty { emit(.text(visible)) }
                    continue
                case let .toolCallFragment(index, id, name, arguments):
                    if let call = calls.feed(index: index, id: id, name: name, arguments: arguments) {
                        emit(.toolCall(call))
                    }
                    continue
                case .finished:
                    finished = true
                    flushFilter()
                case .stopReason: sawStopReason = true
                default: break
                }
                emit(event)
            }
        }
        func handle(_ line: String) throws {
            if let message = parser.feed(line: line) {
                try deliver(message)
            } else if line.hasPrefix("{") || line.hasPrefix("["), strayJSON.utf8.count < 64 * 1024 {
                // Not SSE: some gateways answer a streaming request with a plain JSON error body.
                strayJSON += line
            }
        }
        for try await byte in bytes {
            if let line = splitter.push(byte) { try handle(line) }
        }
        if let line = splitter.finish() { try handle(line) }
        if let message = parser.finish() { try deliver(message) }
        if finished { return }
        let stray = jsonObject(strayJSON) ?? HTTPModelErrors.firstJSONObjectInArray(strayJSON)
        if let stray, let failure = HTTPModelErrors.failure(json: stray, status: nil) { throw failure }
        guard sawStopReason else { throw HTTPModelFailure.truncated }
        flushFilter()
        emit(.finished)
    }

    /// A non-streaming JSON answer: an error body (sometimes sent with status 200) or a complete
    /// `chat.completion` from a server that ignored `stream: true`.
    private static func readOpenAIJSON(_ bytes: URLSession.AsyncBytes, emit: (HTTPStreamEvent) -> Void) async throws {
        let body = try await readBody(bytes, limit: 8 * 1024 * 1024)
        guard let object = jsonObject(body) ?? HTTPModelErrors.firstJSONObjectInArray(body) else {
            throw HTTPModelFailure.invalidResponse
        }
        if let failure = HTTPModelErrors.failure(json: object, status: nil) { throw failure }
        guard object["choices"] is [[String: Any]] else { throw HTTPModelFailure.invalidResponse }
        let events = try OpenAIStreamDecoder.decode(chunk: object)
        if !events.contains(.started) { emit(.started) }
        // The whole reply is here: reasoning without its opening tag can be removed too.
        var filter = ThinkTagFilter(holdsUntaggedStart: true)
        var calls = ToolCallAssembler()
        for event in events {
            if case let .toolCallFragment(index, id, name, arguments) = event {
                if let call = calls.feed(index: index, id: id, name: name, arguments: arguments) { emit(.toolCall(call)) }
                continue
            }
            guard case let .text(text) = event else {
                emit(event)
                continue
            }
            let visible = filter.feed(text) + filter.finish()
            if !visible.isEmpty { emit(.text(visible)) }
        }
        for call in calls.finish() { emit(.toolCall(call)) }
        emit(.finished)
    }

    private static func readOllama(_ bytes: URLSession.AsyncBytes, emit: (HTTPStreamEvent) -> Void) async throws {
        var splitter = HTTPLineSplitter()
        var started = false
        var finished = false
        func handle(_ line: String) throws {
            let events = try OllamaStreamDecoder.decode(line: line)
            guard !events.isEmpty || line.contains("\"message\"") else { return }
            if !started {
                started = true
                emit(.started)
            }
            for event in events {
                if event == .finished { finished = true }
                emit(event)
            }
        }
        for try await byte in bytes {
            if let line = splitter.push(byte) { try handle(line) }
        }
        if let line = splitter.finish() { try handle(line) }
        if !finished { throw HTTPModelFailure.truncated }
    }
}

/// Refuses redirects to another origin. URLSession would otherwise follow a 3xx on its own and copy the
/// custom headers (`x-api-key`) to the new host, and a 307/308 replays the body (the screen and screenshot)
/// there too. Same-origin redirects are followed. Used as the delegate of every model request, also for
/// injected sessions; a refused redirect reaches the caller as the 3xx response itself.
final class HTTPRedirectGuard: NSObject, URLSessionTaskDelegate, Sendable {
    static let shared = HTTPRedirectGuard()

    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
        let from = task.currentRequest?.url ?? task.originalRequest?.url ?? response.url
        completionHandler(Self.allowsRedirect(from: from, to: request.url) ? request : nil)
    }

    /// True when both URLs have the same scheme, host (case and trailing dot ignored) and port.
    static func allowsRedirect(from: URL?, to: URL?) -> Bool {
        guard let from, let to, let fromScheme = from.scheme?.lowercased(), let toScheme = to.scheme?.lowercased()
        else { return false }
        return fromScheme == toScheme
            && HTTPModelConfig.normalizedHost(from) == HTTPModelConfig.normalizedHost(to)
            && effectivePort(from) == effectivePort(to)
    }

    /// The failure for a redirect that was not followed, or nil when `response` is not a redirect.
    static func failure(for response: HTTPURLResponse, request: URLRequest) -> HTTPModelFailure? {
        guard (300..<400).contains(response.statusCode), response.statusCode != 304 else { return nil }
        let location = response.value(forHTTPHeaderField: "Location")
            .flatMap { URL(string: $0, relativeTo: request.url) }
        return .redirected(host: location.map { HTTPModelConfig.normalizedHost($0) }.flatMap { $0.isEmpty ? nil : $0 })
    }

    private static func effectivePort(_ url: URL) -> Int? {
        if let port = url.port { return port }
        switch url.scheme?.lowercased() {
        case "https": return 443
        case "http": return 80
        default: return nil
        }
    }
}
