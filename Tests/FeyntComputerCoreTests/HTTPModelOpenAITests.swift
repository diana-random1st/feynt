import XCTest
@testable import FeyntComputerCore

// MARK: - OpenAI stream builders

/// OpenAI Chat Completions SSE chunks.
enum OAI {
    static func chunk(_ delta: [String: Any], finish: String? = nil) -> String {
        let object: [String: Any] = [
            "id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "gpt-5.4-mini",
            "choices": [["index": 0, "delta": delta, "finish_reason": finish.map { $0 as Any } ?? NSNull()]],
        ]
        return "data: \(SSE.json(object))\n\n"
    }

    static let role = chunk(["role": "assistant", "content": ""])

    static func text(_ text: String) -> String { chunk(["content": text]) }

    /// DeepSeek-style `reasoning_content` and OpenRouter-style `reasoning` deltas.
    static func reasoning(_ text: String) -> String {
        chunk(["reasoning_content": text, "content": NSNull()]) + chunk(["reasoning": text])
    }

    static func finish(_ reason: String = "stop") -> String { chunk([:], finish: reason) }

    static func usage(prompt: Int = 100, completion: Int = 7, cached: Int? = nil) -> String {
        var usage: [String: Any] = ["prompt_tokens": prompt, "completion_tokens": completion,
                                    "total_tokens": prompt + completion]
        if let cached { usage["prompt_tokens_details"] = ["cached_tokens": cached] }
        return "data: \(SSE.json(["id": "chatcmpl-1", "object": "chat.completion.chunk", "choices": [], "usage": usage]))\n\n"
    }

    static let done = "data: [DONE]\n\n"

    static func error(_ error: [String: Any]) -> String { "data: \(SSE.json(["error": error]))\n\n" }

    static func reply(_ texts: [String], prompt: Int = 100, completion: Int = 7, cached: Int? = nil) -> String {
        role + texts.map(text).joined() + finish() + usage(prompt: prompt, completion: completion, cached: cached) + done
    }
}

// MARK: - Pure configuration, wire and decoding tests

final class HTTPModelOpenAIConfigTests: XCTestCase {
    private let key = "sk-test-KEY-0123456789abcdef" // gitleaks:allow (upstream test fixture, not a key)

    private func request(_ config: HTTPModelConfig, messages: [HTTPChatMessage] = [.user([.text("hi")])]) throws -> URLRequest {
        try HTTPModelWire.chatRequest(for: HTTPModelRequestPlan(config: config, messages: messages))
    }

    private func body(_ request: URLRequest) -> [String: Any] {
        (request.httpBody.flatMap { try? JSONSerialization.jsonObject(with: $0) } as? [String: Any]) ?? [:]
    }

    func testEveryPresetBuildsAValidConfigWithTheExpectedEndpointAndAuth() throws {
        // id: (URL, x-api-key sent, Authorization sent)
        let expected: [String: (String, Bool, Bool)] = [
            "minimax": ("https://api.minimax.io/anthropic/v1/messages", true, false),
            "deepseek": ("https://api.deepseek.com/anthropic/v1/messages", true, false),
            "kimi": ("https://api.moonshot.ai/anthropic/v1/messages", false, true),
            "openrouter": ("https://openrouter.ai/api/v1/messages", false, true),
            "openai": ("https://api.openai.com/v1/chat/completions", false, true),
            "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", false, true),
            "groq": ("https://api.groq.com/openai/v1/chat/completions", false, true),
            "anthropic": ("https://api.anthropic.com/v1/messages", true, false),
            "ollama": ("http://localhost:11434/api/chat", false, false),
            "lmstudio": ("http://localhost:1234/v1/chat/completions", false, true),
            "custom": ("https://api.example.com/anthropic/v1/messages", true, true),
            "custom-openai": ("https://api.example.com/v1/chat/completions", false, true),
        ]
        // OpenCode has its own backend (OpenCodeSession, tested in OpenCodeTests), not an HTTP request.
        let httpPresets = ModelPreset.all.filter { $0.backend != .openCode }
        XCTAssertEqual(Set(httpPresets.map(\.id)), Set(expected.keys))
        XCTAssertEqual(Set(ModelPreset.all.map(\.id)).count, ModelPreset.all.count, "ids are unique")
        for preset in httpPresets {
            let model = preset.defaultModel.isEmpty ? "test-model" : preset.defaultModel
            let config = preset.makeConfig(model: model, apiKey: key, systemPrompt: "S")
            XCTAssertNil(config.validationError(), preset.id)
            XCTAssertEqual(config.backend, preset.backend, preset.id)
            XCTAssertEqual(ModelPreset.preset(id: preset.id), preset)
            XCTAssertFalse(preset.setupNote.isEmpty, preset.id)
            if !preset.models.isEmpty { XCTAssertTrue(preset.models.contains(preset.defaultModel), preset.id) }
            if preset.needsAPIKey && !preset.allowsCustomBaseURL { XCTAssertNotNil(preset.keyHelpURL, preset.id) }
            let request = try request(config)
            let (url, sendsXKey, sendsBearer) = try XCTUnwrap(expected[preset.id])
            XCTAssertEqual(request.url?.absoluteString, url, preset.id)
            XCTAssertEqual(request.httpMethod, "POST")
            XCTAssertEqual(request.value(forHTTPHeaderField: "x-api-key"), sendsXKey ? key : nil, preset.id)
            XCTAssertEqual(request.value(forHTTPHeaderField: "Authorization"), sendsBearer ? "Bearer \(key)" : nil, preset.id)
            XCTAssertEqual(body(request)["model"] as? String, model, preset.id)
            XCTAssertEqual(body(request)["stream"] as? Bool, true, preset.id)
            XCTAssertNotNil(HTTPModelWire.warmUpRequest(for: config), preset.id)
        }
    }

    func testAnthropicNeverReceivesAnAuthorizationHeader() throws {
        for style in APIKeyHeader.allCases {
            var config = ModelPreset.anthropic.makeConfig(apiKey: key, systemPrompt: "S")
            config.apiKeyHeader = style
            config.extraHeaders = ["Authorization": "Bearer smuggled", "X-Title": "Freefall"]
            let request = try request(config)
            XCTAssertNil(request.value(forHTTPHeaderField: "Authorization"), "\(style)")
            XCTAssertEqual(request.value(forHTTPHeaderField: "x-api-key"), key)
            XCTAssertEqual(request.value(forHTTPHeaderField: "X-Title"), "Freefall")
        }
        // Even through the OpenAI-compatible backend and the model list.
        let openAIStyle = HTTPModelConfig(backend: .openAI, baseURL: URL(string: "https://api.anthropic.com/v1/")!,
                                          model: "claude-haiku-5-5", apiKey: key, systemPrompt: "S")
        XCTAssertNil(try request(openAIStyle).value(forHTTPHeaderField: "Authorization"))
        let list = HTTPModelWire.modelsRequest(for: ModelPreset.anthropic.makeConfig(apiKey: key, systemPrompt: "S"), modelsURL: nil)
        XCTAssertNil(list.value(forHTTPHeaderField: "Authorization"))
        XCTAssertEqual(list.value(forHTTPHeaderField: "x-api-key"), key)
        XCTAssertEqual(APIKeyHeader.defaultHeader(for: URL(string: "https://api.anthropic.com")!), .xAPIKey)
        XCTAssertEqual(APIKeyHeader.defaultHeader(for: URL(string: "https://gw.example.org")!), .both)
    }

    func testAPIKeyHeaderStylesAndEmptyKeys() throws {
        let base = URL(string: "https://gw.example.org/anthropic")!
        let cases: [(APIKeyHeader, String?, String?)] = [
            (.xAPIKey, key, nil), (.bearer, nil, "Bearer \(key)"), (.both, key, "Bearer \(key)"),
        ]
        for (style, xKey, bearer) in cases {
            let config = HTTPModelConfig(backend: .anthropicAPI, baseURL: base, model: "m", apiKey: "  \(key)\n",
                                         systemPrompt: "S", apiKeyHeader: style)
            let request = try request(config)
            XCTAssertEqual(request.value(forHTTPHeaderField: "x-api-key"), xKey, "\(style)")
            XCTAssertEqual(request.value(forHTTPHeaderField: "Authorization"), bearer, "\(style)")
            XCTAssertEqual(request.value(forHTTPHeaderField: "anthropic-version"), "2023-06-01")
        }
        XCTAssertEqual(HTTPModelConfig(backend: .anthropicAPI, baseURL: base, model: "m", systemPrompt: "S").apiKeyHeader, .both)
        let keyless = ModelPreset.lmstudio.makeConfig(model: "qwen", systemPrompt: "S")
        XCTAssertNil(try request(keyless).value(forHTTPHeaderField: "Authorization"), "no empty bearer token")
        XCTAssertNil(try request(keyless).value(forHTTPHeaderField: "x-api-key"))
    }

    func testExtraHeadersCantReplaceAuthOrContentHeaders() throws {
        var config = ModelPreset.openrouter.makeConfig(apiKey: key, systemPrompt: "S")
        XCTAssertEqual(config.extraHeaders, ["HTTP-Referer": "https://github.com/kendrekaran/freefall", "X-Title": "Freefall"])
        config.extraHeaders["Authorization"] = "Bearer other"
        config.extraHeaders["content-type"] = "text/plain"
        config.extraHeaders["X-Custom"] = "1"
        let request = try request(config)
        XCTAssertEqual(request.value(forHTTPHeaderField: "Authorization"), "Bearer \(key)")
        XCTAssertEqual(request.value(forHTTPHeaderField: "content-type"), "application/json")
        XCTAssertEqual(request.value(forHTTPHeaderField: "HTTP-Referer"), "https://github.com/kendrekaran/freefall")
        XCTAssertEqual(request.value(forHTTPHeaderField: "X-Title"), "Freefall")
        XCTAssertEqual(request.value(forHTTPHeaderField: "X-Custom"), "1")
        XCTAssertNil(request.value(forHTTPHeaderField: "x-api-key"))
    }

    func testConfigNeverPrintsTheKeyOrHeaderValues() {
        var config = ModelPreset.openai.makeConfig(apiKey: key, systemPrompt: "S")
        config.extraHeaders = ["X-Secret": "header-secret-value"]
        var dumped = ""
        dump(config, to: &dumped)
        for text in [config.description, config.debugDescription, String(reflecting: config), dumped] {
            XCTAssertFalse(text.contains(key), text)
            XCTAssertFalse(text.contains("0123456789"), text)
            XCTAssertFalse(text.contains("header-secret-value"), text)
        }
        XCTAssertTrue(dumped.contains("X-Secret"), "header names are fine")
    }

    func testOpenAIEndpointNormalization() {
        func chat(_ s: String) -> String { HTTPModelWire.openAIChatURL(URL(string: s)!).absoluteString }
        XCTAssertEqual(chat("https://api.openai.com/v1"), "https://api.openai.com/v1/chat/completions")
        XCTAssertEqual(chat("https://api.openai.com/v1/"), "https://api.openai.com/v1/chat/completions")
        XCTAssertEqual(chat("https://api.openai.com/v1/chat/completions"), "https://api.openai.com/v1/chat/completions")
        XCTAssertEqual(chat("https://api.openai.com/v1/chat/completions/"), "https://api.openai.com/v1/chat/completions")
        XCTAssertEqual(chat("http://localhost:1234"), "http://localhost:1234/v1/chat/completions", "a bare host gets /v1")
        XCTAssertEqual(chat("https://generativelanguage.googleapis.com/v1beta/openai/"),
                       "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
        func models(_ s: String) -> String { HTTPModelWire.openAIModelsURL(URL(string: s)!).absoluteString }
        XCTAssertEqual(models("https://api.groq.com/openai/v1"), "https://api.groq.com/openai/v1/models")
        XCTAssertEqual(models("https://api.openai.com/v1/chat/completions"), "https://api.openai.com/v1/models")
        XCTAssertEqual(models("http://127.0.0.1:1234/"), "http://127.0.0.1:1234/v1/models")
        func anthropicModels(_ s: String) -> String { HTTPModelWire.anthropicModelsURL(URL(string: s)!).absoluteString }
        XCTAssertEqual(anthropicModels("https://api.anthropic.com"), "https://api.anthropic.com/v1/models")
        XCTAssertEqual(anthropicModels("https://api.minimax.io/anthropic/"), "https://api.minimax.io/anthropic/v1/models")
        XCTAssertEqual(anthropicModels("https://gw.example.org/v1/messages"), "https://gw.example.org/v1/models")
    }

    func testOpenAIBodyPerProvider() throws {
        let messages: [HTTPChatMessage] = [.user([.text("A")]), .assistant("look\n"), .user([.text("B")])]
        let openai = body(try request(ModelPreset.openai.makeConfig(apiKey: key, systemPrompt: "SYS"), messages: messages))
        XCTAssertEqual(openai["max_completion_tokens"] as? Int, HTTPModelRequestPlan.reasoningOutputTokens,
                       "reasoning_effort low still reasons: the reasoning must not use up the reply's budget")
        XCTAssertNil(openai["max_tokens"], "OpenAI's reasoning models reject max_tokens")
        XCTAssertEqual(openai["stream_options"] as? [String: Bool], ["include_usage": true])
        XCTAssertEqual(openai["reasoning_effort"] as? String, "low")
        XCTAssertNil(openai["temperature"])
        XCTAssertNil(openai["thinking"])
        let sent = try XCTUnwrap(openai["messages"] as? [[String: Any]])
        XCTAssertEqual(sent.map { $0["role"] as? String }, ["system", "user", "assistant", "user"])
        XCTAssertEqual(sent.map { $0["content"] as? String }, ["SYS", "A", "look\n", "B"])

        let groq = body(try request(ModelPreset.groq.makeConfig(apiKey: key, systemPrompt: "SYS"), messages: messages))
        XCTAssertEqual(groq["max_tokens"] as? Int, HTTPModelRequestPlan.reasoningOutputTokens)
        XCTAssertNil(groq["max_completion_tokens"])
        XCTAssertNil(groq["stream_options"])
        XCTAssertEqual(groq["reasoning_effort"] as? String, "low")

        let gemini = body(try request(ModelPreset.gemini.makeConfig(apiKey: key, systemPrompt: "SYS"), messages: messages))
        XCTAssertEqual(gemini["reasoning_effort"] as? String, "low", "gemini-3.8-flash rejects none; low is its lowest")
        XCTAssertEqual(gemini["max_tokens"] as? Int, HTTPModelRequestPlan.reasoningOutputTokens)
        XCTAssertNil(gemini["stream_options"])

        var local = ModelPreset.lmstudio.makeConfig(model: "qwen3-8b", systemPrompt: "SYS")
        local.temperature = 0.3
        let lmstudio = body(try request(local, messages: messages))
        XCTAssertNil(lmstudio["reasoning_effort"])
        XCTAssertEqual(lmstudio["temperature"] as? Double, 0.3)
        local.temperature = .infinity
        XCTAssertNil(body(try request(local, messages: messages))["temperature"])

        let openRouterOpenAI = HTTPModelConfig(backend: .openAI, baseURL: URL(string: "https://openrouter.ai/api/v1")!,
                                               model: "x/y", apiKey: key, systemPrompt: "S")
        XCTAssertEqual(body(try request(openRouterOpenAI))["stream_options"] as? [String: Bool], ["include_usage": true])
    }

    func testOpenAIImagePartsAndTextOnlyModels() throws {
        let jpeg = Data([0xFF, 0xD8, 0xFF, 0x09])
        let messages: [HTTPChatMessage] = [.user([.jpeg(jpeg), .text("open safari")])]
        let config = ModelPreset.openai.makeConfig(apiKey: key, systemPrompt: "SYS")
        XCTAssertTrue(config.sendsImages)
        let sent = try XCTUnwrap(body(try request(config, messages: messages))["messages"] as? [[String: Any]])
        let parts = try XCTUnwrap(sent[1]["content"] as? [[String: Any]])
        XCTAssertEqual(parts.count, 2)
        XCTAssertEqual(parts[0]["type"] as? String, "image_url")
        XCTAssertEqual(parts[0]["image_url"] as? [String: String], ["url": "data:image/jpeg;base64," + jpeg.base64EncodedString()])
        XCTAssertEqual(parts[1] as? [String: String], ["type": "text", "text": "open safari"])

        let textOnly = ModelPreset.groq.makeConfig(apiKey: key, systemPrompt: "SYS")
        XCTAssertFalse(textOnly.sendsImages, "gpt-oss can't read images")
        XCTAssertTrue(ModelPreset.groq.makeConfig(model: "meta-models/muse-spark-open", apiKey: key, systemPrompt: "S").sendsImages)
        XCTAssertFalse(ModelPreset.deepseek.makeConfig(apiKey: key, systemPrompt: "S").sendsImages)
        XCTAssertFalse(ModelPreset.groq.makeConfig(model: "OpenAI/GPT-OSS-20B", apiKey: key, systemPrompt: "S").sendsImages)
        let replaced = try XCTUnwrap(body(try request(textOnly, messages: messages))["messages"] as? [[String: Any]])
        XCTAssertEqual(replaced[1]["content"] as? String, HTTPModelHistory.imageUnsupportedNote + "\n\nopen safari")
        XCTAssertEqual(HTTPModelHistory.imageUnsupportedNote,
                       "(A screenshot was taken but this model can't see images; use the element list.)")

        // The same replacement on the Anthropic and Ollama wires.
        let deepseek = try request(ModelPreset.deepseek.makeConfig(apiKey: key, systemPrompt: "S"), messages: messages)
        XCTAssertFalse(String(decoding: deepseek.httpBody ?? Data(), as: UTF8.self).contains("\"image\""))
        XCTAssertTrue(String(decoding: deepseek.httpBody ?? Data(), as: UTF8.self).contains("can't see images"))
        var ollama = ModelPreset.ollama.makeConfig(systemPrompt: "S")
        ollama.sendsImages = false
        let ollamaMessages = try XCTUnwrap(body(try request(ollama, messages: messages))["messages"] as? [[String: Any]])
        XCTAssertNil(ollamaMessages[1]["images"])
    }

    func testPresetLookupByURL() {
        func preset(_ url: String, _ backend: ModelBackend) -> String {
            ModelPreset.preset(for: URL(string: url)!, backend: backend).id
        }
        XCTAssertEqual(preset("https://api.openai.com/v1", .openAI), "openai")
        XCTAssertEqual(preset("https://api.groq.com/openai/v1/", .openAI), "groq")
        XCTAssertEqual(preset("https://generativelanguage.googleapis.com/v1beta/openai", .openAI), "gemini")
        XCTAssertEqual(preset("http://localhost:1234/v1", .openAI), "lmstudio")
        XCTAssertEqual(preset("http://127.0.0.1:1234", .openAI), "lmstudio")
        XCTAssertEqual(preset("http://localhost:8000/v1", .openAI), "custom-openai")
        XCTAssertEqual(preset("https://api.together.xyz/v1", .openAI), "custom-openai")
        XCTAssertEqual(preset("https://api.deepseek.com/anthropic", .anthropicAPI), "deepseek")
        XCTAssertEqual(preset("https://api.moonshot.ai/anthropic", .anthropicAPI), "kimi")
        XCTAssertEqual(preset("https://api.moonshot.cn/anthropic", .anthropicAPI), "custom")
        XCTAssertEqual(preset("https://openrouter.ai/api", .anthropicAPI), "openrouter")
        XCTAssertEqual(preset("https://api.minimax.io/anthropic", .anthropicAPI), "minimax")
        XCTAssertEqual(preset("http://gpu-box.lan:11434", .ollama), "ollama")
    }

    func testPresetFlags() {
        XCTAssertEqual(ModelPreset.all.filter(\.allowsCustomBaseURL).map(\.id), ["ollama", "lmstudio", "custom", "custom-openai"])
        XCTAssertEqual(ModelPreset.all.filter(\.isLocal).map(\.id), ["ollama", "lmstudio"])
        XCTAssertEqual(ModelPreset.all.filter { !$0.needsAPIKey }.map(\.id), ["opencode", "ollama", "lmstudio", "custom-openai"])
        XCTAssertEqual(ModelPreset.openai.reasoningEffort, "low")
        XCTAssertEqual(ModelPreset.groq.reasoningEffort, "low")
        XCTAssertEqual(ModelPreset.gemini.reasoningEffort, "none")
        XCTAssertEqual(ModelPreset.all.filter { $0.reasoningEffort != nil }.map(\.id), ["openai", "gemini", "groq"])
        XCTAssertEqual(ModelPreset.kimi.apiKeyHeader, .bearer)
        XCTAssertEqual(ModelPreset.openrouter.apiKeyHeader, .bearer)
        XCTAssertEqual(ModelPreset.deepseek.apiKeyHeader, .xAPIKey)
        XCTAssertEqual(ModelPreset.custom.apiKeyHeader, .both)
        XCTAssertEqual(ModelPreset.openrouter.modelsURL?.absoluteString, "https://openrouter.ai/api/v1/models")
        XCTAssertEqual(ModelPreset.deepseek.modelsURL?.absoluteString, "https://api.deepseek.com/models")
        XCTAssertEqual(ModelPreset.kimi.modelsURL?.absoluteString, "https://api.moonshot.ai/v1/models")
        XCTAssertEqual(ModelPreset.lmstudio.makeConfig(model: "m", apiKey: "lm-token", systemPrompt: "S").apiKey, "lm-token",
                       "an optional key is kept")
        XCTAssertEqual(ModelPreset.ollama.makeConfig(apiKey: "ignored", systemPrompt: "S").apiKey, "")
        XCTAssertTrue(ModelPreset.lmstudio.makeConfig(model: "m", systemPrompt: "S").compactOlderScreens, "small local context")
        XCTAssertFalse(ModelPreset.openai.makeConfig(apiKey: key, systemPrompt: "S").compactOlderScreens)
        XCTAssertEqual(ModelPreset.openai.makeConfig(apiKey: key, systemPrompt: "S").effectiveHistoryTokenBudget, 120_000)
        XCTAssertLessThan(ModelPreset.lmstudio.makeConfig(model: "m", systemPrompt: "S").effectiveHistoryTokenBudget, 16_384)
    }

    func testProviderNames() {
        let names: [(String, ModelBackend, String)] = [
            ("https://api.deepseek.com/anthropic", .anthropicAPI, "DeepSeek"),
            ("https://api.moonshot.ai/anthropic", .anthropicAPI, "Kimi"),
            ("https://api.moonshot.cn/anthropic", .anthropicAPI, "Kimi"),
            ("https://openrouter.ai/api", .anthropicAPI, "OpenRouter"),
            ("https://api.openai.com/v1", .openAI, "OpenAI"),
            ("https://generativelanguage.googleapis.com/v1beta/openai", .openAI, "Google Gemini"),
            ("https://api.groq.com/openai/v1", .openAI, "Groq"),
            ("http://localhost:1234/v1", .openAI, "LM Studio"),
            ("http://127.0.0.1:11434/v1", .openAI, "Ollama"),
            ("http://localhost:11434", .ollama, "Ollama"),
            ("https://api.minimax.io/anthropic", .anthropicAPI, "MiniMax"),
            ("https://api.anthropic.com", .anthropicAPI, "Anthropic"),
            ("https://api.together.xyz/v1", .openAI, "api.together.xyz"),
        ]
        for (url, backend, name) in names {
            XCTAssertEqual(HTTPModelConfig(backend: backend, baseURL: URL(string: url)!, model: "m", systemPrompt: "S").providerName,
                           name, url)
        }
    }

    func testValidationForOpenAICompatibleBackends() {
        XCTAssertEqual(ModelPreset.openai.makeConfig(systemPrompt: "S").validationError(), .missingAPIKey(provider: "OpenAI"))
        XCTAssertEqual(ModelPreset.gemini.makeConfig(apiKey: " ", systemPrompt: "S").validationError(),
                       .missingAPIKey(provider: "Google Gemini"))
        XCTAssertEqual(ModelPreset.kimi.makeConfig(systemPrompt: "S").validationError(), .missingAPIKey(provider: "Kimi"))
        XCTAssertNil(ModelPreset.lmstudio.makeConfig(model: "qwen3-8b", systemPrompt: "S").validationError(), "no key needed locally")
        XCTAssertEqual(ModelPreset.lmstudio.makeConfig(systemPrompt: "S").validationError(), .missingModel(provider: "LM Studio"))
        for host in ["http://192.168.1.20:8000/v1", "http://10.0.0.5:8000", "http://gpu-box.local:8000/v1", "http://172.20.1.1/v1"] {
            XCTAssertNil(ModelPreset.customOpenAI.makeConfig(model: "m", systemPrompt: "S", baseURL: URL(string: host)!)
                .validationError(), host)
        }
        XCTAssertEqual(ModelPreset.customOpenAI.makeConfig(model: "m", systemPrompt: "S",
                                                           baseURL: URL(string: "https://api.together.xyz/v1")!).validationError(),
                       .missingAPIKey(provider: "api.together.xyz"))
        XCTAssertEqual(ModelPreset.customOpenAI.makeConfig(model: "m", systemPrompt: "S",
                                                           baseURL: URL(string: "http://172.40.1.1/v1")!).validationError(),
                       .missingAPIKey(provider: "172.40.1.1"), "not a private range")
    }

    // MARK: Decoding

    private func decode(_ body: String) throws -> [HTTPStreamEvent] {
        var splitter = HTTPLineSplitter()
        var parser = SSEParser()
        var events: [HTTPStreamEvent] = []
        for line in splitter.push(contentsOf: Data(body.utf8)) {
            if let message = parser.feed(line: line) { events += try OpenAIStreamDecoder.decode(message) }
        }
        if let message = parser.finish() { events += try OpenAIStreamDecoder.decode(message) }
        return events
    }

    func testOpenAIDecoder() throws {
        let events = try decode(OAI.role + OAI.reasoning("secret plan") + OAI.text("click #3\n") + OAI.text("done")
            + OAI.finish("stop") + OAI.usage(prompt: 321, completion: 17, cached: 300) + OAI.done)
        let texts = events.compactMap { if case let .text(t) = $0 { return t } else { return nil } }
        XCTAssertEqual(texts, ["click #3\n", "done"], "reasoning is never surfaced")
        XCTAssertEqual(events.first, .started)
        XCTAssertEqual(events.last, .finished)
        XCTAssertTrue(events.contains(.stopReason("end_turn")))
        XCTAssertTrue(events.contains(.usage(HTTPUsage(input: 321, output: 17, cacheRead: 300))))

        func one(_ json: String) throws -> [HTTPStreamEvent] {
            try OpenAIStreamDecoder.decode(SSEParser.Message(event: nil, data: json))
        }
        XCTAssertEqual(try one("[DONE]"), [.finished])
        XCTAssertEqual(try one(" [DONE] "), [.finished])
        XCTAssertEqual(try one(": not json"), [])
        XCTAssertEqual(try one(#"{"choices":[{"index":0,"delta":{"content":null},"finish_reason":"length"}]}"#),
                       [.started, .stopReason("max_tokens")])
        XCTAssertEqual(try one(#"{"choices":[{"index":0,"delta":{},"finish_reason":"content_filter"}]}"#),
                       [.started, .stopReason("refusal")])
        XCTAssertEqual(try one(#"{"choices":[{"index":0,"delta":{"content":"hi"}}],"error":null}"#), [.started, .text("hi")],
                       "a null error field is not an error")
        XCTAssertEqual(try one(#"{"choices":[{"index":0,"delta":{"content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}}]}"#),
                       [.started, .text("ab")])
        XCTAssertEqual(try one(#"{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"prompt_cache_hit_tokens":4}}"#),
                       [.started, .usage(HTTPUsage(input: 5, output: 2, cacheRead: 4))])
        XCTAssertThrowsError(try one(#"{"error":{"message":"Upstream overloaded","code":502}}"#)) {
            XCTAssertEqual($0 as? HTTPModelFailure, .api(status: nil, type: nil, message: "Upstream overloaded", code: 502))
        }
    }

    // MARK: Errors

    func testOpenAIAndGeminiErrorMessages() {
        let openai = ModelPreset.openai.makeConfig(apiKey: key, systemPrompt: "S")
        let gemini = ModelPreset.gemini.makeConfig(apiKey: key, systemPrompt: "S")
        let openrouter = ModelPreset.openrouter.makeConfig(apiKey: key, systemPrompt: "S")
        func message(_ status: Int, _ body: String, _ config: HTTPModelConfig) -> String {
            HTTPModelErrors.message(for: HTTPModelErrors.failure(status: status, body: body), config: config)
        }
        let auth = message(401, #"{"error":{"message":"Incorrect API key provided: sk-test-KEY-0123456789abcdef.","type":"invalid_request_error","param":null,"code":"invalid_api_key"}}"#, openai) // gitleaks:allow (upstream test fixture, not a key)
        XCTAssertEqual(auth, "OpenAI rejected the API key (invalid api key). Check it in Freefall Settings.")
        XCTAssertTrue(TurnResult(isError: true, subtype: "error", text: auth).looksLikeAuthError)

        let badGeminiKey = message(400, #"[{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT"}}]"#, gemini)
        XCTAssertEqual(badGeminiKey, "Google Gemini rejected the API key (invalid api key). Check it in Freefall Settings.")
        XCTAssertTrue(badGeminiKey.contains("API key"))

        let cases: [(Int, String, HTTPModelConfig, String)] = [
            (404, #"{"error":{"message":"The model `gpt-9` does not exist or you do not have access to it.","type":"invalid_request_error","code":"model_not_found"}}"#,
             openai, "OpenAI couldn't find the model \"gpt-5.4-mini\" (404)"),
            (429, #"{"error":{"message":"Rate limit reached for gpt-5.4-mini","type":"requests","code":"rate_limit_exceeded"}}"#,
             openai, "OpenAI is rate limiting requests (429)"),
            (429, #"{"error":{"message":"You exceeded your current quota","type":"insufficient_quota","code":"insufficient_quota"}}"#,
             openai, "can't pay for gpt-5.4-mini"),
            (500, #"{"error":{"message":"The server had an error","type":"server_error"}}"#, openai, "OpenAI had a server error (HTTP 500)"),
            (503, #"[{"error":{"code":503,"message":"The model is overloaded.","status":"UNAVAILABLE"}}]"#, gemini,
             "Google Gemini is temporarily unavailable (503)"),
            (429, #"[{"error":{"code":429,"message":"Resource has been exhausted","status":"RESOURCE_EXHAUSTED"}}]"#, gemini,
             "Google Gemini is rate limiting requests (429)"),
            (402, #"{"error":{"code":402,"message":"Insufficient credits"}}"#, openrouter, "OpenRouter says the account can't pay"),
        ]
        for (status, body, config, expected) in cases {
            let text = message(status, body, config)
            XCTAssertTrue(text.contains(expected), text)
            XCTAssertFalse(text.contains(key))
            XCTAssertFalse(TurnResult(isError: true, subtype: "error", text: text).looksLikeAuthError, text)
        }
        let forbidden = message(403, #"{"error":{"code":403,"message":"PERMISSION_DENIED","status":"PERMISSION_DENIED"}}"#, gemini)
        XCTAssertTrue(forbidden.hasPrefix("Google Gemini rejected the API key"), forbidden)
        let inStream = HTTPModelErrors.message(for: HTTPModelFailure.api(status: nil, type: nil, message: "Upstream", code: 502), config: openrouter)
        XCTAssertTrue(inStream.contains("OpenRouter had a server error (HTTP 502)"), inStream)
        let lmstudio = ModelPreset.lmstudio.makeConfig(model: "m", systemPrompt: "S")
        XCTAssertEqual(HTTPModelErrors.transportMessage(code: URLError.cannotConnectToHost.rawValue, config: lmstudio),
                       "Couldn't connect to LM Studio at localhost:1234. Start its local server (in LM Studio: Developer tab, Start Server) and check the base URL in Freefall Settings.")
    }

    func testRejectedFeatureDetection() {
        let jpeg = Data([0xFF, 0xD8])
        let withImage: [HTTPChatMessage] = [.user([.jpeg(jpeg), .text("x")])]
        let openai = HTTPModelRequestPlan(config: ModelPreset.openai.makeConfig(apiKey: key, systemPrompt: "S"), messages: withImage)
        func failure(_ status: Int, _ message: String) -> HTTPModelFailure {
            .api(status: status, type: "invalid_request_error", message: message, code: nil)
        }
        XCTAssertEqual(failure(400, "Unrecognized request argument supplied: reasoning_effort").rejectedFeature(in: openai), .reasoningEffort)
        XCTAssertEqual(failure(400, "Invalid content type. image_url is only supported by certain models.").rejectedFeature(in: openai), .images)
        XCTAssertEqual(failure(422, "This model does not support vision").rejectedFeature(in: openai), .images)
        XCTAssertEqual(failure(404, "No endpoints found that support image input").rejectedFeature(in: openai), .images)
        XCTAssertNil(failure(401, "image not allowed").rejectedFeature(in: openai), "only 4xx request errors")
        XCTAssertEqual(failure(400, "thinking is not supported").rejectedFeature(in: openai), .reasoningEffort,
                       "OpenAI requests carry no thinking field, but reasoning_effort is how they set thinking")
        XCTAssertNil(failure(500, "reasoning failed").rejectedFeature(in: openai))
        var noImages = openai
        noImages.messages = [.user([.text("x")])]
        XCTAssertNil(failure(400, "image_url unsupported").rejectedFeature(in: noImages), "nothing to drop")
        var dropped = openai
        dropped.disabledFeatures = [.reasoningEffort, .images]
        XCTAssertNil(failure(400, "reasoning_effort image").rejectedFeature(in: dropped), "each feature is dropped once")
        let kimi = HTTPModelRequestPlan(config: ModelPreset.kimi.makeConfig(apiKey: key, systemPrompt: "S"), messages: withImage)
        XCTAssertEqual(failure(400, "thinking.type disabled is not supported for this model").rejectedFeature(in: kimi), .thinkingSetting)
        XCTAssertEqual(failure(400, "reasoning_effort is invalid").rejectedFeature(in: kimi), .thinkingSetting,
                       "Anthropic requests carry no reasoning_effort; \"effort\" points at the thinking setting")
        XCTAssertNil(failure(400, "temperature is invalid").rejectedFeature(in: kimi))
    }

    func testModelNamesInListBodies() {
        func names(_ json: String) -> [String]? { HTTPModelWire.modelNames(inListBody: Data(json.utf8)) }
        XCTAssertEqual(names(#"{"object":"list","data":[{"id":"gpt-5.4-mini"},{"id":" gpt-5.4-nano "}]}"#), ["gpt-5.4-mini", "gpt-5.4-nano"])
        XCTAssertEqual(names(#"{"data":[{"id":"models/gemini-3.8-flash"}]}"#), ["gemini-3.8-flash"])
        XCTAssertEqual(names(#"{"models":[{"name":"qwen3.6:27b"},{"model":"llama4:8b"}]}"#), ["qwen3.6:27b", "llama4:8b"])
        XCTAssertEqual(names(#"["a",{"id":"b"},{"id":""},3]"#), ["a", "b"])
        XCTAssertNil(names(#"{"error":{"message":"nope"}}"#))
        XCTAssertNil(names("<html>"))
    }
}

// MARK: - Session tests (stubbed network)

@MainActor
final class HTTPModelOpenAISessionTests: XCTestCase {
    static let key = "sk-test-KEY-0123456789abcdef" // gitleaks:allow (upstream test fixture, not a key)
    private let jpeg1 = Data([0xFF, 0xD8, 0xFF, 0x01])
    private let jpeg2 = Data([0xFF, 0xD8, 0xFF, 0x02])

    private var server: StubServer!
    private var urlSession: URLSession!
    private var config: HTTPModelConfig?
    private var session: HTTPModelSession?
    private var events: [ClaudeEvent] = []

    override func setUp() async throws {
        server = StubServer()
        urlSession = server.makeURLSession()
        config = ModelPreset.openai.makeConfig(apiKey: Self.key, systemPrompt: "SYSTEM PROMPT")
        events = []
    }

    override func tearDown() async throws {
        session?.shutdown()
        session = nil
        server.unregister()
    }

    @discardableResult
    private func makeSession(recordEvents: Bool = true) -> HTTPModelSession {
        let session = HTTPModelSession(configProvider: { [unowned self] in self.config }, urlSession: urlSession,
                                       effortStore: .inMemoryOnly)
        // These tests check how one failed attempt is reported; HTTPModelRetryTests cover retries.
        session.retryPolicy = .none
        if recordEvents { session.eventHandler = { [unowned self] in self.events.append($0) } }
        self.session = session
        return session
    }

    private var results: [TurnResult] {
        events.compactMap { if case let .result(r) = $0 { return r } else { return nil } }
    }

    private var deltas: String {
        events.compactMap { if case let .textDelta(t) = $0 { return t } else { return nil } }.joined()
    }

    private var turnEvents: [ClaudeEvent] {
        events.filter { if case .initialized = $0 { return false } else { return true } }
    }

    private func waitForResults(_ count: Int, file: StaticString = #filePath, line: UInt = #line) async {
        await waitUntil("\(count) result(s)", file: file, line: line) { self.results.count >= count }
    }

    /// The text of an OpenAI message: its string content, or its text parts joined.
    private func text(_ message: [String: Any]) -> String {
        if let string = message["content"] as? String { return string }
        let parts = message["content"] as? [[String: Any]] ?? []
        return parts.compactMap { $0["type"] as? String == "text" ? $0["text"] as? String : nil }.joined(separator: "\n\n")
    }

    private func imageURLs(_ message: [String: Any]) -> [String] {
        (message["content"] as? [[String: Any]] ?? []).compactMap {
            $0["type"] as? String == "image_url" ? ($0["image_url"] as? [String: Any])?["url"] as? String : nil
        }
    }

    private func dataURL(_ data: Data) -> String { "data:image/jpeg;base64," + data.base64EncodedString() }

    private func failingTurn(_ response: StubResponse) async throws -> String {
        server.enqueueChat(response)
        let session = self.session ?? makeSession()
        try session.send(text: "go", imageJPEG: nil, priority: nil)
        await waitForResults(results.count + 1)
        let result = try XCTUnwrap(results.last)
        XCTAssertTrue(result.isError)
        XCTAssertEqual(result.terminalReason, TurnResult.modelAPIErrorReason)
        let notice = try XCTUnwrap(result.text)
        XCTAssertFalse(notice.contains(Self.key))
        XCTAssertFalse(notice.contains("0123456789"))
        return notice
    }

    // MARK: Streaming

    func testStreamingTurnDeliversTheSameEventsAsTheAnthropicPath() async throws {
        server.enqueueChat(.sse(OAI.role + OAI.reasoning("secret reasoning") + OAI.text("click #3\n") + OAI.text("key cmd+t\n")
            + OAI.text("done") + OAI.finish() + OAI.usage(prompt: 321, completion: 17, cached: 300) + OAI.done, chunkSize: 7))
        let session = makeSession()
        try session.send(text: "hello", imageJPEG: jpeg1, priority: nil)
        XCTAssertTrue(events.isEmpty, "nothing is delivered from inside send()")
        await waitForResults(1)
        await settle()

        guard case let .initialized(_, model) = events.first else { return XCTFail("expected init first: \(events)") }
        XCTAssertEqual(model, "gpt-5.4-mini")
        let reply = "click #3\nkey cmd+t\ndone"
        XCTAssertEqual(turnEvents.first, .messageStart)
        XCTAssertEqual(turnEvents.filter { $0 == .messageStart }.count, 1)
        XCTAssertEqual(deltas, reply)
        XCTAssertEqual(Array(turnEvents.suffix(3).prefix(2)), [.messageStop, .assistant(text: reply, synthetic: false)])
        XCTAssertEqual(results.count, 1)
        let result = try XCTUnwrap(results.first)
        XCTAssertFalse(result.isError)
        XCTAssertEqual(result.subtype, "success")
        XCTAssertEqual(result.text, reply)
        XCTAssertEqual(result.inputTokens, 321)
        XCTAssertEqual(result.outputTokens, 17)
        XCTAssertEqual(result.cacheReadTokens, 300)
        XCTAssertEqual(result.terminalReason, "completed")
        XCTAssertFalse(events.contains { "\($0)".contains("secret") }, "reasoning is never surfaced")

        let request = try XCTUnwrap(server.chatRequests.first)
        XCTAssertEqual(request.url.absoluteString, "https://api.openai.com/v1/chat/completions")
        XCTAssertEqual(request.header("authorization"), "Bearer \(Self.key)")
        XCTAssertNil(request.header("x-api-key"))
        XCTAssertNil(request.header("anthropic-version"))
        XCTAssertEqual(request.header("content-type"), "application/json")
        XCTAssertEqual(request.header("accept"), "text/event-stream")
        let json = request.json
        XCTAssertEqual(json["model"] as? String, "gpt-5.4-mini")
        XCTAssertEqual(json["max_completion_tokens"] as? Int, HTTPModelRequestPlan.reasoningOutputTokens)
        XCTAssertEqual(json["reasoning_effort"] as? String, "low")
        XCTAssertEqual(json["stream"] as? Bool, true)
        let messages = request.messages
        XCTAssertEqual(messages.map { $0["role"] as? String }, ["system", "user"])
        XCTAssertEqual(messages[0]["content"] as? String, "SYSTEM PROMPT")
        XCTAssertEqual(imageURLs(messages[1]), [dataURL(jpeg1)])
        XCTAssertEqual(text(messages[1]), "hello")
    }

    func testStreamWithoutDoneIsCompleteAfterAFinishReasonButTruncatedWithout() async throws {
        server.enqueueChat(.sse(OAI.role + OAI.text("done") + OAI.finish()))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: nil, priority: nil)
        await waitForResults(1)
        XCTAssertEqual(results[0].isError, false)
        XCTAssertEqual(results[0].text, "done")

        let notice = try await failingTurn(.sse(OAI.role + OAI.text("click #1\n")))
        XCTAssertEqual(notice, "OpenAI closed the connection before the reply finished. Try again.")
        XCTAssertEqual(session.historySnapshot.last, .assistant("click #1\n"), "partial output is kept")
    }

    func testFinishReasonLength() async throws {
        server.enqueueChat(.sse(OAI.role + OAI.text("click #1\nclick #") + OAI.finish("length") + OAI.done))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: nil, priority: nil)
        await waitForResults(1)
        XCTAssertEqual(results[0].isError, false, "truncated text is still a reply, as with Anthropic max_tokens")
        XCTAssertEqual(results[0].text, "click #1\nclick #")
        XCTAssertEqual(results[0].terminalReason, TurnResult.outputLimitReason, "the last line was cut off")
        XCTAssertFalse(events.contains(.messageStop), "a cut-off message is not complete: its last line must not be parsed")

        // Cut off right after a complete line: nothing is missing, so it completes normally.
        events = []
        server.enqueueChat(.sse(OAI.role + OAI.text("click #1\n") + OAI.finish("length") + OAI.done))
        try session.send(text: "B", imageJPEG: nil, priority: nil)
        await waitForResults(1)
        XCTAssertEqual(results[0].terminalReason, "completed")
        XCTAssertTrue(events.contains(.messageStop))

        let notice = try await failingTurn(.sse(OAI.role + OAI.reasoning("long thoughts") + OAI.finish("length") + OAI.done))
        XCTAssertEqual(notice, "gpt-5.4-mini used up its \(HTTPModelRequestPlan.reasoningOutputTokens) output tokens without replying. Try again.",
                       "the message names the limit the request used")
    }

    func testInStreamErrorKeepsThePartialText() async throws {
        let session = makeSession()
        let notice = try await failingTurn(.sse(OAI.role + OAI.text("click #1\n")
            + OAI.error(["message": "Upstream provider error", "code": 502]) + OAI.done))
        XCTAssertEqual(notice, "OpenAI had a server error (HTTP 502). Try again in a moment. Details: Upstream provider error")
        XCTAssertEqual(deltas, "click #1\n")
        XCTAssertEqual(results.count, 1)
        XCTAssertEqual(session.historySnapshot, [.user([.text("go")]), .assistant("click #1\n")])
    }

    func testHTTPErrors() async throws {
        let unauthorized = try await failingTurn(.json(status: 401,
            #"{"error":{"message":"Incorrect API key provided: sk-test-KEY-0123456789abcdef","type":"invalid_request_error","code":"invalid_api_key"}}"#)) // gitleaks:allow (upstream test fixture, not a key)
        XCTAssertEqual(unauthorized, "OpenAI rejected the API key (invalid api key). Check it in Freefall Settings.")
        XCTAssertTrue(unauthorized.contains("API key") && unauthorized.contains("OpenAI"))

        let missing = try await failingTurn(.json(status: 404,
            #"{"error":{"message":"The model `gpt-5.4-mini` does not exist","type":"invalid_request_error","code":"model_not_found"}}"#))
        XCTAssertTrue(missing.hasPrefix("OpenAI couldn't find the model \"gpt-5.4-mini\" (404)."), missing)

        let limited = try await failingTurn(.json(status: 429, #"{"error":{"message":"Rate limit reached","type":"requests","code":"rate_limit_exceeded"}}"#))
        XCTAssertTrue(limited.hasPrefix("OpenAI is rate limiting requests (429)."), limited)

        let server500 = try await failingTurn(.json(status: 500, #"{"error":{"message":"The server had an error","type":"server_error"}}"#))
        XCTAssertTrue(server500.hasPrefix("OpenAI had a server error (HTTP 500)."), server500)

        let html = try await failingTurn(StubResponse(status: 502, headers: ["Content-Type": "text/html"],
                                                      steps: [.data(Data("<html><body>Bad gateway</body></html>".utf8))]))
        XCTAssertEqual(html, "OpenAI had a server error (HTTP 502). Try again in a moment.")

        let jsonWith200 = try await failingTurn(.json(status: 200, #"{"error":{"message":"Invalid model","type":"invalid_request_error"}}"#))
        XCTAssertEqual(jsonWith200, "OpenAI rejected the request (400). Details: Invalid model")
        XCTAssertEqual(results.count, 6)
    }

    func testGeminiBadKeyNamesTheProvider() async throws {
        config = ModelPreset.gemini.makeConfig(apiKey: Self.key, systemPrompt: "S")
        let notice = try await failingTurn(.json(status: 400,
            #"[{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT"}}]"#))
        XCTAssertEqual(notice, "Google Gemini rejected the API key (invalid api key). Check it in Freefall Settings.")
        XCTAssertEqual(server.chatRequests.count, 1, "a key error is not retried")
        XCTAssertEqual(server.chatRequests[0].url.absoluteString,
                       "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
    }

    func testNonStreamingJSONReplyIsAccepted() async throws {
        server.enqueueChat(.json(status: 200, #"{"id":"c","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"done","reasoning_content":"hmm"},"finish_reason":"stop"}],"usage":{"prompt_tokens":9,"completion_tokens":1}}"#))
        try makeSession().send(text: "A", imageJPEG: nil, priority: nil)
        await waitForResults(1)
        XCTAssertEqual(results[0].isError, false)
        XCTAssertEqual(results[0].text, "done")
        XCTAssertEqual(results[0].inputTokens, 9)
        XCTAssertEqual(turnEvents.first, .messageStart)
        XCTAssertEqual(deltas, "done")
    }

    // MARK: Interrupts and history

    func testInterruptMidStreamGivesExactlyOneResult() async throws {
        let gate = StubGate()
        server.enqueueChat(.sse(OAI.role + OAI.text("click #1\n") + OAI.text("cli"), then: gate,
                                OAI.text("ck #2\n") + OAI.finish() + OAI.done),
                           .sse(OAI.reply(["done"])))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: nil, priority: nil)
        await waitUntil("partial text") { self.deltas == "click #1\ncli" }
        let before = events.count
        session.interrupt()
        XCTAssertEqual(events.count, before, "nothing is delivered from inside interrupt()")
        await waitForResults(1)
        XCTAssertEqual(events.count, before + 2)
        XCTAssertEqual(events[before], .messageStop)
        XCTAssertEqual(results[0].subtype, "interrupted")
        XCTAssertEqual(results[0].text, "click #1\ncli")
        gate.open()
        await settle(80)
        XCTAssertEqual(events.count, before + 2, "the aborted stream delivers nothing more")
        XCTAssertEqual(session.historySnapshot, [.user([.text("A")]), .assistant("click #1\ncli")])

        try session.send(text: "B", imageJPEG: nil, priority: nil)
        await waitForResults(2)
        XCTAssertEqual(results.count, 2)
        let messages = server.chatRequests[1].messages
        XCTAssertEqual(messages.map { $0["role"] as? String }, ["system", "user", "assistant", "user"])
        XCTAssertEqual(messages.map { text($0) }, ["SYSTEM PROMPT", "A", "click #1\ncli", "B"])
    }

    func testMultiTurnHistoryKeepsOnlyTheNewestImage() async throws {
        config?.exampleUser = "EXAMPLE"
        config?.exampleReply = "look"
        server.enqueueChat(.sse(OAI.reply(["look\n"])), .sse(OAI.reply(["done"])))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: jpeg1, priority: nil)
        await waitForResults(1)
        try session.send(text: "B", imageJPEG: jpeg2, priority: nil)
        await waitForResults(2)
        let messages = server.chatRequests[1].messages
        XCTAssertEqual(messages.map { $0["role"] as? String }, ["system", "user", "assistant", "user", "assistant", "user"])
        XCTAssertEqual(text(messages[1]), "EXAMPLE")
        XCTAssertEqual(text(messages[2]), "look")
        XCTAssertEqual(messages[3]["content"] as? String, HTTPModelHistory.omittedScreenshotNote + "\n\nA")
        XCTAssertEqual(text(messages[4]), "look\n")
        XCTAssertEqual(imageURLs(messages[5]), [dataURL(jpeg2)])
        XCTAssertEqual(text(messages[5]), "B")
        XCTAssertEqual(session.historySnapshot.count, 4, "the example is never stored")
    }

    func testFailedTurnMergesTheNextUserMessage() async throws {
        server.enqueueChat(.json(status: 500, #"{"error":{"message":"boom","type":"server_error"}}"#), .sse(OAI.reply(["done"])))
        let session = makeSession()
        try session.send(text: "1", imageJPEG: nil, priority: nil)
        try session.send(text: "2", imageJPEG: nil, priority: nil)
        await waitForResults(2)
        XCTAssertEqual(results.map(\.isError), [true, false])
        let messages = server.chatRequests[1].messages
        XCTAssertEqual(messages.map { $0["role"] as? String }, ["system", "user"], "never two consecutive user messages")
        XCTAssertEqual(text(messages[1]), "1\n\n2")
    }

    // MARK: Images and optional features

    func testTextOnlyModelGetsANoteInsteadOfTheScreenshot() async throws {
        config = ModelPreset.groq.makeConfig(apiKey: Self.key, systemPrompt: "S")
        server.enqueueChat(.sse(OAI.reply(["look\n"])), .sse(OAI.reply(["done"])))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: jpeg1, priority: nil)
        await waitForResults(1)
        try session.send(text: "B", imageJPEG: jpeg2, priority: nil)
        await waitForResults(2)
        for request in server.chatRequests {
            XCTAssertFalse(request.bodyText.contains("image_url"), request.bodyText)
            XCTAssertFalse(request.bodyText.contains(jpeg1.base64EncodedString()))
            XCTAssertEqual(request.url.absoluteString, "https://api.groq.com/openai/v1/chat/completions")
            XCTAssertEqual(request.json["max_tokens"] as? Int, HTTPModelRequestPlan.reasoningOutputTokens)
        }
        let last = server.chatRequests[1].messages
        XCTAssertEqual(last[3]["content"] as? String, HTTPModelHistory.imageUnsupportedNote + "\n\nB")
        XCTAssertEqual(session.historySnapshot[0], .user([.text(HTTPModelHistory.imageUnsupportedNote), .text("A")]),
                       "the history keeps the image-less form")
    }

    func testImageRejectionIsRetriedWithoutImagesAndRemembered() async throws {
        server.enqueueChat(.json(status: 400,
            #"{"error":{"message":"Invalid content type. image_url is only supported by certain models.","type":"invalid_request_error","param":"messages.[1].content.[0].type","code":null}}"#),
                           .sse(OAI.reply(["look\n"])), .sse(OAI.reply(["done"])))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: jpeg1, priority: nil)
        await waitForResults(1)
        XCTAssertEqual(results[0].isError, false)
        XCTAssertEqual(results[0].text, "look\n")
        XCTAssertEqual(server.chatRequests.count, 2, "retried once")
        XCTAssertTrue(server.chatRequests[0].bodyText.contains("image_url"))
        XCTAssertFalse(server.chatRequests[1].bodyText.contains("image_url"))
        XCTAssertTrue(server.chatRequests[1].bodyText.contains("can't see images"))
        XCTAssertEqual(session.historySnapshot[0], .user([.text(HTTPModelHistory.imageUnsupportedNote), .text("A")]))

        try session.send(text: "B", imageJPEG: jpeg2, priority: nil)
        await waitForResults(2)
        XCTAssertEqual(server.chatRequests.count, 3, "no second rejection")
        XCTAssertFalse(server.chatRequests[2].bodyText.contains("image_url"), "remembered for the model")
        XCTAssertEqual(results.count, 2)
    }

    func testImageRejectionOnTheAnthropicPath() async throws {
        config = ModelPreset.openrouter.makeConfig(model: "moonshotai/kimi-k3", apiKey: Self.key, systemPrompt: "S")
        server.enqueueChat(.json(status: 404, #"{"error":{"code":404,"message":"No endpoints found that support image input"}}"#),
                           .sse(SSE.reply(["done"])))
        try makeSession().send(text: "A", imageJPEG: jpeg1, priority: nil)
        await waitForResults(1)
        XCTAssertEqual(results[0].isError, false)
        XCTAssertEqual(server.chatRequests.count, 2)
        XCTAssertTrue(server.chatRequests[0].bodyText.contains("\"image\""))
        XCTAssertFalse(server.chatRequests[1].bodyText.contains("\"image\""))
        let request = server.chatRequests[1]
        XCTAssertEqual(request.url.absoluteString, "https://openrouter.ai/api/v1/messages")
        XCTAssertEqual(request.header("authorization"), "Bearer \(Self.key)")
        XCTAssertNil(request.header("x-api-key"))
        XCTAssertEqual(request.header("X-Title"), "Freefall")
        XCTAssertEqual(request.header("HTTP-Referer"), "https://github.com/kendrekaran/freefall")
    }

    func testReasoningEffortRejectionIsRetriedWithoutItAndRemembered() async throws {
        config = ModelPreset.groq.makeConfig(model: "meta-models/muse-spark-open", apiKey: Self.key, systemPrompt: "S")
        server.enqueueChat(.json(status: 400, #"{"error":{"message":"`reasoning_effort` is not supported with this model","type":"invalid_request_error"}}"#),
                           .sse(OAI.reply(["a"])), .sse(OAI.reply(["b"])))
        let session = makeSession()
        try session.send(text: "1", imageJPEG: jpeg1, priority: nil)
        await waitForResults(1)
        XCTAssertEqual(results[0].text, "a")
        XCTAssertEqual(server.chatRequests.count, 2)
        XCTAssertEqual(server.chatRequests[0].json["reasoning_effort"] as? String, "low")
        XCTAssertNil(server.chatRequests[1].json["reasoning_effort"])
        XCTAssertTrue(server.chatRequests[1].bodyText.contains("image_url"), "only the rejected feature is dropped")
        try session.send(text: "2", imageJPEG: nil, priority: nil)
        await waitForResults(2)
        XCTAssertNil(server.chatRequests[2].json["reasoning_effort"], "remembered for later turns")
    }

    func testKimiThinkingRejectionUsesTheExistingFallback() async throws {
        config = ModelPreset.kimi.makeConfig(apiKey: Self.key, systemPrompt: "S")
        server.enqueueChat(.json(status: 400, #"{"error":{"type":"invalid_request_error","message":"thinking type disabled is not supported by kimi-k2.7-code-highspeed"}}"#),
                           .sse(SSE.reply(["done"])))
        try makeSession().send(text: "1", imageJPEG: nil, priority: nil)
        await waitForResults(1)
        XCTAssertEqual(results[0].isError, false)
        XCTAssertEqual(server.chatRequests.count, 2)
        XCTAssertNotNil(server.chatRequests[0].json["thinking"])
        XCTAssertNil(server.chatRequests[1].json["thinking"])
        XCTAssertEqual(server.chatRequests[0].url.absoluteString, "https://api.moonshot.ai/anthropic/v1/messages")
        XCTAssertEqual(server.chatRequests[0].header("authorization"), "Bearer \(Self.key)")
        XCTAssertNil(server.chatRequests[0].header("x-api-key"))
    }

    func testDeepSeekAnthropicRequest() async throws {
        config = ModelPreset.deepseek.makeConfig(apiKey: Self.key, systemPrompt: "S")
        try makeSession().send(text: "A", imageJPEG: jpeg1, priority: nil)
        await waitForResults(1)
        let request = try XCTUnwrap(server.chatRequests.first)
        XCTAssertEqual(request.url.absoluteString, "https://api.deepseek.com/anthropic/v1/messages")
        XCTAssertEqual(request.header("x-api-key"), Self.key)
        XCTAssertNil(request.header("authorization"))
        XCTAssertEqual(request.json["thinking"] as? [String: String], ["type": "disabled"])
        XCTAssertFalse(request.bodyText.contains("\"image\""), "DeepSeek models are text only")
        XCTAssertEqual(results.first?.isError, false)
    }

    // MARK: Warm-up, test connection, model lists

    func testWarmUpHeadsTheChatEndpointWithoutTheKey() async throws {
        try makeSession().start()
        await waitUntil("warm-up") { self.server.requests.contains { $0.method == "HEAD" } }
        let warm = try XCTUnwrap(server.requests.first { $0.method == "HEAD" })
        XCTAssertEqual(warm.url.absoluteString, "https://api.openai.com/v1/chat/completions")
        XCTAssertNil(warm.header("authorization"))
        XCTAssertTrue(server.chatRequests.isEmpty, "warming up never sends a (billed) message")
    }

    func testTestConnectionForEveryBackend() async throws {
        let openai = try XCTUnwrap(config)
        server.enqueueChat(.sse(OAI.reply(["ready"])))
        let ok = await HTTPModelSession.testConnection(openai, urlSession: urlSession)
        XCTAssertTrue(ok.ok, ok.message)
        XCTAssertTrue(ok.message.hasPrefix("Connected to OpenAI (gpt-5.4-mini). First token in "), ok.message)
        XCTAssertEqual(server.chatRequests.last?.json["max_completion_tokens"] as? Int, HTTPModelRequestPlan.reasoningOutputTokens,
                       "the probe gets room for reasoning_effort low")

        server.enqueueChat(.json(status: 401, #"{"error":{"message":"Incorrect API key provided","type":"invalid_request_error","code":"invalid_api_key"}}"#))
        let denied = await HTTPModelSession.testConnection(openai, urlSession: urlSession)
        XCTAssertFalse(denied.ok)
        XCTAssertEqual(denied.message, "OpenAI rejected the API key (invalid api key). Check it in Freefall Settings.")

        let kimi = ModelPreset.kimi.makeConfig(apiKey: Self.key, systemPrompt: "S")
        server.enqueueChat(.sse(SSE.reply(["ready"])))
        let kimiResult = await HTTPModelSession.testConnection(kimi, urlSession: urlSession)
        XCTAssertTrue(kimiResult.ok, kimiResult.message)
        XCTAssertTrue(kimiResult.message.hasPrefix("Connected to Kimi (kimi-k2.7-code-highspeed)"), kimiResult.message)
        XCTAssertEqual(server.chatRequests.last?.header("authorization"), "Bearer \(Self.key)")

        let lmstudio = ModelPreset.lmstudio.makeConfig(model: "qwen3-8b", systemPrompt: "S")
        server.enqueueChat(.sse(OAI.role + OAI.text("ready") + OAI.finish() + OAI.done))
        let local = await HTTPModelSession.testConnection(lmstudio, urlSession: urlSession)
        XCTAssertTrue(local.ok, local.message)
        XCTAssertEqual(server.chatRequests.last?.url.absoluteString, "http://localhost:1234/v1/chat/completions")
        XCTAssertNil(server.chatRequests.last?.header("authorization"))

        let ollama = ModelPreset.ollama.makeConfig(systemPrompt: "S")
        server.enqueueChat(.ndjson(NDJSON.reply(["ready"])))
        let ollamaResult = await HTTPModelSession.testConnection(ollama, urlSession: urlSession)
        XCTAssertTrue(ollamaResult.ok, ollamaResult.message)

        server.enqueueChat(.json(status: 400, #"{"error":{"message":"Unrecognized request argument supplied: reasoning_effort","type":"invalid_request_error"}}"#),
                           .sse(OAI.reply(["ready"])))
        let retried = await HTTPModelSession.testConnection(ModelPreset.gemini.makeConfig(apiKey: Self.key, systemPrompt: "S"),
                                                            urlSession: urlSession)
        XCTAssertTrue(retried.ok, retried.message)

        let missing = await HTTPModelSession.testConnection(ModelPreset.groq.makeConfig(systemPrompt: "S"), urlSession: urlSession)
        XCTAssertEqual(missing.message, "Add your Groq API key in Freefall Settings.")
        XCTAssertEqual(server.chatRequests.count, 7, "no request without a key")
    }

    func testListModelsInAllFormats() async throws {
        // OpenAI format, sorted and deduplicated.
        server.setGET("/v1/models", .json(status: 200,
            #"{"object":"list","data":[{"id":"gpt-5.4-nano","object":"model"},{"id":"gpt-5.4-mini"},{"id":"gpt-5.4-mini"}]}"#))
        let openai = try await HTTPModelSession.listModels(try XCTUnwrap(config), urlSession: urlSession)
        XCTAssertEqual(openai, ["gpt-5.4-mini", "gpt-5.4-nano"])
        var request = try XCTUnwrap(server.requests.last)
        XCTAssertEqual(request.method, "GET")
        XCTAssertEqual(request.url.absoluteString, "https://api.openai.com/v1/models")
        XCTAssertEqual(request.header("authorization"), "Bearer \(Self.key)")

        // Anthropic format with the config's key headers.
        server.setGET("/v1/models", .json(status: 200,
            #"{"data":[{"type":"model","id":"claude-sonnet-5-5"},{"type":"model","id":"claude-haiku-5-5"}],"has_more":false}"#))
        let anthropic = try await HTTPModelSession.listModels(ModelPreset.anthropic.makeConfig(apiKey: Self.key, systemPrompt: "S"),
                                                              urlSession: urlSession)
        XCTAssertEqual(anthropic, ["claude-haiku-5-5", "claude-sonnet-5-5"])
        request = try XCTUnwrap(server.requests.last)
        XCTAssertEqual(request.url.absoluteString, "https://api.anthropic.com/v1/models")
        XCTAssertEqual(request.header("x-api-key"), Self.key)
        XCTAssertEqual(request.header("anthropic-version"), "2023-06-01")
        XCTAssertNil(request.header("authorization"))

        // Ollama tags.
        server.setTags(#"{"models":[{"name":"qwen3.6:27b-q4_K_M"},{"name":"gemma4:12b"}]}"#)
        let ollama = try await HTTPModelSession.listModels(ModelPreset.ollama.makeConfig(systemPrompt: "S"), urlSession: urlSession)
        XCTAssertEqual(ollama, ["gemma4:12b", "qwen3.6:27b-q4_K_M"])
        XCTAssertEqual(server.requests.last?.url.absoluteString, "http://localhost:11434/api/tags")

        // An explicit, public models URL (OpenRouter) works before a key is entered.
        server.setGET("/api/v1/models", .json(status: 200, #"{"data":[{"id":"moonshotai/kimi-k3"},{"id":"deepseek/deepseek-v4.1-flash"}]}"#))
        let openrouter = try await HTTPModelSession.listModels(ModelPreset.openrouter.makeConfig(systemPrompt: "S"),
                                                               modelsURL: ModelPreset.openrouter.modelsURL, urlSession: urlSession)
        XCTAssertEqual(openrouter, ["deepseek/deepseek-v4.1-flash", "moonshotai/kimi-k3"])
        request = try XCTUnwrap(server.requests.last)
        XCTAssertEqual(request.url.absoluteString, "https://openrouter.ai/api/v1/models")
        XCTAssertNil(request.header("authorization"))
        XCTAssertEqual(request.header("X-Title"), "Freefall")

        // Explicit URL with a key (DeepSeek): bearer.
        server.setGET("/models", .json(status: 200, #"{"object":"list","data":[{"id":"deepseek-v4-pro"},{"id":"deepseek-flash"}]}"#))
        let deepseek = try await HTTPModelSession.listModels(ModelPreset.deepseek.makeConfig(apiKey: Self.key, systemPrompt: "S"),
                                                             modelsURL: ModelPreset.deepseek.modelsURL, urlSession: urlSession)
        XCTAssertEqual(deepseek, ["deepseek-flash", "deepseek-v4-pro"])
        XCTAssertEqual(server.requests.last?.header("authorization"), "Bearer \(Self.key)")

        // Gemini ids lose their models/ prefix.
        server.setGET("/v1beta/openai/models", .json(status: 200, #"{"data":[{"id":"models/gemini-3.8-flash"}]}"#))
        let gemini = try await HTTPModelSession.listModels(ModelPreset.gemini.makeConfig(apiKey: Self.key, systemPrompt: "S"),
                                                           urlSession: urlSession)
        XCTAssertEqual(gemini, ["gemini-3.8-flash"])
    }

    func testListModelsErrors() async throws {
        func listingError(_ config: HTTPModelConfig, modelsURL: URL? = nil) async -> String? {
            do {
                _ = try await HTTPModelSession.listModels(config, modelsURL: modelsURL, urlSession: urlSession)
                return nil
            } catch {
                XCTAssertTrue(error is ModelListingError, "\(error)")
                return (error as? LocalizedError)?.errorDescription
            }
        }
        let openai = try XCTUnwrap(config)
        server.setGET("/v1/models", .json(status: 401, #"{"error":{"message":"Incorrect API key provided","type":"invalid_request_error","code":"invalid_api_key"}}"#))
        let denied = await listingError(openai)
        XCTAssertEqual(denied, "OpenAI rejected the API key (invalid api key). Check it in Freefall Settings.")

        server.setGET("/v1/models", .json(status: 404, #"{"error":"not found"}"#))
        let notFound = await listingError(ModelPreset.minimax.makeConfig(apiKey: Self.key, systemPrompt: "S"))
        XCTAssertEqual(notFound, "MiniMax doesn't offer a model list at /anthropic/v1/models (404). Type the model name instead.")

        server.setGET("/models", .json(status: 401, #"{"error":{"message":"Authentication Fails"}}"#))
        let noKey = await listingError(ModelPreset.deepseek.makeConfig(systemPrompt: "S"), modelsURL: ModelPreset.deepseek.modelsURL)
        XCTAssertEqual(noKey, "Add your DeepSeek API key in Freefall Settings.")

        let requestsBefore = server.requests.count
        let missingKey = await listingError(ModelPreset.groq.makeConfig(systemPrompt: "S"))
        XCTAssertEqual(missingKey, "Add your Groq API key in Freefall Settings.")
        XCTAssertEqual(server.requests.count, requestsBefore, "no request without a key")

        server.setGET("/v1/models", .json(status: 200, "<html>hello</html>"))
        let unreadable = await listingError(openai)
        XCTAssertEqual(unreadable, "OpenAI sent a model list Freefall couldn't read. Type the model name instead.")

        server.answerEverything(with: .failure(.cannotConnectToHost))
        let down = await listingError(ModelPreset.lmstudio.makeConfig(systemPrompt: "S"))
        XCTAssertTrue(down?.hasPrefix("Couldn't connect to LM Studio at localhost:1234.") ?? false, down ?? "")
        let ollamaDown = await listingError(ModelPreset.ollama.makeConfig(systemPrompt: "S"))
        XCTAssertEqual(ollamaDown, "Ollama isn't running. Open the Ollama app or run: ollama serve")
    }

    // MARK: Driving the real AgentController

    private func click(_ id: Int) -> Action { .click(.element(id), button: .left, count: 1, modifiers: []) }

    func testAgentControllerRunsCommandsAsTheyStream() async throws {
        let gate = StubGate()
        server.enqueueChat(.sse(OAI.role + OAI.reasoning("click #9\n") + OAI.text("click #3\nlo"), then: gate,
                                OAI.text("ok\n") + OAI.finish() + OAI.usage() + OAI.done),
                           .sse(OAI.reply(["done"])))
        let session = makeSession(recordEvents: false)
        let executor = MockExecutor()
        let ui = MockUI()
        let settings = AgentSettings(screenshotPolicy: .auto, settleDelayMs: 0, sparseElementThreshold: 5, instantCommands: false)
        let controller = AgentController(session: session, perception: MockPerception(), executor: executor, ui: ui,
                                         settings: { settings })
        controller.submit("open safari", source: .typed)
        await waitUntil("streamed click") { executor.enqueued.count == 1 }
        XCTAssertEqual(executor.enqueued, [click(3)], "the click runs while the model is still streaming; reasoning never runs")
        XCTAssertEqual(controller.phase, .acting)
        XCTAssertEqual(server.chatRequests.count, 1)

        gate.open()
        await waitUntil("idle") { controller.phase == .idle }
        XCTAssertEqual(executor.performed, [click(3)])
        XCTAssertEqual(server.chatRequests.count, 2)
        let messages = server.chatRequests[1].messages
        XCTAssertEqual(messages.map { $0["role"] as? String }, ["system", "user", "assistant", "user"])
        XCTAssertTrue(text(messages[1]).hasPrefix("<screen"))
        XCTAssertTrue(text(messages[1]).hasSuffix("<user>open safari</user>"))
        XCTAssertEqual(text(messages[2]), "click #3\nlook\n")
        XCTAssertTrue(text(messages[3]).hasSuffix("Continue the task. Reply with commands only."), text(messages[3]))
        XCTAssertTrue(ui.errors.isEmpty, "\(ui.errors)")
    }

    func testAgentControllerShowsTheProvidersKeyError() async throws {
        server.enqueueChat(.json(status: 401, #"{"error":{"message":"Incorrect API key provided","type":"invalid_request_error","code":"invalid_api_key"}}"#))
        let executor = MockExecutor()
        let ui = MockUI()
        let controller = AgentController(session: makeSession(recordEvents: false), perception: MockPerception(),
                                         executor: executor, ui: ui, settings: { AgentSettings(settleDelayMs: 0, instantCommands: false) })
        controller.submit("open safari", source: .typed)
        await waitUntil("error") { if case .error = controller.phase { return true } else { return false } }
        XCTAssertEqual(ui.errors, ["OpenAI rejected the API key (invalid api key). Check it in Freefall Settings."])
    }
}
