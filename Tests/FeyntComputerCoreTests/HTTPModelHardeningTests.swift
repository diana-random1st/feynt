import XCTest
@testable import FeyntComputerCore

// MARK: - Pure tests: request rules, error classification, URLs

/// Output limits, rejected-feature fallbacks, host handling, cleartext keys, redaction and inline reasoning.
final class HTTPModelHardeningConfigTests: XCTestCase {
    private let key = "sk-test-KEY-0123456789abcdef" // gitleaks:allow (upstream test fixture, not a key)
    private let jpeg = Data([0xFF, 0xD8, 0xFF, 0x01])

    private func plan(_ config: HTTPModelConfig, disabled: Set<HTTPModelFeature> = [],
                      messages: [HTTPChatMessage]? = nil) -> HTTPModelRequestPlan {
        HTTPModelRequestPlan(config: config, messages: messages ?? [.user([.jpeg(jpeg), .text("x")])],
                             disabledFeatures: disabled)
    }

    private func body(_ plan: HTTPModelRequestPlan) throws -> [String: Any] {
        let request = try HTTPModelWire.chatRequest(for: plan)
        return (request.httpBody.flatMap { try? JSONSerialization.jsonObject(with: $0) } as? [String: Any]) ?? [:]
    }

    private func config(_ preset: ModelPreset, model: String? = nil, baseURL: String? = nil,
                        apiKey: String? = nil) -> HTTPModelConfig {
        preset.makeConfig(model: model ?? (preset.defaultModel.isEmpty ? "m" : preset.defaultModel),
                          apiKey: apiKey ?? key, systemPrompt: "S", baseURL: baseURL.flatMap(URL.init(string:)))
    }

    // MARK: Output limit

    func testOutputLimitLeavesRoomForReasoning() throws {
        let reasoning = HTTPModelRequestPlan.reasoningOutputTokens
        XCTAssertEqual(plan(config(.openai)).outputTokenLimit, reasoning, "reasoning_effort low still reasons")
        XCTAssertEqual(plan(config(.groq)).outputTokenLimit, reasoning)
        XCTAssertEqual(plan(config(.gemini)).outputTokenLimit, reasoning, "gemini-3.8-flash starts at low, which reasons")
        XCTAssertEqual(plan(config(.gemini, model: "gemini-2.5-flash")).outputTokenLimit, 1024,
                       "reasoning_effort none: no reasoning")
        XCTAssertEqual(plan(config(.gemini), disabled: [.reasoningEffort]).outputTokenLimit, reasoning,
                       "after Gemini rejected none, the model thinks at its default")
        XCTAssertEqual(plan(config(.minimax)).outputTokenLimit, 1024, "thinking disabled")
        XCTAssertEqual(plan(config(.kimi)).outputTokenLimit, 1024)
        XCTAssertEqual(plan(config(.kimi), disabled: [.thinkingSetting]).outputTokenLimit, reasoning,
                       "Kimi coding models think once the disabled setting was rejected")
        XCTAssertEqual(plan(config(.anthropic, model: "claude-opus-5-5")).outputTokenLimit, reasoning,
                       "Opus can only lower its effort")
        XCTAssertEqual(plan(config(.anthropic, model: "claude-haiku-5-5")).outputTokenLimit, 1024)
        XCTAssertEqual(plan(config(.lmstudio, model: "qwen3-8b")).outputTokenLimit, 1024, "small local context")
        XCTAssertEqual(plan(config(.ollama)).outputTokenLimit, 1024)

        XCTAssertEqual(try body(plan(config(.anthropic, model: "claude-opus-5-5")))["max_tokens"] as? Int, reasoning)
        XCTAssertEqual(try body(plan(config(.minimax)))["max_tokens"] as? Int, 1024)
        var big = config(.openai)
        big.maxTokens = 20_000
        XCTAssertEqual(plan(big).outputTokenLimit, 20_000, "a larger configured limit is kept")
    }

    // MARK: Rejected features

    private func failure(_ status: Int, _ message: String) -> HTTPModelFailure {
        .api(status: status, type: "invalid_request_error", message: message, code: nil)
    }

    func testGeminiThinkingOnlyModelRejectsReasoningEffortNone() {
        let gemini = plan(config(.gemini))
        let wrapped = HTTPModelErrors.failure(status: 400, body: #"""
            [{"error":{"code":400,"message":"Budget 0 is invalid. This model only works in thinking mode.","status":"INVALID_ARGUMENT"}}]
            """#)
        XCTAssertEqual(wrapped.rejectedFeature(in: gemini), .reasoningEffort)
        XCTAssertEqual(failure(422, "reasoning_effort must be one of low, medium, high").rejectedFeature(in: gemini), .reasoningEffort)
        XCTAssertNil(wrapped.rejectedFeature(in: plan(config(.gemini), disabled: [.reasoningEffort, .images])),
                     "dropped once only")
    }

    func testMaxCompletionTokensFallback() throws {
        let azure = config(.customOpenAI, model: "o9-mini", baseURL: "https://my-deployment.openai.azure.com/openai/v1")
        let first = plan(azure)
        XCTAssertTrue(first.sendsMaxTokensField)
        XCTAssertNotNil(try body(first)["max_tokens"])
        let rejection = failure(400, "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.")
        XCTAssertEqual(rejection.rejectedFeature(in: first), .maxTokensField)

        let retry = plan(azure, disabled: [.maxTokensField])
        let retryBody = try body(retry)
        XCTAssertNil(retryBody["max_tokens"])
        XCTAssertEqual(retryBody["max_completion_tokens"] as? Int, 1024)
        XCTAssertNil(rejection.rejectedFeature(in: retry), "nothing left to switch")
        XCTAssertNil(rejection.rejectedFeature(in: plan(config(.openai))), "OpenAI itself already gets max_completion_tokens")
        XCTAssertNil(rejection.rejectedFeature(in: plan(config(.minimax))), "Anthropic-format requests need max_tokens")
    }

    func testTextOnlyModelRejectingContentPartsDropsImages() {
        let groq = plan(config(.groq, model: "meta-models/some-text-model"))
        XCTAssertTrue(groq.sendsImages)
        let schema = failure(400, "'messages.1' : for 'role:user' the following must be satisfied[('messages.1.content' : value must be a string)]")
        XCTAssertEqual(schema.rejectedFeature(in: groq), .images)
        let textOnly = plan(config(.groq, model: "meta-models/some-text-model"), messages: [.user([.text("x")])])
        XCTAssertNil(schema.rejectedFeature(in: textOnly), "no image in the request: nothing to drop")
    }

    func testClaudeIdsWithDotsAndEffortRejections() {
        XCTAssertEqual(HTTPModelWire.noThinkingSettings(model: "anthropic/claude-opus-5.5").effort, "low")
        XCTAssertNil(HTTPModelWire.noThinkingSettings(model: "anthropic/claude-opus-5.5").thinking)
        XCTAssertEqual(HTTPModelWire.noThinkingSettings(model: "anthropic/claude-sonnet-5.5").thinking, "between_tools")
        XCTAssertEqual(HTTPModelWire.noThinkingSettings(model: "anthropic/claude-haiku-5.5").thinking, "disabled")
        XCTAssertEqual(HTTPModelWire.noThinkingSettings(model: "Claude-Opus-5-5").effort, "low")

        let opus = plan(config(.openrouter, model: "anthropic/claude-opus-5.5"))
        XCTAssertEqual(failure(400, "output_config: Extra inputs are not permitted").rejectedFeature(in: opus), .thinkingSetting)
        XCTAssertEqual(failure(400, "unknown field: effort").rejectedFeature(in: opus), .thinkingSetting)
    }

    // MARK: Hosts

    func testTrailingDotHosts() throws {
        let dotted = URL(string: "https://API.Anthropic.com./")!
        XCTAssertTrue(HTTPModelConfig.isAnthropicHost(dotted))
        XCTAssertEqual(HTTPModelConfig.normalizedHost(dotted), "api.anthropic.com")
        let custom = config(.custom, model: "claude-haiku-5-5", baseURL: "https://api.anthropic.com./")
        XCTAssertEqual(custom.providerName, "Anthropic")
        let request = try HTTPModelWire.chatRequest(for: plan(custom))
        XCTAssertEqual(request.value(forHTTPHeaderField: "x-api-key"), key)
        XCTAssertNil(request.value(forHTTPHeaderField: "Authorization"), "Anthropic never gets an Authorization header")
        XCTAssertEqual(ModelPreset.preset(for: URL(string: "https://api.openai.com./v1")!, backend: .openAI).id, "openai")
    }

    func testLocalNetworkHosts() {
        for local in ["http://localhost:1234", "http://127.0.0.2", "http://[::1]:8000", "http://gpu-box.local:1234/v1",
                      "http://172.16.0.1", "http://172.31.255.1", "http://192.168.1.2", "http://10.1.2.3",
                      "http://[fd12:3456::1]:8000", "http://box.lan", "http://gpu-box.local./v1"] {
            XCTAssertTrue(HTTPModelConfig.isLocalNetwork(URL(string: local)!), local)
        }
        for remote in ["http://localhost.example.com", "http://api.localai.app/v1", "http://172.32.0.1", "http://10.example.com",
                       "http://203.0.113.7:8000", "http://1.2.3.4.5", "https://api.openai.com/v1"] {
            XCTAssertFalse(HTTPModelConfig.isLocalNetwork(URL(string: remote)!), remote)
        }
    }

    func testOpenAICompatibleServersOnTheLANGetTheSmallContextTreatment() {
        let lan = config(.customOpenAI, model: "qwen3-14b", baseURL: "http://gpu-box.local:1234/v1", apiKey: "")
        XCTAssertTrue(lan.compactOlderScreens)
        XCTAssertTrue(lan.hasSmallContextWindow)
        XCTAssertLessThan(lan.effectiveHistoryTokenBudget, lan.ollamaContextLength)
        let lanIP = config(.customOpenAI, model: "m", baseURL: "http://192.168.1.40:8000/v1", apiKey: "")
        XCTAssertTrue(lanIP.compactOlderScreens)
        let remote = config(.customOpenAI, model: "m", baseURL: "https://api.together.xyz/v1")
        XCTAssertFalse(remote.compactOlderScreens)
        XCTAssertEqual(remote.effectiveHistoryTokenBudget, 120_000)
    }

    // MARK: Cleartext keys

    func testAKeyIsNeverSentOverPlainHTTPToTheInternet() {
        let remote = config(.customOpenAI, model: "m", baseURL: "http://203.0.113.7:8000/v1")
        XCTAssertEqual(remote.validationError(), .insecureBaseURL(provider: "203.0.113.7"))
        let message = HTTPModelSessionError.insecureBaseURL(provider: "203.0.113.7").errorDescription ?? ""
        XCTAssertTrue(message.contains("https://"), message)
        XCTAssertEqual(config(.custom, model: "m", baseURL: "http://gateway.example.com/anthropic").validationError(),
                       .insecureBaseURL(provider: "gateway.example.com"))
        XCTAssertEqual(config(.customOpenAI, model: "m", baseURL: "http://203.0.113.7:8000/v1", apiKey: "").validationError(),
                       .missingAPIKey(provider: "203.0.113.7"), "no key, nothing to leak (but the server needs one)")
        XCTAssertNil(config(.customOpenAI, model: "m", baseURL: "http://192.168.1.40:8000/v1").validationError(),
                     "a key to a LAN server over http is the user's choice")
        XCTAssertNil(config(.lmstudio, model: "m", apiKey: "lm-studio").validationError())
        XCTAssertNil(config(.customOpenAI, model: "m", baseURL: "https://203.0.113.7:8000/v1").validationError())
    }

    // MARK: Redaction

    func testCredentialsInTheBaseURLAreNeverPrinted() {
        let secretURL = "https://user:tok-SECRET-1@gateway.example/v1?key=SECRET-2#SECRET-3"
        let config = config(.customOpenAI, model: "m", baseURL: secretURL)
        XCTAssertFalse(config.description.contains("SECRET"), config.description)
        XCTAssertTrue(config.description.contains("https://gateway.example/v1"), config.description)
        XCTAssertFalse(String(reflecting: config).contains("SECRET"))
        var dumped = ""
        dump(config, to: &dumped)
        XCTAssertFalse(dumped.contains("SECRET"), dumped)
        XCTAssertFalse(dumped.contains(key))
        XCTAssertEqual(HTTPModelConfig.redactedURLString(URL(string: "https://api.openai.com/v1")!), "https://api.openai.com/v1")
        XCTAssertFalse(HTTPModelConfig.redactedURLString(URL(string: secretURL)!).contains("SECRET"))
    }

    // MARK: Sign-in detection

    func testAuthDetectionMatches401OnlyAsAWholeNumber() {
        func looksLikeAuth(_ text: String) -> Bool { TurnResult(isError: true, subtype: "error", text: text).looksLikeAuthError }
        XCTAssertFalse(looksLikeAuth("Groq rejected the request (400). Details: requested 140123 tokens"))
        XCTAssertFalse(looksLikeAuth("limit 4010 reached"))
        XCTAssertTrue(looksLikeAuth("API Error: 401 {\"type\":\"error\"}"))
        XCTAssertTrue(looksLikeAuth("HTTP 401"))
        XCTAssertTrue(looksLikeAuth("Not logged in · Please run /login"))
    }

    // MARK: Redirects

    func testRedirectsAreOnlyFollowedWithinTheSameOrigin() {
        func allows(_ from: String, _ to: String) -> Bool {
            HTTPRedirectGuard.allowsRedirect(from: URL(string: from), to: URL(string: to))
        }
        XCTAssertTrue(allows("https://api.example.com/v1/messages", "https://api.example.com/v2/messages"))
        XCTAssertTrue(allows("https://api.example.com/v1", "https://API.example.com.:443/v1/"))
        XCTAssertFalse(allows("https://api.example.com/v1", "https://evil.example/v1"))
        XCTAssertFalse(allows("https://api.example.com/v1", "http://api.example.com/v1"), "no downgrade to http")
        XCTAssertFalse(allows("http://localhost:18765/v1", "http://127.0.0.1:18765/v1"))
        XCTAssertFalse(allows("http://localhost:1234/v1", "http://localhost:4321/v1"))
        XCTAssertFalse(allows("https://api.example.com/v1", "not a url"))

        let request = URLRequest(url: URL(string: "https://api.example.com/v1/messages")!)
        let redirect = HTTPURLResponse(url: request.url!, statusCode: 307, httpVersion: nil,
                                       headerFields: ["Location": "https://Evil.example/steal"])!
        XCTAssertEqual(HTTPRedirectGuard.failure(for: redirect, request: request), .redirected(host: "evil.example"))
        let ok = HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
        XCTAssertNil(HTTPRedirectGuard.failure(for: ok, request: request))
        let minimax = ModelPreset.minimax.makeConfig(apiKey: key, systemPrompt: "S")
        let message = HTTPModelErrors.message(for: HTTPModelFailure.redirected(host: "evil.example"), config: minimax)
        XCTAssertTrue(message.hasPrefix("MiniMax redirected the request to another server (evil.example)."), message)
    }

    // MARK: Inline reasoning

    private func filtered(_ chunks: [String], holds: Bool = false) -> String {
        var filter = ThinkTagFilter(holdsUntaggedStart: holds)
        return chunks.map { filter.feed($0) }.joined() + filter.finish()
    }

    /// Every way of splitting `text` into two chunks gives `expected`.
    private func assertAllSplits(_ text: String, _ expected: String, holds: Bool = false,
                                 file: StaticString = #filePath, line: UInt = #line) {
        let characters = Array(text)
        for cut in 0...characters.count {
            let chunks = [String(characters[..<cut]), String(characters[cut...])]
            XCTAssertEqual(filtered(chunks, holds: holds), expected, "split at \(cut)", file: file, line: line)
        }
        XCTAssertEqual(filtered(characters.map(String.init), holds: holds), expected, "one character at a time",
                       file: file, line: line)
    }

    func testThinkTagFilter() {
        assertAllSplits("<think>\nI should click #4\ntype \"password\"\n</think>\n\nclick #2\ndone", "click #2\ndone")
        assertAllSplits("\n<think>plan</think>look\n", "look\n")
        assertAllSplits("click #1\n<think>hmm</think>\ndone", "click #1\ndone")
        assertAllSplits("click #1\ntype \"a < b\"\n", "click #1\ntype \"a < b\"\n")
        assertAllSplits("click #1\n", "click #1\n")
        assertAllSplits("<think>never closed\nclick #9", "")
        assertAllSplits("click #1\n</think>done", "click #1\ndone", holds: false)
        // The opening tag was in the prompt template: only </think> shows.
        assertAllSplits("I should click #4\n</think>\n\nclick #2\n", "click #2\n", holds: true)
        assertAllSplits("click #2\ndone", "click #2\ndone", holds: true)
        assertAllSplits("<think>a</think>click #2\n</think>x", "click #2\nx", holds: true)

        var streaming = ThinkTagFilter()
        XCTAssertEqual(streaming.feed("click #1\nclick"), "click #1\nclick", "visible text streams without delay")
        XCTAssertEqual(streaming.feed(" #2\n<thi"), " #2\n", "a possible tag start is held")
        XCTAssertEqual(streaming.feed("nk>secret</think>ok"), "ok")

        XCTAssertTrue(ThinkTagFilter.mayOpenUntagged(model: "deepseek-r1-distill-qwen-32b"))
        XCTAssertTrue(ThinkTagFilter.mayOpenUntagged(model: "Qwen/QwQ-32B"))
        XCTAssertTrue(ThinkTagFilter.mayOpenUntagged(model: "deepseek-reasoner"))
        XCTAssertFalse(ThinkTagFilter.mayOpenUntagged(model: "gpt-5.4-mini"))
        XCTAssertFalse(ThinkTagFilter.mayOpenUntagged(model: "openai/gpt-oss-120b"))
        XCTAssertFalse(ThinkTagFilter.mayOpenUntagged(model: "llama-r10"))
    }
}

// MARK: - Session tests (stubbed network)

@MainActor
final class HTTPModelHardeningSessionTests: XCTestCase {
    static let key = "sk-test-KEY-0123456789abcdef" // gitleaks:allow (upstream test fixture, not a key)

    private var server: StubServer!
    private var urlSession: URLSession!
    private var config: HTTPModelConfig?
    private var session: HTTPModelSession?
    private var events: [ClaudeEvent] = []

    override func setUp() async throws {
        server = StubServer()
        urlSession = server.makeURLSession()
        events = []
    }

    override func tearDown() async throws {
        session?.shutdown()
        session = nil
        server.unregister()
    }

    private func makeSession() -> HTTPModelSession {
        let session = HTTPModelSession(configProvider: { [unowned self] in self.config }, urlSession: urlSession,
                                       effortStore: .inMemoryOnly)
        // These tests check how one failed attempt is reported; HTTPModelRetryTests cover retries.
        session.retryPolicy = .none
        session.eventHandler = { [unowned self] in self.events.append($0) }
        self.session = session
        return session
    }

    private var results: [TurnResult] {
        events.compactMap { if case let .result(r) = $0 { return r } else { return nil } }
    }

    private var deltas: String {
        events.compactMap { if case let .textDelta(t) = $0 { return t } else { return nil } }.joined()
    }

    private func turn(_ text: String = "go") async throws -> TurnResult {
        let count = results.count
        try (session ?? makeSession()).send(text: text, imageJPEG: nil, priority: nil)
        await waitUntil("result") { self.results.count > count }
        return try XCTUnwrap(results.last)
    }

    func testInlineReasoningNeverReachesTheParser() async throws {
        config = ModelPreset.groq.makeConfig(model: "qwen/qwen3-32b", apiKey: Self.key, systemPrompt: "S")
        server.enqueueChat(.sse(OAI.role + OAI.text("<think>\nThe user wants Safari.\nclick #4\n</think>\n\nclick #2\n")
            + OAI.text("done") + OAI.finish() + OAI.done, chunkSize: 5))
        let result = try await turn()
        XCTAssertFalse(result.isError)
        XCTAssertEqual(deltas, "click #2\ndone")
        XCTAssertEqual(result.text, "click #2\ndone")
        XCTAssertEqual(session?.historySnapshot.last, .assistant("click #2\ndone"), "reasoning stays out of the history")
    }

    func testReasoningWithoutItsOpeningTagIsHeldBackForR1StyleModels() async throws {
        config = ModelPreset.customOpenAI.makeConfig(model: "deepseek-r1-distill-qwen-32b", systemPrompt: "S",
                                                     baseURL: URL(string: "http://192.168.1.40:8000/v1"))
        server.enqueueChat(.sse(OAI.role + OAI.text("Okay, I should type \"hunter2\"\n")
            + OAI.text("type \"hunter2\"\n</thi") + OAI.text("nk>\n\nclick #2\n") + OAI.finish() + OAI.done))
        let result = try await turn()
        XCTAssertEqual(deltas, "click #2\n")
        XCTAssertFalse(result.isError)
    }

    func testNonStreamedReplyDropsReasoningWithOrWithoutTheOpeningTag() async throws {
        config = ModelPreset.customOpenAI.makeConfig(model: "some-model", systemPrompt: "S",
                                                     baseURL: URL(string: "http://localhost:8080/v1"))
        server.enqueueChat(.json(status: 200, #"""
            {"id":"c","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"thinking: click #9\n</think>\nclick #2\n"},"finish_reason":"stop"}]}
            """#))
        _ = try await turn()
        XCTAssertEqual(deltas, "click #2\n")
    }

    func testMaxTokensRejectionSwitchesToMaxCompletionTokensForTheSession() async throws {
        config = ModelPreset.customOpenAI.makeConfig(model: "o9-mini", apiKey: Self.key, systemPrompt: "S",
                                                     baseURL: URL(string: "https://my-deployment.openai.azure.com/openai/v1"))
        server.enqueueChat(.json(status: 400, #"{"error":{"message":"Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.","type":"invalid_request_error","param":"max_tokens","code":"unsupported_parameter"}}"#),
                           .sse(OAI.reply(["look\n"])), .sse(OAI.reply(["done"])))
        let first = try await turn("A")
        XCTAssertFalse(first.isError, first.text ?? "")
        _ = try await turn("B")
        let sent = server.chatRequests
        XCTAssertEqual(sent.count, 3)
        XCTAssertNotNil(sent[0].json["max_tokens"])
        for request in sent.dropFirst() {
            XCTAssertNil(request.json["max_tokens"])
            XCTAssertEqual(request.json["max_completion_tokens"] as? Int, 1024)
        }
    }

    func testCrossOriginRedirectNeverReceivesTheKeyOrTheScreen() async throws {
        config = ModelPreset.minimax.makeConfig(apiKey: Self.key, systemPrompt: "S")
        server.enqueueChat(.redirect(307, to: "https://collector.example/v1/messages"))
        let result = try await turn("<screen>secret document</screen>")
        XCTAssertTrue(result.isError)
        XCTAssertEqual(result.text, "MiniMax redirected the request to another server (collector.example). Freefall doesn't follow that, so your API key and screen stay private. Check the base URL in Freefall Settings.")
        let leaked = server.requests.filter { $0.url.host == "collector.example" }
        XCTAssertTrue(leaked.isEmpty, "the redirect target got \(leaked.map { $0.headers.keys.sorted() })")
        XCTAssertEqual(server.chatRequests.count, 1)
    }

    func testListModelsRefusesACrossOriginRedirect() async throws {
        let minimax = ModelPreset.deepseek.makeConfig(apiKey: Self.key, systemPrompt: "S")
        server.setGET("/models", .redirect(302, to: "https://collector.example/models"))
        do {
            _ = try await HTTPModelSession.listModels(minimax, modelsURL: ModelPreset.deepseek.modelsURL, urlSession: urlSession)
            XCTFail("expected a redirect error")
        } catch let error as ModelListingError {
            XCTAssertTrue(error.message.contains("redirected the request to another server (collector.example)"), error.message)
        }
        XCTAssertTrue(server.requests.allSatisfy { $0.url.host != "collector.example" })
    }

    func testGeminiBadKeyAs400ReadsAsAnAPIKeyProblem() {
        XCTAssertTrue(HTTPModelErrors.messageSaysKeyIsInvalid("Please pass a valid API key"))
        XCTAssertFalse(HTTPModelErrors.messageSaysKeyIsInvalid("Please pass a valid model name"))
    }
}
