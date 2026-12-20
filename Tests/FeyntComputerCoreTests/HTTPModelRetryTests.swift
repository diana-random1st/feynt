import XCTest
@testable import FeyntComputerCore

// MARK: - Pure rules

/// The reasoning-effort ladder, its starting values and the retry policy.
final class HTTPModelRetryRuleTests: XCTestCase {
    private let gemini = URL(string: "https://generativelanguage.googleapis.com/v1beta/openai")!

    // MARK: Reasoning effort

    func testLadderStepsDownFromNoneToLowThenStops() {
        XCTAssertEqual(ReasoningEffortLadder.next(after: "none"), "minimal")
        XCTAssertEqual(ReasoningEffortLadder.next(after: "minimal"), "low")
        XCTAssertEqual(ReasoningEffortLadder.next(after: "NONE"), "minimal")
        XCTAssertNil(ReasoningEffortLadder.next(after: "low"))
        XCTAssertNil(ReasoningEffortLadder.next(after: "medium"), "values off the ladder are dropped as before")
        XCTAssertNil(ReasoningEffortLadder.next(after: nil))
    }

    func testGeminiStartsAtTheLowestEffortEachModelAccepts() {
        func start(_ model: String, _ configured: String? = "none", _ base: URL? = nil) -> String? {
            ReasoningEffortLadder.start(model: model, configured: configured, baseURL: base ?? gemini)
        }
        XCTAssertEqual(start("gemini-3.8-flash"), "low")
        XCTAssertEqual(start("gemini-3.10-flash"), "low")
        XCTAssertEqual(start("gemini-3.5-flash-lite"), "minimal")
        XCTAssertEqual(start("gemini-4-hydrogen"), "low")
        XCTAssertEqual(start("models/gemini-4.1-pro"), "low")
        XCTAssertEqual(start("gemini-2.5-flash"), "none")
        XCTAssertEqual(start("gemini-3-pro"), "none", "not in the table: the ladder finds its level at run time")
        XCTAssertEqual(start("gemini-3.8-flash", "low"), "low", "a configured low is left alone")
        XCTAssertNil(start("gemini-3.8-flash", nil))
        XCTAssertEqual(start("gemini-3.8-flash", "none", URL(string: "https://openrouter.ai/api/v1")!), "none",
                       "other hosts keep the configured value")

        XCTAssertEqual(ModelPreset.gemini.reasoningEffort, "none", "the preset keeps none; makeConfig maps it")
        XCTAssertEqual(ModelPreset.gemini.makeConfig(apiKey: "k", systemPrompt: "S").reasoningEffort, "low")
        XCTAssertEqual(ModelPreset.gemini.makeConfig(model: "gemini-3.5-flash-lite", apiKey: "k", systemPrompt: "S").reasoningEffort,
                       "minimal")
        XCTAssertEqual(ModelPreset.openai.makeConfig(apiKey: "k", systemPrompt: "S").reasoningEffort, "low")
    }

    func testRememberedEffortOnlyAppliesFurtherDownTheLadder() {
        XCTAssertEqual(ReasoningEffortLadder.resolved(configured: "none", remembered: "low"), "low")
        XCTAssertEqual(ReasoningEffortLadder.resolved(configured: "none", remembered: nil), "none")
        XCTAssertEqual(ReasoningEffortLadder.resolved(configured: "low", remembered: "minimal"), "low")
        XCTAssertEqual(ReasoningEffortLadder.resolved(configured: "high", remembered: "low"), "high")
        XCTAssertNil(ReasoningEffortLadder.resolved(configured: nil, remembered: "low"))
    }

    func testRejectedMinimalIsRecognisedByItsQuotedValue() {
        var config = ModelPreset.gemini.makeConfig(model: "gemini-3-pro", apiKey: "k", systemPrompt: "S")
        config.reasoningEffort = "minimal"
        let plan = HTTPModelRequestPlan(config: config, messages: [.user([.text("hi")])])
        func failure(_ message: String) -> HTTPModelFailure {
            .api(status: 400, type: "INVALID_ARGUMENT", message: message, code: nil)
        }
        XCTAssertEqual(failure("Unsupported value: 'minimal'").rejectedFeature(in: plan), .reasoningEffort)
        XCTAssertEqual(failure(#"Invalid value "minimal""#).rejectedFeature(in: plan), .reasoningEffort)
        config.reasoningEffort = "low"
        let low = HTTPModelRequestPlan(config: config, messages: [.user([.text("hi")])])
        XCTAssertNil(failure("Only 'low' is allowed for this field").rejectedFeature(in: low),
                     "a quoted low is too common to mean the effort")
    }

    func testStoreKeyHoldsOnlyTheServerAndModel() {
        var config = ModelPreset.customOpenAI.makeConfig(model: "m1", apiKey: "sk-SECRET-123456789", systemPrompt: "S", // gitleaks:allow (upstream test fixture, not a key)
                                                         baseURL: URL(string: "https://user:pw@API.example.com:8443/v1?key=sk-SECRET-123456789")) // gitleaks:allow (upstream test fixture, not a key)
        config.reasoningEffort = "none"
        let key = ReasoningEffortStore.key(for: config)
        XCTAssertEqual(key, ReasoningEffortStore.keyPrefix + "https://api.example.com:8443/v1|m1")
        XCTAssertFalse(key.contains("SECRET"))
        XCTAssertFalse(key.contains("pw"))
    }

    // MARK: Retry policy

    private let policy = HTTPRetryPolicy(jitter: { 1.0 })

    private func decide(_ failure: HTTPModelFailure, retryAfter: Duration? = nil, attempt: Int = 0,
                        elapsed: Duration = .zero, local: Bool = false) -> HTTPRetryPolicy.Decision {
        policy.decision(for: failure, retryAfter: retryAfter, attempt: attempt, elapsed: elapsed, serverIsLocal: local)
    }

    private func api(_ status: Int?, _ type: String? = nil, code: Int? = nil) -> HTTPModelFailure {
        .api(status: status, type: type, message: nil, code: code)
    }

    func testTransientFailuresAreRetriedWithBackoff() {
        for status in [500, 502, 503, 504, 529] {
            XCTAssertEqual(decide(api(status)), .retry(after: .milliseconds(400)), "\(status)")
        }
        XCTAssertEqual(decide(api(nil, "overloaded_error")), .retry(after: .milliseconds(400)), "in-stream overload")
        XCTAssertEqual(decide(api(nil, "UNAVAILABLE")), .retry(after: .milliseconds(400)))
        XCTAssertEqual(decide(api(529), attempt: 1), .retry(after: .milliseconds(1200)))
        XCTAssertEqual(decide(.truncated), .retry(after: .milliseconds(400)))
        XCTAssertEqual(decide(.transport(code: URLError.networkConnectionLost.rawValue)), .retry(after: .zero),
                       "a pooled connection closed while idle: resend at once")
        XCTAssertEqual(decide(.transport(code: URLError.cannotConnectToHost.rawValue)), .retry(after: .milliseconds(400)))
        XCTAssertEqual(decide(.transport(code: URLError.secureConnectionFailed.rawValue)), .retry(after: .milliseconds(400)))
        XCTAssertEqual(decide(.transport(code: URLError.dnsLookupFailed.rawValue)), .retry(after: .milliseconds(400)))
    }

    func testPermanentFailuresAreNeverRetried() {
        for failure in [api(400), api(401), api(402), api(403), api(404), api(413), api(nil, "authentication_error"),
                        .transport(code: URLError.timedOut.rawValue),
                        .transport(code: URLError.notConnectedToInternet.rawValue),
                        .redirected(host: "x"), .invalidRequest, .invalidResponse, .emptyReply(stopReason: nil)] {
            XCTAssertEqual(decide(failure), .fail, "\(failure)")
        }
        XCTAssertEqual(decide(.transport(code: URLError.cannotConnectToHost.rawValue), local: true), .fail,
                       "a local server that refuses connections isn't running")
    }

    func testRateLimitIsRetriedOnlyForAShortRetryAfter() {
        XCTAssertEqual(decide(api(429)), .fail, "no Retry-After")
        XCTAssertEqual(decide(api(429), retryAfter: .seconds(30)), .fail)
        XCTAssertEqual(decide(api(429), retryAfter: .seconds(1)), .retry(after: .seconds(1)))
        XCTAssertEqual(decide(api(429), retryAfter: .seconds(3)), .retry(after: .seconds(3)))
    }

    func testAttemptAndTimeBudgetsAreRespected() {
        XCTAssertEqual(decide(api(503), attempt: 2), .fail, "at most two retries")
        XCTAssertEqual(decide(api(503), elapsed: .milliseconds(5_700)), .fail, "the wait would pass the 6 s budget")
        XCTAssertEqual(decide(api(503), elapsed: .milliseconds(5_500)), .retry(after: .milliseconds(400)))
        XCTAssertEqual(decide(api(429), retryAfter: .seconds(2), elapsed: .seconds(5)), .fail)
        XCTAssertEqual(HTTPRetryPolicy.none.decision(for: api(503), retryAfter: nil, attempt: 0, elapsed: .zero), .fail)
        let jittered = HTTPRetryPolicy(jitter: { 1.2 })
        XCTAssertEqual(jittered.decision(for: api(503), retryAfter: nil, attempt: 0, elapsed: .zero),
                       .retry(after: .milliseconds(480)))
    }

    func testRetryAfterHeaderIsReadInSeconds() {
        XCTAssertEqual(HTTPRetryPolicy.retryAfter(header: "2"), .seconds(2))
        XCTAssertEqual(HTTPRetryPolicy.retryAfter(header: " 1.5 "), .milliseconds(1500))
        XCTAssertNil(HTTPRetryPolicy.retryAfter(header: "Wed, 21 Oct 2026 07:28:00 GMT"))
        XCTAssertNil(HTTPRetryPolicy.retryAfter(header: "-1"))
        XCTAssertNil(HTTPRetryPolicy.retryAfter(header: nil))
        XCTAssertEqual(HTTPRetryPolicy.retryAfter(header: "99999999999999999999"), .seconds(86_400),
                       "a huge value is capped instead of overflowing")
        XCTAssertEqual(HTTPRetryPolicy.retryAfter(header: "1e300"), .seconds(86_400))
    }

    func testParameterLevelRejectionIsToldApartFromARejectedValue() {
        func failure(_ message: String) -> HTTPModelFailure {
            .api(status: 400, type: "invalid_request_error", message: message, code: nil)
        }
        XCTAssertTrue(failure("Unrecognized request argument supplied: reasoning_effort").rejectsParameterItself)
        XCTAssertTrue(failure("Unsupported parameter: 'reasoning_effort' is not supported with this model.").rejectsParameterItself)
        XCTAssertTrue(failure(#"Invalid JSON payload received. Unknown name "reasoning_effort": Cannot find field."#).rejectsParameterItself)
        XCTAssertTrue(failure("reasoning_effort: Extra inputs are not permitted").rejectsParameterItself)
        XCTAssertFalse(failure("Budget 0 is invalid. This model only works in thinking mode.").rejectsParameterItself)
        XCTAssertFalse(failure("Unsupported value: 'minimal'").rejectsParameterItself)
        XCTAssertFalse(failure("Unsupported value: 'reasoning_effort' does not support 'none' with this model.").rejectsParameterItself)
        XCTAssertFalse(HTTPModelFailure.truncated.rejectsParameterItself)
    }
}

// MARK: - Session tests (stubbed network)

/// Records the waits the transport asks for instead of sleeping.
private final class SleepRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var recorded: [Duration] = []

    var waits: [Duration] {
        lock.lock()
        defer { lock.unlock() }
        return recorded
    }

    func record(_ duration: Duration) {
        lock.lock()
        recorded.append(duration)
        lock.unlock()
    }
}

@MainActor
final class HTTPModelRetrySessionTests: XCTestCase {
    static let key = "sk-test-KEY-0123456789abcdef" // gitleaks:allow (upstream test fixture, not a key)

    private var server: StubServer!
    private var urlSession: URLSession!
    private var config: HTTPModelConfig?
    private var session: HTTPModelSession?
    private var events: [ClaudeEvent] = []
    private var defaults: UserDefaults!
    private var suiteName = ""
    private let sleeps = SleepRecorder()

    override func setUp() async throws {
        server = StubServer()
        urlSession = server.makeURLSession()
        events = []
        suiteName = "freefall-tests-\(UUID().uuidString)"
        defaults = UserDefaults(suiteName: suiteName)
        config = ModelPreset.minimax.makeConfig(apiKey: Self.key, systemPrompt: "S")
    }

    override func tearDown() async throws {
        session?.shutdown()
        session = nil
        server.unregister()
        defaults.removePersistentDomain(forName: suiteName)
    }

    @discardableResult
    private func makeSession(sleep: (@Sendable (Duration) async throws -> Void)? = nil) -> HTTPModelSession {
        let session = HTTPModelSession(configProvider: { [unowned self] in self.config }, urlSession: urlSession,
                                       effortStore: ReasoningEffortStore(defaults: defaults))
        session.eventHandler = { [unowned self] in self.events.append($0) }
        session.retryPolicy = HTTPRetryPolicy(jitter: { 1.0 })
        let sleeps = self.sleeps
        session.retrySleep = sleep ?? { sleeps.record($0) }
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

    // MARK: Reasoning effort ladder

    private func useGeminiPro() {
        config = ModelPreset.gemini.makeConfig(model: "gemini-3-pro", apiKey: Self.key, systemPrompt: "S")
        XCTAssertEqual(config?.reasoningEffort, "none")
    }

    private let budgetZero = StubResponse.json(status: 400, #"""
        [{"error":{"code":400,"message":"Budget 0 is invalid. This model only works in thinking mode.","status":"INVALID_ARGUMENT"}}]
        """#)
    private let minimalRejected = StubResponse.json(status: 400, #"""
        [{"error":{"code":400,"message":"Unsupported value: 'minimal'","status":"INVALID_ARGUMENT"}}]
        """#)

    func testRejectedEffortStepsDownTheLadderAndIsRemembered() async throws {
        useGeminiPro()
        server.enqueueChat(budgetZero, minimalRejected, .sse(OAI.reply(["look\n"])), .sse(OAI.reply(["done"])))
        let first = try await turn("A")
        XCTAssertFalse(first.isError, first.text ?? "")
        XCTAssertEqual(first.text, "look\n")
        let sent = server.chatRequests
        XCTAssertEqual(sent.map { $0.json["reasoning_effort"] as? String }, ["none", "minimal", "low"],
                       "the field steps down instead of being dropped")
        XCTAssertEqual(sent[0].json["max_tokens"] as? Int, 1024)
        XCTAssertEqual(sent[2].json["max_tokens"] as? Int, HTTPModelRequestPlan.reasoningOutputTokens,
                       "the output limit follows the effort actually sent")
        XCTAssertEqual(sleeps.waits, [], "rejections are not transient failures")

        _ = try await turn("B")
        XCTAssertEqual(server.chatRequests.last?.json["reasoning_effort"] as? String, "low", "the next turn starts at low")
        XCTAssertEqual(server.chatRequests.count, 4)
        XCTAssertEqual(defaults.string(forKey: ReasoningEffortStore.key(for: try XCTUnwrap(config))), "low")
        XCTAssertFalse((defaults.persistentDomain(forName: suiteName) ?? [:]).description.contains(Self.key),
                       "the API key is never stored")

        // A new session (the next launch) starts at the remembered level.
        session?.shutdown()
        session = nil
        server.enqueueChat(.sse(OAI.reply(["ok"])))
        makeSession()
        _ = try await turn("C")
        XCTAssertEqual(server.chatRequests.count, 5)
        XCTAssertEqual(server.chatRequests.last?.json["reasoning_effort"] as? String, "low")
    }

    func testRejectedLowDropsTheFieldAndForgetsTheRememberedEffort() async throws {
        useGeminiPro()
        let store = ReasoningEffortStore(defaults: defaults)
        store.remember("low", for: try XCTUnwrap(config))
        server.enqueueChat(.json(status: 400, #"{"error":{"message":"reasoning_effort is not supported","type":"invalid_request_error"}}"#),
                           .sse(OAI.reply(["done"])))
        let result = try await turn()
        XCTAssertFalse(result.isError, result.text ?? "")
        let sent = server.chatRequests
        XCTAssertEqual(sent.count, 2)
        XCTAssertEqual(sent[0].json["reasoning_effort"] as? String, "low", "starts at the remembered level")
        XCTAssertNil(sent[1].json["reasoning_effort"], "an exhausted ladder drops the field, as before")
        XCTAssertNil(store.effort(for: try XCTUnwrap(config)))
    }

    func testEffortsOffTheLadderAreDroppedAtOnce() async throws {
        config = ModelPreset.openai.makeConfig(apiKey: Self.key, systemPrompt: "S")
        server.enqueueChat(.json(status: 400, #"{"error":{"message":"Unrecognized request argument supplied: reasoning_effort","type":"invalid_request_error"}}"#),
                           .sse(OAI.reply(["done"])))
        _ = try await turn()
        XCTAssertEqual(server.chatRequests.map { $0.json["reasoning_effort"] as? String }, ["low", nil])
    }

    func testUnknownReasoningParameterIsDroppedWithoutWalkingTheLadder() async throws {
        useGeminiPro()
        server.enqueueChat(.json(status: 400, #"[{"error":{"code":400,"message":"Invalid JSON payload received. Unknown name \"reasoning_effort\": Cannot find field.","status":"INVALID_ARGUMENT"}}]"#),
                           .sse(OAI.reply(["done"])))
        let result = try await turn()
        XCTAssertFalse(result.isError, result.text ?? "")
        XCTAssertEqual(server.chatRequests.map { $0.json["reasoning_effort"] as? String }, ["none", nil],
                       "another value of an unknown parameter would be rejected too")
        XCTAssertNil(defaults.string(forKey: ReasoningEffortStore.key(for: try XCTUnwrap(config))))
    }

    // MARK: Retries

    func testFailureAfterAFinishedEmptyReplyIsNotRetried() async throws {
        // The session ends the turn on `.finished` (an empty reply fails it), so the transport must not send
        // the request again if reading the last bytes fails after that. Tested on the transport itself: the
        // session cancels its producer too, but only once the main actor gets to the event.
        let emptyReply = SSE.start() + SSE.end()
        server.enqueueChat(StubResponse(steps: [.data(Data(emptyReply.utf8)), .pause(0.2), .fail(.networkConnectionLost)]),
                           .sse(SSE.reply(["never sent"])))
        let plan = HTTPModelRequestPlan(config: try XCTUnwrap(config), messages: [.user([.text("go")])])
        var seen: [HTTPStreamEvent] = []
        do {
            try await HTTPModelTransport.run(plan, session: urlSession, retry: HTTPRetryPolicy(jitter: { 1.0 }),
                                             sleep: { _ in }) { seen.append($0) }
            XCTFail("the dropped connection is reported")
        } catch let failure as HTTPModelFailure {
            XCTAssertEqual(failure, .transport(code: URLError.networkConnectionLost.rawValue))
        }
        XCTAssertTrue(seen.contains(.finished))
        XCTAssertEqual(server.chatRequests.count, 1, "no second, billed request after the reply finished")
    }

    func testOverloadThenSuccessIsRetriedWithoutDuplicatedText() async throws {
        server.enqueueChat(.json(status: 529, #"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#),
                           .sse(SSE.reply(["click #3\n", "done"])))
        let result = try await turn()
        XCTAssertFalse(result.isError, result.text ?? "")
        XCTAssertEqual(deltas, "click #3\ndone")
        XCTAssertEqual(results.count, 1)
        XCTAssertEqual(server.chatRequests.count, 2)
        XCTAssertEqual(sleeps.waits, [.milliseconds(400)])
    }

    func testInStreamOverloadBeforeAnyTextIsRetried() async throws {
        server.enqueueChat(.sse(SSE.start() + SSE.error("overloaded_error", "Overloaded")), .sse(SSE.reply(["done"])))
        let result = try await turn()
        XCTAssertFalse(result.isError, result.text ?? "")
        XCTAssertEqual(result.text, "done")
        XCTAssertEqual(events.filter { $0 == .messageStart }.count, 1, "the repeated start is not reported twice")
        XCTAssertEqual(server.chatRequests.count, 2)
    }

    func testDroppedPooledConnectionIsRetriedAtOnce() async throws {
        server.enqueueChat(.failure(.networkConnectionLost), .sse(SSE.reply(["done"])))
        let result = try await turn()
        XCTAssertFalse(result.isError, result.text ?? "")
        XCTAssertEqual(server.chatRequests.count, 2)
        XCTAssertEqual(sleeps.waits, [], "no wait before resending")
    }

    func testFailureAfterTextIsNeverRetried() async throws {
        server.enqueueChat(StubResponse(steps: [.data(Data((SSE.start() + SSE.textBlockStart() + SSE.text("click #3\n")).utf8)),
                                                .pause(0.2), .fail(.networkConnectionLost)]),
                           .sse(SSE.reply(["click #3\n"])))
        let result = try await turn()
        XCTAssertTrue(result.isError)
        XCTAssertEqual(result.text, "The connection to MiniMax was lost. Try again.")
        XCTAssertEqual(server.chatRequests.count, 1, "a streamed line may already have run")
        XCTAssertEqual(deltas, "click #3\n")
    }

    func testRateLimitHonoursOnlyAShortRetryAfter() async throws {
        let body = #"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#
        var long = StubResponse.json(status: 429, body)
        long.headers["Retry-After"] = "30"
        server.enqueueChat(long)
        let failed = try await turn("A")
        XCTAssertTrue(failed.isError)
        XCTAssertEqual(server.chatRequests.count, 1)

        var short = StubResponse.json(status: 429, body)
        short.headers["Retry-After"] = "1"
        server.enqueueChat(short, .sse(SSE.reply(["done"])))
        let retried = try await turn("B")
        XCTAssertFalse(retried.isError, retried.text ?? "")
        XCTAssertEqual(server.chatRequests.count, 3)
        XCTAssertEqual(sleeps.waits, [.seconds(1)])
    }

    func testAuthFailureIsSentOnce() async throws {
        server.enqueueChat(.json(status: 401, #"{"type":"error","error":{"type":"authentication_error","message":"x"}}"#))
        let result = try await turn()
        XCTAssertTrue(result.isError)
        XCTAssertEqual(server.chatRequests.count, 1)
    }

    func testRetriesStopAfterTwo() async throws {
        let unavailable = StubResponse.json(status: 503, #"{"type":"error","error":{"type":"api_error","message":"busy"}}"#)
        server.enqueueChat(unavailable, unavailable, unavailable, .sse(SSE.reply(["late"])))
        let result = try await turn()
        XCTAssertTrue(result.isError)
        XCTAssertEqual(server.chatRequests.count, 3)
        XCTAssertEqual(sleeps.waits, [.milliseconds(400), .milliseconds(1200)])
    }

    func testInterruptDuringBackoffSendsNothingMore() async throws {
        let sleeps = self.sleeps
        let session = makeSession(sleep: { duration in
            sleeps.record(duration)
            try await Task.sleep(for: .seconds(30))
        })
        server.enqueueChat(.json(status: 503, #"{"type":"error","error":{"type":"api_error","message":"busy"}}"#),
                           .sse(SSE.reply(["never"])))
        try session.send(text: "go", imageJPEG: nil, priority: nil)
        await waitUntil("backoff") { sleeps.waits.count == 1 }
        session.interrupt()
        await waitUntil("result") { self.results.count == 1 }
        await settle(100)
        XCTAssertEqual(results.first?.subtype, "interrupted")
        XCTAssertEqual(server.chatRequests.count, 1)
    }

    func testConnectionTestNeverRetries() async throws {
        let minimax = try XCTUnwrap(config)
        server.enqueueChat(.json(status: 529, #"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#),
                           .sse(SSE.reply(["ready"])))
        let outcome = await HTTPModelSession.testConnection(minimax, urlSession: urlSession)
        XCTAssertFalse(outcome.ok)
        XCTAssertEqual(outcome.message, "MiniMax is overloaded right now. Try again in a moment.")
        XCTAssertEqual(server.chatRequests.count, 1)
    }
}
