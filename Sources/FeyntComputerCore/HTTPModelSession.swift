import Foundation
import os

private let modelLog = Logger(subsystem: "app.freefall", category: "model-http")

/// The model backend for HTTP APIs: any Anthropic Messages-compatible endpoint (MiniMax, Anthropic, DeepSeek,
/// Kimi, OpenRouter, …), any OpenAI Chat Completions-compatible endpoint (OpenAI, Gemini, Groq, LM Studio, …)
/// or a local Ollama server. A drop-in replacement for `ClaudeSession`: `AgentController` works unchanged.
///
/// Behaves like the persistent CLI process:
/// - every `send` produces exactly one `.result`, in order, even on failure;
/// - a `send` while a turn is running is queued and runs after it;
/// - `interrupt()` aborts the running turn, which then reports `.result(subtype: "interrupted")`;
/// - `restart` / `shutdown` drop everything silently (no results), like killing the process.
///
/// Events are never delivered from inside a call into the session (`send`, `interrupt`, …): they arrive
/// on the main actor afterwards, in order. Responses are read and parsed off the main actor on one
/// long-lived `URLSession`, so the TLS/HTTP-2 connection stays warm between turns.
@MainActor
public final class HTTPModelSession: ClaudeSessioning {
    public var eventHandler: ((ClaudeEvent) -> Void)?
    /// Never called: there is no process that could exit.
    public var terminationHandler: ((String?) -> Void)?
    public private(set) var isRunning = false

    private let configProvider: @MainActor () -> HTTPModelConfig?
    private let lease: URLSessionLease

    private var history: [HTTPChatMessage] = []
    private var queue: [QueuedTurn] = []
    private var active: ActiveTurn?
    private var nextTurnID: UInt64 = 0

    /// Events waiting to be delivered, in order.
    private var outbox: [ClaudeEvent] = []
    private var isFlushing = false
    private var flushScheduled = false

    private var lastWarmUp: (key: String, at: ContinuousClock.Instant)?
    /// Per optional feature, the models (keyed by backend, host and model) whose server rejected it this
    /// session (the thinking setting, `reasoning_effort`, images).
    private var rejectedFeatures: [HTTPModelFeature: Set<String>] = [:]
    /// Per model (keyed like `rejectedFeatures`), the `reasoning_effort` the ladder stepped down to after
    /// the server rejected a lower one. Mirrored in `effortStore` so the next launch starts there.
    private var loweredEffort: [String: String] = [:]
    private let effortStore: ReasoningEffortStore

    // Tunables (internal so tests can lower them).
    var warmUpInterval: Duration = .seconds(20)
    var historyTurnLimit = 60
    var historyTrimTarget = 50
    var retryPolicy: HTTPRetryPolicy = .standard
    var retrySleep: @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) }

    private struct QueuedTurn {
        let id: UInt64
        let blocks: [HTTPChatMessage.Block]
    }

    private final class ActiveTurn {
        let id: UInt64
        var config: HTTPModelConfig
        let startedAt = ContinuousClock.now
        var consumer: Task<Void, Never>?
        var producer: Task<Void, Never>?
        var messageStarted = false
        var finished = false
        /// Everything the agent loop was given: the model's text and a command line per tool call.
        var text = ""
        /// Only the model's own text, without the lines made from tool calls.
        var plainText = ""
        var toolCalls: [HTTPToolCall] = []
        var usage = HTTPUsage()
        var stopReason: String?
        /// The features left out of the request (grows when the server rejects one mid-turn).
        var disabledFeatures: Set<HTTPModelFeature>

        init(id: UInt64, config: HTTPModelConfig, disabledFeatures: Set<HTTPModelFeature>) {
            self.id = id
            self.config = config
            self.disabledFeatures = disabledFeatures
        }

        /// The config with the output limit the request actually used, for error messages.
        var effectiveConfig: HTTPModelConfig {
            var effective = config
            effective.maxTokens = HTTPModelRequestPlan(config: config, messages: [],
                                                       disabledFeatures: disabledFeatures).outputTokenLimit
            return effective
        }

        var durationMs: Int { HTTPModelSession.milliseconds(startedAt.duration(to: .now)) }
    }

    /// - Parameters:
    ///   - configProvider: Read at `start()`, `restart`, `warmUp()` and the start of every turn; keep it cheap
    ///     (cache the Keychain value). nil means no provider is configured.
    ///   - urlSession: Tests inject a stubbed session. By default one ephemeral session is created and kept
    ///     for the lifetime of this object.
    ///   - effortStore: Where the `reasoning_effort` a model settled on is remembered across launches.
    public init(configProvider: @escaping @MainActor () -> HTTPModelConfig?, urlSession: URLSession? = nil,
                effortStore: ReasoningEffortStore = .standard) {
        self.configProvider = configProvider
        self.effortStore = effortStore
        self.lease = URLSessionLease(session: urlSession ?? Self.makeURLSession(), owned: urlSession == nil)
    }

    deinit {
        lease.retire()
    }

    /// An ephemeral session tuned for streaming: no caches, cookies or credential storage; connections are
    /// reused (HTTP/2 multiplexing over one TLS connection per host). Redirects to another origin are
    /// refused (`HTTPRedirectGuard`), so the API key never follows one.
    public nonisolated static func makeURLSession() -> URLSession {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.urlCache = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        configuration.httpCookieStorage = nil
        configuration.httpShouldSetCookies = false
        configuration.urlCredentialStorage = nil
        configuration.waitsForConnectivity = false
        configuration.timeoutIntervalForRequest = 60
        configuration.timeoutIntervalForResource = 600
        configuration.httpMaximumConnectionsPerHost = 4
        configuration.networkServiceType = .responsiveData
        return URLSession(configuration: configuration, delegate: HTTPRedirectGuard.shared, delegateQueue: nil)
    }

    // MARK: ClaudeSessioning

    public func start() throws {
        guard !isRunning else { return }
        let config = try validConfig()
        isRunning = true
        deliverLater([.initialized(sessionID: UUID().uuidString, model: config.model)])
        warmUp()
    }

    public func send(text: String, imageJPEG: Data?, priority: MessagePriority?) throws {
        try start()
        nextTurnID += 1
        var blocks: [HTTPChatMessage.Block] = []
        if let imageJPEG { blocks.append(.jpeg(imageJPEG)) }
        blocks.append(.text(text))
        queue.append(QueuedTurn(id: nextTurnID, blocks: blocks))
        if priority == .now, active != nil {
            interrupt() // Also starts the next queued turn.
        } else {
            startNextTurnIfIdle()
        }
    }

    public func interrupt() {
        guard let turn = active else { return }
        active = nil
        cancelTasks(of: turn)
        if !turn.text.isEmpty { history.append(Self.historyMessage(for: turn)) }
        var events: [ClaudeEvent] = []
        if turn.messageStarted { events.append(.messageStop) }
        events.append(.result(TurnResult(isError: false, subtype: "interrupted",
                                         text: turn.text.isEmpty ? nil : turn.text,
                                         durationMs: turn.durationMs, inputTokens: turn.usage.input,
                                         outputTokens: turn.usage.output, cacheReadTokens: turn.usage.cacheRead,
                                         terminalReason: "interrupted")))
        deliverLater(events)
        startNextTurnIfIdle()
    }

    /// Drops the conversation (in-flight and queued turns end silently, without results) and keeps running
    /// with the current configuration. The `ClaudeLaunchConfig` argument is ignored.
    public func restart(config: ClaudeLaunchConfig?) throws {
        dropEverything()
        let current: HTTPModelConfig
        do {
            current = try validConfig()
        } catch {
            isRunning = false
            throw error
        }
        isRunning = true
        deliverLater([.initialized(sessionID: UUID().uuidString, model: current.model)])
        warmUp()
    }

    public func shutdown() {
        dropEverything()
        isRunning = false
    }

    // MARK: Warm-up

    /// Opens (or keeps open) the connection to the configured server so the next turn doesn't pay for DNS,
    /// TCP and TLS; for Ollama, loads the model into memory. Free (never a billed message), fire-and-forget,
    /// errors ignored, at most once per 20 s for the same server and model. Call it when the user is likely
    /// to start a task soon (panel opened, hotkey pressed, voice started).
    public func warmUp() {
        guard let config = configProvider(), config.validationError() == nil,
              let request = HTTPModelWire.warmUpRequest(for: config) else { return }
        let key = "\(config.backend.rawValue)|\(config.baseURL.absoluteString)|\(config.model)"
        let now = ContinuousClock.now
        if let last = lastWarmUp, last.key == key, last.at.duration(to: now) < warmUpInterval { return }
        lastWarmUp = (key, now)
        let lease = self.lease
        Task.detached(priority: .utility) {
            _ = try? await lease.withSession { try await $0.data(for: request, delegate: HTTPRedirectGuard.shared) }
        }
    }

    // MARK: Settings helpers

    /// Sends a tiny one-line prompt (thinking disabled) and reports whether it worked and how fast, with the
    /// same error messages a failed turn shows. For Settings' Test button.
    public nonisolated static func testConnection(_ config: HTTPModelConfig, urlSession: URLSession? = nil) async -> ModelConnectionTest {
        if let problem = config.validationError() {
            return ModelConnectionTest(ok: false, firstTokenMs: nil, totalMs: nil,
                                       message: problem.errorDescription ?? "Check \(ComputerIdentity.name) settings.")
        }
        var probe = config
        probe.systemPrompt = "You are a connection test. Reply with exactly one word."
        // Reasoning models spend output tokens on reasoning before the first visible one; the request plan
        // raises the limit further whenever reasoning may be on (also after a rejected "don't think" setting).
        probe.maxTokens = config.backend == .openAI ? 512 : 64
        probe.disableThinking = true
        probe.promptCaching = false
        probe.compactOlderScreens = false
        let plan = HTTPModelRequestPlan(config: probe, messages: [.user([.text("Reply with the word: ready")])])
        let session = urlSession ?? makeURLSession()
        defer { if urlSession == nil { session.finishTasksAndInvalidate() } }

        let clock = ContinuousClock()
        let started = clock.now
        var firstTokenMs: Int?
        var reply = ""
        do {
            try await HTTPModelTransport.run(plan, session: session, retry: .none) { event in
                guard case let .text(text) = event else { return }
                if firstTokenMs == nil { firstTokenMs = milliseconds(started.duration(to: clock.now)) }
                reply += text
            }
        } catch {
            return ModelConnectionTest(ok: false, firstTokenMs: firstTokenMs,
                                       totalMs: milliseconds(started.duration(to: clock.now)),
                                       message: HTTPModelErrors.message(for: error, config: config))
        }
        let totalMs = milliseconds(started.duration(to: clock.now))
        var message = "Connected to \(config.providerName) (\(config.model))"
        if let firstTokenMs {
            message += ". First token in \(firstTokenMs) ms."
        } else {
            message += ", but the reply was empty."
        }
        return ModelConnectionTest(ok: true, firstTokenMs: firstTokenMs, totalMs: totalMs, message: message)
    }

    /// Names of the models installed in Ollama (`GET /api/tags`); empty on any error.
    public nonisolated static func ollamaModels(baseURL: URL, urlSession: URLSession? = nil) async -> [String] {
        let session = urlSession ?? makeURLSession()
        defer { if urlSession == nil { session.finishTasksAndInvalidate() } }
        var request = URLRequest(url: HTTPModelWire.ollamaURL(baseURL, path: "/api/tags"),
                                 cachePolicy: .reloadIgnoringLocalAndRemoteCacheData, timeoutInterval: 5)
        request.httpMethod = "GET"
        guard let (data, response) = try? await session.data(for: request, delegate: HTTPRedirectGuard.shared),
              (response as? HTTPURLResponse)?.statusCode == 200,
              let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let models = object["models"] as? [[String: Any]] else { return [] }
        return models.compactMap { $0["name"] as? String ?? $0["model"] as? String }
    }

    /// The models the provider offers, sorted and deduplicated, for Settings' model picker:
    /// - `modelsURL` given: an OpenAI-format list (`data[].id`) fetched from it (with the key as a bearer
    ///   token when there is one);
    /// - `.openAI`: `GET {base}/models`; `.anthropicAPI`: `GET {base}/v1/models` with the config's key
    ///   headers; `.ollama`: `GET /api/tags`.
    ///
    /// The model name in `config` may be empty. Throws `ModelListingError` with the same kind of actionable
    /// message a failed turn shows (never containing the key).
    public nonisolated static func listModels(_ config: HTTPModelConfig, modelsURL: URL? = nil,
                                              urlSession: URLSession? = nil) async throws -> [String] {
        if let problem = config.endpointValidationError(), modelsURL == nil || problem != .missingAPIKey(provider: config.providerName) {
            throw ModelListingError(message: problem.errorDescription ?? "Check \(ComputerIdentity.name) settings.")
        }
        let request = HTTPModelWire.modelsRequest(for: config, modelsURL: modelsURL)
        let session = urlSession ?? makeURLSession()
        defer { if urlSession == nil { session.finishTasksAndInvalidate() } }
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: request, delegate: HTTPRedirectGuard.shared)
        } catch let error as URLError {
            throw ModelListingError(message: HTTPModelErrors.transportMessage(code: error.code.rawValue, config: config))
        }
        guard let http = response as? HTTPURLResponse else {
            throw ModelListingError(message: HTTPModelErrors.message(for: HTTPModelFailure.invalidResponse, config: config))
        }
        if let redirect = HTTPRedirectGuard.failure(for: http, request: request) {
            throw ModelListingError(message: HTTPModelErrors.message(for: redirect, config: config))
        }
        let body = String(decoding: data, as: UTF8.self)
        guard (200..<300).contains(http.statusCode) else {
            throw ModelListingError(message: HTTPModelErrors.listingMessage(status: http.statusCode, body: body,
                                                                            url: request.url, config: config))
        }
        guard let names = HTTPModelWire.modelNames(inListBody: data) else {
            throw ModelListingError(message: "\(config.providerName) sent a model list \(ComputerIdentity.name) couldn't read. Type the model name instead.")
        }
        return Array(Set(names)).sorted { $0.localizedStandardCompare($1) == .orderedAscending }
    }

    // MARK: Test hooks

    /// A copy of the conversation as it will be sent next.
    var historySnapshot: [HTTPChatMessage] { history }
    var queuedTurnCount: Int { queue.count }
    var hasActiveTurn: Bool { active != nil }

    // MARK: Turns

    private func validConfig() throws -> HTTPModelConfig {
        guard let config = configProvider() else { throw HTTPModelSessionError.notConfigured }
        if let problem = config.validationError() { throw problem }
        return config
    }

    private func modelKey(_ config: HTTPModelConfig) -> String {
        "\(config.backend.rawValue)|\(config.baseURL.host ?? "")|\(config.model)"
    }

    /// The features left out of requests for `config`'s model: those its server rejected, and images when
    /// the model can't read them.
    private func disabledFeatures(for config: HTTPModelConfig) -> Set<HTTPModelFeature> {
        let key = modelKey(config)
        var disabled = Set(rejectedFeatures.compactMap { $0.value.contains(key) ? $0.key : nil })
        if !config.sendsImages { disabled.insert(.images) }
        return disabled
    }

    /// The configured `reasoning_effort`, or the lower step the ladder reached for this model earlier (this
    /// session or a previous launch). Applied to the whole config so the output limit matches it.
    private func effectiveReasoningEffort(for config: HTTPModelConfig) -> String? {
        let remembered = loweredEffort[modelKey(config)] ?? effortStore.effort(for: config)
        return ReasoningEffortLadder.resolved(configured: config.reasoningEffort, remembered: remembered)
    }

    private func startNextTurnIfIdle() {
        while active == nil, isRunning, !queue.isEmpty {
            let next = queue.removeFirst()
            let config: HTTPModelConfig
            do {
                config = try validConfig()
            } catch {
                // The provider changed under us (key removed…): this turn fails, the next one may still run.
                let message = (error as? LocalizedError)?.errorDescription ?? "Check the model settings in \(ComputerIdentity.name) settings."
                history = HTTPModelHistory.appendingUser(next.blocks, to: history, compactOlderScreens: false)
                deliverLater(failureEvents(message: message, durationMs: 0, usage: HTTPUsage()))
                continue
            }
            begin(next, config: config)
        }
    }

    private func begin(_ next: QueuedTurn, config original: HTTPModelConfig) {
        var config = original
        config.reasoningEffort = effectiveReasoningEffort(for: original)
        let disabled = disabledFeatures(for: config)
        // A model that can't see images keeps the note in the history, not the screenshot.
        let blocks = disabled.contains(.images) ? HTTPModelHistory.withoutImages(next.blocks) : next.blocks
        history = HTTPModelHistory.appendingUser(blocks, to: history, compactOlderScreens: config.compactOlderScreens)
        if config.computerTools, let collapsed = HTTPModelHistory.collapsingRepeats(history) {
            history = collapsed
        }
        history = HTTPModelHistory.trimmed(history, maxTurns: historyTurnLimit, targetTurns: historyTrimTarget)
        history = HTTPModelHistory.budgeted(history, budgetTokens: config.effectiveHistoryTokenBudget)
        request(id: next.id, config: config, disabledFeatures: disabled)
    }

    /// Sends the history as it stands and reads the reply as turn `id`.
    private func request(id: UInt64, config: HTTPModelConfig, disabledFeatures disabled: Set<HTTPModelFeature>) {
        let turn = ActiveTurn(id: id, config: config, disabledFeatures: disabled)
        active = turn
        let plan = HTTPModelRequestPlan(config: config, messages: history, disabledFeatures: disabled)
        let (stream, continuation) = AsyncThrowingStream.makeStream(of: HTTPStreamEvent.self)
        let lease = self.lease
        let retry = retryPolicy
        let sleep = retrySleep
        let producer = Task.detached(priority: .userInitiated) {
            do {
                try await lease.withSession { session in
                    try await HTTPModelTransport.run(plan, session: session, retry: retry, sleep: sleep) {
                        continuation.yield($0)
                    }
                }
                continuation.finish()
            } catch {
                continuation.finish(throwing: error)
            }
        }
        continuation.onTermination = { _ in producer.cancel() }
        turn.producer = producer
        let turnID = turn.id
        turn.consumer = Task { [weak self] in
            do {
                for try await event in stream {
                    guard let self else { return }
                    self.receive(event, turnID: turnID)
                }
                self?.streamEnded(turnID: turnID, error: nil)
            } catch {
                self?.streamEnded(turnID: turnID, error: error)
            }
        }
    }

    /// The turn `turnID` if it is still the one running.
    private func liveTurn(_ turnID: UInt64) -> ActiveTurn? {
        guard let turn = active, turn.id == turnID, !turn.finished else { return nil }
        return turn
    }

    private func receive(_ event: HTTPStreamEvent, turnID: UInt64) {
        guard let turn = liveTurn(turnID) else { return }
        switch event {
        case .started:
            if !turn.messageStarted {
                turn.messageStarted = true
                outbox.append(.messageStart)
            }
        case let .text(text):
            if !turn.messageStarted {
                turn.messageStarted = true
                outbox.append(.messageStart)
            }
            turn.text += text
            turn.plainText += text
            outbox.append(.textDelta(text))
        case let .toolCall(call):
            if !turn.messageStarted {
                turn.messageStarted = true
                outbox.append(.messageStart)
            }
            // A line of its own, even right after text that did not end one.
            let lead = turn.text.isEmpty || turn.text.hasSuffix("\n") ? "" : "\n"
            let line = lead + ComputerTools.commandLine(name: call.name, arguments: call.arguments) + "\n"
            turn.toolCalls.append(call)
            turn.text += line
            outbox.append(.textDelta(line))
        case .toolCallFragment:
            break // Assembled by the stream reader.
        case let .usage(usage):
            turn.usage.merge(usage)
        case let .stopReason(reason):
            turn.stopReason = reason
        case let .featureRejected(feature):
            rejectedFeatures[feature, default: []].insert(modelKey(turn.config))
            turn.disabledFeatures.insert(feature)
            if feature == .images { history = HTTPModelHistory.withoutImages(history) }
            if feature == .reasoningEffort {
                // Every step of the ladder was rejected: the field is left out, and nothing is remembered.
                loweredEffort[modelKey(turn.config)] = nil
                effortStore.forget(for: turn.config)
            }
            modelLog.info("\(turn.config.providerName, privacy: .public) rejected \(feature.rawValue, privacy: .public) for \(turn.config.model, privacy: .public); sending without it")
        case let .effortLowered(effort):
            loweredEffort[modelKey(turn.config)] = effort
            effortStore.remember(effort, for: turn.config)
            turn.config.reasoningEffort = effort
            modelLog.info("\(turn.config.providerName, privacy: .public) rejected the reasoning effort for \(turn.config.model, privacy: .public); trying \(effort, privacy: .public)")
        case .finished:
            complete(turn)
        }
        flushOutbox()
    }

    private func streamEnded(turnID: UInt64, error: Error?) {
        guard let turn = liveTurn(turnID) else { return }
        fail(turn, error: error ?? HTTPModelFailure.truncated)
        flushOutbox()
    }

    private func complete(_ turn: ActiveTurn) {
        // The model thought until its limit, or ended without a call. Feynt's own server answers greedily,
        // so the same request would give nothing again: ask once more without the thinking.
        if turn.text.isEmpty, turn.config.computerTools, let effort = turn.config.reasoningEffort, effort != "none" {
            turn.finished = true
            nextTurnID += 1
            var config = turn.config
            config.reasoningEffort = "none"
            request(id: nextTurnID, config: config, disabledFeatures: turn.disabledFeatures)
            return
        }
        guard !turn.text.isEmpty else {
            fail(turn, error: HTTPModelFailure.emptyReply(stopReason: turn.stopReason))
            return
        }
        turn.finished = true
        active = nil
        history.append(Self.historyMessage(for: turn))
        // A reply cut off by the output limit mid-line is not a complete message: its last line must not run
        // (`click #1` of `click #12`), so no `messageStop` (which would parse it) and a reason saying why.
        // (Ollama reports the limit as "length".)
        let hitLimit = turn.stopReason == "max_tokens" || turn.stopReason == "length"
        let cutOffMidLine = hitLimit && !turn.text.hasSuffix("\n")
        if turn.messageStarted, !cutOffMidLine { outbox.append(.messageStop) }
        outbox.append(.assistant(text: turn.text, synthetic: false))
        outbox.append(.result(TurnResult(isError: false, subtype: "success", text: turn.text,
                                         durationMs: turn.durationMs, inputTokens: turn.usage.input,
                                         outputTokens: turn.usage.output, cacheReadTokens: turn.usage.cacheRead,
                                         terminalReason: cutOffMidLine ? TurnResult.outputLimitReason : "completed")))
        // The producer may still be reading the stream's last bytes; let it finish on its own so the
        // connection stays reusable.
        startNextTurnIfIdle()
    }

    private func fail(_ turn: ActiveTurn, error: Error) {
        turn.finished = true
        active = nil
        cancelTasks(of: turn)
        let message = HTTPModelErrors.message(for: error, config: turn.effectiveConfig)
        modelLog.error("Turn failed (\(turn.config.providerName, privacy: .public), \(turn.config.model, privacy: .public)): \(Self.logDescription(error), privacy: .public)")
        // Keep roles alternating: partial output stays as the assistant's reply; with none, the next user
        // message merges into this one.
        if !turn.text.isEmpty { history.append(Self.historyMessage(for: turn)) }
        outbox.append(contentsOf: failureEvents(message: message, durationMs: turn.durationMs, usage: turn.usage))
        startNextTurnIfIdle()
    }

    /// The reply as it goes into the history. With tool calls: the model's own text and the calls
    /// themselves, which the next request sends back as `tool_calls` with a result each. Without: the
    /// text, with any Qwen tool-call markup rewritten as the command lines it stood for.
    private static func historyMessage(for turn: ActiveTurn) -> HTTPChatMessage {
        guard !turn.toolCalls.isEmpty else { return .assistant(ActionParser.withoutToolCallMarkup(turn.text)) }
        let text = turn.plainText.trimmingCharacters(in: .whitespacesAndNewlines)
        return HTTPChatMessage(role: .assistant,
                               blocks: (text.isEmpty ? [] : [.text(text)]) + turn.toolCalls.map { .toolCall($0) })
    }

    private func failureEvents(message: String, durationMs: Int, usage: HTTPUsage) -> [ClaudeEvent] {
        [.assistant(text: message, synthetic: true),
         .result(TurnResult(isError: true, subtype: "error", text: message, durationMs: durationMs,
                            inputTokens: usage.input, outputTokens: usage.output, cacheReadTokens: usage.cacheRead,
                            terminalReason: TurnResult.modelAPIErrorReason))]
    }

    private func cancelTasks(of turn: ActiveTurn) {
        turn.consumer?.cancel()
        turn.producer?.cancel()
    }

    /// Cancels the running and queued turns and pending events without reporting anything.
    private func dropEverything() {
        if let turn = active {
            turn.finished = true
            cancelTasks(of: turn)
        }
        active = nil
        queue.removeAll()
        outbox.removeAll()
        history.removeAll()
    }

    // MARK: Event delivery

    /// Queues events and delivers them on a later main-actor turn (never from inside the caller's call).
    private func deliverLater(_ events: [ClaudeEvent]) {
        outbox.append(contentsOf: events)
        guard !flushScheduled else { return }
        flushScheduled = true
        Task { [weak self] in
            guard let self else { return }
            self.flushScheduled = false
            self.flushOutbox()
        }
    }

    /// Delivers queued events in order. Re-entrant calls (a handler calling back into the session) only
    /// queue; the outer loop delivers them after the handler returns.
    private func flushOutbox() {
        guard !isFlushing else { return }
        isFlushing = true
        defer { isFlushing = false }
        while !outbox.isEmpty {
            let event = outbox.removeFirst()
            eventHandler?(event)
        }
    }

    // MARK: Helpers

    private static func logDescription(_ error: Error) -> String {
        switch error {
        case let failure as HTTPModelFailure:
            switch failure {
            case let .api(status, type, _, code):
                return "api status=\(status.map(String.init) ?? "-") type=\(type ?? "-") code=\(code.map(String.init) ?? "-")"
            case let .transport(code): return "transport \(code)"
            case .truncated: return "truncated"
            case let .emptyReply(reason): return "empty reply (\(reason ?? "-"))"
            case .invalidResponse: return "invalid response"
            case .invalidRequest: return "invalid request"
            case .redirected: return "redirected to another origin"
            }
        case let error as HTTPModelSessionError:
            return "config: \(error)"
        default:
            return String(describing: type(of: error))
        }
    }

    nonisolated static func milliseconds(_ duration: Duration) -> Int {
        let parts = duration.components
        return Int(parts.seconds) * 1000 + Int(parts.attoseconds / 1_000_000_000_000_000)
    }
}

/// Why `HTTPModelSession.listModels` failed, as a message for the user.
public struct ModelListingError: Error, LocalizedError, Equatable, Sendable {
    public var message: String

    public init(message: String) {
        self.message = message
    }

    public var errorDescription: String? { message }
}

/// The `URLSession` shared by one `HTTPModelSession`'s turns and warm-ups. Creating a task on an invalidated
/// `URLSession` raises an Objective-C exception (a crash), so an owned session is invalidated only once no
/// request is about to use it, and a retired lease refuses new work.
private final class URLSessionLease: @unchecked Sendable {
    private let session: URLSession
    private let owned: Bool
    private let lock = NSLock()
    private var users = 0
    private var retired = false

    init(session: URLSession, owned: Bool) {
        self.session = session
        self.owned = owned
    }

    /// Runs `body` with the session; throws `CancellationError` once the lease is retired.
    func withSession<T>(_ body: (URLSession) async throws -> T) async throws -> T {
        guard checkOut() else { throw CancellationError() }
        defer { checkIn() }
        return try await body(session)
    }

    /// No new work starts; an owned session is invalidated as soon as the last request finishes.
    func retire() {
        lock.lock()
        retired = true
        let idle = users == 0
        lock.unlock()
        if idle, owned { session.invalidateAndCancel() }
    }

    private func checkOut() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !retired else { return false }
        users += 1
        return true
    }

    private func checkIn() {
        lock.lock()
        users -= 1
        let invalidate = retired && users == 0
        lock.unlock()
        if invalidate, owned { session.invalidateAndCancel() }
    }
}
