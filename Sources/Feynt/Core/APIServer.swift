import Foundation
import MLXLMCommon
import SwiftUI
import FeyntAgent

/// Cumulative counters served at `/metrics` — the same numbers the tray shows.
struct APIMetrics: Sendable, Equatable {
    var requests = 0
    var promptTokens = 0
    var completionTokens = 0
    private var decodeSeconds: Double = 0
    private var acceptedPerStepSum: Double = 0
    private var acceptedSamples = 0

    var meanDecodeTokensPerSecond: Double {
        decodeSeconds > 0 ? Double(completionTokens) / decodeSeconds : 0
    }
    var meanAcceptLength: Double {
        acceptedSamples > 0 ? acceptedPerStepSum / Double(acceptedSamples) : 0
    }

    mutating func record(_ stats: GenerationStats) {
        promptTokens += stats.promptTokens
        completionTokens += stats.generatedTokens
        if stats.tokensPerSecond > 0 {
            decodeSeconds += Double(stats.generatedTokens) / stats.tokensPerSecond
        }
        if stats.acceptedPerStep > 0 {
            acceptedPerStepSum += stats.acceptedPerStep
            acceptedSamples += 1
        }
    }
}

/// Serialises generations. The engine holds one model and the GPU is not shareable, so a
/// second request waits rather than interleaving.
actor GenerationGate {
    private var busy = false
    private var waiting: [CheckedContinuation<Void, Never>] = []

    func acquire() async {
        if !busy {
            busy = true
            return
        }
        await withCheckedContinuation { waiting.append($0) }
    }

    func release() {
        if waiting.isEmpty {
            busy = false
        } else {
            waiting.removeFirst().resume()
        }
    }
}

/// OpenAI-compatible endpoint served from inside the app, so external clients keep working
/// after the Python server was dropped.
@MainActor
final class APIServer: ObservableObject, EngineLifecycleObserver {
    @Published private(set) var isRunning = false
    @Published private(set) var metrics = APIMetrics()
    @Published private(set) var lastError: String?

    private var http: HTTPServer?
    // Internal rather than private: the MCP and A2A endpoints live in their own files and
    // generate through the same gate, engine and settings as the OpenAI route.
    let gate = GenerationGate()
    /// Tasks and conversations of the A2A endpoint; see `A2AEndpoint.swift`.
    let a2a = A2ARegistry()
    // In-flight requests can outlive the host that started the listener.
    let engine: EngineController
    let settings: AppSettings
    /// MCP servers whose tools the agent endpoints may offer: the trusted ones only.
    let mcp: MCPServers
    /// Computer tasks; see `ComputerEndpoint.swift`.
    let computer = ComputerRunner()

    init(engine: EngineController, settings: AppSettings, mcp: MCPServers) {
        self.engine = engine
        self.settings = settings
        self.mcp = mcp
    }

    var listeningPort: UInt16? { http?.listeningPort }
    var servicePort: Int { listeningPort.map(Int.init) ?? settings.port }
    var origin: String { "http://127.0.0.1:\(servicePort)" }
    var baseURL: String { origin + "/v1" }

    func start() {
        guard !isRunning else { return }
        let server = HTTPServer { [weak self] request, responder in
            Task { @MainActor in self?.route(request, responder) }
        }
        do {
            try server.start(port: UInt16(clamping: settings.port))
            http = server
            isRunning = true
            lastError = nil
            AppLog.write("api server listening on 127.0.0.1:\(settings.port)")
        } catch {
            lastError = error.localizedDescription
            AppLog.write("api server failed: \(error.localizedDescription)")
        }
    }

    func stop() {
        http?.stop()
        http = nil
        isRunning = false
    }

    /// Re-bind after a port change; silently does nothing when the server is stopped.
    func restartIfRunning() {
        guard isRunning else { return }
        stop()
        start()
    }

    func engineDidLoad() { start() }

    /// Deliberately not `stop()`. The idle timeout unloads the weights, which is the whole
    /// point of it, but a client that then connects should get an answer rather than a
    /// refused connection: `run(_:responder:)` reloads on demand. Tearing the listener down
    /// made the two features contradict each other - the endpoint a user copied out of the
    /// menu bar stopped existing five minutes after they last used it.
    func engineDidUnload() {}

    // MARK: - Routing

    private func route(_ request: HTTPRequest, _ responder: HTTPResponder) {
        let path = request.path.components(separatedBy: "?").first ?? request.path
        switch (request.method, path) {
        case ("GET", "/health"):
            responder.sendJSON(status: 200, object: healthPayload())
        case ("GET", "/metrics"):
            responder.sendJSON(status: 200, object: metricsPayload())
        case ("GET", "/v1/models"):
            responder.sendJSON(status: 200, object: modelsPayload())
        case ("POST", "/v1/chat/completions"):
            handleCompletion(request, responder)
        case ("POST", "/v1/messages"):
            handleMessages(request, responder)
        case ("POST", "/v1/messages/count_tokens"):
            handleCountTokens(request, responder)
        case ("POST", "/load"):
            handleLoad(request, responder)
        case ("POST", "/mcp"):
            handleMCP(request, responder)
        case ("GET", "/mcp"), ("DELETE", "/mcp"):
            // MCP 2026-07-28 removed the standalone GET stream and protocol sessions; a
            // client from an earlier revision probing for either gets the answer the spec
            // asks for rather than a generic 404.
            responder.send(status: 405, contentType: "text/plain", body: Data())
        case ("GET", "/computer"), ("POST", "/computer"):
            handleComputer(request, responder)
        case ("GET", "/.well-known/agent-card.json"):
            responder.sendJSON(status: 200, object: agentCard())
        case ("POST", "/a2a"):
            handleA2A(request, responder)
        case ("OPTIONS", _):
            responder.send(status: 200, contentType: "text/plain", body: Data())
        default:
            responder.sendJSON(
                status: 404, object: ["error": ["message": "unknown route \(path)"]])
        }
    }

    /// Starts loading a model and answers at once. `feynt` calls it as a session opens, so
    /// the weights load while the first prompt is being typed instead of after it is sent;
    /// the completion that follows waits on the same load.
    private func handleLoad(_ request: HTTPRequest, _ responder: HTTPResponder) {
        let body = (try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]
        guard let spec = resolveModel(body?["model"] as? String), ModelResolver.isPresent(spec) else {
            responder.sendJSON(
                status: 404,
                object: ["error": ["message": "no such model on disk", "code": "model_not_found"]])
            return
        }
        Task { [engine] in _ = await engine.ensureLoaded(spec) }
        responder.sendJSON(status: 202, object: ["model": spec.repo, "status": "loading"])
    }

    private func healthPayload() -> [String: Any] {
        var payload: [String: Any] = [
            "model": engine.activeModel?.repo ?? settings.selectedModel.repo,
            "loaded": engine.loadedModels.map(\.repo),
            "mode": engine.stats.speculative ? "speculative" : "plain",
        ]
        switch engine.state {
        case .ready, .generating: payload["status"] = "ok"
        case .loading: payload["status"] = "loading"
        case .failed(let message):
            payload["status"] = "error"
            payload["error"] = message
        case .unloaded: payload["status"] = "no_model"
        }
        return payload
    }

    private func metricsPayload() -> [String: Any] {
        [
            "model": engine.activeModel?.repo ?? settings.selectedModel.repo,
            "mode": engine.stats.speculative ? "speculative" : "plain",
            "requests": metrics.requests,
            "prompt_tokens": metrics.promptTokens,
            "completion_tokens": metrics.completionTokens,
            "mean_decode_tokens_per_sec": metrics.meanDecodeTokensPerSecond,
            "mean_accept_len": metrics.meanAcceptLength,
        ]
    }

    private func modelsPayload() -> [String: Any] {
        let created = Int(Date().timeIntervalSince1970)
        let current = engine.activeModel ?? settings.selectedModel
        let models = [("local", current)] + ModelCatalog.all.filter(engine.isInstalled).map { ($0.repo, $0) }
        // The context window and whether images are read, so `feynt` knows when to compact
        // a conversation and whether read_file may hand the model a picture.
        return [
            "object": "list",
            "data": models.map { id, spec in
                [
                    "id": id, "object": "model", "created": created, "owned_by": "feynt",
                    "context_length": spec.contextLimit ?? Self.contextLength(of: spec) as Any,
                    "vision": Self.hasVision(spec),
                ] as [String: Any]
            },
        ]
    }

    // MARK: - Chat completions

    private func handleCompletion(_ request: HTTPRequest, _ responder: HTTPResponder) {
        guard let parsed = ChatRequest(body: request.body) else {
            responder.sendJSON(
                status: 400,
                object: [
                    "error": [
                        "message":
                            "no usable messages: expected a non-empty `messages` array whose "
                            + "entries carry text content, as a string or as typed parts"
                    ]
                ])
            return
        }
        if let formatError = parsed.formatError {
            responder.sendJSON(status: 400, object: ["error": ["message": formatError]])
            return
        }
        if let imageError = parsed.imageError {
            responder.sendJSON(status: 400, object: ["error": ["message": imageError]])
            return
        }
        guard let spec = resolveModel(parsed.model) else {
            responder.sendJSON(
                status: 404,
                object: [
                    "error": [
                        "message":
                            "unknown model '\(parsed.model ?? "")'; GET /v1/models lists what "
                            + "this server has",
                        "code": "model_not_found",
                    ]
                ])
            return
        }
        guard engine.isInstalled(spec) else {
            responder.sendJSON(
                status: 404,
                object: [
                    "error": [
                        "message": "\(spec.title) is not downloaded", "code": "model_not_found",
                    ]
                ])
            return
        }
        countRequest()

        let task = Task { [weak self] in
            guard let self else { return }
            // One generation at a time; everything else queues behind this.
            await self.gate.acquire()
            defer { Task { await self.gate.release() } }
            await self.run(parsed, spec: spec, responder: responder)
        }
        // Same as the MCP route: a client that hangs up mid-answer - an agent interrupting a
        // turn - stops the generation instead of leaving it to finish for nobody.
        responder.onPeerClosed = { task.cancel() }
    }

    /// For the Anthropic route, which lives in its own file and cannot set `metrics`.
    func countRequest() { metrics.requests += 1 }

    /// Nil when the reply was cut short before the engine reported its counters.
    func recordGeneration(_ stats: GenerationStats?) {
        if let stats { metrics.record(stats) }
        engine.generationFinished(stats)
    }

    /// Clients like pi name a model. With more than one resident the name decides which
    /// one answers, and an unknown name is an error rather than silently the current one:
    /// a typo would otherwise run on the wrong weights and nobody would know.
    func resolveModel(_ name: String?) -> ModelSpec? {
        guard let name, !name.isEmpty, name != "local" else { return settings.selectedModel }
        let wanted = name.lowercased()
        return ModelCatalog.all.first { spec in
            [spec.id, spec.repo, spec.title, spec.directoryName].contains { $0.lowercased() == wanted }
                || spec.repo.lowercased().hasSuffix("/" + wanted)
        }
    }

    private func run(_ request: ChatRequest, spec: ModelSpec, responder: HTTPResponder) async {
        guard await engine.ensureLoaded(spec) else {
            responder.sendJSON(
                status: 503, object: ["error": ["message": "no model loaded"]])
            return
        }

        var options = GenerationOptions(
            maxTokens: request.maxTokens,
            temperature: request.temperature,
            thinking: request.thinking ?? settings.thinkingByDefault,
            tools: request.tools, responseFormat: request.responseFormat)
        options.reasoningEffort = request.reasoningEffort

        let stream: AsyncStream<EngineEvent>
        do {
            stream = try await engine.generate(turns: request.turns, options: options)
        } catch {
            responder.sendJSON(
                status: 503, object: ["error": ["message": error.localizedDescription]])
            return
        }

        let id = "chatcmpl-\(UUID().uuidString.prefix(24))"
        let model = spec.repo
        var text = ""
        var reasoning = ""
        var toolCalls: [EngineToolCall] = []
        var stats = GenerationStats()
        var finished = false

        if request.stream { responder.beginEventStream() }

        for await event in stream {
            switch event {
            case .text(let chunk):
                text += chunk
                if request.stream {
                    responder.writeEvent(
                        Self.sseChunk(id: id, model: model, delta: ["content": chunk]))
                }
            case .reasoning(let chunk):
                reasoning += chunk
                if request.stream {
                    responder.writeEvent(
                        Self.sseChunk(id: id, model: model, delta: ["reasoning_content": chunk]))
                }
            case .toolCall(let call):
                toolCalls.append(call)
                if request.stream {
                    // OpenAI streams calls as indexed deltas; a client that assembles them
                    // needs the index even when the whole call arrives in one piece.
                    responder.writeEvent(
                        Self.sseChunk(
                            id: id, model: model,
                            delta: ["tool_calls": [Self.toolCallJSON(call, index: toolCalls.count - 1)]]))
                }
            case .finished(let value):
                stats = value
                finished = true
            }
        }

        // An agent once got an empty reply with zero usage and the log had nothing about it.
        if !finished {
            AppLog.write(
                "chat request ended without the engine's finish: \(text.count) characters, "
                    + "\(toolCalls.count) calls, cancelled \(Task.isCancelled)")
        }

        recordGeneration(stats)

        // A turn that ended in tool calls is not finished; a client that sees "stop" here
        // will treat the empty content as the answer and never run the tools.
        let finish = toolCalls.isEmpty ? "stop" : "tool_calls"

        if request.stream {
            responder.writeEvent(
                Self.sseChunk(id: id, model: model, delta: [:], finish: finish))
            // pi asks for this and sizes its context from it: without the chunk it counted
            // every turn as zero tokens, so it would never compact before overflowing.
            if request.includeUsage {
                responder.writeEvent(Self.sseEvent([
                    "id": id, "object": "chat.completion.chunk",
                    "created": Int(Date().timeIntervalSince1970), "model": model,
                    "choices": [] as [Any], "usage": Self.usageJSON(stats),
                ]))
            }
            responder.writeEvent("data: [DONE]\n\n")
            responder.finish()
        } else {
            var message: [String: Any] = ["role": "assistant", "content": text]
            // The existing client reads the thinking block from this field.
            if !reasoning.isEmpty { message["reasoning_content"] = reasoning }
            if !toolCalls.isEmpty {
                message["tool_calls"] = toolCalls.enumerated().map {
                    Self.toolCallJSON($1, index: $0)
                }
            }
            responder.sendJSON(
                status: 200,
                object: [
                    "id": id,
                    "object": "chat.completion",
                    "created": Int(Date().timeIntervalSince1970),
                    "model": model,
                    "choices": [["index": 0, "message": message, "finish_reason": finish]],
                    "usage": Self.usageJSON(stats),
                ])
        }
    }

    private static func usageJSON(_ stats: GenerationStats) -> [String: Any] {
        [
            "prompt_tokens": stats.promptTokens,
            "completion_tokens": stats.generatedTokens,
            "total_tokens": stats.promptTokens + stats.generatedTokens,
            // What the prefix cache served instead of prefilling. OpenAI's field, and the
            // only way a client can tell a cheap turn from an expensive one: on this machine
            // a 5.3k-token prompt costs 3.5s to prefill and nothing at all when it hits. An
            // agent re-sends its whole conversation every step, so this is the number that
            // says whether that is free.
            "prompt_tokens_details": ["cached_tokens": stats.cachedPromptTokens],
            // llama.cpp's field. A client cannot time the prefill itself: a reply that is a
            // tool call is held back until it is whole, so its first byte says nothing.
            "timings": [
                "prompt_ms": stats.promptTokensPerSecond > 0
                    ? Double(max(0, stats.promptTokens - stats.cachedPromptTokens))
                        / stats.promptTokensPerSecond * 1000 : 0,
                "predicted_per_second": stats.tokensPerSecond,
            ],
        ]
    }

    /// One tool call in OpenAI's shape. `arguments` is a JSON *string*, not an object —
    /// that is the wire format, and clients parse it themselves.
    private static func toolCallJSON(_ call: EngineToolCall, index: Int) -> [String: Any] {
        [
            "index": index,
            "id": call.id,
            "type": "function",
            "function": ["name": call.name, "arguments": call.argumentsJSON],
        ]
    }

    private static func sseChunk(
        id: String, model: String, delta: [String: Any], finish: String? = nil
    ) -> String {
        sseEvent([
            "id": id,
            "object": "chat.completion.chunk",
            "created": Int(Date().timeIntervalSince1970),
            "model": model,
            "choices": [
                ["index": 0, "delta": delta, "finish_reason": finish as Any? ?? NSNull()]
            ],
        ])
    }

    private static func sseEvent(_ payload: [String: Any]) -> String {
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              let json = String(data: data, encoding: .utf8)
        else { return "" }
        return "data: \(json)\n\n"
    }
}

/// Lenient decode: unknown fields are ignored rather than rejected, because clients send
/// plenty of OpenAI parameters this engine has no use for.
private struct ChatRequest {
    let turns: [EngineTurn]
    let maxTokens: Int
    let temperature: Float
    let stream: Bool
    /// `stream_options.include_usage`: a streamed reply then ends with a usage chunk.
    let includeUsage: Bool
    let thinking: Bool?
    /// `low`, `high` or `xhigh`; nil when the request named none or turned reasoning off.
    let reasoningEffort: String?
    let model: String?
    let tools: [[String: any Sendable]]?
    /// Set when an image part could not be read, so the request is refused with the reason
    /// rather than answered as if the picture were not there.
    private(set) var imageError: String?
    /// `response_format`, decoded by mac-mlx's decoder; `formatError` when it is unusable.
    private(set) var responseFormat: ResponseFormat?
    private(set) var formatError: String?

    /// OpenAI messages carry either a string or a list of typed parts, and real clients
    /// send both: pi puts its system prompt in a string and the user's turn in
    /// `[{"type": "text", "text": …}]`. Reading only the string form dropped that turn on
    /// the floor, leaving a conversation with a system prompt and nothing to answer — which
    /// the chat template rejects outright, so the request came back as a Jinja exception
    /// rather than as anything a client could act on.
    ///
    /// Images are read separately, by ``images(from:)``; audio is skipped.
    private static func text(from content: Any?) -> String? {
        if let text = content as? String { return text }
        guard let parts = content as? [[String: Any]] else { return nil }
        let pieces = parts.compactMap { part -> String? in
            guard part["type"] as? String == "text" else { return nil }
            return part["text"] as? String
        }
        return pieces.isEmpty ? nil : pieces.joined(separator: "\n")
    }

    init?(body: Data) {
        guard let root = try? JSONSerialization.jsonObject(with: body) as? [String: Any] else {
            return nil
        }
        let rawMessages = root["messages"] as? [[String: Any]] ?? []
        var imageError: String?
        turns = rawMessages.compactMap { entry in
            let role = EngineTurn.Role(rawValue: entry["role"] as? String ?? "user") ?? .user
            let calls = Self.toolCalls(from: entry["tool_calls"])
            var images: [Data] = []
            do {
                images = try Self.images(from: entry["content"])
            } catch {
                imageError = error.localizedDescription
            }
            // An assistant turn that only asked for tools carries no content, and a tool
            // result can legitimately be an empty string — dropping either would erase a
            // step of the agent loop, so only a contentless plain turn is skipped. A turn
            // that is only a picture is a question too.
            let reasoning = role == .assistant
                ? entry["reasoning_content"] as? String ?? entry["reasoning"] as? String ?? "" : ""
            guard let content = Self.text(from: entry["content"])
                ?? ((!calls.isEmpty || !reasoning.isEmpty || role == .tool || !images.isEmpty) ? "" : nil)
            else { return nil }
            return EngineTurn(
                role: role, content: content, toolCalls: calls,
                toolCallID: entry["tool_call_id"] as? String,
                toolName: entry["name"] as? String, images: role == .user ? images : [], reasoning: reasoning)
        }
        self.imageError = imageError
        guard !turns.isEmpty else { return nil }

        maxTokens = (root["max_tokens"] as? Int) ?? (root["max_completion_tokens"] as? Int) ?? 4096
        // Greedy unless the client asks otherwise. The speculative loop verifies greedily,
        // so a sampling default sent every unqualified request down the slow path while the
        // server still reported that speculation was on.
        temperature = (root["temperature"] as? NSNumber).map { $0.floatValue } ?? 0
        stream = (root["stream"] as? Bool) ?? false
        includeUsage = (root["stream_options"] as? [String: Any])?["include_usage"] as? Bool ?? false
        model = root["model"] as? String
        let kwargs = root["chat_template_kwargs"] as? [String: Any]
        // OpenAI's `reasoning_effort`, or the template's own name for it. An effort turns
        // reasoning on unless the request also says `enable_thinking: false`; `none` and
        // `minimal` turn it off.
        let effort = GenerationOptions.effort(
            root["reasoning_effort"] as? String ?? kwargs?["reasoning_effort"] as? String)
        let asked = kwargs?["enable_thinking"] as? Bool
        if effort == "off" {
            thinking = false
            reasoningEffort = nil
        } else {
            thinking = asked ?? (effort != nil ? true : nil)
            reasoningEffort = effort
        }
        // Passed to the chat template as sent. Rewriting the schema here would mean this app
        // deciding how each model wants tools described, which is the template's job.
        if let raw = root["response_format"],
            let data = try? JSONSerialization.data(withJSONObject: raw)
        {
            do {
                responseFormat = try ResponseFormatDecoder.decode(
                    JSONDecoder().decode(JSONValue.self, from: data))
            } catch {
                formatError = "response_format: \(error.localizedDescription)"
            }
        }
        let declared = root["tools"] as? [[String: any Sendable]]
        tools = (declared?.isEmpty ?? true) ? nil : declared
    }

    /// `image_url` parts, as OpenAI clients send them: `{"url": "data:image/png;base64,…"}`.
    /// Only inline images are taken. Fetching a URL a client names would make this server a
    /// way to reach whatever that URL points at, local network included.
    private static func images(from content: Any?) throws -> [Data] {
        guard let parts = content as? [[String: Any]] else { return [] }
        return try parts.compactMap { part -> Data? in
            guard part["type"] as? String == "image_url" else { return nil }
            let raw = (part["image_url"] as? [String: Any])?["url"] as? String
                ?? part["image_url"] as? String ?? ""
            return try ImageInput.decode(raw)
        }
    }

    /// Tool calls from an assistant turn the client is replaying back to us.
    private static func toolCalls(from raw: Any?) -> [EngineToolCall] {
        guard let entries = raw as? [[String: Any]] else { return [] }
        return entries.compactMap { entry in
            guard let function = entry["function"] as? [String: Any],
                let name = function["name"] as? String
            else { return nil }
            return EngineToolCall(
                id: entry["id"] as? String ?? "call_\(UUID().uuidString.prefix(24))",
                name: name,
                argumentsJSON: function["arguments"] as? String ?? "{}")
        }
    }
}
