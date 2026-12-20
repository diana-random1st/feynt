import Foundation
import Testing
@testable import Feynt

@MainActor
@Suite struct LocalAPIContractTests {
    /// A request that names another model loads it without making it the default: clients
    /// that say `local` (computer use, pi) stay on the model the user chose.
    @Test func aNamedRequestDoesNotChangeTheSelectedModel() async throws {
        let suite = "feynt-select-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let settings = AppSettings(defaults: defaults)
        let chosen = settings.selectedModelID
        let other = try #require(ModelCatalog.all.first { $0.id != chosen })
        let engine = EngineController(
            makeEngine: { _ in FixtureEngine(events: []) }, settings: settings,
            installedLocation: { _ in FileManager.default.temporaryDirectory })
        #expect(await engine.ensureLoaded(other))
        #expect(engine.activeModel?.id == other.id && settings.selectedModelID == chosen)
        await engine.switchTo(other)
        #expect(settings.selectedModelID == other.id)
    }

    @Test func finishingAnInFlightRequestAfterHostTeardownKeepsTheEngineAlive() async throws {
        let fixture = FixtureEngine(events: [.text("done")], waitToFinish: true)
        var host: APIHost? = try await APIHost.start(fixture: fixture)
        let origin = try #require(host?.origin)
        let url = try #require(URL(string: origin + "/mcp"))
        var request = URLRequest(url: url, timeoutInterval: 5)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: [
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": ["name": "generate", "arguments": ["prompt": "Hi", "tools": false]],
        ])
        let session = URLSession(configuration: .ephemeral)
        let pending = Task { [request] in try await session.data(for: request) }
        defer {
            pending.cancel()
            session.invalidateAndCancel()
            host?.stop()
        }

        for _ in 0..<100 {
            if await fixture.hasPendingResponse { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        try #require(await fixture.hasPendingResponse)
        host?.stop()
        host = nil
        await fixture.finishResponse()

        let (data, response) = try await pending.value
        #expect((response as? HTTPURLResponse)?.statusCode == 200)
        let body = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let result = try #require(body["result"] as? [String: Any])
        let content = try #require(result["content"] as? [[String: Any]])
        #expect(content.first?["text"] as? String == "done")
    }

    @Test func settingsAdvertiseTheCurrentListenerPort() async throws {
        let host = try await APIHost.start()
        defer { host.stop() }

        let view = host.settingsView
        #expect(view.root == host.origin)
        host.stagePort(1)
        #expect(view.root == host.origin)
        #expect(try await host.request("/health").status == 200)
        let card = try await host.request("/.well-known/agent-card.json")
        let interfaces = try #require(card.body?["supportedInterfaces"] as? [[String: String]])
        #expect(interfaces.first?["url"] == view.root + "/a2a")
    }

    @Test func openAIEndpointsReportAnIdleEngineAndRejectAnEmptyPrompt() async throws {
        let host = try await APIHost.start()
        defer { host.stop() }

        let health = try await host.request("/health?client=diana")
        #expect(health.status == 200)
        #expect(health.body?["status"] as? String == "no_model")
        #expect(health.body?["loaded"] as? [String] == [])

        let metrics = try await host.request("/metrics")
        #expect(metrics.status == 200)
        #expect(metrics.body?["requests"] as? Int == 0)
        #expect(metrics.body?["completion_tokens"] as? Int == 0)

        let models = try await host.request("/v1/models")
        #expect(models.status == 200)
        let entries = try #require(models.body?["data"] as? [[String: Any]])
        #expect(entries.contains { $0["id"] as? String == "local" })

        let empty = try await host.request("/v1/chat/completions", json: ["messages": []])
        #expect(empty.status == 400)
        let error = try #require(empty.body?["error"] as? [String: Any])
        #expect((error["message"] as? String)?.contains("messages") == true)
        #expect(try await host.request("/unknown").status == 404)
    }

    @Test func openAICompletionPassesTypedTurnsAndReportsUsage() async throws {
        let fixture = FixtureEngine(events: [.reasoning("plan"), .text("Hello "), .text("Diana")])
        let host = try await APIHost.start(fixture: fixture)
        defer { host.stop() }

        let completion = try await host.request("/v1/chat/completions", json: [
            "model": "local",
            "messages": [
                ["role": "system", "content": "Reply briefly"],
                ["role": "user", "content": [["type": "text", "text": "Hi"]]],
            ],
            "max_completion_tokens": 12,
            "chat_template_kwargs": ["enable_thinking": true],
        ])
        #expect(completion.status == 200)
        #expect(completion.body?["model"] as? String == ModelCatalog.defaultModel.repo)
        let choices = try #require(completion.body?["choices"] as? [[String: Any]])
        let choice = try #require(choices.first)
        let message = try #require(choice["message"] as? [String: Any])
        #expect(choice["finish_reason"] as? String == "stop")
        #expect(message["content"] as? String == "Hello Diana")
        #expect(message["reasoning_content"] as? String == "plan")
        let usage = try #require(completion.body?["usage"] as? [String: Any])
        #expect(usage["total_tokens"] as? Int == 7)
        #expect((usage["prompt_tokens_details"] as? [String: Int])?["cached_tokens"] == 2)

        let calls = await fixture.calls
        let call = try #require(calls.first)
        #expect(call.turns == [
            EngineTurn(role: .system, content: "Reply briefly"),
            EngineTurn(role: .user, content: "Hi"),
        ])
        #expect(call.options.maxTokens == 12)
        #expect(call.options.thinking)
        #expect(call.options.contextLimit == ModelCatalog.defaultModel.contextLimit)
        let metrics = try await host.request("/metrics")
        #expect(metrics.body?["requests"] as? Int == 1)
        #expect(metrics.body?["completion_tokens"] as? Int == 2)
        #expect(try await host.request("/health").body?["status"] as? String == "ok")
    }

    @Test func streamedToolCallKeepsItsArgumentsAndEndsWithDone() async throws {
        let arguments = #"{"name":"fixture","count":2}"#
        let call = EngineToolCall(id: "fixture-call", name: "fixture_action", argumentsJSON: arguments)
        let host = try await APIHost.start(fixture: FixtureEngine(events: [
            .reasoning("plan"), .text("Sending"), .toolCall(call),
        ]))
        defer { host.stop() }

        let response = try await host.request("/v1/chat/completions", json: [
            "messages": [["role": "user", "content": "Prepare the sample result"]],
            "stream": true,
        ])
        #expect(response.status == 200)
        #expect(response.contentType?.hasPrefix("text/event-stream") == true)
        let events = response.text.split(separator: "\n")
        #expect(events.last == "data: [DONE]")
        let chunks = try events.dropLast().map { line -> [String: Any] in
            #expect(line.hasPrefix("data: "))
            let json = try JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8))
            return try #require(json as? [String: Any])
        }
        #expect(chunks.count == 4)
        #expect(Set(chunks.compactMap { $0["id"] as? String }).count == 1)
        let choices = try chunks.map { chunk in
            try #require((chunk["choices"] as? [[String: Any]])?.first)
        }
        let deltas = try choices.map { try #require($0["delta"] as? [String: Any]) }
        #expect(deltas.map { $0["reasoning_content"] as? String }.compactMap { $0 } == ["plan"])
        #expect(deltas.map { $0["content"] as? String }.compactMap { $0 } == ["Sending"])
        let emitted = try #require(deltas.compactMap { $0["tool_calls"] as? [[String: Any]] }.first?.first)
        #expect(emitted["id"] as? String == call.id)
        #expect(emitted["index"] as? Int == 0)
        #expect(emitted["function"] as? [String: String] == ["name": call.name, "arguments": arguments])
        #expect(choices.last?["finish_reason"] as? String == "tool_calls")
    }

    @Test func a2aPersistsAnAnswerAndUsesItsContextOnTheNextTurn() async throws {
        let fixture = FixtureEngine(events: [.text("fixture answer")])
        let host = try await APIHost.start(fixture: fixture)
        defer { host.stop() }

        func send(_ text: String, context: String) async throws -> [String: Any] {
            let response = try await host.rpc("/a2a", method: "SendMessage", params: [
                "message": ["role": "ROLE_USER", "contextId": context, "parts": [["text": text]]],
                "metadata": ["tools": false],
            ])
            #expect(response.status == 200)
            return try #require(response.result?["task"] as? [String: Any])
        }

        let first = try await send("First question", context: "fixture-conversation")
        let id = try #require(first["id"] as? String)
        let saved = try await host.rpc("/a2a", method: "GetTask", params: ["id": id, "historyLength": 2])
        #expect((saved.result?["status"] as? [String: Any])?["state"] as? String == "TASK_STATE_COMPLETED")
        let artifacts = try #require(saved.result?["artifacts"] as? [[String: Any]])
        #expect(artifacts.first?["parts"] as? [[String: String]] == [["text": "fixture answer"]])
        #expect((saved.result?["history"] as? [[String: Any]])?.count == 2)
        #expect(try await host.rpc("/a2a", method: "CancelTask", params: ["id": id]).errorCode == -32002)

        let second = try await send("Second question", context: "fixture-conversation")
        #expect(second["id"] as? String != id)
        let calls = await fixture.calls
        #expect(calls.count == 2)
        #expect(calls.last?.turns == [
            EngineTurn(role: .user, content: "First question"),
            EngineTurn(role: .assistant, content: "fixture answer"),
            EngineTurn(role: .user, content: "Second question"),
        ])
    }

    @Test func a2aStreamAndSavedArtifactContainTheSameText() async throws {
        let host = try await APIHost.start(fixture: FixtureEngine(events: [.text("Hello "), .text("Diana")]))
        defer { host.stop() }

        let response = try await host.rpc("/a2a", method: "SendStreamingMessage", params: [
            "message": ["role": "ROLE_USER", "parts": [["text": "Hello"]]],
            "metadata": ["tools": false],
        ])
        #expect(response.status == 200)
        #expect(response.contentType?.hasPrefix("text/event-stream") == true)
        let events = try response.text.split(separator: "\n").map { line in
            try #require(line.hasPrefix("data: "))
            let json = try JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8))
            let envelope = try #require(json as? [String: Any])
            #expect(envelope["id"] as? Int == 42)
            return try #require(envelope["result"] as? [String: Any])
        }
        try #require(events.count == 4)
        let task = try #require(events[0]["task"] as? [String: Any])
        let id = try #require(task["id"] as? String)
        let initialStatus = try #require(task["status"] as? [String: Any])
        #expect(initialStatus["state"] as? String == "TASK_STATE_WORKING")

        let updates = try events[1...2].map { try #require($0["artifactUpdate"] as? [String: Any]) }
        #expect(updates.compactMap { $0["append"] as? Bool } == [false, true])
        #expect(updates.allSatisfy { $0["taskId"] as? String == id })
        let chunks = try updates.map { update in
            let artifact = try #require(update["artifact"] as? [String: Any])
            return try #require((artifact["parts"] as? [[String: String]])?.first?["text"])
        }
        #expect(chunks == ["Hello ", "Diana"])
        let final = try #require(events[3]["statusUpdate"] as? [String: Any])
        #expect(final["taskId"] as? String == id)
        #expect((final["status"] as? [String: Any])?["state"] as? String == "TASK_STATE_COMPLETED")

        let saved = try await host.rpc("/a2a", method: "GetTask", params: ["id": id, "historyLength": 0])
        let artifacts = try #require(saved.result?["artifacts"] as? [[String: Any]])
        #expect(artifacts.first?["parts"] as? [[String: String]] == [["text": chunks.joined()]])
        #expect(saved.result?["history"] == nil)
        #expect(host.engineState == .ready)
    }

    @Test func mcpNegotiatesBothProtocolRevisionsAndPublishesItsTools() async throws {
        let host = try await APIHost.start()
        defer { host.stop() }

        let legacy = try await host.rpc(
            "/mcp", method: "initialize", params: ["protocolVersion": "2025-11-25"])
        #expect(legacy.status == 200)
        #expect(legacy.result?["protocolVersion"] as? String == "2025-11-25")

        let params = ["_meta": ["io.modelcontextprotocol/protocolVersion": "2026-07-28"]]
        let discovery = try await host.rpc(
            "/mcp", method: "server/discover", params: params,
            headers: ["Mcp-Protocol-Version": "2026-07-28", "Mcp-Method": "server/discover"])
        #expect(discovery.status == 200)
        #expect(discovery.result?["supportedVersions"] as? [String] == ["2026-07-28"])

        let catalog = try await host.rpc("/mcp", method: "tools/list")
        #expect(catalog.status == 200)
        let tools = try #require(catalog.result?["tools"] as? [[String: Any]])
        #expect(tools.contains { $0["name"] as? String == "generate" })
        #expect(try await host.request("/mcp").status == 405)
    }

    @Test func a2aAdvertisesTheBoundEndpointAndReturnsAMissingTaskError() async throws {
        let host = try await APIHost.start()
        defer { host.stop() }

        let card = try await host.request("/.well-known/agent-card.json")
        #expect(card.status == 200)
        let interfaces = try #require(card.body?["supportedInterfaces"] as? [[String: Any]])
        #expect(interfaces.first?["protocolVersion"] as? String == "1.0")
        #expect(interfaces.first?["url"] as? String == host.origin + "/a2a")

        let missing = try await host.rpc("/a2a", method: "GetTask", params: ["id": "missing"])
        #expect(missing.status == 200)
        #expect(missing.errorCode == -32001)
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["FEYNT_TEST_INSTALLED_ENGINE"] == "1"))
    func installedEngineAnswersOpenAIMCPAndA2ARequests() async throws {
        let model = ModelCatalog.qwen4Uncensored
        _ = try #require(ModelResolver.installedLocation(for: model), "Install the qwen4-uncensored model")
        let host = try await APIHost.start(useInstalledEngine: true)
        defer { host.stop() }

        let chat = try await host.request("/v1/chat/completions", json: [
            "model": model.id,
            "messages": [["role": "user", "content": "Hello"]],
            "max_tokens": 8,
            "temperature": 0,
        ], timeout: 90)
        #expect(chat.status == 200)
        let choices = try #require(chat.body?["choices"] as? [[String: Any]])
        let message = try #require(choices.first?["message"] as? [String: Any])
        let text = try #require(message["content"] as? String)
        #expect(!text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

        let mcp = try await host.rpc("/mcp", method: "tools/call", params: [
            "name": "generate",
            "arguments": ["model": model.id, "prompt": "Hello", "max_tokens": 8, "tools": false],
        ], timeout: 90)
        #expect(mcp.status == 200)
        #expect(mcp.result?["isError"] as? Bool == false)
        let response = try #require(mcp.result?["structuredContent"] as? [String: Any])
        let answer = try #require(response["text"] as? String)
        #expect(!answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        #expect((response["usage"] as? [String: Any])?["generatedTokens"] as? Int ?? 0 > 0)
        #expect(host.engineState == .ready)

        let a2a = try await host.rpc("/a2a", method: "SendMessage", params: [
            "message": ["role": "ROLE_USER", "parts": [["text": "Hello"]]],
            "metadata": ["model": model.id, "maxTokens": 8, "tools": false],
        ], timeout: 90)
        #expect(a2a.status == 200)
        let task = try #require(a2a.result?["task"] as? [String: Any])
        let status = try #require(task["status"] as? [String: Any])
        #expect(status["state"] as? String == "TASK_STATE_COMPLETED")
        let artifacts = try #require(task["artifacts"] as? [[String: Any]])
        let parts = try #require(artifacts.first?["parts"] as? [[String: Any]])
        let reply = try #require(parts.first?["text"] as? String)
        #expect(!reply.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        #expect(host.engineState == .ready)

        let pending = try await host.rpc("/a2a", method: "SendMessage", params: [
            "message": ["role": "ROLE_USER", "parts": [[
                "text": "Write a numbered list of 1000 fictional planets, with a sentence for each planet.",
            ]]],
            "metadata": ["model": model.id, "maxTokens": 4096, "tools": false],
            "configuration": ["returnImmediately": true],
        ])
        let pendingTask = try #require(pending.result?["task"] as? [String: Any])
        let pendingId = try #require(pendingTask["id"] as? String)
        #expect((pendingTask["status"] as? [String: Any])?["state"] as? String == "TASK_STATE_WORKING")
        for _ in 0..<100 where host.engineState != .generating {
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(host.engineState == .generating)
        let canceled = try await host.rpc("/a2a", method: "CancelTask", params: ["id": pendingId])
        #expect((canceled.result?["status"] as? [String: Any])?["state"] as? String == "TASK_STATE_CANCELED")
        for _ in 0..<100 where host.engineState == .generating {
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(host.engineState == .ready)

        let next = try await host.request("/v1/chat/completions", json: [
            "model": model.id,
            "messages": [["role": "user", "content": "Hello"]],
            "max_tokens": 8,
        ])
        #expect(next.status == 200)
        let stored = try await host.rpc("/a2a", method: "GetTask", params: ["id": pendingId])
        #expect((stored.result?["status"] as? [String: Any])?["state"] as? String == "TASK_STATE_CANCELED")
        #expect(stored.result?["artifacts"] == nil)

        let unload = try await host.rpc("/mcp", method: "tools/call", params: [
            "name": "unload_model", "arguments": ["model": model.id],
        ])
        let unloaded = unload.result?["structuredContent"] as? [String: Any]
        #expect(unloaded?["unloaded"] as? Bool == true)
        let health = try await host.request("/health")
        #expect(health.body?["loaded"] as? [String] == [])
    }
}

private struct APIResponse {
    let status: Int
    let body: [String: Any]?
    let contentType: String?
    let text: String
    var result: [String: Any]? { body?["result"] as? [String: Any] }
    var errorCode: Int? { (body?["error"] as? [String: Any])?["code"] as? Int }
}

private actor FixtureEngine: InferenceEngine {
    let events: [EngineEvent]
    private let waitToFinish: Bool
    private var response: AsyncStream<EngineEvent>.Continuation?
    private(set) var isLoaded = false
    let isSpeculative = false
    private(set) var calls: [(turns: [EngineTurn], options: GenerationOptions)] = []
    var hasPendingResponse: Bool { response != nil }

    init(events: [EngineEvent], waitToFinish: Bool = false) {
        self.events = events
        self.waitToFinish = waitToFinish
    }

    func load(modelDirectory: URL, drafterDirectory: URL?) async throws { isLoaded = true }
    func unload() async { isLoaded = false }

    func finishResponse() {
        response?.finish()
        response = nil
    }

    func generate(turns: [EngineTurn], options: GenerationOptions) async throws -> AsyncStream<EngineEvent> {
        guard isLoaded else { throw EngineError.notLoaded }
        calls.append((turns, options))
        let (stream, continuation) = AsyncStream.makeStream(of: EngineEvent.self)
        for event in events { continuation.yield(event) }
        continuation.yield(.finished(GenerationStats(
            tokensPerSecond: 10, generatedTokens: 2, promptTokens: 5, cachedPromptTokens: 2)))
        if waitToFinish {
            response = continuation
        } else {
            continuation.finish()
        }
        return stream
    }
}

@MainActor
private final class APIHost {
    private let suite: String
    private let defaults: UserDefaults
    private let engine: EngineController
    private let server: APIServer
    private let mcp: MCPServers
    private let session = URLSession(configuration: .ephemeral)
    var origin: String { "http://127.0.0.1:\(server.listeningPort ?? 0)" }
    var engineState: EngineController.State { engine.state }
    var settingsView: SettingsView { SettingsView(settings: server.settings, engine: engine, api: server, mcp: mcp) }

    func stagePort(_ port: Int) { server.settings.port = port }

    private init(fixture: FixtureEngine?, useInstalledEngine: Bool) throws {
        suite = "feynt-api-tests-\(UUID().uuidString)"
        defaults = try #require(UserDefaults(suiteName: suite))
        let settings = AppSettings(defaults: defaults)
        settings.port = 0
        engine = EngineController(
            makeEngine: { spec in
                if useInstalledEngine { return DFlashEngine(drafterKind: spec.drafterKind) }
                guard let fixture else { preconditionFailure("This route should not load a model") }
                return fixture
            },
            settings: settings,
            installedLocation: { spec in
                if useInstalledEngine { return ModelResolver.installedLocation(for: spec) }
                guard fixture != nil, spec.id == ModelCatalog.defaultModel.id else { return nil }
                return FileManager.default.temporaryDirectory
            })
        // No MCP servers: the file does not exist, so nothing is read from the user's own.
        mcp = MCPServers(
            configURL: FileManager.default.temporaryDirectory.appending(path: "\(suite)-mcp.json"),
            log: { _ in })
        server = APIServer(engine: engine, settings: settings, mcp: mcp)
    }

    static func start(fixture: FixtureEngine? = nil, useInstalledEngine: Bool = false) async throws -> APIHost {
        let host = try APIHost(fixture: fixture, useInstalledEngine: useInstalledEngine)
        host.server.start()
        do {
            for _ in 0..<100 {
                if let port = host.server.listeningPort, port != 0 { return host }
                try await Task.sleep(for: .milliseconds(20))
            }
            throw URLError(.cannotConnectToHost)
        } catch {
            host.stop()
            throw error
        }
    }

    func stop() {
        session.invalidateAndCancel()
        server.stop()
        defaults.removePersistentDomain(forName: suite)
    }

    func request(
        _ path: String, json: [String: Any]? = nil, headers: [String: String] = [:], timeout: TimeInterval = 5
    ) async throws -> APIResponse {
        let url = try #require(URL(string: origin + path))
        var request = URLRequest(url: url, timeoutInterval: timeout)
        for (name, value) in headers { request.setValue(value, forHTTPHeaderField: name) }
        if let json {
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = try JSONSerialization.data(withJSONObject: json)
        }
        let (data, response) = try await session.data(for: request)
        let http = try #require(response as? HTTPURLResponse)
        let body = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        return APIResponse(
            status: http.statusCode, body: body, contentType: http.value(forHTTPHeaderField: "Content-Type"),
            text: String(decoding: data, as: UTF8.self))
    }

    func rpc(
        _ path: String, method: String, params: [String: Any] = [:],
        headers: [String: String] = [:], timeout: TimeInterval = 5
    ) async throws -> APIResponse {
        try await request(path, json: [
            "jsonrpc": "2.0", "id": 42, "method": method, "params": params,
        ], headers: headers, timeout: timeout)
    }
}
