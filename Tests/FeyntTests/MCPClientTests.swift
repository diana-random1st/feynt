import Foundation
import Testing
@testable import Feynt
@testable import FeyntAgent

// The MCP client against real servers: a Python script on stdio and Feynt's own HTTP server
// answering as a Streamable HTTP endpoint. Test names carry the spec's acceptance ids
// (feat.feynt.mcp-client, use case uc.mcp-client).

/// A stdio MCP server: `echo` returns its text and an image part, `fail` sets isError,
/// `token` returns the DEMO_TOKEN variable, and stderr repeats the token on every request.
private let stdioServer = #"""
import json, os, sys
token = os.environ.get("DEMO_TOKEN", "")
tools = [
    {"name": "echo", "description": "Echo the text back.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "fail", "description": "Always fails.", "inputSchema": {"type": "object"}},
    {"name": "token", "description": "Returns the token.", "inputSchema": {"type": "object"}},
]
for line in sys.stdin:
    message = json.loads(line)
    sys.stderr.write("got %s with %s\n" % (message.get("method"), token))
    sys.stderr.flush()
    if "id" not in message:
        continue
    method = message["method"]
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                  "serverInfo": {"name": "demo", "version": "1"}}
    elif method == "tools/list":
        result = {"tools": tools}
    elif method == "tools/call":
        name = message["params"]["name"]
        arguments = message["params"].get("arguments", {})
        if name == "echo":
            result = {"content": [{"type": "text", "text": "echo: " + arguments.get("text", "")},
                                  {"type": "image", "data": "", "mimeType": "image/png"}]}
        elif name == "fail":
            result = {"content": [{"type": "text", "text": "it broke"}], "isError": True}
        else:
            result = {"content": [{"type": "text", "text": "token is " + token}]}
    else:
        print(json.dumps({"jsonrpc": "2.0", "id": message["id"],
                          "error": {"code": -32601, "message": "no " + method}}), flush=True)
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}), flush=True)
"""#

/// A folder with the server script and an mcp.json, removed at the end.
private struct MCPSandbox {
    let root: URL
    var config: URL { root.appendingPathComponent("mcp.json") }
    var script: String { root.appendingPathComponent("server.py").path }

    init() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("feynt-mcp-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try stdioServer.write(toFile: script, atomically: true, encoding: .utf8)
    }

    func write(_ text: String) throws {
        try text.write(to: config, atomically: true, encoding: .utf8)
    }

    /// One stdio entry running the script.
    func stdio(_ name: String, trusted: Bool = false, env: [String: String] = [:]) -> String {
        let environment = env.map { #""\#($0.key)": "\#($0.value)""# }.joined(separator: ", ")
        return #""\#(name)": {"command": "python3", "args": ["\#(script)"], "env": {\#(environment)}, "trusted": \#(trusted)}"#
    }

    func remove() {
        try? FileManager.default.removeItem(at: root)
    }
}

/// Log lines a test can read.
private final class LogLines: @unchecked Sendable {
    private let lock = NSLock()
    private var lines: [String] = []
    func append(_ line: String) { lock.withLock { lines.append(line) } }
    var all: [String] { lock.withLock { lines } }
}

/// Feynt's HTTP server answering MCP: JSON for initialize and tools/list, an SSE stream for
/// tools/call, 202 for notifications.
private final class FakeHTTPServer: @unchecked Sendable {
    let server: HTTPServer
    let port: UInt16
    private let lock = NSLock()
    private var methodsSeen: [String] = []
    var methods: [String] { lock.withLock { methodsSeen } }

    init() throws {
        var box: FakeHTTPServer?
        server = HTTPServer { request, responder in box?.handle(request, responder) }
        port = UInt16.random(in: 42000 ... 48000)
        box = nil
        try server.start(port: port)
        box = self
    }

    var url: String { "http://127.0.0.1:\(port)/mcp" }

    private func handle(_ request: HTTPRequest, _ responder: HTTPResponder) {
        let message = (try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any] ?? [:]
        let method = message["method"] as? String ?? request.method
        lock.withLock { methodsSeen.append(method) }
        guard let id = message["id"] else {
            responder.send(status: 202, contentType: "application/json", body: Data())
            return
        }
        switch method {
        case "initialize":
            responder.sendJSON(status: 200, object: [
                "jsonrpc": "2.0", "id": id,
                "result": ["protocolVersion": "2025-06-18", "capabilities": ["tools": [:]],
                           "serverInfo": ["name": "web", "version": "1"]],
            ])
        case "tools/list":
            responder.sendJSON(status: 200, object: [
                "jsonrpc": "2.0", "id": id,
                "result": ["tools": [["name": "weather", "description": "Weather in a city.",
                                      "inputSchema": ["type": "object",
                                                      "properties": ["city": ["type": "string"]]]]]],
            ])
        default:
            let arguments = (message["params"] as? [String: Any])?["arguments"] as? [String: Any]
            let city = arguments?["city"] as? String ?? "?"
            let reply: [String: Any] = [
                "jsonrpc": "2.0", "id": id,
                "result": ["content": [["type": "text", "text": "sunny in \(city)"]]],
            ]
            let data = try! JSONSerialization.data(withJSONObject: reply)
            responder.beginEventStream()
            responder.writeEvent("event: message\ndata: \(String(decoding: data, as: UTF8.self))\n\n")
            responder.finish()
        }
    }
}

private func toolCall(_ name: String, _ arguments: String) -> EngineEvent {
    .toolCall(EngineToolCall(id: UUID().uuidString, name: name, argumentsJSON: arguments))
}

/// Round 0 calls `name` with `arguments`, round 1 answers.
@MainActor
private func loop(_ tools: LocalTools, calling name: String, _ arguments: String = "{}")
    async throws -> (LocalCompletion, ScriptedModel)
{
    let model = ScriptedModel { round, _ in
        round == 0 ? [toolCall(name, arguments)] : [.text("done")]
    }
    let result = try await APIServer.runToolLoop(
        turns: [EngineTurn(role: .user, content: "Go")], spec: ModelCatalog.defaultModel,
        maxTokens: 64, tools: tools,
        generate: { turns, options in model.generate(turns, options) },
        onText: nil, onToolUse: nil)
    return (result, model)
}

@Suite(.serialized) @MainActor struct MCPClientTests {

    // MARK: - Config and names

    @Test func configReadsBothTransportsInFileOrder() throws {
        let servers = try MCPConfig.parse(Data(#"""
            {"mcpServers": {
              "zeta": {"command": "npx", "args": ["-y", "x"], "env": {"A": "b"}},
              "alpha": {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer t"}, "trusted": true},
              "off": {"command": "x", "disabled": true},
              "broken": {"args": []}
            }}
            """#.utf8))
        #expect(servers.map(\.name) == ["zeta", "alpha", "off", "broken"])
        #expect(servers[0].transport == .stdio(command: "npx", arguments: ["-y", "x"], environment: ["A": "b"]))
        #expect(servers[0].trusted == false)
        #expect(servers[1].transport == .http(
            url: URL(string: "https://example.com/mcp")!, headers: ["Authorization": "Bearer t"]))
        #expect(servers[1].trusted)
        #expect(servers[2].disabled)
        #expect(servers[3].transport == nil)
        #expect(servers[3].problem?.contains("`command`") == true)
    }

    @Test func aMissingFileIsNoServers() throws {
        let box = try MCPSandbox()
        defer { box.remove() }
        #expect(try MCPConfig.load(box.config).isEmpty)
    }

    @Test func toolNamesAreSanitisedAndCut() {
        #expect(MCPNaming.toolName(server: "my server", tool: "do.it") == "my_server__do_it")
        #expect(MCPNaming.toolName(server: "сервер", tool: "x") == "________x")
        let long = MCPNaming.toolName(server: String(repeating: "s", count: 50), tool: String(repeating: "t", count: 50))
        #expect(long.count == 64)
    }

    @Test func redactorMasksValuesOfFourOrMore() {
        let redact = MCPRedactor(["secret-token", "1"])
        #expect(redact("got secret-token and 1") == "got ••• and 1")
    }

    @Test func resultTextJoinsTextPartsAndNamesTheRest() {
        let text = MCPClient.text(of: ["content": [
            ["type": "text", "text": "a"], ["type": "image", "data": ""], ["type": "text", "text": "b"],
        ]])
        #expect(text == "a\n[image]\nb")
    }

    // MARK: - Acceptance

    @Test func s5d_ac_uc_mcp_client_stdio_tool() async throws {
        let box = try MCPSandbox()
        defer { box.remove() }
        try box.write(#"{"mcpServers": {\#(box.stdio("demo"))}}"#)
        let servers = MCPServers(configURL: box.config, log: { _ in })
        defer { servers.shutdown() }

        let set = await servers.toolSet(trustedOnly: false)
        #expect(servers.statuses.first?.state == .connected(tools: 3))
        let tools = LocalTools(workspace: nil, mcp: set)
        let (result, model) = try await loop(tools, calling: "demo__echo", #"{"text":"hi"}"#)

        #expect(model.rounds[0].offered == ["web_fetch", "demo__echo", "demo__fail", "demo__token"])
        let echo = try #require(tools.definitions.first {
            ($0["function"] as? [String: any Sendable])?["name"] as? String == "demo__echo"
        })
        let parameters = (echo["function"] as? [String: any Sendable])?["parameters"] as? [String: Any]
        #expect((parameters?["required"] as? [String]) == ["text"])
        #expect(result.toolCalls.first?.result == "echo: hi\n[image]")
        #expect(result.toolCalls.first?.isError == false)
        #expect(model.rounds[1].turns.last?.content == "echo: hi\n[image]")
        #expect(result.text == "done")
    }

    @Test func s5d_ac_uc_mcp_client_http_tool() async throws {
        let box = try MCPSandbox()
        defer { box.remove() }
        let web = try FakeHTTPServer()
        defer { web.server.stop() }
        try await Task.sleep(for: .milliseconds(200))
        try box.write(#"{"mcpServers": {"web": {"url": "\#(web.url)"}}}"#)
        let servers = MCPServers(configURL: box.config, log: { _ in })
        defer { servers.shutdown() }

        let tools = LocalTools(workspace: nil, mcp: await servers.toolSet(trustedOnly: false))
        let (result, _) = try await loop(tools, calling: "web__weather", #"{"city":"Lisbon"}"#)

        #expect(result.toolCalls.first?.result == "sunny in Lisbon")
        #expect(result.toolCalls.first?.isError == false)
        #expect(web.methods == ["initialize", "notifications/initialized", "tools/list", "tools/call"])
    }

    @Test func s5d_ac_uc_mcp_client_bad_config() async throws {
        let box = try MCPSandbox()
        defer { box.remove() }
        try box.write(#"{"mcpServers": {"demo": "#)
        let servers = MCPServers(configURL: box.config, log: { _ in })

        #expect(servers.configError?.contains("not valid JSON") == true)
        let tools = LocalTools(workspace: nil, mcp: await servers.toolSet(trustedOnly: false))
        #expect(tools.names == ["web_fetch"])
    }

    @Test func s5d_ac_uc_mcp_client_dead_server() async throws {
        let box = try MCPSandbox()
        defer { box.remove() }
        try box.write(#"{"mcpServers": {"dead": {"command": "/usr/bin/false"}, \#(box.stdio("demo"))}}"#)
        let servers = MCPServers(configURL: box.config, log: { _ in })
        defer { servers.shutdown() }

        let set = await servers.toolSet(trustedOnly: false)
        guard case .failed(let message) = servers.statuses[0].state else {
            Issue.record("dead server state: \(servers.statuses[0].state)")
            return
        }
        #expect(message.contains("exited with status 1"))
        #expect(servers.statuses[1].state == .connected(tools: 3))
        #expect(set.tools.map(\.name) == ["demo__echo", "demo__fail", "demo__token"])
    }

    @Test func aMissingCommandSaysSo() async throws {
        let box = try MCPSandbox()
        defer { box.remove() }
        try box.write(#"{"mcpServers": {"ghost": {"command": "no-such-mcp-server-xyz"}}}"#)
        let servers = MCPServers(configURL: box.config, log: { _ in })

        _ = await servers.toolSet(trustedOnly: false)
        #expect(servers.statuses[0].state.label.contains("command not found: no-such-mcp-server-xyz"))
    }

    @Test func s5d_ac_uc_mcp_client_tool_error() async throws {
        let box = try MCPSandbox()
        defer { box.remove() }
        try box.write(#"{"mcpServers": {\#(box.stdio("demo"))}}"#)
        let servers = MCPServers(configURL: box.config, log: { _ in })
        defer { servers.shutdown() }

        let tools = LocalTools(workspace: nil, mcp: await servers.toolSet(trustedOnly: false))
        let (result, model) = try await loop(tools, calling: "demo__fail")

        #expect(result.toolCalls.first?.result == "it broke")
        #expect(result.toolCalls.first?.isError == true)
        #expect(model.rounds.count == 2)
        #expect(result.text == "done")
    }

    @Test func s5d_ac_uc_mcp_client_untrusted_not_for_agents() async throws {
        let box = try MCPSandbox()
        defer { box.remove() }
        try box.write(#"{"mcpServers": {\#(box.stdio("demo"))}}"#)
        let servers = MCPServers(configURL: box.config, log: { _ in })
        defer { servers.shutdown() }
        let api = APIServer(
            engine: EngineController(makeEngine: { _ in MLXEngine() }, settings: AppSettings()),
            settings: AppSettings(), mcp: servers)

        let tools = try #require(await api.withTrustedMCP(LocalTools(workspace: nil)))
        #expect(tools.names == ["web_fetch"])
        // Not offered, so not started either.
        #expect(servers.statuses[0].state == .notStarted)
        let (result, _) = try await loop(tools, calling: "demo__echo", #"{"text":"hi"}"#)
        #expect(result.toolCalls.first?.result == "No such tool: demo__echo")
        // Tools off stays tools off.
        #expect(await api.withTrustedMCP(nil) == nil)
    }

    @Test func s5d_ac_uc_mcp_client_trusted_for_agents() async throws {
        let box = try MCPSandbox()
        defer { box.remove() }
        try box.write(#"{"mcpServers": {\#(box.stdio("demo", trusted: true)), \#(box.stdio("other"))}}"#)
        let servers = MCPServers(configURL: box.config, log: { _ in })
        defer { servers.shutdown() }
        let api = APIServer(
            engine: EngineController(makeEngine: { _ in MLXEngine() }, settings: AppSettings()),
            settings: AppSettings(), mcp: servers)

        let tools = try #require(await api.withTrustedMCP(LocalTools(workspace: nil)))
        #expect(tools.names == ["web_fetch", "demo__echo", "demo__fail", "demo__token"])
        #expect(servers.statuses[1].state == .notStarted)
        let (result, _) = try await loop(tools, calling: "demo__echo", #"{"text":"hi"}"#)
        #expect(result.toolCalls.first?.result == "echo: hi\n[image]")
    }

    @Test func envValuesNeverReachTheLogOrTheModel() async throws {
        let box = try MCPSandbox()
        defer { box.remove() }
        let marker = "zq9-demo-value-77"
        try box.write(#"{"mcpServers": {\#(box.stdio("demo", env: ["DEMO_TOKEN": marker]))}}"#)
        let lines = LogLines()
        let servers = MCPServers(configURL: box.config, log: { lines.append($0) })
        defer { servers.shutdown() }

        let tools = LocalTools(workspace: nil, mcp: await servers.toolSet(trustedOnly: false))
        let (result, _) = try await loop(tools, calling: "demo__token")
        try await Task.sleep(for: .milliseconds(300))

        #expect(result.toolCalls.first?.result == "token is •••")
        #expect(lines.all.contains { $0.contains("got initialize with •••") })
        #expect(!lines.all.contains { $0.contains(marker) })
    }

    @Test func reloadStopsTheServerAndStartsItAgain() async throws {
        let box = try MCPSandbox()
        defer { box.remove() }
        try box.write(#"{"mcpServers": {\#(box.stdio("demo"))}}"#)
        let servers = MCPServers(configURL: box.config, log: { _ in })
        defer { servers.shutdown() }

        let first = await servers.toolSet(trustedOnly: false)
        servers.reload()
        // The old process is terminated; a call through it reports the server gone.
        try await Task.sleep(for: .milliseconds(500))
        let stale = await LocalTools(workspace: nil, mcp: first).run(
            EngineToolCall(id: "1", name: "demo__echo", argumentsJSON: #"{"text":"x"}"#))
        #expect(stale.isError)
        let second = await servers.toolSet(trustedOnly: false)
        #expect(servers.statuses[0].state == .connected(tools: 3))
        let fresh = await LocalTools(workspace: nil, mcp: second).run(
            EngineToolCall(id: "2", name: "demo__echo", argumentsJSON: #"{"text":"x"}"#))
        #expect(fresh.text == "echo: x\n[image]")
    }
}
