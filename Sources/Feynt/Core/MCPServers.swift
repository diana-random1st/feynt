import AppKit
import Foundation

/// The MCP servers listed in `mcp.json`: their state for Settings, and the tools a request
/// may offer.
///
/// Servers start lazily, at the first request that offers their tools, so a menu bar app
/// nobody uses starts no node or python processes. The chat offers every connected server;
/// the agents Feynt answers over MCP and A2A get trusted servers only, because nobody on
/// this side approves their calls.
@MainActor
final class MCPServers: ObservableObject {
    enum State: Equatable {
        case notStarted
        case connecting
        case connected(tools: Int)
        case disabled
        case failed(String)

        var label: String {
            switch self {
            case .notStarted: return "not started"
            case .connecting: return "connecting…"
            case .connected(let count): return count == 1 ? "1 tool" : "\(count) tools"
            case .disabled: return "disabled"
            case .failed(let message): return message
            }
        }
    }

    struct Status: Identifiable, Equatable {
        let name: String
        let kind: String
        let trusted: Bool
        var state: State
        var id: String { name }
    }

    static let connectTimeout = 20

    @Published private(set) var statuses: [Status] = []
    /// Why mcp.json could not be used; the requests then offer the built-in tools only.
    @Published private(set) var configError: String?
    let configURL: URL
    /// Where log lines go: Feynt's log, or a test's list.
    private let log: @Sendable (String) -> Void

    private var configs: [MCPServerConfig] = []
    private var clients: [String: MCPClient] = [:]
    private var tools: [String: [MCPToolInfo]] = [:]
    private var connecting: [String: Task<Void, Never>] = [:]
    /// Clients still in their handshake, so quitting or Reload can stop them too.
    private var starting: [String: MCPClient] = [:]
    private var reportedDuplicates: Set<String> = []
    /// Bumped by Reload: a handshake of the previous configuration that finishes late is
    /// stopped, not recorded.
    private var generation = 0

    init(
        configURL: URL = MCPConfig.defaultURL,
        log: @escaping @Sendable (String) -> Void = { AppLog.write($0) }
    ) {
        self.configURL = configURL
        self.log = log
        readConfig()
    }

    /// The tools of the servers this request may use, connecting the ones not started yet.
    func toolSet(trustedOnly: Bool) async -> MCPToolSet {
        let wanted = configs.filter { $0.transport != nil && !$0.disabled && (!trustedOnly || $0.trusted) }
        await connect(wanted.map(\.name))
        var set = MCPToolSet()
        var seen = Set<String>()
        for config in wanted {
            guard let client = clients[config.name], let list = tools[config.name] else { continue }
            for tool in list {
                let name = MCPNaming.toolName(server: config.name, tool: tool.name)
                guard seen.insert(name).inserted else {
                    if reportedDuplicates.insert(name).inserted {
                        log("mcp \(config.name): tool \(tool.name) dropped, \(name) is already taken")
                    }
                    continue
                }
                set.tools.append(MCPToolSet.Tool(
                    name: name, remoteName: tool.name, client: client,
                    definition: [
                        "type": "function",
                        "function": [
                            "name": name, "description": tool.description,
                            "parameters": tool.inputSchema,
                        ] as [String: any Sendable],
                    ]))
            }
        }
        return set
    }

    /// Reads mcp.json again, stops every server and connects the enabled ones.
    func reload() {
        stopAll()
        readConfig()
        let names = configs.filter { $0.transport != nil && !$0.disabled }.map(\.name)
        Task { await connect(names) }
    }

    /// Opens mcp.json in the default editor, creating it first if there is none.
    func openConfig() {
        let fileManager = FileManager.default
        if !fileManager.fileExists(atPath: configURL.path) {
            try? fileManager.createDirectory(
                at: configURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? Data(MCPConfig.emptyFile.utf8).write(to: configURL)
        }
        NSWorkspace.shared.open(configURL)
    }

    /// Stops every server now: stdio processes are terminated, HTTP sessions deleted.
    /// Blocks for at most about a second a server, so quitting can call it.
    func shutdown() {
        let all = Array(clients.values) + Array(starting.values)
        clients = [:]
        starting = [:]
        for client in all { client.shutdown() }
    }

    private func stopAll() {
        generation += 1
        let all = Array(clients.values) + Array(starting.values)
        clients = [:]
        tools = [:]
        starting = [:]
        for task in connecting.values { task.cancel() }
        connecting = [:]
        reportedDuplicates = []
        // A DELETE may take its second; the settings window should not wait for it.
        Task.detached { for client in all { client.shutdown() } }
    }

    private func readConfig() {
        do {
            configs = try MCPConfig.load(configURL)
            configError = nil
        } catch {
            configs = []
            configError = error.localizedDescription
            log("mcp: \(error.localizedDescription)")
        }
        statuses = configs.map { config in
            let state: State =
                config.disabled ? .disabled : config.problem.map { .failed($0) } ?? .notStarted
            return Status(name: config.name, kind: config.kind, trusted: config.trusted, state: state)
        }
    }

    private func connect(_ names: [String]) async {
        var waits: [Task<Void, Never>] = []
        for name in names {
            if let task = connecting[name] {
                waits.append(task)
                continue
            }
            guard state(of: name) == .notStarted, let config = configs.first(where: { $0.name == name })
            else { continue }
            setState(name, .connecting)
            let generation = self.generation
            let task = Task { await self.start(config, generation: generation) }
            connecting[name] = task
            waits.append(task)
        }
        for task in waits { await task.value }
    }

    private func start(_ config: MCPServerConfig, generation: Int) async {
        let redact = MCPRedactor(config.secrets)
        let name = config.name
        let sink = self.log
        let log: @Sendable (String) -> Void = { sink("mcp \(name): " + redact($0)) }
        var client: MCPClient?
        do {
            let transport: any MCPTransport
            switch config.transport {
            case .stdio(let command, let arguments, let environment):
                log("starting \(command)")
                transport = try MCPStdioTransport(
                    command: command, arguments: arguments, environment: environment, log: log)
            case .http(let url, let headers):
                log("connecting to \(url.host ?? "")\(url.path)")
                transport = MCPHTTPTransport(url: url, headers: headers)
            case nil:
                throw MCPError.invalid(config.problem ?? "invalid entry")
            }
            let started = MCPClient(name: name, transport: transport, redact: redact, log: log)
            client = started
            starting[name] = started
            let version =
                Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "dev"
            let list = try await started.connect(
                timeout: Self.connectTimeout, version: version,
                onClose: { [weak self] reason in
                    Task { @MainActor in self?.lost(name, reason, generation: generation) }
                })
            guard generation == self.generation else {
                started.shutdown()
                return
            }
            starting[name] = nil
            connecting[name] = nil
            clients[name] = started
            tools[name] = list
            setState(name, .connected(tools: list.count))
            log("connected, \(list.count) tools")
        } catch {
            client?.shutdown()
            guard generation == self.generation else { return }
            starting[name] = nil
            connecting[name] = nil
            let message = error is CancellationError ? "stopped" : redact(error.localizedDescription)
            setState(name, .failed(message))
            log("failed: \(message)")
        }
    }

    private func lost(_ name: String, _ reason: String, generation: Int) {
        guard generation == self.generation, clients[name] != nil || starting[name] != nil else { return }
        clients[name] = nil
        tools[name] = nil
        setState(name, .failed("the server is gone (\(reason))"))
        log("mcp \(name): gone (\(reason))")
    }

    private func state(of name: String) -> State? {
        statuses.first { $0.name == name }?.state
    }

    private func setState(_ name: String, _ state: State) {
        guard let index = statuses.firstIndex(where: { $0.name == name }) else { return }
        statuses[index].state = state
    }
}

/// The MCP tools one request offers, already named for the model.
struct MCPToolSet: Sendable {
    struct Tool: Sendable {
        let name: String
        let remoteName: String
        let client: MCPClient
        let definition: [String: any Sendable]
    }

    var tools: [Tool] = []

    var definitions: [[String: any Sendable]] { tools.map(\.definition) }

    func tool(named name: String) -> Tool? {
        tools.first { $0.name == name }
    }
}
