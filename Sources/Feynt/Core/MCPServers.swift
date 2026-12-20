import AppKit
import Foundation
import FeyntAgent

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
        /// The server answered 401; the text, when there is one, says why the last sign-in
        /// did not complete.
        case needsSignIn(String?)
        case signingIn

        var label: String {
            switch self {
            case .notStarted: return "not started"
            case .connecting: return "connecting…"
            case .connected(let count): return count == 1 ? "1 tool" : "\(count) tools"
            case .disabled: return "disabled"
            case .failed(let message): return message
            case .needsSignIn(nil): return "needs sign-in"
            case .needsSignIn(let reason?): return "needs sign-in: \(reason)"
            case .signingIn: return "signing in… finish in the browser"
            }
        }
    }

    struct Status: Identifiable, Equatable {
        let name: String
        let kind: String
        let trusted: Bool
        var state: State
        /// A sign-in is stored in the Keychain for this server.
        var signedIn = false
        var id: String { name }
    }

    static let connectTimeout = 20

    @Published private(set) var statuses: [Status] = []
    /// Why mcp.json could not be used; the requests then offer the built-in tools only.
    @Published private(set) var configError: String?
    let configURL: URL
    /// Where log lines go: Feynt's log, or a test's list.
    private let log: @Sendable (String) -> Void
    /// Where sign-ins are kept: the Keychain, or a test's dictionary.
    private let credentials: any MCPCredentialStore
    /// How a sign-in reaches the user: the default browser, or a test's client.
    private let openBrowser: @Sendable (URL) -> Void
    /// The WWW-Authenticate challenge of each server that needs a sign-in. Discovery waits
    /// for the Sign in click: a request only records the challenge.
    private var challenges: [String: String] = [:]
    /// The sign-in in progress for each server; Sign out withdraws it.
    private var signIns: [String: UUID] = [:]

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
        log: @escaping @Sendable (String) -> Void = { AppLog.write($0) },
        credentials: any MCPCredentialStore = KeychainCredentialStore(),
        openBrowser: @escaping @Sendable (URL) -> Void = { url in
            DispatchQueue.main.async { NSWorkspace.shared.open(url) }
        }
    ) {
        self.configURL = configURL
        self.log = log
        self.credentials = credentials
        self.openBrowser = openBrowser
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

    /// Whether mcp.json lists a server at `url`.
    func hasServer(url: URL) -> Bool {
        configs.contains {
            if case .http(let listed, _) = $0.transport { return listed == url }
            return false
        }
    }

    /// Adds a catalog entry at the end of mcp.json's servers and reloads. Returns the name
    /// it got. A file that is not valid JSON is left alone and the parse error thrown.
    /// `connect: false` only reads the file again, for tests that must not reach the vendor.
    @discardableResult
    func add(_ entry: MCPCatalogEntry, connect: Bool = true) throws -> String {
        let fileManager = FileManager.default
        let existing = fileManager.fileExists(atPath: configURL.path) ? try Data(contentsOf: configURL) : nil
        let result = try MCPConfig.adding(
            entry.suggestedName, url: entry.serverURL, headers: entry.requiredHeaders, to: existing)
        try fileManager.createDirectory(
            at: configURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try result.data.write(to: configURL, options: .atomic)
        log("mcp: added \(result.name) (\(entry.registryName)) from the MCP Registry")
        if connect {
            reload()
        } else {
            stopAll()
            readConfig()
        }
        return result.name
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
        challenges = [:]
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
            var status = Status(name: config.name, kind: config.kind, trusted: config.trusted, state: state)
            if case .http(let url, let headers) = config.transport, !Self.hasAuthorization(headers) {
                status.signedIn = credentials.load(MCPAuth.account(url)) != nil
            }
            return status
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
                let auth = MCPTokenProvider(
                    server: MCPAuth.account(url), store: credentials,
                    onLost: { [weak self] in
                        Task { @MainActor in self?.signInLost(name, generation: generation) }
                    })
                transport = MCPHTTPTransport(url: url, headers: headers, auth: auth)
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
            // Reloaded, or withdrawn by Sign out while the handshake ran: not this server's now.
            guard generation == self.generation, starting[name] === started else {
                started.shutdown()
                return
            }
            starting[name] = nil
            connecting[name] = nil
            clients[name] = started
            tools[name] = list
            setState(name, .connected(tools: list.count))
            log("connected, \(list.count) tools")
        } catch MCPError.unauthorized(let challenge) {
            client?.shutdown()
            guard generation == self.generation, starting[name] === client,
                case .http(_, let headers) = config.transport
            else { return }
            // A request never opens a browser, nor looks for the authorization server - the
            // metadata may point anywhere, and a request should not wait on it. Sign in does both.
            let outcome: State
            if Self.hasAuthorization(headers) {
                outcome = .failed("HTTP 401: the server rejected the Authorization header in mcp.json")
            } else {
                challenges[name] = challenge
                outcome = .needsSignIn(nil)
            }
            starting[name] = nil
            connecting[name] = nil
            setState(name, outcome)
            log(outcome.label)
        } catch {
            client?.shutdown()
            guard generation == self.generation, starting[name] === client else { return }
            starting[name] = nil
            connecting[name] = nil
            let message = error is CancellationError ? "stopped" : redact(error.localizedDescription)
            setState(name, .failed(message))
            log("failed: \(message)")
        }
    }

    /// Signs in to `name` in the browser, then connects it. Only Settings calls this. A
    /// server with an Authorization header in mcp.json uses that header, so it has no sign-in.
    func signIn(_ name: String) async {
        guard let config = configs.first(where: { $0.name == name }), case .http(let url, let headers) = config.transport,
            !Self.hasAuthorization(headers)
        else { return }
        if state(of: name) == .signingIn { return }
        setState(name, .signingIn)
        let generation = self.generation
        let ticket = UUID()
        signIns[name] = ticket
        let redact = MCPRedactor(config.secrets)
        do {
            let metadata = try await MCPAuth.discover(server: url, challenge: challenges[name])
            let record = try await MCPAuth.signIn(metadata: metadata, openBrowser: openBrowser)
            // Reloaded, signed out, or signed in again in another tab while this browser was
            // open: the user's last word stands, and this record is not kept.
            guard generation == self.generation, signIns[name] == ticket else { return }
            try credentials.save(record, for: MCPAuth.account(url))
            signIns[name] = nil
            setSignedIn(name, true)
            setState(name, .notStarted)
            log("mcp \(name): signed in")
            await connect([name])
        } catch {
            guard generation == self.generation, signIns[name] == ticket else { return }
            signIns[name] = nil
            let reason = redact(error.localizedDescription)
            setState(name, .needsSignIn(reason))
            log("mcp \(name): sign-in did not complete: \(reason)")
        }
    }

    /// Removes the server's sign-in and stops it.
    func signOut(_ name: String) {
        guard let config = configs.first(where: { $0.name == name }), case .http(let url, _) = config.transport
        else { return }
        signIns[name] = nil
        credentials.delete(MCPAuth.account(url))
        // A handshake still running would finish with the token it already has.
        connecting.removeValue(forKey: name)?.cancel()
        let stopped = [clients.removeValue(forKey: name), starting.removeValue(forKey: name)].compactMap { $0 }
        Task.detached { for client in stopped { client.shutdown() } }
        tools[name] = nil
        setSignedIn(name, false)
        setState(name, .needsSignIn(nil))
        log("mcp \(name): signed out")
    }

    /// The token was rejected and the refresh failed: the sign-in is gone.
    private func signInLost(_ name: String, generation: Int) {
        guard generation == self.generation else { return }
        if let client = clients.removeValue(forKey: name) { Task.detached { client.shutdown() } }
        tools[name] = nil
        setSignedIn(name, false)
        setState(name, .needsSignIn("the sign-in expired"))
        log("mcp \(name): the sign-in expired")
    }

    private static func hasAuthorization(_ headers: [String: String]) -> Bool {
        headers.keys.contains { $0.lowercased() == "authorization" }
    }

    private func setSignedIn(_ name: String, _ signedIn: Bool) {
        guard let index = statuses.firstIndex(where: { $0.name == name }) else { return }
        statuses[index].signedIn = signedIn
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
