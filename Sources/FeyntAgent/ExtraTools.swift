import Foundation

// @s5d:component comp.agent-harness

/// A tool beyond the six built in: the web, skills, MCP servers, the computer.
public protocol AgentExtraTool: Sendable {
    var name: String { get }
    /// In the OpenAI shape, like `AgentTools.definitions`.
    var definition: [String: Any] { get }
    /// What the user is asked before the call runs; nil when it runs without asking.
    func approval(_ arguments: [String: Any]) -> String?
    func run(_ arguments: [String: Any]) async throws -> ToolOutcome
}

extension AgentExtraTool {
    public func approval(_ arguments: [String: Any]) -> String? { nil }
}

enum ToolDefinition {
    static func function(_ name: String, _ description: String, _ properties: [String: Any], required: [String])
        -> [String: Any]
    {
        [
            "type": "function",
            "function": [
                "name": name, "description": description,
                "parameters": ["type": "object", "properties": properties, "required": required],
            ] as [String: Any],
        ]
    }

    static func string(_ description: String) -> [String: Any] { ["type": "string", "description": description] }
}

/// `web_fetch`: a public page as text. Runs in this process, outside the sandbox, so it
/// keeps to what the sandbox allows commands: nothing when the network is closed, and
/// never an address on this machine or its network (`WebFetch` checks every redirect).
public struct WebFetchTool: AgentExtraTool {
    let networkOpen: @Sendable () -> Bool
    public init(networkOpen: @escaping @Sendable () -> Bool) { self.networkOpen = networkOpen }

    public var name: String { "web_fetch" }
    public var definition: [String: Any] {
        ToolDefinition.function(
            name, "Fetch a public web page and return its text.", ["url": ToolDefinition.string("http or https URL")],
            required: ["url"])
    }

    public func run(_ arguments: [String: Any]) async throws -> ToolOutcome {
        guard networkOpen() else { return ToolOutcome(text: AgentTools.noNetworkNote, isError: true, note: "no network") }
        let text = try await WebFetch.fetch(arguments["url"] as? String ?? "")
        return ToolOutcome(text: AgentTools.clipped(text), isError: false, note: "\(text.count) characters")
    }
}

/// `web_search`: titles, links and snippets for a query, from the search API the user set up.
public struct WebSearchTool: AgentExtraTool {
    let search: WebSearch
    let networkOpen: @Sendable () -> Bool
    init(search: WebSearch, networkOpen: @escaping @Sendable () -> Bool) {
        self.search = search
        self.networkOpen = networkOpen
    }

    /// Nil when no search API is configured in the environment.
    public static func configured(networkOpen: @escaping @Sendable () -> Bool) -> WebSearchTool? {
        WebSearch.configured().map { WebSearchTool(search: $0, networkOpen: networkOpen) }
    }

    public var name: String { "web_search" }
    public var definition: [String: Any] {
        ToolDefinition.function(
            name, "Search the web. Returns titles, links and snippets; read a page with web_fetch.",
            ["query": ToolDefinition.string("What to search for")], required: ["query"])
    }

    public func run(_ arguments: [String: Any]) async throws -> ToolOutcome {
        guard networkOpen() else { return ToolOutcome(text: AgentTools.noNetworkNote, isError: true, note: "no network") }
        let results = try await search.search(arguments["query"] as? String ?? "")
        return ToolOutcome(text: WebSearch.format(results), isError: false, note: "\(results.count) results")
    }
}

/// `skill`: the body of a SKILL.md, by the name the prompt lists.
public struct SkillTool: AgentExtraTool {
    public let skills: [Skill]
    public init(skills: [Skill]) { self.skills = skills }

    public var name: String { "skill" }
    public var definition: [String: Any] {
        ToolDefinition.function(
            name, "Load the instructions of a skill listed in the system prompt, before doing the task it covers.",
            ["name": ToolDefinition.string("The skill's name")], required: ["name"])
    }

    public func run(_ arguments: [String: Any]) async throws -> ToolOutcome {
        let wanted = (arguments["name"] as? String ?? "").trimmingCharacters(in: .whitespaces)
        guard let skill = skills.first(where: { $0.name == wanted }) else {
            throw AgentTools.Failure(
                message: "there is no skill named \(wanted); the skills are " + skills.map(\.name).joined(separator: ", "))
        }
        let folder = skill.file.deletingLastPathComponent().path
        let body = try skill.body()
        return ToolOutcome(
            text: AgentTools.clipped("Skill \(skill.name) (its files are in \(folder)):\n\n" + body), isError: false,
            note: skill.name)
    }
}

/// `computer`: a task on the user's screen, done by Feynt.app on the loaded model. The app
/// holds the Accessibility grant and asks the user on screen before a risky step; here the
/// task itself is approved like a command.
public struct ComputerTool: AgentExtraTool {
    let client: AgentClient
    public init(client: AgentClient) { self.client = client }

    public var name: String { "computer" }
    public var definition: [String: Any] {
        ToolDefinition.function(
            name,
            "Do a task in the Mac's apps, in plain words (\"open Calculator and compute 48*76\", \"type this "
                + "sentence into a new TextEdit document\"). Feynt reads the screen, clicks and types until the task "
                + "is done and says what it found. For apps, not for files or the shell.",
            ["task": ToolDefinition.string("What to do, in plain words")], required: ["task"])
    }

    public func approval(_ arguments: [String: Any]) -> String? {
        "use the computer: \(AgentText.visible(arguments["task"] as? String ?? ""))"
    }

    public func run(_ arguments: [String: Any]) async throws -> ToolOutcome {
        let task = (arguments["task"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !task.isEmpty else { throw AgentTools.Failure(message: "the task is empty") }
        let result = try await client.runComputer(task)
        return ToolOutcome(
            text: AgentTools.clipped(result.text), isError: !result.ok,
            note: "\(result.ok ? "done" : "failed") in \(result.requests) requests")
    }
}

/// One tool of a connected MCP server, named `<server>__<tool>` for the model.
public struct MCPExtraTool: AgentExtraTool {
    public let name: String
    let remoteName: String
    let server: String
    let description: String
    let schema: [String: any Sendable]
    let client: MCPClient
    /// The user marked the server as trusted in Feynt's settings: its calls run without asking.
    let trusted: Bool

    public var definition: [String: Any] {
        [
            "type": "function",
            "function": ["name": name, "description": description, "parameters": schema] as [String: Any],
        ]
    }

    public func approval(_ arguments: [String: Any]) -> String? {
        guard !trusted else { return nil }
        let shown = (try? JSONSerialization.data(withJSONObject: arguments, options: [.sortedKeys]))
            .map { String(decoding: $0, as: UTF8.self) } ?? "{}"
        return "call \(server) \(remoteName) \(AgentText.visible(String(shown.prefix(2000))))"
    }

    public func run(_ arguments: [String: Any]) async throws -> ToolOutcome {
        let json = (try? JSONSerialization.data(withJSONObject: arguments))
            .map { String(decoding: $0, as: UTF8.self) } ?? "{}"
        let result = try await client.call(tool: remoteName, argumentsJSON: json)
        return ToolOutcome(
            text: AgentTools.clipped(result.text), isError: result.isError, note: result.isError ? "error" : server)
    }
}

/// The MCP servers of Feynt's mcp.json, started for one `feynt` session.
public final class MCPConnections: @unchecked Sendable {
    public struct Report: Sendable {
        public let server: String
        /// What the terminal shows: the tool count or why the server is missing.
        public let line: String
    }

    public private(set) var tools: [MCPExtraTool] = []
    private var clients: [MCPClient] = []
    static let connectTimeout = 20

    public init() {}

    /// Connects every enabled server at once and waits for all of them.
    public func connect(configURL: URL? = nil, version: String) async -> [Report] {
        let url = configURL ?? MCPConfig.defaultURL
        guard FileManager.default.fileExists(atPath: url.path) else {
            // No mcp.json is the usual case; a file the user named and that is not there is a mistake.
            return configURL == nil ? [] : [Report(server: url.lastPathComponent, line: "no such file")]
        }
        let configs: [MCPServerConfig]
        do {
            configs = try MCPConfig.load(url)
        } catch {
            return [Report(server: "mcp.json", line: error.localizedDescription)]
        }
        let wanted = configs.filter { !$0.disabled }
        let store = KeychainCredentialStore()
        let outcomes = await withTaskGroup(of: (MCPServerConfig, Result<(MCPClient, [MCPToolInfo]), Error>).self) {
            group in
            for config in wanted {
                group.addTask {
                    do {
                        let client = try MCPClient.make(config, credentials: store, log: { _ in }, onSignInLost: {})
                        do {
                            let list = try await client.connect(
                                timeout: Self.connectTimeout, version: version, onClose: { _ in })
                            return (config, .success((client, list)))
                        } catch {
                            client.shutdown()
                            throw error
                        }
                    } catch {
                        return (config, .failure(error))
                    }
                }
            }
            var collected: [(MCPServerConfig, Result<(MCPClient, [MCPToolInfo]), Error>)] = []
            for await outcome in group { collected.append(outcome) }
            return collected
        }
        var reports: [Report] = []
        for (config, outcome) in outcomes.sorted(by: { $0.0.name < $1.0.name }) {
            switch outcome {
            case .success(let (client, list)):
                clients.append(client)
                tools += list.map {
                    MCPExtraTool(
                        name: MCPNaming.toolName(server: config.name, tool: $0.name), remoteName: $0.name,
                        server: config.name, description: $0.description, schema: $0.inputSchema, client: client,
                        trusted: config.trusted)
                }
                reports.append(Report(server: config.name, line: "\(list.count) tools"))
            case .failure(MCPError.unauthorized):
                reports.append(Report(server: config.name, line: "needs sign-in: use Sign in in Feynt's settings"))
            case .failure(let error):
                reports.append(Report(server: config.name, line: error.localizedDescription))
            }
        }
        return reports
    }

    public func shutdown() {
        for client in clients { client.shutdown() }
    }
}
