import Foundation

/// One entry of `mcp.json`, in Claude Desktop's shape: `command`/`args`/`env` for a stdio
/// server, `url`/`headers` for a Streamable HTTP one.
struct MCPServerConfig: Sendable, Equatable {
    enum Transport: Sendable, Equatable {
        case stdio(command: String, arguments: [String], environment: [String: String])
        case http(url: URL, headers: [String: String])
    }

    let name: String
    /// nil when the entry could not be read; `problem` then says why.
    let transport: Transport?
    let problem: String?
    let disabled: Bool
    /// Offered to the agents Feynt answers over MCP and A2A, whose calls nobody approves.
    let trusted: Bool

    var kind: String {
        switch transport {
        case .stdio: return "stdio"
        case .http: return "HTTP"
        case nil: return "invalid"
        }
    }

    /// The values that must never reach the log: tokens live in `env` and `headers`, and
    /// some servers take a key in the URL's query.
    var secrets: [String] {
        switch transport {
        case .stdio(_, _, let environment): return Array(environment.values)
        case .http(let url, let headers):
            let query = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems ?? []
            return Array(headers.values) + query.compactMap(\.value)
        case nil: return []
        }
    }
}

enum MCPConfig {
    static var defaultURL: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Feynt", isDirectory: true)
            .appendingPathComponent("mcp.json")
    }

    static let emptyFile = "{\n  \"mcpServers\": {}\n}\n"

    struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    /// The servers in `url`, in the order the file lists them. No file means no servers; a
    /// file that cannot be read or parsed throws, and the caller falls back to none.
    static func load(_ url: URL) throws -> [MCPServerConfig] {
        guard FileManager.default.fileExists(atPath: url.path) else { return [] }
        let data: Data
        do { data = try Data(contentsOf: url) } catch {
            throw Failure(message: "\(url.lastPathComponent) could not be read: \(error.localizedDescription)")
        }
        return try parse(data)
    }

    static func parse(_ data: Data) throws -> [MCPServerConfig] {
        let root: Any
        do { root = try JSONSerialization.jsonObject(with: data) } catch {
            throw Failure(message: "mcp.json is not valid JSON: \(Self.reason(error))")
        }
        guard let object = root as? [String: Any] else {
            throw Failure(message: "mcp.json must be an object with an `mcpServers` object")
        }
        guard let servers = object["mcpServers"] else { return [] }
        guard let entries = servers as? [String: Any] else {
            throw Failure(message: "`mcpServers` must be an object of named servers")
        }
        // JSONSerialization keeps no key order, and the order is the order tools are offered.
        let order = serverOrder(data).filter { entries[$0] != nil }
        let names = order + entries.keys.filter { !order.contains($0) }.sorted()
        return names.map { entry($0, entries[$0]!) }
    }

    private static func entry(_ name: String, _ value: Any) -> MCPServerConfig {
        func invalid(_ problem: String, disabled: Bool = false) -> MCPServerConfig {
            MCPServerConfig(
                name: name, transport: nil, problem: problem, disabled: disabled, trusted: false)
        }
        guard let object = value as? [String: Any] else { return invalid("the entry must be an object") }
        let disabled = object["disabled"] as? Bool ?? false
        let trusted = object["trusted"] as? Bool ?? false

        if let command = object["command"] as? String, !command.isEmpty {
            guard let arguments = strings(object["args"]) else {
                return invalid("`args` must be an array of strings", disabled: disabled)
            }
            guard let environment = stringMap(object["env"]) else {
                return invalid("`env` must map names to strings", disabled: disabled)
            }
            return MCPServerConfig(
                name: name,
                transport: .stdio(command: command, arguments: arguments, environment: environment),
                problem: nil, disabled: disabled, trusted: trusted)
        }
        if let text = object["url"] as? String {
            if (object["type"] as? String)?.lowercased() == "sse" {
                return invalid(
                    "the old SSE transport is not supported; give the server's Streamable HTTP URL",
                    disabled: disabled)
            }
            guard let url = URL(string: text), ["http", "https"].contains(url.scheme?.lowercased() ?? ""),
                url.host != nil
            else { return invalid("`url` must be an http or https URL", disabled: disabled) }
            guard let headers = stringMap(object["headers"]) else {
                return invalid("`headers` must map names to strings", disabled: disabled)
            }
            return MCPServerConfig(
                name: name, transport: .http(url: url, headers: headers), problem: nil,
                disabled: disabled, trusted: trusted)
        }
        return invalid("needs `command` (stdio) or `url` (HTTP)", disabled: disabled)
    }

    private static func strings(_ value: Any?) -> [String]? {
        guard let value else { return [] }
        return value as? [String]
    }

    private static func stringMap(_ value: Any?) -> [String: String]? {
        guard let value else { return [:] }
        return value as? [String: String]
    }

    /// JSONSerialization's message names the character offset, which is what a person
    /// fixing the file needs.
    private static func reason(_ error: Error) -> String {
        (error as NSError).userInfo[NSDebugDescriptionErrorKey] as? String ?? error.localizedDescription
    }

    /// The keys of the `mcpServers` object in file order. Called only on JSON that has
    /// already parsed, so it tracks strings and nesting and nothing else.
    static func serverOrder(_ data: Data) -> [String] {
        let bytes = [UInt8](data)
        // One frame per open container: the last key read in it, and whether the next
        // string in it is a key.
        var stack: [(key: String?, expectsKey: Bool, isObject: Bool)] = []
        var names: [String] = []
        var index = 0
        while index < bytes.count {
            let byte = bytes[index]
            switch byte {
            case UInt8(ascii: "\""):
                var end = index + 1
                while end < bytes.count, bytes[end] != UInt8(ascii: "\"") {
                    end += bytes[end] == UInt8(ascii: "\\") ? 2 : 1
                }
                let slice = Data(bytes[index ... min(end, bytes.count - 1)])
                let text = (try? JSONSerialization.jsonObject(with: slice, options: .fragmentsAllowed)) as? String
                if let top = stack.last, top.isObject, top.expectsKey, let text {
                    stack[stack.count - 1].key = text
                    stack[stack.count - 1].expectsKey = false
                    if stack.count == 2, stack[0].key == "mcpServers" { names.append(text) }
                }
                index = end
            case UInt8(ascii: "{"): stack.append((nil, true, true))
            case UInt8(ascii: "["): stack.append((nil, false, false))
            case UInt8(ascii: "}"), UInt8(ascii: "]"): if !stack.isEmpty { stack.removeLast() }
            case UInt8(ascii: ","):
                if let top = stack.last, top.isObject { stack[stack.count - 1].expectsKey = true }
            default: break
            }
            index += 1
        }
        return names
    }
}

enum MCPNaming {
    /// `<server>__<tool>`, as the model sees it: characters outside `[A-Za-z0-9_-]` become
    /// `_` and the name stops at 64, the limit OpenAI-shaped tool names share.
    static func toolName(server: String, tool: String) -> String {
        let cleaned = (server + "__" + tool).unicodeScalars.map { scalar -> Character in
            let allowed = scalar.isASCII
                && (CharacterSet.alphanumerics.contains(scalar) || scalar == "_" || scalar == "-")
            return allowed ? Character(scalar) : "_"
        }
        return String(String(cleaned).prefix(64))
    }
}

/// Replaces the values from a server's `env` and `headers` in text bound for the log or for
/// the model. A value shorter than four characters - `1`, `on` - is left alone: masking it
/// would garble every line without hiding a secret.
struct MCPRedactor: Sendable {
    private let secrets: [String]

    init(_ secrets: [String]) {
        self.secrets = secrets.filter { $0.count >= 4 }.sorted { $0.count > $1.count }
    }

    func callAsFunction(_ text: String) -> String {
        secrets.reduce(text) { $0.replacingOccurrences(of: $1, with: "•••") }
    }
}
