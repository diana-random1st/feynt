import Foundation

/// One entry of `mcp.json`, in Claude Desktop's shape: `command`/`args`/`env` for a stdio
/// server, `url`/`headers` for a Streamable HTTP one.
package struct MCPServerConfig: Sendable, Equatable {
    package enum Transport: Sendable, Equatable {
        case stdio(command: String, arguments: [String], environment: [String: String])
        case http(url: URL, headers: [String: String])
    }

    package let name: String
    /// nil when the entry could not be read; `problem` then says why.
    package let transport: Transport?
    package let problem: String?
    package let disabled: Bool
    /// Offered to the agents Feynt answers over MCP and A2A, whose calls nobody approves.
    package let trusted: Bool

    package var kind: String {
        switch transport {
        case .stdio: return "stdio"
        case .http: return "HTTP"
        case nil: return "invalid"
        }
    }

    /// The values that must never reach the log: tokens live in `env` and `headers`, and
    /// some servers take a key in the URL's query.
    package var secrets: [String] {
        switch transport {
        case .stdio(_, _, let environment): return Array(environment.values)
        case .http(let url, let headers):
            let query = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems ?? []
            return Array(headers.values) + query.compactMap(\.value)
        case nil: return []
        }
    }
}

package enum MCPConfig {
    package static var defaultURL: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Feynt", isDirectory: true)
            .appendingPathComponent("mcp.json")
    }

    package static let emptyFile = "{\n  \"mcpServers\": {}\n}\n"

    package struct Failure: LocalizedError {
        package let message: String
        package var errorDescription: String? { message }
    }

    /// The servers in `url`, in the order the file lists them. No file means no servers; a
    /// file that cannot be read or parsed throws, and the caller falls back to none.
    package static func load(_ url: URL) throws -> [MCPServerConfig] {
        guard FileManager.default.fileExists(atPath: url.path) else { return [] }
        let data: Data
        do { data = try Data(contentsOf: url) } catch {
            throw Failure(message: "\(url.lastPathComponent) could not be read: \(error.localizedDescription)")
        }
        return try parse(data)
    }

    package static func parse(_ data: Data) throws -> [MCPServerConfig] {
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

    /// mcp.json with one more server at the end of `mcpServers`, every other byte as it
    /// was: the order and indentation are the user's. `data` nil or blank starts from an
    /// empty file. A name already taken gets `-2`, `-3`... Throws on a file that is not
    /// valid JSON or not UTF-8, which is then left alone.
    package static func adding(
        _ name: String, url: URL, headers: [String] = [], to data: Data?
    ) throws -> (data: Data, name: String) {
        var text = ""
        if let data {
            // JSONSerialization also reads UTF-16 and UTF-32; editing those bytes as UTF-8
            // would lose the file, so they are refused instead. Without a BOM their ASCII text
            // is valid UTF-8 too, full of NUL bytes - which UTF-8 JSON never holds raw.
            guard !data.contains(0), let decoded = String(data: data, encoding: .utf8) else {
                throw Failure(message: "mcp.json is not UTF-8 text: save it as UTF-8, then add the server again")
            }
            text = decoded
        }
        if text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { text = emptyFile }
        let taken = Set(try parse(Data(text.utf8)).map(\.name))
        var unique = name
        var suffix = 2
        while taken.contains(unique) {
            unique = "\(name)-\(suffix)"
            suffix += 1
        }

        func literal(_ value: String) -> String {
            let data = try? JSONSerialization.data(
                withJSONObject: value, options: [.fragmentsAllowed, .withoutEscapingSlashes])
            return data.map { String(decoding: $0, as: UTF8.self) } ?? "\"\""
        }
        var value = "{\"url\": \(literal(url.absoluteString))"
        if !headers.isEmpty {
            value += ", \"headers\": {" + headers.map { "\(literal($0)): \"\"" }.joined(separator: ", ") + "}"
        }
        value += "}"
        let member = "\(literal(unique)): \(value)"

        var bytes = Array(text.utf8)
        let spans = structure(bytes)
        guard let rootOpen = spans.rootOpen, let rootClose = spans.rootClose else {
            throw Failure(message: "mcp.json must be an object with an `mcpServers` object")
        }
        if let open = spans.serversOpen, let close = spans.serversClose {
            insert(member, into: &bytes, open: open, close: close, firstKey: spans.serversFirstKey)
        } else {
            insert(
                "\"mcpServers\": {\(member)}", into: &bytes, open: rootOpen, close: rootClose,
                firstKey: spans.rootFirstKey)
        }
        return (Data(bytes), unique)
    }

    /// Adds `member` as the last member of the object between `open` and `close`, in the
    /// layout the object already has: on a new line at the members' indentation, or on the
    /// same line when the object is written compactly.
    private static func insert(
        _ member: String, into bytes: inout [UInt8], open: Int, close: Int, firstKey: Int?
    ) {
        let blank: Set<UInt8> = [0x20, 0x09]
        var last = close - 1
        while last > open, [0x20, 0x09, 0x0A, 0x0D].contains(bytes[last]) { last -= 1 }

        if let firstKey, last > open {
            var start = firstKey
            while start > 0, blank.contains(bytes[start - 1]) { start -= 1 }
            let onOwnLine = start == 0 || bytes[start - 1] == 0x0A
            let indent = String(decoding: bytes[start ..< firstKey], as: UTF8.self)
            let text = onOwnLine ? ",\n\(indent)\(member)" : ", \(member)"
            bytes.insert(contentsOf: Array(text.utf8), at: last + 1)
        } else {
            // An empty object: the opening line's indentation, two spaces deeper inside.
            var lineStart = open
            while lineStart > 0, bytes[lineStart - 1] != 0x0A { lineStart -= 1 }
            var end = lineStart
            while end < open, blank.contains(bytes[end]) { end += 1 }
            let outer = String(decoding: bytes[lineStart ..< end], as: UTF8.self)
            let text = "\n\(outer)  \(member)\n\(outer)"
            bytes.replaceSubrange((open + 1) ..< close, with: Array(text.utf8))
        }
    }

    /// Where the root object and the `mcpServers` object open and close, and where each
    /// one's first key starts. For JSON that has already parsed.
    private static func structure(_ bytes: [UInt8]) -> (
        rootOpen: Int?, rootClose: Int?, rootFirstKey: Int?,
        serversOpen: Int?, serversClose: Int?, serversFirstKey: Int?
    ) {
        var stack: [(key: String?, expectsKey: Bool, isObject: Bool, isServers: Bool)] = []
        var rootOpen: Int?, rootClose: Int?, rootFirstKey: Int?
        var serversOpen: Int?, serversClose: Int?, serversFirstKey: Int?
        var index = 0
        while index < bytes.count {
            switch bytes[index] {
            case UInt8(ascii: "\""):
                var end = index + 1
                while end < bytes.count, bytes[end] != UInt8(ascii: "\"") {
                    end += bytes[end] == UInt8(ascii: "\\") ? 2 : 1
                }
                if let top = stack.last, top.isObject, top.expectsKey {
                    let slice = Data(bytes[index ... min(end, bytes.count - 1)])
                    let key = (try? JSONSerialization.jsonObject(with: slice, options: .fragmentsAllowed)) as? String
                    stack[stack.count - 1].key = key
                    stack[stack.count - 1].expectsKey = false
                    if stack.count == 1, rootFirstKey == nil { rootFirstKey = index }
                    if top.isServers, serversFirstKey == nil { serversFirstKey = index }
                }
                index = end
            case UInt8(ascii: "{"):
                let isServers = stack.count == 1 && stack[0].key == "mcpServers" && serversOpen == nil
                if stack.isEmpty, rootOpen == nil { rootOpen = index }
                if isServers { serversOpen = index }
                stack.append((nil, true, true, isServers))
            case UInt8(ascii: "["):
                stack.append((nil, false, false, false))
            case UInt8(ascii: "}"), UInt8(ascii: "]"):
                if let top = stack.popLast() {
                    if top.isServers { serversClose = index }
                    if stack.isEmpty, top.isObject, rootClose == nil { rootClose = index }
                }
            case UInt8(ascii: ","):
                if let top = stack.last, top.isObject { stack[stack.count - 1].expectsKey = true }
            default: break
            }
            index += 1
        }
        return (rootOpen, rootClose, rootFirstKey, serversOpen, serversClose, serversFirstKey)
    }

    /// The keys of the `mcpServers` object in file order. Called only on JSON that has
    /// already parsed, so it tracks strings and nesting and nothing else.
    package static func serverOrder(_ data: Data) -> [String] {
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

package enum MCPNaming {
    /// `<server>__<tool>`, as the model sees it: characters outside `[A-Za-z0-9_-]` become
    /// `_` and the name stops at 64, the limit OpenAI-shaped tool names share.
    package static func toolName(server: String, tool: String) -> String {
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
package struct MCPRedactor: Sendable {
    private let secrets: [String]

    package init(_ secrets: [String]) {
        self.secrets = secrets.filter { $0.count >= 4 }.sorted { $0.count > $1.count }
    }

    package func callAsFunction(_ text: String) -> String {
        secrets.reduce(text) { $0.replacingOccurrences(of: $1, with: "•••") }
    }
}
