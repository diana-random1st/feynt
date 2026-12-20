import Foundation

// A client for the part of MCP Feynt uses: initialize, tools/list and tools/call, over stdio
// or Streamable HTTP. Hand-written, like Feynt's own MCP endpoint, so the package takes no
// dependency for three methods. Nothing here writes an `env` or `headers` value to the log:
// every line a server produces goes through the server's `MCPRedactor` first.

/// A parsed JSON-RPC message. JSONSerialization's output is never mutated after parsing,
/// so passing it between actors is safe.
package struct MCPMessage: @unchecked Sendable {
    package let object: [String: Any]
}

/// A tool as a server lists it.
package struct MCPToolInfo: Sendable {
    package let name: String
    package let description: String
    package let inputSchema: [String: any Sendable]
}

package enum MCPError: LocalizedError {
    case timeout(String, Int)
    case closed(String)
    case rpc(Int, String)
    case http(Int, String)
    case invalid(String)
    case commandNotFound(String)
    /// The server answered 401: it needs a sign-in. Carries its WWW-Authenticate header.
    case unauthorized(String?)
    /// An error already worded and redacted for the model and the log.
    case failed(String)

    package var errorDescription: String? {
        switch self {
        case .timeout(let method, let seconds): return "no answer to \(method) within \(seconds) s"
        case .closed(let reason): return "the server is gone (\(reason))"
        case .rpc(let code, let message): return "MCP error \(code): \(message)"
        case .http(let status, let body): return "HTTP \(status)\(body.isEmpty ? "" : ": \(body)")"
        case .invalid(let message): return message
        case .commandNotFound(let command):
            return "command not found: \(command). Give the full path in mcp.json, or install it in /opt/homebrew/bin or /usr/local/bin"
        case .unauthorized: return "the server needs a sign-in"
        case .failed(let message): return message
        }
    }
}

/// How messages travel. Every message the server sends reaches `onMessage`; the client
/// matches responses to requests by id.
package protocol MCPTransport: AnyObject, Sendable {
    func start(
        onMessage: @escaping @Sendable (MCPMessage) -> Void,
        onClose: @escaping @Sendable (String) -> Void) throws
    /// Sends one message. Over HTTP it returns once the server's answer to it has been read.
    func send(_ message: MCPMessage) async throws
    /// Ends the session: the process is terminated, the HTTP session deleted. Blocks for at
    /// most about a second, so quitting can wait for it.
    func close()
}

// MARK: - stdio

/// A server run as a child process, one JSON-RPC message per line on stdin and stdout.
package final class MCPStdioTransport: MCPTransport, @unchecked Sendable {
    private let process = Process()
    private let stdin = Pipe()
    private let stdout = Pipe()
    private let stderr = Pipe()
    private let log: @Sendable (String) -> Void
    private let lock = NSLock()
    private var outBuffer = Data()
    private var errBuffer = Data()

    package init(
        command: String, arguments: [String], environment: [String: String],
        log: @escaping @Sendable (String) -> Void
    ) throws {
        let environment = Self.environment(adding: environment)
        guard let executable = Self.resolve(command, path: environment["PATH"] ?? "") else {
            throw MCPError.commandNotFound(command)
        }
        process.executableURL = executable
        process.arguments = arguments
        process.environment = environment
        process.currentDirectoryURL = FileManager.default.homeDirectoryForCurrentUser
        process.standardInput = stdin
        process.standardOutput = stdout
        process.standardError = stderr
        self.log = log
    }

    package func start(
        onMessage: @escaping @Sendable (MCPMessage) -> Void,
        onClose: @escaping @Sendable (String) -> Void
    ) throws {
        // A write to a server that has exited must fail as an error, not kill Feynt with
        // SIGPIPE.
        _ = fcntl(stdin.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
        let log = self.log
        stdout.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard let self else { return }
            if data.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            for line in self.lines(appending: data, toErrors: false) {
                guard let object = try? JSONSerialization.jsonObject(with: line) as? [String: Any] else {
                    // Some servers print a banner on stdout; it is not protocol, but it is
                    // worth seeing when a server misbehaves.
                    log("stdout: " + String(decoding: line.prefix(500), as: UTF8.self))
                    continue
                }
                onMessage(MCPMessage(object: object))
            }
        }
        stderr.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard let self else { return }
            if data.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            for line in self.lines(appending: data, toErrors: true) where !line.isEmpty {
                log(String(decoding: line.prefix(2000), as: UTF8.self))
            }
        }
        process.terminationHandler = { process in
            onClose("exited with status \(process.terminationStatus)")
        }
        do { try process.run() } catch {
            throw MCPError.invalid("could not start \(process.executableURL?.path ?? ""): \(error.localizedDescription)")
        }
    }

    package func send(_ message: MCPMessage) async throws {
        var data = try JSONSerialization.data(withJSONObject: message.object)
        data.append(0x0A)
        try lock.withLock { try stdin.fileHandleForWriting.write(contentsOf: data) }
    }

    package func close() {
        stdout.fileHandleForReading.readabilityHandler = nil
        stderr.fileHandleForReading.readabilityHandler = nil
        try? stdin.fileHandleForWriting.close()
        if process.isRunning { process.terminate() }
    }

    /// Complete lines in the buffer after `data`; a partial line waits for the rest.
    private func lines(appending data: Data, toErrors: Bool) -> [Data] {
        lock.withLock {
            var buffer = toErrors ? errBuffer : outBuffer
            buffer.append(data)
            var lines: [Data] = []
            while let newline = buffer.firstIndex(of: 0x0A) {
                var line = buffer[buffer.startIndex ..< newline]
                if line.last == 0x0D { line = line.dropLast() }
                lines.append(Data(line))
                buffer = Data(buffer[(newline + 1)...])
            }
            if toErrors { errBuffer = buffer } else { outBuffer = buffer }
            return lines
        }
    }

    /// A GUI app starts with a bare PATH, and `npx`, `uvx` and `node` live in Homebrew's
    /// prefix or the user's own bin folders. These are added after whatever PATH there is;
    /// the entry's own `env` comes last and wins.
    package static func environment(adding extra: [String: String]) -> [String: String] {
        var environment = ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        var parts = (environment["PATH"] ?? "").split(separator: ":").map(String.init)
        for directory in [
            "/opt/homebrew/bin", "/usr/local/bin", "\(home)/.local/bin", "\(home)/.bun/bin",
            "\(home)/.cargo/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin",
        ] where !parts.contains(directory) {
            parts.append(directory)
        }
        environment["PATH"] = parts.joined(separator: ":")
        for (key, value) in extra { environment[key] = value }
        return environment
    }

    package static func resolve(_ command: String, path: String) -> URL? {
        let fileManager = FileManager.default
        if command.contains("/") {
            let expanded = (command as NSString).expandingTildeInPath
            return fileManager.isExecutableFile(atPath: expanded) ? URL(fileURLWithPath: expanded) : nil
        }
        for directory in path.split(separator: ":") {
            let candidate = "\(directory)/\(command)"
            if fileManager.isExecutableFile(atPath: candidate) { return URL(fileURLWithPath: candidate) }
        }
        return nil
    }
}

// MARK: - Streamable HTTP

/// A server behind one URL: each message is a POST, answered with JSON or with an SSE
/// stream that carries the response.
package final class MCPHTTPTransport: MCPTransport, @unchecked Sendable {
    private let url: URL
    private let headers: [String: String]
    /// The sign-in's token, unless mcp.json gives an Authorization header of its own.
    private let auth: MCPTokenProvider?
    private let session = URLSession(configuration: .ephemeral)
    private let lock = NSLock()
    private var sessionID: String?
    private var protocolVersion: String?
    /// The sign-in's header on the last request, for the DELETE that ends the session.
    private var lastAuthorization: String?
    private var onMessage: (@Sendable (MCPMessage) -> Void)?

    package init(url: URL, headers: [String: String], auth: MCPTokenProvider? = nil) {
        self.url = url
        self.headers = headers
        let ownHeader = headers.keys.contains { $0.lowercased() == "authorization" }
        self.auth = ownHeader ? nil : auth
    }

    package func start(
        onMessage: @escaping @Sendable (MCPMessage) -> Void,
        onClose: @escaping @Sendable (String) -> Void
    ) throws {
        lock.withLock { self.onMessage = onMessage }
    }

    package func send(_ message: MCPMessage) async throws {
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 130
        apply(to: &request)
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("application/json, text/event-stream", forHTTPHeaderField: "Accept")
        request.httpBody = try JSONSerialization.data(withJSONObject: message.object)

        var sent = await authorized(request)
        var (bytes, response) = try await session.bytes(for: sent)
        // A rejected token gets one refresh and one more try; then the server needs a sign-in.
        if (response as? HTTPURLResponse)?.statusCode == 401, let auth,
            try await auth.rejected(sent: sent.value(forHTTPHeaderField: "Authorization"))
        {
            sent = await authorized(request)
            (bytes, response) = try await session.bytes(for: sent)
        }
        guard let http = response as? HTTPURLResponse else { throw MCPError.invalid("not an HTTP response") }
        if let id = http.value(forHTTPHeaderField: "Mcp-Session-Id"), !id.isEmpty {
            lock.withLock { sessionID = id }
        }
        if http.statusCode == 401 {
            throw MCPError.unauthorized(http.value(forHTTPHeaderField: "WWW-Authenticate"))
        }
        guard (200 ..< 300).contains(http.statusCode) else {
            // Read well past the 300 characters kept, so a token - a JWT runs past 300 - is
            // masked whole before the cut, not cut first and left half visible.
            var body = Data()
            for try await byte in bytes {
                body.append(byte)
                if body.count >= 65536 { break }
            }
            var text = String(decoding: body, as: UTF8.self)
            // mcp.json's secrets are masked further up; a sign-in's token only the transport knows.
            if self.auth != nil, let header = sent.value(forHTTPHeaderField: "Authorization"),
                header.hasPrefix("Bearer "), header.count > 7
            {
                text = text.replacingOccurrences(of: String(header.dropFirst(7)), with: "•••")
            }
            throw MCPError.http(
                http.statusCode, String(text.prefix(300)).trimmingCharacters(in: .whitespacesAndNewlines))
        }
        if http.statusCode == 202 { return }

        let type = http.value(forHTTPHeaderField: "Content-Type")?.lowercased() ?? ""
        if type.contains("text/event-stream") {
            // An event is its `data:` lines joined by newlines, ended by a blank line.
            var line = Data()
            var event: [String] = []
            func endLine() {
                var text = String(decoding: line, as: UTF8.self)
                if text.hasSuffix("\r") { text.removeLast() }
                line.removeAll(keepingCapacity: true)
                if text.isEmpty {
                    if !event.isEmpty { deliver(Data(event.joined(separator: "\n").utf8)) }
                    event.removeAll()
                } else if text.hasPrefix("data:") {
                    var payload = text.dropFirst(5)
                    if payload.first == " " { payload = payload.dropFirst() }
                    event.append(String(payload))
                }
            }
            for try await byte in bytes {
                if byte == 0x0A { endLine() } else { line.append(byte) }
            }
            endLine()
            if !event.isEmpty { deliver(Data(event.joined(separator: "\n").utf8)) }
        } else {
            var body = Data()
            for try await byte in bytes { body.append(byte) }
            if !body.isEmpty { deliver(body) }
        }
    }

    package func close() {
        let id: String? = lock.withLock {
            onMessage = nil
            return sessionID
        }
        if let id {
            var request = URLRequest(url: url)
            request.httpMethod = "DELETE"
            request.timeoutInterval = 1
            apply(to: &request)
            // The server ends the session only for a request it can authorize.
            if let header = lock.withLock({ lastAuthorization }) {
                request.setValue(header, forHTTPHeaderField: "Authorization")
            }
            request.setValue(id, forHTTPHeaderField: "Mcp-Session-Id")
            let done = DispatchSemaphore(value: 0)
            session.dataTask(with: request) { _, _, _ in done.signal() }.resume()
            _ = done.wait(timeout: .now() + 1)
        }
        session.invalidateAndCancel()
    }

    private func authorized(_ request: URLRequest) async -> URLRequest {
        guard let auth, let header = await auth.authorization() else { return request }
        lock.withLock { lastAuthorization = header }
        var request = request
        request.setValue(header, forHTTPHeaderField: "Authorization")
        return request
    }

    private func apply(to request: inout URLRequest) {
        for (name, value) in headers { request.setValue(value, forHTTPHeaderField: name) }
        let (id, version) = lock.withLock { (sessionID, protocolVersion) }
        if let id { request.setValue(id, forHTTPHeaderField: "Mcp-Session-Id") }
        if let version { request.setValue(version, forHTTPHeaderField: "MCP-Protocol-Version") }
    }

    /// One JSON-RPC message or a batch of them.
    private func deliver(_ data: Data) {
        guard let parsed = try? JSONSerialization.jsonObject(with: data) else { return }
        let objects = (parsed as? [[String: Any]]) ?? [parsed as? [String: Any]].compactMap { $0 }
        let handler = lock.withLock { onMessage }
        for object in objects {
            // The version the server chose goes on every later request.
            if let version = (object["result"] as? [String: Any])?["protocolVersion"] as? String {
                lock.withLock { if protocolVersion == nil { protocolVersion = version } }
            }
            handler?(MCPMessage(object: object))
        }
    }
}

// MARK: - Client

/// One connected server.
package actor MCPClient {
    package static let protocolVersion = "2025-06-18"
    package static let callTimeout = 120

    package let name: String
    private let transport: any MCPTransport
    private let redact: MCPRedactor
    private let log: @Sendable (String) -> Void
    private var nextID = 1
    private var pending: [Int: CheckedContinuation<MCPMessage, Error>] = [:]
    private var timers: [Int: Task<Void, Never>] = [:]
    private var closedReason: String?
    private var onClose: (@Sendable (String) -> Void)?

    package init(
        name: String, transport: any MCPTransport, redact: MCPRedactor,
        log: @escaping @Sendable (String) -> Void
    ) {
        self.name = name
        self.transport = transport
        self.redact = redact
        self.log = log
    }

    /// initialize, initialized and tools/list, all within `timeout`. `onClose` runs once if
    /// the server goes away afterwards.
    package func connect(
        timeout seconds: Int, version: String, onClose: @escaping @Sendable (String) -> Void
    ) async throws -> [MCPToolInfo] {
        self.onClose = onClose
        do {
            try transport.start(
                onMessage: { [weak self] message in Task { await self?.receive(message) } },
                onClose: { [weak self] reason in Task { await self?.lost(reason) } })
            let deadline = Date().addingTimeInterval(TimeInterval(seconds))
            func remaining() -> Int { max(1, Int(deadline.timeIntervalSinceNow.rounded(.up))) }

            _ = try await request(
                "initialize",
                [
                    "protocolVersion": Self.protocolVersion, "capabilities": [String: Any](),
                    "clientInfo": ["name": "Feynt", "version": version],
                ], timeout: remaining(), reported: seconds)
            try await transport.send(
                MCPMessage(object: ["jsonrpc": "2.0", "method": "notifications/initialized"]))
            var tools: [MCPToolInfo] = []
            var cursor: String?
            var pages = 0
            repeat {
                let result = try await request(
                    "tools/list", cursor.map { ["cursor": $0] }, timeout: remaining(), reported: seconds)
                for item in result["tools"] as? [[String: Any]] ?? [] {
                    guard let name = item["name"] as? String, !name.isEmpty else { continue }
                    tools.append(MCPToolInfo(
                        name: name, description: item["description"] as? String ?? "",
                        inputSchema: item["inputSchema"] as? [String: any Sendable]
                            ?? ["type": "object", "properties": [String: any Sendable]()]))
                }
                cursor = result["nextCursor"] as? String
                pages += 1
            } while cursor != nil && pages < 20
            return tools
        } catch let error as CancellationError {
            throw error
        } catch MCPError.unauthorized(let challenge) {
            throw MCPError.unauthorized(challenge)
        } catch {
            throw MCPError.failed(redact(error.localizedDescription))
        }
    }

    /// Runs one tool. A tool's own failure (`isError`) is a result; a protocol failure, a
    /// lost server or a timeout throws, worded for the model.
    package func call(tool: String, argumentsJSON: String) async throws -> (text: String, isError: Bool) {
        let trimmed = argumentsJSON.trimmingCharacters(in: .whitespacesAndNewlines)
        let parsed = trimmed.isEmpty ? [:] : try? JSONSerialization.jsonObject(with: Data(trimmed.utf8))
        guard let arguments = parsed as? [String: Any] else {
            return ("The arguments must be a JSON object.", true)
        }
        do {
            let result = try await request(
                "tools/call", ["name": tool, "arguments": arguments], timeout: Self.callTimeout,
                reported: Self.callTimeout)
            return (redact(Self.text(of: result)), result["isError"] as? Bool ?? false)
        } catch let error as CancellationError {
            throw error
        } catch {
            throw MCPError.failed(redact("\(name): \(error.localizedDescription)"))
        }
    }

    /// The text parts joined by newlines, every other part as `[its type]`.
    package static func text(of result: [String: Any]) -> String {
        let parts = (result["content"] as? [[String: Any]] ?? []).map { part -> String in
            let type = part["type"] as? String ?? "unknown"
            return type == "text" ? part["text"] as? String ?? "" : "[\(type)]"
        }
        if parts.isEmpty, let structured = result["structuredContent"],
            JSONSerialization.isValidJSONObject(structured),
            let data = try? JSONSerialization.data(withJSONObject: structured, options: [.sortedKeys])
        {
            return String(decoding: data, as: UTF8.self)
        }
        return parts.isEmpty ? "(the tool returned nothing)" : parts.joined(separator: "\n")
    }

    /// Ends the session at once; callable from anywhere, quitting included.
    package nonisolated func shutdown() {
        transport.close()
    }

    private func request(
        _ method: String, _ params: [String: Any]?, timeout: Int, reported: Int
    ) async throws -> [String: Any] {
        if let closedReason { throw MCPError.closed(closedReason) }
        try Task.checkCancellation()
        let id = nextID
        nextID += 1
        var object: [String: Any] = ["jsonrpc": "2.0", "id": id, "method": method]
        if let params { object["params"] = params }
        let message = MCPMessage(object: object)
        let transport = self.transport
        let reply = try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<MCPMessage, Error>) in
                pending[id] = continuation
                timers[id] = Task { [weak self] in
                    try? await Task.sleep(for: .seconds(timeout))
                    guard !Task.isCancelled else { return }
                    await self?.finish(id, .failure(MCPError.timeout(method, reported)))
                }
                Task { [weak self] in
                    do { try await transport.send(message) } catch {
                        await self?.finish(id, .failure(error))
                    }
                }
            }
        } onCancel: {
            Task { [weak self] in await self?.finish(id, .failure(CancellationError())) }
        }
        if let error = reply.object["error"] as? [String: Any] {
            throw MCPError.rpc(error["code"] as? Int ?? 0, error["message"] as? String ?? "no message")
        }
        return reply.object["result"] as? [String: Any] ?? [:]
    }

    private func receive(_ message: MCPMessage) {
        let object = message.object
        let id = (object["id"] as? Int) ?? (object["id"] as? String).flatMap { Int($0) }
        if let method = object["method"] as? String {
            guard let rawID = object["id"] else {
                if method == "notifications/tools/list_changed" {
                    log("the server's tools changed; Reload in Settings picks them up")
                }
                return
            }
            // We declare no client capabilities, so only `ping` has an answer.
            var reply: [String: Any] = ["jsonrpc": "2.0", "id": rawID]
            if method == "ping" {
                reply["result"] = [String: Any]()
            } else {
                reply["error"] = ["code": -32601, "message": "Method not found: \(method)"]
            }
            let transport = self.transport
            Task { try? await transport.send(MCPMessage(object: reply)) }
            return
        }
        if let id { finish(id, .success(message)) }
    }

    private func finish(_ id: Int, _ result: Result<MCPMessage, Error>) {
        timers.removeValue(forKey: id)?.cancel()
        pending.removeValue(forKey: id)?.resume(with: result)
    }

    private func lost(_ reason: String) {
        guard closedReason == nil else { return }
        closedReason = reason
        for id in Array(pending.keys) { finish(id, .failure(MCPError.closed(reason))) }
        onClose?(reason)
    }
}

extension MCPClient {
    /// The client for one mcp.json entry, not yet connected. The app and the `feynt`
    /// command both start servers this way. `onSignInLost` runs when an HTTP server's
    /// stored sign-in stops working.
    package static func make(
        _ config: MCPServerConfig, credentials: any MCPCredentialStore,
        log: @escaping @Sendable (String) -> Void, onSignInLost: @escaping @Sendable () -> Void
    ) throws -> MCPClient {
        let transport: any MCPTransport
        switch config.transport {
        case .stdio(let command, let arguments, let environment):
            log("starting \(command)")
            transport = try MCPStdioTransport(command: command, arguments: arguments, environment: environment, log: log)
        case .http(let url, let headers):
            log("connecting to \(url.host ?? "")\(url.path)")
            let auth = MCPTokenProvider(server: MCPAuth.account(url), store: credentials, onLost: onSignInLost)
            transport = MCPHTTPTransport(url: url, headers: headers, auth: auth)
        case nil:
            throw MCPError.invalid(config.problem ?? "invalid entry")
        }
        return MCPClient(name: config.name, transport: transport, redact: MCPRedactor(config.secrets), log: log)
    }
}
