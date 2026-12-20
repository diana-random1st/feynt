import CryptoKit
import Foundation
import Testing
@testable import Feynt
@testable import FeyntAgent

// OAuth against a fake MCP server and authorization server on one loopback port. The
// "browser" is URLSession: it follows the authorization endpoint's redirect to Feynt's
// callback listener, as a real browser would after the user approves. Acceptance ids from
// feat.feynt.mcp-catalog (use case uc.mcp-catalog).

final class MemoryCredentialStore: MCPCredentialStore, @unchecked Sendable {
    private let lock = NSLock()
    private var records: [String: MCPAuthRecord] = [:]

    func load(_ server: String) -> MCPAuthRecord? { lock.withLock { records[server] } }
    func save(_ record: MCPAuthRecord, for server: String) throws { lock.withLock { records[server] = record } }
    func delete(_ server: String) { _ = lock.withLock { records.removeValue(forKey: server) } }
    var count: Int { lock.withLock { records.count } }
}

/// The MCP server at /mcp and its authorization server under /auth.
private final class FakeOAuth: @unchecked Sendable {
    enum Callback { case approve, wrongState, refuse }

    private let lock = NSLock()
    var base = URL(string: "http://127.0.0.1")!
    var callback = Callback.approve
    var rejectRefresh = false
    /// A status the token endpoint answers refreshes with, such as 503.
    var refreshStatus: Int?
    var authorizationEndpoint: String?
    var omitPKCE = false
    var omitIssuer = false
    var omitResource = false
    /// The `resource` the protected resource metadata names instead of /mcp.
    var namedResource: String?
    /// tools/call answers 500 with the request's Authorization header near byte 300 of the body.
    var failCalls = false
    var refreshDelay: TimeInterval = 0
    private var valid: Set<String> = ["access-1", "access-2"]
    private(set) var challenge: String?
    private(set) var authorizeQuery: [String: String] = [:]
    private(set) var tokenForms: [[String: String]] = []
    private(set) var mcpAuthorizations: [String] = []
    private(set) var verifiers: [String] = []

    var resource: String { base.appendingPathComponent("mcp").absoluteString }

    func handle(_ request: HTTPRequest) -> TestHTTPServer.Reply {
        lock.withLock { route(request) }
    }

    private func route(_ request: HTTPRequest) -> TestHTTPServer.Reply {
        let root = base.absoluteString
        switch (request.method, request.route) {
        case ("POST", "/mcp"):
            let header = request.headers["authorization"] ?? ""
            mcpAuthorizations.append(header)
            guard header.hasPrefix("Bearer "), valid.contains(String(header.dropFirst(7))) else {
                return .json(
                    ["error": "unauthorized"], status: 401,
                    headers: ["WWW-Authenticate": "Bearer resource_metadata=\"\(root)/.well-known/oauth-protected-resource/mcp\", scope=\"read\""])
            }
            let message = request.json
            guard let id = message["id"] else { return TestHTTPServer.Reply(status: 202) }
            switch message["method"] as? String {
            case "initialize":
                return .json(["jsonrpc": "2.0", "id": id, "result": ["protocolVersion": "2025-06-18", "capabilities": ["tools": [:]], "serverInfo": ["name": "web", "version": "1"]]])
            case "tools/list":
                return .json(["jsonrpc": "2.0", "id": id, "result": ["tools": [["name": "whoami", "description": "Who is signed in.", "inputSchema": ["type": "object"]]]]])
            default:
                if failCalls {
                    let body = String(repeating: "x", count: 288) + " " + header  // the token spans bytes 296-303
                    return TestHTTPServer.Reply(status: 500, contentType: "text/plain", body: Data(body.utf8))
                }
                return .json(["jsonrpc": "2.0", "id": id, "result": ["content": [["type": "text", "text": "hello"]]]])
            }
        case ("GET", "/.well-known/oauth-protected-resource/mcp"):
            var metadata: [String: Any] = ["resource": namedResource ?? resource, "authorization_servers": ["\(root)/auth"], "scopes_supported": ["read", "write"]]
            if omitResource { metadata["resource"] = nil }
            return .json(metadata)
        case ("GET", "/.well-known/oauth-authorization-server/auth"):
            var metadata: [String: Any] = [
                "issuer": "\(root)/auth", "authorization_endpoint": authorizationEndpoint ?? "\(root)/auth/authorize",
                "token_endpoint": "\(root)/auth/token", "registration_endpoint": "\(root)/auth/register",
                "code_challenge_methods_supported": ["S256"], "token_endpoint_auth_methods_supported": ["none"],
            ]
            if omitPKCE { metadata["code_challenge_methods_supported"] = nil }
            if omitIssuer { metadata["issuer"] = nil }
            return .json(metadata)
        case ("POST", "/auth/moved"):
            return TestHTTPServer.Reply(status: 307, contentType: "text/plain", headers: ["Location": "\(root)/auth/token"])
        case ("POST", "/auth/register"):
            let body = request.json
            guard body["token_endpoint_auth_method"] as? String == "none",
                (body["redirect_uris"] as? [String])?.first?.hasPrefix("http://127.0.0.1:") == true
            else { return .json(["error": "invalid_client_metadata"], status: 400) }
            return .json(["client_id": "client-1"], status: 201)
        case ("GET", "/auth/authorize"):
            let query = request.query
            authorizeQuery = query
            challenge = query["code_challenge"]
            let redirect = query["redirect_uri"] ?? ""
            let state = query["state"] ?? ""
            let location: String
            switch callback {
            case .approve: location = "\(redirect)?code=code-1&state=\(state)"
            case .wrongState: location = "\(redirect)?code=code-1&state=someone-else"
            case .refuse: location = "\(redirect)?error=access_denied&state=\(state)"
            }
            return TestHTTPServer.Reply(status: 302, contentType: "text/plain", headers: ["Location": location])
        case ("POST", "/auth/token"):
            let form = request.form
            tokenForms.append(form)
            if form["grant_type"] == "refresh_token" {
                if refreshDelay > 0 { Thread.sleep(forTimeInterval: refreshDelay) }
                if let refreshStatus { return .json(["error": "temporarily_unavailable"], status: refreshStatus) }
                guard !rejectRefresh, form["refresh_token"] == "refresh-1" else {
                    return .json(["error": "invalid_grant"], status: 400)
                }
                return .json(["access_token": "access-2", "token_type": "Bearer", "expires_in": 3600])
            }
            let verifier = form["code_verifier"] ?? ""
            verifiers.append(verifier)
            let computed = Data(SHA256.hash(data: Data(verifier.utf8))).base64URL
            guard form["code"] == "code-1", computed == challenge, form["resource"] == resource,
                form["client_id"] == "client-1"
            else { return .json(["error": "invalid_grant"], status: 400) }
            return .json(["access_token": "access-1", "token_type": "Bearer", "refresh_token": "refresh-1", "expires_in": 3600])
        default:
            return TestHTTPServer.Reply(status: 404)
        }
    }

    func revoke(_ token: String) { _ = lock.withLock { valid.remove(token) } }
    var tokens: [[String: String]] { lock.withLock { tokenForms } }
    var authorizations: [String] { lock.withLock { mcpAuthorizations } }
    var authorize: [String: String] { lock.withLock { authorizeQuery } }
    var seenVerifiers: [String] { lock.withLock { verifiers } }
}

private final class Browser: @unchecked Sendable {
    private let lock = NSLock()
    private var opened: [URL] = []
    var count: Int { lock.withLock { opened.count } }
    /// How long the "user" takes to approve.
    var delay: Duration = .zero

    /// Opens like a browser whose user approves: follows the redirect to the callback.
    var open: @Sendable (URL) -> Void {
        { [self] url in
            lock.withLock { opened.append(url) }
            let delay = self.delay
            Task {
                try? await Task.sleep(for: delay)
                // Said aloud: a request that never reaches the callback leaves the sign-in
                // waiting out its five minutes, and the reason is only known here.
                do {
                    let (_, response) = try await URLSession.shared.data(from: url)
                    let status = (response as? HTTPURLResponse)?.statusCode ?? 0
                    if response.url?.path != "/callback" {
                        FileHandle.standardError.write(
                            Data("test browser: ended at \(response.url?.absoluteString ?? "?") with \(status)\n".utf8))
                    }
                } catch {
                    FileHandle.standardError.write(Data("test browser: \(url.path) failed: \(error)\n".utf8))
                }
            }
        }
    }
}

private final class Lines: @unchecked Sendable {
    private let lock = NSLock()
    private var lines: [String] = []
    func append(_ line: String) { lock.withLock { lines.append(line) } }
    var all: String { lock.withLock { lines.joined(separator: "\n") } }
}

@Suite(.serialized) @MainActor struct MCPAuthTests {
    private struct Rig {
        let fake = FakeOAuth()
        let server: TestHTTPServer
        let store = MemoryCredentialStore()
        let browser = Browser()
        let lines = Lines()
        let folder: URL
        let servers: MCPServers

        @MainActor init(trusted: Bool = false, seed: ((FakeOAuth) -> MCPAuthRecord)? = nil) throws {
            let fake = self.fake
            server = try TestHTTPServer { fake.handle($0) }
            fake.base = server.base
            folder = FileManager.default.temporaryDirectory.appendingPathComponent("feynt-auth-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let config = folder.appendingPathComponent("mcp.json")
            try #"{"mcpServers": {"web": {"url": "\#(fake.resource)", "trusted": \#(trusted)}}}"#
                .write(to: config, atomically: true, encoding: .utf8)
            if let seed { try store.save(seed(fake), for: fake.resource) }
            let lines = self.lines
            servers = MCPServers(
                configURL: config, log: { lines.append($0) }, credentials: store, openBrowser: browser.open)
        }

        @MainActor func tearDown() {
            servers.shutdown()
            server.stop()
            try? FileManager.default.removeItem(at: folder)
        }
    }

    private static func record(_ fake: FakeOAuth, access: String, expires: Date?) -> MCPAuthRecord {
        MCPAuthRecord(
            tokenEndpoint: fake.base.appendingPathComponent("auth/token"), resource: fake.resource,
            clientID: "client-1", clientSecret: nil, accessToken: access, refreshToken: "refresh-1",
            expiresAt: expires)
    }

    @Test func s5d_ac_uc_mcp_catalog_oauth_sign_in() async throws {
        let rig = try Rig()
        defer { rig.tearDown() }

        let before = await rig.servers.toolSet(trustedOnly: false)
        #expect(before.tools.isEmpty)
        #expect(rig.servers.statuses[0].state == .needsSignIn(nil))

        await rig.servers.signIn("web")

        #expect(rig.servers.statuses[0].state == .connected(tools: 1))
        #expect(rig.servers.statuses[0].signedIn)
        #expect(rig.store.load(rig.fake.resource)?.accessToken == "access-1")
        let authorize = rig.fake.authorize
        #expect(authorize["code_challenge_method"] == "S256")
        #expect((authorize["state"] ?? "").count >= 16)
        #expect(authorize["resource"] == rig.fake.resource)
        // The challenge asks for read; scopes_supported (read write) only stands in for it.
        #expect(authorize["scope"] == "read")
        let exchange = try #require(rig.fake.tokens.first)
        #expect(exchange["grant_type"] == "authorization_code")
        #expect(exchange["resource"] == rig.fake.resource)
        #expect(!(exchange["code_verifier"] ?? "").isEmpty)

        let after = await rig.servers.toolSet(trustedOnly: false)
        let result = await LocalTools(workspace: nil, mcp: after).run(
            EngineToolCall(id: "1", name: "web__whoami", argumentsJSON: "{}"))
        #expect(result.text == "hello")
        #expect(rig.fake.authorizations.last == "Bearer access-1")
    }

    @Test func s5d_ac_uc_mcp_catalog_no_sign_in_from_requests() async throws {
        let rig = try Rig(trusted: true)
        defer { rig.tearDown() }
        let api = APIServer(
            engine: EngineController(makeEngine: { _ in MLXEngine() }, settings: AppSettings()),
            settings: AppSettings(), mcp: rig.servers)

        let chat = await rig.servers.toolSet(trustedOnly: false)
        let agent = try #require(await api.withTrustedMCP(LocalTools(workspace: nil)))

        #expect(chat.tools.isEmpty)
        #expect(agent.names == ["web_fetch"])
        #expect(rig.servers.statuses[0].state == .needsSignIn(nil))
        #expect(rig.browser.count == 0)
        #expect(rig.store.count == 0)
    }

    @Test func s5d_ac_uc_mcp_catalog_token_refresh() async throws {
        // Expired: refreshed before the first request.
        let rig = try Rig { Self.record($0, access: "access-old", expires: Date().addingTimeInterval(-10)) }
        defer { rig.tearDown() }

        let set = await rig.servers.toolSet(trustedOnly: false)

        #expect(set.tools.map(\.name) == ["web__whoami"])
        #expect(rig.fake.tokens.map { $0["grant_type"] } == ["refresh_token"])
        #expect(rig.store.load(rig.fake.resource)?.accessToken == "access-2")
        #expect(rig.store.load(rig.fake.resource)?.refreshToken == "refresh-1")
        #expect(rig.browser.count == 0)
    }

    @Test func aRejectedTokenIsRefreshedOnceAndRetried() async throws {
        // Not expired by the clock, but the server no longer takes it.
        let rig = try Rig { Self.record($0, access: "access-old", expires: Date().addingTimeInterval(3600)) }
        defer { rig.tearDown() }

        let set = await rig.servers.toolSet(trustedOnly: false)

        #expect(set.tools.map(\.name) == ["web__whoami"])
        #expect(rig.fake.authorizations.prefix(2) == ["Bearer access-old", "Bearer access-2"])
    }

    @Test func s5d_ac_uc_mcp_catalog_refresh_fails() async throws {
        let rig = try Rig { Self.record($0, access: "access-old", expires: Date().addingTimeInterval(-10)) }
        defer { rig.tearDown() }
        rig.fake.rejectRefresh = true

        let set = await rig.servers.toolSet(trustedOnly: false)
        try await Task.sleep(for: .milliseconds(100))

        #expect(set.tools.isEmpty)
        #expect(rig.store.count == 0)
        guard case .needsSignIn = rig.servers.statuses[0].state else {
            Issue.record("state: \(rig.servers.statuses[0].state)")
            return
        }
        #expect(!rig.servers.statuses[0].signedIn)
    }

    @Test func s5d_ac_uc_mcp_catalog_bad_callback() async throws {
        let rig = try Rig()
        defer { rig.tearDown() }
        _ = await rig.servers.toolSet(trustedOnly: false)

        rig.fake.callback = .wrongState
        await rig.servers.signIn("web")
        #expect(rig.servers.statuses[0].state == .needsSignIn("the sign-in callback carried the wrong state"))
        #expect(rig.store.count == 0)

        rig.fake.callback = .refuse
        await rig.servers.signIn("web")
        #expect(rig.servers.statuses[0].state == .needsSignIn("the sign-in was refused (access_denied)"))
        #expect(rig.store.count == 0)
        #expect(rig.fake.tokens.isEmpty)
    }

    @Test func signOutRemovesTheSignIn() async throws {
        let rig = try Rig { Self.record($0, access: "access-1", expires: Date().addingTimeInterval(3600)) }
        defer { rig.tearDown() }
        _ = await rig.servers.toolSet(trustedOnly: false)
        #expect(rig.servers.statuses[0].state == .connected(tools: 1))

        rig.servers.signOut("web")

        #expect(rig.store.count == 0)
        #expect(rig.servers.statuses[0].state == .needsSignIn(nil))
        #expect(!rig.servers.statuses[0].signedIn)
        #expect(await rig.servers.toolSet(trustedOnly: false).tools.isEmpty)
    }

    @Test func credentialsNeverReachTheLog() async throws {
        let rig = try Rig()
        defer { rig.tearDown() }
        _ = await rig.servers.toolSet(trustedOnly: false)
        await rig.servers.signIn("web")
        rig.fake.revoke("access-1")
        _ = await LocalTools(workspace: nil, mcp: await rig.servers.toolSet(trustedOnly: false)).run(
            EngineToolCall(id: "1", name: "web__whoami", argumentsJSON: "{}"))

        let log = rig.lines.all
        #expect(log.contains("signed in"))
        for secret in ["access-1", "access-2", "refresh-1", "code-1"] + rig.fake.seenVerifiers {
            #expect(!log.contains(secret), "\(secret) reached the log")
        }
    }

    @Test func anAuthorizationHeaderInTheConfigIsNotOverridden() async throws {
        let rig = try Rig()
        defer { rig.tearDown() }
        let config = rig.folder.appendingPathComponent("mcp.json")
        try #"{"mcpServers": {"web": {"url": "\#(rig.fake.resource)", "headers": {"Authorization": "Bearer mine"}}}}"#
            .write(to: config, atomically: true, encoding: .utf8)
        rig.servers.reload()
        try await Task.sleep(for: .milliseconds(300))

        #expect(rig.servers.statuses[0].state == .failed("HTTP 401: the server rejected the Authorization header in mcp.json"))
        #expect(rig.fake.authorizations.allSatisfy { $0 == "Bearer mine" })
        // A Keychain record from before the header does not show as a sign-in, nor can one start.
        try rig.store.save(Self.record(rig.fake, access: "access-1", expires: nil), for: rig.fake.resource)
        rig.servers.reload()
        await rig.servers.signIn("web")
        #expect(!rig.servers.statuses[0].signedIn)
        #expect(rig.browser.count == 0)
    }

    @Test func challengeParametersAreRead() {
        let header = #"Bearer realm="x", resource_metadata="https://a.com/.well-known/oauth-protected-resource", scope=read"#
        #expect(MCPAuth.parameter("resource_metadata", in: header) == "https://a.com/.well-known/oauth-protected-resource")
        #expect(MCPAuth.parameter("scope", in: header) == "read")
        #expect(MCPAuth.parameter("error", in: header) == nil)
        // A name inside a quoted value is not a parameter, and names have no case.
        let tricky = #"Bearer resource_metadata="https://a.com/prm?scope=x", error_description="missing scope=foo", Scope="mcp:read""#
        #expect(MCPAuth.parameter("scope", in: tricky) == "mcp:read")
        #expect(MCPAuth.parameter("resource_metadata", in: tricky) == "https://a.com/prm?scope=x")
    }

    @Test func keychainRoundTrip() throws {
        let store = KeychainCredentialStore(service: "Feynt MCP tests \(UUID().uuidString)")
        let key = "https://example.com/mcp"
        defer { store.delete(key) }
        let record = MCPAuthRecord(
            tokenEndpoint: URL(string: "https://example.com/token")!, resource: key, clientID: "c",
            clientSecret: nil, accessToken: "a", refreshToken: "r", expiresAt: nil)

        try store.save(record, for: key)
        #expect(store.load(key) == record)
        var renewed = record
        renewed.accessToken = "b"
        try store.save(renewed, for: key)
        #expect(store.load(key)?.accessToken == "b")
        store.delete(key)
        #expect(store.load(key) == nil)
    }

    @Test func parallelRequestsShareOneRefresh() async throws {
        // A rotated refresh token is good once: a second refresh from it would be refused.
        let rig = try Rig { Self.record($0, access: "access-old", expires: Date().addingTimeInterval(-10)) }
        defer { rig.tearDown() }
        let provider = MCPTokenProvider(server: rig.fake.resource, store: rig.store, onLost: {})

        async let first = provider.authorization()
        async let second = provider.authorization()
        let headers = await [first, second]

        #expect(headers == ["Bearer access-2", "Bearer access-2"])
        #expect(rig.fake.tokens.filter { $0["grant_type"] == "refresh_token" }.count == 1)
        // A 401 to a request sent with the old token retries with the new one, no refresh.
        #expect(try await provider.rejected(sent: "Bearer access-old"))
        #expect(rig.fake.tokens.count == 1)
    }

    @Test func aPassingRefreshFailureKeepsTheSignIn() async throws {
        let rig = try Rig { Self.record($0, access: "access-old", expires: Date().addingTimeInterval(-10)) }
        defer { rig.tearDown() }
        rig.fake.refreshStatus = 503

        let set = await rig.servers.toolSet(trustedOnly: false)
        try await Task.sleep(for: .milliseconds(100))

        #expect(set.tools.isEmpty)
        #expect(rig.store.count == 1)
        #expect(rig.servers.statuses[0].signedIn)
        guard case .failed(let reason) = rig.servers.statuses[0].state else {
            Issue.record("state: \(rig.servers.statuses[0].state)")
            return
        }
        #expect(reason.contains("the token refresh failed (HTTP 503"))
    }

    @Test func discoveryRefusesUnsafeAuthorizationServers() async throws {
        let rig = try Rig()
        defer { rig.tearDown() }
        let server = try #require(URL(string: rig.fake.resource))

        for endpoint in ["file:///etc/hosts", "http://example.com/authorize", "smb://host/share"] {
            rig.fake.authorizationEndpoint = endpoint
            await #expect(throws: MCPError.self) { try await MCPAuth.discover(server: server, challenge: nil) }
        }
        rig.fake.authorizationEndpoint = nil
        rig.fake.omitPKCE = true
        await #expect(throws: MCPError.self) { try await MCPAuth.discover(server: server, challenge: nil) }
        rig.fake.omitPKCE = false
        rig.fake.omitIssuer = true
        await #expect(throws: MCPError.self) { try await MCPAuth.discover(server: server, challenge: nil) }
        rig.fake.omitIssuer = false
        rig.fake.omitResource = true
        await #expect(throws: MCPError.self) { try await MCPAuth.discover(server: server, challenge: nil) }
        rig.fake.omitResource = false
        let metadata = try await MCPAuth.discover(server: server, challenge: nil)
        #expect(metadata.resource == rig.fake.resource)
        // No challenge given: discovery asked the server for one, and its scope wins.
        #expect(metadata.scopes == ["read"])
        #expect(MCPAuth.secure(URL(string: "http://127.0.0.1:9/token")!, local: false) == nil)
        #expect(MCPAuth.secure(URL(string: "http://127.0.0.1:9/token")!, local: true) != nil)
        // An IPv6 host and an encoded path build their well-known URLs instead of crashing.
        await #expect(throws: MCPError.self) {
            try await MCPAuth.discover(server: URL(string: "http://[::1]:9/m%5Bcp")!, challenge: nil)
        }
        await #expect(throws: MCPError.self) {
            try await MCPAuth.discover(server: URL(string: "http://example.com/mcp")!, challenge: nil)
        }
    }

    @Test func tokenRequestsDoNotFollowRedirects() async throws {
        let rig = try Rig()
        defer { rig.tearDown() }
        var record = Self.record(rig.fake, access: "access-old", expires: nil)
        record.tokenEndpoint = rig.fake.base.appendingPathComponent("auth/moved")

        await #expect(throws: MCPError.self) { try await MCPAuth.refresh(record) }
        #expect(rig.fake.tokens.isEmpty)
    }

    @Test func aResourceMayCarryOnlyTheServersOwnQuery() async throws {
        let rig = try Rig()
        defer { rig.tearDown() }
        let server = try #require(URL(string: rig.fake.resource + "?login"))

        // Hugging Face's shape: the metadata names the server's URL with its query.
        rig.fake.namedResource = rig.fake.resource + "?login"
        #expect(try await MCPAuth.discover(server: server, challenge: nil).resource == rig.fake.resource + "?login")
        rig.fake.namedResource = rig.fake.resource
        #expect(try await MCPAuth.discover(server: server, challenge: nil).resource == rig.fake.resource)
        for named in [rig.fake.resource + "?key=other", rig.fake.base.absoluteString + "/?login"] {
            rig.fake.namedResource = named
            await #expect(throws: MCPError.self) { try await MCPAuth.discover(server: server, challenge: nil) }
        }
        rig.fake.namedResource = rig.fake.resource + "?login"
        await #expect(throws: MCPError.self) {
            try await MCPAuth.discover(server: URL(string: rig.fake.resource)!, challenge: nil)
        }
    }

    @Test func theResourceCarriesNoQuery() {
        let key = "https://MCP.example.com/mcp?key=zq9-demo-value-77#part"
        #expect(MCPAuth.canonicalResource(URL(string: key)!) == "https://mcp.example.com/mcp")
        #expect(MCPAuth.canonicalResource(URL(string: "https://mcp.example.com/")!) == "https://mcp.example.com")
        #expect(MCPAuth.account(URL(string: key)!) == "https://mcp.example.com/mcp")
    }

    @Test func aTokenInALongErrorBodyIsMaskedBeforeTheCut() async throws {
        // The token starts near byte 300: cutting first would leave its head unmasked.
        let rig = try Rig { Self.record($0, access: "access-1", expires: Date().addingTimeInterval(3600)) }
        defer { rig.tearDown() }
        rig.fake.failCalls = true

        let set = await rig.servers.toolSet(trustedOnly: false)
        let result = await LocalTools(workspace: nil, mcp: set).run(
            EngineToolCall(id: "1", name: "web__whoami", argumentsJSON: "{}"))

        #expect(result.text.contains("500"))
        #expect(result.text.contains("xxxx"))  // the body does reach the result
        #expect(!result.text.contains("acce"), "\(result.text.suffix(40))")
    }

    @Test func aRefreshRunningAtSignOutDoesNotBringTheTokensBack() async throws {
        let rig = try Rig { Self.record($0, access: "access-old", expires: Date().addingTimeInterval(-10)) }
        defer { rig.tearDown() }
        rig.fake.refreshDelay = 0.4
        let provider = MCPTokenProvider(server: rig.fake.resource, store: rig.store, onLost: {})

        async let header = provider.authorization()
        try await Task.sleep(for: .milliseconds(150))
        rig.store.delete(rig.fake.resource)  // what Sign out does

        #expect(await header == nil)
        #expect(rig.store.count == 0)
    }

    @Test func signingOutWhileTheBrowserIsOpenKeepsNothing() async throws {
        let rig = try Rig()
        defer { rig.tearDown() }
        _ = await rig.servers.toolSet(trustedOnly: false)
        rig.browser.delay = .milliseconds(400)

        let signIn = Task { await rig.servers.signIn("web") }
        try await Task.sleep(for: .milliseconds(150))
        rig.servers.signOut("web")
        await signIn.value

        #expect(rig.browser.count == 1)
        #expect(rig.fake.tokens.count == 1)  // the code was exchanged; the tokens were dropped
        #expect(rig.store.count == 0)
        #expect(rig.servers.statuses[0].state == .needsSignIn(nil))
        #expect(!rig.servers.statuses[0].signedIn)
    }

    @Test func aSignInWithoutAnEarlierRequestAsksForTheChallenge() async throws {
        // After a restart or a reload no request has seen the 401 yet.
        let rig = try Rig()
        defer { rig.tearDown() }

        await rig.servers.signIn("web")

        #expect(rig.servers.statuses[0].state == .connected(tools: 1))
        #expect(rig.fake.authorize["scope"] == "read")
    }
}
