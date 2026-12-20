import CryptoKit
import Foundation
import Security

// OAuth for remote MCP servers, as the MCP authorization spec lays it out: discovery from a
// 401, Dynamic Client Registration, a browser sign-in with PKCE S256 and a state, a loopback
// redirect, and tokens refreshed when they expire.
//
// Credentials - access and refresh tokens, client secrets, codes, verifiers - live only in
// the Keychain record of their server and in the Authorization header of its requests. No
// function here logs them or puts them in an error message: errors name the step and the
// HTTP status, never a request or response body that could carry one.

/// What Feynt keeps for one server, in the Keychain under the server's URL.
package struct MCPAuthRecord: Codable, Sendable, Equatable {
    package var tokenEndpoint: URL
    package var resource: String
    package var clientID: String
    package var clientSecret: String?
    package var accessToken: String
    package var refreshToken: String?
    package var expiresAt: Date?
}

package protocol MCPCredentialStore: Sendable {
    func load(_ server: String) -> MCPAuthRecord?
    func save(_ record: MCPAuthRecord, for server: String) throws
    func delete(_ server: String)
}

/// Generic passwords in the login Keychain: service "Feynt MCP", account = server URL.
package struct KeychainCredentialStore: MCPCredentialStore {
    package var service = "Feynt MCP"

    package init(service: String = "Feynt MCP") { self.service = service }

    package func load(_ server: String) -> MCPAuthRecord? {
        var query = base(server)
        query[kSecReturnData as String] = true
        query[kSecMatchLimit as String] = kSecMatchLimitOne
        var item: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess, let data = item as? Data
        else { return nil }
        return try? JSONDecoder().decode(MCPAuthRecord.self, from: data)
    }

    package func save(_ record: MCPAuthRecord, for server: String) throws {
        let data = try JSONEncoder().encode(record)
        let update = [kSecValueData as String: data] as CFDictionary
        var status = SecItemUpdate(base(server) as CFDictionary, update)
        if status == errSecItemNotFound {
            var item = base(server)
            item[kSecValueData as String] = data
            item[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
            item[kSecAttrLabel as String] = "Feynt MCP sign-in"
            status = SecItemAdd(item as CFDictionary, nil)
        }
        guard status == errSecSuccess else {
            throw MCPError.invalid("the Keychain refused the sign-in (status \(status))")
        }
    }

    package func delete(_ server: String) {
        SecItemDelete(base(server) as CFDictionary)
    }

    private func base(_ server: String) -> [String: Any] {
        [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: server,
        ]
    }
}

/// Where and how a server's authorization server signs Feynt in.
package struct MCPAuthMetadata: Sendable, Equatable {
    package let authorizationEndpoint: URL
    package let tokenEndpoint: URL
    package let registrationEndpoint: URL?
    package let scopes: [String]
    /// The server may take a public client, one without a secret.
    package let acceptsPublicClient: Bool
    /// The `resource` every authorization and token request names: the server's canonical
    /// URL, or the less specific one its metadata names.
    package let resource: String
}

package enum MCPAuth {
    package static let signInTimeout = 300

    // MARK: - Discovery

    /// The session OAuth requests use: nothing on disk, no cookies kept between requests.
    package static let session = URLSession(configuration: .ephemeral)

    /// The authorization server behind `server`, from its 401's WWW-Authenticate header,
    /// its protected resource metadata and its authorization server metadata. Without a
    /// challenge from an earlier request - after a restart, a reload or a sign-out - it asks
    /// the server for a fresh one.
    package static func discover(server: URL, challenge: String?, session: URLSession = session) async throws
        -> MCPAuthMetadata
    {
        // Plain http only for a server on this machine, and then only to this machine: a
        // remote server must not send Feynt or the browser to a local service.
        let local = isLoopback(server)
        guard secure(server, local: local) != nil, let canonical = canonicalResource(server),
            let origin = wellKnown(server, "")
        else { throw MCPError.invalid("a sign-in needs an https server URL") }
        var challenge = challenge
        if challenge == nil { challenge = await probe(server, session: session) }
        let parameters = challenge.map(Self.parameters) ?? [:]

        var resourceURLs: [URL] = []
        if let found = parameters["resource_metadata"],
            let url = URL(string: found).flatMap({ secure($0, local: local) })
        {
            resourceURLs.append(url)
        }
        let path = percentEncodedPath(server)
        if !path.isEmpty, let url = wellKnown(server, "/.well-known/oauth-protected-resource" + path) {
            resourceURLs.append(url)
        }
        if let url = wellKnown(server, "/.well-known/oauth-protected-resource") { resourceURLs.append(url) }
        var resourceMetadata: [String: Any]?
        for url in resourceURLs {
            if let found = await json(url, session: session) {
                resourceMetadata = found
                break
            }
        }

        // RFC 9728: the metadata names its resource. It may name it less specifically - the
        // origin for a server at /mcp - but never another one.
        var resource = canonical
        if let resourceMetadata {
            let query = URLComponents(url: server, resolvingAgainstBaseURL: false)?.percentEncodedQuery
            guard let named = resourceMetadata["resource"] as? String, covers(named, canonical, query: query) else {
                throw MCPError.invalid("the server's metadata names another resource")
            }
            resource = named
        }
        var issuer = origin
        if let named = (resourceMetadata?["authorization_servers"] as? [String])?.first {
            guard let url = URL(string: named).flatMap({ secure($0, local: local) }) else {
                throw MCPError.invalid("the authorization server is not an https URL")
            }
            issuer = url
        }
        // The MCP spec's order: path insertion for OAuth, then for OpenID, then OpenID appended.
        let issuerPath = percentEncodedPath(issuer)
        let candidates = [
            wellKnown(issuer, "/.well-known/oauth-authorization-server" + issuerPath),
            wellKnown(issuer, "/.well-known/openid-configuration" + issuerPath),
            issuerPath.isEmpty ? nil : wellKnown(issuer, issuerPath + "/.well-known/openid-configuration"),
        ].compactMap { $0 }
        for url in candidates {
            guard let metadata = await json(url, session: session),
                let authorizeText = metadata["authorization_endpoint"] as? String,
                let tokenText = metadata["token_endpoint"] as? String
            else { continue }
            // RFC 8414: the metadata names the issuer it was fetched for.
            guard let named = (metadata["issuer"] as? String).flatMap(URL.init(string:)), sameIssuer(named, issuer)
            else { throw MCPError.invalid("the authorization server's metadata names another issuer") }
            // The browser opens the authorization endpoint and codes, verifiers and tokens go
            // to the others: https only, never another scheme.
            let registrationText = metadata["registration_endpoint"] as? String
            guard let authorize = URL(string: authorizeText).flatMap({ secure($0, local: local) }),
                let token = URL(string: tokenText).flatMap({ secure($0, local: local) }),
                registrationText.map({ URL(string: $0).flatMap { secure($0, local: local) } != nil }) ?? true
            else { throw MCPError.invalid("the authorization server's endpoints are not https URLs") }
            // MCP: without code_challenge_methods_supported the server does not support PKCE.
            guard let challenges = metadata["code_challenge_methods_supported"] as? [String],
                challenges.contains("S256")
            else { throw MCPError.invalid("the authorization server does not support PKCE S256") }
            // The challenge's scope is what the server asks for; scopes_supported only stands in.
            let scopes: [String]
            if let scope = parameters["scope"] {
                scopes = scope.split(separator: " ").map(String.init)
            } else {
                scopes = resourceMetadata?["scopes_supported"] as? [String] ?? []
            }
            let methods = metadata["token_endpoint_auth_methods_supported"] as? [String]
            return MCPAuthMetadata(
                authorizationEndpoint: authorize, tokenEndpoint: token,
                registrationEndpoint: registrationText.flatMap(URL.init(string:)),
                scopes: scopes, acceptsPublicClient: methods?.contains("none") ?? true, resource: resource)
        }
        throw MCPError.invalid("no OAuth metadata found for \(issuer.host ?? "the server")")
    }

    /// A fresh 401 for its WWW-Authenticate header: an initialize sent without a token.
    private static func probe(_ server: URL, session: URLSession) async -> String? {
        var request = URLRequest(url: server)
        request.httpMethod = "POST"
        request.timeoutInterval = 15
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("application/json, text/event-stream", forHTTPHeaderField: "Accept")
        request.httpBody = Data(
            #"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"Feynt","version":"0"}}}"#
                .utf8)
        guard let (_, response) = try? await session.data(for: request, delegate: RedirectPolicy.shared),
            let http = response as? HTTPURLResponse, http.statusCode == 401
        else { return nil }
        return http.value(forHTTPHeaderField: "WWW-Authenticate")
    }

    /// The server's URL as the `resource` of its tokens and the account of its Keychain
    /// record: no query, which may hold an API key, and no fragment.
    package static func canonicalResource(_ server: URL) -> String? {
        guard var components = URLComponents(url: server, resolvingAgainstBaseURL: false),
            components.host?.isEmpty == false
        else { return nil }
        components.query = nil
        components.fragment = nil
        components.user = nil
        components.password = nil
        components.scheme = components.scheme?.lowercased()
        components.host = components.host?.lowercased()
        if components.path == "/" { components.path = "" }
        return components.string
    }

    /// The Keychain account of `server`'s sign-in.
    package static func account(_ server: URL) -> String {
        canonicalResource(server) ?? server.absoluteString
    }

    /// `url` when it is https, or plain http to this machine when `local` - the server
    /// itself is on this machine. nil for any other scheme or host.
    package static func secure(_ url: URL, local: Bool) -> URL? {
        guard let host = url.host, !host.isEmpty else { return nil }
        switch url.scheme?.lowercased() {
        case "https": return url
        case "http": return local && isLoopback(url) ? url : nil
        default: return nil
        }
    }

    package static func isLoopback(_ url: URL) -> Bool {
        ["127.0.0.1", "localhost", "::1", "[::1]"].contains(url.host?.lowercased() ?? "")
    }

    /// `base`'s scheme, host and port with `path`, which is already percent-encoded; nil if
    /// that makes no URL. URLComponents keeps an IPv6 host's brackets, joined strings do not.
    private static func wellKnown(_ base: URL, _ path: String) -> URL? {
        guard var components = URLComponents(url: base, resolvingAgainstBaseURL: false) else { return nil }
        components.query = nil
        components.fragment = nil
        components.user = nil
        components.password = nil
        components.percentEncodedPath = path
        return components.url
    }

    private static func percentEncodedPath(_ url: URL) -> String {
        let path = URLComponents(url: url, resolvingAgainstBaseURL: false)?.percentEncodedPath ?? ""
        return path == "/" ? "" : path
    }

    /// The metadata's `resource` names the same origin as `canonical` and a path at or
    /// above its path, with no fragment or user. A query only as the server's own URL has
    /// it, on the same path - the server naming itself, as Hugging Face's `/mcp?login` does.
    private static func covers(_ named: String, _ canonical: String, query: String?) -> Bool {
        guard let outer = URLComponents(string: named), let inner = URLComponents(string: canonical),
            outer.fragment == nil, outer.user == nil, outer.password == nil, sameOrigin(outer, inner)
        else { return false }
        let outerPath = outer.percentEncodedPath.split(separator: "/")
        let innerPath = inner.percentEncodedPath.split(separator: "/")
        if let namedQuery = outer.percentEncodedQuery {
            return namedQuery == query && outerPath == innerPath
        }
        return outerPath.count <= innerPath.count && Array(innerPath.prefix(outerPath.count)) == outerPath
    }

    /// Scheme and host compared without case, a missing port as the scheme's default.
    private static func sameOrigin(_ first: URLComponents, _ second: URLComponents) -> Bool {
        func port(_ components: URLComponents) -> Int? {
            components.port ?? ["https": 443, "http": 80][components.scheme?.lowercased() ?? ""]
        }
        return first.scheme?.lowercased() == second.scheme?.lowercased()
            && first.host?.lowercased() == second.host?.lowercased() && port(first) == port(second)
    }

    /// RFC 8414 compares issuers exactly; the case of scheme and host and a trailing slash
    /// are let go, the path's case is not.
    private static func sameIssuer(_ named: URL, _ issuer: URL) -> Bool {
        guard let first = URLComponents(url: named, resolvingAgainstBaseURL: false),
            let second = URLComponents(url: issuer, resolvingAgainstBaseURL: false),
            first.query == nil, first.fragment == nil, sameOrigin(first, second)
        else { return false }
        func trimmed(_ path: String) -> String {
            var path = path
            while path.hasSuffix("/") { path.removeLast() }
            return path
        }
        return trimmed(first.percentEncodedPath) == trimmed(second.percentEncodedPath)
    }

    // MARK: - Sign-in

    /// The browser sign-in: register, send the user to the authorization endpoint, take the
    /// code on a loopback redirect and exchange it. Returns the record to keep; the caller
    /// stores it only if the sign-in still stands - the user may have signed out meanwhile.
    /// Only Settings calls this - a request never starts a sign-in.
    package static func signIn(
        metadata: MCPAuthMetadata, openBrowser: @escaping @Sendable (URL) -> Void,
        timeout: Int = signInTimeout, session: URLSession = session
    ) async throws -> MCPAuthRecord {
        guard let port = freePort() else { throw MCPError.invalid("no free port for the sign-in callback") }
        let redirect = "http://127.0.0.1:\(port)/callback"
        let state = try random(16)
        let callback = Callback(expectedState: state)
        let listener = HTTPServer { request, responder in
            let page = callback.handle(request)
            responder.send(
                status: page.status, contentType: "text/html; charset=utf-8", body: Data(page.html.utf8))
        }
        try listener.start(port: port)
        defer { listener.stop() }

        let client = try await register(metadata: metadata, redirect: redirect, session: session)
        let verifier = try random(32)
        let challenge = Data(SHA256.hash(data: Data(verifier.utf8))).base64URL
        guard var components = URLComponents(url: metadata.authorizationEndpoint, resolvingAgainstBaseURL: false)
        else { throw MCPError.invalid("bad authorization endpoint") }
        var items = components.queryItems ?? []
        items += [
            URLQueryItem(name: "response_type", value: "code"),
            URLQueryItem(name: "client_id", value: client.id),
            URLQueryItem(name: "redirect_uri", value: redirect),
            URLQueryItem(name: "code_challenge", value: challenge),
            URLQueryItem(name: "code_challenge_method", value: "S256"),
            URLQueryItem(name: "state", value: state),
            URLQueryItem(name: "resource", value: metadata.resource),
        ]
        if !metadata.scopes.isEmpty {
            items.append(URLQueryItem(name: "scope", value: metadata.scopes.joined(separator: " ")))
        }
        components.queryItems = items
        guard let authorize = components.url else { throw MCPError.invalid("bad authorization endpoint") }
        openBrowser(authorize)

        let code = try await callback.wait(seconds: timeout)
        var form = [
            "grant_type": "authorization_code", "code": code, "redirect_uri": redirect,
            "client_id": client.id, "code_verifier": verifier, "resource": metadata.resource,
        ]
        if let secret = client.secret { form["client_secret"] = secret }
        let tokens = try await post(form, to: metadata.tokenEndpoint, step: "the token exchange", session: session)
        guard let access = tokens["access_token"] as? String, !access.isEmpty else {
            throw MCPError.invalid("the token exchange returned no access token")
        }
        return MCPAuthRecord(
            tokenEndpoint: metadata.tokenEndpoint, resource: metadata.resource, clientID: client.id,
            clientSecret: client.secret, accessToken: access, refreshToken: nonEmpty(tokens["refresh_token"]),
            expiresAt: expiry(tokens))
    }

    /// A new access token from the refresh token; the server may also rotate the refresh
    /// token. Throws `MCPAuthRejected` when the authorization server refuses the grant.
    package static func refresh(_ record: MCPAuthRecord, session: URLSession = session) async throws -> MCPAuthRecord {
        guard let refreshToken = record.refreshToken else { throw MCPAuthRejected(message: "no refresh token") }
        var form = [
            "grant_type": "refresh_token", "refresh_token": refreshToken, "client_id": record.clientID,
            "resource": record.resource,
        ]
        if let secret = record.clientSecret { form["client_secret"] = secret }
        let tokens = try await post(form, to: record.tokenEndpoint, step: "the token refresh", session: session)
        guard let access = tokens["access_token"] as? String, !access.isEmpty else {
            throw MCPError.invalid("the token refresh returned no access token")
        }
        var renewed = record
        renewed.accessToken = access
        renewed.refreshToken = nonEmpty(tokens["refresh_token"]) ?? refreshToken
        renewed.expiresAt = expiry(tokens)
        return renewed
    }

    private static func register(metadata: MCPAuthMetadata, redirect: String, session: URLSession) async throws
        -> (id: String, secret: String?)
    {
        guard let endpoint = metadata.registrationEndpoint else {
            throw MCPError.invalid("the server offers no client registration, so Feynt cannot sign in to it")
        }
        let body: [String: Any] = [
            "client_name": "Feynt", "redirect_uris": [redirect],
            "grant_types": ["authorization_code", "refresh_token"], "response_types": ["code"],
            "token_endpoint_auth_method": metadata.acceptsPublicClient ? "none" : "client_secret_post",
        ]
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.timeoutInterval = 20
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await session.data(for: request, delegate: RedirectPolicy.shared)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
        guard (200 ..< 300).contains(status), let id = object["client_id"] as? String, !id.isEmpty else {
            throw MCPError.invalid("the client registration failed (HTTP \(status)\(oauthError(object)))")
        }
        return (id, object["client_secret"] as? String)
    }

    // MARK: - Helpers

    private static func post(_ form: [String: String], to url: URL, step: String, session: URLSession)
        async throws -> [String: Any]
    {
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 20
        request.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        request.httpBody = Data(
            form.sorted { $0.key < $1.key }.map { "\(encode($0.key))=\(encode($0.value))" }
                .joined(separator: "&").utf8)
        let (data, response) = try await session.data(for: request, delegate: RedirectPolicy.shared)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
        guard (200 ..< 300).contains(status) else {
            let message = "\(step) failed (HTTP \(status)\(oauthError(object)))"
            // 400 and 401 are the OAuth error answers: the grant or the client is refused.
            // Anything else - a 5xx, a 429 - may pass.
            if status == 400 || status == 401 { throw MCPAuthRejected(message: message) }
            throw MCPError.invalid(message)
        }
        return object
    }

    /// The `error` code of an OAuth error response - a fixed word such as `invalid_grant`,
    /// never a description, which a server could fill with anything.
    private static func oauthError(_ object: [String: Any]) -> String {
        guard let code = object["error"] as? String,
            code.allSatisfy({ $0.isLetter || $0 == "_" }), code.count <= 40
        else { return "" }
        return ", \(code)"
    }

    /// The token's lifetime; a value that is no positive finite number counts as none.
    private static func expiry(_ tokens: [String: Any]) -> Date? {
        let value = tokens["expires_in"]
        let seconds = (value as? NSNumber).flatMap { CFGetTypeID($0) == CFBooleanGetTypeID() ? nil : $0.doubleValue }
            ?? (value as? String).flatMap(Double.init)
        guard let seconds, seconds.isFinite, seconds > 0 else { return nil }
        return Date().addingTimeInterval(seconds)
    }

    private static func nonEmpty(_ value: Any?) -> String? {
        (value as? String).flatMap { $0.isEmpty ? nil : $0 }
    }

    private static func json(_ url: URL, session: URLSession) async -> [String: Any]? {
        var request = URLRequest(url: url)
        request.timeoutInterval = 15
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        guard let (data, response) = try? await session.data(for: request, delegate: RedirectPolicy.shared),
            (response as? HTTPURLResponse)?.statusCode == 200
        else { return nil }
        return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    }

    package static func parameter(_ name: String, in challenge: String) -> String? {
        parameters(challenge)[name.lowercased()]
    }

    /// The auth-params of a WWW-Authenticate header, names lowercased (RFC 9110 11.2): a
    /// `name=token` or `name="quoted"` list after the scheme. A name inside a quoted value -
    /// `scope=` in a resource_metadata URL's query - is not a parameter. First one wins.
    package static func parameters(_ challenge: String) -> [String: String] {
        let characters = Array(challenge)
        var result: [String: String] = [:]
        var index = 0
        while index < characters.count, !characters[index].isWhitespace { index += 1 }  // the scheme
        while index < characters.count {
            while index < characters.count, characters[index].isWhitespace || characters[index] == "," {
                index += 1
            }
            var name = ""
            while index < characters.count, characters[index] != "=", characters[index] != ",",
                !characters[index].isWhitespace
            {
                name.append(characters[index])
                index += 1
            }
            while index < characters.count, characters[index].isWhitespace { index += 1 }
            // A bare word - another scheme or a token68 - has no value.
            guard index < characters.count, characters[index] == "=" else { continue }
            index += 1
            while index < characters.count, characters[index].isWhitespace { index += 1 }
            var value = ""
            if index < characters.count, characters[index] == "\"" {
                index += 1
                while index < characters.count, characters[index] != "\"" {
                    if characters[index] == "\\", index + 1 < characters.count { index += 1 }
                    value.append(characters[index])
                    index += 1
                }
                index += 1
            } else {
                while index < characters.count, characters[index] != ",", !characters[index].isWhitespace {
                    value.append(characters[index])
                    index += 1
                }
            }
            let key = name.lowercased()
            if !key.isEmpty, result[key] == nil { result[key] = value }
        }
        return result
    }

    private static func encode(_ text: String) -> String {
        var allowed = CharacterSet.alphanumerics
        allowed.insert(charactersIn: "-._~")
        return text.addingPercentEncoding(withAllowedCharacters: allowed) ?? text
    }

    /// `count` random bytes as base64url, from the system's secure generator.
    package static func random(_ count: Int) throws -> String {
        var bytes = [UInt8](repeating: 0, count: count)
        guard SecRandomCopyBytes(kSecRandomDefault, count, &bytes) == errSecSuccess else {
            throw MCPError.invalid("the system's random generator failed")
        }
        return Data(bytes).base64URL
    }

    /// A port the system says is free right now, for the loopback listener.
    package static func freePort() -> UInt16? {
        let socket = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard socket >= 0 else { return nil }
        defer { close(socket) }
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        address.sin_port = 0
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        let bound = withUnsafeMutablePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(socket, $0, length) == 0 && getsockname(socket, $0, &length) == 0
            }
        }
        return bound ? UInt16(bigEndian: address.sin_port) : nil
    }

    /// The loopback callback: the first request with the right state or an error ends the
    /// wait; a request with another state ends it too, as a refusal.
    private final class Callback: @unchecked Sendable {
        private let expectedState: String
        private let lock = NSLock()
        private var result: Result<String, Error>?
        private var continuation: CheckedContinuation<String, Error>?

        package init(expectedState: String) { self.expectedState = expectedState }

        package func handle(_ request: HTTPRequest) -> (status: Int, html: String) {
            let route = request.path.split(separator: "?", maxSplits: 1).first.map(String.init) ?? ""
            guard route == "/callback" else { return (404, "<p>Not found.</p>") }
            let items = URLComponents(string: "http://127.0.0.1\(request.path)")?.queryItems ?? []
            let query = Dictionary(items.map { ($0.name, $0.value ?? "") }, uniquingKeysWith: { first, _ in first })
            let outcome: Result<String, Error>
            if query["state"] != expectedState {
                outcome = .failure(MCPError.invalid("the sign-in callback carried the wrong state"))
            } else if let error = query["error"] {
                let code = error.allSatisfy({ $0.isLetter || $0 == "_" }) ? error : "error"
                outcome = .failure(MCPError.invalid("the sign-in was refused (\(code))"))
            } else if let code = query["code"], !code.isEmpty {
                outcome = .success(code)
            } else {
                outcome = .failure(MCPError.invalid("the sign-in callback carried no code"))
            }
            finish(outcome)
            if case .success = outcome {
                return (200, "<p>Feynt is signed in. You can close this tab.</p>")
            }
            return (400, "<p>The sign-in did not complete. Feynt's Settings show why.</p>")
        }

        package func wait(seconds: Int) async throws -> String {
            let timer = Task { [weak self] in
                try? await Task.sleep(for: .seconds(seconds))
                guard !Task.isCancelled else { return }
                self?.finish(.failure(MCPError.invalid("no sign-in within \(seconds / 60) minutes")))
            }
            defer { timer.cancel() }
            return try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { continuation in
                    let ready: Result<String, Error>? = lock.withLock {
                        if let result { return result }
                        self.continuation = continuation
                        return nil
                    }
                    if let ready { continuation.resume(with: ready) }
                }
            } onCancel: {
                self.finish(.failure(CancellationError()))
            }
        }

        private func finish(_ outcome: Result<String, Error>) {
            let waiting: CheckedContinuation<String, Error>? = lock.withLock {
                guard result == nil else { return nil }
                result = outcome
                defer { continuation = nil }
                return continuation
            }
            waiting?.resume(with: outcome)
        }
    }
}

/// The token endpoint refused the grant or the client (HTTP 400 or 401): the sign-in is gone.
package struct MCPAuthRejected: LocalizedError {
    package let message: String
    package var errorDescription: String? { message }
}

/// Token and registration requests carry codes, verifiers, refresh tokens and secrets, so
/// they never follow a redirect - a 307 would send the body on. Discovery follows one only
/// to another https URL, or from this machine to this machine.
private final class RedirectPolicy: NSObject, URLSessionTaskDelegate, Sendable {
    package static let shared = RedirectPolicy()

    package func urlSession(
        _ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        let local = task.originalRequest?.url.map(MCPAuth.isLoopback) ?? false
        let follow = task.originalRequest?.httpMethod == "GET"
            && request.url.flatMap { MCPAuth.secure($0, local: local) } != nil
        completionHandler(follow ? request : nil)
    }
}

/// The Authorization header for one server's requests: the stored access token, refreshed
/// within a minute of its expiry or when the server rejects it.
///
/// Requests run in parallel, and a public client's refresh token is rotated on every use:
/// two refreshes from the same token would see the second one refused and the sign-in lost.
/// So one refresh runs at a time and every request that needs it waits for that one.
package actor MCPTokenProvider {
    package static let refreshMargin: TimeInterval = 60

    private let server: String
    private let store: any MCPCredentialStore
    private let session: URLSession
    private let onLost: @Sendable () -> Void
    private var renewal: Task<Result<MCPAuthRecord, Error>, Never>?

    package init(
        server: String, store: any MCPCredentialStore, session: URLSession = MCPAuth.session,
        onLost: @escaping @Sendable () -> Void
    ) {
        self.server = server
        self.store = store
        self.session = session
        self.onLost = onLost
    }

    /// `Bearer <token>`, or nil when the server has no sign-in.
    package func authorization() async -> String? {
        guard let record = store.load(server) else { return nil }
        guard let expiry = record.expiresAt, expiry.timeIntervalSinceNow < Self.refreshMargin,
            record.refreshToken != nil
        else { return Self.header(record) }
        switch await renew(record) {
        case .success(let renewed): return Self.header(renewed)
        // A refresh that failed for a passing reason leaves the old token to try.
        case .failure(let error): return error is MCPAuthRejected ? nil : Self.header(record)
        }
    }

    /// The server answered 401 to a request sent with `sent`. True: send it again with the
    /// stored token, which another request may already have renewed. False: no sign-in is
    /// left. Throws when the refresh failed for a passing reason - the network, a 5xx - and
    /// the sign-in is kept.
    package func rejected(sent: String?) async throws -> Bool {
        guard let record = store.load(server) else { return false }
        if sent != Self.header(record) { return true }
        switch await renew(record) {
        case .success: return true
        case .failure(let error):
            if error is MCPAuthRejected { return false }
            throw error
        }
    }

    /// Refreshes `current`, the stored record, or waits for the refresh already running.
    private func renew(_ current: MCPAuthRecord) async -> Result<MCPAuthRecord, Error> {
        if let renewal { return await renewal.value }
        let (store, server, session) = (self.store, self.server, self.session)
        let task = Task { () -> Result<MCPAuthRecord, Error> in
            do {
                let renewed = try await MCPAuth.refresh(current, session: session)
                // Signed out, or signed in anew, while the refresh ran: that stands, not this.
                let stored = store.load(server)
                guard stored?.accessToken == current.accessToken else {
                    return stored.map { .success($0) } ?? .failure(MCPAuthRejected(message: "the sign-in was removed"))
                }
                try store.save(renewed, for: server)
                return .success(renewed)
            } catch {
                return .failure(error)
            }
        }
        renewal = task
        let result = await task.value
        renewal = nil
        // Removed only when refused, and only if no new sign-in replaced it meanwhile.
        if case .failure(let error) = result, error is MCPAuthRejected,
            store.load(server)?.accessToken == current.accessToken
        {
            store.delete(server)
            onLost()
        }
        return result
    }

    private static func header(_ record: MCPAuthRecord) -> String { "Bearer \(record.accessToken)" }
}

extension Data {
    package var base64URL: String {
        base64EncodedString().replacingOccurrences(of: "+", with: "-").replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
    }
}
