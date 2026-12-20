import Foundation
@testable import Feynt
@testable import FeyntAgent

/// A loopback HTTP server for tests, on Feynt's own HTTPServer: `route` answers each
/// request, and every request is recorded.
final class TestHTTPServer: @unchecked Sendable {
    struct Reply {
        var status = 200
        var contentType = "application/json"
        var body = Data()
        var headers: [String: String] = [:]

        static func json(_ object: Any, status: Int = 200, headers: [String: String] = [:]) -> Reply {
            Reply(
                status: status, body: (try? JSONSerialization.data(withJSONObject: object)) ?? Data(),
                headers: headers)
        }
    }

    let port: UInt16
    private let server: HTTPServer
    private let lock = NSLock()
    private var seen: [HTTPRequest] = []

    var requests: [HTTPRequest] { lock.withLock { seen } }
    var base: URL { URL(string: "http://127.0.0.1:\(port)")! }

    init(_ route: @escaping @Sendable (HTTPRequest) -> Reply) throws {
        var box: TestHTTPServer?
        server = HTTPServer { request, responder in
            box?.record(request)
            let reply = route(request)
            responder.send(
                status: reply.status, contentType: reply.contentType, body: reply.body,
                headers: reply.headers)
        }
        // A port the kernel just handed out, not a random one: random picks landed in the
        // ephemeral range (49152-65535), where outgoing connections hold ports, and some
        // listeners never bound. NWListener starts on its own queue and start(port:) returns
        // before the port takes connections, so each pick is probed and retried if lost.
        var chosen: UInt16?
        for _ in 0 ..< 5 {
            guard let candidate = MCPAuth.freePort() else { continue }
            try server.start(port: candidate)
            if TestHTTPServer.waitUntilListening(candidate) {
                chosen = candidate
                break
            }
            server.stop()
        }
        guard let chosen else {
            throw NSError(domain: "TestHTTPServer", code: 1, userInfo: [NSLocalizedDescriptionKey: "no port would listen"])
        }
        port = chosen
        box = self
    }

    func stop() { server.stop() }

    /// True once a TCP connect to the port succeeds, within a second.
    private static func waitUntilListening(_ port: UInt16) -> Bool {
        for _ in 0 ..< 200 {
            let socket = Darwin.socket(AF_INET, SOCK_STREAM, 0)
            guard socket >= 0 else { return false }
            var address = sockaddr_in()
            address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            address.sin_family = sa_family_t(AF_INET)
            address.sin_addr.s_addr = inet_addr("127.0.0.1")
            address.sin_port = port.bigEndian
            let connected = withUnsafePointer(to: &address) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    connect(socket, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) == 0
                }
            }
            close(socket)
            if connected { return true }
            usleep(5000)
        }
        return false
    }

    private func record(_ request: HTTPRequest) {
        lock.withLock { seen.append(request) }
    }
}

extension HTTPRequest {
    /// The path without its query.
    var route: String { String(path.split(separator: "?", maxSplits: 1).first ?? "") }

    var query: [String: String] {
        let items = URLComponents(string: "http://x\(path)")?.queryItems ?? []
        return Dictionary(items.map { ($0.name, $0.value ?? "") }, uniquingKeysWith: { _, last in last })
    }

    /// An `application/x-www-form-urlencoded` body as a dictionary.
    var form: [String: String] {
        let text = String(decoding: body, as: UTF8.self)
        let items = URLComponents(string: "http://x/?\(text)")?.queryItems ?? []
        return Dictionary(items.map { ($0.name, $0.value ?? "") }, uniquingKeysWith: { _, last in last })
    }

    var json: [String: Any] {
        (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] ?? [:]
    }
}
