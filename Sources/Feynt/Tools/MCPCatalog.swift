import Foundation

/// A vendor's own MCP server, as the MCP Registry lists it.
struct MCPCatalogEntry: Sendable, Identifiable, Equatable {
    /// The registry's name, `com.notion/mcp`.
    let registryName: String
    let title: String
    let description: String
    /// The domain the namespace proves, `notion.com` for `com.notion`.
    let domain: String
    let serverURL: URL
    /// Headers the remote needs, such as an API key; each goes into mcp.json empty.
    let requiredHeaders: [String]

    var id: String { registryName }

    /// The mcp.json key: the namespace's label after the top-level domain, `notion` for
    /// `com.notion`, `figma` for `com.figma.mcp`.
    var suggestedName: String {
        let namespace = registryName.split(separator: "/").first.map(String.init) ?? registryName
        let labels = namespace.split(separator: ".")
        let label = labels.count > 1 ? String(labels[1]) : namespace
        return String(label.unicodeScalars.map { scalar -> Character in
            let allowed = scalar.isASCII
                && (CharacterSet.alphanumerics.contains(scalar) || scalar == "_" || scalar == "-")
            return allowed ? Character(scalar) : "_"
        })
    }
}

/// Search in the official MCP Registry, keeping only the servers vendors run themselves.
///
/// Neither Anthropic nor OpenAI publishes an API for its connector directory; the registry
/// has one. It also holds tens of thousands of entries, most of them wrappers, proxies and
/// abandoned experiments. A namespace such as `com.notion` can only be published by whoever
/// controls notion.com, so a remote on that domain or below it is the vendor's own server -
/// that is the filter.
enum MCPCatalog {
    static let registry = URL(string: "https://registry.modelcontextprotocol.io")!
    static let minimumQuery = 3
    static let pageSize = 100
    static let maximumPages = 3

    /// Hosts that give every customer a subdomain - entries of the Public Suffix List's
    /// private section. A namespace under one proves a deploy, not a vendor: in December 2026
    /// a search for "vercel" found 56 personal vercel.app servers and Vercel's own one, and
    /// "cloudflare" found 23 quick tunnels on trycloudflare.com. `io.github.<user>` is proven
    /// by a GitHub login and lands here as `<user>.github.io`.
    static let hostingPlatforms: Set<String> = [
        "amplifyapp.com", "appspot.com", "azurestaticapps.net", "azurewebsites.net", "bolt.host",
        "cloudfront.net", "deno.dev", "firebaseapp.com", "fly.dev", "github.io", "herokuapp.com",
        "hf.space", "lovable.app", "netlify.app", "ngrok-free.app", "ngrok.app", "ngrok.io",
        "ondigitalocean.app", "onrender.com", "pages.dev", "pythonanywhere.com", "repl.co",
        "replit.app", "replit.dev", "run.app", "supabase.co", "trycloudflare.com", "up.railway.app",
        "val.run", "vercel.app", "web.app", "workers.dev",
    ]

    struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    /// The vendors' servers whose registry name contains `query`, sorted by title.
    static func search(
        _ query: String, registry: URL = registry, session: URLSession = .shared
    ) async throws -> [MCPCatalogEntry] {
        let query = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard query.count >= minimumQuery else { return [] }
        var found: [MCPCatalogEntry] = []
        var seen = Set<String>()
        var cursor: String?
        for _ in 0 ..< maximumPages {
            var components = URLComponents(
                url: registry.appendingPathComponent("v0.1/servers"), resolvingAgainstBaseURL: false)!
            var items = [
                URLQueryItem(name: "search", value: query),
                URLQueryItem(name: "version", value: "latest"),
                URLQueryItem(name: "limit", value: String(pageSize)),
            ]
            if let cursor { items.append(URLQueryItem(name: "cursor", value: cursor)) }
            components.queryItems = items
            var request = URLRequest(url: components.url!)
            request.timeoutInterval = 20
            request.setValue("application/json", forHTTPHeaderField: "Accept")
            let (data, response) = try await session.data(for: request)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            guard status == 200 else {
                throw Failure(message: "the MCP Registry answered HTTP \(status)")
            }
            let page = try page(data)
            for entry in page.entries where seen.insert(entry.registryName).inserted {
                found.append(entry)
            }
            guard let next = page.next, !next.isEmpty else { break }
            cursor = next
        }
        return found.sorted { $0.title.localizedCaseInsensitiveCompare($1.title) == .orderedAscending }
    }

    /// One page of the registry's answer: the entries that pass the filter, and the cursor.
    static func page(_ data: Data) throws -> (entries: [MCPCatalogEntry], next: String?) {
        guard let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
            let servers = root["servers"] as? [[String: Any]]
        else { throw Failure(message: "the MCP Registry's answer is not a server list") }
        let next = (root["metadata"] as? [String: Any])?["nextCursor"] as? String
        return (servers.compactMap(entry), next)
    }

    static func entry(_ item: [String: Any]) -> MCPCatalogEntry? {
        guard let server = item["server"] as? [String: Any],
            let name = server["name"] as? String, let slash = name.firstIndex(of: "/")
        else { return nil }
        let official = (item["_meta"] as? [String: Any])?["io.modelcontextprotocol.registry/official"]
            as? [String: Any]
        guard official?["status"] as? String ?? "active" == "active",
            official?["isLatest"] as? Bool ?? true
        else { return nil }
        let domain = Self.domain(ofNamespace: String(name[..<slash]))
        guard Self.isHostname(domain), domain.contains("."),
            !hostingPlatforms.contains(where: { domain == $0 || domain.hasSuffix("." + $0) })
        else { return nil }

        for remote in server["remotes"] as? [[String: Any]] ?? [] {
            // A host that reads as the vendor's only by a trick - userinfo, percent-encoded
            // delimiters, a backslash Foundation turns into userinfo - is not the vendor's.
            guard remote["type"] as? String == "streamable-http",
                let text = remote["url"] as? String, !text.contains("{"),
                let url = URL(string: text), url.scheme?.lowercased() == "https",
                url.user == nil, url.password == nil,
                let host = url.host?.lowercased(), Self.isHostname(host),
                host == domain || host.hasSuffix("." + domain)
            else { continue }
            let headers = (remote["headers"] as? [[String: Any]] ?? []).compactMap { header -> String? in
                guard header["isRequired"] as? Bool == true else { return nil }
                return header["name"] as? String
            }
            let title = (server["title"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? name
            return MCPCatalogEntry(
                registryName: name, title: title, description: server["description"] as? String ?? "",
                domain: domain, serverURL: url, requiredHeaders: headers)
        }
        return nil
    }

    /// `com.figma.mcp` is `mcp.figma.com`. Empty labels stay, so `com..notion` fails
    /// `isHostname` instead of becoming `notion.com`.
    static func domain(ofNamespace namespace: String) -> String {
        namespace.lowercased().split(separator: ".", omittingEmptySubsequences: false).reversed()
            .joined(separator: ".")
    }

    /// Plain DNS labels of ASCII letters, digits and inner hyphens, 1-63 characters each.
    static func isHostname(_ text: String) -> Bool {
        let labels = text.split(separator: ".", omittingEmptySubsequences: false)
        return !text.isEmpty && labels.allSatisfy { label in
            (1 ... 63).contains(label.count) && label.first != "-" && label.last != "-"
                && label.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-") }
        }
    }
}

/// The catalog sheet's search: debounced, and a failed search keeps the last results.
@MainActor
final class MCPCatalogSearch: ObservableObject {
    @Published private(set) var results: [MCPCatalogEntry] = []
    @Published private(set) var error: String?
    @Published private(set) var searching = false

    static let pause: Duration = .milliseconds(400)

    private let registry: URL
    private var pending: Task<Void, Never>?
    /// Bumped by every keystroke and search: only the latest search may touch the state, so
    /// a cancelled one still unwinding cannot hide the spinner or bring back old results.
    private var generation = 0

    init(registry: URL = MCPCatalog.registry) {
        self.registry = registry
    }

    /// Called on every keystroke: searches once the user has typed three characters and
    /// paused.
    func queryChanged(_ query: String) {
        pending?.cancel()
        generation += 1
        let query = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard query.count >= MCPCatalog.minimumQuery else { return }
        pending = Task { [weak self] in
            try? await Task.sleep(for: Self.pause)
            guard !Task.isCancelled else { return }
            await self?.run(query)
        }
    }

    func run(_ query: String) async {
        generation += 1
        let ticket = generation
        searching = true
        defer { if ticket == generation { searching = false } }
        do {
            let found = try await MCPCatalog.search(query, registry: registry)
            guard ticket == generation else { return }
            results = found
            error = nil
        } catch {
            guard ticket == generation else { return }
            self.error = error.localizedDescription
        }
    }
}
