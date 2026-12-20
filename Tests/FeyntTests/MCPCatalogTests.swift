import Foundation
import Testing
@testable import Feynt
@testable import FeyntAgent

// The catalog: the MCP Registry filtered to vendors' own servers, and adding one to
// mcp.json without touching the rest of the file. Acceptance ids from feat.feynt.mcp-catalog
// (use case uc.mcp-catalog).

private func registryItem(
    _ name: String, remotes: [[String: Any]], title: String? = nil, status: String = "active",
    latest: Bool = true
) -> [String: Any] {
    var server: [String: Any] = ["name": name, "description": "About \(name)", "version": "1.0.0", "remotes": remotes]
    if let title { server["title"] = title }
    return [
        "server": server,
        "_meta": ["io.modelcontextprotocol.registry/official": ["status": status, "isLatest": latest]],
    ]
}

private func remote(_ url: String, type: String = "streamable-http", headers: [[String: Any]] = []) -> [String: Any] {
    ["type": type, "url": url, "headers": headers]
}

private let notionPage: [String: Any] = [
    "servers": [
        registryItem("com.notion/mcp", remotes: [remote("https://mcp.notion.com/sse", type: "sse"), remote("https://mcp.notion.com/mcp")], title: "Notion"),
        registryItem("ai.example/notion-proxy", remotes: [remote("https://proxy.other.com/notion/mcp")]),
        registryItem("io.github.someone/notion", remotes: [remote("https://someone.github.io/mcp")]),
        registryItem("com.oldnotion/mcp", remotes: [remote("https://mcp.oldnotion.com/mcp")], status: "deprecated"),
        registryItem("com.region/notion", remotes: [remote("https://{region}.region.com/mcp")]),
        registryItem("com.keyed/notion", remotes: [remote("https://api.keyed.com/mcp", headers: [["name": "X-API-Key", "isRequired": true, "isSecret": true]])]),
    ],
    "metadata": ["count": 6],
]

private struct ConfigSandbox {
    let root: URL
    var config: URL { root.appendingPathComponent("mcp.json") }

    init() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("feynt-catalog-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    func remove() { try? FileManager.default.removeItem(at: root) }
}

@Suite(.serialized) @MainActor struct MCPCatalogTests {

    // MARK: - The vendor filter

    @Test func onlyTheVendorsOwnActiveRemotesAreListed() throws {
        let page = try MCPCatalog.page(JSONSerialization.data(withJSONObject: notionPage))
        #expect(page.entries.map(\.registryName) == ["com.notion/mcp", "com.keyed/notion"])
        let notion = try #require(page.entries.first)
        #expect(notion.serverURL == URL(string: "https://mcp.notion.com/mcp"))
        #expect(notion.domain == "notion.com")
        #expect(notion.title == "Notion")
        #expect(notion.suggestedName == "notion")
        #expect(page.entries[1].requiredHeaders == ["X-API-Key"])
        #expect(page.entries[1].title == "com.keyed/notion")
    }

    @Test func hostTricksDoNotPassTheFilter() {
        // Each URL's host reads as the namespace's domain only by a trick: userinfo, a
        // backslash Foundation encodes into userinfo, percent-encoded delimiters, a homograph.
        let tricks: [(String, String)] = [
            ("com.notion/a", "https://attacker:pass@mcp.notion.com/mcp"),
            ("com.notion/b", #"https://evil.com\@mcp.notion.com/mcp"#),
            ("com.evil/c", "https://mcp.notion.com%2f.evil.com/mcp"),
            ("com.evil/d", "https://x%40.evil.com/mcp"),
            ("com.nоtion/e", "https://mcp.nоtion.com/mcp"),  // Cyrillic о
            ("io.github/f", "https://someone.github.io/mcp"),
            ("com..notion/g", "https://mcp.notion.com/mcp"),
        ]
        for (name, url) in tricks {
            #expect(MCPCatalog.entry(registryItem(name, remotes: [remote(url)])) == nil, "\(name) \(url)")
        }
        #expect(MCPCatalog.entry(registryItem("com.notion/ok", remotes: [remote("https://MCP.Notion.com/mcp")])) != nil)
    }

    @Test func deploysOnHostingPlatformsAreNotVendors() {
        // Shapes the live registry had: a personal deploy, a quick tunnel, a worker.
        let deploys: [(String, String)] = [
            ("app.vercel.someone/mcp", "https://someone.vercel.app/mcp"),
            ("com.trycloudflare.four-random-words-here/mcp", "https://four-random-words-here.trycloudflare.com/mcp"),
            ("dev.workers.someone.tool/mcp", "https://tool.someone.workers.dev/mcp"),
            ("io.github.someone/mcp", "https://someone.github.io/mcp"),
        ]
        for (name, url) in deploys {
            #expect(MCPCatalog.entry(registryItem(name, remotes: [remote(url)])) == nil, "\(name) \(url)")
        }
        // The platform's own server, on its company domain, stays.
        #expect(MCPCatalog.entry(registryItem("com.vercel/vercel-mcp", remotes: [remote("https://mcp.vercel.com")])) != nil)
    }

    @Test func namesComeFromTheNamespace() {
        let figma = MCPCatalogEntry(
            registryName: "com.figma.mcp/mcp", title: "", description: "", domain: "mcp.figma.com",
            serverURL: URL(string: "https://mcp.figma.com/mcp")!, requiredHeaders: [])
        #expect(figma.suggestedName == "figma")
        #expect(MCPCatalog.domain(ofNamespace: "com.figma.mcp") == "mcp.figma.com")
    }

    @Test func searchReadsEveryPageAndSortsByTitle() async throws {
        let registry = try TestHTTPServer { request in
            let cursor = request.query["cursor"]
            let items: [[String: Any]] = cursor == nil
                ? [registryItem("com.zed/notion", remotes: [remote("https://mcp.zed.com/mcp")], title: "Zed")]
                : [registryItem("com.notion/mcp", remotes: [remote("https://mcp.notion.com/mcp")], title: "Notion")]
            return .json(["servers": items, "metadata": cursor == nil ? ["nextCursor": "p2"] : [:]])
        }
        defer { registry.stop() }

        let found = try await MCPCatalog.search("notion", registry: registry.base)
        #expect(found.map(\.title) == ["Notion", "Zed"])
        #expect(registry.requests.count == 2)
        #expect(registry.requests[0].query["search"] == "notion")
        #expect(registry.requests[0].query["version"] == "latest")
        #expect(try await MCPCatalog.search("no", registry: registry.base).isEmpty)
        #expect(registry.requests.count == 2)
    }

    @Test func s5d_ac_uc_mcp_catalog_registry_error() async throws {
        let failing = LockedFlag()
        let registry = try TestHTTPServer { _ in
            failing.value
                ? TestHTTPServer.Reply(status: 503, body: Data("down".utf8))
                : .json(notionPage)
        }
        defer { registry.stop() }
        let search = MCPCatalogSearch(registry: registry.base)

        await search.run("notion")
        #expect(search.results.count == 2)
        failing.value = true
        await search.run("notion2")
        #expect(search.error == "the MCP Registry answered HTTP 503")
        #expect(search.results.count == 2)
    }

    // MARK: - Adding to mcp.json

    @Test func addingKeepsEveryOtherByte() throws {
        let original = """
            {
                "mcpServers": {
                    "demo": {"command": "python3", "args": ["x.py"]}
                },
                "note": "mine"
            }

            """
        let result = try MCPConfig.adding("notion", url: URL(string: "https://mcp.notion.com/mcp")!, to: Data(original.utf8))
        let expected = """
            {
                "mcpServers": {
                    "demo": {"command": "python3", "args": ["x.py"]},
                    "notion": {"url": "https://mcp.notion.com/mcp"}
                },
                "note": "mine"
            }

            """
        #expect(String(decoding: result.data, as: UTF8.self) == expected)
        #expect(result.name == "notion")
    }

    @Test func addingFollowsACompactFileAndTakesAFreeName() throws {
        let original = #"{"mcpServers": {"notion": {"url": "https://old.example.com/mcp"}}}"#
        let result = try MCPConfig.adding(
            "notion", url: URL(string: "https://mcp.notion.com/mcp")!, headers: ["X-API-Key"], to: Data(original.utf8))
        #expect(String(decoding: result.data, as: UTF8.self)
            == #"{"mcpServers": {"notion": {"url": "https://old.example.com/mcp"}, "notion-2": {"url": "https://mcp.notion.com/mcp", "headers": {"X-API-Key": ""}}}}"#)
        #expect(result.name == "notion-2")
        let servers = try MCPConfig.parse(result.data)
        #expect(servers.map(\.name) == ["notion", "notion-2"])
    }

    @Test func addingToAnEmptyOrMissingFile() throws {
        let fromNothing = try MCPConfig.adding("linear", url: URL(string: "https://mcp.linear.app/mcp")!, to: nil)
        #expect(String(decoding: fromNothing.data, as: UTF8.self)
            == "{\n  \"mcpServers\": {\n    \"linear\": {\"url\": \"https://mcp.linear.app/mcp\"}\n  }\n}\n")
        let noServersKey = try MCPConfig.adding(
            "linear", url: URL(string: "https://mcp.linear.app/mcp")!, to: Data("{\n  \"other\": 1\n}".utf8))
        #expect(try MCPConfig.parse(noServersKey.data).map(\.name) == ["linear"])
        #expect(String(decoding: noServersKey.data, as: UTF8.self).hasPrefix("{\n  \"other\": 1,\n  \"mcpServers\""))
    }

    @Test func addingRefusesAnInvalidFile() {
        #expect(throws: MCPConfig.Failure.self) {
            try MCPConfig.adding("x", url: URL(string: "https://x.com/mcp")!, to: Data("{\"mcpServers\": ".utf8))
        }
    }

    @Test func addingRefusesAFileThatIsNotUTF8() throws {
        // JSONSerialization reads UTF-16, so this file loads - and must not be rewritten.
        let utf16 = try #require(#"{"mcpServers": {"docs": {"url": "https://docs.example.com/mcp"}}}"#.data(using: .utf16))
        #expect(try MCPConfig.parse(utf16).map(\.name) == ["docs"])
        #expect(throws: MCPConfig.Failure.self) {
            try MCPConfig.adding("x", url: URL(string: "https://x.com/mcp")!, to: utf16)
        }
        // Without a BOM, ASCII text in UTF-16 or UTF-32 is valid UTF-8 full of NUL bytes.
        let json = #"{"mcpServers": {}}"#
        for encoding in [String.Encoding.utf16LittleEndian, .utf16BigEndian, .utf32LittleEndian, .utf32BigEndian] {
            let data = try #require(json.data(using: encoding))
            #expect(throws: MCPConfig.Failure.self, "\(encoding)") {
                try MCPConfig.adding("x", url: URL(string: "https://x.com/mcp")!, to: data)
            }
        }
    }

    @Test func s5d_ac_uc_mcp_catalog_browse_add() throws {
        let box = try ConfigSandbox()
        defer { box.remove() }
        let original = "{\n  \"mcpServers\": {\n    \"demo\": {\"command\": \"/usr/bin/false\", \"disabled\": true}\n  }\n}\n"
        try original.write(to: box.config, atomically: true, encoding: .utf8)
        let servers = MCPServers(configURL: box.config, log: { _ in })
        defer { servers.shutdown() }
        let page = try MCPCatalog.page(JSONSerialization.data(withJSONObject: notionPage))
        let notion = try #require(page.entries.first)
        #expect(!servers.hasServer(url: notion.serverURL))

        let name = try servers.add(notion, connect: false)

        #expect(name == "notion")
        let written = try String(contentsOf: box.config, encoding: .utf8)
        #expect(written == "{\n  \"mcpServers\": {\n    \"demo\": {\"command\": \"/usr/bin/false\", \"disabled\": true},\n    \"notion\": {\"url\": \"https://mcp.notion.com/mcp\"}\n  }\n}\n")
        #expect(servers.hasServer(url: notion.serverURL))
        #expect(servers.statuses.map(\.name) == ["demo", "notion"])
        #expect(servers.statuses[1].trusted == false)
    }
}

final class LockedFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var stored = false
    var value: Bool {
        get { lock.withLock { stored } }
        set { lock.withLock { stored = newValue } }
    }
}
