import Foundation

// @s5d:component comp.agent-harness

/// A web search for the model, through a search API the user has set up: the Brave Search
/// API with a key, or a SearXNG instance. Without either, `web_search` is not offered.
///
/// Not a scraped search page: those answer automated clients with 403, and getting past
/// that means pretending to be a browser.
package struct WebSearch: Sendable {
    package enum Provider: Sendable, Equatable {
        case brave(key: String)
        case searxng(base: URL)
    }

    package struct Result: Sendable, Equatable {
        package let title: String
        package let url: String
        package let snippet: String
    }

    package let provider: Provider
    static let maximumResults = 8

    /// `BRAVE_SEARCH_API_KEY`, else `FEYNT_SEARXNG_URL`; nil when neither is set.
    package static func configured(_ environment: [String: String] = ProcessInfo.processInfo.environment) -> WebSearch? {
        if let key = environment["BRAVE_SEARCH_API_KEY"], !key.isEmpty { return WebSearch(provider: .brave(key: key)) }
        if let raw = environment["FEYNT_SEARXNG_URL"], let base = URL(string: raw), base.scheme?.hasPrefix("http") == true {
            return WebSearch(provider: .searxng(base: base))
        }
        return nil
    }

    func request(_ query: String) -> URLRequest {
        var request: URLRequest
        switch provider {
        case .brave(let key):
            var components = URLComponents(string: "https://api.search.brave.com/res/v1/web/search")!
            components.queryItems = [
                URLQueryItem(name: "q", value: query), URLQueryItem(name: "count", value: String(Self.maximumResults)),
            ]
            request = URLRequest(url: components.url!, timeoutInterval: WebFetch.timeout)
            request.setValue(key, forHTTPHeaderField: "X-Subscription-Token")
        case .searxng(let base):
            var components = URLComponents(url: base.appendingPathComponent("search"), resolvingAgainstBaseURL: false)!
            components.queryItems = [URLQueryItem(name: "q", value: query), URLQueryItem(name: "format", value: "json")]
            request = URLRequest(url: components.url!, timeoutInterval: WebFetch.timeout)
        }
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        return request
    }

    package func search(_ query: String, session: URLSession = .shared) async throws -> [Result] {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw WebFetch.Refusal(message: "the query is empty") }
        let (data, response) = try await session.data(for: request(trimmed))
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200 ..< 300).contains(status) else { throw WebFetch.Refusal(message: "the search API answered HTTP \(status)") }
        return try parse(data)
    }

    /// Brave: `web.results[]` with title, url, description. SearXNG: `results[]` with
    /// title, url, content.
    package func parse(_ data: Data) throws -> [Result] {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw WebFetch.Refusal(message: "the search API did not answer with JSON")
        }
        let items: [[String: Any]]
        let snippetKey: String
        switch provider {
        case .brave:
            items = (root["web"] as? [String: Any])?["results"] as? [[String: Any]] ?? []
            snippetKey = "description"
        case .searxng:
            items = root["results"] as? [[String: Any]] ?? []
            snippetKey = "content"
        }
        return items.prefix(Self.maximumResults).compactMap { item in
            guard let url = item["url"] as? String else { return nil }
            return Result(
                title: Self.plain(item["title"] as? String ?? url), url: url,
                snippet: Self.plain(item[snippetKey] as? String ?? ""))
        }
    }

    package static func format(_ results: [Result]) -> String {
        guard !results.isEmpty else { return "No results." }
        return results.enumerated().map { index, result in
            "\(index + 1). \(result.title)\n   \(result.url)" + (result.snippet.isEmpty ? "" : "\n   \(result.snippet)")
        }.joined(separator: "\n")
    }

    /// Brave marks the query words with `<strong>`.
    static func plain(_ text: String) -> String {
        var result = text.replacingOccurrences(of: "<[^>]+>", with: "", options: .regularExpression)
        for (entity, value) in [("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&#39;", "'"), ("&amp;", "&")] {
            result = result.replacingOccurrences(of: entity, with: value)
        }
        return result.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
