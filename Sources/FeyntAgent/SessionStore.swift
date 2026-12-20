import Foundation

// @s5d:component comp.agent-harness

/// Conversations kept on disk so `feynt --resume` can continue one: one JSON file per
/// session under `~/.feynt/sessions/<folder>/`, written after every turn.
public struct SessionStore: Sendable {
    public let directory: URL

    public init(folder: URL, home: URL = FeyntHome.user) {
        let key = folder.standardizedFileURL.path.replacingOccurrences(of: "/", with: "-")
        directory = home.appendingPathComponent("sessions", isDirectory: true).appendingPathComponent(key, isDirectory: true)
    }

    public static func newID(now: Date = Date()) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        return formatter.string(from: now) + "-" + UUID().uuidString.prefix(4).lowercased()
    }

    public struct Missing: LocalizedError {
        let what: String
        public var errorDescription: String? { what }
    }

    /// Everything after the system prompt: a resumed session gets the system prompt of the
    /// `feynt` that resumes it.
    public func save(id: String, messages: [[String: Any]]) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let body: [String: Any] = ["id": id, "messages": Array(messages.drop { $0["role"] as? String == "system" })]
        let data = try JSONSerialization.data(withJSONObject: body, options: [.sortedKeys])
        try data.write(to: file(id), options: .atomic)
    }

    public func load(id: String) throws -> [[String: Any]] {
        guard let data = FileManager.default.contents(atPath: file(id).path) else {
            throw Missing(what: "no session \(id) for this folder")
        }
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
            let messages = root["messages"] as? [[String: Any]]
        else { throw Missing(what: "the session file \(file(id).path) cannot be read") }
        return messages
    }

    /// The sessions of this folder, the latest first.
    public func list() -> [(id: String, modified: Date)] {
        let urls = (try? FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: [.contentModificationDateKey])) ?? []
        return urls.filter { $0.pathExtension == "json" }.map { url in
            let modified = (try? url.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate
            return (url.deletingPathExtension().lastPathComponent, modified ?? .distantPast)
        }.sorted { $0.modified > $1.modified }
    }

    public func latest() -> String? { list().first?.id }

    private func file(_ id: String) -> URL {
        // An id is a file name, never a path.
        directory.appendingPathComponent(id.replacingOccurrences(of: "/", with: "_") + ".json")
    }
}
