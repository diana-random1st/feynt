import Foundation

// @s5d:component comp.agent-harness

/// Where the agent's own files live: `~/.feynt` for the user, `.feynt` in a project.
///
/// Its own names on purpose: AGENTS.md, CLAUDE.md and ~/.claude/skills are written for a
/// large cloud model, and a model this size follows them worse than it follows nothing.
public enum FeyntHome {
    public static var user: URL {
        if let override = ProcessInfo.processInfo.environment["FEYNT_HOME"], !override.isEmpty {
            return URL(fileURLWithPath: override, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".feynt", isDirectory: true)
    }

    public static func project(_ root: URL) -> URL { root.appendingPathComponent(".feynt", isDirectory: true) }
}

/// The user's instructions for the agent: FEYNT.md files, read once when a session starts.
public enum ProjectInstructions {
    public static let fileName = "FEYNT.md"
    /// Per file. A file past it is cut, and the model is told so.
    static let limit = 12_000

    /// `~/.feynt/FEYNT.md`, then every FEYNT.md from the repository root down to the folder,
    /// so the nearest one comes last and wins where they disagree. Without a repository only
    /// the folder's own file counts: a parent folder is not this project.
    public static func load(folder: URL, home: URL = FeyntHome.user) -> [(path: String, text: String)] {
        var found: [URL] = [home.appendingPathComponent(fileName)]
        var chain: [URL] = []
        var current = folder.standardizedFileURL
        var top: URL?
        while true {
            chain.append(current)
            if FileManager.default.fileExists(atPath: current.appendingPathComponent(".git").path) {
                top = current
                break
            }
            // Not URL.deletingLastPathComponent: on "/" it gives "/..", and the walk never ends.
            let parent = (current.path as NSString).deletingLastPathComponent
            if parent == current.path || parent.isEmpty { break }
            current = URL(fileURLWithPath: parent, isDirectory: true)
        }
        if top == nil { chain = [folder.standardizedFileURL] }
        found += chain.reversed().map { $0.appendingPathComponent(fileName) }
        var seen: Set<String> = []
        return found.compactMap { url in
            let real = url.resolvingSymlinksInPath().path
            guard seen.insert(real).inserted,
                let data = FileManager.default.contents(atPath: real), let text = String(data: data, encoding: .utf8)
            else { return nil }
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return nil }
            let kept = trimmed.count > limit
                ? String(trimmed.prefix(limit)) + "\n[... the rest of this file was cut ...]" : trimmed
            return (url.path, kept)
        }
    }
}

/// A SKILL.md: instructions the model loads by name when a task needs them.
public struct Skill: Sendable, Equatable {
    public let name: String
    public let description: String
    public let file: URL

    /// The body without its front matter.
    public func body() throws -> String {
        let text = try String(contentsOf: file, encoding: .utf8)
        return Skill.parse(text).body
    }

    /// `---` front matter with `name:` and `description:`, then the body.
    static func parse(_ text: String) -> (fields: [String: String], body: String) {
        let lines = text.components(separatedBy: "\n")
        guard lines.first?.trimmingCharacters(in: .whitespaces) == "---",
            let end = lines.dropFirst().firstIndex(where: { $0.trimmingCharacters(in: .whitespaces) == "---" })
        else { return ([:], text) }
        var fields: [String: String] = [:]
        for line in lines[1 ..< end] {
            guard let colon = line.firstIndex(of: ":") else { continue }
            let key = line[..<colon].trimmingCharacters(in: .whitespaces)
            var value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
            if value.count >= 2, let first = value.first, first == "\"" || first == "'", value.last == first {
                value = String(value.dropFirst().dropLast())
            }
            fields[key] = value
        }
        return (fields, lines[(end + 1)...].joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines))
    }
}

public enum SkillCatalog {
    /// What a skill's description may take in the prompt; the body is loaded on demand.
    static let descriptionLimit = 300

    /// `<dir>/<skill>/SKILL.md` under `~/.feynt/skills`, then under the project's
    /// `.feynt/skills`; a project skill replaces a user skill of the same name.
    public static func load(folder: URL, home: URL = FeyntHome.user) -> [Skill] {
        var byName: [String: Skill] = [:]
        for base in [home.appendingPathComponent("skills"), FeyntHome.project(folder).appendingPathComponent("skills")] {
            guard let entries = try? FileManager.default.contentsOfDirectory(
                at: base, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
            else { continue }
            for entry in entries {
                let file = entry.appendingPathComponent("SKILL.md")
                guard let text = try? String(contentsOf: file, encoding: .utf8) else { continue }
                let fields = Skill.parse(text).fields
                let name = fields["name"].flatMap { $0.isEmpty ? nil : $0 } ?? entry.lastPathComponent
                let description = String((fields["description"] ?? "").prefix(descriptionLimit))
                byName[name] = Skill(name: name, description: description, file: file)
            }
        }
        return byName.values.sorted { $0.name < $1.name }
    }
}
