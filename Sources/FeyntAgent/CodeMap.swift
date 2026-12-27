import Foundation

// @s5d:component comp.code-map

/// What the source files define and where, found with line patterns: enough to point a small
/// model at the right file and line, with no parser to ship for every language.
enum CodeMap {
    struct Definition: Equatable {
        let name: String
        /// From 1.
        let line: Int
        let indent: Int
    }

    /// All definitions named in one message together, in characters.
    static let limit = 6_000
    /// One file's part of it, so a single long file does not push the others out.
    static let fileLimit = 1_500
    /// Past this a file is generated or data.
    static let largestFile = 300_000
    static let maximumFiles = 3_000

    private static let s = "[ \\t]"
    /// Group 1 is the indent, group 2 the name.
    private static let patterns: [String: [NSRegularExpression]] = {
        func words(_ list: String) -> String { "(?:(?:\(list))(?:\\([^)\\n]*\\))?\(s)+)*" }
        let swift = [
            "^(\(s)*)(?:@\\w+(?:\\([^)\\n]*\\))?\(s)+)*"
                + words("public|private|internal|fileprivate|open|package|static|class|final|override|mutating|nonisolated|indirect|convenience|required")
                + "(?:func|class|struct|enum|protocol|actor|extension)\(s)+`?(\\w+)",
        ]
        let python = ["^(\(s)*)(?:async\(s)+)?(?:def|class)\(s)+(\\w+)"]
        let script = [
            "^(\(s)*)" + words("export|default|declare|abstract|async|const")
                + "(?:function\\*?|class|interface|type|enum)\(s)+(\\w+)",
            "^(\(s)*)(?:export\(s)+)?(?:const|let)\(s)+(\\w+)[^=\\n]*=\(s)*(?:async\(s)*)?(?:\\([^)\\n]*\\)|\\w+)[^=\\n]*=>",
            "^(\(s)+)" + words("public|private|protected|static|async|override|get|set")
                + "(?!(?:if|for|while|switch|catch|function|return|with)\\b)(\\w+)\\([^)\\n]*\\)[^{;=\\n]*\\{\(s)*$",
        ]
        let go = ["^()(?:func\(s)+(?:\\([^)\\n]*\\)\(s)*)?|type\(s)+)(\\w+)"]
        let rust = [
            "^(\(s)*)" + words("pub|async|unsafe|const|default") + "(?:fn|struct|enum|trait|type)\(s)+(\\w+)",
        ]
        let java = [
            "^(\(s)*)" + words("public|private|protected|static|final|abstract|sealed")
                + "(?:class|interface|enum|record)\(s)+(\\w+)",
            "^(\(s)+)(?:(?:public|private|protected|static|final|abstract|synchronized|default)\(s)+)+"
                + "[\\w<>\\[\\],.?][\\w<>\\[\\],.? ]*\(s)(\\w+)\\(",
        ]
        let kotlin = [
            "^(\(s)*)" + words(
                "public|private|protected|internal|open|abstract|final|override|suspend|inline|data|sealed|enum|value|annotation|companion|operator")
                + "(?:fun|class|interface|object)\(s)+(?:<[^>\\n]*>\(s)*)?(?:\\w+\\.)*(\\w+)",
        ]
        var result: [String: [NSRegularExpression]] = [:]
        for (extensions, sources) in [
            (["swift"], swift), (["py"], python), (["js", "jsx", "mjs", "cjs", "ts", "tsx"], script), (["go"], go),
            (["rs"], rust), (["java"], java), (["kt", "kts"], kotlin),
        ] {
            let compiled = sources.map { try! NSRegularExpression(pattern: $0, options: .anchorsMatchLines) }
            for name in extensions { result[name] = compiled }
        }
        return result
    }()

    static func isSource(_ url: URL) -> Bool { patterns[url.pathExtension.lowercased()] != nil }

    static func definitions(in text: String, extension type: String) -> [Definition] {
        guard let expressions = patterns[type.lowercased()] else { return [] }
        let source = text as NSString
        let all = NSRange(location: 0, length: source.length)
        var found: [Int: (name: String, indent: Int)] = [:]
        for expression in expressions {
            for match in expression.matches(in: text, range: all) {
                let name = source.substring(with: match.range(at: 2))
                // `__init__` and its kind are in every class and say nothing.
                if !name.hasPrefix("__") { found[match.range.location] = (name, match.range(at: 1).length) }
            }
        }
        var result: [Definition] = []
        var line = 1
        var cursor = 0
        for (location, item) in found.sorted(by: { $0.key < $1.key }) {
            while cursor < location {
                if source.character(at: cursor) == 10 { line += 1 }
                cursor += 1
            }
            result.append(Definition(name: item.name, line: line, indent: item.indent))
        }
        return result
    }

    // MARK: - The map

    /// The names a task mentions, as whole words.
    static func words(of task: String) -> Set<String> {
        Set(task.split { !($0.isLetter || $0.isNumber || $0 == "_") }.map(String.init).filter { $0.count >= 4 })
    }

    static func mentions(_ task: String, words: Set<String>, path: String) -> Bool {
        let name = (path as NSString).lastPathComponent
        return task.contains(name) || words.contains((name as NSString).deletingPathExtension)
    }

    /// `total 5, tax_001 to tax_024 9-190`: a numbered family is one entry.
    static func entries(_ definitions: [Definition]) -> [(text: String, names: Set<String>)] {
        func family(_ name: String) -> String {
            name.replacingOccurrences(of: "[0-9]+", with: "#", options: .regularExpression)
        }
        var result: [(text: String, names: Set<String>)] = []
        var index = 0
        while index < definitions.count {
            let first = definitions[index]
            let key = family(first.name)
            var end = index + 1
            if key != first.name { while end < definitions.count, family(definitions[end].name) == key { end += 1 } }
            if end - index >= 3 {
                let last = definitions[end - 1]
                result.append((
                    "\(first.name) to \(last.name) \(first.line)-\(last.line)",
                    Set(definitions[index ..< end].map(\.name))))
                index = end
            } else {
                result.append(("\(first.name) \(first.line)", [first.name]))
                index += 1
            }
        }
        return result
    }

    /// The definitions to show for each path, at most `limit` characters in all. Files the task
    /// mentions come first, and tests last: they are many and say the least about where code is.
    static func choose(
        _ files: [(path: String, definitions: [Definition])], task: String, limit: Int = limit
    ) -> [String: String] {
        let words = words(of: task)
        func rank(_ file: (path: String, definitions: [Definition])) -> Int {
            if mentions(task, words: words, path: file.path) || file.definitions.contains(where: { words.contains($0.name) }) {
                return 0
            }
            return file.path.lowercased().contains("test") ? 2 : 1
        }
        var left = limit
        var chosen: [String: String] = [:]
        for (_, file) in files.map({ (rank($0), $0) }).sorted(by: { ($0.0, $0.1.path) < ($1.0, $1.1.path) }) {
            let all = entries(file.definitions)
            guard !all.isEmpty else { continue }
            let room = min(left, fileLimit) - 5
            var kept: Set<Int> = []
            var used = 0
            // The mentioned names first, then the rest from the top of the file.
            let order = all.indices.filter { !all[$0].names.isDisjoint(with: words) }
                + all.indices.filter { all[$0].names.isDisjoint(with: words) }
            for index in order where used + all[index].text.count + 2 <= room {
                kept.insert(index)
                used += all[index].text.count + 2
            }
            guard !kept.isEmpty else { continue }
            let text = kept.sorted().map { all[$0].text }.joined(separator: ", ") + (kept.count < all.count ? ", ..." : "")
            chosen[file.path] = text
            left -= text.count
        }
        return chosen
    }

    // MARK: - What an edit touched

    /// The definitions of `old` whose text is different or gone in `new`, innermost only: a
    /// changed method does not count as a change of its class.
    static func changed(old: String, new: String, extension type: String) -> [String] {
        let before = bodies(old, type)
        let after = Dictionary(grouping: bodies(new, type), by: \.name).mapValues { Set($0.map(\.text)) }
        let different = before.filter { after[$0.name]?.contains($0.text) != true }
        var names: [String] = []
        for item in different {
            let holdsAnother = different.contains { $0.lines != item.lines && item.lines.contains($0.lines.lowerBound) }
            if !holdsAnother, !names.contains(item.name) { names.append(item.name) }
        }
        return names
    }

    /// Each definition with its text: down to the next line that is not deeper than it.
    static func bodies(_ text: String, _ type: String) -> [(name: String, lines: Range<Int>, text: String)] {
        let lines = text.components(separatedBy: "\n")
        return definitions(in: text, extension: type).map { definition in
            var end = definition.line
            while end < lines.count {
                let rest = lines[end].drop { $0 == " " || $0 == "\t" }
                let indent = lines[end].count - rest.count
                if let first = rest.first, first != "\r", indent <= definition.indent, !")]}{".contains(first) { break }
                end += 1
            }
            while end > definition.line, lines[end - 1].allSatisfy(\.isWhitespace) { end -= 1 }
            return (definition.name, definition.line ..< end + 1, lines[(definition.line - 1) ..< end].joined(separator: "\n"))
        }
    }
}
