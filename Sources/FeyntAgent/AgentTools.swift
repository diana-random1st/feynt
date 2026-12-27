import Foundation

// @s5d:component comp.agent-cli
// @s5d:decision decision.feynt.agent-cli

/// What a call that changes something is: the user approves each kind separately.
public enum ApprovalKind: String, Sendable {
    case edit, command
    /// A call to an MCP server the user has not marked as trusted, or another added tool.
    case tool
}

public enum ApprovalAnswer: Sendable {
    case yes, no
    /// Yes, and to every later call of this kind in the session.
    case always
}

/// Which calls run without asking.
public enum AutoMode: String, Sendable {
    case none, edits, all
}

/// Asks the user. `nil` means there is nobody to ask - no terminal - and the call is refused.
public protocol AgentApprover: Sendable {
    func ask(_ kind: ApprovalKind, _ summary: String) async -> ApprovalAnswer?
}

public struct ToolOutcome: Sendable, Equatable {
    public let text: String
    public let isError: Bool
    /// One line for the terminal: what happened, not the content.
    public let note: String
    /// Pictures for the model, as `data:` URLs: `read_file` on an image.
    public var images: [String] = []

    public init(text: String, isError: Bool, note: String, images: [String] = []) {
        self.text = text
        self.isError = isError
        self.note = note
        self.images = images
    }
}

/// The agent's tools. They run in this process, in the folder the agent started in: reads
/// freely, edits and commands after approval, commands inside the sandbox.
public final class AgentTools: @unchecked Sendable {
    public let workspace: Workspace
    /// Replaced when the user opens or closes the network mid-session.
    private var currentSandbox: Sandbox
    public var sandbox: Sandbox { lock.withLock { currentSandbox } }
    let auto: AutoMode
    let approver: any AgentApprover
    /// Tools beyond the built-in six, in the order they are offered.
    public let extras: [any AgentExtraTool]
    /// The model reads images, so `read_file` on a picture hands it over.
    public var vision = false
    /// The only built-in tools offered and run; nil offers all six. A subagent gets the reading ones.
    let only: Set<String>?

    private let lock = NSLock()
    /// Files the model has seen or written, as it last knew them.
    private var known: [URL: String] = [:]
    private func remember(_ url: URL, _ content: String) {
        guard content.utf8.count < 400_000 else { return }
        lock.withLock { known[url] = content }
    }

    /// What a command did to files the model knows; nil when it changed none of them.
    private func changesByCommand() -> String? {
        var parts: [String] = []
        for (url, old) in lock.withLock({ known }).sorted(by: { $0.key.path < $1.key.path }) {
            guard let now = try? content(of: url), now != old else { continue }
            remember(url, now)
            parts.append("\(workspace.display(url)):\n" + ShortDiff.text(old, now))
        }
        guard !parts.isEmpty else { return nil }
        return "[feynt] The command changed these files. Check that the change is what you meant:\n"
            + parts.joined(separator: "\n")
    }

    /// The files of the folder for the first message, or the folders when there are many, with
    /// what the source files define.
    func overview(task: String = "") -> String? {
        let files = files()
        let names = files.map { workspace.display($0) }.sorted()
        guard !names.isEmpty else { return nil }
        let map = codeMap(files, task: task, mentionedOnly: names.count > 150)
        let legend = "with the functions and types they define and the line of each"
        if names.count <= 150 {
            return "Files in the folder\(map.isEmpty ? "" : ", " + legend):\n"
                + names.map { name in map[name].map { "\(name): \($0)" } ?? name }.joined(separator: "\n")
        }
        var folders: [String: Int] = [:]
        for name in names { folders[name.split(separator: "/").dropLast().prefix(2).joined(separator: "/"), default: 0] += 1 }
        let shown = folders.sorted { $0.key < $1.key }.prefix(80).map { "\($0.key.isEmpty ? "." : $0.key)/ (\($0.value) files)" }
        var text = "The folder has \(names.count) files, in:\n" + shown.joined(separator: "\n")
        if !map.isEmpty {
            text += "\nFiles the task mentions, \(legend):\n"
                + map.sorted { $0.key < $1.key }.map { "\($0.key): \($0.value)" }.joined(separator: "\n")
        }
        return text
    }

    /// What `read` makes of the source files of the folder, as many as are worth it for a hint.
    /// Several at a time, and with `names` only the files that hold one of them or that
    /// `always` picks: thousands of files one after another held the first message for seconds.
    private func sources<Result: Sendable>(
        _ files: [URL], holding names: [String]? = nil, always: (URL) -> Bool = { _ in false },
        _ read: @Sendable (URL, String) -> Result?
    ) -> [Result] {
        let candidates = Array(files.lazy.filter { CodeMap.isSource($0) }.prefix(CodeMap.maximumFiles))
        let needles = names?.map { Data($0.utf8) }
        let picked = candidates.map(always)
        var found = [Result?](repeating: nil, count: candidates.count)
        found.withUnsafeMutableBufferPointer { buffer in
            nonisolated(unsafe) let slots = buffer
            DispatchQueue.concurrentPerform(iterations: candidates.count) { index in
                let url = candidates[index]
                guard Self.size(of: url) <= CodeMap.largestFile else { return }
                if let needles, !picked[index] {
                    guard let data = FileManager.default.contents(atPath: url.path),
                        needles.contains(where: { data.range(of: $0) != nil })
                    else { return }
                }
                slots[index] = (try? self.content(of: url)).flatMap { read(url, $0) }
            }
        }
        return found.compactMap { $0 }
    }

    private func codeMap(_ files: [URL], task: String, mentionedOnly: Bool) -> [String: String] {
        let words = CodeMap.words(of: task)
        let defined = sources(
            files, holding: mentionedOnly ? Array(words) : nil,
            always: { CodeMap.mentions(task, words: words, path: $0.path) }
        ) { url, text -> (path: String, definitions: [CodeMap.Definition])? in
            let path = self.workspace.display(url)
            let definitions = CodeMap.definitions(in: text, extension: url.pathExtension)
            if mentionedOnly, !CodeMap.mentions(task, words: words, path: path),
                !definitions.contains(where: { words.contains($0.name) })
            { return nil }
            return (path, definitions)
        }
        return CodeMap.choose(defined, task: task)
    }

    /// Where else the functions and types this change touched are used; nil when nowhere new.
    private func otherUses(_ url: URL, old: String, new: String) -> String? {
        guard CodeMap.isSource(url) else { return nil }
        let names = CodeMap.changed(old: old, new: new, extension: url.pathExtension).filter { $0.count >= 4 }.prefix(5)
        guard !names.isEmpty else { return nil }
        let sources = sources(files(), holding: Array(names)) { (url: $0, text: $1) }
        var places: [String] = []
        for name in names {
            let word = try! NSRegularExpression(pattern: "\\b\(name)\\b")
            var uses: [(place: String, key: String)] = []
            var definitions = 0
            for (file, text) in sources where text.contains(name) {
                let path = workspace.display(file)
                let own = CodeMap.bodies(text, file.pathExtension).filter { $0.name == name }
                definitions += own.count
                for (index, line) in text.components(separatedBy: "\n").enumerated() {
                    let trimmed = line.trimmingCharacters(in: .whitespaces)
                    guard !["import ", "from ", "//", "#"].contains(where: trimmed.hasPrefix),
                        !own.contains(where: { $0.lines.contains(index + 1) }),
                        word.firstMatch(in: line, range: NSRange(line.startIndex..., in: line)) != nil
                    else { continue }
                    uses.append(("\(path):\(index + 1): \(trimmed.prefix(160))", "\(path) \(trimmed)"))
                }
            }
            // Defined twice, a name does not say whose use a line is.
            guard definitions <= 1 else { continue }
            for use in uses where places.count < 8 && lock.withLock({ named.insert(use.key).inserted }) {
                places.append(use.place)
            }
        }
        guard !places.isEmpty else { return nil }
        return "[feynt] What you changed is also used here; check that it still fits:\n" + places.joined(separator: "\n")
    }
    /// The uses already named to the model.
    private var named: Set<String> = []
    private var always: Set<ApprovalKind> = []
    private var running: Sandbox.Running?

    public static let resultLimit = 16_000
    static let maximumMatches = 100
    /// A source file longer than this is read in part unless the model asks for lines.
    static let wholeFileLines = 200
    static let maximumFiles = 300

    public init(
        workspace: Workspace, sandbox: Sandbox, auto: AutoMode, approver: any AgentApprover,
        extras: [any AgentExtraTool] = [], only: Set<String>? = nil
    ) {
        self.workspace = workspace
        self.only = only
        currentSandbox = sandbox
        self.auto = auto
        self.approver = approver
        // A name the built-in tools already have would never be reached.
        let builtIn = Set(Self.definitions.compactMap { ($0["function"] as? [String: Any])?["name"] as? String })
        var seen = builtIn
        self.extras = extras.filter { seen.insert($0.name).inserted }
    }

    /// Every tool the model is offered: the built-in ones, then the extras.
    public var toolDefinitions: [[String: Any]] {
        Self.definitions.filter { only?.contains(Self.name(of: $0)) ?? true } + extras.map(\.definition)
    }

    static func name(of definition: [String: Any]) -> String {
        (definition["function"] as? [String: Any])?["name"] as? String ?? ""
    }

    /// The tool names, for the system prompt.
    public var toolNames: [String] {
        toolDefinitions.compactMap { ($0["function"] as? [String: Any])?["name"] as? String }
    }

    /// Whether shell commands reach the network. From the next command on.
    public var network: Bool {
        get { sandbox.network }
        set {
            lock.withLock {
                var next = Sandbox(workspace: workspace, network: newValue)
                next.timeout = currentSandbox.timeout
                next.gui = currentSandbox.gui
                currentSandbox = next
            }
        }
    }

    /// Commands that are about the network. `curl -s` fails without a word and a pipe hides
    /// its exit status, so the model is told why instead of being left to guess: untold, it
    /// probed one host after another and then repeated one command until the turn limit.
    static func wantsNetwork(_ command: String) -> Bool {
        let pattern =
            #"(^|[\s;&|(])(curl|wget|ssh|scp|sftp|rsync|nslookup|dig|host|ping|nc|telnet|ftp|brew|gh)(\s|$)"#
            + #"|https?://"#
            + #"|\bgit\s+(clone|fetch|pull|push|ls-remote|submodule)\b"#
            + #"|\b(pip3?|npm|pnpm|yarn|bun|uv|cargo|gem|go|swift package)\s+(install|add|get|update|sync|fetch|publish|resolve)\b"#
        return command.range(of: pattern, options: .regularExpression) != nil
    }

    static let noNetworkNote =
        "[This sandbox has no network access, so the command could not reach the network. "
        + "Do not retry it or probe other hosts: tell the user that /network on in a session, "
        + "or starting feynt with --network, opens it.]"

    /// Stops the command that is running, if one is. For Ctrl-C.
    public func interrupt() {
        lock.withLock { running }?.stop()
    }

    // MARK: - Definitions

    public static let definitions: [[String: Any]] = [
        function(
            "read_file",
            "Read a text file as it is. Long files: pass offset and limit. An image file is shown "
                + "to you when you can see images.",
            ["path": string("File path, relative to the working folder"),
             "offset": integer("First line to read, from 1"), "limit": integer("How many lines, default 400")],
            required: ["path"]),
        function(
            "list_files", "List files in the working folder, optionally only those matching a glob.",
            ["pattern": string("Glob such as Sources/**/*.swift, or a folder")], required: []),
        function(
            "grep", "Search file contents with a regular expression. Returns path:line: text.",
            ["pattern": string("Regular expression"), "files": string("Glob or folder limiting which files are searched")],
            required: ["pattern"]),
        function(
            "edit_file",
            "Replace exact text in a file. Put every change to the file in one call. Each old_text "
                + "must occur exactly once in the file as it is now: include enough surrounding lines "
                + "to make it unique. Nothing is written unless every edit fits.",
            ["path": string("File path"),
             "edits": [
                 "type": "array",
                 "description": #"The replacements, as [{"old_text": "exact text to replace", "new_text": "replacement"}]. "#
                     + "They must not overlap: changes to the same lines go in one edit.",
                 "items": [
                     "type": "object",
                     "properties": [
                         "old_text": string("Exact text to replace"), "new_text": string("Replacement text"),
                     ],
                     "required": ["old_text", "new_text"],
                 ] as [String: Any],
             ] as [String: Any]],
            required: ["path", "edits"]),
        function(
            "write_file", "Create a file or replace its whole content. Use edit_file to change part of a file.",
            ["path": string("File path"), "content": string("The whole new content")],
            required: ["path", "content"]),
        function(
            "bash", "Run a shell command in the working folder and return its output and exit status.",
            ["command": string("The command line")], required: ["command"]),
    ]

    private static func string(_ description: String) -> [String: Any] {
        ["type": "string", "description": description]
    }

    private static func integer(_ description: String) -> [String: Any] {
        ["type": "integer", "description": description]
    }

    private static func function(
        _ name: String, _ description: String, _ properties: [String: Any], required: [String]
    ) -> [String: Any] {
        [
            "type": "function",
            "function": [
                "name": name, "description": description,
                "parameters": ["type": "object", "properties": properties, "required": required],
            ] as [String: Any],
        ]
    }

    // MARK: - Running

    struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    public func run(_ name: String, argumentsJSON: String) async -> ToolOutcome {
        do {
            guard let arguments = try JSONSerialization.jsonObject(with: Data(argumentsJSON.utf8)) as? [String: Any]
            else { throw Failure(message: "the arguments are not a JSON object") }
            if let only, Self.definitions.contains(where: { Self.name(of: $0) == name }), !only.contains(name) {
                throw Failure(message: "there is no tool named \(name) here; the tools are " + toolNames.joined(separator: ", "))
            }
            switch name {
            case "read_file": return try readFile(arguments)
            case "list_files": return try listFiles(arguments)
            case "grep": return try grep(arguments)
            case "edit_file": return try await editFile(arguments)
            case "write_file": return try await writeFile(arguments)
            case "bash": return try await bash(arguments)
            default:
                guard let extra = extras.first(where: { $0.name == name }) else {
                    throw Failure(message: "there is no tool named \(name)")
                }
                if let summary = extra.approval(arguments), let refused = await refusal(.tool, summary) {
                    return ToolOutcome(text: refused, isError: true, note: "refused")
                }
                return try await extra.run(arguments)
            }
        } catch {
            let message = Self.clipped(error.localizedDescription)
            return ToolOutcome(text: "Error: \(message)", isError: true, note: message)
        }
    }

    private func text(_ arguments: [String: Any], _ key: String) throws -> String {
        guard let value = arguments[key] as? String else {
            throw Failure(message: "the argument \"\(key)\" is missing")
        }
        return value
    }

    /// `nil` when the call may run, otherwise what the model is told.
    private func refusal(_ kind: ApprovalKind, _ summary: String) async -> String? {
        if auto == .all || (auto == .edits && kind == .edit) { return nil }
        if lock.withLock({ always.contains(kind) }) { return nil }
        switch await approver.ask(kind, summary) {
        case .yes: return nil
        case .always:
            lock.withLock { _ = always.insert(kind) }
            return nil
        case .no:
            let what = kind == .edit ? "change" : kind == .command ? "command" : "call"
            return "The user refused this \(what). Do not retry it; ask what to do instead."
        case nil:
            return "Not approved: there is no terminal to ask the user, and feynt was not started with --auto."
        }
    }

    static let imageTypes = ["png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "gif": "image/gif", "webp": "image/webp"]
    static let largestImage = 8_000_000

    private func readFile(_ arguments: [String: Any]) throws -> ToolOutcome {
        let path = try text(arguments, "path")
        let url = try workspace.resolve(path)
        if let type = Self.imageTypes[url.pathExtension.lowercased()] {
            let name = workspace.display(url)
            guard vision else {
                throw Failure(message: "\(name) is an image, and the model Feynt has loaded does not read images")
            }
            guard Self.size(of: url) <= Self.largestImage, let data = FileManager.default.contents(atPath: url.path) else {
                throw Failure(message: "\(name) cannot be read or is larger than \(Self.largestImage / 1_000_000) MB")
            }
            return ToolOutcome(
                text: "\(name) is an image; it follows.", isError: false, note: "image, \(data.count / 1024) KB",
                images: ["data:\(type);base64," + data.base64EncodedString()])
        }
        let content = try self.content(of: url)
        var lines = content.split(separator: "\n", omittingEmptySubsequences: false)
        // The newline that ends the file does not start another line.
        if lines.count > 1, lines.last?.isEmpty == true { lines.removeLast() }
        let offset = max((arguments["offset"] as? Int) ?? 1, 1)
        // Reading whole long files is half of what a slow model waits for: the start of one and
        // an outline of the rest let it read on where it needs to.
        let outline = arguments["offset"] == nil && arguments["limit"] == nil
            && lines.count > Self.wholeFileLines
            ? CodeMap.definitions(in: content, extension: url.pathExtension).filter { $0.line > Self.wholeFileLines } : []
        let limit = min(max((arguments["limit"] as? Int) ?? (outline.isEmpty ? 400 : Self.wholeFileLines), 1), 2000)
        guard offset <= max(lines.count, 1) else {
            throw Failure(message: "\(workspace.display(url)) has \(lines.count) lines; offset \(offset) is past the end")
        }
        let end = min(offset - 1 + limit, lines.count)
        // Without line numbers: they cost a fifth of the tokens of a file, and no tool takes one.
        var body = lines[(offset - 1) ..< end].joined(separator: "\n")
        remember(url, content)
        if !outline.isEmpty {
            // Clipped before the outline is added, or that would be cut away.
            let names = CodeMap.choose([(path: "", definitions: outline)], task: "")[""] ?? ""
            return ToolOutcome(
                text: Self.clipped(body) + "\n(\(lines.count - end) more lines, which define: \(names). "
                    + "Read the ones you need with offset and limit.)",
                isError: false, note: "\(end) of \(lines.count) lines")
        }
        if end < lines.count { body += "\n(\(lines.count - end) more lines; read on with offset \(end + 1))" }
        return ToolOutcome(
            text: Self.clipped(body), isError: false, note: "\(end - offset + 1) of \(lines.count) lines")
    }

    private func listFiles(_ arguments: [String: Any]) throws -> ToolOutcome {
        let matcher = try (arguments["pattern"] as? String).flatMap { $0.isEmpty ? nil : $0 }.map(Self.glob)
        var found: [String] = []
        var more = 0
        for url in files() {
            let name = workspace.display(url)
            if let matcher, !Self.matches(matcher, name) { continue }
            if found.count < Self.maximumFiles { found.append(name) } else { more += 1 }
        }
        guard !found.isEmpty else { return ToolOutcome(text: "No files match.", isError: false, note: "0 files") }
        var body = found.sorted().joined(separator: "\n")
        if more > 0 { body += "\n(\(more) more; narrow the pattern)" }
        return ToolOutcome(text: Self.clipped(body), isError: false, note: "\(found.count + more) files")
    }

    private func grep(_ arguments: [String: Any]) throws -> ToolOutcome {
        let pattern = try text(arguments, "pattern")
        let expression: NSRegularExpression
        do {
            expression = try NSRegularExpression(pattern: pattern)
        } catch {
            throw Failure(message: "\(pattern) is not a valid regular expression")
        }
        let matcher = try (arguments["files"] as? String).flatMap { $0.isEmpty ? nil : $0 }.map(Self.glob)
        var matches: [String] = []
        scan: for url in files() {
            let name = workspace.display(url)
            if let matcher, !Self.matches(matcher, name) { continue }
            guard Self.size(of: url) < 2_000_000, let content = try? self.content(of: url) else { continue }
            for (index, line) in content.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
                let line = String(line)
                let range = NSRange(line.startIndex..., in: line)
                guard expression.firstMatch(in: line, range: range) != nil else { continue }
                matches.append("\(name):\(index + 1): \(line.prefix(240))")
                if matches.count >= Self.maximumMatches { break scan }
            }
        }
        guard !matches.isEmpty else { return ToolOutcome(text: "No matches.", isError: false, note: "0 matches") }
        var body = matches.joined(separator: "\n")
        if matches.count >= Self.maximumMatches { body += "\n(stopped at \(Self.maximumMatches) matches)" }
        return ToolOutcome(text: Self.clipped(body), isError: false, note: "\(matches.count) matches")
    }

    /// One replacement of an `edit_file` call.
    private struct Replacement {
        let old: String
        let new: String
    }

    /// The replacements an `edit_file` call asks for: the `edits` list, or the single
    /// `old_text` / `new_text` pair the tool took before it had a list.
    ///
    /// A list, because one replacement a call cost a request for every place a change
    /// touched: on a 35-file repository half of the model's edits were second and third
    /// calls on a file it had just edited. A model that writes the list as a JSON string
    /// is read as if it had written the list.
    private func replacements(_ arguments: [String: Any]) throws -> [Replacement] {
        var listed = arguments["edits"]
        if let string = listed as? String, let parsed = try? JSONSerialization.jsonObject(with: Data(string.utf8)) {
            listed = parsed
        }
        guard let listed else {
            guard arguments["old_text"] != nil else {
                throw Failure(message: #"edit_file needs "edits": [{"old_text": "...", "new_text": "..."}]"#)
            }
            let old = try text(arguments, "old_text")
            guard !old.isEmpty else { throw Failure(message: "old_text is empty; use write_file to create a file") }
            return [Replacement(old: old, new: try text(arguments, "new_text"))]
        }
        guard let items = listed as? [[String: Any]], !items.isEmpty else {
            throw Failure(message: #""edits" must be a list like [{"old_text": "...", "new_text": "..."}]"#)
        }
        return try items.enumerated().map { index, item in
            guard let old = item["old_text"] as? String, let new = item["new_text"] as? String else {
                throw Failure(
                    message: "edit \(index + 1) needs \"old_text\" and \"new_text\"; it has "
                        + item.keys.sorted().joined(separator: ", "))
            }
            guard !old.isEmpty else {
                throw Failure(message: "old_text of edit \(index + 1) is empty; use write_file to create a file")
            }
            return Replacement(old: old, new: new)
        }
    }

    private func editFile(_ arguments: [String: Any]) async throws -> ToolOutcome {
        let path = try text(arguments, "path")
        let edits = try replacements(arguments)
        let url = try writable(path)
        let name = workspace.display(url)
        /// The file with every replacement made, or why not. Each old_text is looked up in
        /// the file as it is, not as the replacements before it would leave it, so the
        /// order of the list does not matter and nothing is written unless all of them fit.
        func edited() throws -> String {
            let content = try self.content(of: url)
            var found: [(range: Range<String.Index>, new: String, number: Int)] = []
            for (index, edit) in edits.enumerated() {
                let label = edits.count == 1 ? "old_text" : "old_text of edit \(index + 1)"
                let count = content.components(separatedBy: edit.old).count - 1
                if count == 0, let (range, new) = Self.looseMatch(edit.old, edit.new, in: content) {
                    found.append((range, new, index + 1))
                    continue
                }
                guard count == 1, let range = content.range(of: edit.old) else {
                    throw Failure(
                        message: count == 0
                            ? "\(label) does not occur in \(name); read the file and copy the text exactly"
                            : "\(label) occurs \(count) times in \(name), on lines "
                                + Self.lines(of: edit.old, in: content).prefix(10).map(String.init).joined(separator: ", ")
                                + (count > 10 ? " and \(count - 10) more" : "")
                                + "; include the line before or after the one you mean")
                }
                found.append((range, edit.new, index + 1))
            }
            found.sort { $0.range.lowerBound < $1.range.lowerBound }
            for (first, second) in zip(found, found.dropFirst()) where first.range.upperBound > second.range.lowerBound {
                throw Failure(
                    message: "edits \(first.number) and \(second.number) overlap in \(name); make them one edit")
            }
            var result = ""
            var cursor = content.startIndex
            for piece in found {
                result += content[cursor ..< piece.range.lowerBound]
                result += piece.new
                cursor = piece.range.upperBound
            }
            return result + content[cursor...]
        }
        _ = try edited()
        let summary = "edit \(AgentText.visible(name))\n"
            + edits.map { Self.change(old: $0.old, new: $0.new) }.joined(separator: "\n")
        if let refused = await refusal(.edit, summary) { return ToolOutcome(text: refused, isError: true, note: "refused") }
        // The user took a while to answer: the path is checked and the file read again, so
        // neither a folder swapped for a link nor their own edit in between is written over.
        guard try writable(path) == url else { throw Failure(message: "\(name) moved while waiting for approval") }
        let result = try edited()
        let before = try self.content(of: url)
        try Data(result.utf8).write(to: url, options: .atomic)
        remember(url, result)
        let uses = otherUses(url, old: before, new: result).map { "\n" + $0 } ?? ""
        return ToolOutcome(
            text: (edits.count == 1 ? "Edited \(name)." : "Edited \(name): \(edits.count) changes.") + uses, isError: false,
            note: "edited")
    }

    private func writeFile(_ arguments: [String: Any]) async throws -> ToolOutcome {
        let path = try text(arguments, "path")
        let content = try text(arguments, "content")
        let url = try writable(path)
        let name = workspace.display(url)
        var isDirectory: ObjCBool = false
        let exists = FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory)
        guard !isDirectory.boolValue else { throw Failure(message: "\(name) is a folder") }
        let lines = content.split(separator: "\n", omittingEmptySubsequences: false)
        var summary =
            "\(exists ? "overwrite" : "create") \(AgentText.visible(name)) (\(lines.count) line\(lines.count == 1 ? "" : "s"))\n"
        summary += lines.map { "+ \(AgentText.visible(String($0)))" }.joined(separator: "\n")
        if let refused = await refusal(.edit, summary) { return ToolOutcome(text: refused, isError: true, note: "refused") }
        guard try writable(path) == url else { throw Failure(message: "\(name) moved while waiting for approval") }
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let before = exists ? try? self.content(of: url) : nil
        try Data(content.utf8).write(to: url, options: .atomic)
        remember(url, content)
        let uses = before.flatMap { otherUses(url, old: $0, new: content) }.map { "\n" + $0 } ?? ""
        return ToolOutcome(
            text: "\(exists ? "Replaced" : "Created") \(name)." + uses, isError: false,
            note: exists ? "replaced" : "created")
    }

    private func bash(_ arguments: [String: Any]) async throws -> ToolOutcome {
        let command = try text(arguments, "command")
        guard !command.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw Failure(message: "the command is empty")
        }
        if let refused = await refusal(.command, "run: \(AgentText.visible(command))") {
            return ToolOutcome(text: refused, isError: true, note: "refused")
        }
        let sandbox = self.sandbox
        defer { lock.withLock { running = nil } }
        let outcome = try await Task.detached { [weak self] in
            try sandbox.run(command) { started in self?.lock.withLock { self?.running = started } }
        }.value
        var body = outcome.output
        if body.isEmpty { body = "(no output)" }
        let status = outcome.timedOut
            ? "stopped after \(Int(sandbox.timeout)) s" : "exit \(outcome.status)"
        let closed = !sandbox.network && Self.wantsNetwork(command)
        let changes = changesByCommand().map { "\n" + $0 } ?? ""
        return ToolOutcome(
            text: Self.clipped(body) + "\n[\(status)]" + changes + (closed ? "\n" + Self.noNetworkNote : ""),
            isError: outcome.status != 0 || outcome.timedOut,
            note: closed ? status + ", no network" : status)
    }

    // MARK: - Helpers

    /// A path the edit tools may write: inside the folder, not a credential, and not in
    /// `.git` - a hook or a `core.fsmonitor` line there is run by the next `git status`,
    /// which would make approving an edit the same as approving a command.
    private func writable(_ path: String) throws -> URL {
        let url = try workspace.resolve(path)
        let inside = workspace.display(url).lowercased()
        if inside == ".git" || inside.hasPrefix(".git/") || inside.contains("/.git/") || inside.hasSuffix("/.git") {
            throw Failure(message: "\(workspace.display(url)) is inside .git; the file tools do not write there")
        }
        return url
    }

    static let largestTextFile = 10_000_000

    static func size(of url: URL) -> Int {
        (try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? .max
    }

    /// A text file's content, its size checked before anything is read.
    private func content(of url: URL) throws -> String {
        let name = workspace.display(url)
        guard FileManager.default.fileExists(atPath: url.path) else { throw Failure(message: "\(name) does not exist") }
        // A pipe a command left in the folder would hold the read until something writes to it.
        let regular = try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile
        guard regular == true else { throw Failure(message: "\(name) is not a regular file") }
        guard Self.size(of: url) <= Self.largestTextFile else {
            throw Failure(message: "\(name) is larger than \(Self.largestTextFile / 1_000_000) MB")
        }
        guard let data = FileManager.default.contents(atPath: url.path), !data.prefix(8192).contains(0),
            let content = String(data: data, encoding: .utf8)
        else { throw Failure(message: "\(name) is not a UTF-8 text file") }
        return content
    }

    /// The one run of whole lines equal to `old` but for spaces at the ends of lines, or for
    /// one indent all of them lack, which `new` then gets too. Nil when there is none or more.
    static func looseMatch(_ old: String, _ new: String, in content: String) -> (Range<String.Index>, String)? {
        func indent(_ line: Substring) -> Substring { line.prefix { $0 == " " || $0 == "\t" } }
        func trimmed(_ line: Substring) -> String { String(line).trimmingCharacters(in: .whitespaces) }
        var wanted = old.split(separator: "\n", omittingEmptySubsequences: false)
        let endsLine = wanted.count > 1 && wanted.last!.isEmpty
        if endsLine { wanted.removeLast() }
        guard wanted.contains(where: { !trimmed($0).isEmpty }) else { return nil }
        let lines = content.split(separator: "\n", omittingEmptySubsequences: false)
        guard lines.count >= wanted.count else { return nil }
        var hits: [(Int, String)] = []
        start: for start in 0 ... lines.count - wanted.count {
            var added: String?
            for (offset, line) in wanted.enumerated() {
                let have = lines[start + offset]
                guard trimmed(have) == trimmed(line) else { continue start }
                if trimmed(line).isEmpty { continue }
                guard indent(have).hasSuffix(indent(line)) else { continue start }
                let extra = String(indent(have).dropLast(indent(line).count))
                if let added, added != extra { continue start }
                added = extra
            }
            hits.append((start, added ?? ""))
        }
        guard hits.count == 1, let (start, extra) = hits.first else { return nil }
        let end = lines[start + wanted.count - 1].endIndex
        let shifted = new.split(separator: "\n", omittingEmptySubsequences: false)
            .map { $0.isEmpty ? "" : extra + $0 }.joined(separator: "\n")
        let upper = endsLine && end < content.endIndex ? content.index(after: end) : end
        return (lines[start].startIndex ..< upper, shifted)
    }

    /// The line each occurrence of `text` starts on.
    static func lines(of text: String, in content: String) -> [Int] {
        var found: [Int] = []
        var line = 1
        var from = content.startIndex
        while let range = content.range(of: text, range: from ..< content.endIndex) {
            line += content[from ..< range.lowerBound].reduce(0) { $1.isNewline ? $0 + 1 : $0 }
            found.append(line)
            from = range.lowerBound
            // Past this occurrence, counting the line breaks inside it.
            line += content[from ..< range.upperBound].reduce(0) { $1.isNewline ? $0 + 1 : $0 }
            from = range.upperBound
        }
        return found
    }

    /// A long result keeps its start and its end: a failing build says what failed last.
    static func clipped(_ text: String) -> String {
        guard text.count > resultLimit else { return text }
        let half = resultLimit / 2
        return text.prefix(half) + "\n[... \(text.count - resultLimit) characters cut ...]\n" + text.suffix(half)
    }

    static func change(old: String, new: String) -> String {
        // All of it: a preview cut at some line is where a change would hide.
        func block(_ text: String, _ sign: String) -> String {
            text.split(separator: "\n", omittingEmptySubsequences: false)
                .map { "\(sign) \(AgentText.visible(String($0)))" }.joined(separator: "\n")
        }
        return block(old, "-") + "\n" + block(new, "+")
    }

    private static let skipped: Set<String> = [
        ".git", "node_modules", ".build", "build", "DerivedData", ".venv", "venv", "__pycache__", ".swiftpm",
        "dist", "target",
    ]

    private func files() -> [URL] {
        guard let walker = FileManager.default.enumerator(
            at: workspace.root, includingPropertiesForKeys: [.isRegularFileKey, .isDirectoryKey],
            options: [.skipsPackageDescendants])
        else { return [] }
        var result: [URL] = []
        for case let url as URL in walker {
            let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .isDirectoryKey])
            if values?.isDirectory == true {
                if Self.skipped.contains(url.lastPathComponent) { walker.skipDescendants() }
                continue
            }
            let real = url.resolvingSymlinksInPath()
            if values?.isRegularFile == true, workspace.contains(real), Workspace.secret(real) == nil {
                result.append(url)
            }
            if result.count >= 20_000 { break }
        }
        return result
    }

    /// `**` crosses folders, `*` and `?` stay inside one name. A pattern without a slash
    /// matches the file name anywhere. A pattern whose last name has no wildcard also matches
    /// everything inside a folder of that name, so `Sources/Tools` and `Sources/Tools/` search
    /// the folder instead of matching nothing.
    static func glob(_ original: String) throws -> NSRegularExpression {
        var pattern = original
        while pattern.count > 1, pattern.hasSuffix("/") { pattern.removeLast() }
        var expression = ""
        var index = pattern.startIndex
        while index < pattern.endIndex {
            let character = pattern[index]
            if character == "*" {
                let next = pattern.index(after: index)
                if next < pattern.endIndex, pattern[next] == "*" {
                    index = pattern.index(after: next)
                    if index < pattern.endIndex, pattern[index] == "/" {
                        expression += "(?:.*/)?"
                        index = pattern.index(after: index)
                    } else {
                        expression += ".*"
                    }
                    continue
                }
                expression += "[^/]*"
            } else if character == "?" {
                expression += "[^/]"
            } else {
                expression += NSRegularExpression.escapedPattern(for: String(character))
            }
            index = pattern.index(after: index)
        }
        let last = pattern.split(separator: "/").last ?? ""
        if !last.contains("*"), !last.contains("?") { expression += "(?:/.*)?" }
        let anchored = pattern.contains("/") ? "^\(expression)$" : "(?:^|/)\(expression)$"
        do {
            return try NSRegularExpression(pattern: anchored)
        } catch {
            throw Failure(message: "\(original) is not a valid glob")
        }
    }

    static func matches(_ expression: NSRegularExpression, _ name: String) -> Bool {
        expression.firstMatch(in: name, range: NSRange(name.startIndex..., in: name)) != nil
    }
}

/// Model text on its way to the terminal.
public enum AgentText {
    /// `text` with every control character but newline and tab spelled out. A command or a
    /// file line comes from the model, and an escape sequence in it could erase what the
    /// user is asked to approve and draw something else in its place.
    public static func visible(_ text: String) -> String {
        var result = ""
        result.reserveCapacity(text.count)
        for scalar in text.unicodeScalars {
            let value = scalar.value
            let control = value < 0x20 || (0x7F ... 0x9F).contains(value) || value == 0x2028 || value == 0x2029
                || (0x202A ... 0x202E).contains(value) || (0x2066 ... 0x2069).contains(value)
            if control, scalar != "\n", scalar != "\t" {
                result += "\\u{" + String(value, radix: 16, uppercase: true) + "}"
            } else {
                result.unicodeScalars.append(scalar)
            }
        }
        return result
    }
}
