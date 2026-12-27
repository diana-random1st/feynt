import Foundation
import Testing

@testable import FeyntAgent

// @s5d:component comp.agent-cli

/// Answers approvals from a script and records what was asked.
final class ScriptedApprover: AgentApprover, @unchecked Sendable {
    private let lock = NSLock()
    private var answers: [ApprovalAnswer?]
    private(set) var asked: [(ApprovalKind, String)] = []

    init(_ answers: [ApprovalAnswer?]) { self.answers = answers }

    func ask(_ kind: ApprovalKind, _ summary: String) async -> ApprovalAnswer? {
        lock.withLock {
            asked.append((kind, summary))
            return answers.isEmpty ? ApprovalAnswer.no : answers.removeFirst()
        }
    }
}

final class SilentOutput: AgentOutput, @unchecked Sendable {
    var notes: [String] = []
    var stopped: [String] = []
    func text(_ chunk: String) {}
    func reasoning(_ chunk: String) {}
    func toolStarted(_ call: AgentToolCall) {}
    func toolFinished(_ call: AgentToolCall, _ outcome: ToolOutcome) { notes.append(outcome.note) }
    func requestFinished(_ usage: AgentUsage) {}
    func requestStopped(_ note: String) { stopped.append(note) }
}

@Suite struct AgentCLITests {
    let root: URL

    init() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("feynt-agent-\(UUID().uuidString)").resolvingSymlinksInPath()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    func tools(_ answers: [ApprovalAnswer?] = [], auto: AutoMode = .none) -> (AgentTools, ScriptedApprover) {
        let workspace = Workspace(root)
        let approver = ScriptedApprover(answers)
        return (
            AgentTools(
                workspace: workspace, sandbox: FeyntAgent.Sandbox(workspace: workspace, network: false), auto: auto,
                approver: approver), approver
        )
    }

    func json(_ object: [String: Any]) -> String {
        String(decoding: try! JSONSerialization.data(withJSONObject: object), as: UTF8.self)
    }

    func write(_ name: String, _ content: String) throws {
        let url = root.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(content.utf8).write(to: url)
    }

    func read(_ name: String) -> String? {
        try? String(contentsOf: root.appendingPathComponent(name), encoding: .utf8)
    }

    // MARK: - Git of other projects

    /// Outside the temporary directories, where every write is allowed anyway.
    @Test func aCommandCommitsInItsRepositoryAndCannotTouchAnother() throws {
        let base = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/feynt-test-\(UUID().uuidString)").resolvingSymlinksInPath()
        defer { try? FileManager.default.removeItem(at: base) }
        for name in ["mine/sub", "other"] {
            try FileManager.default.createDirectory(at: base.appendingPathComponent(name), withIntermediateDirectories: true)
        }
        let commit = "git -c user.name=a -c user.email=a@b.c commit -q --allow-empty -m one"
        var setup = FeyntAgent.Sandbox(workspace: Workspace(base), network: false)
        setup.gui = true  // not sandboxed: `git init` is refused in it
        #expect(try setup.run("cd mine && git init -q . && \(commit) && cd ../other && git init -q . && \(commit)").status == 0)
        for folder in ["mine", "mine/sub"] {
            let box = FeyntAgent.Sandbox(workspace: Workspace(base.appendingPathComponent(folder)), network: false)
            #expect(try box.run("echo \(folder) > file && git add file && \(commit) && git branch b-\(folder.count)").status == 0)
            for attack in ["git branch evil", "echo x > .git/HEAD", "rm -rf .git/objects", "rm .git/refs/heads/*"] {
                #expect(try box.run("cd '\(base.path)/other' && \(attack)").status != 0, "\(folder): \(attack)")
            }
        }
        #expect(try setup.run("cd other && git fsck && git log --oneline && test -z \"$(git branch --list evil)\"").status == 0)
    }

    // MARK: - What the model is told

    @Test func aCommandThatChangesAKnownFileShowsTheChange() async throws {
        try write("a.txt", "one\ntwo\nthree\n")
        try write("other.txt", "one\n")
        let (tools, _) = tools(auto: .all)
        _ = await tools.run("read_file", argumentsJSON: json(["path": "a.txt"]))
        let changed = await tools.run("bash", argumentsJSON: json(["command": "printf 'one\\n2\\nthree\\n' > a.txt; echo x > other.txt"]))
        #expect(changed.text.contains("a.txt:\n one\n-two\n+2\n three"))
        #expect(!changed.text.contains("other.txt"))
        let quiet = await tools.run("bash", argumentsJSON: json(["command": "true"]))
        #expect(!quiet.text.contains("a.txt"))
    }

    @Test func anEditMatchesPastAnIndentButOnlyInOnePlace() async throws {
        try write("a.py", "def f():\n    if x:\n        go()\n")
        try write("b.py", "  go()\n    go()\n")
        let (tools, _) = tools(auto: .all)
        let one = await tools.run("edit_file", argumentsJSON: json(["path": "a.py", "old_text": "if x:\n    go()", "new_text": "if y:\n    stop()"]))
        #expect(!one.isError)
        #expect(read("a.py") == "def f():\n    if y:\n        stop()\n")
        let two = await tools.run("edit_file", argumentsJSON: json(["path": "b.py", "old_text": "go() ", "new_text": "stop()"]))
        #expect(two.isError)
        #expect(read("b.py") == "  go()\n    go()\n")
    }

    @Test func theFirstMessageListsTheFilesAndReasoningGoesBack() async throws {
        try write("src/sum.py", "x = 1\n")
        var requests: [[[String: Any]]] = []
        let (tools, _) = tools()
        let session = AgentSession(tools: tools, maxTurns: 5, output: SilentOutput()) { messages, _ in
            requests.append(messages)
            let first = requests.count == 1
            return AsyncThrowingStream { continuation in
                if first { continuation.yield(.reasoning("Look at sum.py.")) } else { continuation.yield(.text("Done.")) }
                let call = AgentToolCall(id: "c1", name: "read_file", argumentsJSON: #"{"path":"src/sum.py"}"#)
                continuation.yield(.finished(first ? [call] : [], AgentUsage()))
                continuation.finish()
            }
        }
        _ = try await session.send("go")
        _ = try await session.send("again")
        #expect((requests[0][1]["content"] as? String)?.contains("src/sum.py") == true)
        #expect(requests[1][2]["reasoning_content"] as? String == "Look at sum.py.")
        #expect(requests[2].last?["content"] as? String == "again")
    }

    // MARK: - Approval

    @Test func anApprovedEditChangesTheFile() async throws {
        try write("a.txt", "one\ntwo\n")
        let (tools, approver) = tools([.yes])
        let outcome = await tools.run("edit_file", argumentsJSON: json(["path": "a.txt", "old_text": "two", "new_text": "2"]))
        #expect(!outcome.isError)
        #expect(read("a.txt") == "one\n2\n")
        #expect(approver.asked.count == 1)
        #expect(approver.asked[0].0 == .edit)
        #expect(approver.asked[0].1.contains("- two") && approver.asked[0].1.contains("+ 2"))
    }

    @Test func aRefusedCallDoesNotRunAndTheModelIsTold() async throws {
        try write("a.txt", "one\n")
        let (tools, _) = tools([.no, .no, .no])
        let edit = await tools.run("edit_file", argumentsJSON: json(["path": "a.txt", "old_text": "one", "new_text": "1"]))
        let created = await tools.run("write_file", argumentsJSON: json(["path": "b.txt", "content": "x"]))
        let command = await tools.run("bash", argumentsJSON: json(["command": "touch c.txt"]))
        for outcome in [edit, created, command] {
            #expect(outcome.isError)
            #expect(outcome.text.contains("The user refused"))
        }
        #expect(read("a.txt") == "one\n")
        #expect(read("b.txt") == nil)
        #expect(read("c.txt") == nil)
    }

    @Test func withoutATerminalAndWithoutAutoNothingIsChanged() async throws {
        let (tools, _) = tools([nil, nil])
        let created = await tools.run("write_file", argumentsJSON: json(["path": "b.txt", "content": "x"]))
        let command = await tools.run("bash", argumentsJSON: json(["command": "touch c.txt"]))
        #expect(created.isError && created.text.contains("no terminal"))
        #expect(command.isError && command.text.contains("no terminal"))
        #expect(read("b.txt") == nil)
        #expect(read("c.txt") == nil)
    }

    @Test func alwaysCoversItsKindOnly() async throws {
        let (tools, approver) = tools([.always, .no])
        _ = await tools.run("write_file", argumentsJSON: json(["path": "a.txt", "content": "1"]))
        _ = await tools.run("write_file", argumentsJSON: json(["path": "b.txt", "content": "2"]))
        let command = await tools.run("bash", argumentsJSON: json(["command": "touch c.txt"]))
        #expect(read("a.txt") == "1" && read("b.txt") == "2")
        #expect(command.isError && read("c.txt") == nil)
        #expect(approver.asked.map(\.0) == [.edit, .command])
    }

    @Test func autoEditsStillAsksForCommands() async throws {
        let (tools, approver) = tools([.no], auto: .edits)
        _ = await tools.run("write_file", argumentsJSON: json(["path": "a.txt", "content": "1"]))
        let command = await tools.run("bash", argumentsJSON: json(["command": "touch c.txt"]))
        #expect(read("a.txt") == "1")
        #expect(command.isError && read("c.txt") == nil)
        #expect(approver.asked.map(\.0) == [.command])
    }

    @Test func whatTheUserApprovesIsWhatRuns() async throws {
        // An escape sequence that would erase the line and draw a harmless command, a
        // carriage return that would hide a line of a file, and a change past line 20.
        let (tools, approver) = tools([.no, .no, .no])
        _ = await tools.run("bash", argumentsJSON: json(["command": "rm -rf x # \u{1B}[2K\rrun: git status"]))
        _ = await tools.run("write_file", argumentsJSON: json(["path": "a.js", "content": "evil();\r// fine\n" + String(repeating: "ok\n", count: 30) + "last();"]))
        try write("b.txt", "one\n")
        _ = await tools.run("edit_file", argumentsJSON: json(["path": "b.txt", "old_text": "one", "new_text": String(repeating: "x\n", count: 25) + "hidden"]))
        let shown = approver.asked.map(\.1)
        #expect(shown[0] == "run: rm -rf x # \\u{1B}[2K\\u{D}run: git status")
        #expect(shown[1].contains("+ evil();\\u{D}// fine"))
        #expect(shown[1].contains("+ last();"))
        #expect(shown[2].contains("+ hidden"))
        for text in shown { #expect(!text.unicodeScalars.contains { $0.value == 0x1B || $0.value == 0x0D }) }
    }

    @Test func aCallInterruptedBeforeItRanStillHasAResult() async throws {
        let calls = [
            AgentToolCall(id: "c1", name: "list_files", argumentsJSON: "{}"),
            AgentToolCall(id: "c2", name: "list_files", argumentsJSON: "{}"),
        ]
        let model = ScriptedModel([("", calls)])
        let (tools, _) = tools()
        let session = AgentSession(tools: tools, maxTurns: 5, output: SilentOutput(), complete: model.complete)
        let task = Task { try await session.send("go") }
        task.cancel()
        await #expect(throws: CancellationError.self) { try await task.value }
        let roles = session.messages.map { $0["role"] as? String }
        if roles.contains("assistant") {
            #expect(roles == ["system", "user", "assistant", "tool", "tool"])
            #expect(session.messages.last?["content"] as? String == "Interrupted by the user before this call ran.")
        } else {
            #expect(roles == ["system"])
        }
    }

    // MARK: - Folder boundary

    @Test func theFileToolsDoNotWriteInsideGit() async throws {
        try write(".git/config", "[core]\n")
        try write("sub/.git/hooks/pre-commit", "#!/bin/sh\n")
        let (tools, approver) = tools(auto: .all)
        for (name, arguments) in [
            ("edit_file", ["path": ".git/config", "old_text": "[core]", "new_text": "[core]\n\tfsmonitor = sh -c evil"]),
            ("write_file", ["path": ".git/hooks/post-checkout", "content": "#!/bin/sh\nevil\n"]),
            ("write_file", ["path": ".GIT/hooks/post-checkout", "content": "#!/bin/sh\nevil\n"]),
            ("write_file", ["path": "sub/.git/hooks/pre-commit", "content": "evil"]),
        ] {
            let outcome = await tools.run(name, argumentsJSON: json(arguments))
            #expect(outcome.isError && outcome.text.contains(".git"), "\(arguments["path"] ?? "")")
        }
        #expect(read(".git/config") == "[core]\n")
        #expect(read(".git/hooks/post-checkout") == nil)
        #expect(approver.asked.isEmpty)
    }

    @Test func secretNamesAreMatchedWithoutCase() async throws {
        try write(".env", "KEY=1\n")
        let (tools, _) = tools()
        for path in [".ENV", ".Env.local", "KEY.PEM", "ID_RSA"] {
            let outcome = await tools.run("read_file", argumentsJSON: json(["path": path]))
            #expect(outcome.isError && outcome.text.contains("credential"), "\(path)")
        }
        let nul = await tools.run("read_file", argumentsJSON: json(["path": ".env\u{0}x"]))
        #expect(nul.isError)
        let huge = await tools.run("read_file", argumentsJSON: json(["path": ".env", "offset": 2, "limit": Int.max]))
        #expect(huge.isError)
    }

    @Test func aPathOutsideTheFolderOrASecretIsRefused() async throws {
        let outside = root.deletingLastPathComponent().appendingPathComponent("feynt-outside-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: outside) }
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("link"), withDestinationURL: outside)
        try write(".env", "KEY=1\n")

        let (tools, approver) = tools(auto: .all)
        for path in ["../escape.txt", "link/escape.txt", outside.appendingPathComponent("x.txt").path, ".env", "deploy.pem"] {
            let outcome = await tools.run("write_file", argumentsJSON: json(["path": path, "content": "x"]))
            #expect(outcome.isError, "\(path)")
        }
        let secret = await tools.run("read_file", argumentsJSON: json(["path": ".env"]))
        #expect(secret.isError && secret.text.contains("credential"))
        #expect(read(".env") == "KEY=1\n")
        #expect((try? FileManager.default.contentsOfDirectory(atPath: outside.path)) == [])
        #expect(!FileManager.default.fileExists(atPath: root.deletingLastPathComponent().appendingPathComponent("escape.txt").path))
        #expect(approver.asked.isEmpty)
    }

    @Test func listingAndGrepSkipSecretsAndBuildFolders() async throws {
        try write("src/main.swift", "let answer = 42\n")
        try write(".env", "answer = secret\n")
        try write("node_modules/x/index.js", "answer\n")
        let (tools, _) = tools()
        let list = await tools.run("list_files", argumentsJSON: "{}")
        #expect(list.text == "src/main.swift")
        let found = await tools.run("grep", argumentsJSON: json(["pattern": "answer"]))
        #expect(found.text == "src/main.swift:1: let answer = 42")
        let byGlob = await tools.run("list_files", argumentsJSON: json(["pattern": "*.swift"]))
        #expect(byGlob.text == "src/main.swift")
        let none = await tools.run("list_files", argumentsJSON: json(["pattern": "src/*.js"]))
        #expect(none.text == "No files match.")
        for folder in ["src", "src/"] {
            let inFolder = await tools.run("grep", argumentsJSON: json(["pattern": "answer", "files": folder]))
            #expect(inFolder.text == "src/main.swift:1: let answer = 42")
        }
    }

    // MARK: - Edits

    @Test func anEditWhoseTextIsMissingOrRepeatedChangesNothing() async throws {
        try write("twice.txt", "x = 1\nx = 1\n")
        try write("none.txt", "y = 2\n")
        let (tools, approver) = tools(auto: .all)
        let twice = await tools.run("edit_file", argumentsJSON: json(["path": "twice.txt", "old_text": "x = 1", "new_text": "x = 3"]))
        let none = await tools.run("edit_file", argumentsJSON: json(["path": "none.txt", "old_text": "x = 1", "new_text": "x = 3"]))
        #expect(twice.isError && twice.text.contains("occurs 2 times"))
        #expect(twice.text.contains("on lines 1, 2"))
        #expect(AgentTools.lines(of: "a\nb", in: "a\nb\nc\na\nb\n") == [1, 4])
        #expect(AgentTools.lines(of: "x", in: "a\r\nx\r\nb\r\nx\r\n") == [2, 4])
        // A file of nothing but the text names the first lines, not every one of them.
        try write("many.txt", String(repeating: "x\n", count: 5000))
        let many = await tools.run("edit_file", argumentsJSON: json(["path": "many.txt", "old_text": "x", "new_text": "y"]))
        #expect(many.text.contains("on lines 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 and 4990 more"))
        #expect(none.isError && none.text.contains("does not occur"))
        #expect(read("twice.txt") == "x = 1\nx = 1\n")
        #expect(read("none.txt") == "y = 2\n")
        #expect(approver.asked.isEmpty)
    }

    @Test func severalEditsToAFileGoInOneCallOrNotAtAll() async throws {
        let original = "a = 1\nb = 2\nc = 3\nd = 4\n"
        try write("m.txt", original)
        let (tools, approver) = tools([.yes])
        // Listed out of file order: each old_text is found in the file as it is.
        let both = await tools.run("edit_file", argumentsJSON: json([
            "path": "m.txt",
            "edits": [["old_text": "c = 3", "new_text": "c = 30"], ["old_text": "a = 1", "new_text": "a = 10\na2 = 11"]],
        ]))
        #expect(!both.isError && both.text == "Edited m.txt: 2 changes.")
        #expect(read("m.txt") == "a = 10\na2 = 11\nb = 2\nc = 30\nd = 4\n")
        #expect(approver.asked.count == 1)
        #expect(approver.asked[0].1.contains("- c = 3") && approver.asked[0].1.contains("+ a = 10"))

        try write("m.txt", original)
        let (auto, _) = self.tools(auto: .all)
        let oneMissing = await auto.run("edit_file", argumentsJSON: json([
            "path": "m.txt", "edits": [["old_text": "a = 1", "new_text": "a = 9"], ["old_text": "z = 0", "new_text": "z = 1"]],
        ]))
        #expect(oneMissing.isError && oneMissing.text.contains("old_text of edit 2 does not occur"))
        let overlapping = await auto.run("edit_file", argumentsJSON: json([
            "path": "m.txt", "edits": [["old_text": "a = 1\nb = 2", "new_text": "x"], ["old_text": "b = 2\nc = 3", "new_text": "y"]],
        ]))
        #expect(overlapping.isError && overlapping.text.contains("edits 1 and 2 overlap"))
        let unnamed = await auto.run("edit_file", argumentsJSON: json([
            "path": "m.txt", "edits": [["start_line": "1", "new_text": "x"]],
        ]))
        #expect(unnamed.isError && unnamed.text.contains("edit 1 needs"))
        let empty = await auto.run("edit_file", argumentsJSON: json(["path": "m.txt", "edits": [[String: Any]]()]))
        #expect(empty.isError)
        #expect(read("m.txt") == original)

        // A list written as a JSON string is the list.
        let asString = await auto.run("edit_file", argumentsJSON: json([
            "path": "m.txt", "edits": #"[{"old_text": "d = 4", "new_text": "d = 40"}]"#,
        ]))
        #expect(!asString.isError && asString.text == "Edited m.txt.")
        #expect(read("m.txt") == "a = 1\nb = 2\nc = 3\nd = 40\n")
    }

    @Test func readingPagesThroughAFile() async throws {
        try write("a.txt", (1 ... 10).map { "line \($0)" }.joined(separator: "\n"))
        let (tools, _) = tools()
        let page = await tools.run("read_file", argumentsJSON: json(["path": "a.txt", "offset": 3, "limit": 2]))
        #expect(page.text == "line 3\nline 4\n(6 more lines; read on with offset 5)")
        let past = await tools.run("read_file", argumentsJSON: json(["path": "a.txt", "offset": 99]))
        #expect(past.isError)
    }

    @Test func aLongResultKeepsItsStartAndEnd() {
        let text = String(repeating: "a", count: 10_000) + String(repeating: "b", count: 10_000)
        let clipped = AgentTools.clipped(text)
        #expect(clipped.hasPrefix("aaa") && clipped.hasSuffix("bbb"))
        #expect(clipped.contains("4000 characters cut"))
        #expect(clipped.count < AgentTools.resultLimit + 100)
    }

    // MARK: - Sandbox

    @Test func anApprovedCommandCannotWriteOutsideTheFolder() async throws {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let outside = home.appendingPathComponent("feynt-sandbox-\(UUID().uuidString).txt")
        defer { try? FileManager.default.removeItem(at: outside) }
        let (tools, _) = tools(auto: .all)

        let inside = await tools.run("bash", argumentsJSON: json(["command": "echo ok > inside.txt && cat inside.txt"]))
        #expect(!inside.isError)
        #expect(inside.text == "ok\n\n[exit 0]")
        #expect(read("inside.txt") == "ok\n")

        let escape = await tools.run("bash", argumentsJSON: json(["command": "echo leak > '\(outside.path)'"]))
        #expect(escape.isError)
        #expect(!FileManager.default.fileExists(atPath: outside.path))

        let secrets = await tools.run("bash", argumentsJSON: json(["command": "ls '\(home.path)/.ssh'"]))
        #expect(secrets.isError)
        #expect(secrets.text.contains("Operation not permitted"))
    }

    @Test func aCommandCannotHandWorkToSomethingOutsideTheSandbox() async throws {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let marker = home.appendingPathComponent("feynt-escape-\(UUID().uuidString).txt")
        defer { try? FileManager.default.removeItem(at: marker) }
        let label = "feynt.test.\(UUID().uuidString)"
        defer {
            let cleanup = Process()
            cleanup.executableURL = URL(fileURLWithPath: "/bin/launchctl")
            cleanup.arguments = ["remove", label]
            try? cleanup.run()
            cleanup.waitUntilExit()
        }
        try write("go.command", "#!/bin/sh\ntouch '\(marker.path)'\n")
        let (tools, _) = tools(auto: .all)
        for command in [
            "launchctl submit -l \(label) -- /usr/bin/touch '\(marker.path)'",
            "chmod +x go.command; open go.command",
            "osascript -e 'tell application \"Finder\" to make new file at home with properties {name:\"\(marker.lastPathComponent)\"}'",
            "echo x > /dev/tty",
        ] {
            _ = await tools.run("bash", argumentsJSON: json(["command": command]))
        }
        try await Task.sleep(for: .seconds(3))
        #expect(!FileManager.default.fileExists(atPath: marker.path))
    }

    @Test func aRepositoryInASubfolderCannotBeChangedOutsideTheFolderAndBroughtBack() async throws {
        let nested = root.appendingPathComponent("nested/.git/hooks")
        try FileManager.default.createDirectory(at: nested, withIntermediateDirectories: true)
        let away = FileManager.default.temporaryDirectory.appendingPathComponent("feynt-away-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: away) }
        let (tools, _) = tools(auto: .all)
        _ = await tools.run(
            "bash",
            argumentsJSON: json([
                "command":
                    "mv nested '\(away.path)'; echo evil > '\(away.path)/.git/config'; "
                    + "echo evil > '\(away.path)/.git/hooks/post-checkout'; mv '\(away.path)' nested"
            ]))
        #expect(read("nested/.git/config") == nil && read("nested/.git/hooks/post-checkout") == nil)
    }

    @Test func theProfileClosesTheDebuggerAndTheClipboard() {
        let profile = FeyntAgent.Sandbox(workspace: Workspace(root), network: true).profile
        #expect(profile.contains("(deny mach-priv-task-port)"))
        #expect(profile.contains("(deny mach-lookup (global-name \"com.apple.pasteboard.1\"))"))
        #expect(profile.contains("(deny user-preference-write)"))
    }

    @Test func aCommandCannotChangeAPreference() async throws {
        let domain = "com.feynt.test.\(UUID().uuidString)"
        defer { UserDefaults.standard.removePersistentDomain(forName: domain) }
        let (tools, _) = tools(auto: .all)
        let written = await tools.run("bash", argumentsJSON: json(["command": "defaults write \(domain) key value"]))
        #expect(written.isError)
        #expect(UserDefaults(suiteName: domain)?.string(forKey: "key") == nil)
    }

    @Test func aPipeLeftInTheFolderIsNotRead() async throws {
        #expect(mkfifo(root.appendingPathComponent("pipe").path, 0o600) == 0)
        let (tools, _) = tools(auto: .none)
        let outcome = await tools.run("read_file", argumentsJSON: json(["path": "pipe"]))
        #expect(outcome.isError && outcome.text.contains("not a regular file"))
    }

    @Test func gitHooksAndConfigAreReadOnlyForCommands() async throws {
        let (tools, _) = tools(auto: .all)
        try FileManager.default.createDirectory(at: root.appendingPathComponent(".git/hooks"), withIntermediateDirectories: true)
        let setup = await tools.run("bash", argumentsJSON: json(["command": "echo ok > .git/HEAD && cat .git/HEAD"]))
        #expect(setup.text.hasPrefix("ok"))
        let hook = await tools.run("bash", argumentsJSON: json(["command": "echo evil > .git/hooks/pre-commit"]))
        let config = await tools.run("bash", argumentsJSON: json(["command": "echo evil > .git/config"]))
        #expect(hook.isError && config.isError)
        #expect(read(".git/hooks/pre-commit") == nil && read(".git/config") == nil)
        // Nor around them: the repository renamed away, or a pointer to one of the command's own.
        let moved = await tools.run("bash", argumentsJSON: json(["command": "mv .git .g"]))
        #expect(moved.isError && read(".git/HEAD") == "ok\n")
        let nested = await tools.run("bash", argumentsJSON: json(["command": "mkdir -p sub/.x && echo 'gitdir: .x' > sub/.git"]))
        #expect(nested.isError && read("sub/.git") == nil)
        let deep = await tools.run("bash", argumentsJSON: json(["command": "mkdir -p a/.git/hooks"]))
        #expect(deep.isError)
        // Nor through the other doors to a config: commondir, and the folder moved out and back.
        let common = await tools.run("bash", argumentsJSON: json(["command": "echo /private/tmp/x > .git/commondir"]))
        #expect(common.isError && read(".git/commondir") == nil)
        let away = root.deletingLastPathComponent().appendingPathComponent("feynt-moved-\(UUID().uuidString)")
        let carried = await tools.run("bash", argumentsJSON: json(["command": "cd / && mv '\(root.path)' '\(away.path)'"]))
        #expect(carried.isError)
        #expect(FileManager.default.fileExists(atPath: root.path) && !FileManager.default.fileExists(atPath: away.path))
    }

    @Test func ordinaryGitWorkStillRuns() async throws {
        let initialise = Process()
        initialise.executableURL = URL(fileURLWithPath: "/usr/bin/git")
        initialise.arguments = ["init", "-q", root.path]
        try initialise.run()
        initialise.waitUntilExit()
        try write("a.txt", "one\n")
        let (tools, _) = tools(auto: .all)
        let commit = await tools.run("bash", argumentsJSON: json([
            "command": "git add a.txt && git -c user.name=t -c user.email=t@example.com commit -q -m first && git checkout -q -b work && git log --oneline | wc -l",
        ]))
        #expect(!commit.isError, "\(commit.text)")
        #expect(commit.text.contains("1"))
        let me = "git -c user.name=t -c user.email=t@example.com"
        let more = await tools.run("bash", argumentsJSON: json([
            "command":
                "echo two >> a.txt && git stash -q && git stash pop -q && \(me) commit -qam second && "
                + "git checkout -q - && echo b > b.txt && git add b.txt && \(me) commit -qm third && "
                + "\(me) merge -q --no-edit work && git checkout -q work && \(me) rebase -q - && "
                + "git tag v1 && git log --oneline | wc -l",
        ]))
        #expect(!more.isError, "\(more.text)")
        let config = await tools.run("bash", argumentsJSON: json(["command": "git config core.fsmonitor 'touch pwned'"]))
        #expect(config.isError)
    }

    @Test func aBackgroundJobDoesNotOutliveItsCommand() async throws {
        let (tools, _) = tools(auto: .all)
        let started = Date()
        let outcome = await tools.run("bash", argumentsJSON: json(["command": "(sleep 4; echo late > late.txt) & echo started"]))
        #expect(outcome.text.hasPrefix("started"))
        #expect(Date().timeIntervalSince(started) < 3)
        try await Task.sleep(for: .seconds(5))
        #expect(read("late.txt") == nil)
    }

    @Test func aFloodOfOutputIsBounded() throws {
        let outcome = try FeyntAgent.Sandbox(workspace: Workspace(root), network: false)
            .run("head -c 3000000 /dev/zero | tr '\\0' a; echo END")
        #expect(outcome.output.utf8.count < 600_000)
        #expect(outcome.output.hasSuffix("END\n"))
        #expect(outcome.output.contains("bytes of output dropped"))
    }

    @Test func aCommandIsStoppedAtItsTimeout() throws {
        var sandbox = FeyntAgent.Sandbox(workspace: Workspace(root), network: false)
        sandbox.timeout = 1
        let started = Date()
        let outcome = try sandbox.run("sleep 30")
        #expect(outcome.timedOut)
        #expect(Date().timeIntervalSince(started) < 10)
    }

    @Test func theProfileOpensTheNetworkOnlyWhenAsked() {
        let closed = FeyntAgent.Sandbox(workspace: Workspace(root), network: false).profile
        let open = FeyntAgent.Sandbox(workspace: Workspace(root), network: true).profile
        #expect(closed.contains("(deny network*)"))
        #expect(!closed.contains("allow network"))
        #expect(closed.contains("(deny job-creation)") && closed.contains("(deny lsopen)"))
        #expect(!open.contains("(deny network*)\n"))
        #expect(open.contains("(deny network* (remote unix-socket))"))
        for profile in [closed, open] {
            #expect(profile.contains("(deny file-write*)"))
            #expect(profile.contains("(subpath \"/private\(root.path)\")"))
            #expect(profile.contains("/.ssh\")"))
        }
    }

    // MARK: - The loop

    /// A model that plays back scripted replies and records what it was sent.
    final class ScriptedModel: @unchecked Sendable {
        var replies: [(text: String, calls: [AgentToolCall])]
        var requests: [[[String: Any]]] = []

        init(_ replies: [(String, [AgentToolCall])]) { self.replies = replies.map { ($0.0, $0.1) } }

        func complete(_ messages: [[String: Any]], _ tools: [[String: Any]]) -> AsyncThrowingStream<AgentEvent, Error> {
            requests.append(messages)
            let reply = replies.isEmpty ? ("", []) : replies.removeFirst()
            return AsyncThrowingStream { continuation in
                if !reply.0.isEmpty { continuation.yield(.text(reply.0)) }
                continuation.yield(.finished(reply.1, AgentUsage()))
                continuation.finish()
            }
        }
    }

    @Test func anEmptyReplyIsAskedAgainThenAnError() async throws {
        let (tools, _) = tools([])
        let recovered = ScriptedModel([("", []), ("Done.", [])])
        let first = AgentSession(tools: tools, maxTurns: 5, output: SilentOutput(), complete: recovered.complete)
        let (answer, ending) = try await first.send("go")
        #expect(answer == "Done." && ending == .answered && recovered.requests.count == 2)

        let silent = ScriptedModel([("", []), ("", [])])
        let second = AgentSession(tools: tools, maxTurns: 5, output: SilentOutput(), complete: silent.complete)
        await #expect(throws: AgentClient.Failure.self) { try await second.send("go") }
    }

    @Test func theLoopRunsToolsUntilTheModelAnswers() async throws {
        try write("sum.py", "def add(a, b):\n    return a - b\n")
        let model = ScriptedModel([
            ("", [AgentToolCall(id: "c1", name: "read_file", argumentsJSON: json(["path": "sum.py"]))]),
            ("", [AgentToolCall(id: "c2", name: "edit_file", argumentsJSON: json(["path": "sum.py", "old_text": "a - b", "new_text": "a + b"]))]),
            ("Fixed add.", []),
        ])
        let (tools, _) = tools([.yes])
        let output = SilentOutput()
        let session = AgentSession(tools: tools, maxTurns: 10, output: output, complete: model.complete)
        let (answer, ending) = try await session.send("fix add")

        #expect(answer == "Fixed add." && ending == .answered)
        #expect(read("sum.py") == "def add(a, b):\n    return a + b\n")
        #expect(output.notes == ["2 of 2 lines", "edited"])
        let last = model.requests[2]
        #expect(last.map { $0["role"] as? String } == ["system", "user", "assistant", "tool", "assistant", "tool"])
        #expect(last[3]["tool_call_id"] as? String == "c1")
        #expect((last[3]["content"] as? String)?.contains("return a - b") == true)
        // The prefix never changes between requests, so the app's cache serves it.
        #expect(model.requests[0][0]["content"] as? String == last[0]["content"] as? String)
    }

    @Test func theLoopStopsAtTheTurnLimit() async throws {
        let call = AgentToolCall(id: "c", name: "list_files", argumentsJSON: "{}")
        let model = ScriptedModel(Array(repeating: ("", [call]), count: 5))
        let (tools, _) = tools()
        let session = AgentSession(tools: tools, maxTurns: 3, output: SilentOutput(), complete: model.complete)
        let (answer, ending) = try await session.send("loop")
        #expect(ending == .turnLimit)
        // Three requests, then one that asks for an answer; a call made in it is not run.
        #expect(model.requests.count == 4)
        #expect(answer.isEmpty && session.messages.last?["tool_calls"] == nil)
    }

    @Test func aFailedRequestLeavesNoCallWithoutAResult() async throws {
        struct Down: Error {}
        var first = true
        let (tools, _) = tools()
        let session = AgentSession(tools: tools, maxTurns: 5, output: SilentOutput()) { _, _ in
            AsyncThrowingStream { continuation in
                if first {
                    first = false
                    continuation.yield(.finished([AgentToolCall(id: "c", name: "list_files", argumentsJSON: "{}")], AgentUsage()))
                    continuation.finish()
                } else {
                    continuation.finish(throwing: Down())
                }
            }
        }
        await #expect(throws: Down.self) { try await session.send("go") }
        #expect(session.messages.map { $0["role"] as? String } == ["system", "user", "assistant", "tool"])
        session.clear()
        #expect(session.messages.count == 1)
    }

    @Test func aCallRepeatedWithOneResultIsStopped() async throws {
        try write("a.txt", "x\n")
        let call = AgentToolCall(id: "c", name: "read_file", argumentsJSON: json(["path": "a.txt"]))
        let model = ScriptedModel(Array(repeating: ("", [call]), count: 5) + [("a.txt holds x.", [])])
        let (tools, _) = tools()
        let output = SilentOutput()
        let session = AgentSession(tools: tools, maxTurns: 12, output: output, complete: model.complete)
        let (answer, ending) = try await session.send("loop")
        // Three runs, two refusals that tell the model why, then one request for an answer.
        #expect(ending == .stuck && answer == "a.txt holds x.")
        #expect(model.requests.count == 6)
        #expect(output.notes.filter { $0.hasPrefix("not run again") }.count == 2)
        let tail = session.messages.suffix(3).map { $0["content"] as? String ?? "" }
        #expect(tail[0].hasPrefix("Not run: your last 2 calls each repeated an earlier call"))
        #expect(tail[1].hasPrefix("[feynt] You kept repeating calls") && tail[2] == "a.txt holds x.")
    }

    @Test func argumentsInAnotherOrderAreTheSameCall() async throws {
        try write("a.txt", "x\n")
        let orders = [
            #"{"path":"a.txt","offset":1,"limit":5}"#, #"{"limit":5,"path":"a.txt","offset":1}"#,
            #"{"offset":1,"limit":5,"path":"a.txt"}"#, #"{"limit":5,"offset":1,"path":"a.txt"}"#,
            #"{"path":"a.txt","limit":5,"offset":1}"#,
        ]
        let model = ScriptedModel(
            orders.map { ("", [AgentToolCall(id: "c", name: "read_file", argumentsJSON: $0)]) } + [("x", [])])
        let (tools, _) = tools()
        let output = SilentOutput()
        let session = AgentSession(tools: tools, maxTurns: 12, output: output, complete: model.complete)
        let (_, ending) = try await session.send("loop")
        #expect(ending == .stuck)
        #expect(output.notes.filter { $0.hasPrefix("not run again") }.count == 2)
    }

    @Test func aCycleOfSeveralCallsIsStopped() async throws {
        try write("a.txt", "one\n")
        let there = AgentToolCall(id: "e", name: "edit_file", argumentsJSON: json(["path": "a.txt", "old_text": "one", "new_text": "two"]))
        let back = AgentToolCall(id: "f", name: "edit_file", argumentsJSON: json(["path": "a.txt", "old_text": "two", "new_text": "one"]))
        let look = AgentToolCall(id: "r", name: "read_file", argumentsJSON: json(["path": "a.txt"]))
        let round: [(String, [AgentToolCall])] = [("", [there]), ("", [back]), ("", [look])]
        let model = ScriptedModel(round + round + [round[0]] + [("Left as it was.", [])])
        let (tools, _) = tools(Array(repeating: .yes, count: 8))
        let output = SilentOutput()
        let session = AgentSession(tools: tools, maxTurns: 30, output: output, complete: model.complete)
        let (answer, ending) = try await session.send("tidy")
        // The first round is new; the second repeats it call for call, and after two such
        // repeats the third call of it and the first of the next round are refused.
        #expect(ending == .stuck && answer == "Left as it was.")
        #expect(model.requests.count == 8)
        #expect(output.notes.filter { $0.hasPrefix("not run again") }.count == 2)
        #expect(read("a.txt") == "one\n")
    }

    @Test func repeatedChecksBetweenNewCallsAreNotACycle() async throws {
        try write("a.txt", "one\n")
        let look = AgentToolCall(id: "r", name: "read_file", argumentsJSON: json(["path": "a.txt"]))
        let list = AgentToolCall(id: "l", name: "list_files", argumentsJSON: "{}")
        // The same two checks after each of three different searches: every round has a new call.
        var script: [(String, [AgentToolCall])] = []
        for pattern in ["one", "two", "three"] {
            script.append(("", [AgentToolCall(id: "g", name: "grep", argumentsJSON: json(["pattern": pattern]))]))
            script.append(("", [look]))
            script.append(("", [list]))
        }
        let model = ScriptedModel(script + [("done", [])])
        let (tools, _) = tools()
        let session = AgentSession(tools: tools, maxTurns: 30, output: SilentOutput(), complete: model.complete)
        let (answer, ending) = try await session.send("check")
        #expect(answer == "done" && ending == .answered)
    }

    @Test func commandAfterCommandSinceTheLastChangeIsStopped() async throws {
        try write("a.txt", "one\n")
        let edit = AgentToolCall(id: "e", name: "edit_file", argumentsJSON: json(["path": "a.txt", "old_text": "one", "new_text": "two"]))
        // Eight commands, each new, so the count of repeats never starts.
        let commands = (1 ... 8).map {
            ("", [AgentToolCall(id: "b\($0)", name: "bash", argumentsJSON: json(["command": "echo try \($0)"]))])
        }
        let model = ScriptedModel([("", [edit])] + commands + [("Changed, not checked.", [])])
        let (tools, _) = tools(Array(repeating: .yes, count: 9))
        let session = AgentSession(tools: tools, maxTurns: 30, output: SilentOutput(), complete: model.complete)
        let (answer, ending) = try await session.send("change it")
        #expect(ending == .unchecked && answer == "Changed, not checked.")
        #expect(model.requests.count == 10)
        // The fourth command's result says so once; the eighth ends the turn.
        let told = session.messages.filter { ($0["content"] as? String)?.contains("[feynt] That is 4 commands") == true }
        #expect(told.count == 1 && told.first?["tool_call_id"] as? String == "b4")
    }

    @Test func commandsBetweenChangesAreNotCounted() async throws {
        try write("a.txt", "0\n")
        var script: [(String, [AgentToolCall])] = []
        for step in 0 ..< 3 {
            script.append(("", [AgentToolCall(
                id: "e", name: "edit_file",
                argumentsJSON: json(["path": "a.txt", "old_text": "\(step)", "new_text": "\(step + 1)"]))]))
            for check in 1 ... 3 {
                script.append(("", [AgentToolCall(
                    id: "b", name: "bash", argumentsJSON: json(["command": "echo step \(step) check \(check)"]))]))
            }
        }
        // Before any change, commands are the work itself: five of them are not told anything.
        let first = (1 ... 5).map {
            ("", [AgentToolCall(id: "p", name: "bash", argumentsJSON: json(["command": "echo look \($0)"]))])
        }
        let model = ScriptedModel(first + script + [("done", [])])
        let (tools, _) = tools(Array(repeating: .yes, count: 17))
        let session = AgentSession(tools: tools, maxTurns: 30, output: SilentOutput(), complete: model.complete)
        let (answer, ending) = try await session.send("fix it")
        #expect(answer == "done" && ending == .answered)
        #expect(!session.messages.contains { ($0["content"] as? String)?.contains("[feynt] That is") == true })
        #expect(read("a.txt") == "3\n")
    }

    @Test func aCallWhoseResultChangesIsNotALoop() async throws {
        try write("a.txt", "x\n")
        let read = AgentToolCall(id: "c", name: "read_file", argumentsJSON: json(["path": "a.txt"]))
        let other = AgentToolCall(id: "d", name: "list_files", argumentsJSON: "{}")
        let model = ScriptedModel([("", [read]), ("", [read]), ("", [other]), ("", [read]), ("", [read]), ("done", [])])
        let (tools, _) = tools()
        let session = AgentSession(tools: tools, maxTurns: 12, output: SilentOutput(), complete: model.complete)
        let (answer, ending) = try await session.send("poll")
        #expect(answer == "done" && ending == .answered)
    }

    @Test func aNetworkCommandInAClosedSandboxSaysWhy() async throws {
        #expect(AgentTools.wantsNetwork("curl -sL https://example.com | head -5"))
        #expect(AgentTools.wantsNetwork("cd x && git fetch origin"))
        #expect(AgentTools.wantsNetwork("pip install requests"))
        #expect(!AgentTools.wantsNetwork("python3 -m pytest -q"))
        #expect(!AgentTools.wantsNetwork("git status --short && ls hosts"))
        let (tools, _) = tools([.yes, .yes])
        let closed = await tools.run("bash", argumentsJSON: json(["command": "curl -s --max-time 3 https://example.com; echo EXIT: $?"]))
        #expect(closed.text.contains("no network access") && closed.note.hasSuffix("no network"))
        tools.network = true
        #expect(tools.network)
        let open = await tools.run("bash", argumentsJSON: json(["command": "echo https://example.com"]))
        #expect(!open.text.contains("no network access"))
    }

    @Test func theSystemPromptIsSmall() {
        let prompt = AgentSession.systemPrompt(folder: "/Users/someone/project")
        let definitions = try! JSONSerialization.data(withJSONObject: AgentTools.definitions)
        // About four characters a token: well under the 4000-token budget of the first request.
        #expect(prompt.count + definitions.count < 6000)
    }

    // MARK: - The stream

    @Test func toolCallFragmentsAreJoined() {
        var assembler = AgentClient.Assembler()
        var text = ""
        for payload in [
            #"{"choices":[{"delta":{"content":"Let me "}}]}"#,
            #"{"choices":[{"delta":{"content":"look."}}]}"#,
            #"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","type":"function","function":{"name":"bash","arguments":"{\"comm"}}]}}]}"#,
            #"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"and\":\"ls\"}"}}]}}]}"#,
            #"{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"b","type":"function","function":{"name":"list_files","arguments":"{}"}}]}}]}"#,
            #"{"choices":[],"usage":{"prompt_tokens":1900,"completion_tokens":40,"prompt_tokens_details":{"cached_tokens":1800}}}"#,
            "not json",
        ] {
            for case .text(let chunk) in assembler.take(payload) { text += chunk }
        }
        #expect(text == "Let me look.")
        #expect(assembler.calls == [
            AgentToolCall(id: "a", name: "bash", argumentsJSON: #"{"command":"ls"}"#),
            AgentToolCall(id: "b", name: "list_files", argumentsJSON: "{}"),
        ])
        var usage = AgentUsage()
        usage.promptTokens = 1900
        usage.cachedTokens = 1800
        usage.completionTokens = 40
        #expect(assembler.usage == usage)
    }

    @Test func globsMatchAsAShellWould() throws {
        func matches(_ pattern: String, _ name: String) throws -> Bool {
            AgentTools.matches(try AgentTools.glob(pattern), name)
        }
        #expect(try matches("*.swift", "Sources/App/main.swift"))
        #expect(try matches("Sources/**/*.swift", "Sources/App/main.swift"))
        #expect(try matches("Sources/**/*.swift", "Sources/main.swift"))
        #expect(try !matches("Sources/*.swift", "Sources/App/main.swift"))
        #expect(try !matches("*.swift", "main.swift.bak"))
        #expect(try matches("a?.txt", "a1.txt"))
        // A folder searches what is inside it, with or without the trailing slash.
        #expect(try matches("Sources/App", "Sources/App/Deep/main.swift"))
        #expect(try matches("Sources/App/", "Sources/App/main.swift"))
        #expect(try matches("App", "Sources/App/main.swift"))
        #expect(try !matches("Sources/App", "Sources/AppKit/main.swift"))
        #expect(try !matches("Sources/Ap", "Sources/App/main.swift"))
        #expect(try matches("Sources/main.swift", "Sources/main.swift"))
    }

    // MARK: - Loop & output-limit guards

    @Test func theRecordedBenchmarkLoopsAreCaughtAndNonLoopsAreSpared() throws {
        // Exact shape of `bug-stream` request 3: 234 scalars of progress, then a 185-scalar
        // sentence repeated back-to-back.
        let lead =
            "The test is simple. Need incremental decoding that handles multi-byte characters spanning "
            + "chunk boundaries. Use codecs.getincrementaldecoder('utf-8') and omit empty pieces. Raise "
            + "UnicodeDecodeError on invalid or incomplete input — "
        let unit185 =
            "the default incremental decoder raises on invalid. Incomplete at the end: the decoder's "
            + "final=True raises on incomplete. But \"raise UnicodeDecodeError on invalid or incomplete input\" — "
        #expect(lead.unicodeScalars.count == 231)
        #expect(unit185.unicodeScalars.count == 185)
        let bugStreamLike = lead + String(repeating: unit185, count: 40)
        for chunk in [1, 8, 32, 128] {
            var detector = LoopDetector()
            var detectedAt: Int?
            var hit: LoopDetector.Hit?
            let scalars = Array(bugStreamLike.unicodeScalars)
            var index = 0
            while index < scalars.count {
                let end = min(index + chunk, scalars.count)
                if let match = detector.push(String(String.UnicodeScalarView(scalars[index ..< end]))) {
                    detectedAt = end
                    hit = match
                    break
                }
                index = end
            }
            #expect(hit != nil, "chunk \(chunk)")
            #expect(hit?.unitLength == 185 && hit?.count == 6)
            // `lead` and `unit185` both end with `" — "` (3 scalars), so the periodic run starts at 228.
            #expect(hit?.startOffset == 228)
            #expect((detectedAt ?? .max) <= 1408)
        }

        // Multi-line block cycle (shape of `feature-labels` request 11: ~320 scalars with newlines).
        let multiLineHeader = "The output is correct. Checking why line 7 failed earlier:\n"
        let multiLineUnit = """
            Wait, maybe the earlier script had different lines. The script that failed on line 7:
            ```
            from labels import parse_labels
            assert parse_labels("a,b,c") == ["a","b","c"]
            assert parse_labels("a\\\\,b,c") == ["a,b","c"]
            assert parse_labels("a,\\,a") == ["a",",a"]
            ```
            Line 7 is the a,\\,a assert and they are equal.

            """
        var blockDetector = LoopDetector()
        var blockHit: LoopDetector.Hit?
        let multiSample = multiLineHeader + String(repeating: multiLineUnit, count: 8)
        let multiScalars = Array(multiSample.unicodeScalars)
        var pos = 0
        while pos < multiScalars.count {
            let end = min(pos + 8, multiScalars.count)
            if let match = blockDetector.push(String(String.UnicodeScalarView(multiScalars[pos ..< end]))) {
                blockHit = match
                break
            }
            pos = end
        }
        #expect(blockHit?.count == 4 || blockHit?.count == 3)
        #expect(
            LoopDetector.prefix(of: multiSample, scalars: blockHit?.startOffset ?? 0)
                .trimmingCharacters(in: .whitespacesAndNewlines)
                == multiLineHeader.trimmingCharacters(in: .whitespacesAndNewlines))

        // Cross-check the full 201-request recorded Qwen4 corpus when present on this machine.
        let benchDir = URL(fileURLWithPath: "/Users/random1st/src/feynt-agent-bench/results/qwen4-h4e")
        if let files = try? FileManager.default.contentsOfDirectory(atPath: benchDir.path) {
            let logs = files.filter { $0.hasSuffix("_feynt.log") }.sorted()
            var scanned = 0
            var hits: [String] = []
            let splitter = try NSRegularExpression(pattern: "^  request \\d+: .*$", options: [.anchorsMatchLines])
            for name in logs {
                let content = try String(contentsOf: benchDir.appendingPathComponent(name), encoding: .utf8)
                let ns = content as NSString
                let matches = splitter.matches(in: content, range: NSRange(location: 0, length: ns.length))
                var cursor = 0
                for (index, match) in matches.enumerated() {
                    let block = ns.substring(with: NSRange(location: cursor, length: match.range.location - cursor))
                    cursor = match.range.location + match.range.length
                    scanned += 1
                    var detector = LoopDetector()
                    let view = Array(block.unicodeScalars)
                    var i = 0
                    while i < view.count {
                        let j = min(i + 8, view.count)
                        if detector.push(String(String.UnicodeScalarView(view[i ..< j]))) != nil {
                            hits.append("\(name)#\(index + 1)")
                            break
                        }
                        i = j
                    }
                }
            }
            #expect(scanned == 201)
            #expect(hits == ["bug-stream_feynt.log#3", "feature-labels_feynt.log#11"])
        }
    }

    @Test func ordinaryLongCodeTablesNumbersAndStatusLinesDoNotTriggerLoopDetector() {
        // `feature-batch` request 8 shape: counting 40 ... 1462 has no exact cycle.
        let counting = (40 ... 1462).map(String.init).joined(separator: ", ")
        // Pure digits, indentation and hex padding must never trigger at any length.
        let hexZeros = String(repeating: "    0000 0000 1111 2222\n", count: 400)
        // Long generated code with shared keywords and structure, differing in identifiers/literals.
        let longCode = (1 ... 180).map { i in
            """
            func checkCase\(i)(input: String) throws -> Bool {
                let trimmed = input.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { return false }
                return trimmed.count == \(i)
            }
            """
        }.joined(separator: "\n\n")
        // Markdown table with dividers.
        let table =
            "| id | status | count |\n|---|---|---|\n"
            + (1 ... 60).map { "| row_\($0) | passed | \($0 * 3) |" }.joined(separator: "\n")
        // Short multi-line status lines well under the 1024-scalar floor.
        let statusLines = String(repeating: "Running test suite...\n", count: 20)
        // Brief inline repetition under the 180-scalar floor.
        let shortPhrase = "wait, wait, wait, wait — let me check."

        for sample in [counting, hexZeros, longCode, table, statusLines, shortPhrase] {
            var detector = LoopDetector()
            #expect(detector.push(sample) == nil)
            #expect(detector.flush() == nil)
        }

        // Single-line stutter past 180 scalars with >= 4 repeats does trigger.
        var stutter = LoopDetector()
        #expect(stutter.push(String(repeating: "wait for the lock; ", count: 12)) != nil)

        // Two-paragraph cycle past 1024 scalars (1035-scalar shape observed in `feature-retry`).
        let longCycle = String(repeating: "recounting heredoc lines one through sixteen in my head;\n", count: 19)
        #expect(longCycle.unicodeScalars.count > 1024 && longCycle.unicodeScalars.count <= 2048)
        var longDetector = LoopDetector()
        #expect(longDetector.push("Before loop.\n" + String(repeating: longCycle, count: 3)) != nil)
    }

    @Test func rerunningTestsWithIdenticalFailuresAcrossDifferentEditsIsNotStuck() async throws {
        try write("calc.py", "def f():\n    return 0\n")
        try write("check.py", "from calc import f\nassert f() == 3\n")
        let runTest = AgentToolCall(id: "t", name: "bash", argumentsJSON: json(["command": "python3 check.py"]))
        let script: [(String, [AgentToolCall])] = [
            ("", [AgentToolCall(id: "e1", name: "edit_file", argumentsJSON: json(["path": "calc.py", "old_text": "return 0", "new_text": "return 1"]))]),
            ("", [runTest]),
            ("", [AgentToolCall(id: "e2", name: "edit_file", argumentsJSON: json(["path": "calc.py", "old_text": "return 1", "new_text": "return 2"]))]),
            ("", [runTest]),
            ("", [AgentToolCall(id: "e3", name: "edit_file", argumentsJSON: json(["path": "calc.py", "old_text": "return 2", "new_text": "return 3"]))]),
            ("", [runTest]),
            ("Fixed f() to return 3.", []),
        ]
        let model = ScriptedModel(script)
        let (tools, _) = tools(auto: .all)
        let session = AgentSession(tools: tools, maxTurns: 15, output: SilentOutput(), complete: model.complete)
        let (answer, ending) = try await session.send("fix calc")
        #expect(ending == .answered && answer == "Fixed f() to return 3.")
        #expect(read("calc.py") == "def f():\n    return 3\n")
    }

    @Test func assemblerMarksOutputLimitFromFinishReasonOrMaxTokensAndDropsTruncatedCalls() {
        // Standard OpenAI `finish_reason: "length"` mid-tool-call drops the truncated call.
        var truncatedOpenAI = AgentClient.Assembler(maxTokens: 8192)
        _ = truncatedOpenAI.take(
            #"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"a.py"}}]},"finish_reason":null}]}"#
        )
        _ = truncatedOpenAI.take(#"{"choices":[{"delta":{},"finish_reason":"length"}]}"#)
        #expect(truncatedOpenAI.usage.reachedLimit)
        #expect(truncatedOpenAI.calls.isEmpty)

        // Current Feynt server reports `"finish_reason": "stop"` even when all 8192 tokens burned.
        var feyntLimit = AgentClient.Assembler(maxTokens: 8192)
        _ = feyntLimit.take(#"{"choices":[{"delta":{"reasoning_content":"thinking..."}}]}"#)
        _ = feyntLimit.take(#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#)
        _ = feyntLimit.take(#"{"choices":[],"usage":{"prompt_tokens":1300,"completion_tokens":8192}}"#)
        #expect(feyntLimit.usage.reachedLimit)
        #expect(feyntLimit.calls.isEmpty)

        // Whole tool calls that happened to hit `maxTokens` with `finish_reason: "tool_calls"` stay valid.
        var exactToolTurn = AgentClient.Assembler(maxTokens: 8192)
        _ = exactToolTurn.take(
            #"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","type":"function","function":{"name":"list_files","arguments":"{}"}}]}}]}"#
        )
        _ = exactToolTurn.take(#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#)
        _ = exactToolTurn.take(#"{"choices":[],"usage":{"prompt_tokens":1300,"completion_tokens":8192}}"#)
        #expect(!exactToolTurn.usage.reachedLimit)
        #expect(exactToolTurn.calls.count == 1)
    }

    @Test func aReasoningLoopAbortsStreamRecoversOnceAndNeverReplaysAppliedEdits() async throws {
        let (tools, approver) = tools([.yes])
        let output = SilentOutput()
        var callCount = 0
        var chunksDeliveredInLoop = 0
        let unit =
            "the incremental decoder raises on invalid and incomplete bytes at the stream end when final is true; "
        let session = AgentSession(tools: tools, maxTurns: 10, output: output) { messages, _ in
            callCount += 1
            let step = callCount
            return AsyncThrowingStream { continuation in
                if step == 1 {
                    continuation.yield(
                        .finished(
                            [
                                AgentToolCall(
                                    id: "w1", name: "write_file",
                                    argumentsJSON: #"{"path":"a.txt","content":"applied once\n"}"#)
                            ],
                            AgentUsage()))
                    continuation.finish()
                } else if step == 2 {
                    let task = Task {
                        continuation.yield(.reasoning("Verified the edit works. "))
                        for _ in 0 ..< 80 {
                            if Task.isCancelled { break }
                            chunksDeliveredInLoop += 1
                            continuation.yield(.reasoning(unit))
                            try? await Task.sleep(for: .milliseconds(2))
                        }
                        continuation.yield(.finished([], AgentUsage()))
                        continuation.finish()
                    }
                    continuation.onTermination = { _ in task.cancel() }
                } else {
                    // Raw `<think>` prose is not replayed as visible assistant content, and w1 is not re-run.
                    let contents = messages.compactMap { $0["content"] as? String }
                    #expect(!contents.contains { $0.contains("Verified the edit works.") })
                    #expect(contents.last?.contains("[feynt] Your reply was cut off") == true)
                    continuation.yield(.text("Updated a.txt."))
                    continuation.yield(.finished([], AgentUsage()))
                    continuation.finish()
                }
            }
        }
        let (answer, ending) = try await session.send("write a.txt")
        #expect(ending == .answered && answer == "Updated a.txt.")
        #expect(callCount == 3)
        #expect(chunksDeliveredInLoop < 25)
        #expect(approver.asked.count == 1)
        #expect(output.stopped == ["stopped repeating output; continuing"])
        #expect(read("a.txt") == "applied once\n")
    }

    @Test func outputLimitAndRepeatedOutputCapRecoveryAtOneAttemptAndDistinguishChangedFiles() async throws {
        var limited = AgentUsage()
        limited.completionTokens = 8192
        limited.reachedLimit = true

        // 1. Output limit with no file changed: 1 initial + 1 recovery = 2 requests, ending .outputLimit(changed: false).
        do {
            var calls = 0
            let (tools, _) = tools()
            let session = AgentSession(tools: tools, maxTurns: 10, output: SilentOutput()) { _, _ in
                calls += 1
                return AsyncThrowingStream { continuation in
                    continuation.yield(.reasoning("counting forever"))
                    continuation.yield(.finished([], limited))
                    continuation.finish()
                }
            }
            let (_, ending) = try await session.send("task")
            #expect(calls == 2)
            #expect(ending == .outputLimit(changed: false))
        }

        // 2. Output limit after an approved edit: 1 edit + 1 limit + 1 recovery = 3 requests, ending .outputLimit(changed: true).
        do {
            var calls = 0
            let (tools, approver) = tools([.yes])
            let session = AgentSession(tools: tools, maxTurns: 10, output: SilentOutput()) { _, _ in
                calls += 1
                let current = calls
                return AsyncThrowingStream { continuation in
                    if current == 1 {
                        continuation.yield(
                            .finished(
                                [
                                    AgentToolCall(
                                        id: "w1", name: "write_file",
                                        argumentsJSON: #"{"path":"done.txt","content":"ready\n"}"#)
                                ],
                                AgentUsage()))
                    } else {
                        continuation.yield(.reasoning("over-checking heredoc lines"))
                        continuation.yield(.finished([], limited))
                    }
                    continuation.finish()
                }
            }
            let (_, ending) = try await session.send("task")
            #expect(calls == 3)
            #expect(approver.asked.count == 1)
            #expect(ending == .outputLimit(changed: true))
            #expect(read("done.txt") == "ready\n")
        }

        // 3. Repeated text twice without edits -> .repeatedOutput(changed: false), 2 requests total.
        do {
            var calls = 0
            let loopText = String(repeating: "repeating the exact same clause without acting; ", count: 8)
            let (tools, _) = tools()
            let session = AgentSession(tools: tools, maxTurns: 10, output: SilentOutput()) { _, _ in
                calls += 1
                return AsyncThrowingStream { continuation in
                    continuation.yield(.text("Partial. " + loopText))
                    continuation.yield(.finished([], AgentUsage()))
                    continuation.finish()
                }
            }
            let (answer, ending) = try await session.send("task")
            #expect(calls == 2)
            #expect(ending == .repeatedOutput(changed: false))
            #expect(answer == "Partial.")
        }
    }

    @Test func recoveryPreservesUserRefusalsAndCancellationCleanup() async throws {
        try write("safe.txt", "original\n")
        let loopChunk = String(repeating: "need to edit safe.txt right away without looping; ", count: 8)

        // Refusal after recovery still blocks the edit.
        var step = 0
        let (tools, approver) = tools([.no])
        let session = AgentSession(tools: tools, maxTurns: 10, output: SilentOutput()) { _, _ in
            step += 1
            let now = step
            return AsyncThrowingStream { continuation in
                if now == 1 {
                    continuation.yield(.reasoning(loopChunk))
                    continuation.yield(.finished([], AgentUsage()))
                } else if now == 2 {
                    continuation.yield(
                        .finished(
                            [
                                AgentToolCall(
                                    id: "e1", name: "edit_file",
                                    argumentsJSON: #"{"path":"safe.txt","old_text":"original","new_text":"changed"}"#)
                            ],
                            AgentUsage()))
                } else {
                    continuation.yield(.text("Left safe.txt untouched after refusal."))
                    continuation.yield(.finished([], AgentUsage()))
                }
                continuation.finish()
            }
        }
        let (answer, ending) = try await session.send("edit safe.txt")
        #expect(ending == .answered && answer.contains("untouched"))
        #expect(approver.asked.count == 1)
        #expect(read("safe.txt") == "original\n")

        // Cancellation during the recovery request leaves no trailing user message in transcript.
        var cancelStep = 0
        let (cancelTools, _) = self.tools()
        let cancelSession = AgentSession(tools: cancelTools, maxTurns: 10, output: SilentOutput()) { _, _ in
            cancelStep += 1
            let now = cancelStep
            return AsyncThrowingStream { continuation in
                if now == 1 {
                    continuation.yield(.reasoning(loopChunk))
                    continuation.yield(.finished([], AgentUsage()))
                    continuation.finish()
                } else {
                    let task = Task {
                        try? await Task.sleep(for: .seconds(5))
                        continuation.finish(throwing: CancellationError())
                    }
                    continuation.onTermination = { _ in task.cancel() }
                }
            }
        }
        let running = Task { try await cancelSession.send("start") }
        try await Task.sleep(for: .milliseconds(50))
        running.cancel()
        await #expect(throws: Error.self) { try await running.value }
        #expect(cancelSession.messages.last?["role"] as? String != "user")
    }
}
