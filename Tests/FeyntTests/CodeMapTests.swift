import Foundation
import Testing

@testable import FeyntAgent

// @s5d:component comp.code-map
// The map of definitions in the first message, and the uses named after an edit (feat.feynt.code-map).

@Suite struct CodeMapTests {
    let root: URL

    init() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("feynt-map-\(UUID().uuidString)").resolvingSymlinksInPath()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    private func write(_ path: String, _ text: String) throws {
        let url = root.appendingPathComponent(path)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: url)
    }

    private func tools() -> AgentTools {
        let workspace = Workspace(root)
        return AgentTools(
            workspace: workspace, sandbox: FeyntAgent.Sandbox(workspace: workspace, network: false), auto: .all, approver: NobodyToAsk())
    }

    private struct NobodyToAsk: AgentApprover {
        func ask(_ kind: ApprovalKind, _ summary: String) async -> ApprovalAnswer? { nil }
    }

    private func names(_ text: String, _ type: String) -> [String] {
        CodeMap.definitions(in: text, extension: type).map { "\($0.name) \($0.line)" }
    }

    @Test func definitionsAreFoundInEachLanguage() {
        #expect(names("import os\n\nclass A(B):\n    async def run(self):\n        pass\n\ndef total(x):\n    return x\n", "py")
            == ["A 3", "run 4", "total 7"])
        #expect(names("public final class A {\n    @Test private static func b() {}\n    class func c() {}\n}\nextension D {}\nlet e = 1\n", "swift")
            == ["A 1", "b 2", "c 3", "D 5"])
        #expect(names("export default async function load() {}\nexport const add = (a, b) => a + b\nconst n = 3\nclass K {\n  async go(x) {\n    if (x) {\n    }\n  }\n}\nexport interface P {}\n", "ts")
            == ["load 1", "add 2", "K 4", "go 5", "P 10"])
        #expect(names("func Run() {}\nfunc (s *Server) Stop() {}\ntype Server struct {}\n", "go")
            == ["Run 1", "Stop 2", "Server 3"])
        #expect(names("pub(crate) async fn go() {}\nimpl X {\n    fn inner(&self) {}\n}\npub struct X;\n", "rs")
            == ["go 1", "inner 3", "X 5"])
        #expect(names("public class A {\n    private final Foo x = new Foo();\n    public static List<String> all(int n) {\n        return find(n);\n    }\n}\n", "java")
            == ["A 1", "all 3"])
        #expect(names("data class A(val x: Int)\nsuspend fun String.load(): Int = 1\n", "kt") == ["A 1", "load 2"])
        #expect(names("def x():\n", "txt").isEmpty)
    }

    @Test func aNumberedFamilyIsOneEntry() {
        let text = (1 ... 5).map { "def rate_00\($0)():\n    pass\n" }.joined() + "def other():\n    pass\n"
        #expect(CodeMap.entries(CodeMap.definitions(in: text, extension: "py")).map(\.text)
            == ["rate_001 to rate_005 1-9", "other 11"])
    }

    @Test func theFirstMessageNamesDefinitionsAndLines() throws {
        try write("shop/cart.py", "import os\n\n\n\ndef total(x):\n    return x\n")
        try write("notes.txt", "hello\n")
        let text = try #require(tools().overview(task: "fix it"))
        #expect(text.contains("\nshop/cart.py: total 5"))
        #expect(text.contains("\nnotes.txt\n"))
    }

    @Test func aFolderWithoutSourcesGetsThePlainList() throws {
        try write("notes.txt", "hello\n")
        #expect(tools().overview(task: "fix it") == "Files in the folder:\nnotes.txt")
    }

    @Test func theMapStaysSmallAndKeepsWhatTheTaskNames() throws {
        var files: [(path: String, definitions: [CodeMap.Definition])] = []
        for file in 0 ..< 60 {
            let suffix = String(UnicodeScalar(UInt8(97 + file % 26))) + String(UnicodeScalar(UInt8(97 + file / 26)))
            files.append((
                "src/\(suffix).py",
                (0 ..< 40).map { .init(name: "work_\(suffix)_" + String(repeating: "x", count: $0 % 9) + "q\($0)z", line: $0 + 1, indent: 0) }))
        }
        files[59].definitions.append(.init(name: "find_me", line: 99, indent: 0))
        let map = CodeMap.choose(files, task: "repair find_me please")
        #expect(map.values.map(\.count).reduce(0, +) <= CodeMap.limit)
        #expect(map[files[59].path]?.contains("find_me 99") == true)
        #expect(map.values.allSatisfy { $0.count <= CodeMap.fileLimit })
    }

    @Test func aLargeFolderShowsOnlyTheFilesTheTaskMentions() throws {
        for index in 0 ..< 160 { try write("src/f\(index).py", "def job_\(index)():\n    pass\n") }
        let text = try #require(tools().overview(task: "job_77 is wrong"))
        #expect(text.hasPrefix("The folder has 160 files, in:\nsrc/ (160 files)"))
        #expect(text.contains("src/f77.py: job_77 1"))
        #expect(!text.contains("job_78"))
    }

    @Test func onlyTheInnermostChangedDefinitionCounts() {
        let old = "class A:\n    def one(self):\n        return 1\n\n    def two(self):\n        return 2\n\nLIMIT = 1\n"
        #expect(CodeMap.changed(old: old, new: old.replacingOccurrences(of: "return 2", with: "return 3"), extension: "py") == ["two"])
        #expect(CodeMap.changed(old: old, new: old.replacingOccurrences(of: "LIMIT = 1", with: "LIMIT = 2"), extension: "py") == [])
        #expect(CodeMap.changed(old: old, new: old + "def three():\n    pass\n", extension: "py") == [])
    }

    @Test func anEditNamesThePlacesThatUseTheFunctionOnce() async throws {
        try write("price.py", "def total(x):\n    return x\n")
        try write("cart.py", "from price import total\n\ndef show():\n    print(total(1))\n")
        let tools = tools()
        func edit(_ old: String, _ new: String) async -> ToolOutcome {
            await tools.run("edit_file", argumentsJSON: "{\"path\":\"price.py\",\"old_text\":\"\(old)\",\"new_text\":\"\(new)\"}")
        }
        let first = await edit("return x", "return x + 1")
        #expect(first.text.hasPrefix("Edited price.py.\n"))
        #expect(first.text.contains("\ncart.py:4: print(total(1))"))
        #expect(!first.text.contains("cart.py:1"))
        let second = await edit("x + 1", "x + 2")
        #expect(second.text == "Edited price.py.")
    }

    @Test func aNameDefinedTwiceIsNotTraced() async throws {
        try write("a.py", "def total(x):\n    return x\n")
        try write("b.py", "def total(x):\n    return 0\n\nprint(total(1))\n")
        let result = await tools().run(
            "edit_file", argumentsJSON: #"{"path":"a.py","old_text":"return x","new_text":"return 1"}"#)
        #expect(result.text == "Edited a.py.")
    }

    @Test func aLongFileIsReadInPartWithAnOutline() async throws {
        var lines = (1 ... 500).map { "x\($0) = \($0)" }
        lines[449] = "def late():"
        try write("long.py", lines.joined(separator: "\n") + "\n")
        try write("long.txt", lines.joined(separator: "\n") + "\n")
        let tools = tools()
        let part = await tools.run("read_file", argumentsJSON: #"{"path":"long.py"}"#)
        #expect(part.text.contains("\nx200 = 200\n(300 more lines") && !part.text.contains("x201"))
        #expect(part.text.contains("late 450"))
        let rest = await tools.run("read_file", argumentsJSON: #"{"path":"long.py","offset":450,"limit":2}"#)
        #expect(rest.text.hasPrefix("def late():\nx451 = 451\n(49 more lines"))
        let plain = await tools.run("read_file", argumentsJSON: #"{"path":"long.txt"}"#)
        #expect(plain.text.contains("x400 = 400\n(100 more lines; read on with offset 401)"))
    }
}
