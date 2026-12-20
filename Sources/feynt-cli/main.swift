import AppKit
import CEdit
import FeyntAgent
import Foundation

// @s5d:component comp.agent-cli
// The `feynt` command: a coding agent for the current folder on the model the running app
// has loaded. The agent itself is FeyntAgent; this file is the terminal around it.

let usage = """
    feynt - a coding agent for this folder, on the model Feynt has loaded

    Usage:
      feynt                 start a session in the current folder
      feynt -p "<task>"     run one task and print the answer (the task may come on stdin)

    Options:
      --auto edits|all      do not ask before edits, or before edits and commands
      --no-network          keep shell commands off the internet (open by default)
      --gui                 run shell commands without the sandbox, so they can drive
                            apps with open and osascript
      --think <level>       how much the model reasons before it acts: off, low (the
                            default), high or xhigh
      --model <id>          a model other than the one selected in Feynt
      --port <n>            the app's port (default: its setting, else 19234)
      --max-turns <n>       requests per task before giving up (default 40)
      --timing              print what each request and tool call took
      --version, --help

    Edits and shell commands ask first: y runs it, n refuses, a approves that kind for the
    session. Commands run in a sandbox that can write only inside this folder.
    In a session: /clear forgets the conversation, /think off|low|high|xhigh sets how hard
    the model reasons, /network on|off opens or closes the internet for shell commands,
    /exit or Ctrl-D leaves. The arrow keys edit the line and recall earlier ones.
    """

struct Options {
    var task: String?
    var printMode = false
    var auto = AutoMode.none
    /// Open: the agent is used against live sites and package registries, and a closed
    /// default made it fail there. The rest of the sandbox (credentials, writes outside
    /// the folder, local sockets) stays closed either way.
    var network = true
    var gui = false
    /// Low, not off. Without reasoning the model took 18 to 32 requests for an edit in a
    /// project whose tests could not run, trying one check after another; with `low` it
    /// took 9 to 12 and half the time, and a task whose tests do run went from 8 requests
    /// to 5. A question answered from two files costs the same either way.
    var think: String? = "low"
    var model: String?
    var port: Int?
    var maxTurns = 40
    var timing = false
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("feynt: \(message)\n".utf8))
    exit(1)
}

func parse(_ arguments: [String]) -> Options {
    var options = Options()
    var index = 0
    func value(_ flag: String) -> String {
        index += 1
        guard index < arguments.count else { fail("\(flag) needs a value") }
        return arguments[index]
    }
    while index < arguments.count {
        let argument = arguments[index]
        switch argument {
        case "-h", "--help":
            print(usage)
            exit(0)
        case "--version":
            print("feynt \(version())")
            exit(0)
        case "-p", "--print":
            options.printMode = true
            if index + 1 < arguments.count, !arguments[index + 1].hasPrefix("--") {
                options.task = value(argument)
            }
        case "--auto":
            guard let mode = AutoMode(rawValue: value(argument)), mode != .none else {
                fail("--auto takes edits or all")
            }
            options.auto = mode
        case "--network": options.network = true
        case "--no-network": options.network = false
        case "--gui": options.gui = true
        case "--think":
            // The level is optional, so only a word that is one is taken as it; `off` is
            // what /think calls no reasoning, and it used to be left over as a stray argument.
            let next = index + 1 < arguments.count ? arguments[index + 1].lowercased() : ""
            if AgentClient.reasoningLevels.contains(next) {
                options.think = next
                index += 1
            } else if next == "off" {
                options.think = nil
                index += 1
            } else {
                options.think = "high"
            }
        case "--timing": options.timing = true
        case "--model": options.model = value(argument)
        case "--port":
            guard let port = Int(value(argument)), (1 ... 65535).contains(port) else { fail("--port takes a port number") }
            options.port = port
        case "--max-turns":
            guard let turns = Int(value(argument)), turns > 0 else { fail("--max-turns takes a positive number") }
            options.maxTurns = turns
        default:
            fail("unknown option \(argument); see feynt --help")
        }
        index += 1
    }
    return options
}

/// The app's version: the binary lives in Feynt.app/Contents/MacOS, behind Homebrew's link.
func version() -> String {
    // Not arguments[0]: started as `feynt` from PATH it is that bare word, which resolved
    // against the current folder and made the installed command call itself "dev".
    let binary = (Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0]))
        .resolvingSymlinksInPath()
    let plist = binary.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Info.plist")
    let info = (try? Data(contentsOf: plist)).flatMap {
        try? PropertyListSerialization.propertyList(from: $0, format: nil) as? [String: Any]
    }
    return info?["CFBundleShortVersionString"] as? String ?? "dev"
}

let appIdentifier = "com.random1st.feynt"

func storedPort() -> Int? {
    // Installed, the binary is inside Feynt.app and the app's settings are its own: a suite
    // named after its own bundle reads nothing and makes Foundation log a complaint each run.
    let defaults =
        Bundle.main.bundleIdentifier == appIdentifier ? UserDefaults.standard : UserDefaults(suiteName: appIdentifier)
    return defaults?.object(forKey: "port") as? Int
}

/// Feynt answers, started here if it was not running.
func connect(_ client: AgentClient) async {
    if await client.isHealthy() { return }
    guard let app = NSWorkspace.shared.urlForApplication(withBundleIdentifier: appIdentifier) else {
        fail("Feynt is not running on \(client.base.absoluteString) and Feynt.app was not found")
    }
    Terminal.note("starting Feynt...")
    let configuration = NSWorkspace.OpenConfiguration()
    configuration.activates = false
    _ = try? await NSWorkspace.shared.openApplication(at: app, configuration: configuration)
    for _ in 0 ..< 120 {
        try? await Task.sleep(for: .milliseconds(500))
        if await client.isHealthy() { return }
    }
    fail("Feynt did not answer on \(client.base.absoluteString) within 60 s")
}

enum Terminal {
    static let interactive = isatty(STDIN_FILENO) == 1 && isatty(STDERR_FILENO) == 1
    static let colors = isatty(STDERR_FILENO) == 1 && ProcessInfo.processInfo.environment["NO_COLOR"] == nil

    static func dim(_ text: String) -> String { colors ? "\u{1B}[2m\(text)\u{1B}[0m" : text }
    static func bold(_ text: String) -> String { colors ? "\u{1B}[1m\(text)\u{1B}[0m" : text }

    static func error(_ text: String) { FileHandle.standardError.write(Data(text.utf8)) }
    static func note(_ text: String) { error(dim(text) + "\n") }
    static func out(_ text: String) {
        FileHandle.standardOutput.write(Data(text.utf8))
    }
}

/// Prints the session. In `-p` mode only the answer goes to stdout, so the command pipes.
final class Screen: AgentOutput, @unchecked Sendable {
    private let lock = NSLock()
    private let answerOnStdout: Bool
    private let timing: Bool
    /// When the request or the tool call in flight began.
    private var mark = Date()
    private var midLine = false
    private var midReasoning = false
    private(set) var requests = 0
    private(set) var last = AgentUsage()

    init(answerOnStdout: Bool, timing: Bool) {
        self.answerOnStdout = answerOnStdout
        self.timing = timing
    }

    func beginTurn() { lock.withLock { mark = Date() } }

    private func breakLine() {
        endReasoning()
        if midLine {
            if answerOnStdout { Terminal.out("\n") } else { Terminal.error("\n") }
            midLine = false
        }
    }

    /// Reasoning is on stderr whatever the answer is on, so its line ends there: counted
    /// with the answer's, it put a stray newline into a piped answer and none after itself.
    private func endReasoning() {
        if midReasoning { Terminal.error("\n") }
        midReasoning = false
    }

    func text(_ chunk: String) {
        lock.withLock {
            endReasoning()
            // The answer on a pipe is data and goes out as it is; on a screen it is text a
            // model wrote, and its control characters are spelled out.
            if answerOnStdout {
                Terminal.out(isatty(STDOUT_FILENO) == 1 ? AgentText.visible(chunk) : chunk)
            } else {
                Terminal.error(AgentText.visible(chunk))
            }
            if let last = chunk.last { midLine = !last.isNewline }
        }
    }

    func reasoning(_ chunk: String) {
        lock.withLock {
            if midLine, !answerOnStdout {
                Terminal.error("\n")
                midLine = false
            }
            guard let last = chunk.last else { return }
            Terminal.error(Terminal.dim(AgentText.visible(chunk)))
            // `isNewline`: "\r\n" is one character and has no "\n" suffix.
            midReasoning = !last.isNewline
        }
    }

    func toolStarted(_ call: AgentToolCall) {
        lock.withLock {
            breakLine()
            Terminal.error(
                Terminal.bold("● \(AgentText.visible(call.name))") + " " + AgentText.visible(Self.argument(of: call)) + "\n")
            mark = Date()
        }
    }

    func toolFinished(_ call: AgentToolCall, _ outcome: ToolOutcome) {
        lock.withLock {
            let note = outcome.note.split(separator: "\n").first.map(String.init) ?? ""
            // A call that asked first includes the wait for the answer.
            let took = timing ? String(format: " (%.0f ms)", Date().timeIntervalSince(mark) * 1000) : ""
            Terminal.error(Terminal.dim("  └ \(AgentText.visible(String(note.prefix(200))))\(took)") + "\n")
            mark = Date()
        }
    }

    func requestFinished(_ usage: AgentUsage) {
        lock.withLock {
            requests += 1
            last = usage
            // The next request starts now unless a tool call comes first.
            defer { mark = Date() }
            guard timing else { return }
            breakLine()
            Terminal.note(
                String(
                    format: "  request %d: %.1f s; prompt %d, %d new in %.0f ms; %d out at %.0f tok/s",
                    requests, Date().timeIntervalSince(mark), usage.promptTokens,
                    usage.promptTokens - usage.cachedTokens, usage.prefillMilliseconds,
                    usage.completionTokens, usage.tokensPerSecond))
        }
    }

    func requestStopped(_ note: String) {
        lock.withLock {
            requests += 1
            defer { mark = Date() }
            breakLine()
            if timing {
                Terminal.note(String(format: "  request %d: %.1f s; %@", requests, Date().timeIntervalSince(mark), note))
            } else {
                Terminal.note("  (\(note))")
            }
        }
    }

    func endTurn(seconds: Double) {
        lock.withLock {
            breakLine()
            Terminal.note(
                String(
                    format: "%d request%@, %.1f s, context %d tokens",
                    requests, requests == 1 ? "" : "s", seconds, last.promptTokens + last.completionTokens))
            requests = 0
        }
    }

    /// The argument a person would look for: the path, the pattern, the command.
    static func argument(of call: AgentToolCall) -> String {
        let arguments = (try? JSONSerialization.jsonObject(with: Data(call.argumentsJSON.utf8))) as? [String: Any]
        for key in ["command", "path", "pattern"] {
            if let value = arguments?[key] as? String {
                let line = value.split(separator: "\n", omittingEmptySubsequences: true).first.map(String.init) ?? ""
                return line.count > 160 ? line.prefix(160) + "..." : line
            }
        }
        return ""
    }
}

/// Asks on the terminal. Without one - a pipe, or `-p` - there is nobody to ask.
struct TerminalApprover: AgentApprover {
    let canAsk: Bool

    func ask(_ kind: ApprovalKind, _ summary: String) async -> ApprovalAnswer? {
        guard canAsk else { return nil }
        Terminal.error(summary + "\n")
        while true {
            Terminal.error(Terminal.bold(kind == .edit ? "Apply? " : "Run? ") + "[y]es / [n]o / [a]lways: ")
            guard let line = readLine() else { return .no }
            switch line.trimmingCharacters(in: .whitespaces).lowercased() {
            case "y", "yes": return .yes
            case "n", "no", "": return .no
            case "a", "always": return .always
            default: continue
            }
        }
    }
}

/// Ctrl-C stops the request or command in flight; at the prompt, the second one exits.
final class Interrupts: @unchecked Sendable {
    private let lock = NSLock()
    private var turn: Task<Void, Never>?
    private var lastAtPrompt = Date.distantPast
    private let source = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
    var tools: AgentTools?

    init() {
        signal(SIGINT, SIG_IGN)
        source.setEventHandler { [weak self] in self?.fired() }
        source.resume()
    }

    func running(_ task: Task<Void, Never>?) { lock.withLock { turn = task } }

    private func fired() {
        if let task = lock.withLock({ turn }) {
            task.cancel()
            tools?.interrupt()
            return
        }
        let now = Date()
        let previous = lock.withLock { () -> Date in
            defer { lastAtPrompt = now }
            return lastAtPrompt
        }
        if now.timeIntervalSince(previous) < 2 {
            Terminal.error("\n")
            exit(130)
        }
        Terminal.note("\n(Ctrl-C again to exit)")
    }
}

func run() async -> Int32 {
    var options = parse(Array(CommandLine.arguments.dropFirst()))
    let piped = isatty(STDIN_FILENO) != 1
    if options.task == nil, options.printMode || piped {
        let input = String(decoding: FileHandle.standardInput.readDataToEndOfFile(), as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !input.isEmpty else { fail("no task: pass it after -p or on stdin") }
        options.task = input
        options.printMode = true
    }

    let folder = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    let workspace = Workspace(folder)
    // The home folder, or anything above it, holds every credential the tools refuse by name.
    if workspace.root.path == "/" || workspace.contains(FileManager.default.homeDirectoryForCurrentUser.resolvingSymlinksInPath()) {
        fail("run feynt inside a project folder, not in \(workspace.root.path)")
    }

    let client = AgentClient(port: options.port ?? storedPort() ?? 19234)
    await connect(client)

    let screen = Screen(answerOnStdout: options.printMode, timing: options.timing)
    var sandbox = Sandbox(workspace: workspace, network: options.network)
    sandbox.gui = options.gui
    let tools = AgentTools(
        workspace: workspace, sandbox: sandbox,
        auto: options.auto, approver: TerminalApprover(canAsk: !options.printMode && Terminal.interactive))
    let interrupts = Interrupts()
    interrupts.tools = tools
    let model = options.model
    let think = Reasoning(options.think)
    let replyTokens = 8192
    let session = AgentSession(tools: tools, maxTurns: options.maxTurns, output: screen) { messages, definitions in
        client.complete(
            messages: messages, tools: definitions, model: model, reasoning: think.level, maxTokens: replyTokens)
    }

    // The model loads and the system prompt is prefilled while the first prompt is typed;
    // a task given up front does both itself.
    if !options.printMode {
        client.warm(
            messages: session.messages, tools: AgentTools.definitions, model: options.model, maxTokens: replyTokens)
    }

    /// One task; the exit code it stands for.
    func turn(_ text: String) async -> Int32 {
        let started = Date()
        screen.beginTurn()
        let result = TurnResult()
        let task = Task {
            do {
                let (_, ending) = try await session.send(text)
                result.code = ending == .answered ? 0 : 2
                switch ending {
                case .answered:
                    break
                case .turnLimit:
                    Terminal.note("\nstopped: \(options.maxTurns) requests without a final answer")
                case .stuck:
                    Terminal.note("\nstopped: the model kept repeating calls whose results did not change")
                case .unchecked:
                    Terminal.note("\nstopped: command after command since the last change, and nothing more changed")
                case .outputLimit(let changed):
                    Terminal.note(
                        changed
                            ? "\nstopped: reply reached the output token limit after changing files (changes remain in the folder)"
                            : "\nstopped: reply reached the output token limit before finishing")
                case .repeatedOutput(let changed):
                    Terminal.note(
                        changed
                            ? "\nstopped: the model kept repeating text after changing files (changes remain in the folder)"
                            : "\nstopped: the model kept repeating text without finishing")
                }
            } catch is CancellationError {
                Terminal.note("\ninterrupted")
                result.code = 130
            } catch {
                let cancelled = (error as? URLError)?.code == .cancelled
                Terminal.error("\n" + (cancelled ? Terminal.dim("interrupted") : "feynt: \(error.localizedDescription)") + "\n")
                result.code = cancelled ? 130 : 1
            }
        }
        interrupts.running(task)
        await task.value
        interrupts.running(nil)
        screen.endTurn(seconds: Date().timeIntervalSince(started))
        return result.code
    }

    if let task = options.task { return await turn(task) }

    Terminal.note(
        "feynt \(version()) in \(workspace.root.path)  (/clear, /think, /network, /exit, Ctrl-C stops a reply)")
    let prompt = Prompt()
    while true {
        guard let line = prompt.read() else {
            Terminal.error("\n")
            return 0
        }
        let text = line.trimmingCharacters(in: .whitespaces)
        switch text {
        case "": continue
        case "/exit", "/quit": return 0
        case "/clear":
            session.clear()
            Terminal.note("conversation cleared")
        case "/network":
            Terminal.note("network: \(tools.network ? "on" : "off")  (/network on|off)")
        case "/network on", "/network off":
            // Asked for by the user in their own words, so it needs no second question.
            tools.network = text.hasSuffix("on")
            Terminal.note(
                tools.network
                    ? "network: on - shell commands reach the internet until /network off"
                    : "network: off")
        case "/think":
            Terminal.note("reasoning: \(think.level ?? "off")  (/think off|low|high|xhigh)")
        case _ where text.hasPrefix("/think "):
            let level = String(text.dropFirst(7)).trimmingCharacters(in: .whitespaces)
            if level == "off" {
                think.level = nil
            } else if AgentClient.reasoningLevels.contains(level) {
                think.level = level
            } else {
                Terminal.note("/think takes off, low, high or xhigh")
                continue
            }
            // The level is in the first lines of the prompt, so the next request prefills
            // the conversation again.
            Terminal.note("reasoning: \(think.level ?? "off")")
        default:
            _ = await turn(text)
        }
    }
}

/// The session's input line. On a terminal it is read through libedit, so the arrow keys
/// move in the line and through the lines typed before; readLine() showed them as `^[[A`.
struct Prompt {
    private let interactive = isatty(STDIN_FILENO) == 1

    init() {
        guard interactive else { return }
        setlocale(LC_ALL, "")
        // The prompt goes where the rest of the session's chrome goes, and Ctrl-C stays
        // with the session's own handler.
        rl_outstream = stderr
        // The SDK's header does not declare it, the library has it.
        if let catching = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "rl_catch_signals") {
            catching.assumingMemoryBound(to: Int32.self).pointee = 0
        }
    }

    func read() -> String? {
        guard interactive else {
            Terminal.error(Terminal.bold("› "))
            return readLine()
        }
        // Plain: libedit sends a prompt's colour codes ahead of its text, so a bold prompt
        // came out as bold nothing followed by the mark.
        let text = "› "
        guard let raw = readline(text) else { return nil }
        defer { free(raw) }
        let line = String(cString: raw)
        if !line.trimmingCharacters(in: .whitespaces).isEmpty { add_history(raw) }
        return line
    }
}

/// The reasoning level of the session, changed with /think between tasks.
final class Reasoning: @unchecked Sendable {
    private let lock = NSLock()
    private var value: String?
    init(_ level: String?) { value = level }
    var level: String? {
        get { lock.withLock { value } }
        set { lock.withLock { value = newValue } }
    }
}

final class TurnResult: @unchecked Sendable {
    var code: Int32 = 1
}

Task {
    exit(await run())
}
dispatchMain()
