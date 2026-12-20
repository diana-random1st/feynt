import Foundation

// @s5d:component comp.subagents

/// `agent`: a self-contained subtask done by a smaller local model. The main model keeps its
/// context for the work; the subagent reads, lists and searches files in the same folder,
/// changes nothing, runs nothing and asks the user nothing, and its answer comes back as one
/// tool result. One level only: the subagent has no `agent` tool of its own.
public struct SubagentTool: AgentExtraTool {
    public typealias Complete = @Sendable ([[String: Any]], [[String: Any]], String) -> AsyncThrowingStream<AgentEvent, Error>

    public static let tools: Set<String> = ["read_file", "list_files", "grep"]
    public static let maxTurns = 15

    let workspace: Workspace
    /// The model the subagent runs on, as the app names it (`small`, `tiny`).
    let model: String
    let complete: Complete
    /// One line per subagent tool call, for the terminal.
    let progress: @Sendable (String) -> Void

    public init(
        workspace: Workspace, model: String, progress: @escaping @Sendable (String) -> Void = { _ in },
        complete: @escaping Complete
    ) {
        self.workspace = workspace
        self.model = model
        self.progress = progress
        self.complete = complete
    }

    public var name: String { "agent" }
    public var definition: [String: Any] {
        ToolDefinition.function(
            name,
            "Hand a self-contained subtask to a faster, smaller model: find where something is defined or used, "
                + "read files and summarise them, collect facts from the code. It sees none of this conversation, "
                + "so the task must say everything it needs. It can read, list and grep files in this folder, "
                + "but cannot change them or run commands. Returns its answer.",
            ["task": ToolDefinition.string("The whole subtask, with the names and paths it needs")], required: ["task"])
    }

    static func prompt(folder: String) -> String {
        """
        You are a helper of a coding agent. You work in the folder \(folder) with these tools: \
        read_file, list_files and grep. You cannot change files or run commands.

        Do the task you are given and nothing more. Find the facts with grep and list_files, read \
        the parts of files you need, and ask for several searches or files in one reply when you \
        already know you need them. File paths are relative to the folder.

        Then answer in plain text: the facts the task asked for, with file paths and line numbers. \
        Say plainly what you could not find.
        """
    }

    public func run(_ arguments: [String: Any]) async throws -> ToolOutcome {
        let task = (arguments["task"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !task.isEmpty else { throw AgentTools.Failure(message: "the task is empty") }
        let tools = AgentTools(
            workspace: workspace, sandbox: Sandbox(workspace: workspace, network: false), auto: .none,
            approver: NobodyToAsk(), only: Self.tools)
        let model = self.model
        let complete = self.complete
        let session = AgentSession(
            tools: tools, maxTurns: Self.maxTurns, output: Progress(line: progress),
            systemPrompt: Self.prompt(folder: workspace.root.path)
        ) { messages, definitions in complete(messages, definitions, model) }
        let (answer, ending) = try await session.send(task)
        let requests = session.messages.filter { $0["role"] as? String == "assistant" }.count
        var text = answer.trimmingCharacters(in: .whitespacesAndNewlines)
        if ending != .answered {
            text += (text.isEmpty ? "" : "\n\n")
                + "[The subagent stopped before it finished (\(Self.describe(ending))); this is what it had.]"
        }
        return ToolOutcome(
            text: AgentTools.clipped(text.isEmpty ? "The subagent returned nothing." : text),
            isError: answer.isEmpty, note: "\(model), \(requests) requests")
    }

    static func describe(_ ending: AgentSession.Ending) -> String {
        switch ending {
        case .answered: "answered"
        case .turnLimit: "\(maxTurns) requests"
        case .stuck, .unchecked: "it kept repeating calls"
        case .outputLimit: "output limit"
        case .repeatedOutput: "repeated output"
        }
    }

    /// The subagent's tools never ask; this answers the question nobody should put.
    struct NobodyToAsk: AgentApprover {
        func ask(_ kind: ApprovalKind, _ summary: String) async -> ApprovalAnswer? { nil }
    }

    /// Shows the subagent's tool calls as indented lines and nothing else: its answer goes
    /// to the main model, not the terminal.
    struct Progress: AgentOutput {
        let line: @Sendable (String) -> Void
        func text(_ chunk: String) {}
        func reasoning(_ chunk: String) {}
        func toolStarted(_ call: AgentToolCall) {
            line("\(call.name) \(AgentText.visible(String(call.argumentsJSON.prefix(120))))")
        }
        func toolFinished(_ call: AgentToolCall, _ outcome: ToolOutcome) {}
        func requestFinished(_ usage: AgentUsage) {}
    }
}
