import Foundation

// @s5d:component comp.agent-cli
// @s5d:decision decision.feynt.agent-cli

/// What the terminal shows while the agent works.
public protocol AgentOutput: Sendable {
    func text(_ chunk: String)
    func reasoning(_ chunk: String)
    func toolStarted(_ call: AgentToolCall)
    func toolFinished(_ call: AgentToolCall, _ outcome: ToolOutcome)
    func requestFinished(_ usage: AgentUsage)
}

/// One conversation: the user's messages, the model's replies and the tool rounds between.
///
/// The transcript is kept in OpenAI's message shapes and sent whole each time; the app's
/// prefix cache makes a round cost its new tokens. Nothing in the system prompt changes
/// between requests - no clock, no status - so the cached prefix stays valid.
public final class AgentSession {
    public typealias Complete = ([[String: Any]], [[String: Any]]) -> AsyncThrowingStream<AgentEvent, Error>

    public enum Ending: Sendable, Equatable {
        case answered
        /// `maxTurns` requests were sent and the model still asked for tools.
        case turnLimit
        /// The model kept asking for one call whose result does not change.
        case stuck
    }

    public private(set) var messages: [[String: Any]]
    /// The first request's usage: what the system prompt and the tool list cost.
    public private(set) var firstUsage: AgentUsage?
    private let tools: AgentTools
    private let complete: Complete
    private let output: any AgentOutput
    private let maxTurns: Int

    public init(tools: AgentTools, maxTurns: Int, output: any AgentOutput, complete: @escaping Complete) {
        self.tools = tools
        self.maxTurns = max(maxTurns, 1)
        self.output = output
        self.complete = complete
        messages = [["role": "system", "content": Self.systemPrompt(folder: tools.workspace.root.path)]]
    }

    /// How many times in a row one call may run with one result, and how many refusals of
    /// a further run end the turn. A small model at temperature 0 falls into repeating a
    /// command: seventeen identical `curl`s in one session, each a paid round.
    static let sameCallRuns = 3
    static let sameCallRefusals = 2

    /// Whether the network is open is not said here but by the command that needed it: the
    /// user can open it mid-session, and a prompt that changed would cost the cached prefix.
    static func systemPrompt(folder: String) -> String {
        """
        You are Feynt, a coding agent in the user's terminal. You work in the folder \(folder) \
        with these tools: read_file, list_files, grep, edit_file, write_file and bash.

        How to work:
        - Look before you change: find the code with grep and list_files, and read a file \
        before you edit it. Ask for several files or searches in one reply when you already \
        know you need them.
        - Make the smallest change that does the task. Use edit_file for a change inside a \
        file; old_text must be copied exactly from the file and be unique in it.
        - After changing code, run the project's tests or build with bash when it has them, \
        and fix what you broke.
        - File paths are relative to the folder. Files outside it and credential files \
        cannot be read or written.
        - bash is zsh on macOS and starts in the folder, so no cd is needed. Python is \
        python3. A command's output and exit status are the proof it worked: do not run \
        another command only to confirm it.
        - bash runs in a sandbox: it can write only inside the folder and temporary \
        directories, cannot write .git/config or git hooks, and reaches the network only when \
        the user has opened it; a command that needed it and found it closed says so. \
        A background job does not outlive its command.
        - The user approves edits and commands. When a call is refused, do not repeat it: \
        say what you wanted to do and ask.

        When the task is done, answer in a few lines: what you changed and what you ran to \
        check it. Say plainly when something failed or was not checked.
        """
    }

    /// One more request when a turn is stopped, asking for an answer instead of leaving none.
    ///
    /// A model that looped on a failing command had usually read what the user asked about
    /// several requests earlier: stopped without this, the turn ended with nothing on the
    /// screen. The tools stay in the request, since dropping them would change the start
    /// of the prompt and cost the whole cached conversation; a call made anyway is not run
    /// and not recorded.
    private func closing(_ why: String) async throws -> String {
        messages.append([
            "role": "user",
            "content": "[feynt] \(why) The turn is stopped: do not call any tool. Answer the user now in "
                + "plain text with what you found or did, and say what is left undone.",
        ])
        var reply = ""
        for try await event in complete(messages, AgentTools.definitions) {
            switch event {
            case .text(let chunk):
                reply += chunk
                output.text(chunk)
            case .reasoning(let chunk):
                output.reasoning(chunk)
            case .finished(_, let usage):
                output.requestFinished(usage)
            }
        }
        messages.append(["role": "assistant", "content": reply])
        return reply
    }

    /// Forgets the conversation, keeping the system prompt.
    public func clear() {
        messages.removeSubrange(1...)
    }

    /// Sends `text` and runs tool rounds until the model answers without a call. On an
    /// error or a cancellation every call still without a result gets one that says so: the
    /// transcript stays well-formed, and the model keeps knowing what did run.
    @discardableResult
    public func send(_ text: String) async throws -> (answer: String, ending: Ending) {
        messages.append(["role": "user", "content": text])
        var pending: [AgentToolCall] = []
        var last: (call: String, result: String, runs: Int)?
        var refusals = 0
        do {
            for _ in 0 ..< maxTurns {
                var reply = ""
                var calls: [AgentToolCall] = []
                for try await event in self.complete(messages, AgentTools.definitions) {
                    switch event {
                    case .text(let chunk):
                        reply += chunk
                        output.text(chunk)
                    case .reasoning(let chunk):
                        output.reasoning(chunk)
                    case .finished(let made, let usage):
                        calls = made
                        if firstUsage == nil { firstUsage = usage }
                        output.requestFinished(usage)
                    }
                }
                try Task.checkCancellation()
                var message: [String: Any] = ["role": "assistant", "content": reply]
                if !calls.isEmpty {
                    message["tool_calls"] = calls.map {
                        [
                            "id": $0.id, "type": "function",
                            "function": ["name": $0.name, "arguments": $0.argumentsJSON],
                        ] as [String: Any]
                    }
                }
                messages.append(message)
                guard !calls.isEmpty else { return (reply, .answered) }
                pending = calls
                for call in calls {
                    try Task.checkCancellation()
                    output.toolStarted(call)
                    let key = call.name + "\u{0}" + call.argumentsJSON
                    let outcome: ToolOutcome
                    if let last, last.call == key, last.runs >= Self.sameCallRuns {
                        refusals += 1
                        outcome = ToolOutcome(
                            text: "Not run: this exact call ran \(last.runs) times in a row with the same result, "
                                + "and another run will not differ. Do something else, or answer the user "
                                + "with what you know.",
                            isError: true, note: "not run again: same call, same result")
                    } else {
                        outcome = await tools.run(call.name, argumentsJSON: call.argumentsJSON)
                        if let known = last, known.call == key, known.result == outcome.text {
                            last = (key, outcome.text, known.runs + 1)
                        } else {
                            last = (key, outcome.text, 1)
                        }
                    }
                    output.toolFinished(call, outcome)
                    messages.append([
                        "role": "tool", "tool_call_id": call.id, "name": call.name, "content": outcome.text,
                    ])
                    pending.removeFirst()
                    if refusals >= Self.sameCallRefusals {
                        // The calls after it in this reply still get an answer each.
                        for rest in pending {
                            messages.append([
                                "role": "tool", "tool_call_id": rest.id, "name": rest.name,
                                "content": "Not run: the turn was stopped.",
                            ])
                        }
                        return (try await closing("You kept repeating one call whose result did not change."), .stuck)
                    }
                }
            }
            return (try await closing("This turn has used all \(maxTurns) of its requests."), .turnLimit)
        } catch {
            for call in pending {
                messages.append([
                    "role": "tool", "tool_call_id": call.id, "name": call.name,
                    "content": "Interrupted by the user before this call ran.",
                ])
            }
            // A message that got no reply at all is taken back, so the next one does not
            // follow it as a second user turn.
            if messages.last?["role"] as? String == "user" { messages.removeLast() }
            throw error
        }
    }
}
