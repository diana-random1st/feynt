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
    func requestStopped(_ note: String)
}

public extension AgentOutput {
    func requestStopped(_ note: String) {}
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
        /// The model kept asking for calls it had made, whose results do not change.
        case stuck
        /// The model ran command after command after its last change and changed nothing more.
        case unchecked
        /// The reply exhausted the output token limit without finishing, even after one continuation.
        case outputLimit(changed: Bool)
        /// The reply fell into an exact text cycle, even after one continuation.
        case repeatedOutput(changed: Bool)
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

    /// How many calls in a row may each repeat an earlier call of the turn and get the result
    /// it got then, and how many refusals of a further repeat end the turn. A small model
    /// at temperature 0 falls into a cycle: seventeen identical `curl`s in one session, or
    /// an edit, the edit that undoes it and a read of the file, round after round until
    /// the turn limit. A call that is new, or whose result is, is progress and starts the
    /// count again: running the tests after each of three different fixes is not a cycle
    /// even when they fail the same way each time.
    static let repeatedCalls = 2
    static let repeatRefusals = 2

    /// How many commands in a row the model may run after its last change to a file before
    /// it is told to finish, and before the turn is stopped. A change that cannot be
    /// checked where the agent runs sends a small model looking for another way, each
    /// command new, so the count of repeats never starts: a task whose edits were done by
    /// the eighth request ran thirty-one more commands, 80 of its 105 seconds, hunting
    /// for a compiler setup. Only `bash` after a change counts, and a further change
    /// starts the count again, so reading code and fixing what a test found are not this.
    static let commandsBeforeTold = 4
    static let commandsBeforeStopped = 8
    /// Maximum characters of pre-cutoff progress carried into the one recovery request.
    static let recoveryProgressCap = 4000

    private struct StepResult {
        var reply = ""
        var reasoning = ""
        var calls: [AgentToolCall] = []
        var usage = AgentUsage()
        var finished = false
        var loop: (inReasoning: Bool, hit: LoopDetector.Hit)?
    }

    private func step() async throws -> StepResult {
        var result = StepResult()
        var reasoningDetector = LoopDetector()
        var textDetector = LoopDetector()
        var textStarted = false
        stream: for try await event in self.complete(messages, AgentTools.definitions) {
            switch event {
            case .reasoning(let chunk):
                result.reasoning += chunk
                output.reasoning(chunk)
                if !textStarted, let hit = reasoningDetector.push(chunk) {
                    result.loop = (true, hit)
                    break stream
                }
            case .text(let chunk):
                if !chunk.isEmpty { textStarted = true }
                result.reply += chunk
                output.text(chunk)
                if let hit = textDetector.push(chunk) {
                    result.loop = (false, hit)
                    break stream
                }
            case .finished(let made, let usage):
                result.finished = true
                if made.isEmpty {
                    if !textStarted, let hit = reasoningDetector.flush() {
                        result.loop = (true, hit)
                    } else if let hit = textDetector.flush() {
                        result.loop = (false, hit)
                    }
                }
                result.calls = made
                result.usage = usage
                if firstUsage == nil { firstUsage = usage }
                output.requestFinished(usage)
            }
        }
        return result
    }

    private static func loopRecoveryPrompt(hasProgress: Bool, changed: Bool) -> String {
        let context = hasProgress ? " What you worked out before the repetition is above." : ""
        let action =
            changed
            ? "Files have already been changed in this turn: if the change is ready, answer the user "
                + "now in a few lines; otherwise call the next tool you need."
            : "Stop deliberating: call the next tool you need now, or answer the user in a few lines."
        return "[feynt] Your reply was cut off because it started repeating the same text.\(context) "
            + "\(action) Do not repeat the cut text."
    }

    private static func limitRecoveryPrompt(hasProgress: Bool, changed: Bool) -> String {
        let context = hasProgress ? " Your partial answer is above." : ""
        let action =
            changed
            ? "Files have already been changed in this turn: if the change is ready, answer the user "
                + "now in a few lines; otherwise call the next tool you need."
            : "Do not over-think: call the next tool you need now, or answer the user in a few lines."
        return "[feynt] Your last reply reached the output token limit before finishing.\(context) \(action)"
    }

    /// What makes two calls the same one: the name, and the arguments with their keys in
    /// one order. The app parses a call and writes its arguments out again, so the same
    /// three arguments arrive in a different order from one request to the next, and
    /// compared as text eleven identical `read_file`s in a row were eleven different calls.
    static func identity(of call: AgentToolCall) -> String {
        let arguments = (try? JSONSerialization.jsonObject(with: Data(call.argumentsJSON.utf8)))
            .flatMap { try? JSONSerialization.data(withJSONObject: $0, options: [.sortedKeys, .fragmentsAllowed]) }
            .map { String(decoding: $0, as: UTF8.self) }
        return call.name + "\u{0}" + (arguments ?? call.argumentsJSON)
    }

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
        - Make the smallest change that does the task, and leave the tests as they are unless \
        the task is about them. Use edit_file for a change inside a file, with all of that \
        file's changes in one call; each old_text must be copied exactly from the file and be \
        unique in it.
        - After changing code, run the project's tests or build with bash when it has them, \
        and fix what you broke. When they cannot run here, do not look for another way to \
        check: finish, and say it was not checked.
        - File paths are relative to the folder. Files outside it and credential files \
        cannot be read or written.
        - bash is zsh on macOS and starts in the folder, so no cd is needed. Python is \
        python3. A command's output and exit status are the proof it worked: do not run \
        another command only to confirm it.
        - bash runs in a sandbox: it can write only inside the folder and temporary \
        directories, cannot write .git/config or git hooks, and reaches the internet unless \
        the user has closed it; a command that needed it and found it closed says so. \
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
        let current = try await step()
        let reply: String
        if let (inReasoning, hit) = current.loop {
            if !current.finished { output.requestStopped("stopped repeating output") }
            reply =
                inReasoning
                ? current.reply
                : LoopDetector.prefix(of: current.reply, scalars: hit.startOffset)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            reply = current.reply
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
        var made: Set<String> = []
        var results: Set<String> = []
        var repeats = 0
        var refusals = 0
        var changed = false
        var commands = 0
        var recovered = false
        var emptyRetried = false
        do {
            for turn in 0 ..< maxTurns {
                let current = try await step()
                try Task.checkCancellation()

                if let (inReasoning, hit) = current.loop {
                    let canRecover = !recovered && turn + 1 < maxTurns
                    if !current.finished {
                        output.requestStopped(
                            canRecover ? "stopped repeating output; continuing" : "stopped repeating output")
                    }
                    if canRecover {
                        recovered = true
                        // Only visible reply text belongs in an assistant `content` turn; pasting
                        // raw cut `<think>` prose back as `content` primed Qwen4 straight back into
                        // the same line-counting rut on the continuation (`feature-retry`).
                        let before =
                            inReasoning
                            ? current.reply
                            : LoopDetector.prefix(of: current.reply, scalars: hit.startOffset)
                        let kept = String(
                            before.trimmingCharacters(in: .whitespacesAndNewlines)
                                .prefix(Self.recoveryProgressCap))
                        if !kept.isEmpty {
                            messages.append(["role": "assistant", "content": kept])
                        }
                        messages.append([
                            "role": "user",
                            "content": Self.loopRecoveryPrompt(hasProgress: !kept.isEmpty, changed: changed),
                        ])
                        continue
                    }
                    let cutReply =
                        inReasoning
                        ? current.reply
                        : LoopDetector.prefix(of: current.reply, scalars: hit.startOffset)
                    let finalReply = cutReply.trimmingCharacters(in: .whitespacesAndNewlines)
                    messages.append(["role": "assistant", "content": finalReply])
                    return (finalReply, .repeatedOutput(changed: changed))
                }

                let reply = current.reply
                let calls = current.calls
                if calls.isEmpty, current.usage.reachedLimit {
                    if !recovered, turn + 1 < maxTurns {
                        recovered = true
                        let kept = String(
                            reply.trimmingCharacters(in: .whitespacesAndNewlines).prefix(Self.recoveryProgressCap))
                        if !kept.isEmpty {
                            messages.append(["role": "assistant", "content": kept])
                        }
                        messages.append([
                            "role": "user",
                            "content": Self.limitRecoveryPrompt(hasProgress: !kept.isEmpty, changed: changed),
                        ])
                        continue
                    }
                    messages.append(["role": "assistant", "content": reply])
                    return (reply, .outputLimit(changed: changed))
                }

                // Nothing generated at all: not an answer, and taking it for one ended a task
                // with "exit 0" before its script had run. Asked once more, then an error.
                if calls.isEmpty, current.usage.completionTokens == 0,
                    (reply + current.reasoning).trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                {
                    if !emptyRetried {
                        emptyRetried = true
                        output.requestStopped("the app sent an empty reply; asking again")
                        continue
                    }
                    throw AgentClient.Failure(
                        message: "the app sent an empty reply twice, with no tokens generated; Feynt's log may say why")
                }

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
                    let key = Self.identity(of: call)
                    var outcome: ToolOutcome
                    if repeats >= Self.repeatedCalls, made.contains(key) {
                        refusals += 1
                        outcome = ToolOutcome(
                            text: "Not run: your last \(repeats) calls each repeated an earlier call of this turn "
                                + "and got the same result, and this one repeats a call too. Do something you "
                                + "have not done yet, or answer the user with what you know.",
                            isError: true, note: "not run again: same call, same result")
                    } else {
                        outcome = await tools.run(call.name, argumentsJSON: call.argumentsJSON)
                        made.insert(key)
                        repeats = results.insert(key + "\u{0}" + outcome.text).inserted ? 0 : repeats + 1
                        if call.name == "edit_file" || call.name == "write_file" {
                            if !outcome.isError { (changed, commands) = (true, 0) }
                        } else if call.name == "bash", changed {
                            commands += 1
                            if commands == Self.commandsBeforeTold {
                                outcome = ToolOutcome(
                                    text: outcome.text + "\n\n[feynt] That is \(commands) commands since your last "
                                        + "change to a file. If the change cannot be checked here, stop looking "
                                        + "for a way: answer the user now and say it was not checked.",
                                    isError: outcome.isError, note: outcome.note)
                            }
                        }
                    }
                    output.toolFinished(call, outcome)
                    messages.append([
                        "role": "tool", "tool_call_id": call.id, "name": call.name, "content": outcome.text,
                    ])
                    pending.removeFirst()
                    if refusals >= Self.repeatRefusals {
                        // The calls after it in this reply still get an answer each.
                        for rest in pending {
                            messages.append([
                                "role": "tool", "tool_call_id": rest.id, "name": rest.name,
                                "content": "Not run: the turn was stopped.",
                            ])
                        }
                        return (try await closing("You kept repeating calls whose results did not change."), .stuck)
                    }
                    if commands >= Self.commandsBeforeStopped {
                        for rest in pending {
                            messages.append([
                                "role": "tool", "tool_call_id": rest.id, "name": rest.name,
                                "content": "Not run: the turn was stopped.",
                            ])
                        }
                        return (
                            try await closing(
                                "You ran \(commands) commands after your last change to a file and changed nothing more."),
                            .unchecked
                        )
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
            while messages.last?["role"] as? String == "user" { messages.removeLast() }
            throw error
        }
    }
}
