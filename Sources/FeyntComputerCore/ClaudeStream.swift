import Foundation

/// Final summary of one model turn, from the CLI's `result` message.
public struct TurnResult: Sendable, Equatable {
    public var isError: Bool
    /// "success", "error_during_execution", "error_max_turns", …
    public var subtype: String
    /// The final assistant text (or an error message).
    public var text: String?
    public var durationMs: Int?
    public var apiDurationMs: Int?
    public var costUSD: Double?
    public var inputTokens: Int?
    public var outputTokens: Int?
    public var cacheReadTokens: Int?
    public var cacheCreationTokens: Int?
    /// e.g. "api_error", "interrupted", "completed" (the CLI), or `modelAPIErrorReason` /
    /// `outputLimitReason` (`HTTPModelSession`).
    public var terminalReason: String?

    /// `terminalReason` of a failed `HTTPModelSession` turn. Its `text` is already a complete message for
    /// the user that names the provider; it is never a Claude Code sign-in problem. (The CLI reports its own
    /// failures, sign-in included, as "api_error".)
    public static let modelAPIErrorReason = "model_api_error"
    /// `terminalReason` of a reply that stopped at the output limit in the middle of a line: that last
    /// line is cut off and must not run.
    public static let outputLimitReason = "max_tokens"

    public init(isError: Bool, subtype: String, text: String? = nil, durationMs: Int? = nil,
                apiDurationMs: Int? = nil, costUSD: Double? = nil, inputTokens: Int? = nil,
                outputTokens: Int? = nil, cacheReadTokens: Int? = nil, cacheCreationTokens: Int? = nil,
                terminalReason: String? = nil) {
        self.isError = isError
        self.subtype = subtype
        self.text = text
        self.durationMs = durationMs
        self.apiDurationMs = apiDurationMs
        self.costUSD = costUSD
        self.inputTokens = inputTokens
        self.outputTokens = outputTokens
        self.cacheReadTokens = cacheReadTokens
        self.cacheCreationTokens = cacheCreationTokens
        self.terminalReason = terminalReason
    }

    /// Roughly how big the conversation is after this turn: everything the model read (fresh, cached
    /// and newly cached input) plus what it wrote. Nil when the CLI reported no usage.
    public var conversationTokens: Int? {
        let parts = [inputTokens, cacheReadTokens, cacheCreationTokens, outputTokens].compactMap { $0 }
        return parts.isEmpty ? nil : parts.reduce(0, +)
    }

    /// Best-effort detection of "you're not signed in" style failures.
    public var looksLikeAuthError: Bool {
        let t = (text ?? "").lowercased()
        return t.contains("not logged in") || t.contains("please run /login") || t.contains("/login")
            || t.contains("invalid api key") || t.contains("authentication") || t.contains("unauthorized")
            || t.contains("oauth") || t.contains("credit balance") || Self.containsStatus401(t)
    }

    /// "401" as a whole number, not part of a longer one ("requested 140123 tokens").
    private static func containsStatus401(_ text: String) -> Bool {
        text.range(of: #"(?<![0-9])401(?![0-9])"#, options: .regularExpression) != nil
    }
}

/// One decoded line of `claude -p --output-format stream-json --verbose --include-partial-messages`.
public enum ClaudeEvent: Sendable, Equatable {
    /// `system/init`: the CLI is up.
    case initialized(sessionID: String, model: String)
    /// A new assistant message started streaming.
    case messageStart
    /// A content block started; `type` is "text", "thinking", "tool_use", …
    case blockStart(type: String)
    /// Streamed visible text.
    case textDelta(String)
    /// The streamed message ended (`message_stop`).
    case messageStop
    /// A complete assistant message (sent after streaming). `synthetic` is true for CLI-generated
    /// messages such as error notices (model "<synthetic>").
    case assistant(text: String, synthetic: Bool)
    /// The turn is over.
    case result(TurnResult)
    /// Reply to one of our control requests (e.g. interrupt).
    case controlResponse(requestID: String?, success: Bool, error: String?)
    /// The CLI asks the host something (permissions etc.). Must be answered or the CLI waits.
    case controlRequest(requestID: String, subtype: String)
    /// Anything else (status, keep-alive, replays, rate-limit notices…).
    case other(type: String)
}

public enum ClaudeStreamDecoder {
    /// Decodes one stdout line. Returns nil for blank or non-JSON lines.
    public static func decode(line: String) -> ClaudeEvent? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8),
              let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let type = obj["type"] as? String
        else { return nil }

        switch type {
        case "system":
            if (obj["subtype"] as? String) == "init" {
                return .initialized(sessionID: obj["session_id"] as? String ?? "",
                                    model: obj["model"] as? String ?? "")
            }
            return .other(type: "system/" + (obj["subtype"] as? String ?? ""))

        case "stream_event":
            guard let event = obj["event"] as? [String: Any], let et = event["type"] as? String else {
                return .other(type: "stream_event")
            }
            switch et {
            case "message_start": return .messageStart
            case "content_block_start":
                let block = event["content_block"] as? [String: Any]
                return .blockStart(type: block?["type"] as? String ?? "unknown")
            case "content_block_delta":
                if let delta = event["delta"] as? [String: Any], (delta["type"] as? String) == "text_delta",
                   let text = delta["text"] as? String {
                    return .textDelta(text)
                }
                return .other(type: "stream_event/content_block_delta")
            case "message_stop": return .messageStop
            default: return .other(type: "stream_event/" + et)
            }

        case "assistant":
            guard let message = obj["message"] as? [String: Any] else { return .other(type: "assistant") }
            let content = message["content"] as? [[String: Any]] ?? []
            let text = content.compactMap { block -> String? in
                (block["type"] as? String) == "text" ? block["text"] as? String : nil
            }.joined()
            let synthetic = (message["model"] as? String) == "<synthetic>"
            return .assistant(text: text, synthetic: synthetic)

        case "result":
            let usage = obj["usage"] as? [String: Any]
            let subtype = obj["subtype"] as? String ?? ""
            var text = obj["result"] as? String
            if text == nil, let errors = obj["errors"] as? [String], !errors.isEmpty {
                text = errors.joined(separator: "; ")
            }
            return .result(TurnResult(
                isError: obj["is_error"] as? Bool ?? subtype.hasPrefix("error"),
                subtype: subtype,
                text: text,
                durationMs: intValue(obj["duration_ms"]),
                apiDurationMs: intValue(obj["duration_api_ms"]),
                costUSD: obj["total_cost_usd"] as? Double,
                inputTokens: intValue(usage?["input_tokens"]),
                outputTokens: intValue(usage?["output_tokens"]),
                cacheReadTokens: intValue(usage?["cache_read_input_tokens"]),
                cacheCreationTokens: intValue(usage?["cache_creation_input_tokens"]),
                terminalReason: obj["terminal_reason"] as? String
            ))

        case "control_response":
            let response = obj["response"] as? [String: Any] ?? [:]
            let ok = (response["subtype"] as? String) == "success"
            return .controlResponse(requestID: response["request_id"] as? String, success: ok,
                                    error: response["error"] as? String)

        case "control_request":
            let request = obj["request"] as? [String: Any] ?? [:]
            return .controlRequest(requestID: obj["request_id"] as? String ?? "",
                                   subtype: request["subtype"] as? String ?? "")

        default:
            return .other(type: type)
        }
    }

    private static func intValue(_ any: Any?) -> Int? {
        if let i = any as? Int { return i }
        if let d = any as? Double { return Int(d) }
        if let n = any as? NSNumber { return n.intValue }
        return nil
    }
}

/// How a user message is delivered relative to a turn that is already running.
public enum MessagePriority: String, Sendable {
    /// Interrupt the running turn and handle this message now.
    case now
    /// Handle after the running turn (default).
    case next
    case later
}

public enum ClaudeStreamEncoder {
    /// A user message line for `--input-format stream-json`. The image (if any) goes before the text.
    public static func userMessage(text: String, imageJPEG: Data? = nil, priority: MessagePriority? = nil) -> String {
        var content: [[String: Any]] = []
        if let jpeg = imageJPEG {
            content.append([
                "type": "image",
                "source": ["type": "base64", "media_type": "image/jpeg", "data": jpeg.base64EncodedString()],
            ])
        }
        content.append(["type": "text", "text": text])
        var obj: [String: Any] = [
            "type": "user",
            "message": ["role": "user", "content": content],
            "parent_tool_use_id": NSNull(),
        ]
        if let priority { obj["priority"] = priority.rawValue }
        return jsonLine(obj)
    }

    /// Interrupts the running turn.
    public static func interrupt(requestID: String) -> String {
        jsonLine(["type": "control_request", "request_id": requestID, "request": ["subtype": "interrupt"]])
    }

    /// Declines a control request we don't support (keeps the CLI from waiting forever).
    public static func controlError(requestID: String, message: String) -> String {
        jsonLine(["type": "control_response",
                  "response": ["subtype": "error", "request_id": requestID, "error": message]])
    }

    static func jsonLine(_ obj: [String: Any]) -> String {
        let data = (try? JSONSerialization.data(withJSONObject: obj, options: [.withoutEscapingSlashes])) ?? Data("{}".utf8)
        return String(decoding: data, as: UTF8.self) + "\n"
    }
}

/// Everything needed to launch the Claude Code CLI as Freefall's model backend.
public struct ClaudeLaunchConfig: Sendable, Equatable {
    public var executablePath: String
    /// "haiku", "sonnet", "opus" or a full model id.
    public var model: String
    /// "low", "medium", "high", "xhigh", "max".
    public var effort: String
    public var systemPrompt: String
    public var workingDirectory: String
    public var extraArguments: [String]

    public init(executablePath: String, model: String, effort: String, systemPrompt: String,
                workingDirectory: String, extraArguments: [String] = []) {
        self.executablePath = executablePath
        self.model = model
        self.effort = effort
        self.systemPrompt = systemPrompt
        self.workingDirectory = workingDirectory
        self.extraArguments = extraArguments
    }

    /// The CLI flags. Tuned for latency:
    /// - a persistent process with streaming input (no per-turn startup, warm prompt cache),
    /// - token-level streaming so commands run while the model is still writing,
    /// - no built-in tools, MCP servers, plugins, hooks, skills or CLAUDE.md (small prompt, nothing slow to load),
    /// - our own short system prompt, low effort, no session files written to disk.
    public func arguments() -> [String] {
        [
            "-p",
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--model", model,
            "--effort", effort,
            "--tools", "",
            "--strict-mcp-config",
            "--mcp-config", #"{"mcpServers":{}}"#,
            "--safe-mode",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--system-prompt", systemPrompt,
        ] + extraArguments
    }

    /// Environment for the child process: the user's environment minus variables that would make
    /// the CLI think it is nested inside another Claude Code session, plus a PATH that finds `claude`.
    ///
    /// A parent Claude Code session (or an app hosting one) sets many `CLAUDE_CODE_*` variables of
    /// its own, so that prefix is dropped, except for the user's configuration: the API provider
    /// (`CLAUDE_CODE_USE_BEDROCK` etc. — without it the CLI would quietly fall back to the first-party
    /// API), credentials, client certificates and the non-essential-traffic switch.
    public static func sanitizedEnvironment(_ base: [String: String]) -> [String: String] {
        var env = base.filter { key, _ in
            if key.hasPrefix("CLAUDE_CODE_") { return isUserConfiguration(key) }
            return !(key == "CLAUDECODE" || key == "CLAUDE_PID" || key.hasPrefix("CLAUDE_AGENT_SDK")
                     || key == "CLAUDE_EFFORT")
        }
        let home = base["HOME"] ?? NSHomeDirectory()
        let extra = ["\(home)/.local/bin", "\(home)/.claude/local", "/opt/homebrew/bin", "/usr/local/bin"]
        let current = (env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin").split(separator: ":").map(String.init)
        env["PATH"] = (extra.filter { !current.contains($0) } + current).joined(separator: ":")
        return env
    }

    /// `CLAUDE_CODE_*` variables that are the user's own configuration rather than a parent session's.
    static func isUserConfiguration(_ key: String) -> Bool {
        // CLAUDE_CODE_USE_BEDROCK/VERTEX/FOUNDRY, CLAUDE_CODE_SKIP_BEDROCK_AUTH…, CLAUDE_CODE_CLIENT_CERT/KEY…
        ["CLAUDE_CODE_USE_", "CLAUDE_CODE_SKIP_", "CLAUDE_CODE_CLIENT_"].contains { key.hasPrefix($0) }
            || ["CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_API_KEY_HELPER_TTL_MS",
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"].contains(key)
    }
}
