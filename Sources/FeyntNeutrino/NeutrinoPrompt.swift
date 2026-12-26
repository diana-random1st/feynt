import Foundation

/// One message of a conversation, as the prompt needs it.
public struct NeutrinoMessage: Sendable {
    public enum Role: Sendable { case system, user, assistant, tool }

    public struct Call: Sendable {
        public var id: String
        public var name: String
        public var argumentsJSON: String

        public init(id: String, name: String, argumentsJSON: String) {
            self.id = id
            self.name = name
            self.argumentsJSON = argumentsJSON
        }
    }

    public var role: Role
    public var content: String
    public var calls: [Call]
    public var toolCallID: String?
    public var toolName: String?
    public var reasoning: String

    public init(role: Role, content: String, calls: [Call] = [], toolCallID: String? = nil, toolName: String? = nil, reasoning: String = "") {
        self.role = role
        self.content = content
        self.calls = calls
        self.toolCallID = toolCallID
        self.toolName = toolName
        self.reasoning = reasoning
    }
}

/// How hard the model reasons, with the number its template spells.
public enum NeutrinoEffort: String, Sendable {
    case none = "0"
    case low = "0.2"
    case medium = "0.45"
    case high = "0.8"
    case xhigh = "0.95"

    /// Most tokens of reasoning, so that it never starves the answer.
    func thinkingBudget(maxTokens: Int) -> Int {
        guard self != .none else { return 0 }
        guard maxTokens >= 768 else { return maxTokens / 2 }
        switch self {
        case .none: return 0
        case .low: return min(2048, max(512, maxTokens - 1024))
        case .medium: return min(4096, max(1024, maxTokens - 2048))
        case .high: return min(12288, max(2048, maxTokens - 2048))
        case .xhigh: return max(2048, maxTokens - 2048)
        }
    }
}

/// The conversation as tokens: the checkpoint's `chat_template.jinja`, written out in Swift.
///
/// Rendered straight to tokens rather than through a template engine, so the text of a
/// message can never turn into a control token, and the end of the fixed part (tools and
/// system message) is known exactly.
public struct NeutrinoPrompt: Sendable, Equatable {
    public var tokens: [Int32] = []
    /// Tokens of the tool list and the system message, which every request of a client repeats.
    public var fixedPrefix = 0
    /// Tokens before the opener of the reply. The next request renders this turn from its
    /// history and need not repeat the opener.
    public var historyEnd = 0
    var endsWithToolResult = false

    private static let identity = "You are Neutrino-2, a model by Fermion Research."

    public init(
        messages: [NeutrinoMessage], toolsJSON: String?, effort: NeutrinoEffort, tokenizer: NeutrinoTokenizer
    ) {
        func add(_ role: Int32, name: String = "", _ content: Int32, _ body: String) {
            tokens.append(role)
            tokens += tokenizer.encode(name)
            tokens.append(content)
            tokens += tokenizer.encode(body)
            tokens.append(NeutrinoToken.endMessage)
        }

        let tools = toolsJSON.flatMap(Self.toolDeclarations)
        if let tools { add(NeutrinoToken.system, name: "tool_declare", tokenizer.xmlContent, tools) }
        if !messages.contains(where: { $0.role == .system }) {
            add(NeutrinoToken.system, NeutrinoToken.text, Self.identity)
        }

        var effortWritten = false
        var identityWritten = false
        func writeEffort() {
            fixedPrefix = tokens.count
            add(NeutrinoToken.system, NeutrinoToken.text, "Thinking effort level: \(effort.rawValue)")
            effortWritten = true
        }
        for message in messages {
            if !effortWritten, message.role != .system { writeEffort() }
            switch message.role {
            case .system:
                let body = identityWritten ? message.content : Self.withIdentity(message.content)
                identityWritten = true
                add(NeutrinoToken.system, NeutrinoToken.text, body)
            case .user:
                add(NeutrinoToken.user, NeutrinoToken.text, message.content)
            case .tool:
                let name = message.toolName ?? messages.lazy.flatMap(\.calls)
                    .first { $0.id == message.toolCallID }?.name ?? ""
                add(NeutrinoToken.tool, name: name, NeutrinoToken.text, message.content)
            case .assistant:
                if !message.reasoning.isEmpty { add(NeutrinoToken.model, NeutrinoToken.thinking, message.reasoning) }
                if !message.content.isEmpty || (message.calls.isEmpty && message.reasoning.isEmpty) {
                    add(NeutrinoToken.model, NeutrinoToken.text, message.content)
                }
                for call in message.calls {
                    add(NeutrinoToken.model, name: call.name, tokenizer.toolCallContent, Self.callText(call))
                }
                tokens.append(NeutrinoToken.endSampling)
            }
        }
        if !effortWritten { writeEffort() }
        historyEnd = tokens.count
        endsWithToolResult = messages.last?.role == .tool
        if effort == .none, messages.last?.role != .assistant {
            // With tools the reply is left open after the role, so that the model can still
            // choose a call over an answer.
            tokens.append(NeutrinoToken.model)
            if tools == nil { tokens.append(NeutrinoToken.text) }
        }
    }

    /// The system message names the model, as the vendor's runtime does, unless it already
    /// says who the model is.
    private static func withIdentity(_ content: String) -> String {
        let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return identity }
        guard !trimmed.lowercased().contains("neutrino") else { return content }
        return identity + "\n\n" + content
    }

    /// OpenAI-shaped tools as the one-line list the model was trained on.
    static func toolDeclarations(_ json: String) -> String? {
        guard case .array(let tools)? = NeutrinoJSON(parsing: json), !tools.isEmpty else { return nil }
        let specs = tools.map { tool -> NeutrinoJSON in
            let function = tool["function"] ?? tool
            return .object([
                .init(key: "description", value: .string(function["description"]?.stringValue ?? "")),
                .init(key: "name", value: function["name"] ?? .string("")),
                .init(key: "parameters", value: function["parameters"] ?? .object([])),
                .init(key: "type", value: .string(tool["type"]?.stringValue ?? "function")),
            ])
        }
        return NeutrinoJSON.array(specs).text(sortedKeys: true)
    }

    private static func callText(_ call: NeutrinoMessage.Call) -> String {
        var arguments: [NeutrinoJSON.Member] = []
        switch NeutrinoJSON(parsing: call.argumentsJSON) {
        case .object(let members)?: arguments = NeutrinoJSON.sorted(members)
        case let value?: arguments = [.init(key: "value", value: value)]
        case nil:
            if !call.argumentsJSON.isEmpty { arguments = [.init(key: "raw", value: .string(call.argumentsJSON))] }
        }
        return NeutrinoJSON.object([
            .init(key: "name", value: .string(call.name)), .init(key: "args", value: .object(arguments)),
        ]).text()
    }
}
