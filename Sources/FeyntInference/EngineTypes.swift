import Foundation

/// One turn of the conversation as the engine sees it.
///
/// An agent loop needs two turns a plain chat does not: the assistant turn that asked for
/// tools, and the `tool` turn carrying what running them returned. Both have to go back
/// into the prompt verbatim, or the model re-asks for a call it already made.
public struct EngineTurn: Sendable, Equatable {
    public enum Role: String, Sendable { case system, user, assistant, tool }
    public let role: Role
    public let content: String
    /// What the model reasoned before this assistant turn. The templates of reasoning models
    /// render it back, so a tool round continues the plan instead of making it again.
    public var reasoning: String = ""
    /// Calls this assistant turn asked for, as `(name, JSON arguments)`; empty otherwise.
    public var toolCalls: [EngineToolCall] = []
    /// For a `.tool` turn: the call it answers, and the tool's name.
    public var toolCallID: String? = nil
    public var toolName: String? = nil
    /// Encoded images (PNG, JPEG, anything Core Image reads) attached to a user turn.
    public var images: [Data] = []

    public init(
        role: Role, content: String, toolCalls: [EngineToolCall] = [],
        toolCallID: String? = nil, toolName: String? = nil, images: [Data] = [], reasoning: String = ""
    ) {
        self.role = role
        self.content = content
        self.toolCalls = toolCalls
        self.toolCallID = toolCallID
        self.toolName = toolName
        self.images = images
        self.reasoning = reasoning
    }
}

/// A tool call in the shape both the API and the chat template want. Arguments stay as the
/// raw JSON text the model produced: re-encoding them through a Swift dictionary loses key
/// order and turns integers into doubles, and clients compare these strings.
public struct EngineToolCall: Sendable, Equatable {
    public let id: String
    public let name: String
    public let argumentsJSON: String

    public init(id: String, name: String, argumentsJSON: String) {
        self.id = id
        self.name = name
        self.argumentsJSON = argumentsJSON
    }
}

/// Streamed output. Reasoning is kept separate from the answer so the UI can dim and
/// collapse it instead of mixing it into the text.
public enum EngineEvent: Sendable {
    case text(String)
    case reasoning(String)
    /// A tool call the model asked for. Emitted instead of the text that encoded it, so a
    /// client never sees `<|tool_call_start|>` leak into the answer.
    case toolCall(EngineToolCall)
    case finished(GenerationStats)
}

/// Counters produced by the generation loop itself — there is no metrics endpoint any more.
public struct GenerationStats: Sendable, Equatable {
    public var tokensPerSecond: Double = 0
    public var promptTokensPerSecond: Double = 0
    public var generatedTokens: Int = 0
    public var promptTokens: Int = 0
    /// Mean draft tokens accepted per speculative round; 0 when speculation is off.
    public var acceptedPerStep: Double = 0
    /// Prompt tokens served from the prefix cache instead of being prefilled.
    public var cachedPromptTokens: Int = 0
    public var speculative: Bool = false

    /// Wall time inside a speculative round, split by phase. Carried out of the loop
    /// because a round's cost is the thing that decides whether speculation pays here,
    /// and until this was surfaced every claim about it was arithmetic on comments.
    public var draftSeconds: Double = 0
    public var verifySeconds: Double = 0
    public var rollbackSeconds: Double = 0
    /// Time and tokens spent with drafting switched off by the gate — the plain decode
    /// baseline, measured by the same loop rather than by a second implementation.
    public var plainSeconds: Double = 0
    public var plainTokens: Int = 0
    public var roundCount: Int = 0

    public init(
        tokensPerSecond: Double = 0,
        promptTokensPerSecond: Double = 0,
        generatedTokens: Int = 0,
        promptTokens: Int = 0,
        acceptedPerStep: Double = 0,
        cachedPromptTokens: Int = 0,
        speculative: Bool = false,
        draftSeconds: Double = 0,
        verifySeconds: Double = 0,
        rollbackSeconds: Double = 0,
        plainSeconds: Double = 0,
        plainTokens: Int = 0,
        roundCount: Int = 0
    ) {
        self.tokensPerSecond = tokensPerSecond
        self.promptTokensPerSecond = promptTokensPerSecond
        self.generatedTokens = generatedTokens
        self.promptTokens = promptTokens
        self.acceptedPerStep = acceptedPerStep
        self.cachedPromptTokens = cachedPromptTokens
        self.speculative = speculative
        self.draftSeconds = draftSeconds
        self.verifySeconds = verifySeconds
        self.rollbackSeconds = rollbackSeconds
        self.plainSeconds = plainSeconds
        self.plainTokens = plainTokens
        self.roundCount = roundCount
    }
}
