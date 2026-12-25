import AppKit
import FeyntComputerCore

// @s5d:component comp.computer-use
//
// The computer-use loop with its platform pieces, for an app to host: Feynt runs it on its
// own local model, Diana on the Claude Code CLI. The app supplies the model session and the
// surface that shows status and asks questions; the rest - reading the screen, acting, the
// overlay, the pause when the user takes the mouse - is the same for both.

/// Owns the agent loop. Started lazily on the first task, so an app that never uses it pays
/// nothing: no perception stream, no model session.
@MainActor
public final class ComputerHost {
    private let settings: AppSettings
    private let permissions = PermissionsManager()
    private let makeSession: @MainActor (ComputerHost) -> ClaudeSessioning
    private let ui: AgentUI
    private var perception: PerceptionEngine?
    private var overlay: OverlayController?
    private var executor: ActionExecutor?
    private var agent: AgentController?
    private var activity: UserActivityMonitor?

    /// Called with every phase the loop passes through, after the surface hears of it. Set it
    /// before the first task.
    public var onPhaseChange: ((AgentPhase) -> Void)?

    /// `settingsSuite` names the UserDefaults suite of the loop's own settings; `assistant` is
    /// the name shown on the overlay pointer and in messages.
    public init(
        settingsSuite: String, assistant: String = "Feynt", ui: AgentUI,
        makeSession: @escaping @MainActor (ComputerHost) -> ClaudeSessioning
    ) {
        ComputerIdentity.name = assistant
        settings = AppSettings(defaults: UserDefaults(suiteName: settingsSuite) ?? .standard)
        self.ui = ui
        self.makeSession = makeSession
    }

    /// The loop's settings as the model sessions read them.
    public var agentSettings: AgentSettings { settings.agentSettings }

    public var isBusy: Bool { agent?.phase.isBusy ?? false }
    public var phase: AgentPhase { agent?.phase ?? .idle }

    /// A new task when idle, a steer while one runs (AgentController decides).
    public func submit(_ instruction: String, source: InputSource) {
        let text = instruction.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        startIfNeeded().submit(text, source: source)
    }

    /// Forgets the earlier tasks: the next one starts a new conversation with the model.
    public func newConversation() {
        agent?.newConversation()
    }

    public func stop() {
        agent?.stop()
        ConfirmPanel.shared.dismiss(answer: false)
    }

    public enum Access: Equatable, Sendable {
        case granted
        /// Accessibility is not granted; System Settings was opened at its page.
        case needsAccessibility
    }

    /// Accessibility is required to read and act; Screen Recording only for screenshots, and
    /// it is asked for once.
    public func ensurePermissions() async -> Access {
        if permissions.state(.accessibility) != .granted {
            _ = await permissions.request(.accessibility)
            if permissions.state(.accessibility) != .granted {
                permissions.openSystemSettings(.accessibility)
                return .needsAccessibility
            }
        }
        if permissions.state(.screenRecording) == .notDetermined {
            _ = await permissions.request(.screenRecording)
        }
        return .granted
    }

    private func startIfNeeded() -> AgentController {
        if let agent { return agent }
        let perception = PerceptionEngine(settings: settings)
        let overlay = OverlayController()
        let executor = ActionExecutor(resolver: perception, overlay: overlay, settings: settings)
        let settings = self.settings
        let agent = AgentController(
            session: makeSession(self), perception: perception, executor: executor, ui: ui,
            settings: { settings.agentSettings })
        let ownPID = ProcessInfo.processInfo.processIdentifier
        agent.frontmostBundleID = {
            guard let app = NSWorkspace.shared.frontmostApplication, app.processIdentifier != ownPID else { return nil }
            return app.bundleIdentifier
        }
        agent.frontmostIsSelf = { NSWorkspace.shared.frontmostApplication?.processIdentifier == ownPID }
        // The controller tells the surface itself; this is for the host's owner.
        agent.onPhaseChange = { [weak self] phase in self?.onPhaseChange?(phase) }

        let activity = UserActivityMonitor()
        activity.onUserTakeover = { [weak agent, settings] in
            guard settings.pauseOnUserInput else { return }
            agent?.userTookOver()
        }
        activity.onUserIdle = { [weak agent] in
            guard let agent, agent.phase == .paused else { return }
            agent.userResumed()
        }
        activity.onDoubleEscape = { [weak self] in
            guard let self, self.isBusy else { return }
            self.stop()
        }
        activity.start()
        perception.start()

        self.perception = perception
        self.overlay = overlay
        self.executor = executor
        self.agent = agent
        self.activity = activity
        return agent
    }

    /// A session on an OpenAI-compatible server, such as Feynt's own `/v1`: the computer-use
    /// system prompt under the assistant's name. With `tools`, the commands go to the model as
    /// tools (for models tuned to call tools); without, the example exchange keeps the model in
    /// the command format.
    public static func openAISession(
        baseURL: URL, model: String, assistant: String, sendsImages: Bool, contextTokens: Int? = nil,
        customInstructions: String = "", tools: Bool = false
    ) -> ClaudeSessioning {
        var config = HTTPModelConfig(
            backend: .openAI, baseURL: baseURL, model: model,
            systemPrompt: SystemPrompt.build(customInstructions: customInstructions, assistant: assistant,
                                             tools: tools))
        config.computerTools = tools
        // Without a thought before each step Qwen4-35B does not notice that the answer is already on
        // screen: it pressed = again after a right result, then tried to repair the garbage. On eighteen
        // Calculator tasks replayed with recorded screens, "low" solved all in two steps each; without it
        // eight took 96 steps and none was solved.
        if tools { config.reasoningEffort = "low" }
        if !tools {
            config.exampleUser = SystemPrompt.exampleUser
            config.exampleReply = SystemPrompt.exampleReply
        }
        config.sendsImages = sendsImages
        if let contextTokens { config.ollamaContextLength = contextTokens }
        return HTTPModelSession(configProvider: { config })
    }
}

/// The on-screen question for a risky step: the user answers it, not the model.
@MainActor
public enum ComputerConfirm {
    public static func ask(_ question: String) async -> Bool { await ConfirmPanel.shared.ask(question) }
}
