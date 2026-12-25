import AppKit
import FeyntAgent
import FeyntComputer
import FeyntComputerCore
import Foundation

// @s5d:component comp.computer-use
//
// Computer use on the loaded model: an agent - the `feynt` command, or one connected over
// MCP - hands Feynt a task in words, and Feynt reads the screen, clicks and types until the
// task is done. Feynt.app holds the Accessibility grant, so the agents themselves need none.

/// What a computer task came to.
struct ComputerOutcome: Sendable {
    var ok: Bool
    /// What the loop said to the user, in order, and the error it ended on if any.
    var messages: [String]
    var error: String?
    /// Model requests the task took.
    var requests: Int
    var seconds: Double

    var text: String {
        var lines = messages
        if let error { lines.append("Error: \(error)") }
        if lines.isEmpty { lines.append(ok ? "Done." : "The task ended without a message.") }
        return lines.joined(separator: "\n")
    }

    var object: [String: Any] {
        ["ok": ok, "messages": messages, "error": error as Any, "requests": requests, "seconds": seconds, "text": text]
    }
}

/// Runs one computer task at a time.
@MainActor
final class ComputerRunner {
    private var host: ComputerHost?
    private let surface = ComputerSurface()
    private var waiting: CheckedContinuation<Void, Never>?
    private var sawWork = false
    static let taskTimeout: TimeInterval = 600

    var isBusy: Bool { host?.isBusy ?? false || waiting != nil }

    enum Refusal: LocalizedError {
        case off, busy, accessibility
        var errorDescription: String? {
            switch self {
            case .off: return "computer use is off: turn on Computer use in Feynt's settings"
            case .busy: return "a computer task is already running"
            case .accessibility:
                return "Feynt needs Accessibility to see and use the screen: allow Feynt in System Settings > "
                    + "Privacy & Security > Accessibility (it was opened), then try again"
            }
        }
    }

    /// `baseURL` is this app's own `/v1`; the loop's model requests come back to it.
    func run(_ task: String, baseURL: URL, vision: Bool, contextTokens: Int?) async throws -> ComputerOutcome {
        guard waiting == nil, host?.isBusy != true else { throw Refusal.busy }
        let host = self.host ?? makeHost(baseURL: baseURL, vision: vision, contextTokens: contextTokens)
        self.host = host
        guard await host.ensurePermissions() == .granted else { throw Refusal.accessibility }

        surface.reset()
        // Each request is a task of its own, from an agent that says everything in it. Carried
        // over, the earlier tasks' screens and answers stayed in the model's context, and it
        // answered from a previous task or acted on element numbers from an older screen.
        host.newConversation()
        sawWork = false
        let started = Date()
        let timeout = Task { [weak self] in
            try? await Task.sleep(for: .seconds(Self.taskTimeout))
            guard !Task.isCancelled else { return }
            self?.surface.agentError("stopped after \(Int(Self.taskTimeout)) s")
            self?.host?.stop()
            self?.finish()
        }
        await withCheckedContinuation { continuation in
            waiting = continuation
            host.submit(task, source: .typed)
        }
        timeout.cancel()
        return ComputerOutcome(
            ok: surface.error == nil, messages: surface.messages, error: surface.error, requests: surface.requests,
            seconds: Date().timeIntervalSince(started))
    }

    func stop() { host?.stop() }

    private func makeHost(baseURL: URL, vision: Bool, contextTokens: Int?) -> ComputerHost {
        let host = ComputerHost(settingsSuite: "com.random1st.feynt.computer-use", ui: surface) { _ in
            ComputerHost.openAISession(
                baseURL: baseURL, model: "local", assistant: "Feynt", sendsImages: vision, contextTokens: contextTokens,
                tools: true)
        }
        host.onPhaseChange = { [weak self] phase in self?.phaseChanged(phase) }
        return host
    }

    /// The task is over when the loop is idle again after having worked, or has failed.
    private func phaseChanged(_ phase: AgentPhase) {
        switch phase {
        case .starting, .thinking, .acting, .confirming, .paused: sawWork = true
        case .idle: if sawWork { finish() }
        case .error(let message):
            if surface.error == nil { surface.agentError(message) }
            finish()
        }
    }

    private func finish() {
        waiting?.resume()
        waiting = nil
    }
}

/// The loop's surface in Feynt: no avatar or voice, so what it says is collected for the
/// agent that asked, and a risky step is confirmed in the on-screen panel.
@MainActor
final class ComputerSurface: AgentUI {
    private(set) var messages: [String] = []
    private(set) var error: String?
    private(set) var requests = 0

    func reset() {
        messages = []
        error = nil
        requests = 0
    }

    func agentPhaseChanged(_ phase: AgentPhase) {}
    func agentActivity(_ text: String?) {}
    func agentSaid(_ text: String) { messages.append(text) }
    func agentError(_ text: String) { error = text }
    func agentConfirm(_ question: String) async -> Bool { await ComputerConfirm.ask(question) }
    func agentMetrics(_ metrics: TurnMetrics) { requests += 1 }
    func agentTaskStarted(_ instruction: String) {}
}

extension APIServer {
    /// `GET /computer` says whether computer use is on; `POST /computer {"task": …}` runs one.
    func handleComputer(_ request: HTTPRequest, _ responder: HTTPResponder) {
        // A web page must not be able to drive the screen through a request to localhost.
        guard isAllowedOrigin(request) else {
            responder.sendJSON(status: 403, object: ["error": ["message": "Origin not allowed"]])
            return
        }
        if request.method == "GET" {
            responder.sendJSON(status: 200, object: ["enabled": settings.computerUse, "busy": computer.isBusy])
            return
        }
        let body = (try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]
        guard let task = (body?["task"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines), !task.isEmpty
        else {
            responder.sendJSON(status: 400, object: ["error": ["message": "expected {\"task\": \"what to do\"}"]])
            return
        }
        Task { @MainActor in
            do {
                let outcome = try await runComputer(task)
                responder.sendJSON(status: 200, object: outcome.object)
            } catch {
                responder.sendJSON(status: 403, object: ["error": ["message": error.localizedDescription]])
            }
        }
    }

    /// Shared by the HTTP route and the MCP tool.
    func runComputer(_ task: String) async throws -> ComputerOutcome {
        guard settings.computerUse else { throw ComputerRunner.Refusal.off }
        let spec = engine.activeModel ?? settings.selectedModel
        AppLog.write("computer task: \(task.count) characters")
        let outcome = try await computer.run(
            task, baseURL: URL(string: baseURL)!, vision: Self.hasVision(spec),
            contextTokens: spec.contextLimit ?? Self.contextLength(of: spec))
        AppLog.write(
            "computer task ended: ok \(outcome.ok), \(outcome.requests) requests, "
                + String(format: "%.1f s", outcome.seconds))
        return outcome
    }
}
