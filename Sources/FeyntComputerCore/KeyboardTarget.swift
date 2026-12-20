import Foundation

/// Decides whether keys may be posted to the frontmost app.
///
/// Keys always go to whatever app is in front. Two cases are unsafe:
/// - `open` gave up waiting for the app to come to the front (a slow cold launch). The model's next
///   `type` or `key` was meant for that app, but would land in the previous one. The executor
///   keeps a `Hold` on the opened app; keys wait a moment for it and are refused if it still
///   isn't in front.
/// - A Gatekeeper or system alert came up that the model never saw. A plain Return there can
///   press "Open" without anyone reading the dialog.
///
/// Clicks are not held: they name their own target, and the executor re-checks it.
public enum KeyboardTarget {
    public enum Verdict: Equatable, Sendable {
        /// Keys can go now.
        case proceed
        /// Not in front yet: poll again.
        case wait
        /// The deadline passed and another app is still in front.
        case refuse
    }

    /// The app an `open` launched that was not in front when `open` returned.
    public struct Hold: Equatable, Sendable {
        public var pid: Int32
        /// The app's name, for the refusal message.
        public var name: String
        /// Timestamp of the observation the model was acting on when the hold was set. A newer
        /// observation means the model has looked again and seen what is really in front, so the
        /// hold no longer applies.
        public var observationStamp: Date?
        /// The executor's queue generation; `cancelAll` starts a new one and so ends the hold.
        public var generation: Int
        /// A keyboard action was already refused: later ones in the same batch are refused
        /// without waiting again.
        public var refused: Bool
        /// System uptime when the hold was set.
        public var setAt: TimeInterval

        /// A hold covers the rest of one batch; this bounds it for runs that never look again
        /// (instant commands, or a task that ended with `done` right after the `open`), so it
        /// can't refuse keys in a later task while the user's own app is legitimately in front.
        public static let lifetime: TimeInterval = 30

        public init(pid: Int32, name: String, observationStamp: Date?, generation: Int, setAt: TimeInterval,
                    refused: Bool = false) {
            self.pid = pid
            self.name = name
            self.observationStamp = observationStamp
            self.generation = generation
            self.setAt = setAt
            self.refused = refused
        }

        /// The hold ended: the model has looked again since, the queue was cancelled, or it
        /// outlived `lifetime` (`now` is system uptime).
        public func isStale(observationStamp current: Date?, generation currentGeneration: Int,
                            now: TimeInterval) -> Bool {
            current != observationStamp || currentGeneration != generation || now - setAt >= Self.lifetime
        }
    }

    /// Whether keys can go now. Freefall's own process and an unreadable front app count as
    /// "not yet" (the target is still coming forward), never as a match.
    public static func verdict(pending: Int32?, front: Int32?, ownPID: Int32, deadlinePassed: Bool) -> Verdict {
        guard let pending else { return .proceed }
        if let front, front == pending, front != ownPID { return .proceed }
        return deadlinePassed ? .refuse : .wait
    }

    /// Whether keys may go to the front app when no `open` is pending. It must be an app the model
    /// knows is in front (`allowed`: the one it last saw, one this batch opened, or one a click or
    /// key of this batch brought forward). Any other app came forward without the model: the user
    /// switched to it, and keys would land in their chat (`37*59` typed into a Telegram draft).
    /// Freefall's own panel or an unreadable front app is "not yet", as with a hold.
    public static func expectedAppVerdict(front: Int32?, ownPID: Int32, allowed: Set<Int32>,
                                          deadlinePassed: Bool) -> Verdict {
        guard let front, front != ownPID else { return deadlinePassed ? .refuse : .wait }
        return allowed.contains(front) ? .proceed : .refuse
    }

    /// Feedback for a refused keyboard action, so the model looks before trying again.
    public static func refusalMessage(front: String?, expected: String) -> String {
        "keys not sent: \(front ?? "another app") is in front, not \(expected); look again"
    }

    /// System alerts that can come up on their own: Gatekeeper ("downloaded from the Internet")
    /// and old-style notification alerts. Password sheets (SecurityAgent) are left out because
    /// the password-field check already asks before typing there.
    public static let systemPromptBundleIDs: Set<String> = [
        "com.apple.coreservices.uiagent",
        "com.apple.usernotificationcenter",
    ]

    /// The front app is one of those system alerts, and it isn't what the model last saw.
    public static func isUnseenSystemPrompt(frontBundle: String?, observedBundle: String?) -> Bool {
        guard let front = frontBundle?.lowercased(), systemPromptBundleIDs.contains(front) else { return false }
        return observedBundle?.lowercased() != front
    }

    /// Feedback for keys refused because a system alert the model hasn't seen is in front.
    public static func systemPromptMessage(front: String?) -> String {
        "keys not sent: a system dialog (\(front ?? "macOS")) came to the front; look again"
    }
}
