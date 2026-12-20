import Foundation

/// What an executor does with the rest of a batch once one of its commands failed or was declined.
///
/// The model plans a batch as a whole: after a failed `click #12` the queued `type "…\n"` would land
/// wherever focus happens to be, and after a failed `open` the keys go to the previous app. So a
/// failure of a command that touches the UI drops every queued command, and every command enqueued
/// after it, until the agent loop reads the feedback (`takeNote`) or cancels. A declined confirmation
/// does the same. Failures of `say`, `wait` and drawings don't count: nothing later depends on them.
public struct BatchDrop: Sendable {

    public enum Reason: Equatable, Sendable {
        case declined
        /// The short description of the command that failed.
        case failed(String)
    }

    public private(set) var reason: Reason?
    /// Short descriptions of the commands dropped so far.
    public private(set) var dropped: [String] = []

    /// How many dropped commands the note names; the rest are only counted.
    static let listedCommands = 5

    public init() {}

    /// Whether later commands are being dropped.
    public var isDropping: Bool { reason != nil }

    /// Whether a failure of `action` drops the rest of the batch.
    public static func failureDropsRest(_ action: Action) -> Bool { action.touchesUI }

    /// Starts dropping (the first reason is kept) and drops the commands still queued.
    public mutating func start(_ reason: Reason, dropping queued: [Action]) {
        if self.reason == nil { self.reason = reason }
        for action in queued { drop(action) }
    }

    /// Records a command that was dropped instead of queued. Control commands (`look`, `done`) don't count,
    /// and neither do questions: the risk gate adds its own, which the model never wrote.
    public mutating func drop(_ action: Action) {
        guard !action.isControl else { return }
        if case .confirm = action { return }
        dropped.append(action.shortDescription)
    }

    /// The feedback line about what was dropped (nil when nothing was), and stops dropping. What matters
    /// comes first: the screen block cuts each feedback line at 200 characters.
    public mutating func takeNote() -> String? {
        defer { self = BatchDrop() }
        guard let reason, !dropped.isEmpty else { return nil }
        switch reason {
        case .declined:
            return "skipped \(dropped.count) later command(s) after the user declined"
        case let .failed(what):
            var listed = dropped.prefix(Self.listedCommands).joined(separator: "; ")
            if dropped.count > Self.listedCommands { listed += "; …" }
            return "skipped \(dropped.count) later command(s) because “\(what)” failed; don't repeat a step that may "
                + "have worked. Skipped: \(listed)"
        }
    }
}
