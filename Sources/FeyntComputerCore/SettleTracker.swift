import Foundation

/// When to read the screen again after a batch of commands, until it shows their effect.
///
/// The agent loop takes its first look a short fixed delay after the batch (`AgentSettings.settleDelayMs`),
/// as before, so an app that reacts at once costs nothing extra. Only when that look still matches the
/// screen the batch acted on does it look again, on a growing schedule, until the first change or `cap`.
/// A change first seen on such a late look usually means a slow app in the middle of updating (a sheet
/// sliding in, a page loading), so the tracker then waits for a quiet period: two reads in a row that
/// match. A change on the first look is taken as is.
///
/// Pure: the caller does the reading and sleeping and passes in what it saw and when, measured from the
/// end of the batch, so the schedule can be tested without a clock. Screens are compared by
/// `ScreenFingerprint`; with no fingerprint (too few elements, no Accessibility) nothing can be told
/// apart, so the first look is used.
public struct SettleTracker: Sendable {

    public struct Plan: Equatable, Sendable {
        /// Waits before each look again while the screen still matches; the last one repeats.
        /// Empty: never look again.
        public var recheckWaits: [Duration]
        /// After a change first seen on a look again, wait this long and look once more, until two looks
        /// in a row match. nil: finish at the first change (the done check needs no more).
        public var quiet: Duration?
        /// No look starts later than this after the batch ended.
        public var cap: Duration

        public init(recheckWaits: [Duration], quiet: Duration?, cap: Duration) {
            self.recheckWaits = recheckWaits
            self.quiet = quiet
            self.cap = cap
        }
    }

    public enum Outcome: Equatable, Sendable {
        /// The screen showed a change (or the goal was met).
        case changed
        /// It still matched the screen the batch acted on when the plan ran out.
        case unchanged
        /// The screens can't be compared.
        case unknown
    }

    public enum Step: Equatable, Sendable {
        /// Sleep this long, read the screen and `record` it.
        case wait(Duration)
        /// Use the last read.
        case finish(Outcome)
    }

    public let plan: Plan
    /// The fingerprint of the screen the batch acted on.
    public let baseline: Int?
    /// Reads recorded so far.
    public private(set) var reads = 0
    private var previous: Int?
    private var sawChange = false

    public init(baseline: Int?, plan: Plan) {
        self.baseline = baseline
        self.plan = plan
    }

    /// Records a read and says what to do next.
    /// - Parameters:
    ///   - fingerprint: `ScreenFingerprint.of` the read.
    ///   - elapsed: Time from the end of the batch to the end of this read.
    ///   - goalMet: What the caller waits for, when it isn't simply "the screen changed" (the done check
    ///     also waits for an opened app to come to the front). nil: the fingerprint differs from `baseline`.
    public mutating func record(fingerprint: Int?, at elapsed: Duration, goalMet: Bool? = nil) -> Step {
        reads += 1
        let last = previous
        previous = fingerprint
        if sawChange {
            if fingerprint == last || elapsed >= plan.cap { return .finish(.changed) }
            return .wait(min(plan.quiet ?? .zero, plan.cap - elapsed))
        }
        let met: Bool
        if let goalMet {
            met = goalMet
        } else {
            guard let fingerprint, let baseline else { return .finish(.unknown) }
            met = fingerprint != baseline
        }
        if met {
            guard reads > 1, let quiet = plan.quiet, quiet > .zero, elapsed < plan.cap else { return .finish(.changed) }
            sawChange = true
            return .wait(min(quiet, plan.cap - elapsed))
        }
        guard elapsed < plan.cap, let last = plan.recheckWaits.last else { return .finish(.unchanged) }
        let wait = reads <= plan.recheckWaits.count ? plan.recheckWaits[reads - 1] : last
        return .wait(min(wait, plan.cap - elapsed))
    }

    /// Whether the accessibility tree (what `ScreenFingerprint` hashes) can show the batch's effect. A batch
    /// ending in a click or drag at a point (a canvas, a map, an image editor), or one that acted on a sparse
    /// screen (where the screenshot carries what matters), changes pixels the tree doesn't describe: looking
    /// again for a change there would only run to the cap.
    public static func treeCanShowEffect(of batch: [Action], actedOnSparseScreen: Bool) -> Bool {
        guard !actedOnSparseScreen else { return false }
        switch batch.last(where: \.touchesUI) {
        case .click(.point, _, _, _)?, .drag?:
            return false
        default:
            return true
        }
    }

    /// Whether a batch is worth looking again for: some command in it normally shows on screen. Moving
    /// the pointer and copying (`cmd+c`) usually don't, and waiting for them would only delay the next turn.
    public static func expectsVisibleChange(_ batch: [Action]) -> Bool {
        batch.contains { action in
            switch action {
            case .move:
                return false
            case let .key(combos):
                return !combos.allSatisfy { $0.key == "c" && $0.modifiers == [.command] }
            default:
                return action.touchesUI
            }
        }
    }
}
