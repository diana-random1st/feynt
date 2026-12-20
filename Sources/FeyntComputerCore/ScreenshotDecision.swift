import Foundation

/// Whether one perception pass attaches a screenshot, and when it decides, so a pass that only wants a
/// picture of a sparse screen still reads the element tree once (see `Perceiving.observe(screenshotIf:)`).
public enum ScreenshotDecision: Sendable {
    case never
    case always
    /// Attach one when the predicate says the element list isn't enough.
    case ifNeeded(@Sendable (ScreenObservation) -> Bool)

    /// Decided before the tree is walked: true starts the capture alongside the walk. For `.ifNeeded`
    /// that happens only when the tree will certainly come back empty (no Accessibility, no app, or an
    /// app that didn't answer), so the predicate can judge `emptyScreen` now and the capture doesn't wait
    /// for the walk. Otherwise `captureAfterWalk` decides once the tree is known.
    /// - Parameters:
    ///   - emptyScreen: The observation as it will look without a screenshot, with no elements.
    public func captureAlongsideWalk(treeWillBeEmpty: Bool, recordingAllowed: Bool,
                                     emptyScreen: @autoclosure () -> ScreenObservation) -> Bool {
        guard recordingAllowed else { return false }
        switch self {
        case .never: return false
        case .always: return true
        case let .ifNeeded(needsScreenshot): return treeWillBeEmpty && needsScreenshot(emptyScreen())
        }
    }

    /// Decided after the walk, for an observation built without a screenshot: true to capture one now,
    /// for the same display and canvas. Only `.ifNeeded` ever captures this late.
    public func captureAfterWalk(_ observation: ScreenObservation, cancelled: Bool) -> Bool {
        guard case let .ifNeeded(needsScreenshot) = self, observation.screenshotJPEG == nil,
              observation.screenRecordingAvailable, !cancelled else { return false }
        return needsScreenshot(observation)
    }
}
