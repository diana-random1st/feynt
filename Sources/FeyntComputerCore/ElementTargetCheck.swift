import Foundation

/// Checks a command's element ids against the screen the model was shown, the moment its line is parsed.
///
/// A made-up id would fail at execution time anyway ("#99 is no longer on screen"), but that message is
/// wrong for an id that was never listed, and it only comes after the slower commands ahead of it ran.
/// Disabled elements are not refused here: in `set #5 "hi"` then `click #7`, Send (#7) is often
/// disabled until the text is typed, so only a live check right before the click can tell.
public enum ElementTargetCheck {

    /// What is wrong with `action`'s targets on `screen`, or nil when they are all listed (or the
    /// action has no element targets, or doesn't touch the UI: a drawing at a missing id is harmless).
    public static func problem(for action: Action, in screen: ScreenObservation?) -> String? {
        guard let screen, action.touchesUI else { return nil }
        let ids = Set(screen.elements.map(\.id))
        for id in elementIDs(of: action) where !ids.contains(id) {
            return "no #\(id) in the latest screen; use only listed ids"
        }
        return nil
    }

    /// The element ids an action points at.
    static func elementIDs(of action: Action) -> [Int] {
        let targets: [Target?]
        switch action {
        case let .click(target, _, _, _), let .move(target), let .set(target, _): targets = [target]
        case let .drag(from, to): targets = [from, to]
        case let .scroll(target, _, _): targets = [target]
        default: targets = []
        }
        return targets.compactMap { target in
            if case let .element(id)? = target { return id }
            return nil
        }
    }
}
