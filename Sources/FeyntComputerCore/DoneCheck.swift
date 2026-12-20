import Foundation

/// Decides whether a `done` written in the same turn as UI commands can be trusted: the screen must
/// have changed after a click or Return, and an app the batch opened (as its last UI command) must be in front.
///
/// Only the accessibility tree is compared, so screens it can't describe well (too few elements, a cut
/// short list, coordinate clicks on canvases) are never refused: a pixel-only change would look like
/// no change. `set` and `type` are left out on purpose: the field's value may not show in the tree.
///
/// Known limit: "before" is the screen at the start of the turn, not right before the last command, so
/// in `set #4 "hi"`, `click #9`, `done` the `set` alone counts as a change.
public enum DoneCheck {

    /// Whether `refusal` could refuse at all, so a done turn without a click, Return or app `open`
    /// finishes without another look at the screen.
    /// - Parameter focused: The focused element of the screen the batch acted on (see `isCommitting`).
    public static func needsCheck(lastUIAction: Action?, openedApp: String?, focused: UIElementInfo? = nil) -> Bool {
        isCommitting(lastUIAction, focused: focused) || openedApp.map(isAppName) == true
    }

    /// Why the done should not be accepted yet, or nil when nothing speaks against it.
    /// - Parameters:
    ///   - before: The fingerprint of the screen the turn acted on (`ScreenFingerprint`).
    ///   - after: A fresh observation taken after the batch ran.
    ///   - openedApp: The target of the batch's last `open`, when no UI command came after it (a later click
    ///     or key may hand off to another app on purpose).
    ///   - openedPID: The pid of the app that `open` brought forward, when the executor knows it. The front
    ///     app matching it settles the app check whatever its (localized) name; otherwise the name is compared.
    ///   - focused: The focused element of the screen the batch acted on (see `isCommitting`).
    ///   - sparseThreshold: Screens with fewer elements than this (menu bar excluded) are never called unchanged.
    public static func refusal(lastUIAction: Action?, before: Int?, after: ScreenObservation, openedApp: String?,
                               openedPID: Int32? = nil, focused: UIElementInfo? = nil, sparseThreshold: Int) -> String? {
        if let openedApp, isAppName(openedApp), !after.appName.isEmpty,
           !(openedPID.map { $0 != 0 && $0 == after.pid } ?? false),
           !sameApp(openedApp, front: after.appName, bundleID: after.bundleID) {
            return "“\(openedApp)” is not in front (\(after.appName) is)"
        }
        guard let action = lastUIAction, isCommitting(action, focused: focused), let before, !after.truncated,
              after.elements.filter({ !$0.isMenuBarItem }).count >= sparseThreshold,
              let fingerprint = ScreenFingerprint.of(after), fingerprint == before else { return nil }
        return "the screen didn't change after “\(action.shortDescription)”"
    }

    /// A click on a listed element, or a key press that includes Return or Enter: the commands that
    /// usually commit something visible. With focus in a text area (`focused`), a plain (or ⇧) Return types
    /// a newline rather than pressing a button, so it doesn't count; ⌘Return still does.
    static func isCommitting(_ action: Action?, focused: UIElementInfo? = nil) -> Bool {
        switch action {
        case let .click(.element, _, _, _)?:
            return true
        case let .key(combos)?:
            let inTextArea = focused?.role == "AXTextArea"
            return combos.contains { combo in
                ["return", "enter", "keypadenter"].contains(combo.key)
                    && !(inTextArea && combo.modifiers.allSatisfy { $0 == .shift })
            }
        default:
            return false
        }
    }

    /// Whether an `open` target names an app (not a URL, path, file or domain).
    static func isAppName(_ target: String) -> Bool {
        let name = normalized(target)
        guard !name.isEmpty else { return false }
        return !name.contains(":") && !name.contains("/") && !name.hasPrefix("~") && !name.contains(".")
    }

    /// Lenient app-name match: case-insensitive, ".app" ignored, either name inside the other ("Chrome"
    /// is "Google Chrome"). Finder in front also counts: opening a folder or a file's app often leaves it there.
    /// On a Mac set to another language the front app's name is localized ("Rechner" for `open "Calculator"`,
    /// and the prompt keeps commands in English), so the last part of its bundle id counts too.
    static func sameApp(_ opened: String, front: String, bundleID: String? = nil) -> Bool {
        let a = normalized(opened)
        let b = normalized(front)
        guard !a.isEmpty, !b.isEmpty else { return true }
        if a.contains(b) || b.contains(a) || b == "finder" { return true }
        let compact = a.filter { !$0.isWhitespace }
        guard compact.count >= 3, let last = bundleID?.split(separator: ".").last?.lowercased() else { return false }
        return last.contains(compact)
    }

    private static func normalized(_ name: String) -> String {
        var n = name.trimmingCharacters(in: .whitespacesAndNewlines.union(CharacterSet(charactersIn: "\"'“”‘’"))).lowercased()
        if n.hasSuffix(".app") { n.removeLast(4) }
        return n
    }
}
