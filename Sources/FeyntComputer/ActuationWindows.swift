import AppKit

/// Freefall's own windows, as actuation sees them.
///
/// Perception leaves them out (the element list covers other apps, and screenshots exclude
/// Freefall), so the agent's input must behave as if they weren't there: the command panel gives
/// up keyboard focus before keys are posted, and windows over a pointer target let mouse events
/// through for that action. Otherwise the agent would type into, click or scroll the panel that
/// sits at the top center of the screen.
@MainActor
enum ActuationWindows {
    /// Gives keyboard focus back to the frontmost app if one of Freefall's non-activating panels
    /// (the command panel, after the user typed an instruction or answered a question) holds it.
    /// Ordering the panel out and straight back in returns the keyboard without hiding the panel,
    /// as `CommandPanelController.resignKeyFocus()` does. Returns true if a panel gave up focus.
    static func resignKeyFocus() -> Bool {
        var resigned = false
        for window in NSApplication.shared.windows {
            guard window.isKeyWindow, window.isVisible, window.styleMask.contains(.nonactivatingPanel) else { continue }
            window.orderOut(nil)
            window.orderFrontRegardless()
            resigned = true
        }
        return resigned
    }

    /// Makes each visible Freefall window whose frame contains one of `points` (Quartz) ignore
    /// mouse events, and returns those windows for `restoreMouse`. Windows that already ignore
    /// them (the overlay) are left alone.
    static func letMouseThrough(at points: [CGPoint]) -> [NSWindow] {
        guard !points.isEmpty else { return [] }
        let covering = NSApplication.shared.windows.filter { window in
            guard window.isVisible, !window.ignoresMouseEvents else { return false }
            let frame = ScreenGeometry.quartzRect(fromCocoa: window.frame)
            return points.contains { frame.contains($0) }
        }
        for window in covering { window.ignoresMouseEvents = true }
        return covering
    }

    /// Undoes `letMouseThrough`.
    static func restoreMouse(_ windows: [NSWindow]) {
        for window in windows { window.ignoresMouseEvents = false }
    }
}
