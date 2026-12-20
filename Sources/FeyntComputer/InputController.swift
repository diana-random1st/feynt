import AppKit
import Carbon
import CoreGraphics
import FeyntComputerCore

/// Posts synthetic mouse and keyboard events (`CGEvent`) for the agent.
///
/// Every event is stamped with `SyntheticInput.eventTag` and posted at the HID tap, and
/// `SyntheticInput.lastPostUptime` is updated, so the user-activity monitor can tell the
/// agent's input from the user's. All coordinates are Quartz global points.
///
/// Every loop checks for task cancellation, and presses stay balanced when cancelled:
/// a key or click press and its release are posted together without suspending, and a
/// drag always releases its button.
@MainActor
final class InputController {
    private static let glideFrame: Duration = .microseconds(8_333) // ~120 Hz
    private static let sleepTolerance: Duration = .microseconds(500)
    private static let clickPairGap: Duration = .milliseconds(25)
    private static let keyPressGap: Duration = .milliseconds(12)
    private static let typingChunkGap: Duration = .milliseconds(2)
    private static let scrollChunkGap: Duration = .milliseconds(8)
    /// Longer text is pasted instead of typed.
    private static let pasteThreshold = 400
    private static let unicodeChunkLength = 16
    private static let scrollChunkLines = 3
    /// Longest wait before the user's clipboard is restored after a paste.
    private static let pasteLandTimeout: TimeInterval = 2
    /// Extra wait after the pasted text shows up in the field.
    private static let pasteRestoreGrace: Duration = .milliseconds(100)
    /// nspasteboard.org convention: clipboard managers skip transient content.
    private static let transientPasteboardType = NSPasteboard.PasteboardType("org.nspasteboard.TransientType")
    /// Modifier keys in the order they are pressed (released in reverse).
    private static let modifierOrder: [KeyModifier] = [.control, .option, .shift, .command]
    private static let numericPadKeys: Set<String> = ["left", "right", "up", "down", "keypadenter"]
    private static let functionFlagKeys: Set<String> = [
        "left", "right", "up", "down", "home", "end", "pageup", "pagedown", "forwarddelete", "help",
    ]

    /// One HID-state source for every event. Created on first use, on the main actor.
    private lazy var source: CGEventSource? = {
        let source = CGEventSource(stateID: .hidSystemState)
        // Don't suppress the user's real input after our events: they must be able to take over instantly.
        source?.localEventsSuppressionInterval = 0
        return source
    }()
    private var layout: ActuationKeyboardLayout { .shared }
    /// Button held by an in-progress drag; pointer moves become drag events while set.
    private var heldButton: MouseButton?
    private var lastPostedLocation: CGPoint?
    private var pendingPasteboardRestore: PendingPasteboardRestore?

    private struct PendingPasteboardRestore {
        /// The user's clipboard from before the first of possibly several consecutive pastes.
        var items: [NSPasteboardItem]
        var task: Task<Void, Never>
    }

    private enum TypingSegment {
        case unicode([UniChar])
        case key(String)
    }

    /// Nonisolated so it can serve as a default argument; it touches no main-actor state.
    nonisolated init() {}

    /// The pointer's current position in Quartz global points.
    var mouseLocation: CGPoint {
        CGEvent(source: nil)?.location ?? lastPostedLocation ?? .zero
    }

    // MARK: - Mouse

    /// Glides the pointer to `point` with an ease-out curve at ~120 Hz (drag events while a
    /// button is held). A zero duration posts a single move.
    func moveMouse(to point: CGPoint, duration: TimeInterval) async {
        guard !Task.isCancelled else { return }
        let (type, button) = pointerMoveEvent()
        let start = mouseLocation
        guard duration > 0, hypot(point.x - start.x, point.y - start.y) >= 1 else {
            postMouse(type, at: point, button: button)
            return
        }
        await glide(from: start, to: point, duration: duration, type: type, button: button)
    }

    /// Posts `count` down/up pairs (click state 1…count) at `point`, ~25 ms apart.
    func click(at point: CGPoint, button: MouseButton, count: Int, modifiers: [KeyModifier]) async {
        let flags = KeyCodes.flags(for: modifiers)
        let (down, up, cgButton) = Self.clickEvents(for: button)
        let clicks = min(max(count, 1), 5)
        for n in 1...clicks {
            if n > 1 {
                guard await pause(Self.clickPairGap) else { return }
            } else if Task.isCancelled {
                return
            }
            postMouse(down, at: point, button: cgButton, clickState: Int64(n), flags: flags)
            postMouse(up, at: point, button: cgButton, clickState: Int64(n), flags: flags)
        }
    }

    /// Presses the left button at `start`, drags to `end` in steps, and releases.
    /// The button is released even if the task is cancelled mid-drag.
    func drag(from start: CGPoint, to end: CGPoint, duration: TimeInterval) async {
        guard !Task.isCancelled else { return }
        postMouse(.mouseMoved, at: start, button: .left)
        postMouse(.leftMouseDown, at: start, button: .left, clickState: 1)
        heldButton = .left
        defer { heldButton = nil }

        // Give the app a moment to register the press before moving (Finder, sliders, window drags),
        // and drop targets a moment to react before releasing. Pauses end early on cancellation.
        await pause(.milliseconds(50))
        if !Task.isCancelled {
            await glide(from: start, to: end, duration: max(duration, 0.15), type: .leftMouseDragged, button: .left)
        }
        if !Task.isCancelled {
            await pause(.milliseconds(50))
        }
        let releasePoint = Task.isCancelled ? (lastPostedLocation ?? end) : end
        postMouse(.leftMouseUp, at: releasePoint, button: .left, clickState: 1)
    }

    /// Scrolls by lines. `dy > 0` scrolls down (content moves up), `dx > 0` scrolls right.
    /// Moves the pointer to `point` first when given; large amounts go in chunks of ≤ 3 lines.
    func scroll(at point: CGPoint?, dx: Int, dy: Int) async {
        guard !Task.isCancelled else { return }
        var remainingX = min(max(dx, -1_000), 1_000)
        var remainingY = min(max(dy, -1_000), 1_000)
        guard remainingX != 0 || remainingY != 0 else { return }

        if let point {
            let current = mouseLocation
            if hypot(point.x - current.x, point.y - current.y) >= 1 {
                let (type, button) = pointerMoveEvent()
                postMouse(type, at: point, button: button)
                guard await pause(Self.scrollChunkGap) else { return }
            }
        }
        var isFirst = true
        while remainingX != 0 || remainingY != 0 {
            if !isFirst {
                guard await pause(Self.scrollChunkGap) else { return }
            }
            isFirst = false
            let stepX = min(max(remainingX, -Self.scrollChunkLines), Self.scrollChunkLines)
            let stepY = min(max(remainingY, -Self.scrollChunkLines), Self.scrollChunkLines)
            remainingX -= stepX
            remainingY -= stepY
            guard let event = CGEvent(scrollWheelEvent2Source: source, units: .line, wheelCount: 2,
                                      wheel1: Int32(-stepY), wheel2: Int32(-stepX), wheel3: 0) else { continue }
            if let point { event.location = point }
            post(event)
        }
    }

    // MARK: - Keyboard

    /// Types text into the focused element. `\n` presses Return and `\t` presses Tab; other
    /// text goes in Unicode chunks of ≤ 16 UTF-16 units. Text over 400 characters is pasted.
    /// `oneCharacterPerEvent` sends each character as its own key press, for focus that is not a
    /// text field: an app reading key presses (Calculator) takes only the first character of a chunk.
    func type(_ text: String, oneCharacterPerEvent: Bool = false) async {
        guard !text.isEmpty, !Task.isCancelled else { return }
        if willPaste(text) {
            await paste(text)
            return
        }
        var previousWasKey = false
        if oneCharacterPerEvent { layout.refreshIfNeeded() }
        let chunkLength = oneCharacterPerEvent ? 1 : Self.unicodeChunkLength
        for (index, segment) in Self.segments(for: text, chunkLength: chunkLength).enumerated() {
            let isKey: Bool
            if case .key = segment { isKey = true } else { isKey = false }
            if index > 0 {
                let keyGap = isKey || previousWasKey || oneCharacterPerEvent
                guard await pause(keyGap ? Self.keyPressGap : Self.typingChunkGap) else { return }
            }
            switch segment {
            case .unicode(let units):
                // One character: carry its key code too, as a real press does. Calculator's scientific
                // mode reads the code, and code 0 is the A key (`48*76` became `4×tan(9)`).
                let key = oneCharacterPerEvent
                    ? layout.keyCode(for: KeyCombo(key: String(decoding: units, as: UTF16.self))) : nil
                postUnicode(units, code: key?.code ?? 0, shift: key?.addShift ?? false)
            case .key(let name):
                pressOnce(KeyCombo(key: name)) // named keys never use the layout map
            }
            previousWasKey = isKey
        }
    }

    /// Whether `type` pastes `text` (over 400 characters) instead of typing it. A paste inserts
    /// Tabs and Returns as characters, so it never moves focus.
    func willPaste(_ text: String) -> Bool {
        text.count > Self.pasteThreshold
    }

    /// Presses each combo (honoring `repeatCount`) with its modifiers, ~12 ms apart.
    /// Character keys are translated through the active keyboard layout.
    func press(_ combos: [KeyCombo]) async {
        guard !combos.isEmpty, !Task.isCancelled else { return }
        layout.refreshIfNeeded()
        var isFirst = true
        for combo in combos {
            for _ in 0..<max(1, combo.repeatCount) {
                if !isFirst {
                    guard await pause(Self.keyPressGap) else { return }
                }
                isFirst = false
                pressOnce(combo)
            }
        }
    }

    /// Keys in `combos` that have no virtual key code on any path (layout or `KeyCodes`).
    func unknownKeys(in combos: [KeyCombo]) -> [String] {
        layout.refreshIfNeeded()
        return combos.filter { layout.keyCode(for: $0) == nil }.map(\.key)
    }

    // MARK: - Private: mouse

    private func pointerMoveEvent() -> (CGEventType, CGMouseButton) {
        switch heldButton {
        case .left?: return (.leftMouseDragged, .left)
        case .right?: return (.rightMouseDragged, .right)
        case .middle?: return (.otherMouseDragged, .center)
        case nil: return (.mouseMoved, .left)
        }
    }

    private static func clickEvents(for button: MouseButton) -> (CGEventType, CGEventType, CGMouseButton) {
        switch button {
        case .left: return (.leftMouseDown, .leftMouseUp, .left)
        case .right: return (.rightMouseDown, .rightMouseUp, .right)
        case .middle: return (.otherMouseDown, .otherMouseUp, .center)
        }
    }

    /// Moves along an ease-out cubic. Progress is time-based, so sleep jitter never stretches the
    /// glide; the final event lands exactly on `end` unless cancelled.
    private func glide(from start: CGPoint, to end: CGPoint, duration: TimeInterval,
                       type: CGEventType, button: CGMouseButton) async {
        let clock = ContinuousClock()
        let begin = clock.now
        let total = Duration.seconds(duration)
        while !Task.isCancelled {
            let progress = min(1, (clock.now - begin) / total)
            let eased = CGFloat(1 - pow(1 - progress, 3))
            let point = CGPoint(x: start.x + (end.x - start.x) * eased, y: start.y + (end.y - start.y) * eased)
            postMouse(type, at: point, button: button)
            if progress >= 1 { return }
            guard await pause(Self.glideFrame) else { return }
        }
    }

    private func postMouse(_ type: CGEventType, at point: CGPoint, button: CGMouseButton,
                           clickState: Int64? = nil, flags: CGEventFlags? = nil) {
        guard let event = CGEvent(mouseEventSource: source, mouseType: type,
                                  mouseCursorPosition: point, mouseButton: button) else { return }
        if let clickState { event.setIntegerValueField(.mouseEventClickState, value: clickState) }
        if let flags { event.flags = flags }
        post(event)
        lastPostedLocation = point
    }

    // MARK: - Private: keyboard

    /// One key press: modifier keys down, key down/up, modifier keys up — all without suspending,
    /// so cancellation can never leave a key or modifier stuck.
    private func pressOnce(_ combo: KeyCombo) {
        guard let resolved = layout.keyCode(for: combo) else { return }
        var modifiers = combo.modifiers
        if resolved.addShift, !modifiers.contains(.shift) { modifiers.append(.shift) }

        // Real arrow/navigation/F-key events carry these flags; some apps rely on them.
        var keyFlags = KeyCodes.flags(for: modifiers)
        if Self.numericPadKeys.contains(combo.key) { keyFlags.insert(.maskNumericPad) }
        if Self.functionFlagKeys.contains(combo.key) || Self.isFunctionKey(combo.key) { keyFlags.insert(.maskSecondaryFn) }

        // fn is flag-only: pressing the Globe key itself can trigger system actions.
        let held = Self.modifierOrder.filter { modifiers.contains($0) }
        var heldFlags: CGEventFlags = modifiers.contains(.function) ? .maskSecondaryFn : []
        for modifier in held {
            heldFlags.formUnion(KeyCodes.flags(for: [modifier]))
            postKey(Self.virtualKey(for: modifier), down: true, flags: heldFlags)
        }
        postKey(resolved.code, down: true, flags: keyFlags)
        postKey(resolved.code, down: false, flags: keyFlags)
        for modifier in held.reversed() {
            heldFlags.subtract(KeyCodes.flags(for: [modifier]))
            postKey(Self.virtualKey(for: modifier), down: false, flags: heldFlags)
        }
    }

    private func postKey(_ code: CGKeyCode, down: Bool, flags: CGEventFlags) {
        guard let event = CGEvent(keyboardEventSource: source, virtualKey: code, keyDown: down) else { return }
        event.flags = flags
        post(event)
    }

    private func postUnicode(_ units: [UniChar], code: CGKeyCode = 0, shift: Bool = false) {
        for down in [true, false] {
            guard let event = CGEvent(keyboardEventSource: source, virtualKey: code, keyDown: down) else { continue }
            // Explicit flags: a physically held modifier must not turn text into shortcuts.
            event.flags = shift ? .maskShift : []
            units.withUnsafeBufferPointer { buffer in
                event.keyboardSetUnicodeString(stringLength: buffer.count, unicodeString: buffer.baseAddress)
            }
            post(event)
        }
    }

    private static func virtualKey(for modifier: KeyModifier) -> CGKeyCode {
        switch modifier {
        case .command: return CGKeyCode(kVK_Command)
        case .shift: return CGKeyCode(kVK_Shift)
        case .option: return CGKeyCode(kVK_Option)
        case .control: return CGKeyCode(kVK_Control)
        case .function: return CGKeyCode(kVK_Function)
        }
    }

    private static func isFunctionKey(_ key: String) -> Bool {
        key.count >= 2 && key.count <= 3 && key.hasPrefix("f") && Int(key.dropFirst()) != nil
    }

    /// Splits text into Unicode chunks (never splitting a grapheme cluster) and Return/Tab presses.
    private static func segments(for text: String, chunkLength: Int) -> [TypingSegment] {
        var result: [TypingSegment] = []
        var chunk: [UniChar] = []
        func flush() {
            if !chunk.isEmpty {
                result.append(.unicode(chunk))
                chunk.removeAll(keepingCapacity: true)
            }
        }
        for character in text {
            if character == "\n" || character == "\r" || character == "\r\n" {
                flush()
                result.append(.key("return"))
                continue
            }
            if character == "\t" {
                flush()
                result.append(.key("tab"))
                continue
            }
            let units = Array(String(character).utf16)
            if units.count > max(chunkLength, unicodeChunkLength) {
                // An unusually long cluster (e.g. tag-sequence emoji): send it scalar by scalar.
                flush()
                for scalar in character.unicodeScalars { result.append(.unicode(Array(String(scalar).utf16))) }
                continue
            }
            if !chunk.isEmpty, chunk.count + units.count > chunkLength { flush() }
            chunk.append(contentsOf: units)
        }
        flush()
        return result
    }

    // MARK: - Private: paste

    /// Puts `text` on the pasteboard, presses ⌘V, and restores the user's clipboard once the paste
    /// has landed: when the focused field shows the text (plus a short grace), or after 2 s if
    /// that can't be seen. A fixed short delay could restore before a busy app reads the
    /// pasteboard, and the app would then paste the user's own clipboard (often a password just
    /// copied). Nothing is restored if something else writes to the pasteboard in the meantime.
    private func paste(_ text: String) async {
        // Read the focused field before ⌘V, to notice when the app has handled it.
        let probe = await ActuationAX.focusedTextProbe()
        guard !Task.isCancelled else { return }
        let pasteboard = NSPasteboard.general
        let original: [NSPasteboardItem]
        if let pending = pendingPasteboardRestore {
            // A paste is still waiting to restore: keep the user's original clipboard, not our text.
            pending.task.cancel()
            original = pending.items
        } else {
            original = Self.snapshot(of: pasteboard)
        }
        pendingPasteboardRestore = nil

        let item = NSPasteboardItem()
        item.setString(text, forType: .string)
        item.setData(Data(), forType: Self.transientPasteboardType)
        pasteboard.clearContents()
        guard pasteboard.writeObjects([item]) else {
            Self.restore(original, to: pasteboard, ifChangeCount: pasteboard.changeCount)
            return
        }
        let changeCount = pasteboard.changeCount
        layout.refreshIfNeeded()
        pressOnce(KeyCombo(modifiers: [.command], key: "v"))

        // Not tied to the caller's task: the clipboard is restored even if the action is cancelled.
        let insertedCount = text.utf16.count
        let task = Task { [weak self] in
            if let probe {
                if await ActuationAX.waitForInsertion(of: insertedCount, into: probe, timeout: Self.pasteLandTimeout) {
                    try? await Task.sleep(for: Self.pasteRestoreGrace)
                }
            } else {
                try? await Task.sleep(for: .seconds(Self.pasteLandTimeout))
            }
            guard !Task.isCancelled else { return }
            Self.restore(original, to: pasteboard, ifChangeCount: changeCount)
            self?.pendingPasteboardRestore = nil
        }
        pendingPasteboardRestore = PendingPasteboardRestore(items: original, task: task)
    }

    /// Deep copies of every pasteboard item (all types with readable data).
    private static func snapshot(of pasteboard: NSPasteboard) -> [NSPasteboardItem] {
        (pasteboard.pasteboardItems ?? []).compactMap { item in
            let copy = NSPasteboardItem()
            var hasData = false
            for type in item.types {
                if let data = item.data(forType: type) {
                    copy.setData(data, forType: type)
                    hasData = true
                }
            }
            return hasData ? copy : nil
        }
    }

    private static func restore(_ items: [NSPasteboardItem], to pasteboard: NSPasteboard, ifChangeCount expected: Int) {
        guard pasteboard.changeCount == expected else { return }
        pasteboard.clearContents()
        if !items.isEmpty { pasteboard.writeObjects(items) }
    }

    // MARK: - Private: posting

    private func post(_ event: CGEvent) {
        event.setIntegerValueField(.eventSourceUserData, value: SyntheticInput.eventTag)
        event.post(tap: .cghidEventTap)
        SyntheticInput.lastPostUptime = ProcessInfo.processInfo.systemUptime
    }

    /// Sleeps for `duration`; returns false (immediately) if the task is cancelled.
    @discardableResult
    private func pause(_ duration: Duration) async -> Bool {
        do {
            try await Task.sleep(for: duration, tolerance: Self.sleepTolerance)
            return true
        } catch {
            return false
        }
    }
}
