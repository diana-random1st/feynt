import Carbon
import CoreGraphics
import Foundation
import FeyntComputerCore

/// Maps characters to virtual key codes for the active keyboard layout, so shortcuts such as
/// ⌘Z or ⌘A hit the right physical keys on AZERTY, QWERTZ, Dvorak and non-Latin layouts.
///
/// The maps are built once per layout with `UCKeyTranslate` and rebuilt when the selected
/// input source changes (distributed notification) or its id differs from the cached one.
/// Named keys (return, arrows, F-keys, …) never go through the layout: they always use
/// `KeyCodes`, whose codes are position-based and identical on every layout.
@MainActor
final class ActuationKeyboardLayout {
    /// The keyboard layout is process-wide state, so one cache serves every caller.
    static let shared = ActuationKeyboardLayout()

    /// Keypad keys produce the same characters as the main block; never prefer them.
    private static let keypadCodes: Set<CGKeyCode> = [
        65, 67, 69, 71, 75, 76, 78, 81, 82, 83, 84, 85, 86, 87, 88, 89, 91, 92,
    ]
    private static let commandState = UInt32((cmdKey >> 8) & 0xFF)
    private static let shiftState = UInt32((shiftKey >> 8) & 0xFF)

    private var layoutID: String?
    /// Character produced with no modifiers → key code.
    private var plain: [String: CGKeyCode] = [:]
    /// Character produced while ⌘ is held (layouts like "Dvorak – QWERTY ⌘" or Cyrillic
    /// switch to a Latin map under ⌘, which is what apps match key equivalents against).
    private var command: [String: CGKeyCode] = [:]
    /// Character produced with ⇧ only (punctuation that needs shift on this layout).
    private var shifted: [String: CGKeyCode] = [:]
    private var isStale = true
    private var inputSourceObserver: NSObjectProtocol?

    private init() {
        inputSourceObserver = DistributedNotificationCenter.default().addObserver(
            forName: Notification.Name(kTISNotifySelectedKeyboardInputSourceChanged as String),
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated { self?.isStale = true }
        }
    }

    /// Rebuilds the maps if the input source changed. Cheap when nothing changed.
    func refreshIfNeeded() {
        guard let source = Self.currentLayoutSource() else {
            if layoutID != nil || isStale { reset() }
            return
        }
        let id = Self.stringProperty(source, kTISPropertyInputSourceID) ?? ""
        guard isStale || id != layoutID else { return }
        isStale = false
        layoutID = id
        rebuild(from: source)
    }

    /// The virtual key for a combo's key on the current layout, and whether ⇧ must be added
    /// to produce that character. Nil when the key is unknown.
    func keyCode(for combo: KeyCombo) -> (code: CGKeyCode, addShift: Bool)? {
        let key = combo.key
        if key.count == 1 {
            if combo.modifiers.contains(.command), let code = command[key] { return (code, false) }
            if let code = plain[key] { return (code, false) }
            // Digits sit on the same physical keys everywhere (AZERTY needs shift for them in
            // text, but shortcuts like ⌘1 use the unshifted key), so they fall through to KeyCodes.
            let isDigit = key.unicodeScalars.allSatisfy { CharacterSet.decimalDigits.contains($0) }
            if !isDigit, let code = shifted[key] { return (code, true) }
        }
        return KeyCodes.keyCode(for: key).map { (CGKeyCode($0), false) }
    }

    // MARK: - Building

    private func reset() {
        layoutID = nil
        plain = [:]
        command = [:]
        shifted = [:]
        isStale = false
    }

    private func rebuild(from source: TISInputSource) {
        var plain: [String: CGKeyCode] = [:]
        var command: [String: CGKeyCode] = [:]
        var shifted: [String: CGKeyCode] = [:]
        defer {
            self.plain = plain
            self.command = command
            self.shifted = shifted
        }
        guard let raw = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else { return }
        let data = Unmanaged<CFData>.fromOpaque(raw).takeUnretainedValue()
        guard let bytes = CFDataGetBytePtr(data) else { return }
        let keyboardType = UInt32(LMGetKbdType())

        withExtendedLifetime(source) {
            bytes.withMemoryRebound(to: UCKeyboardLayout.self, capacity: 1) { layout in
                // Ascending order means the first (main-block) key wins for duplicate characters.
                for code in CGKeyCode(0)..<128 where !Self.keypadCodes.contains(code) {
                    if let s = Self.translate(layout, code, modifierState: 0, keyboardType: keyboardType) {
                        let key = s.lowercased()
                        if plain[key] == nil { plain[key] = code }
                    }
                    if let s = Self.translate(layout, code, modifierState: Self.commandState, keyboardType: keyboardType) {
                        let key = s.lowercased()
                        if command[key] == nil { command[key] = code }
                    }
                    if let s = Self.translate(layout, code, modifierState: Self.shiftState, keyboardType: keyboardType),
                       shifted[s] == nil {
                        shifted[s] = code
                    }
                }
            }
        }
    }

    /// The single printable character a key produces in a modifier state, if any.
    private static func translate(_ layout: UnsafePointer<UCKeyboardLayout>, _ code: CGKeyCode,
                                  modifierState: UInt32, keyboardType: UInt32) -> String? {
        let maxLength = 4
        var deadKeyState: UInt32 = 0
        var length = 0
        var chars = [UniChar](repeating: 0, count: maxLength)
        let status = UCKeyTranslate(layout, code, UInt16(kUCKeyActionDown), modifierState, keyboardType,
                                    OptionBits(kUCKeyTranslateNoDeadKeysMask), &deadKeyState,
                                    maxLength, &length, &chars)
        guard status == noErr, length > 0 else { return nil }
        let s = String(utf16CodeUnits: chars, count: length)
        guard s.count == 1, let scalar = s.unicodeScalars.first,
              !CharacterSet.controlCharacters.contains(scalar),
              !CharacterSet.whitespacesAndNewlines.contains(scalar) else { return nil }
        return s
    }

    /// The current keyboard layout, or the current ASCII-capable one when the selected input
    /// source (e.g. some input methods) has no Unicode layout data.
    private static func currentLayoutSource() -> TISInputSource? {
        if let source = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue(),
           TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) != nil {
            return source
        }
        return TISCopyCurrentASCIICapableKeyboardLayoutInputSource()?.takeRetainedValue()
    }

    private static func stringProperty(_ source: TISInputSource, _ key: CFString) -> String? {
        guard let raw = TISGetInputSourceProperty(source, key) else { return nil }
        return Unmanaged<CFString>.fromOpaque(raw).takeUnretainedValue() as String
    }
}
