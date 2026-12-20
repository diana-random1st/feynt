import CoreGraphics
import Foundation

/// Key names → macOS virtual key codes (ANSI/US layout), and modifier parsing.
///
/// Letter/punctuation codes are layout-dependent; the actuation layer may translate
/// characters through the active keyboard layout instead and use these as a fallback.
public enum KeyCodes {
    /// Canonical key name → virtual key code.
    public static let codes: [String: UInt16] = {
        var m: [String: UInt16] = [
            "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
            "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17,
            "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26,
            "-": 27, "8": 28, "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35,
            "return": 36, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43,
            "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48, "space": 49, "`": 50,
            "delete": 51, "escape": 53, "capslock": 57,
            "keypadenter": 76, "help": 114, "home": 115, "pageup": 116, "forwarddelete": 117,
            "end": 119, "pagedown": 121, "left": 123, "right": 124, "down": 125, "up": 126,
            "volumeup": 72, "volumedown": 73, "mute": 74,
        ]
        let fkeys: [(Int, UInt16)] = [
            (1, 122), (2, 120), (3, 99), (4, 118), (5, 96), (6, 97), (7, 98), (8, 100),
            (9, 101), (10, 109), (11, 103), (12, 111), (13, 105), (14, 107), (15, 113),
            (16, 106), (17, 64), (18, 79), (19, 80), (20, 90),
        ]
        for (n, code) in fkeys { m["f\(n)"] = code }
        return m
    }()

    /// Friendly aliases → canonical names.
    public static let aliases: [String: String] = [
        "enter": "return", "ret": "return", "newline": "return", "⏎": "return", "↩": "return",
        "esc": "escape", "⎋": "escape",
        "backspace": "delete", "bksp": "delete", "⌫": "delete",
        "del": "forwarddelete", "fwddelete": "forwarddelete", "forward_delete": "forwarddelete", "⌦": "forwarddelete",
        "spacebar": "space", "␣": "space",
        "arrowup": "up", "uparrow": "up", "↑": "up",
        "arrowdown": "down", "downarrow": "down", "↓": "down",
        "arrowleft": "left", "leftarrow": "left", "←": "left",
        "arrowright": "right", "rightarrow": "right", "→": "right",
        "pgup": "pageup", "page_up": "pageup", "pgdn": "pagedown", "pgdown": "pagedown", "page_down": "pagedown",
        "equal": "=", "equals": "=", "plus": "=", "minus": "-", "dash": "-", "hyphen": "-",
        "comma": ",", "period": ".", "dot": ".", "slash": "/", "backslash": "\\",
        "semicolon": ";", "quote": "'", "apostrophe": "'", "grave": "`", "backtick": "`",
        "leftbracket": "[", "rightbracket": "]", "bracketleft": "[", "bracketright": "]",
        "caps": "capslock",
    ]

    /// Shifted characters → (base key, needs shift). Lets the model write `key cmd+?`.
    public static let shifted: [String: String] = [
        "!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6", "&": "7", "(": "9", ")": "0",
        "_": "-", "+": "=", "{": "[", "}": "]", "|": "\\", ":": ";", "\"": "'", "<": ",", ">": ".",
        "?": "/", "~": "`", "*": "8",
    ]

    /// Modifier word → modifier.
    public static func modifier(named raw: String) -> KeyModifier? {
        switch raw.lowercased() {
        case "cmd", "command", "⌘", "meta", "super", "win": return .command
        case "shift", "⇧": return .shift
        case "opt", "option", "alt", "⌥": return .option
        case "ctrl", "control", "ctl", "⌃": return .control
        case "fn", "globe", "function": return .function
        default: return nil
        }
    }

    /// Canonical key name for a raw token (after alias resolution), or nil if unknown.
    public static func canonicalKey(_ raw: String) -> String? {
        let lower = raw.lowercased()
        if codes[lower] != nil { return lower }
        if let a = aliases[lower], codes[a] != nil { return a }
        return nil
    }

    public static func keyCode(for canonical: String) -> UInt16? { codes[canonical] }

    public static func flags(for modifiers: [KeyModifier]) -> CGEventFlags {
        var f = CGEventFlags()
        for m in modifiers {
            switch m {
            case .command: f.insert(.maskCommand)
            case .shift: f.insert(.maskShift)
            case .option: f.insert(.maskAlternate)
            case .control: f.insert(.maskControl)
            case .function: f.insert(.maskSecondaryFn)
            }
        }
        return f
    }

    /// Parses a single combo token like `cmd+shift+t`, `ctrl+alt+delete`, `tab*3`, `cmd++`, `cmd+?`.
    public static func parseCombo(_ token: String) -> KeyCombo? {
        var text = token.trimmingCharacters(in: .whitespaces)
        guard !text.isEmpty else { return nil }

        // Repeat suffix: tab*3, down*10 (but a bare "*" is not a repeat).
        var repeatCount = 1
        if let star = text.lastIndex(of: "*"), star != text.startIndex {
            let countPart = text[text.index(after: star)...]
            if let n = Int(countPart), n > 0 {
                repeatCount = min(n, 100)
                text = String(text[..<star])
            }
        }

        // Split on "+", treating a trailing "++" as the plus key.
        var parts: [String]
        if text.hasSuffix("++") {
            parts = text.dropLast(2).split(separator: "+").map(String.init) + ["+"]
        } else if text == "+" {
            parts = ["+"]
        } else {
            parts = text.split(separator: "+", omittingEmptySubsequences: true).map(String.init)
        }
        guard !parts.isEmpty else { return nil }

        var modifiers: [KeyModifier] = []
        let keyRaw = parts.removeLast()
        for p in parts {
            guard let m = modifier(named: p) else { return nil }
            if !modifiers.contains(m) { modifiers.append(m) }
        }

        // A modifier alone (e.g. "shift") is not a key press we support.
        if modifier(named: keyRaw) != nil && canonicalKey(keyRaw) == nil { return nil }

        // A lone uppercase letter means shift + letter (`key A`). With other modifiers the case is
        // ignored: models write `cmd+A` / `Ctrl+C` meaning ⌘A / ⌃C, not ⌘⇧A.
        if modifiers.isEmpty, keyRaw.count == 1, let ch = keyRaw.first, ch.isLetter, ch.isUppercase,
           let key = canonicalKey(String(ch).lowercased()) {
            return KeyCombo(modifiers: [.shift], key: key, repeatCount: repeatCount)
        }
        if let key = canonicalKey(keyRaw) {
            return KeyCombo(modifiers: modifiers, key: key, repeatCount: repeatCount)
        }
        if let base = shifted[keyRaw] {
            if !modifiers.contains(.shift) { modifiers.append(.shift) }
            return KeyCombo(modifiers: modifiers, key: base, repeatCount: repeatCount)
        }
        return nil
    }
}
