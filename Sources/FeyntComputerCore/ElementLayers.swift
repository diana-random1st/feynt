import CoreGraphics
import Foundation

/// A surface drawn on top of a window: a menu, a popover, a sheet or a dialog. Controls in a layer
/// are what clicks and keys reach while it is open, so they are tagged, listed first and kept when
/// the element list is cut short.
public enum ElementLayer: String, Sendable, Equatable {
    case menu, popover, sheet, dialog
}

/// Recognizes layers and gathers the text of a sheet or dialog. Pure; perception calls it while it
/// walks the accessibility tree.
public enum ElementLayers {

    /// The layer an element with this role and subrole opens, or nil when it is an ordinary
    /// container. Web dialogs come as a group with an ARIA dialog subrole.
    public static func layer(role: String, subrole: String?) -> ElementLayer? {
        switch role {
        case "AXMenu": return .menu
        case "AXPopover": return .popover
        case "AXSheet": return .sheet
        case "AXDialog", "AXSystemDialog": return .dialog
        default: break
        }
        switch subrole {
        case "AXDialog", "AXSystemDialog", "AXApplicationDialog", "AXApplicationAlertDialog": return .dialog
        default: return nil
        }
    }

    /// The layer of an element met while walking the tree. A dialog *window* counts only while it is the
    /// focused window (an alert, which is always key): an unfocused one, such as a Settings or progress
    /// panel beside the window being used, is not on top of it and gets no keys, so it must not be listed
    /// first or tagged as on top.
    public static func layer(role: String, subrole: String?, isFocusedWindow: Bool) -> ElementLayer? {
        let layer = layer(role: role, subrole: subrole)
        if layer == .dialog, role == "AXWindow", !isFocusedWindow { return nil }
        return layer
    }

    /// Longest dialog text attached to an element (enough for "Delete 3 items? This cannot be undone.").
    public static let dialogTextLimit = 200

    /// The text of a sheet or dialog: its title, then its texts in reading order, whitespace collapsed,
    /// repeats dropped, capped at `limit` characters. Nil when there is no text. The caller never passes
    /// text from under a password field (perception doesn't walk into one).
    public static func dialogText(title: String?, texts: [String], limit: Int = dialogTextLimit) -> String? {
        var parts: [String] = []
        var seen = Set<String>()
        var length = 0
        for raw in [title ?? ""] + texts {
            let text = collapse(raw)
            guard !text.isEmpty, seen.insert(text.lowercased()).inserted else { continue }
            parts.append(text)
            length += text.count + 1
            if length > limit { break }
        }
        guard !parts.isEmpty else { return nil }
        var joined = parts.joined(separator: " ")
        if joined.count > limit { joined = String(joined.prefix(limit - 1)) + "…" }
        return joined
    }

    private static func collapse(_ text: String) -> String {
        text.split(whereSeparator: { $0.isWhitespace || $0.isNewline }).joined(separator: " ")
    }
}

/// Picks which elements fit the observation's element cap, in priority order: layer elements first
/// (a sheet's buttons must not be cut for a long page behind it), then everything else; within each,
/// the focused element, then controls, then structure (rows, headings), then a limited number of texts.
public enum ElementSelection {

    public enum Tier: Int, Sendable { case interactive, structure, text }

    /// One candidate, already in the order it would be listed.
    public struct Entry: Sendable {
        public var layered: Bool
        public var focused: Bool
        public var tier: Tier
        /// Same label and rounded frame: a duplicate, listed once.
        public var label: String
        public var frame: CGRect

        public init(layered: Bool, focused: Bool, tier: Tier, label: String, frame: CGRect) {
            self.layered = layered
            self.focused = focused
            self.tier = tier
            self.label = label
            self.frame = frame
        }
    }

    public struct Result: Equatable, Sendable {
        /// Indices into the entries, in their original order.
        public var chosen: [Int]
        /// Something was left out for lack of room.
        public var truncated: Bool
    }

    private struct DedupeKey: Hashable {
        let label: String
        let x: Int, y: Int, width: Int, height: Int
    }

    /// - Parameters:
    ///   - budget: Room left in the list.
    ///   - layerBudget: Of that room, how much layer elements may take before the rest gets a turn.
    ///     Layer elements past it still compete with the rest for what is left.
    ///   - maxTexts: Most static texts, focused ones aside.
    public static func choose(_ entries: [Entry], budget: Int, layerBudget: Int, maxTexts: Int) -> Result {
        var chosen = [Bool](repeating: false, count: entries.count)
        var dedupe = Set<DedupeKey>()
        var texts = 0
        var used = 0
        var truncated = false
        let passes: [(Entry) -> Bool] = [
            { $0.focused },
            { $0.tier == .interactive },
            { $0.tier == .structure },
            { $0.tier == .text },
        ]

        /// Runs the passes over the entries `eligible` accepts until `limit` are chosen. Returns false
        /// when it stopped for lack of room (or of text slots) with entries left.
        func fill(limit: Int, eligible: (Entry) -> Bool) -> Bool {
            for pass in passes {
                for index in entries.indices where !chosen[index] && eligible(entries[index]) && pass(entries[index]) {
                    let entry = entries[index]
                    guard used < limit else { return false }
                    if entry.tier == .text, !entry.focused, texts >= maxTexts { return false }
                    let key = DedupeKey(label: entry.label.lowercased(),
                                        x: Int(entry.frame.minX.rounded()), y: Int(entry.frame.minY.rounded()),
                                        width: Int(entry.frame.width.rounded()), height: Int(entry.frame.height.rounded()))
                    guard dedupe.insert(key).inserted else { continue }
                    chosen[index] = true
                    used += 1
                    if entry.tier == .text { texts += 1 }
                }
            }
            return true
        }

        let budget = max(0, budget)
        // Layer elements first, up to their share; whatever didn't fit competes with the rest.
        _ = fill(limit: min(budget, max(0, layerBudget)), eligible: \.layered)
        if !fill(limit: budget, eligible: { _ in true }) { truncated = true }
        return Result(chosen: entries.indices.filter { chosen[$0] }, truncated: truncated)
    }
}
