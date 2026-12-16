import Foundation

// @s5d:component comp.agent-cli

/// Watches a streamed channel (reasoning or visible text) for an exact suffix cycle: the same
/// unit repeated back-to-back until the reply budget runs out.
///
/// Thresholds match Oh My Pi's exact suffix-cycle guard, checked offline against all 201
/// Qwen4 benchmark requests: short single-line stutters (up to 60 scalars) need four repeats
/// covering at least 180 scalars; longer cycles and any cycle crossing a line break need at
/// least three repeats covering 1024 scalars; punctuation-only cycles need 1024 scalars too,
/// while runs of digits and whitespace alone (indentation, padding, zero-filled literals)
/// never trigger.
public struct LoopDetector: Sendable {
    public struct Hit: Sendable, Equatable {
        public let unitLength: Int
        public let count: Int
        /// Scalar offset in the fed stream where the periodic run began; text before it is
        /// the model's last real progress.
        public let startOffset: Int

        public var reason: String {
            "repeated an exact \(unitLength)-character cycle \(count)× back-to-back"
        }
    }

    static let tailWindow = 8192
    static let maxUnit = 2048
    static let checkStride = 128
    static let shortMaxUnit = 60
    static let shortMinRepeated = 180
    static let longMinRepeated = 1024
    static let punctuationMinRepeated = 1024

    private var tail: [Unicode.Scalar] = []
    private var sinceLastScan = 0
    public private(set) var fed = 0

    public init() {}

    /// Feeds one streamed delta and returns a hit the first time an exact suffix cycle forms.
    public mutating func push(_ delta: String) -> Hit? {
        let scalars = Array(delta.unicodeScalars)
        guard !scalars.isEmpty else { return nil }
        fed += scalars.count
        tail.append(contentsOf: scalars)
        if tail.count > Self.tailWindow {
            tail.removeFirst(tail.count - Self.tailWindow)
        }
        sinceLastScan += scalars.count
        if sinceLastScan >= Self.checkStride || scalars.count >= Self.checkStride {
            sinceLastScan = 0
            if let match = Self.detectSuffixCycle(in: tail) {
                return Hit(
                    unitLength: match.unitLength, count: match.count,
                    startOffset: max(0, fed - match.runLength))
            }
        }
        return nil
    }

    /// Runs one final check when a channel ends between stride boundaries.
    public func flush() -> Hit? {
        guard let match = Self.detectSuffixCycle(in: tail) else { return nil }
        return Hit(
            unitLength: match.unitLength, count: match.count,
            startOffset: max(0, fed - match.runLength))
    }

    /// The leading `count` Unicode scalars of `text`, without splitting multi-scalar characters.
    public static func prefix(of text: String, scalars count: Int) -> String {
        guard count > 0 else { return "" }
        let view = text.unicodeScalars
        guard count < view.count else { return text }
        let end = view.index(view.startIndex, offsetBy: count)
        return String(view[..<end])
    }

    private static func detectSuffixCycle(
        in text: [Unicode.Scalar]
    ) -> (unitLength: Int, count: Int, runLength: Int)? {
        let n = text.count
        guard n >= shortMinRepeated else { return nil }
        let upperUnit = min(maxUnit, n / 3)
        guard upperUnit >= 2 else { return nil }

        // Every valid match has `z[len] >= 120`, so the last 32 scalars must recur `len`
        // scalars earlier for some `len` in `2 ... upperUnit`.
        let needleLength = 32
        let needleStart = n - needleLength
        let searchStart = max(0, needleStart - upperUnit)
        let searchEnd = needleStart - 2
        var sawTailAgain = false
        if searchStart <= searchEnd {
            check: for pos in searchStart ... searchEnd {
                for offset in 0 ..< needleLength where text[pos + offset] != text[needleStart + offset] {
                    continue check
                }
                sawTailAgain = true
                break
            }
        }
        guard sawTailAgain else { return nil }

        // Reversed Z-array over the suffix: `z[i]` is how many scalars at the end match the
        // text shifted left by `i`, giving every candidate period in linear time.
        let last = n - 1
        var z = [Int](repeating: 0, count: upperUnit + 1)
        var left = 0
        var right = 0
        for i in 1 ... upperUnit {
            var zi = i <= right ? min(right - i + 1, z[i - left]) : 0
            while i + zi < n, text[last - zi] == text[last - i - zi] {
                zi += 1
            }
            z[i] = zi
            if zi > 0, i + zi - 1 > right {
                left = i
                right = i + zi - 1
            }
        }

        for len in 2 ... upperUnit {
            let count = 1 + (z[len] / len)
            let minCount = len <= shortMaxUnit ? 4 : 3
            guard count >= minCount else { continue }
            let unit = text[(n - len) ..< n]
            if hasLetterOrEmoji(unit) {
                let hasNewline = unit.contains { $0.value == 0x0A || $0.value == 0x0D }
                let minScalars = (len <= shortMaxUnit && !hasNewline) ? shortMinRepeated : longMinRepeated
                if len * count >= minScalars {
                    return (len, count, len + z[len])
                }
                continue
            }
            if isDigitsOrWhitespaceOnly(unit) { continue }
            if len * count >= punctuationMinRepeated {
                return (len, count, len + z[len])
            }
        }
        return nil
    }

    private static func hasLetterOrEmoji(_ slice: ArraySlice<Unicode.Scalar>) -> Bool {
        slice.contains { scalar in
            switch scalar.properties.generalCategory {
            case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
                return true
            default:
                return scalar.properties.isEmojiPresentation
                    || (scalar.properties.isEmoji && scalar.properties.generalCategory == .otherSymbol)
            }
        }
    }

    private static func isDigitsOrWhitespaceOnly(_ slice: ArraySlice<Unicode.Scalar>) -> Bool {
        slice.allSatisfy { scalar in
            if scalar.properties.isWhitespace { return true }
            switch scalar.properties.generalCategory {
            case .decimalNumber, .letterNumber, .otherNumber:
                return true
            default:
                return false
            }
        }
    }
}
