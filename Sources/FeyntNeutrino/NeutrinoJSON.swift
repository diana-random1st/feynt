import Foundation

/// JSON that keeps key order and the spelling of numbers. The prompt has to be the text the
/// model was trained on, byte for byte, and a Swift dictionary loses both.
indirect enum NeutrinoJSON: Equatable {
    case object([Member])
    case array([NeutrinoJSON])
    case string(String)
    /// A number, `true`, `false` or `null` as it was written.
    case literal(String)

    struct Member: Equatable {
        var key: String
        var value: NeutrinoJSON
    }

    init?(parsing text: String) {
        var parser = Parser(bytes: Array(text.utf8))
        guard let value = parser.value(depth: 0) else { return nil }
        parser.skipSpace()
        guard parser.index == parser.bytes.count else { return nil }
        self = value
    }

    subscript(key: String) -> NeutrinoJSON? {
        guard case .object(let members) = self else { return nil }
        return members.last { $0.key == key }?.value
    }

    var stringValue: String? {
        if case .string(let text) = self { return text }
        return nil
    }

    /// Compact text as Python's `json.dumps(ensure_ascii=False, separators=(",", ":"))`.
    func text(sortedKeys: Bool = false) -> String {
        var out = ""
        write(to: &out, sortedKeys: sortedKeys)
        return out
    }

    private func write(to out: inout String, sortedKeys: Bool) {
        switch self {
        case .literal(let raw): out += raw
        case .string(let text): Self.write(string: text, to: &out)
        case .array(let items):
            out += "["
            for (index, item) in items.enumerated() {
                if index > 0 { out += "," }
                item.write(to: &out, sortedKeys: sortedKeys)
            }
            out += "]"
        case .object(let members):
            out += "{"
            for (index, member) in (sortedKeys ? Self.sorted(members) : members).enumerated() {
                if index > 0 { out += "," }
                Self.write(string: member.key, to: &out)
                out += ":"
                member.value.write(to: &out, sortedKeys: sortedKeys)
            }
            out += "}"
        }
    }

    /// By code point, as Python compares strings.
    static func sorted(_ members: [Member]) -> [Member] {
        members.sorted { $0.key.utf8.lexicographicallyPrecedes($1.key.utf8) }
    }

    private static func write(string: String, to out: inout String) {
        out += "\""
        for scalar in string.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{08}": out += "\\b"
            case "\u{0C}": out += "\\f"
            case _ where scalar.value < 0x20: out += String(format: "\\u%04x", scalar.value)
            default: out.unicodeScalars.append(scalar)
            }
        }
        out += "\""
    }

    private struct Parser {
        let bytes: [UInt8]
        var index = 0

        mutating func skipSpace() {
            while index < bytes.count, [0x20, 0x0A, 0x0D, 0x09].contains(bytes[index]) { index += 1 }
        }

        private mutating func take(_ byte: Character) -> Bool {
            skipSpace()
            guard index < bytes.count, bytes[index] == byte.asciiValue else { return false }
            index += 1
            return true
        }

        mutating func value(depth: Int) -> NeutrinoJSON? {
            guard depth < 128 else { return nil }
            skipSpace()
            guard index < bytes.count else { return nil }
            switch bytes[index] {
            case UInt8(ascii: "{"):
                index += 1
                var members: [Member] = []
                if take("}") { return .object(members) }
                repeat {
                    skipSpace()
                    guard let key = string(), take(":"), let item = value(depth: depth + 1) else { return nil }
                    members.append(Member(key: key, value: item))
                } while take(",")
                return take("}") ? .object(members) : nil
            case UInt8(ascii: "["):
                index += 1
                var items: [NeutrinoJSON] = []
                if take("]") { return .array(items) }
                repeat {
                    guard let item = value(depth: depth + 1) else { return nil }
                    items.append(item)
                } while take(",")
                return take("]") ? .array(items) : nil
            case UInt8(ascii: "\""):
                return string().map(NeutrinoJSON.string)
            default:
                let start = index
                while index < bytes.count, Self.isLiteral(bytes[index]) { index += 1 }
                let raw = String(decoding: bytes[start ..< index], as: UTF8.self)
                guard ["true", "false", "null"].contains(raw) || Double(raw) != nil else { return nil }
                return .literal(raw)
            }
        }

        private static func isLiteral(_ byte: UInt8) -> Bool {
            switch byte {
            case UInt8(ascii: "a")...UInt8(ascii: "z"), UInt8(ascii: "0")...UInt8(ascii: "9"),
                UInt8(ascii: "+"), UInt8(ascii: "-"), UInt8(ascii: "."), UInt8(ascii: "E"):
                return true
            default: return false
            }
        }

        private mutating func string() -> String? {
            guard index < bytes.count, bytes[index] == UInt8(ascii: "\"") else { return nil }
            let start = index
            index += 1
            var quoted: [UInt8] = [UInt8(ascii: "\"")]
            var escaped = false
            while index < bytes.count, bytes[index] != UInt8(ascii: "\"") {
                let byte = bytes[index]
                index += 1
                if byte < 0x20 {
                    // The model writes a bare line break inside a string now and then.
                    quoted += Array(String(format: "\\u%04x", byte).utf8)
                    escaped = true
                    continue
                }
                quoted.append(byte)
                if byte == UInt8(ascii: "\\"), index < bytes.count {
                    quoted.append(bytes[index])
                    index += 1
                    escaped = true
                }
            }
            guard index < bytes.count else { return nil }
            index += 1
            quoted.append(UInt8(ascii: "\""))
            guard escaped else { return String(decoding: bytes[(start + 1) ..< (index - 1)], as: UTF8.self) }
            return try? JSONSerialization.jsonObject(with: Data(quoted), options: .fragmentsAllowed) as? String
        }
    }
}
