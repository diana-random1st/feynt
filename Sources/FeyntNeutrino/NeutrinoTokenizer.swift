import Foundation

/// The control tokens a Neutrino-2 conversation is framed with.
enum NeutrinoToken {
    static let user: Int32 = 200_000
    static let model: Int32 = 200_001
    static let system: Int32 = 200_002
    static let tool: Int32 = 200_003
    static let text: Int32 = 200_004
    static let endSampling: Int32 = 200_006
    static let thinking: Int32 = 200_008
    static let endMessage: Int32 = 200_010
    static let firstControl: Int32 = 200_000
    static let vocabulary = 200_058
    static let stops: Set<Int32> = [endSampling, 200_011]
}

/// Neutrino-2's byte-level BPE.
///
/// Read from the checkpoint's `tokenizer.json`. Token ids are in merge order, so the pair to
/// join next is the one whose joined token has the lowest id, and the file's 424,413 merges
/// need not be loaded at all.
public final class NeutrinoTokenizer: @unchecked Sendable {
    private var ids: [[UInt8]: Int32] = [:]
    private var pieces: [[UInt8]]
    private var control: [String: Int32] = [:]
    private let splitter: NSRegularExpression
    let xmlContent: Int32
    let toolCallContent: Int32

    struct Malformed: LocalizedError {
        let detail: String
        var errorDescription: String? { "Neutrino-2's tokenizer.json is not usable: \(detail)" }
    }

    public init(file: URL) throws {
        guard let root = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any],
            let model = root["model"] as? [String: Any], let vocabulary = model["vocab"] as? [String: Int],
            let added = root["added_tokens"] as? [[String: Any]],
            let split = ((root["pre_tokenizer"] as? [String: Any])?["pretokenizers"] as? [[String: Any]])?.first,
            let pattern = (split["pattern"] as? [String: Any])?["Regex"] as? String
        else { throw Malformed(detail: "a section is missing") }

        splitter = try NSRegularExpression(pattern: pattern)
        pieces = Array(repeating: [], count: NeutrinoToken.vocabulary)
        ids.reserveCapacity(vocabulary.count)
        let bytes = Self.byteAlphabet()
        for (piece, id) in vocabulary {
            var raw: [UInt8] = []
            raw.reserveCapacity(piece.utf8.count)
            for scalar in piece.unicodeScalars {
                guard let byte = bytes[scalar] else { throw Malformed(detail: "token \(id) is not byte-level") }
                raw.append(byte)
            }
            guard id < pieces.count else { throw Malformed(detail: "token \(id) is out of range") }
            pieces[id] = raw
            ids[raw] = Int32(id)
        }
        for token in added {
            if let id = token["id"] as? Int, let content = token["content"] as? String { control[content] = Int32(id) }
        }
        guard let xml = control["<|content_xml|>"], let call = control["<|content_invoke_tool_json|>"],
            control["<|message_model|>"] == NeutrinoToken.model, control["<|content_text|>"] == NeutrinoToken.text,
            control["<|content_thinking|>"] == NeutrinoToken.thinking,
            control["<|end_message|>"] == NeutrinoToken.endMessage
        else { throw Malformed(detail: "the control tokens differ") }
        xmlContent = xml
        toolCallContent = call
    }

    /// GPT-2's printable stand-ins for the 256 bytes.
    private static func byteAlphabet() -> [Unicode.Scalar: UInt8] {
        var map: [Unicode.Scalar: UInt8] = [:]
        var next: UInt32 = 256
        for byte in UInt32(0) ..< 256 {
            let printable = (33...126).contains(byte) || (161...172).contains(byte) || (174...255).contains(byte)
            map[Unicode.Scalar(printable ? byte : next)!] = UInt8(byte)
            if !printable { next += 1 }
        }
        return map
    }

    /// The bytes of a token; empty for a control token.
    func bytes(of token: Int32) -> [UInt8] {
        pieces.indices.contains(Int(token)) ? pieces[Int(token)] : []
    }

    /// Tokens of plain text. A control token spelled out in the text stays text: a file that
    /// contains `<|end_message|>` must not be able to end the message that quotes it.
    func encode(_ text: String) -> [Int32] {
        guard !text.isEmpty else { return [] }
        let source = text as NSString
        var out: [Int32] = []
        out.reserveCapacity(source.length / 3)
        splitter.enumerateMatches(in: text, range: NSRange(location: 0, length: source.length)) { match, _, _ in
            guard let range = match?.range else { return }
            append(Array(source.substring(with: range).utf8), to: &out)
        }
        return out
    }

    private func append(_ word: [UInt8], to out: inout [Int32]) {
        if let id = ids[word] {
            out.append(id)
            return
        }
        // Boundaries of the current parts; joining two removes the one between them.
        var starts = Array(0 ... word.count)
        func joined(_ part: Int) -> Int32 {
            part + 2 < starts.count ? ids[Array(word[starts[part] ..< starts[part + 2]])] ?? .max : .max
        }
        var ranks = (0 ..< word.count).map(joined)
        while let best = ranks.indices.min(by: { ranks[$0] < ranks[$1] }), ranks[best] != .max {
            starts.remove(at: best + 1)
            ranks.remove(at: best + 1)
            ranks[best] = joined(best)
            if best > 0 { ranks[best - 1] = joined(best - 1) }
        }
        for part in 0 ..< starts.count - 1 {
            if let id = ids[Array(word[starts[part] ..< starts[part + 1]])] { out.append(id) }
        }
    }
}

/// Turns token bytes into text without ever emitting half a character.
struct UTF8Stream {
    private var pending: [UInt8] = []

    mutating func consume(_ bytes: [UInt8]) -> String {
        pending += bytes
        // A character is at most four bytes, so only the last three can be incomplete.
        var cut = pending.count
        for back in 1 ... 3 where back <= pending.count {
            let byte = pending[pending.count - back]
            if byte & 0xC0 == 0x80 { continue }
            let length = byte >= 0xF0 ? 4 : byte >= 0xE0 ? 3 : byte >= 0xC0 ? 2 : 1
            if length > back { cut = pending.count - back }
            break
        }
        let text = String(decoding: pending[..<cut], as: UTF8.self)
        pending.removeFirst(cut)
        return text
    }

    mutating func finish() -> String {
        defer { pending = [] }
        return String(decoding: pending, as: UTF8.self)
    }
}
