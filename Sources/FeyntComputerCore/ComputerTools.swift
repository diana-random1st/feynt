import Foundation

/// The computer-use commands as OpenAI tools, for models tuned to call tools (Qwen4 on Feynt's own
/// server). Left to write plain command lines, such a model kept wrapping them in its tool-call markup.
///
/// A tool call is not executed on its own: it becomes the command line the text grammar would have had
/// (`click #12 double`), and that line goes through `ActionParser`, the risk gate and the executor like
/// any other. A call with bad arguments becomes a line the parser rejects, so the model hears about it
/// the same way it hears about a bad command.
public enum ComputerTools {
    /// The result of every call. The commands of a reply run in order after it streams; what they did
    /// (and which one failed) is in the next `<screen>`.
    static let resultNote = "Queued. Commands run in order; the next <screen> shows what happened."

    /// The command line for one call, or a line the parser reports as invalid.
    public static func commandLine(name: String, arguments: String) -> String {
        let args = parseArguments(arguments)
        let tool = name.lowercased()
        switch tool {
        case "click":
            var parts = ["click", target(args["target"])]
            switch int(args["clicks"]) ?? 1 {
            case 2: parts.append("double")
            case let n where n >= 3: parts.append("triple")
            default: break
            }
            if let button = string(args["button"])?.lowercased(), button == "right" || button == "middle" {
                parts.append(button)
            }
            let mods = strings(args["modifiers"]).map { $0.lowercased() }
            if !mods.isEmpty { parts.append(mods.joined(separator: "+")) }
            return joined(parts)
        case "move":
            return joined(["move", target(args["target"])])
        case "drag":
            return joined(["drag", target(args["from"]), target(args["to"])])
        case "scroll":
            let direction = string(args["direction"])?.lowercased() ?? "down"
            return joined(["scroll", target(args["target"]), direction, String(int(args["amount"]) ?? 5)])
        case "type":
            return "type " + quoted(string(args["text"]) ?? "")
        case "set":
            return joined(["set", target(args["target"]), quoted(string(args["text"]) ?? "")])
        case "key":
            return joined(["key", strings(args["keys"]).joined(separator: " ")])
        case "open":
            return "open " + quoted(string(args["app_or_url"]) ?? string(args["name"]) ?? "")
        case "wait":
            return "wait " + String(int(args["milliseconds"]) ?? 500)
        case "look":
            return bool(args["screenshot"]) ? "look screenshot" : "look"
        case "say":
            return "say " + quoted(string(args["text"]) ?? "")
        case "confirm":
            return "confirm " + quoted(string(args["question"]) ?? "Continue?")
        case "circle", "arrow", "box", "highlight":
            var parts = [tool, target(args["target"])]
            if let label = string(args["label"]), !label.isEmpty { parts.append(quoted(label)) }
            if let color = string(args["color"]), !color.isEmpty { parts.append(color) }
            return joined(parts)
        case "note":
            var parts = ["note", quoted(string(args["text"]) ?? "")]
            if args["target"] != nil { parts.append(target(args["target"])) }
            return joined(parts)
        case "clear", "done":
            return tool
        default:
            // The parser answers "unknown command", which tells the model what went wrong.
            return name.isEmpty ? "unknown" : name.replacingOccurrences(of: "\n", with: " ")
        }
    }

    // MARK: Arguments

    private static func parseArguments(_ json: String) -> [String: Any] {
        guard let data = json.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return [:] }
        return object
    }

    /// `#12` or `640,400`. A bare number is an element id. Empty when missing, so the parser names
    /// the missing target.
    static func target(_ value: Any?) -> String {
        if let number = value as? NSNumber, number !== kCFBooleanTrue, number !== kCFBooleanFalse {
            return "#\(number.intValue)"
        }
        guard var text = (value as? String)?.trimmingCharacters(in: .whitespaces), !text.isEmpty else { return "" }
        if text.allSatisfy(\.isNumber) { return "#" + text }
        text = text.replacingOccurrences(of: " ", with: "")
        return text
    }

    private static func string(_ value: Any?) -> String? {
        if let text = value as? String { return text }
        if let number = value as? NSNumber { return number.stringValue }
        return nil
    }

    /// A list of strings, or one string (`"cmd+s enter"`).
    private static func strings(_ value: Any?) -> [String] {
        if let list = value as? [Any] { return list.compactMap { string($0) }.filter { !$0.isEmpty } }
        if let text = string(value), !text.isEmpty { return [text] }
        return []
    }

    private static func int(_ value: Any?) -> Int? {
        if let number = value as? NSNumber { return number.intValue }
        if let text = value as? String { return Int(text.trimmingCharacters(in: .whitespaces)) }
        return nil
    }

    private static func bool(_ value: Any?) -> Bool {
        if let flag = value as? Bool { return flag }
        if let text = value as? String { return text.lowercased() == "true" }
        return false
    }

    private static func joined(_ parts: [String]) -> String {
        parts.filter { !$0.isEmpty }.joined(separator: " ")
    }

    /// A double-quoted string with the escapes the tokenizer reads back (`\\`, `\"`, `\n`, `\t`, `\r`).
    static func quoted(_ text: String) -> String {
        var out = "\""
        for ch in text {
            switch ch {
            case "\\": out += "\\\\"
            case "\"": out += "\\\""
            case "\n", "\r\n": out += "\\n"
            case "\t": out += "\\t"
            case "\r": out += "\\r"
            default: out.append(ch)
            }
        }
        return out + "\""
    }

    // MARK: Definitions

    private static let targetSchema: [String: Any] = [
        "type": "string",
        "description": "#12 for element 12 of the latest <screen> list (preferred), or x,y in canvas pixels",
    ]

    private static func tool(_ name: String, _ description: String, _ properties: [String: Any] = [:],
                             required: [String] = []) -> [String: Any] {
        ["type": "function",
         "function": ["name": name, "description": description,
                      "parameters": ["type": "object", "properties": properties, "required": required]]]
    }

    /// The tools sent with every request.
    static let definitions: [[String: Any]] = [
        tool("click", "Click a target.", [
            "target": targetSchema,
            "clicks": ["type": "integer", "description": "2 for a double click, 3 for a triple click"],
            "button": ["type": "string", "enum": ["left", "right", "middle"]],
            "modifiers": ["type": "array", "items": ["type": "string", "enum": ["cmd", "shift", "option", "control"]]],
        ], required: ["target"]),
        tool("move", "Hover the mouse over a target.", ["target": targetSchema], required: ["target"]),
        tool("drag", "Drag from one target to another.", ["from": targetSchema, "to": targetSchema],
             required: ["from", "to"]),
        tool("scroll", "Scroll at a target, or wherever the mouse is.", [
            "target": targetSchema,
            "direction": ["type": "string", "enum": ["up", "down", "left", "right"]],
            "amount": ["type": "integer", "description": "lines, default 5"],
        ], required: ["direction"]),
        tool("type", "Type text into the focused element. \\n presses Return; in chat apps Return sends.",
             ["text": ["type": "string"]], required: ["text"]),
        tool("set", "Replace the contents of a text field.", ["target": targetSchema, "text": ["type": "string"]],
             required: ["target", "text"]),
        tool("key", "Press keys or shortcuts left to right, e.g. \"cmd+shift+t enter\" or \"tab*3\".",
             ["keys": ["type": "string"]], required: ["keys"]),
        tool("open", "Launch or switch to an app by name, or load a URL in the current browser tab.",
             ["app_or_url": ["type": "string"]], required: ["app_or_url"]),
        tool("wait", "Wait; rarely needed.", ["milliseconds": ["type": "integer"]], required: ["milliseconds"]),
        tool("look", "End this batch and get a fresh <screen>. Calls after it are not run.",
             ["screenshot": ["type": "boolean", "description": "also attach a screenshot"]]),
        tool("say", "Show a short message to the user.", ["text": ["type": "string"]], required: ["text"]),
        tool("circle", "Draw a circle around a target to show the user something.", [
            "target": targetSchema, "label": ["type": "string"], "color": ["type": "string"],
        ], required: ["target"]),
        tool("arrow", "Point an arrow at a target.", [
            "target": targetSchema, "label": ["type": "string"], "color": ["type": "string"],
        ], required: ["target"]),
        tool("box", "Draw a box around a target.", [
            "target": targetSchema, "label": ["type": "string"], "color": ["type": "string"],
        ], required: ["target"]),
        tool("highlight", "Highlight a target.", [
            "target": targetSchema, "label": ["type": "string"], "color": ["type": "string"],
        ], required: ["target"]),
        tool("note", "Show a note, optionally next to a target.", ["text": ["type": "string"], "target": targetSchema],
             required: ["text"]),
        tool("clear", "Remove your drawings."),
        tool("confirm", "Pause until the user approves. Call it right before the risky command.",
             ["question": ["type": "string", "description": "exactly what will happen"]], required: ["question"]),
        tool("done", "The task is finished."),
    ]
}
