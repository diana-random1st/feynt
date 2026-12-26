import Foundation

/// A short line diff: what a command did to a file the model knows.
enum ShortDiff {
    static let limit = 40
    static func text(_ old: String, _ new: String) -> String {
        let a = old.components(separatedBy: "\n"), b = new.components(separatedBy: "\n")
        guard a.count < 5000, b.count < 5000 else { return "(large file, diff not shown)" }
        let change = b.difference(from: a)
        var gone: Set<Int> = [], came: Set<Int> = []
        for step in change {
            switch step {
            case .remove(let offset, _, _): gone.insert(offset)
            case .insert(let offset, _, _): came.insert(offset)
            }
        }
        // Walk both files together; keep two unchanged lines around each change.
        var rows: [(mark: String, line: String)] = []
        var i = 0, j = 0
        while i < a.count || j < b.count {
            if i < a.count, gone.contains(i) { rows.append(("-", a[i])); i += 1 }
            else if j < b.count, came.contains(j) { rows.append(("+", b[j])); j += 1 }
            else if i < a.count, j < b.count { rows.append((" ", a[i])); i += 1; j += 1 }
            else { break }
        }
        var keep: Set<Int> = []
        for (index, row) in rows.enumerated() where row.mark != " " { keep.formUnion(max(0, index - 2) ... min(rows.count - 1, index + 2)) }
        var out: [String] = []
        var last = -1
        for index in keep.sorted() {
            if last >= 0, index != last + 1 { out.append("...") }
            out.append(rows[index].mark + rows[index].line)
            last = index
        }
        if out.count > limit { out = Array(out.prefix(limit)) + ["(\(out.count - limit) more changed lines)"] }
        return out.joined(separator: "\n")
    }
}
