import SwiftUI

/// The sheet behind "Browse catalog": search the MCP Registry, add a vendor's server.
struct MCPCatalogView: View {
    @ObservedObject var servers: MCPServers
    @StateObject private var search = MCPCatalogSearch()
    @State private var query = ""
    @State private var addError: String?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                TextField("Search the MCP Registry, e.g. notion, linear, stripe", text: $query)
                    .textFieldStyle(.roundedBorder)
                    .onChange(of: query) { _, value in search.queryChanged(value) }
                if search.searching { ProgressView().controlSize(.small) }
            }
            Text("Only servers run on the vendor's own domain are listed. Servers you add are not trusted.")
                .font(.caption).foregroundStyle(.secondary)
            if let error = search.error ?? addError {
                Text(error).font(.caption).foregroundStyle(.red).textSelection(.enabled)
            }
            List(search.results) { entry in
                HStack(alignment: .top, spacing: 10) {
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 6) {
                            Text(entry.title).fontWeight(.medium)
                            Text(entry.domain).font(.caption).foregroundStyle(.secondary)
                        }
                        if !entry.description.isEmpty {
                            Text(entry.description).font(.caption).foregroundStyle(.secondary).lineLimit(2)
                        }
                        if !entry.requiredHeaders.isEmpty {
                            Text("Needs \(entry.requiredHeaders.joined(separator: ", ")) in mcp.json after adding")
                                .font(.caption).foregroundStyle(.orange)
                        }
                    }
                    Spacer()
                    if servers.hasServer(url: entry.serverURL) {
                        Text("Added").foregroundStyle(.secondary)
                    } else {
                        Button("Add") { add(entry) }
                    }
                }
                .padding(.vertical, 2)
            }
            .overlay {
                if search.results.isEmpty && !search.searching {
                    Text(query.count < MCPCatalog.minimumQuery ? "Type at least three characters." : "No vendor servers found.")
                        .foregroundStyle(.secondary)
                }
            }
            HStack {
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.defaultAction)
            }
        }
        .padding()
        .frame(width: 560, height: 480)
    }

    private func add(_ entry: MCPCatalogEntry) {
        do {
            try servers.add(entry)
            addError = nil
        } catch {
            addError = error.localizedDescription
        }
    }
}
