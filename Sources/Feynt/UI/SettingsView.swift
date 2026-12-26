import SwiftUI

struct SettingsView: View {
    @ObservedObject var settings: AppSettings
    @ObservedObject var engine: EngineController
    @ObservedObject var api: APIServer
    @ObservedObject var mcp: MCPServers
    @State private var installStatus: String?
    @State private var browsingCatalog = false

    var body: some View {
        Form {
            Section("Server") {
                TextField("Port", value: $settings.port, format: .number.grouping(.never))
                    .onSubmit { api.restartIfRunning() }
                Text(api.isRunning ? "Running" : "Stopped")
                    .foregroundStyle(api.isRunning ? .green : .secondary)
                // All three protocols share this one listener and need no setup of their
                // own, which is why nothing said they existed: the MCP address lived only
                // in the README.
                endpoint("OpenAI API", api.baseURL)
                endpoint("MCP", root + "/mcp")
                endpoint("A2A agent card", root + "/.well-known/agent-card.json")
                HStack {
                    Text("Connect agents").foregroundStyle(.secondary)
                    Spacer()
                    ForEach(AgentCLI.allCases) { agent in
                        Button(agent.title) {
                            installStatus = "Adding to \(agent.title)…"
                            Task { installStatus = await agent.install(url: root + "/mcp").message }
                        }
                        .help(agent.command(url: root + "/mcp"))
                    }
                }
                if let installStatus {
                    Text(installStatus).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                }
                if let error = api.lastError {
                    Text(error).font(.caption).foregroundStyle(.red)
                }
                Text("Listens on 127.0.0.1 only. A request to any of these loads the selected model "
                    + "if it is not in memory.")
                    .font(.caption).foregroundStyle(.secondary)
            }

            Section("Generating") {
                Toggle("Reasoning by default", isOn: $settings.thinkingByDefault)
                Stepper(
                    "Reply length: \(settings.maxTokens) tokens",
                    value: $settings.maxTokens, in: 256 ... 32768, step: 256)
            }

            Section("Computer use") {
                Toggle("Let agents use this Mac", isOn: $settings.computerUse)
                Text("The feynt command and agents connected over MCP get a computer tool: Feynt reads "
                    + "the screen and clicks and types on the loaded model. It asks for Accessibility the "
                    + "first time, and asks you on screen before a risky step. Two Esc presses stop it.")
                    .font(.caption).foregroundStyle(.secondary)
            }

            Section("MCP servers") {
                if let error = mcp.configError {
                    Text(error).font(.caption).foregroundStyle(.red).textSelection(.enabled)
                } else if mcp.statuses.isEmpty {
                    Text("No servers yet. List them in mcp.json, in Claude Desktop's format.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                ForEach(mcp.statuses) { server in
                    LabeledContent {
                        HStack(spacing: 8) {
                            Text(server.state.label)
                                .foregroundStyle(isFailure(server.state) ? .red : .secondary)
                                .lineLimit(3)
                                .textSelection(.enabled)
                            if case .needsSignIn = server.state {
                                Button("Sign in") { Task { await mcp.signIn(server.name) } }
                            } else if server.signedIn {
                                Button("Sign out") { mcp.signOut(server.name) }
                            }
                        }
                    } label: {
                        HStack(spacing: 6) {
                            Text(server.name)
                            Text(server.kind).font(.caption).foregroundStyle(.secondary)
                            if server.trusted {
                                Text("trusted").font(.caption).foregroundStyle(.orange)
                            }
                        }
                    }
                }
                HStack {
                    Button("Browse catalog") { browsingCatalog = true }
                    Button("Edit config") { mcp.openConfig() }
                    Button("Reload") { mcp.reload() }
                }
                .sheet(isPresented: $browsingCatalog) { MCPCatalogView(servers: mcp) }
                Text("The chat offers every server's tools. Agents served over MCP and A2A get "
                    + "only servers marked \"trusted\": true, and those calls run without asking.")
                    .font(.caption).foregroundStyle(.secondary)
            }

            Section("Memory") {
                Picker("Unload the model when idle", selection: $settings.idleTimeout) {
                    ForEach(AppSettings.idleChoices, id: \.self) { value in
                        Text(AppSettings.idleLabel(value)).tag(value)
                    }
                }
                Text("Unloading releases the weights and clears the MLX cache.")
                    .font(.caption).foregroundStyle(.secondary)
                Toggle("Keep recent prompts on disk", isOn: $settings.keepPromptsOnDisk)
                Text("A conversation continues at once after a restart or an unload. Takes up to 10 GB, "
                    + "only you can read it, and prompts unused for a week are removed. Turning this off removes them all.")
                    .font(.caption).foregroundStyle(.secondary)
                if let model = ModelCatalog.lowMemoryModel {
                    Picker("Low-memory mode", selection: $settings.lowMemoryMode) {
                        ForEach(LowMemoryMode.allCases) { mode in
                            Text(mode.label).tag(mode)
                        }
                    }
                    Text("Keeps \(model.title) within 4 or 8 GB by reading its experts "
                        + "from the SSD: 30-50 tok/s instead of 200+, text only, prompts up to 8k tokens.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }

            Section("About") {
                let info = Bundle.main.infoDictionary
                LabeledContent("Feynt", value: info?["CFBundleShortVersionString"] as? String ?? "development build")
                ForEach(ModelCatalog.all.filter { $0.license != nil }) { spec in
                    if let license = spec.license {
                        LabeledContent(spec.title) {
                            HStack {
                                Text(license.attribution)
                                Link("Licence", destination: license.url)
                            }
                        }
                    }
                }
            }

            Section("Diagnostics") {
                LabeledContent("Status", value: engine.statusText)
                LabeledContent("Speculative decoding", value: engine.speculative ? "on" : "off")
                LabeledContent("Log", value: Paths.logFile.path)
                Button("Open log") { openLog() }
            }
        }
        .formStyle(.grouped)
        .padding(4)
    }

    var root: String { api.origin }

    private func endpoint(_ title: String, _ url: String) -> some View {
        HStack {
            LabeledContent(title, value: url).textSelection(.enabled)
            Button("Copy") { Pasteboard.copy(url) }
        }
    }

    private func isFailure(_ state: MCPServers.State) -> Bool {
        if case .failed = state { return true }
        return false
    }

    private func openLog() {
        Paths.ensureDirectory(Paths.logDirectory)
        NSWorkspace.shared.open(Paths.logFile)
    }
}
