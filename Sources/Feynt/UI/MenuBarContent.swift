import AppKit
import SwiftUI

enum Pasteboard {
    static func copy(_ text: String) {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .string)
    }
}

/// Menu-bar menu: state, speed, model control, log, idle timeout, quit.
struct MenuBarContent: View {
    @ObservedObject var engine: EngineController
    @ObservedObject var settings: AppSettings
    @ObservedObject var api: APIServer
    @ObservedObject var updates: UpdateChecker
    @Environment(\.openWindow) private var openWindow
    @EnvironmentObject private var state: AppState

    var body: some View {
        if let update = updates.available {
            Button("Update available: Feynt \(update.version)…") { updates.openReleasePage() }
            Divider()
        }

        Text("\(settings.selectedModel.title) — \(engine.statusText)")

        if settings.selectedModel.lowMemory, settings.lowMemoryMode != .off {
            Text("Mode: low memory, \(settings.lowMemoryMode.label)")
        } else {
            Text(engine.speculative ? "Mode: speculative decoding" : "Mode: plain decoding")
        }

        if engine.loadedModels.count > 1 {
            Text("In memory: " + engine.loadedModels.map(\.title).joined(separator: ", "))
        }

        if engine.stats.tokensPerSecond > 0 {
            Text(String(format: "Speed: %.1f tok/s", engine.stats.tokensPerSecond))
            Text(String(format: "Accepted per round: %.2f", engine.stats.acceptedPerStep))
        }

        Divider()

        Text(api.isRunning ? "Port \(api.servicePort)" : "Port \(api.servicePort) — server stopped")

        Button("Copy URL") { Pasteboard.copy(api.baseURL) }

        let installed = ModelCatalog.all.filter { ModelResolver.isPresent($0) }
        let missing = ModelCatalog.all.filter { !ModelResolver.isPresent($0) }
        let downloading = state.downloader.isDownloading

        Menu("Copy model path") {
            ForEach(installed) { spec in
                if let path = ModelResolver.installedLocation(for: spec)?.path {
                    Button(spec.title) { Pasteboard.copy(path) }
                }
            }
        }
        .disabled(installed.isEmpty)

        Divider()

        if downloading {
            Text("Downloading — \(state.downloader.detail)")
        }

        // The menu bar is where the model gets picked: it is the surface that is always
        // there. Load lists only what is on disk and Download only what is not, so each
        // item says exactly what the click will cost - a switch, or gigabytes. A model
        // picked under Load stays in memory when another is picked, so switching back is
        // instant; Unload lists what is resident. Download stops at the download; the
        // model is loaded when it is picked under Load. Re-download does not belong here;
        // it lives in the model window next to the path and size it acts on.
        Menu("Load model") {
            ForEach(installed) { spec in
                let active =
                    settings.selectedModelID == spec.id
                    && (engine.state == .ready || engine.state.isBusy)
                let resident = engine.loadedModels.contains { $0.id == spec.id }
                Button {
                    state.switchModel(to: spec)
                } label: {
                    if active {
                        Label(spec.title, systemImage: "checkmark")
                    } else if resident {
                        Text("\(spec.title) — in memory")
                    } else {
                        Text(spec.title)
                    }
                }
                .disabled(active || engine.state.isBusy || downloading)
            }
        }
        .disabled(installed.isEmpty)

        if !missing.isEmpty {
            Menu("Download model") {
                ForEach(missing) { spec in
                    let artifacts = state.missingArtifacts(for: spec)
                    let bytes = artifacts.reduce(Int64(0)) { $0 + $1.approximateBytes }
                    Button("\(spec.title) — \(Paths.formatBytes(bytes))") {
                        state.downloader.download(artifacts) { _ in }
                    }
                    .disabled(downloading)
                }
            }
        }

        if !engine.loadedModels.isEmpty {
            Menu("Unload model") {
                ForEach(engine.loadedModels) { spec in
                    Button(spec.title) {
                        Task { await engine.unload(spec) }
                    }
                    .disabled(engine.state == .generating && settings.selectedModelID == spec.id)
                }
            }
        }

        Button("Open chat") {
            openWindow(id: MainWindowID.value)
            // Already open: onAppear will not fire again, so bring it forward here.
            WindowActivation.opened()
        }

        Button("Open log") {
            Paths.ensureDirectory(Paths.logDirectory)
            NSWorkspace.shared.open(Paths.logFile)
        }

        Menu("Unload when idle") {
            ForEach(AppSettings.idleChoices, id: \.self) { value in
                Button {
                    settings.idleTimeout = value
                } label: {
                    if settings.idleTimeout == value {
                        Label(AppSettings.idleLabel(value), systemImage: "checkmark")
                    } else {
                        Text(AppSettings.idleLabel(value))
                    }
                }
            }
        }

        if ModelCatalog.lowMemoryModel != nil {
            Menu("Low-memory mode") {
                ForEach(LowMemoryMode.allCases) { mode in
                    Button {
                        settings.lowMemoryMode = mode
                    } label: {
                        if settings.lowMemoryMode == mode {
                            Label(mode.label, systemImage: "checkmark")
                        } else {
                            Text(mode.label)
                        }
                    }
                }
            }
            .disabled(engine.state.isBusy)
        }

        Divider()

        Button("Check for Updates…") {
            Task { await updates.check(userInitiated: true) }
        }
        Toggle("Check for updates automatically", isOn: $settings.checkForUpdates)

        Divider()

        Button("Quit") {
            NSApp.terminate(nil)
        }
        .keyboardShortcut("q")
    }
}

enum MainWindowID {
    static let value = "feynt.main"
}
