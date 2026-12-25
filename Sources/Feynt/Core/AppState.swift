import AppKit
import Foundation
import MLX
import SwiftUI

/// Single root object wired into every view. A shared instance exists so the app delegate
/// can unload the model on quit without threading references through the scene graph.
@MainActor
final class AppState: ObservableObject {
    static let shared = AppState()

    let settings: AppSettings
    let engine: EngineController
    let downloader: ModelDownloader
    let chat: ChatStore
    let api: APIServer
    let mcp: MCPServers
    let updates: UpdateChecker

    private init() {
        // MLX keeps freed buffers for reuse, and with no cap that cache grows with every
        // long prompt: a 36k-token log left the process at 93 GB, 89 of it cache, while
        // the live arrays never passed 5.4. Capped at a gigabyte the same run peaked at
        // 6.3 GB, and neither decode nor prefill moved - 72-73 tok/s and ~1070 tok/s
        // reading on the 4B, 243-258 tok/s on the MoE either way. Set before any model
        // loads, so it covers the headless diagnostics too.
        MLX.Memory.cacheLimit = 1 << 30
        let settings = AppSettings()
        // DFlash 2 drives generation; the MLXEngine handed to it is the fallback for the
        // requests its greedy loop does not serve, and it shares the same loaded weights.
        // Every resident model gets its own pair, so nothing is shared across models.
        // The low-memory mode swaps in the SSD-streaming engine for the models it supports.
        let engine = EngineController(
            makeEngine: { spec in
                if spec.lowMemory, let budget = settings.lowMemoryMode.budgetBytes {
                    return StreamingMoEEngine(budgetBytes: budget)
                }
                if spec.engine == .neutrino {
                    return NeutrinoEngine(contextLength: spec.contextLimit ?? 32_768)
                }
                // A declared adapter that is not on disk still gets a path, so loading fails
                // with its name instead of the base model answering under the adapter's.
                let adapter = spec.adapter.map {
                    ModelResolver.installedLocation(for: $0) ?? ModelResolver.candidates(for: $0)[0]
                }
                return DFlashEngine(
                    fallback: MLXEngine(), drafterKind: spec.drafterKind, adapterDirectory: adapter)
            }, settings: settings)
        let mcp = MCPServers()
        let api = APIServer(engine: engine, settings: settings, mcp: mcp)
        self.mcp = mcp
        self.settings = settings
        self.engine = engine
        self.api = api
        self.downloader = ModelDownloader()
        self.chat = ChatStore(engine: engine, settings: settings, mcp: mcp)
        self.updates = UpdateChecker(settings: settings)
        // Listening from launch, not from the first load: a client should be able to wake a
        // configured model by asking for a completion, the same way it wakes one after the
        // idle timeout has unloaded it.
        // A headless run is a diagnostic, not a server: it must not take the port from
        // the app the user is actually using, and it must not advertise itself in the log
        // as a listener. `--generate` and `--download` exit on their own.
        let headless = CommandLine.arguments.contains { $0 == "--generate" || $0 == "--download" }
        if !headless {
            // A diagnostic run exits in seconds and must not ask GitHub anything.
            updates.start()
            // The lifecycle hook is what starts the listener on the first load, so a
            // headless run must not be wired to it either - setting the flag alone left
            // `--generate` announcing itself as a listener on someone else's port.
            engine.lifecycle = api
            if settings.wizardCompleted {
                api.start()
            }
        }
    }

    /// The model plus its drafter, when it has one, in the order the wizard downloads them.
    func missingArtifacts(for spec: ModelSpec) -> [ModelSpec] {
        spec.artifacts.filter { !ModelResolver.isPresent($0) }
    }

    /// Switching stops the current model first, downloads what is missing, then loads the
    /// other one. Lives here because two surfaces offer it - the chat header and the model
    /// window - and a second copy would be a second set of rules about what "switch" means.
    func switchModel(to spec: ModelSpec) {
        let missing = missingArtifacts(for: spec)
        guard !missing.isEmpty else {
            Task { await engine.switchTo(spec) }
            return
        }
        // Selected before the download so the UI shows the chosen model while it arrives;
        // the controller sets it again when the weights are in.
        settings.selectedModelID = spec.id
        downloader.download(missing) { success in
            guard success else { return }
            Task { await self.engine.switchTo(spec) }
        }
    }

    /// Deletes a model and its drafter, then fetches them again.
    ///
    /// For weights that arrived broken - a download killed mid-flight before the files were
    /// written atomically, a shard corrupted on disk. Everything else in the app treats an
    /// existing directory as an installed model, on purpose; this is the one place that
    /// says otherwise, so it asks first: the pair is sixteen gigabytes and the way back is
    /// another download.
    func redownload(_ spec: ModelSpec) {
        let alert = NSAlert()
        alert.messageText = "Re-download \(spec.title)?"
        alert.informativeText =
            "The weights and the drafter are deleted and fetched again — about "
            + "\(Paths.formatBytes(spec.totalApproximateBytes))."
        alert.addButton(withTitle: "Re-download")
        alert.addButton(withTitle: "Cancel")
        guard alert.runModal() == .alertFirstButtonReturn else { return }

        Task {
            await removeFromDisk(spec, reason: "re-downloading")
            switchModel(to: spec)
        }
    }

    /// Deletes a model - its weights, drafter and adapter - and keeps it out of memory.
    ///
    /// The model stays in the catalog, so the same window can download it again. Asks
    /// first for the same reason `redownload` does: tens of gigabytes, and the way back is
    /// a download. Returns whether anything was deleted.
    func delete(_ spec: ModelSpec) async -> Bool {
        let alert = NSAlert()
        alert.messageText = "Delete \(spec.title)?"
        alert.informativeText =
            "Its files are removed from disk — about \(Paths.formatBytes(spec.totalApproximateBytes)). "
            + "It can be downloaded again from this window."
        alert.addButton(withTitle: "Delete")
        alert.addButton(withTitle: "Cancel")
        alert.buttons.first?.hasDestructiveAction = true
        guard alert.runModal() == .alertFirstButtonReturn else { return false }
        await removeFromDisk(spec, reason: "deleted")
        return true
    }

    /// Deletes a folder in the models directory that no catalog entry claims - a model the
    /// catalog has since dropped. Nothing else in the app can reach it: it is not listed,
    /// not loadable, and would otherwise sit on disk until someone opens Finder.
    func deleteUnclaimed(_ folder: URL) -> Bool {
        let alert = NSAlert()
        alert.messageText = "Delete \(folder.lastPathComponent)?"
        alert.informativeText =
            "Feynt no longer offers this model. The folder is removed from disk — "
            + "\(Paths.formatBytes(Paths.directorySize(folder)))."
        alert.addButton(withTitle: "Delete")
        alert.addButton(withTitle: "Cancel")
        alert.buttons.first?.hasDestructiveAction = true
        guard alert.runModal() == .alertFirstButtonReturn else { return false }
        do {
            try FileManager.default.removeItem(at: folder)
        } catch {
            AppLog.write("could not delete \(folder.path): \(error.localizedDescription)")
            return false
        }
        ModelResolver.forgetLocations(at: folder)
        AppLog.write("deleted unclaimed model folder \(folder.lastPathComponent)")
        return true
    }

    /// Unloads a model and removes every artifact of it from wherever it was found, and
    /// from the app's own models directory, then forgets where it was downloaded to.
    private func removeFromDisk(_ spec: ModelSpec, reason: String) async {
        await engine.unload(spec)
        for artifact in spec.artifacts {
            if let location = ModelResolver.installedLocation(for: artifact) {
                try? FileManager.default.removeItem(at: location)
            }
            let inRoot = Paths.modelsRoot.appending(
                path: artifact.directoryName, directoryHint: .isDirectory)
            try? FileManager.default.removeItem(at: inRoot)
            ModelResolver.forgetLocation(for: artifact.repo)
            AppLog.write("\(reason) \(artifact.repo): removed local copy")
        }
    }

    func finishWizard(with spec: ModelSpec) {
        settings.selectedModelID = spec.id
        settings.wizardCompleted = true
        // Launch raised the app to a regular one so the wizard could take focus; drop back
        // so the Dock icon does not outlive the setup it existed for.
        if !WindowActivation.isWindowOpen { NSApp.setActivationPolicy(.accessory) }
    }
}
