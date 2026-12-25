import SwiftUI

struct ModelView: View {
    @EnvironmentObject private var state: AppState
    @ObservedObject var engine: EngineController
    @ObservedObject var settings: AppSettings
    @ObservedObject var downloader: ModelDownloader

    @State private var sizes: [String: Int64] = [:]
    @State private var unclaimed: [URL] = []

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                Text("Active model").font(.headline)
                ForEach(ModelCatalog.all) { spec in
                    row(for: spec)
                }

                // Only a model that has a drafter gets the section: for the others it would
                // be a row saying there is nothing here, with a button that re-downloads
                // the model itself.
                if settings.selectedModel.drafter != nil {
                    Divider()
                    Text("Drafter").font(.headline)
                    drafterRow
                }

                if !unclaimed.isEmpty {
                    Divider()
                    Text("No longer offered").font(.headline)
                    ForEach(unclaimed, id: \.self) { folder in
                        unclaimedRow(folder)
                    }
                }

                if downloader.isDownloading {
                    ProgressView(value: downloader.fraction) {
                        Text(downloader.detail).lineLimit(1)
                    }
                }
            }
            .padding(20)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .task { await measure() }
    }

    private func row(for spec: ModelSpec) -> some View {
        let active = settings.selectedModelID == spec.id
        let location = ModelResolver.installedLocation(for: spec)
        return VStack(alignment: .leading, spacing: 6) {
            HStack {
                Image(systemName: active ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(active ? .green : .secondary)
                Text(spec.title).font(.body).bold()
                Text(spec.subtitle).foregroundStyle(.secondary)
                FitLabel(spec: spec)
                Spacer()
                Button(active ? "Active" : "Switch") { switchTo(spec) }
                    .disabled(active || engine.state.isBusy || downloader.isDownloading)
                if !active, engine.loadedModels.contains(where: { $0.id == spec.id }) {
                    Text("in memory").font(.caption).foregroundStyle(.green)
                }
                // The window that lists what is on disk is the place to say "this copy is
                // wrong, fetch it again" - it was reachable only from the menu bar and the
                // chat, which is not where anyone looks for it.
                if location != nil {
                    Button("Re-download") { state.redownload(spec) }
                        .disabled(engine.state.isBusy || downloader.isDownloading)
                    Button("Delete") {
                        Task { if await state.delete(spec) { await measure() } }
                    }
                    .disabled(engine.state.isBusy || downloader.isDownloading)
                }
            }
            Text(location?.path ?? "not downloaded")
                .font(.system(.caption, design: .monospaced))
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
            if let license = spec.license {
                HStack(spacing: 6) {
                    Text(license.attribution)
                    Link(license.name, destination: license.url)
                }
                .font(.caption)
            }
            if let size = sizes[spec.id], size > 0 {
                Text("On disk: \(Paths.formatBytes(size))").font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 8).stroke(Color.secondary.opacity(0.25)))
    }

    /// The drafter belongs to whichever model is selected, so this row follows the
    /// selection rather than naming a single shared accelerator. A model that runs plain
    /// (LFM2.5, where speculation measured net-negative) says so instead of showing an
    /// empty accelerator that looks broken.
    /// A folder a dropped model left behind: its name, size and the one thing to do with it.
    private func unclaimedRow(_ folder: URL) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(folder.lastPathComponent).font(.body).bold()
                Spacer()
                Button("Delete") {
                    if state.deleteUnclaimed(folder) { Task { await measure() } }
                }
                .disabled(downloader.isDownloading)
            }
            if let size = sizes[folder.path], size > 0 {
                Text("On disk: \(Paths.formatBytes(size))").font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 8).stroke(Color.secondary.opacity(0.25)))
    }

    @ViewBuilder private var drafterRow: some View {
        let spec = settings.selectedModel
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(spec.drafter?.title ?? "No drafter for \(spec.title)")
                Spacer()
                if spec.drafter == nil {
                    Text("not needed").foregroundStyle(.secondary)
                } else {
                    Text(engine.speculative ? "in use" : "inactive")
                        .foregroundStyle(engine.speculative ? .green : .secondary)
                }
                // The drafter travels with its model, so re-fetching one re-fetches both.
                Button("Re-download") { state.redownload(spec) }
                    .disabled(engine.state.isBusy || downloader.isDownloading)
            }
            Text(spec.drafter.flatMap { ModelResolver.installedLocation(for: $0)?.path }
                ?? (spec.drafter == nil
                    ? "a ~1B-active step is too cheap to amortise a drafter"
                    : "not downloaded"))
                .font(.system(.caption, design: .monospaced))
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
            if engine.stats.acceptedPerStep > 0 {
                Text(String(format: "Accepted tokens per round: %.2f", engine.stats.acceptedPerStep))
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 8).stroke(Color.secondary.opacity(0.25)))
    }

    private func switchTo(_ spec: ModelSpec) {
        state.switchModel(to: spec)
    }

    private func measure() async {
        var result: [String: Int64] = [:]
        for spec in ModelCatalog.all {
            if let url = ModelResolver.installedLocation(for: spec) {
                result[spec.id] = Paths.directorySize(url)
            }
        }
        let folders = ModelResolver.unclaimedFolders()
        for folder in folders {
            result[folder.path] = Paths.directorySize(folder)
        }
        unclaimed = folders
        sizes = result
    }
}

/// Whether a model is the one for this Mac, or more than it can hold.
struct FitLabel: View {
    let spec: ModelSpec
    private let memory = Paths.physicalMemoryBytes()

    var body: some View {
        if spec.id == ModelCatalog.recommended(memory: memory).id {
            Text("Recommended").font(.caption).bold().foregroundStyle(.green)
        } else if let warning = ModelCatalog.fit(spec, memory: memory).warning {
            Text(warning).font(.caption).foregroundStyle(.orange)
        }
    }
}
