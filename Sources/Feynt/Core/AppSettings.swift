import Foundation
import SwiftUI

/// User-visible preferences, persisted in `UserDefaults`.
@MainActor
final class AppSettings: ObservableObject {
    /// Sentinel for "never" — the idle timer is disabled.
    static let idleNever = 0
    static let idleChoices = [60, 300, 900, 1800, 3600, idleNever]

    private let defaults: UserDefaults

    @Published var port: Int { didSet { defaults.set(port, forKey: "port") } }
    @Published var idleTimeout: Int { didSet { defaults.set(idleTimeout, forKey: "idleTimeout") } }
    @Published var thinkingByDefault: Bool {
        didSet { defaults.set(thinkingByDefault, forKey: "thinkingByDefault") }
    }
    @Published var maxTokens: Int { didSet { defaults.set(maxTokens, forKey: "maxTokens") } }
    @Published var selectedModelID: String {
        didSet { defaults.set(selectedModelID, forKey: "selectedModelID") }
    }
    @Published var wizardCompleted: Bool {
        didSet { defaults.set(wizardCompleted, forKey: "wizardCompleted") }
    }
    /// Low-memory mode for the models that support it (``ModelSpec/lowMemory``): the
    /// process stays within this budget by reading experts from the SSD. Off by default,
    /// since the ordinary mode with speculation is several times faster.
    @Published var lowMemoryMode: LowMemoryMode {
        didSet { defaults.set(lowMemoryMode.rawValue, forKey: "lowMemoryMode") }
    }
    /// On by default: an app that never says it is out of date stays out of date.
    @Published var checkForUpdates: Bool {
        didSet { defaults.set(checkForUpdates, forKey: "checkForUpdates") }
    }

    /// Off by default: with it on, agents that reach Feynt can drive the screen, with the
    /// user confirming each risky step on screen.
    @Published var computerUse: Bool {
        didSet { defaults.set(computerUse, forKey: "computerUse") }
    }

    /// On by default: without it every conversation is read from its first token after a
    /// restart or an idle unload. Turning it off removes what is on disk.
    @Published var keepPromptsOnDisk: Bool {
        didSet {
            defaults.set(keepPromptsOnDisk, forKey: Self.keepPromptsKey)
            if !keepPromptsOnDisk { SnapshotStore.eraseAll() }
        }
    }
    private static let keepPromptsKey = "keepPromptsOnDisk"
    /// For the engine, which asks off the main actor.
    nonisolated static var keepsPromptsOnDisk: Bool {
        (UserDefaults.standard.object(forKey: "keepPromptsOnDisk") as? Bool) ?? true
    }

    init(defaults: UserDefaults = .standard, memory: Int64 = Paths.physicalMemoryBytes()) {
        self.defaults = defaults
        computerUse = defaults.bool(forKey: "computerUse")
        port = (defaults.object(forKey: "port") as? Int) ?? 19234
        keepPromptsOnDisk = (defaults.object(forKey: Self.keepPromptsKey) as? Bool) ?? true
        idleTimeout = (defaults.object(forKey: "idleTimeout") as? Int) ?? 300
        thinkingByDefault = defaults.bool(forKey: "thinkingByDefault")
        maxTokens = (defaults.object(forKey: "maxTokens") as? Int) ?? 4096
        // A model the catalog dropped falls back to the default here, not only in
        // `selectedModel`: the model window marks the active row by this id.
        // Before the wizard has run, the model that fits this Mac takes its place.
        let isSetUp = defaults.bool(forKey: "wizardCompleted")
        let fallback = isSetUp ? ModelCatalog.defaultModel : ModelCatalog.recommended(memory: memory)
        selectedModelID = defaults.string(forKey: "selectedModelID")
            .flatMap(ModelCatalog.model(id:))?.id ?? fallback.id
        wizardCompleted = isSetUp
        checkForUpdates = (defaults.object(forKey: "checkForUpdates") as? Bool) ?? true
        // `--low-memory 4|8` on a headless run sets the mode for that run only: assigned in
        // init, so `didSet` does not persist it over the app's own choice.
        let override = CommandLine.arguments.firstIndex(of: "--low-memory")
            .flatMap { CommandLine.arguments.count > $0 + 1 ? CommandLine.arguments[$0 + 1] : nil }
            .flatMap { LowMemoryMode(rawValue: "gb" + $0) }
        lowMemoryMode = override ?? defaults.string(forKey: "lowMemoryMode").flatMap(LowMemoryMode.init) ?? .off
    }

    var selectedModel: ModelSpec {
        ModelCatalog.model(id: selectedModelID) ?? ModelCatalog.defaultModel
    }

    static func idleLabel(_ seconds: Int) -> String {
        switch seconds {
        case idleNever: return "never"
        case ..<3600: return "\(seconds / 60) min"
        default: return "\(seconds / 3600) h"
        }
    }
}

/// The memory budget of the low-memory mode, or off.
enum LowMemoryMode: String, CaseIterable, Identifiable {
    case off, gb4, gb8

    var id: String { rawValue }

    var budgetBytes: Int? {
        switch self {
        case .off: return nil
        // Decimal gigabytes, the stricter reading of "4 GB".
        case .gb4: return 4_000_000_000
        case .gb8: return 8_000_000_000
        }
    }

    var label: String {
        switch self {
        case .off: return "off"
        case .gb4: return "4 GB"
        case .gb8: return "8 GB"
        }
    }
}
