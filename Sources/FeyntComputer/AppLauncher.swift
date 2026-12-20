import AppKit
import FeyntComputerCore

/// Why `AppLauncher.open` failed. Descriptions are short enough to feed back to the model.
enum AppLauncherError: LocalizedError {
    case emptyTarget
    case notFound(String, suggestions: [String])
    case launchFailed(String, reason: String?)
    case openFailed(String, reason: String?)

    var errorDescription: String? {
        switch self {
        case .emptyTarget:
            return "open needs an app name or a URL"
        case let .notFound(query, suggestions):
            guard !suggestions.isEmpty else { return "no app or website matches \"\(query)\"" }
            return "no app matches \"\(query)\"; did you mean " + suggestions.map { "\"\($0)\"" }.joined(separator: ", ") + "?"
        case let .launchFailed(name, reason):
            return "couldn't open \(name)" + (reason.map { ": \($0)" } ?? "")
        case let .openFailed(url, reason):
            return "couldn't open \(url)" + (reason.map { ": \($0)" } ?? "")
        }
    }
}

/// Opens URLs and launches or activates apps by name, bundle id or path, then waits until the
/// target is frontmost so the next command goes to it.
///
/// Resolution order:
/// 1. Explicit URLs (`https://…`, `mailto:…`, any `scheme:` without spaces, `host:port`) and
///    existing absolute/`~` paths.
/// 2. Exact app name (case/diacritic-insensitive): running apps first, then installed apps. This
///    runs before domain detection so apps named like domains ("zoom.us") still open.
/// 3. A bundle id (`com.apple.Safari`).
/// 4. A bare domain or domain/path (`apple.com`, `github.com/x`) → `https://…`.
/// 5. Fuzzy app name: the name or a word of it starts with the query, else a substring match;
///    within each group running apps win, then the shortest name.
///
/// Apps, web pages (http/https), mail drafts (mailto), plain folders and apps in the standard
/// Applications folders open directly. Any other file (a script, document or package) or URL
/// scheme can run code or connect somewhere, so `open` asks first, naming the exact path or URL.
@MainActor
final class AppLauncher {
    /// Schemes that open without asking: web pages and a new mail draft.
    private static let trustedSchemes: Set<String> = ["http", "https", "mailto"]
    private static let maxPromptTargetLength = 200
    private static let indexLifetime: TimeInterval = 60
    private static let frontmostTimeout: TimeInterval = 3
    private static let frontmostPoll: Duration = .milliseconds(25)
    /// Common names that don't share a substring with the real app name.
    private static let aliases: [String: String] = [
        "system preferences": "System Settings",
        "preferences": "System Settings",
        "settings": "System Settings",
        "vscode": "Visual Studio Code",
        "vs code": "Visual Studio Code",
        "chrome": "Google Chrome",
        "word": "Microsoft Word",
        "excel": "Microsoft Excel",
        "powerpoint": "Microsoft PowerPoint",
        "outlook": "Microsoft Outlook",
        "teams": "Microsoft Teams",
        "itunes": "Music",
        "activity manager": "Activity Monitor",
        "task manager": "Activity Monitor",
        "file explorer": "Finder",
        "explorer": "Finder",
    ]

    private struct InstalledApp: Sendable {
        let url: URL
        /// Name shown to the user (localized display name).
        let name: String
        /// Normalized file name and display name.
        let keys: [String]
    }

    private struct RunningApp {
        let app: NSRunningApplication
        let name: String
        let key: String
    }

    /// What `open` did.
    struct OpenResult {
        /// Short feedback such as "opened Safari".
        var message: String
        /// The app that should be in front now but wasn't yet when `open` stopped waiting (a
        /// slow cold launch); nil when it is in front. Keys sent now would go to another app.
        var notFrontmost: (pid: pid_t, name: String)?
        /// The app that opened (whether or not it is in front yet).
        var pid: pid_t?
    }

    /// The frontmost browser, when it has a window a web page can load in.
    struct FrontBrowser {
        var name: String
        var pid: pid_t
        var bundleURL: URL?
    }

    private enum LaunchTarget {
        case running(NSRunningApplication, name: String)
        case installed(URL, name: String)
    }

    private var installedApps: [InstalledApp] = []
    private var installedAppsBuiltAt: TimeInterval?
    private var indexTask: Task<[InstalledApp], Never>?

    /// Nonisolated so it can serve as a default argument; it touches no main-actor state.
    nonisolated init() {}

    /// Builds the installed-app index in the background so the first `open` doesn't wait for it.
    func prewarm() {
        Task { [weak self] in _ = await self?.installedAppIndex() }
    }

    /// Opens `target` (URL, path, app name or bundle id). Returns a short result such as
    /// "opened Safari", and the app when it didn't come to the front in time. Before opening a file or URL that needs approval (see the type comment),
    /// awaits `approve` with a question naming it; `approve` throws to cancel the open.
    /// Throws `AppLauncherError` (with name suggestions), `CancellationError`, or what `approve` throws.
    func open(_ target: String, approve: (String) async throws -> Void) async throws -> OpenResult {
        let query = target.trimmingCharacters(in: .whitespacesAndNewlines.union(CharacterSet(charactersIn: "\"'`“”‘’")))
        guard !query.isEmpty else { throw AppLauncherError.emptyTarget }

        if let url = Self.explicitURL(from: query) {
            if let prompt = Self.approvalPrompt(for: url) { try await approve(prompt) }
            return try await openURL(url)
        }

        let key = Self.normalize(query)
        let aliasKey = Self.aliases[key].map(Self.normalize)
        let running = runningApps()
        if let match = Self.exactRunning(key, in: running) ?? aliasKey.flatMap({ Self.exactRunning($0, in: running) }) {
            return try await launch(.running(match.app, name: match.name))
        }

        let installed = await installedAppIndex()
        try Task.checkCancellation()
        if let match = Self.exactInstalled(key, in: installed) ?? aliasKey.flatMap({ Self.exactInstalled($0, in: installed) }) {
            return try await launch(.installed(match.url, name: match.name))
        }

        if Self.looksLikeBundleID(query) {
            if let app = NSRunningApplication.runningApplications(withBundleIdentifier: query).first(where: { !$0.isTerminated }) {
                return try await launch(.running(app, name: app.localizedName ?? query))
            }
            if let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: query) {
                return try await launch(.installed(url, name: url.deletingPathExtension().lastPathComponent))
            }
        }

        if let url = Self.bareDomainURL(from: query) { return try await openURL(url) }

        if let match = Self.fuzzyMatch(key, running: running, installed: installed) {
            return try await launch(match)
        }
        throw AppLauncherError.notFound(query, suggestions: Self.suggestions(for: key, running: running, installed: installed))
    }

    // MARK: - Launching

    private func launch(_ target: LaunchTarget) async throws -> OpenResult {
        let pid: pid_t
        let name: String
        let wasRunning: Bool
        switch target {
        case let .running(app, appName):
            name = appName
            wasRunning = true
            if let url = app.bundleURL {
                // Re-opening a running app activates it and, like a Dock click, reopens a window if it has none.
                pid = try await openApplication(at: url, name: name)
            } else {
                pid = app.processIdentifier // activated below
            }
        case let .installed(url, appName):
            name = appName
            wasRunning = false
            pid = try await openApplication(at: url, name: name)
        }

        if let app = NSRunningApplication(processIdentifier: pid) {
            if app.isHidden { app.unhide() }
            if !app.isActive {
                NSApplication.shared.yieldActivation(to: app)
                app.activate()
            }
        }
        let isFrontmost = try await waitUntilFrontmost(pid: pid)
        let verb = wasRunning ? "switched to" : "opened"
        guard isFrontmost else {
            return OpenResult(message: "\(verb) \(name), but it is not in front yet", notFrontmost: (pid, name), pid: pid)
        }
        return OpenResult(message: "\(verb) \(name)", notFrontmost: nil, pid: pid)
    }

    /// Opens a web page in a new tab of `browser` (rather than the default browser), for when the
    /// current tab's address bar couldn't be used.
    func openWebPage(_ url: URL, in browser: FrontBrowser) async throws -> OpenResult {
        try await openURL(url, withApplicationAt: browser.bundleURL)
    }

    /// Opens `url` with its default app, or with the app at `appURL`.
    private func openURL(_ url: URL, withApplicationAt appURL: URL? = nil) async throws -> OpenResult {
        let display = url.isFileURL ? url.path : url.absoluteString
        let shortDisplay = display.truncatedForDisplay(80)
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.activates = true
        let pid: pid_t = try await withCheckedThrowingContinuation { continuation in
            let completion: @Sendable (NSRunningApplication?, Error?) -> Void = { app, error in
                if let app {
                    continuation.resume(returning: app.processIdentifier)
                } else {
                    continuation.resume(throwing: AppLauncherError.openFailed(shortDisplay, reason: error?.localizedDescription))
                }
            }
            if let appURL {
                NSWorkspace.shared.open([url], withApplicationAt: appURL, configuration: configuration, completionHandler: completion)
            } else {
                NSWorkspace.shared.open(url, configuration: configuration, completionHandler: completion)
            }
        }
        let appName = NSRunningApplication(processIdentifier: pid)?.localizedName
        let message = "opened \(shortDisplay)" + (appName.map { " in \($0)" } ?? "")
        guard try await waitUntilFrontmost(pid: pid) else {
            return OpenResult(message: message + ", but it is not in front yet",
                              notFrontmost: (pid, appName ?? "the app that opened it"), pid: pid)
        }
        return OpenResult(message: message, notFrontmost: nil, pid: pid)
    }

    private func openApplication(at url: URL, name: String) async throws -> pid_t {
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.activates = true
        return try await withCheckedThrowingContinuation { continuation in
            NSWorkspace.shared.openApplication(at: url, configuration: configuration) { app, error in
                if let app {
                    continuation.resume(returning: app.processIdentifier)
                } else {
                    continuation.resume(throwing: AppLauncherError.launchFailed(name, reason: error?.localizedDescription))
                }
            }
        }
    }

    /// Polls until `pid` owns the frontmost app; false after the timeout. Throws on cancellation.
    private func waitUntilFrontmost(pid: pid_t) async throws -> Bool {
        let deadline = ProcessInfo.processInfo.systemUptime + Self.frontmostTimeout
        while true {
            if NSWorkspace.shared.frontmostApplication?.processIdentifier == pid { return true }
            if ProcessInfo.processInfo.systemUptime >= deadline { return false }
            try await Task.sleep(for: Self.frontmostPoll)
        }
    }

    // MARK: - App index

    private func runningApps() -> [RunningApp] {
        let ownPID = ProcessInfo.processInfo.processIdentifier
        return NSWorkspace.shared.runningApplications.compactMap { app in
            guard app.activationPolicy == .regular, !app.isTerminated, app.processIdentifier != ownPID,
                  let name = app.localizedName ?? app.bundleURL?.deletingPathExtension().lastPathComponent
            else { return nil }
            return RunningApp(app: app, name: name, key: Self.normalize(name))
        }
    }

    /// Installed apps, rescanned at most every 60 s. The scan runs off the main thread and
    /// concurrent callers share one scan.
    private func installedAppIndex() async -> [InstalledApp] {
        if let builtAt = installedAppsBuiltAt,
           ProcessInfo.processInfo.systemUptime - builtAt < Self.indexLifetime {
            return installedApps
        }
        if let indexTask { return await indexTask.value }
        let task = Task.detached(priority: .userInitiated) { AppLauncher.scanInstalledApps() }
        indexTask = task
        let apps = await task.value
        installedApps = apps
        installedAppsBuiltAt = ProcessInfo.processInfo.systemUptime
        indexTask = nil
        return apps
    }

    private nonisolated static func scanInstalledApps() -> [InstalledApp] {
        let fileManager = FileManager.default
        // (folder, also look one level into plain subfolders such as "/Applications/Microsoft Office")
        let roots: [(URL, Bool)] = [
            (URL(fileURLWithPath: "/Applications", isDirectory: true), true),
            (URL(fileURLWithPath: "/Applications/Utilities", isDirectory: true), false),
            (URL(fileURLWithPath: "/System/Applications", isDirectory: true), false),
            (URL(fileURLWithPath: "/System/Applications/Utilities", isDirectory: true), false),
            (fileManager.homeDirectoryForCurrentUser.appendingPathComponent("Applications", isDirectory: true), true),
            (URL(fileURLWithPath: "/System/Library/CoreServices", isDirectory: true), false),
        ]
        var seen = Set<String>()
        var apps: [InstalledApp] = []

        func add(_ url: URL) {
            let fileName = url.deletingPathExtension().lastPathComponent
            let fileKey = normalize(fileName)
            guard !fileKey.isEmpty, seen.insert(fileKey).inserted else { return }
            var displayName = fileManager.displayName(atPath: url.path)
            if displayName.lowercased().hasSuffix(".app") { displayName.removeLast(4) }
            let displayKey = normalize(displayName)
            let keys = displayKey.isEmpty || displayKey == fileKey ? [fileKey] : [fileKey, displayKey]
            apps.append(InstalledApp(url: url, name: displayName.isEmpty ? fileName : displayName, keys: keys))
        }

        // Not `.skipsHiddenFiles`: /Applications/Safari.app is a symlink into the Safari cryptex that
        // carries the "hidden" file flag. Only dot-files are skipped.
        func listing(_ folder: URL) -> [URL] {
            let items = (try? fileManager.contentsOfDirectory(
                at: folder, includingPropertiesForKeys: [.isDirectoryKey], options: [])) ?? []
            return items.filter { !$0.lastPathComponent.hasPrefix(".") }
        }
        for (root, descend) in roots {
            for item in listing(root) {
                if item.pathExtension.lowercased() == "app" {
                    add(item)
                } else if descend, item.lastPathComponent != "Utilities",
                          (try? item.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true {
                    for app in listing(item) where app.pathExtension.lowercased() == "app" { add(app) }
                }
            }
        }
        return apps
    }

    // MARK: - Matching

    private static func exactRunning(_ key: String, in running: [RunningApp]) -> RunningApp? {
        running.first { $0.key == key }
    }

    private static func exactInstalled(_ key: String, in installed: [InstalledApp]) -> InstalledApp? {
        installed.first { $0.keys.contains(key) }
    }

    /// How well a name matches a query; lower sorts first.
    private struct FuzzyRank: Comparable {
        /// 0 = the name or one of its words starts with the query, 1 = substring (3+ characters).
        var group: Int
        /// Running apps win within a group.
        var notRunning: Int
        /// Shorter names win: "chrome" picks "Google Chrome" over "Chrome Remote Desktop".
        var length: Int
        /// Final tie-break: a whole-name prefix beats a word prefix.
        var notPrefix: Int

        static func < (a: FuzzyRank, b: FuzzyRank) -> Bool {
            (a.group, a.notRunning, a.length, a.notPrefix) < (b.group, b.notRunning, b.length, b.notPrefix)
        }
    }

    private static func fuzzyMatch(_ key: String, running: [RunningApp], installed: [InstalledApp]) -> LaunchTarget? {
        guard key.count >= 2 else { return nil }
        var best: (rank: FuzzyRank, target: LaunchTarget)?
        for app in running {
            if let rank = fuzzyRank(key, app.key, isRunning: true), best.map({ rank < $0.rank }) ?? true {
                best = (rank, .running(app.app, name: app.name))
            }
        }
        for app in installed {
            if let rank = app.keys.compactMap({ fuzzyRank(key, $0, isRunning: false) }).min(),
               best.map({ rank < $0.rank }) ?? true {
                best = (rank, .installed(app.url, name: app.name))
            }
        }
        return best?.target
    }

    private static func fuzzyRank(_ key: String, _ name: String, isRunning: Bool) -> FuzzyRank? {
        let isPrefix = name.hasPrefix(key)
        let group: Int
        if isPrefix || (" " + name).contains(" " + key) {
            group = 0
        } else if key.count >= 3, name.contains(key) {
            group = 1
        } else {
            return nil
        }
        return FuzzyRank(group: group, notRunning: isRunning ? 0 : 1, length: name.count, notPrefix: isPrefix ? 0 : 1)
    }

    /// Up to three names within a small edit distance of the query (whole name or any word of it).
    private static func suggestions(for key: String, running: [RunningApp], installed: [InstalledApp]) -> [String] {
        guard key.count >= 2 else { return [] }
        let threshold = max(1, min(3, (key.count + 1) / 3))
        var scored: [(distance: Int, name: String)] = []
        var seen = Set<String>()
        let candidates = running.map { ($0.name, [$0.key]) } + installed.map { ($0.name, $0.keys) }
        for (name, keys) in candidates where seen.insert(name.lowercased()).inserted {
            let words = keys.flatMap { $0.split(separator: " ").map(String.init) }
            let distance = (keys + words).map { editDistance(key, $0) }.min() ?? .max
            if distance <= threshold { scored.append((distance, name)) }
        }
        return scored
            .sorted {
                if $0.distance != $1.distance { return $0.distance < $1.distance }
                if $0.name.count != $1.name.count { return $0.name.count < $1.name.count }
                return $0.name < $1.name
            }
            .prefix(3)
            .map(\.name)
    }

    private static func editDistance(_ a: String, _ b: String) -> Int {
        let a = Array(a), b = Array(b)
        if a.isEmpty { return b.count }
        if b.isEmpty { return a.count }
        var previous = Array(0...b.count)
        var current = [Int](repeating: 0, count: b.count + 1)
        for i in 1...a.count {
            current[0] = i
            for j in 1...b.count {
                let cost = a[i - 1] == b[j - 1] ? 0 : 1
                current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            }
            swap(&previous, &current)
        }
        return previous[b.count]
    }

    // MARK: - Web pages in the current tab

    /// The web page `target` names (`https://…` or a bare domain such as `youtube.com`), or nil.
    static func webURL(for target: String) -> URL? {
        let query = target.trimmingCharacters(in: .whitespacesAndNewlines.union(CharacterSet(charactersIn: "\"'`“”‘’")))
        guard !query.isEmpty else { return nil }
        if let url = explicitURL(from: query) {
            return ["http", "https"].contains(url.scheme?.lowercased() ?? "") ? url : nil
        }
        return bareDomainURL(from: query)
    }

    /// The frontmost app when it is a browser (`KnownApps.browserBundleIDs`) with a window open, so a
    /// web page can load in its current tab (⌘L, address, Return) like a person would, instead of
    /// `NSWorkspace.open` adding a new tab, possibly in another browser, for every page.
    static func frontmostBrowserWithWindow() -> FrontBrowser? {
        guard let app = NSWorkspace.shared.frontmostApplication,
              let bundleID = app.bundleIdentifier, KnownApps.browserBundleIDs.contains(bundleID) else { return nil }
        let element = AXUIElementCreateApplication(app.processIdentifier)
        var window: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXFocusedWindowAttribute as CFString, &window) == .success,
              window != nil else { return nil }
        return FrontBrowser(name: app.localizedName ?? "browser", pid: app.processIdentifier, bundleURL: app.bundleURL)
    }

    // MARK: - Classification

    /// Lowercased, diacritic-insensitive, ".app" stripped, separators (- _ .) as single spaces.
    private nonisolated static func normalize(_ text: String) -> String {
        var folded = text.folding(options: [.caseInsensitive, .diacriticInsensitive, .widthInsensitive], locale: nil)
        if folded.hasSuffix(".app") { folded.removeLast(4) }
        let spaced = String(folded.map { "-_.".contains($0) ? " " : $0 })
        return spaced.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }

    /// URLs with an explicit scheme, `host:port`, and existing absolute or `~/` paths.
    private static func explicitURL(from query: String) -> URL? {
        if query.hasPrefix("/") || query.hasPrefix("~/") {
            let path = (query as NSString).expandingTildeInPath
            if FileManager.default.fileExists(atPath: path) { return URL(fileURLWithPath: path) }
        }
        guard !query.contains(where: \.isWhitespace) else { return nil }
        // "localhost:3000/app" would otherwise parse as scheme "localhost".
        if query.range(of: #"^[A-Za-z0-9.\-]+:[0-9]{1,5}(?:[/?#].*)?$"#, options: .regularExpression) != nil {
            let host = query.prefix { $0 != ":" }.lowercased()
            let isLocal = host == "localhost" || host.allSatisfy { $0.isNumber || $0 == "." }
            return makeURL((isLocal ? "http://" : "https://") + query)
        }
        if query.range(of: #"^[A-Za-z][A-Za-z0-9+.\-]*:"#, options: .regularExpression) != nil {
            return makeURL(query)
        }
        return nil
    }

    /// The question to ask before opening `url`, or nil if it opens directly: a web or mail link,
    /// a plain folder, a missing file (opening it just fails), or an app in a standard
    /// Applications folder. The question shows the exact path or URL, not the model's wording.
    private static func approvalPrompt(for url: URL) -> String? {
        if url.isFileURL {
            guard fileNeedsApproval(url) else { return nil }
            let path = (url.standardizedFileURL.path as NSString).abbreviatingWithTildeInPath
            return "Open \(path.truncatedForDisplay(maxPromptTargetLength))?"
        }
        if trustedSchemes.contains(url.scheme?.lowercased() ?? "") { return nil }
        return "Open \(url.absoluteString.truncatedForDisplay(maxPromptTargetLength))?"
    }

    /// Files, packages and apps outside the standard folders can run code when opened (a
    /// `.command` script runs in Terminal); plain folders just open in Finder.
    private static func fileNeedsApproval(_ url: URL) -> Bool {
        let path = url.standardizedFileURL.path
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory) else { return false }
        guard isDirectory.boolValue else { return true }
        guard NSWorkspace.shared.isFilePackage(atPath: path) else { return false }
        return !isStandardApp(atPath: path)
    }

    /// An `.app` bundle (also after resolving symlinks) inside /Applications, /System/Applications,
    /// ~/Applications or /System/Library/CoreServices, the folders the app index scans.
    private static func isStandardApp(atPath path: String) -> Bool {
        let resolved = URL(fileURLWithPath: path).resolvingSymlinksInPath()
        guard (path as NSString).pathExtension.lowercased() == "app",
              resolved.pathExtension.lowercased() == "app" else { return false }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let folders = ["/Applications", "/System/Applications", "/System/Library/CoreServices", home + "/Applications"]
        return folders.contains { path.hasPrefix($0 + "/") }
    }

    /// `apple.com`, `github.com/x`, `192.168.1.1/admin` → https (http for IPv4 addresses).
    private static func bareDomainURL(from query: String) -> URL? {
        guard !query.contains(where: \.isWhitespace), query.contains(".") else { return nil }
        if query.lowercased().hasSuffix(".app") { return nil } // an app bundle name
        var host = Substring(query[..<(query.firstIndex(where: { "/?#".contains($0) }) ?? query.endIndex)])
        if let at = host.lastIndex(of: "@") { host = host[host.index(after: at)...] }
        if let colon = host.firstIndex(of: ":") { host = host[..<colon] }
        let labels = host.split(separator: ".", omittingEmptySubsequences: false)
        guard labels.count >= 2,
              labels.allSatisfy({ !$0.isEmpty && $0.allSatisfy { $0.isLetter || $0.isNumber || $0 == "-" } }),
              let tld = labels.last else { return nil }
        let isIPv4 = labels.count == 4 && labels.allSatisfy { UInt8($0) != nil }
        guard isIPv4 || ((2...24).contains(tld.count) && tld.allSatisfy(\.isLetter)) else { return nil }
        return makeURL((isIPv4 ? "http://" : "https://") + query)
    }

    private static func looksLikeBundleID(_ query: String) -> Bool {
        query.range(of: #"^[A-Za-z0-9\-]+(\.[A-Za-z0-9\-]+){2,}$"#, options: .regularExpression) != nil
    }

    private static func makeURL(_ string: String) -> URL? {
        if let url = URL(string: string) { return url }
        return string.addingPercentEncoding(withAllowedCharacters: .urlFragmentAllowed).flatMap(URL.init(string:))
    }
}
