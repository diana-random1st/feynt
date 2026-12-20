import XCTest
@testable import FeyntComputerCore

final class ClaudeCLITests: XCTestCase {

    private var tempDir: URL!

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("freefall-cli-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tempDir)
    }

    private func makeFile(_ relative: String, executable: Bool) throws -> String {
        let url = tempDir.appendingPathComponent(relative)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("#!/bin/sh\necho hi\n".utf8).write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: executable ? 0o755 : 0o644], ofItemAtPath: url.path)
        return url.path
    }

    // MARK: Locating

    func testOverrideWinsWhenExecutable() throws {
        let path = try makeFile("bin/claude", executable: true)
        XCTAssertEqual(ClaudeCLI.locate(override: path), path)
        XCTAssertEqual(ClaudeCLI.locate(override: "  \(path)\n"), path)
    }

    func testResolveOffTheMainThread() async throws {
        let path = try makeFile("bin/claude", executable: true)
        let resolved = await ClaudeCLI.resolve(override: path)
        XCTAssertEqual(resolved, path)
        let onMain = await MainActor.run { ClaudeCLI.locate(override: path) }
        XCTAssertEqual(onMain, path)
    }

    func testUnusableOverrideFallsBackToAutoDetection() throws {
        let notExecutable = try makeFile("bin/claude", executable: false)
        let auto = ClaudeCLI.locate(override: "")
        XCTAssertEqual(ClaudeCLI.locate(override: notExecutable), auto)
        XCTAssertEqual(ClaudeCLI.locate(override: tempDir.path), auto, "a directory is not an executable")
        XCTAssertEqual(ClaudeCLI.locate(override: "~/definitely/not/here/claude"), auto)
    }

    func testCandidateOrderAndNVMNewestFirst() throws {
        let home = tempDir.path
        for version in ["v9.11.2", "v20.11.1", "v18.19.0", "v20.2.0"] {
            _ = try makeFile(".nvm/versions/node/\(version)/bin/claude", executable: true)
        }
        let candidates = ClaudeCLI.candidatePaths(home: home)
        XCTAssertEqual(Array(candidates.prefix(6)), [
            "\(home)/.local/bin/claude", "\(home)/.claude/local/claude", "/opt/homebrew/bin/claude",
            "/usr/local/bin/claude", "\(home)/.npm-global/bin/claude", "\(home)/.bun/bin/claude",
        ])
        XCTAssertEqual(Array(candidates.dropFirst(6)), [
            "\(home)/.nvm/versions/node/v20.11.1/bin/claude", "\(home)/.nvm/versions/node/v20.2.0/bin/claude",
            "\(home)/.nvm/versions/node/v18.19.0/bin/claude", "\(home)/.nvm/versions/node/v9.11.2/bin/claude",
        ])
        XCTAssertEqual(ClaudeCLI.versionComponents("v20.11.1"), [20, 11, 1])
        XCTAssertEqual(ClaudeCLI.versionComponents("21.0.0-nightly"), [21, 0, 0])
    }

    func testMakeLaunchConfig() throws {
        let path = try makeFile("bin/claude", executable: true)
        let settings = AgentSettings(model: "sonnet", effort: "medium", customInstructions: "Be brief", claudePath: path)
        let config = try XCTUnwrap(ClaudeCLI.makeLaunchConfig(settings: settings, workingDirectory: { "/tmp/ws" }))
        XCTAssertEqual(config.executablePath, path)
        XCTAssertEqual(config.model, "sonnet")
        XCTAssertEqual(config.effort, "medium")
        XCTAssertEqual(config.workingDirectory, "/tmp/ws")
        XCTAssertEqual(config.systemPrompt, SystemPrompt.build(customInstructions: "Be brief"))

        let blank = AgentSettings(model: " ", effort: "", claudePath: path)
        let fallback = try XCTUnwrap(ClaudeCLI.makeLaunchConfig(settings: blank, workingDirectory: { "/tmp/ws" }))
        XCTAssertEqual(fallback.model, "haiku")
        XCTAssertEqual(fallback.effort, "low")
    }

    // MARK: Status interpretation

    private func output(_ stdout: String, status: Int32 = 0, stderr: String = "", timedOut: Bool = false) -> ClaudeProcessOutput {
        ClaudeProcessOutput(status: status, stdout: stdout, stderr: stderr, timedOut: timedOut)
    }

    func testParseVersion() {
        XCTAssertEqual(ClaudeCLI.parseVersion("2.1.337 (Claude Code)\n"), "2.1.337")
        XCTAssertEqual(ClaudeCLI.parseVersion("\nclaude version v2\n"), "claude version v2")
        XCTAssertNil(ClaudeCLI.parseVersion("  \n"))
    }

    func testNotLoggedInJSON() {
        let auth = output(#"{"loggedIn": false, "authMethod": "none", "apiProvider": "firstParty"}"#, status: 1)
        let status = ClaudeCLI.interpretStatus(path: "/c", version: output("2.1.337 (Claude Code)"), auth: auth, hasAPIKey: false)
        XCTAssertEqual(status.cliPath, "/c")
        XCTAssertEqual(status.version, "2.1.337")
        XCTAssertFalse(status.loggedIn)
        XCTAssertEqual(status.authMethod, "none")
        XCTAssertEqual(status.detail, "Claude Code isn't signed in. Run claude in Terminal once and sign in there.")
        XCTAssertTrue(status.isInstalled)
    }

    func testSavedLoginCountsAsSignedInWhenAuthStatusCantSeeIt() {
        let auth = output(#"{"loggedIn": false, "authMethod": "none", "apiProvider": "firstParty"}"#, status: 1)
        let status = ClaudeCLI.interpretStatus(path: "/c", version: output("2.1.337"), auth: auth,
                                               hasAPIKey: false, hasSavedLogin: true)
        XCTAssertTrue(status.loggedIn)
        XCTAssertEqual(status.authMethod, "claude.ai")
        XCTAssertEqual(status.detail, "Using your Claude Code sign-in")
    }

    func testAPIKeyCountsAsSignedIn() {
        let auth = output(#"{"loggedIn": false, "authMethod": "none", "apiProvider": "firstParty"}"#)
        let status = ClaudeCLI.interpretStatus(path: "/c", version: output("2.1.337"), auth: auth, hasAPIKey: true)
        XCTAssertTrue(status.loggedIn)
        XCTAssertEqual(status.authMethod, "api_key")
        XCTAssertEqual(status.detail, "Using an Anthropic API key")
    }

    func testLoggedInWithNoiseAroundJSON() {
        let auth = output("Warning: update available\n{\"loggedIn\": true, \"authMethod\": \"claude.ai\", \"email\": \"x\"}\n")
        let status = ClaudeCLI.interpretStatus(path: "/c", version: output("2.1.337"), auth: auth, hasAPIKey: false)
        XCTAssertTrue(status.loggedIn)
        XCTAssertEqual(status.authMethod, "claude.ai")
        XCTAssertEqual(status.detail, "Signed in with claude.ai")
    }

    func testThirdPartyProvider() {
        let auth = output(#"{"loggedIn": true, "authMethod": "aws", "apiProvider": "bedrock"}"#)
        let status = ClaudeCLI.interpretStatus(path: "/c", version: nil, auth: auth, hasAPIKey: false)
        XCTAssertEqual(status.detail, "Using Amazon Bedrock")
    }

    func testPlainTextAndGarbage() {
        XCTAssertEqual(ClaudeCLI.parseAuthStatus(stdout: "Not logged in. Run claude auth login.", stderr: ""),
                       ClaudeCLI.AuthInfo(loggedIn: false))
        XCTAssertEqual(ClaudeCLI.parseAuthStatus(stdout: "", stderr: "Logged in as someone"),
                       ClaudeCLI.AuthInfo(loggedIn: true))
        XCTAssertNil(ClaudeCLI.parseAuthStatus(stdout: "¯\\_(ツ)_/¯", stderr: ""))
        let status = ClaudeCLI.interpretStatus(path: "/c", version: output("2.1.337"), auth: output("???"), hasAPIKey: false)
        XCTAssertFalse(status.loggedIn)
        XCTAssertTrue(status.detail?.hasPrefix("Couldn't check the sign-in status") == true)
    }

    func testTimeoutsAndBrokenBinary() {
        let timedOut = ClaudeCLI.interpretStatus(path: "/c", version: output("2.1.337"),
                                                 auth: output("", status: -1, timedOut: true), hasAPIKey: false)
        XCTAssertFalse(timedOut.loggedIn)
        XCTAssertEqual(timedOut.detail, "Couldn't check the sign-in status (claude auth status timed out).")
        let broken = ClaudeCLI.interpretStatus(path: "/c", version: nil, auth: nil, hasAPIKey: false)
        XCTAssertNil(broken.version)
        XCTAssertEqual(broken.detail, "Found Claude Code at /c, but it didn't run. Try reinstalling it.")
    }

    // MARK: Process runner

    func testRunnerCapturesOutputAndStatus() throws {
        let result = try XCTUnwrap(ClaudeProcessRunner.run("/bin/sh", ["-c", "echo out; echo err >&2; exit 4"], timeout: 5))
        XCTAssertEqual(result.stdout, "out\n")
        XCTAssertEqual(result.stderr, "err\n")
        XCTAssertEqual(result.status, 4)
        XCTAssertFalse(result.timedOut)
    }

    func testRunnerTimesOut() throws {
        let started = Date()
        let result = try XCTUnwrap(ClaudeProcessRunner.run("/bin/sleep", ["10"], timeout: 0.2))
        XCTAssertTrue(result.timedOut)
        XCTAssertLessThan(Date().timeIntervalSince(started), 2)
    }

    func testRunnerReportsUnlaunchableExecutable() {
        XCTAssertNil(ClaudeProcessRunner.run(tempDir.appendingPathComponent("missing").path, [], timeout: 1))
    }
}
