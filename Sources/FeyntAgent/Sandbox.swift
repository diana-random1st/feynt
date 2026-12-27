import Foundation

// @s5d:component comp.agent-cli
// @s5d:decision decision.feynt.agent-cli
/// Runs the agent's shell commands under `sandbox-exec`.
///
/// Approval decides whether a command runs; this decides what it can reach once it does,
/// which is the only limit left under `--auto all`. A command may write inside the folder
/// and the temporary directories, may not read the credential locations, reaches the network
/// only when the caller allows it (the CLI does by default), and cannot hand work to something outside the sandbox:
/// launchd jobs, LaunchServices, Apple events and the user's terminal are all closed.
///
/// It is a guard against a model that was talked into something, not a wall against code
/// written to break out: what a command writes into the folder - a Makefile, a test - runs
/// unsandboxed whenever the user runs it later.
public struct Sandbox: Sendable {
    public let workspace: Workspace
    public let network: Bool
    public var timeout: TimeInterval = 120
    /// Runs commands without the sandbox, so `open -a` and `osascript` can drive the user's
    /// apps. Not a looser profile: System Events refuses UI scripting to any sandboxed
    /// sender (-10004), even under `(allow default)` alone, and an Apple event to Terminal
    /// would leave any profile anyway. Off unless the user asks for it.
    public var gui = false

    static let executable = "/usr/bin/sandbox-exec"
    /// What is kept of a command's output: this much of its start and of its end.
    static let outputHalf = 256 * 1024

    public init(workspace: Workspace, network: Bool) {
        self.workspace = workspace
        self.network = network
    }

    public struct Outcome: Sendable, Equatable {
        public let status: Int32
        public let output: String
        public let timedOut: Bool
    }

    public struct Unavailable: LocalizedError {
        let reason: String
        public var errorDescription: String? {
            "the sandbox could not start (\(reason)), so the command was not run"
        }
    }

    /// Files in the home folder that hold credentials, beside `Workspace.secretDirectories`.
    static let secretFiles = [".netrc", ".npmrc", ".pypirc", ".git-credentials", ".zsh_history", ".bash_history"]

    /// Later rules win.
    var profile: String {
        let home = FileManager.default.homeDirectoryForCurrentUser.standardizedFileURL
            .resolvingSymlinksInPath().path
        func quoted(_ path: String) -> String {
            "\"" + path.replacingOccurrences(of: "\\", with: "\\\\")
                .replacingOccurrences(of: "\"", with: "\\\"") + "\""
        }
        // The kernel's name for the folder. Foundation resolves /private/var/x to /var/x, and
        // a rule written with that name matches nothing.
        let root = realpath(workspace.root.path, nil).map { pointer -> String in
            defer { free(pointer) }
            return String(cString: pointer)
        } ?? workspace.root.path
        var rules = [
            "(version 1)", "(allow default)",
            // The ways to have something outside the sandbox do the work: a launchd job, an
            // application opened through LaunchServices, an Apple event to Terminal.
            "(deny job-creation)", "(deny lsopen)", "(deny appleevent-send)",
            // `defaults write` goes through cfprefsd, which no file rule covers: a preference
            // of Terminal or the login window is a command that runs later.
            "(deny user-preference-write)",
            // A debugger attached to one of the user's own processes runs code in it, and
            // what is put on the clipboard is pasted into a terminal by the user.
            "(deny mach-priv-task-port)",
            "(deny mach-lookup (global-name \"com.apple.pasteboard.1\"))",
        ]
        if network {
            // The internet, not this machine's sockets: tmux's, Docker's and the ssh agent's
            // each run what they are told outside the sandbox. Name lookups need one.
            rules.append("(deny network* (remote unix-socket))")
            rules.append("(allow network-outbound (literal \"/private/var/run/mDNSResponder\"))")
        } else {
            // No exception for this machine: a local proxy or VPN client listens there, and
            // name lookups through mDNSResponder's socket carry data out by themselves.
            rules.append("(deny network*)")
        }
        rules.append("(deny file-write*)")
        rules.append(
            "(allow file-write* (subpath \(quoted(root))) (subpath \"/private/tmp\") "
                + "(subpath \"/private/var/folders\") (literal \"/dev/null\") (literal \"/dev/zero\") "
                + "(subpath \"/dev/fd\"))")
        // Git runs a hook or a `core.fsmonitor` line the next time anyone - the user's prompt
        // theme included - asks it for a status, outside the sandbox, and a repository has
        // many doors to its config: `config`, `commondir`, `modules`, a `gitdir:` pointer. So
        // a `.git` at any depth is closed whole, and only what committing, branching, merging
        // and rebasing write is opened again. In the temporary directories too: a repository in
        // a subfolder can be moved there, changed and moved back. Nowhere else but in the
        // repository the folder is in: opened everywhere, a command could wipe the history of
        // every other project of the user.
        let places = ([root, "/private/tmp", "/private/var/folders"] + [Self.repository(around: root)].compactMap { $0 })
            .map { "(subpath \(quoted($0)))" }.joined(separator: " ")
        let anywhere = "/\\.git"
        let heads = "index[^/]*|HEAD|ORIG_HEAD|FETCH_HEAD|MERGE_HEAD|MERGE_MSG|MERGE_MODE|MERGE_RR|AUTO_MERGE"
            + "|COMMIT_EDITMSG|CHERRY_PICK_HEAD|REVERT_HEAD|packed-refs|shallow"
        rules.append("(deny file-write* (regex #\"\(anywhere)(/.*)?$\"))")
        rules.append(
            "(allow file-write* (require-all (require-any \(places)) (require-any (regex #\"\(anywhere)/(objects|refs|logs|rebase-merge|rebase-apply|sequencer)(/.*)?$\") "
                + "(regex #\"\(anywhere)/(\(heads))(\\.lock)?$\"))))")
        // The folder itself and the folders above it stay where they are: moved to a
        // temporary directory, the folder would be outside every rule written for it.
        var ancestors: [String] = []
        var path = root
        while path != "/", !path.isEmpty {
            ancestors.append("(literal \(quoted(path)))")
            path = (path as NSString).deletingLastPathComponent
        }
        rules.append("(deny file-write* " + ancestors.joined(separator: " ") + ")")
        let secret =
            Workspace.secretDirectories.map { "(subpath \(quoted(home + "/" + $0)))" }
            + Self.secretFiles.map { "(literal \(quoted(home + "/" + $0)))" }
        rules.append("(deny file-read* " + secret.joined(separator: " ") + ")")
        return rules.joined(separator: "\n")
    }

    /// The `.git` folder of the repository `root` is a subfolder of, if it is one.
    static func repository(around root: String) -> String? {
        if FileManager.default.fileExists(atPath: root + "/.git") { return nil }
        var folder = (root as NSString).deletingLastPathComponent
        while folder != "/", !folder.isEmpty {
            var isDirectory: ObjCBool = false
            let git = folder + "/.git"
            if FileManager.default.fileExists(atPath: git, isDirectory: &isDirectory) { return isDirectory.boolValue ? git : nil }
            folder = (folder as NSString).deletingLastPathComponent
        }
        return nil
    }

    /// A command in flight, for Ctrl-C.
    public struct Running: Sendable {
        let pid: pid_t
        /// Stops the command and everything it started.
        public func stop() { kill(-pid, SIGTERM) }
    }

    /// Runs `command` with zsh in the folder. Output is stdout and stderr together, as a
    /// terminal would show them. Throws only when the sandbox itself cannot start.
    ///
    /// The command gets a session of its own: it has no controlling terminal to type into
    /// or draw prompts on, and when it ends - or passes its time - its whole process group
    /// is killed, so a job left in the background does not outlive it. A process that
    /// starts a session of its own leaves the group and survives, still in the sandbox.
    ///
    /// `input`, when given, is the command's standard input; otherwise it reads /dev/null.
    public func run(_ command: String, input: Data? = nil, onStart: (@Sendable (Running) -> Void)? = nil) throws -> Outcome {
        guard FileManager.default.isExecutableFile(atPath: Self.executable) else {
            throw Unavailable(reason: "\(Self.executable) is missing")
        }
        // A file, not a pipe: a pipe needs a writer running beside the read loop below.
        var inputPath = "/dev/null"
        if let input {
            let file = FileManager.default.temporaryDirectory.appendingPathComponent("feynt-input-\(UUID().uuidString)")
            try input.write(to: file, options: .atomic)
            inputPath = file.path
        }
        defer { if input != nil { try? FileManager.default.removeItem(atPath: inputPath) } }
        var descriptors: [Int32] = [0, 0]
        guard pipe(&descriptors) == 0 else { throw Unavailable(reason: "no pipe: \(String(cString: strerror(errno)))") }
        let (readEnd, writeEnd) = (descriptors[0], descriptors[1])
        defer { close(readEnd) }

        var actions: posix_spawn_file_actions_t?
        posix_spawn_file_actions_init(&actions)
        defer { posix_spawn_file_actions_destroy(&actions) }
        posix_spawn_file_actions_addopen(&actions, 0, inputPath, O_RDONLY, 0)
        posix_spawn_file_actions_adddup2(&actions, writeEnd, 1)
        posix_spawn_file_actions_adddup2(&actions, writeEnd, 2)
        posix_spawn_file_actions_addchdir_np(&actions, workspace.root.path)

        var attributes: posix_spawnattr_t?
        posix_spawnattr_init(&attributes)
        defer { posix_spawnattr_destroy(&attributes) }
        // Every signal back to its default: the CLI ignores SIGINT, the command must not.
        var all = sigset_t()
        sigfillset(&all)
        posix_spawnattr_setsigdefault(&attributes, &all)
        var none = sigset_t()
        sigemptyset(&none)
        posix_spawnattr_setsigmask(&attributes, &none)
        let flags = POSIX_SPAWN_SETSID | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_CLOEXEC_DEFAULT
        posix_spawnattr_setflags(&attributes, Int16(flags))

        let shell = ["/bin/zsh", "-c", command]
        let arguments = gui ? shell : [Self.executable, "-p", profile] + shell
        var argv: [UnsafeMutablePointer<CChar>?] = arguments.map { strdup($0) } + [nil]
        defer { for pointer in argv { free(pointer) } }
        var pid: pid_t = 0
        let spawned = posix_spawn(&pid, arguments[0], &actions, &attributes, &argv, environ)
        close(writeEnd)
        guard spawned == 0 else { throw Unavailable(reason: String(cString: strerror(spawned))) }
        onStart?(Running(pid: pid))

        var head = Data()
        var tail = Data()
        var dropped = 0
        func keep(_ chunk: Data) {
            var rest = chunk[...]
            if head.count < Self.outputHalf {
                let take = min(Self.outputHalf - head.count, rest.count)
                head.append(rest.prefix(take))
                rest = rest.dropFirst(take)
            }
            tail.append(rest)
            // Copied out once it is twice the size kept. `suffix` alone is a view of the
            // same storage, which the next append would grow: a flood stayed in memory whole.
            if tail.count > 2 * Self.outputHalf {
                dropped += tail.count - Self.outputHalf
                tail = Data(tail.suffix(Self.outputHalf))
            }
        }

        let deadline = Date().addingTimeInterval(timeout)
        var timedOut = false
        var status: Int32 = 0
        var exited = false
        var buffer = [UInt8](repeating: 0, count: 65536)
        _ = fcntl(readEnd, F_SETFL, O_NONBLOCK)
        /// Reads what is there now; false once the pipe has no writer left.
        func drain() -> Bool {
            while true {
                let count = read(readEnd, &buffer, buffer.count)
                if count > 0 { keep(Data(buffer[..<count])) } else { return !(count == 0) }
            }
        }
        var open = true
        while !exited {
            var poller = pollfd(fd: readEnd, events: Int16(POLLIN), revents: 0)
            _ = poll(&poller, 1, 100)
            if open { open = drain() }
            // Noticed, not reaped: while the leader is a zombie its group id cannot be given
            // to another process, so the kills below reach only this command's group.
            var info = siginfo_t()
            if waitid(P_PID, id_t(pid), &info, WEXITED | WNOHANG | WNOWAIT) == 0, info.si_pid == pid { exited = true }
            if !exited, !timedOut, Date() > deadline {
                timedOut = true
                kill(-pid, SIGTERM)
            } else if !exited, timedOut, Date() > deadline.addingTimeInterval(2) {
                kill(-pid, SIGKILL)
            }
        }
        // The shell is gone; whatever it left running goes with it, then the last output.
        kill(-pid, SIGKILL)
        while waitpid(pid, &status, 0) == -1, errno == EINTR {}
        if open { _ = drain() }

        if tail.count > Self.outputHalf {
            dropped += tail.count - Self.outputHalf
            tail = Data(tail.suffix(Self.outputHalf))
        }
        var data = head
        if dropped > 0 { data.append(Data("\n[... \(dropped) bytes of output dropped ...]\n".utf8)) }
        data.append(tail)
        let output = String(decoding: data, as: UTF8.self)
        let code: Int32 = (status & 0x7F) == 0 ? (status >> 8) & 0xFF : 128 + (status & 0x7F)
        // sandbox-exec reports a profile it cannot compile on stderr and exits 65.
        if code == 65, output.hasPrefix("sandbox-exec:") {
            throw Unavailable(reason: output.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return Outcome(status: code, output: output, timedOut: timedOut)
    }
}
