import Foundation

/// "Use my ChatGPT plan": the brain plans through the Codex CLI the user
/// installed and signed in with (`codex login`). Pure logic here, so it is
/// testable: where to look for `codex`, and how to read `codex login status`.
///
/// Freefall never installs or downloads Codex, and never opens the Codex
/// credential files: it only runs the CLI. The status output is reduced to a
/// category and thrown away (with an API key sign-in it contains a masked key).
public enum ChatGPTPlan {
    /// The name in the provider list (BrainLaunch.providers) and in UserDefaults.
    public static let providerName = "ChatGPT plan"

    /// The one line shown next to the option.
    public static let explainer =
        "Plans with your ChatGPT plan through the Codex CLI you signed in with. No API key; Freefall only runs the CLI and never reads your Codex sign-in."

    public enum SignIn: Equatable, Sendable {
        case unchecked, missing, chatgpt, apiKey, signedOut, unknown

        /// One plain sentence for Settings and onboarding.
        public var summary: String {
            switch self {
            case .unchecked: return "Checking for the Codex CLI"
            case .missing: return "Codex CLI not found. Install it, then run codex login in Terminal."
            case .chatgpt: return "Codex CLI found, signed in with ChatGPT."
            case .apiKey: return "Codex is signed in with an API key, not a ChatGPT plan. Sign in with ChatGPT to use the plan."
            case .signedOut: return "Codex CLI found but not signed in. Sign in with ChatGPT to use the plan."
            case .unknown: return "Codex CLI found; could not tell if it is signed in."
            }
        }

        /// The option can be turned on only with a ChatGPT sign-in.
        public var usable: Bool { self == .chatgpt }

        /// "Sign in with ChatGPT" is offered: Codex is installed and not
        /// signed in with ChatGPT.
        public var canSignIn: Bool { [.signedOut, .apiKey, .unknown].contains(self) }
        /// Priority when choosing among multiple installed Codex CLIs: a
        /// signed-in ChatGPT install wins over an API-key or signed-out one,
        /// and any working CLI wins over one that failed to run.
        public var rank: Int {
            switch self {
            case .chatgpt: return 3
            case .apiKey: return 2
            case .signedOut: return 1
            case .unknown, .missing, .unchecked: return 0
            }
        }
    }

    /// "Sign in with ChatGPT" runs `codex login` for the user: Codex opens
    /// its own sign-in page in the browser and saves its own sign-in. The
    /// app never sees a token; it reads `codex login status` afterwards.
    public static let signInArguments = ["login"]
    /// How long the browser step may take before the app gives up.
    public static let signInTimeout: TimeInterval = 180

    public enum SignInProgress: Equatable, Sendable {
        case idle
        /// `codex login` is running; `page` is its sign-in link when it printed one.
        case waiting(page: URL?)
        case failed(String)
    }

    /// The sign-in link `codex login` printed, only when it is OpenAI's own
    /// sign-in page over HTTPS. Anything else is never offered to open.
    public static func signInPage(in output: String) -> URL? {
        for word in output.split(whereSeparator: { $0.isWhitespace || $0 == "\"" || $0 == "'" || $0 == "<" || $0 == ">" }) {
            guard word.hasPrefix("https://"),
                  let url = URL(string: String(word).trimmingCharacters(in: CharacterSet(charactersIn: ".,;)"))),
                  url.scheme == "https", url.host?.lowercased() == "auth.openai.com", url.user == nil, url.port == nil
            else { continue }
            return url
        }
        return nil
    }

    /// What to say when `codex login` ended without a ChatGPT sign-in.
    /// Nil when it worked.
    public static func signInFailure(exitCode: Int32?, timedOut: Bool, cancelled: Bool, after: SignIn) -> String? {
        if after.usable { return nil }
        if cancelled { return "Sign-in cancelled." }
        if timedOut { return "Sign-in took longer than 3 minutes, so it stopped. Try again." }
        if after == .apiKey { return "Codex is still signed in with an API key. Pick \"Sign in with ChatGPT\" on the page." }
        if let exitCode, exitCode != 0 { return "Codex could not finish signing in (exit \(exitCode)). Try again." }
        return "Codex did not report a ChatGPT sign-in. Try again."
    }

    /// The usual install folders, searched before PATH so an earlier PATH
    /// folder cannot shadow a normal install. Kept in step with
    /// `_candidate_dirs` in src/freefall/providers/chatgpt.py.
    public static func candidateDirectories(home: String, nvmBins: [String] = []) -> [String] {
        ["\(home)/.local/bin", "/opt/homebrew/bin", "/usr/local/bin", "\(home)/.npm-global/bin",
         "\(home)/.bun/bin", "\(home)/.volta/bin", "\(home)/.cargo/bin"] + nvmBins.sorted(by: >)
    }

    /// PATH folders that may be searched: absolute only. Empty, relative and
    /// current-folder entries are skipped, so PATH=. never runs ./codex.
    public static func pathDirectories(_ path: String?, cwd: String?) -> [String] {
        let here = cwd.map { ($0 as NSString).standardizingPath }
        return (path ?? "").split(separator: ":", omittingEmptySubsequences: true).map(String.init).filter {
            $0.hasPrefix("/") && ($0 as NSString).standardizingPath != here
        }
    }

    /// Every trusted `codex` in search order, deduplicated by directory. An
    /// explicit choice (FREEFALL_CODEX_BIN) must be absolute and trusted, and
    /// nothing else is tried.
    public static func findAll(path: String?, home: String, explicit: String? = nil, nvmBins: [String] = [],
                               cwd: String? = FileManager.default.currentDirectoryPath,
                               isTrusted: (String) -> Bool) -> [String] {
        if let explicit, !explicit.trimmingCharacters(in: .whitespaces).isEmpty {
            let p = (explicit as NSString).expandingTildeInPath
            return p.hasPrefix("/") && isTrusted(p) ? [p] : []
        }
        var seen = Set<String>()
        var out: [String] = []
        for dir in candidateDirectories(home: home, nvmBins: nvmBins) + pathDirectories(path, cwd: cwd)
        where dir.hasPrefix("/") && seen.insert(dir).inserted {
            let candidate = (dir as NSString).appendingPathComponent("codex")
            if isTrusted(candidate) { out.append(candidate) }
        }
        return out
    }

    /// The absolute path of the first trusted `codex`. An explicit choice
    /// (FREEFALL_CODEX_BIN) must be absolute and trusted, and nothing else
    /// is tried. `isTrusted` checks an absolute path (see `trustedExecutable`).
    public static func find(path: String?, home: String, explicit: String? = nil, nvmBins: [String] = [],
                            cwd: String? = FileManager.default.currentDirectoryPath,
                            isTrusted: (String) -> Bool) -> String? {
        findAll(path: path, home: home, explicit: explicit, nvmBins: nvmBins, cwd: cwd, isTrusted: isTrusted).first
    }

    /// Numeric version tuple from `codex --version` (for example `codex-cli 0.179.0` -> `[0, 179, 0]`).
    public static func parseVersion(_ output: String) -> [Int]? {
        guard let range = output.range(of: #"\b\d+(?:\.\d+)+\b"#, options: .regularExpression) else { return nil }
        let parts = output[range].split(separator: ".").compactMap { Int($0) }
        return parts.isEmpty ? nil : parts
    }

    static func versionLess(_ a: [Int]?, _ b: [Int]?) -> Bool {
        switch (a, b) {
        case (nil, nil): return false
        case (nil, .some): return true
        case (.some, nil): return false
        case (.some(let x), .some(let y)):
            let n = max(x.count, y.count)
            for i in 0..<n {
                let lx = i < x.count ? x[i] : 0
                let ly = i < y.count ? y[i] : 0
                if lx != ly { return lx < ly }
            }
            return false
        }
    }

    /// Pick the best Codex CLI when more than one is installed (for example
    /// an old broken copy in one nvm Node version and a current copy in another).
    /// Prefers higher sign-in rank (`chatgpt` > `apiKey` > `signedOut` > `unknown`),
    /// then newer CLI version, then earlier search order.
    public static func pickBest<T>(candidates: [T], status: (T) -> SignIn,
                                   version: (T) -> [Int]? = { _ in nil }) -> (candidate: T, status: SignIn)? {
        guard let first = candidates.first else { return nil }
        if candidates.count == 1 { return (first, status(first)) }
        var best = first
        var bestStatus = status(first)
        var bestVersion: [Int]?
        var hasBestVersion = false
        for candidate in candidates.dropFirst() {
            let st = status(candidate)
            if st.rank > bestStatus.rank {
                best = candidate
                bestStatus = st
                bestVersion = nil
                hasBestVersion = false
            } else if st.rank == bestStatus.rank {
                if !hasBestVersion {
                    bestVersion = version(best)
                    hasBestVersion = true
                }
                let ver = version(candidate)
                if versionLess(bestVersion, ver) {
                    best = candidate
                    bestStatus = st
                    bestVersion = ver
                }
            }
        }
        return (best, bestStatus)
    }

    /// Owned by root or this user, not writable by others, and group-writable
    /// only for wheel or admin (Homebrew's /opt/homebrew/bin is admin-writable).
    public static func safeOwner(uid: UInt32, gid: UInt32, mode: UInt16, me: UInt32) -> Bool {
        guard uid == 0 || uid == me, mode & 0o002 == 0 else { return false }
        return mode & 0o020 == 0 || gid == 0 || gid == 80
    }

    /// An absolute executable file that only root, admins or this user can
    /// replace: the file, its folder, and the file and folder a symlink points
    /// to. Same rule as `trusted_executable` in the brain.
    public static func trustedExecutable(_ path: String, fm: FileManager = .default, me: UInt32 = getuid()) -> Bool {
        guard path.hasPrefix("/") else { return false }
        let real = (path as NSString).resolvingSymlinksInPath
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: real, isDirectory: &isDir), !isDir.boolValue, fm.isExecutableFile(atPath: real)
        else { return false }
        let checks = Set([(path as NSString).deletingLastPathComponent, real, (real as NSString).deletingLastPathComponent])
        return checks.allSatisfy { safeItem($0, fm: fm, me: me) }
    }

    /// `safeOwner` for an item on disk; false when it cannot be read.
    public static func safeItem(_ p: String, fm: FileManager = .default, me: UInt32 = getuid()) -> Bool {
        guard let a = try? fm.attributesOfItem(atPath: p),
              let uid = (a[.ownerAccountID] as? NSNumber)?.uint32Value,
              let gid = (a[.groupOwnerAccountID] as? NSNumber)?.uint32Value,
              let mode = (a[.posixPermissions] as? NSNumber)?.uint16Value else { return false }
        return safeOwner(uid: uid, gid: gid, mode: mode, me: me)
    }

    /// The environment `codex login status` gets: no keys, PATH of trusted folders only.
    public static func childEnvironment(_ env: [String: String], codex: String, home: String, nvmBins: [String] = [],
                                        isSafeFolder: (String) -> Bool = { safeItem($0) }) -> [String: String] {
        let keep: Set<String> = ["HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG", "TERM", "CODEX_HOME",
                                 "SSL_CERT_FILE", "SSL_CERT_DIR", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "ALL_PROXY",
                                 "https_proxy", "http_proxy", "no_proxy", "all_proxy", "__CF_USER_TEXT_ENCODING"]
        var out = env.filter { keep.contains($0.key) || $0.key.hasPrefix("LC_") }
        var path: [String] = []
        let dirs = [(codex as NSString).deletingLastPathComponent,
                    ((codex as NSString).resolvingSymlinksInPath as NSString).deletingLastPathComponent]
            + candidateDirectories(home: home, nvmBins: nvmBins) + ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]
        for d in dirs where d.hasPrefix("/") && !path.contains(d) && isSafeFolder(d) { path.append(d) }
        out["PATH"] = path.joined(separator: ":")
        return out
    }

    /// `codex login status` -> a category. The text itself is never kept.
    /// A non-zero exit with an error message other than "not logged in"
    /// (such as an older CLI crashing on config.toml) is `.unknown`, not `.signedOut`.
    public static func classify(exitCode: Int32, output: String) -> SignIn {
        let t = output.lowercased()
        if t.contains("not logged in") { return .signedOut }
        if exitCode != 0 {
            return t.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? .signedOut : .unknown
        }
        if t.contains("chatgpt") { return .chatgpt }
        if t.contains("api key") { return .apiKey }
        return .unknown
    }
}
