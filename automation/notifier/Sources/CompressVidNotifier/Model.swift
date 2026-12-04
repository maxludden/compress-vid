import AppKit
import Combine
import Foundation

/// One reading of `state.json`, as written by `compress_vid.auto.StatusWriter`.
struct RunSnapshot: Decodable, Equatable {
    var state: String = "idle"
    var pid: Int32 = 0
    var pgid: Int32 = 0
    var total: Int = 0
    var completed: Int = 0
    var index: Int = 0
    var episode: String = ""
    var stage: String = ""
    var detail: String = ""
    var fraction: Double = 0
    var file_started_at: Double = 0
    var updated_at: Double = 0
    var last_result: String = ""
}

/// Launch-time options (`--app-dir`, and a few `--demo*` flags for previewing the UI).
struct Options {
    var appDir = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Application Support/compress-vid-auto")
    var demo = false
    var demoFraction: Double? = nil
    var demoState = "running"
    var appearance: String? = nil
    var ripple = false
    var snapshot: String? = nil

    init(arguments: [String]) {
        var it = arguments.dropFirst().makeIterator()
        while let arg = it.next() {
            switch arg {
            case "--app-dir": if let v = it.next() { appDir = URL(fileURLWithPath: v) }
            case "--demo": demo = true
            case "--demo-fraction": if let v = it.next() { demoFraction = Double(v) }
            case "--demo-state": if let v = it.next() { demoState = v }
            case "--appearance": appearance = it.next()
            case "--ripple": ripple = true
            case "--snapshot": snapshot = it.next()
            default: break
            }
        }
    }
}

/// Observable model behind the panel: polls the state file and owns Pause/Cancel.
///
/// Pause sends `SIGSTOP` to the runner's process group (the runner is its own group
/// leader), so the encode, the VMAF jobs and the runner itself all freeze together.
/// Because a stopped runner cannot update the file, elapsed time is frozen here.
/// Cancel continues the group and sends `SIGTERM`, which the runner turns into a clean
/// shutdown (finished chunks are kept so the next run resumes), and snoozes automatic
/// restarts.
@MainActor
final class RunModel: ObservableObject {
    @Published private(set) var snap = RunSnapshot()
    @Published private(set) var paused = false
    @Published private(set) var cancelling = false
    @Published private(set) var finishedAt: Date?

    private(set) var pausedAt: Date?
    private var pausedTotal: TimeInterval = 0
    private var lastFileStart: Double = 0
    private var deadPolls = 0
    private let options: Options
    private let launched = Date()
    private var timer: Timer?

    private var statePath: URL { options.appDir.appendingPathComponent("state.json") }
    private var snoozePath: URL { options.appDir.appendingPathComponent("snooze_until") }

    init(options: Options) {
        self.options = options
        if options.demo && options.demoState == "paused" { paused = true; pausedAt = Date() }
    }

    func start() {
        poll()
        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.poll() }
        }
    }

    /// Whether the run is over (complete, cancelled, failed, or the runner vanished).
    var isTerminal: Bool { ["complete", "cancelled", "failed", "stopped"].contains(snap.state) }
    /// Whether the current video's bar should be grey.
    var videoFinished: Bool { isTerminal || snap.fraction >= 0.999 }
    var isActive: Bool { snap.state == "running" && !cancelling }

    func elapsed(at now: Date) -> TimeInterval {
        guard snap.file_started_at > 0 else { return 0 }
        let end = pausedAt ?? now
        return max(0, end.timeIntervalSince1970 - snap.file_started_at - pausedTotal)
    }

    /// Remaining time for the current video, extrapolated from its weighted progress.
    func remaining(at now: Date) -> TimeInterval? {
        let e = elapsed(at: now)
        guard snap.fraction >= 0.02, snap.fraction < 0.999, e > 5 else { return nil }
        return e * (1 - snap.fraction) / snap.fraction
    }

    // MARK: Controls

    func pause() {
        guard isActive, !paused, signalTarget() else { return }
        send(SIGSTOP)
        paused = true
        pausedAt = Date()
    }

    func resume() {
        guard paused else { return }
        send(SIGCONT)
        if let at = pausedAt { pausedTotal += Date().timeIntervalSince(at) }
        pausedAt = nil
        paused = false
    }

    func cancel() {
        guard isActive || paused else { return }
        let until = Date().addingTimeInterval(6 * 3600).timeIntervalSince1970
        try? "\(until)".write(to: snoozePath, atomically: true, encoding: .utf8)
        cancelling = true
        if paused, let at = pausedAt { pausedTotal += Date().timeIntervalSince(at) }
        pausedAt = nil
        paused = false
        if options.demo { return }
        send(SIGCONT)  // a stopped process cannot handle SIGTERM
        if snap.pid > 1 { kill(snap.pid, SIGTERM) }
    }

    /// Never leave the runner frozen when the panel goes away.
    func releaseOnExit() {
        if paused { send(SIGCONT) }
    }

    private func signalTarget() -> Bool { options.demo || snap.pid > 1 }

    private func send(_ sig: Int32) {
        if options.demo { return }
        if snap.pgid > 1 && snap.pgid == snap.pid { killpg(snap.pgid, sig) }
        else if snap.pid > 1 { kill(snap.pid, sig) }
    }

    // MARK: Polling

    private func poll() {
        var next = options.demo ? demoSnapshot() : readFile()
        if let n = next {
            if n.file_started_at != lastFileStart {  // a new episode began
                lastFileStart = n.file_started_at
                pausedTotal = 0
                if paused { pausedAt = Date() }
            }
            if !options.demo { next = checkRunner(n) }
        } else if !options.demo, Date().timeIntervalSince(launched) > 20 {
            next = RunSnapshot(state: "stopped")
        }
        if let n = next, n != snap { snap = n }
        if isTerminal && finishedAt == nil { finishedAt = Date() }
    }

    private func readFile() -> RunSnapshot? {
        guard let data = try? Data(contentsOf: statePath) else { return nil }
        return try? JSONDecoder().decode(RunSnapshot.self, from: data)
    }

    /// Mark the run stopped when the runner process has died without saying so.
    private func checkRunner(_ n: RunSnapshot) -> RunSnapshot {
        guard n.state == "running", n.pid > 1 else { return n }
        if kill(n.pid, 0) != 0 && errno == ESRCH { deadPolls += 1 } else { deadPolls = 0 }
        if deadPolls >= 3 {
            var s = n
            s.state = "stopped"
            return s
        }
        return n
    }

    private func demoSnapshot() -> RunSnapshot {
        let t = Date().timeIntervalSince(launched)
        var s = RunSnapshot()
        s.state = options.demoState == "complete" ? "complete" : "running"
        s.total = 20
        s.completed = s.state == "complete" ? 20 : 3
        s.index = 18
        s.episode = "Episode 20"
        let f = options.demoState == "complete" ? 1.0
            : (options.demoFraction ?? (t.truncatingRemainder(dividingBy: 60) / 60))
        s.fraction = f
        if f < 0.31 { s.stage = "Find CRF"; s.detail = "CRF 24 → VMAF 95.3" }
        else { s.stage = "Encode"; s.detail = "36 fps · 1.6x" }
        s.file_started_at = launched.timeIntervalSince1970 - (options.demoFraction != nil ? 4 * 60 + 12 : 0)
        s.updated_at = Date().timeIntervalSince1970
        if cancelling { s.state = "cancelled" }
        return s
    }
}
