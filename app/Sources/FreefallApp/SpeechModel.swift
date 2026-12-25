import Foundation
import FreefallClient
import FreefallCore
import SwiftUI

/// The on-device speech models: asks the brain's `speech-model` command to
/// check, download or remove them, one at a time, and follows its output.
/// The states live in `SpeechInstall` (FreefallCore), which is tested.
/// Used by Settings > Voice and by the Voice step of onboarding.
final class SpeechModels: ObservableObject {
    @Published private(set) var flow = SpeechInstall()
    @Published var available = true
    @Published var needsRuntime = false  // this brain has no local-stt extra: nothing to download into
    @Published private(set) var removing: String?  // the model being removed
    @Published private(set) var removalErrors: [String: String] = [:]  // why the last remove failed, by model
    private var process: Process?
    /// The brain's command line for `speech-model ...`; a fake tool in tests.
    var tool: ([String]) throws -> (executable: String, arguments: [String]) = {
        let c = try BrainProcess.tool($0)
        return (c.executable, c.arguments)
    }

    init(preview: SpeechInstall? = nil) {
        if let preview { flow = preview }
    }

    func state(_ id: String) -> SpeechModelState { flow.state(id) }
    /// The model being downloaded or removed.
    var working: String? { flow.working ?? removing }

    func refresh() {
        needsRuntime = false
        run(["status"]) { [weak self] line in
            if line == "unavailable" { self?.available = false }
            if line == "needs-runtime" { self?.needsRuntime = true }
            if LocalSpeechModel.status(line: line) != nil { self?.available = true; self?.flow.status(line: line) }
        } end: { _ in }
    }

    /// Downloads one model (only when the user picked it); `done` gets it once ready.
    func install(_ id: String, then done: @escaping () -> Void) {
        guard process == nil, flow.begin(id) else { return }
        removalErrors[id] = nil
        run(["install", id]) { [weak self] line in
            self?.flow.install(line: line)
        } end: { [weak self] _ in
            if self?.flow.ended() == id { done() }
        }
    }

    func remove(_ id: String) {
        guard process == nil, working == nil else { return }
        removing = id
        removalErrors[id] = nil
        var output: [String] = []
        run(["remove", id]) { output.append($0) } end: { [weak self] ok in
            self?.removing = nil
            if let why = SpeechModelState.removalError(succeeded: ok, output: output) {
                // Files may remain: show why, and re-read what is really on disk.
                self?.removalErrors[id] = why
                self?.refresh()
            } else {
                self?.flow.removed(id)
            }
        }
    }

    func cancel() {
        process?.terminate()
        process = nil
        removing = nil
        flow.cancel()
    }

    /// Runs the tool off the main thread; `line` and `end` come on it, and
    /// not at all once cancelled.
    private func run(_ action: [String], line: @escaping (String) -> Void, end: @escaping (Bool) -> Void) {
        guard process == nil else { return }
        guard let cmd = try? tool(["speech-model"] + action) else {
            available = false
            return end(false)
        }
        let p = Process(), out = Pipe()
        p.executableURL = URL(fileURLWithPath: cmd.executable)
        p.arguments = cmd.arguments
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        p.standardInput = FileHandle.nullDevice
        process = p
        func onMain(_ f: @escaping () -> Void) {
            DispatchQueue.main.async { [weak self] in if self?.process === p { f() } }
        }
        DispatchQueue.global().async { [weak self] in
            var ok = false
            if (try? p.run()) != nil {
                var buffer = Data()
                while let d = PipeRead.wait(out.fileHandleForReading) {  // not availableData: it raises on EAGAIN (#591)
                    buffer.append(d)
                    while let nl = buffer.firstIndex(of: 10) {
                        let text = String(decoding: buffer[..<nl], as: UTF8.self)
                        buffer.removeSubrange(...nl)
                        onMain { line(text) }
                    }
                }
                p.waitUntilExit()
                ok = p.terminationStatus == 0
            }
            onMain {
                self?.process = nil
                end(ok)
            }
        }
    }
}

/// Settings > Voice: speech recognition picker + on-device model downloads,
/// grouped together so selecting and managing models stay in one place.
struct SpeechRecognitionSection: View {
    @ObservedObject var state: AppState
    var openKeySetup: (String) -> Void = { _ in }
    @StateObject private var models = SpeechModels()

    var body: some View {
        Picker("Speech recognition", selection: $state.speechModel) {
            Text("Cloud (OpenAI · recommended)").tag("")
            ForEach(LocalSpeechModel.all.filter { models.state($0.id) == .ready || $0.id == state.speechModel }) {
                Text($0.name + " (on this Mac)").tag($0.id)
            }
        }
        if state.speechModel.isEmpty {
            HStack(spacing: 6) {
                let hasKey = state.keyIsSaved("OPENAI_API_KEY")
                Image(systemName: hasKey ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                    .font(.system(size: 11))
                    .foregroundStyle(hasKey ? P.landed : P.hold)
                Text(hasKey
                     ? "Cloud speech uses your OpenAI key (fast, supports English & Vietnamese)."
                     : "No OPENAI_API_KEY saved: push-to-talk falls back to a downloaded on-device model or Apple speech.")
                    .font(T.callout).foregroundStyle(P.ink2)
                    .fixedSize(horizontal: false, vertical: true)
                if !hasKey {
                    Spacer(minLength: 4)
                    Button("Add key") { openKeySetup("OPENAI_API_KEY") }.buttonStyle(LinkButton())
                }
            }
        } else {
            localModelNotice
        }
        VStack(alignment: .leading, spacing: 8) {
            Text("On-device speech models (Hugging Face ONNX · CPU)").font(T.label).foregroundStyle(P.ink2)
                .padding(.top, 4)
            if models.available {
                if models.needsRuntime {
                    Text("On-device speech is not part of this brain. Freefall.dmg includes it; for a source install with Python 3.12 or 3.13, run in the Freefall folder: make app")
                        .font(T.callout).foregroundStyle(P.ink2)
                }
                ForEach(LocalSpeechModel.all) { row($0) }
            } else {
                Text("On-device speech needs Python 3.12 or 3.13. Install Python 3.13, delete the .venv folder in the Freefall folder, then run: make app")
                    .font(T.callout).foregroundStyle(P.ink2)
            }
        }
        .onAppear { models.refresh() }
    }

    @ViewBuilder
    private var localModelNotice: some View {
        let picked = LocalSpeechModel.named(state.speechModel)
        let viMismatch = state.voiceLanguage == "vi" && picked?.supportsVietnamese == false
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .top, spacing: 6) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.system(size: 11)).foregroundStyle(P.hold).padding(.top, 2)
                Text(viMismatch
                     ? "\(picked?.name ?? "This model") does not support Vietnamese. Switch to Whisper Turbo (or Cloud) for Vietnamese."
                     : "On-device speech runs on CPU (more latency & RAM than Cloud; Parakeet v3 is English/EU only, Whisper supports Vietnamese)."
                        + (LiveProviders.isLocal(state.liveProvider)
                           ? ""
                           : " Cloud Live stays off while this is active — switch Live backend above to Local hands-free if you want Live."))
                    .font(T.callout).foregroundStyle(P.ink2)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    func row(_ m: LocalSpeechModel) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 8) {
                Text(m.name).font(T.body)
                Text(m.size).font(T.caption).foregroundStyle(P.ink3)
                if !m.languageBadge.isEmpty {
                    Text(m.languageBadge).font(T.caption).foregroundStyle(m.supportsVietnamese ? P.canopy : P.ink3)
                }
                Spacer()
                switch models.state(m.id) {
                case .checking, .unavailable: ProgressView().controlSize(.small)
                case .missing, .failed:
                    Button("Download") { models.install(m.id) { state.speechModel = m.id } }
                        .disabled(models.working != nil || models.needsRuntime)
                case .downloading(let p):
                    ProgressView(value: p).frame(width: 110)
                    Text("\(Int(p * 100)) %").font(T.mono.monospacedDigit()).foregroundStyle(P.ink2)
                    Button("Cancel") { models.cancel() }
                case .ready:
                    if state.speechModel == m.id {
                        Text("In use").font(T.caption).foregroundStyle(P.landed)
                    } else {
                        Button("Use") { state.speechModel = m.id }.buttonStyle(LinkButton())
                    }
                    Button("Remove") {
                        if state.speechModel == m.id { state.speechModel = "" }
                        models.remove(m.id)
                    }
                    .disabled(models.working != nil)
                }
            }
            Text(m.note).font(T.caption).foregroundStyle(P.ink2)
            if case .failed(let why) = models.state(m.id) { Text(why).font(T.callout).foregroundStyle(.red) }
            if let why = models.removalErrors[m.id] { Text(why).font(T.callout).foregroundStyle(.red) }
        }
        .padding(.vertical, 2)
    }
}
