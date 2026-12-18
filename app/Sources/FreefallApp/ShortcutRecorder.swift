import AppKit
import FreefallCore
import SwiftUI

/// Reference-held session so `NSEvent` monitors never capture stale SwiftUI
/// struct values and always clean up on dismiss.
@MainActor
private final class RecorderSession: ObservableObject {
    @Published var recording = false
    @Published var liveModifiers: Set<Shortcut.Modifier> = []
    @Published var problem: ShortcutRules.Conflict?

    private var monitor: Any?
    private var onRecordingChanged: ((Bool) -> Void)?

    func start(others: @escaping () -> [Shortcut], onSet: @escaping (Shortcut?) -> Void,
               onRecordingChanged: @escaping (Bool) -> Void) {
        stop()
        problem = nil
        liveModifiers = []
        recording = true
        self.onRecordingChanged = onRecordingChanged
        onRecordingChanged(true)
        // Ensure the Settings window is active and no button holds focus
        // (otherwise Space / Return can click "Cancel" instead of recording).
        NSApp.activate(ignoringOtherApps: true)
        NSApp.keyWindow?.makeFirstResponder(nil)
        monitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .flagsChanged]) { [weak self] e in
            guard let self, self.recording else { return e }
            let mods = Shortcut.modifiers(fromFlags: UInt64(e.modifierFlags.rawValue))
            if e.type == .flagsChanged {
                self.liveModifiers = mods
                return e
            }
            if e.isARepeat { return nil }
            let s = Shortcut(keyCode: e.keyCode, modifiers: mods)
            if s.keyCode == Shortcut.escapeKeyCode && s.modifiers.isEmpty {
                self.stop()
                return nil
            }
            let conflict = ShortcutRules.conflict(s, others: others())
            self.problem = conflict
            if conflict?.blocking == true {
                // Keep recording so the user can press a valid shortcut right away.
                self.liveModifiers = []
                return nil
            }
            onSet(s)
            self.stop()
            return nil  // the recorded keys go nowhere else
        }
    }

    func stop() {
        let wasRecording = recording
        recording = false
        liveModifiers = []
        if let m = monitor { NSEvent.removeMonitor(m) }
        monitor = nil
        if wasRecording { onRecordingChanged?(false) }
        onRecordingChanged = nil
    }

    deinit {
        if let m = monitor { NSEvent.removeMonitor(m) }
    }
}

/// Shows a shortcut and records a new one: press Change, then the keys.
/// Esc cancels. A shortcut macOS already uses is refused with the reason while
/// keeping recording active so you can press another combo immediately.
struct ShortcutRecorder: View {
    var current: Shortcut?
    /// The other Freefall shortcuts: a new one must differ from each.
    var others: [Shortcut?]
    var clearable: Bool
    /// Called with `true` while recording so the app pauses global hotkeys.
    var onRecordingChanged: (Bool) -> Void = { _ in }
    var onSet: (Shortcut?) -> Void

    @StateObject private var session = RecorderSession()

    private var capText: String {
        if session.recording {
            if !session.liveModifiers.isEmpty {
                return session.liveModifiers.sorted().map(\.symbol).joined() + "…"
            }
            return "Press keys"
        }
        return current?.display ?? "None"
    }

    var body: some View {
        VStack(alignment: .trailing, spacing: 4) {
            HStack(spacing: 6) {
                Keycap(text: capText)
                Button(session.recording ? "Cancel" : "Change") {
                    if session.recording {
                        session.stop()
                    } else {
                        session.start(others: { others.compactMap { $0 } },
                                      onSet: onSet,
                                      onRecordingChanged: onRecordingChanged)
                    }
                }
                if clearable, current != nil, !session.recording {
                    Button("Remove") {
                        session.problem = nil
                        onSet(nil)
                    }
                }
            }
            if let p = session.problem ?? current.flatMap({ ShortcutRules.conflict($0, others: others.compactMap { $0 }) }) {
                Text(p.message).font(T.caption).foregroundStyle(p.blocking ? P.cutaway : P.hold)
                    .multilineTextAlignment(.trailing).frame(maxWidth: 300, alignment: .trailing)
            }
        }
        .onDisappear { session.stop() }
    }
}
