import AppKit
import SwiftUI
import Testing
@testable import FreefallClient

/// Regression (#210): a SwiftUI timeline can still render a frame whose
/// timestamp predates a newly received reply. On the affected build the
/// typing animation passed a negative count to `String.prefix` and the app
/// died; `Bubble.visible(at:)` is clamped at 0 now, and this keeps it so.

@Test func sayBubbleBeforeItsStartShowsNothing() {
    let b = BuddyModel.Bubble(text: "Working on it", style: .say, start: 100.0)
    #expect(b.visible(at: 99.9) == 0)
    #expect(String(b.text.prefix(b.visible(at: 99.9))) == "")
    #expect(b.opacity(at: 99.9) == 1)
    #expect(!b.expired(at: 99.9))
}

@Test func sayBubbleTypesOnThenExpires() {
    let b = BuddyModel.Bubble(text: "Done already", style: .say, start: 100.0)
    #expect(b.visible(at: 100.0) == 0)
    #expect(b.visible(at: 100.0 + 1.0) == b.text.count)
    #expect(!b.expired(at: 100.0))
    #expect(b.expired(at: 100.0 + 30))
}

@Test func transcriptBubbleShowsItsWholeTextBeforeStart() {
    let b = BuddyModel.Bubble(text: "open Chrome", style: .transcript, start: 100.0)
    #expect(b.visible(at: 99.0) == b.text.count)
}

@MainActor
@Test func speechBubbleRendersAFrameBeforeTheReplyStarted() {
    let b = BuddyModel.Bubble(text: "I typed hello", style: .say, start: 100.0)
    let view = SpeechBubble(bubble: b, time: 99.0, tailOnLeft: true)
    _ = view.body
    let host = NSHostingView(rootView: view)
    host.layoutSubtreeIfNeeded()
}
