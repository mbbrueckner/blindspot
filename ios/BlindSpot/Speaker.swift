import AVFoundation
import SwiftUI

/// Rare spoken messages: VoiceOver announcement when VoiceOver is on, else the system voice.
@MainActor
final class Speaker {
    private let synth = AVSpeechSynthesizer()

    func say(_ text: String) {
        if UIAccessibility.isVoiceOverRunning {
            AccessibilityNotification.Announcement(text).post()
        } else {
            synth.speak(AVSpeechUtterance(string: text))
        }
    }
}
