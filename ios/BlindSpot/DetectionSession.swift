import AVFoundation
import CoreMotion
import MediaPlayer
import Observation
import UIKit

enum Fault: Equatable {
    case cameraUnavailable, coveredOrDark, tilted, overheating, lowBattery, interrupted, audioFailed

    var message: String {
        switch self {
        case .cameraUnavailable: "Camera not available. Check the camera permission."
        case .coveredOrDark: "Camera covered or too dark."
        case .tilted: "Phone is tilted. Hold it upright."
        case .overheating: "Phone is too hot. Blind Spot may be unreliable."
        case .lowBattery: "Battery low."
        case .interrupted: "Interrupted. Blind Spot is paused."
        case .audioFailed: "Sound output failed."
        }
    }
}

/// Owns one run of the app: camera, alert source, sound, fault checks and the spoken messages.
@MainActor @Observable
final class DetectionSession {
    enum State { case idle, running, paused }

    private(set) var state: State = .idle
    private(set) var fault: Fault?
    private(set) var alert: Alert?
    private(set) var latencyMs: Double = 0
    let camera = CameraService()

    private let settings: Settings
    private let beeps = BeepEngine()
    private let speaker = Speaker()
    private let motion = CMMotionManager()
    private var source: AlertSource = NullAlertSource()
    private var tasks: [Task<Void, Never>] = []
    private var lastSpoken: [Fault: Date] = [:]

    init(settings: Settings) {
        self.settings = settings
        setUpRemoteCommands()
        NotificationCenter.default.addObserver(forName: AVAudioSession.interruptionNotification, object: nil, queue: .main) { [weak self] n in
            let type = n.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            let opts = AVAudioSession.InterruptionOptions(rawValue: n.userInfo?[AVAudioSessionInterruptionOptionKey] as? UInt ?? 0)
            MainActor.assumeIsolated {
                if type == AVAudioSession.InterruptionType.began.rawValue {
                    if self?.state == .running { self?.pause(fault: .interrupted) }
                } else if opts.contains(.shouldResume), self?.fault == .interrupted {
                    self?.resume()
                }
            }
        }
    }

    var isActive: Bool { state != .idle }

    func start() {
        guard state == .idle else { return }
        do { try beeps.start() } catch { fault = .audioFailed }
        source = settings.demoMode ? DemoAlertSource() : NullAlertSource()
        UIApplication.shared.isIdleTimerDisabled = true // the camera stops in the background, so stay in front
        UIDevice.current.isBatteryMonitoringEnabled = true
        state = .running
        fault = nil
        setNowPlaying(true)
        speaker.say("Blind Spot active")
        tasks = [Task { await self.beepLoop() }, Task { await self.checkLoop() }]
        if !settings.demoMode { Task { await self.startCamera() } }
        if motion.isDeviceMotionAvailable { motion.startDeviceMotionUpdates() }
    }

    func stop() {
        guard state != .idle else { return }
        tasks.forEach { $0.cancel() }
        tasks = []
        camera.onFrame = nil
        camera.stop()
        motion.stopDeviceMotionUpdates()
        beeps.stop()
        UIApplication.shared.isIdleTimerDisabled = false
        setNowPlaying(false)
        state = .idle
        alert = nil
        fault = nil
        speaker.say("Blind Spot stopped")
    }

    /// Main action: stop while running, resume while paused, start when idle.
    func magicTap() {
        switch state {
        case .idle: start()
        case .running: stop()
        case .paused: resume()
        }
    }

    func togglePause() {
        if state == .running { pause(fault: nil) } else if state == .paused { resume() }
    }

    private func pause(fault: Fault?) {
        state = .paused
        alert = nil
        if let fault { raise(fault) } else { speaker.say("Paused") }
    }

    private func resume() {
        do { try beeps.start() } catch { raise(.audioFailed); return }
        state = .running
        fault = nil
        speaker.say("Resumed")
    }

    private func startCamera() async {
        camera.onFrame = { [weak self] px in
            Task { @MainActor in self?.process(px) }
        }
        if await camera.start() == false { raise(.cameraUnavailable) }
    }

    private func process(_ frame: CVPixelBuffer?) {
        guard state == .running else { return }
        let t0 = CACurrentMediaTime()
        let found = source.alerts(for: frame, cameraHeightM: Double(settings.cameraHeightCm) / 100, warnRangeM: settings.warnRangeM)
        latencyMs = (CACurrentMediaTime() - t0) * 1000
        alert = found.min { $0.distanceM < $1.distanceM }
    }

    /// Faults are spoken at most every 20 s each; the screen shows the current one.
    private func raise(_ f: Fault) {
        fault = f
        if lastSpoken[f].map({ Date().timeIntervalSince($0) > 20 }) ?? true {
            lastSpoken[f] = Date()
            speaker.say(f.message)
        }
    }

    private func currentFault() -> Fault? {
        if ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue { return .overheating }
        let dev = UIDevice.current
        if dev.batteryLevel >= 0, dev.batteryLevel < 0.15, dev.batteryState != .charging { return .lowBattery }
        if let g = motion.deviceMotion?.gravity, abs(asin(max(-1, min(1, g.z)))) > 25 * .pi / 180 { return .tilted }
        if !settings.demoMode, camera.session.isRunning, camera.brightness < 0.05 { return .coveredOrDark }
        return nil
    }

    private func checkLoop() async {
        while !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(100))
            if settings.demoMode { process(nil) }
            if state == .running {
                if let f = currentFault() { raise(f) } else if fault != .cameraUnavailable { fault = nil }
            }
        }
    }

    /// Nearest alert as beeps at its rate; a quiet heartbeat every 4 s while nothing is in range, so silence never means "broken".
    private func beepLoop() async {
        var quietFor = 0.0
        while !Task.isCancelled {
            if state == .running, let a = alert {
                beeps.play(a)
                quietFor = 0
                try? await Task.sleep(for: .seconds(beepInterval(distanceM: a.distanceM)))
            } else {
                try? await Task.sleep(for: .milliseconds(50))
                quietFor += 0.05
                if state == .running, quietFor >= 4 { beeps.heartbeat(); quietFor = 0 }
            }
        }
    }

    /// The headphone button only reaches an app that is the active Now Playing app.
    private func setNowPlaying(_ on: Bool) {
        let c = MPNowPlayingInfoCenter.default()
        c.nowPlayingInfo = on ? [MPMediaItemPropertyTitle: "Blind Spot", MPNowPlayingInfoPropertyPlaybackRate: 1.0] : nil
        c.playbackState = on ? .playing : .stopped
    }

    // Headphone button: pause and resume.
    private func setUpRemoteCommands() {
        let c = MPRemoteCommandCenter.shared()
        for cmd in [c.togglePlayPauseCommand, c.playCommand, c.pauseCommand] {
            cmd.addTarget { [weak self] _ in
                Task { @MainActor in self?.togglePause() }
                return .success
            }
        }
    }
}
