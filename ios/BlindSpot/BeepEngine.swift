import AVFoundation

/// Swift port of `blindspot.audio.beeps`: constant-power panning, distance as beep rate.
struct AudioConfig {
    var sampleRate = 44100.0
    var toneHz = 880.0
    var beepS = 0.06
    var fadeS = 0.005
    var volume = 0.5
    var nearM = 0.5
    var farM = 5.0
    var minIntervalS = 0.12
    var maxIntervalS = 1.0
}

func beepInterval(distanceM: Double, cfg: AudioConfig = AudioConfig()) -> Double {
    let d = min(max(distanceM, cfg.nearM), cfg.farM)
    let frac = (d - cfg.nearM) / (cfg.farM - cfg.nearM)
    return max(cfg.beepS, cfg.minIntervalS + frac * (cfg.maxIntervalS - cfg.minIntervalS))
}

func panGains(_ direction: Direction) -> (left: Float, right: Float) {
    let theta = Double(direction.rawValue) * .pi / 4 // pan -1, 0, 1 -> (pan + 1) * pi / 4
    return (Float(cos(theta)), Float(sin(theta)))
}

/// Plays single stereo beeps and a quiet heartbeat; the caller decides when (see `DetectionSession`).
@MainActor
final class BeepEngine {
    private let cfg = AudioConfig()
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let format: AVAudioFormat
    private var beeps: [Direction: AVAudioPCMBuffer] = [:]
    private let heartbeatBuffer: AVAudioPCMBuffer

    init() {
        format = AVAudioFormat(standardFormatWithSampleRate: cfg.sampleRate, channels: 2)!
        for d in Direction.allCases {
            let g = panGains(d)
            beeps[d] = Self.tone(format, cfg.sampleRate, cfg.toneHz, cfg.beepS, cfg.fadeS, cfg.volume, g.left, g.right)
        }
        heartbeatBuffer = Self.tone(format, cfg.sampleRate, 220, 0.12, 0.03, 0.08, 0.707, 0.707)
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
    }

    func start() throws {
        let s = AVAudioSession.sharedInstance()
        // mixWithOthers keeps VoiceOver speech and ambient sound; whether the tone stays audible is untested (open question 4).
        try s.setCategory(.playback, mode: .default, options: [.mixWithOthers])
        try s.setActive(true)
        try engine.start()
        player.play()
    }

    func stop() {
        player.stop()
        engine.stop()
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    func play(_ alert: Alert) { player.scheduleBuffer(beeps[alert.direction]!, completionHandler: nil) }
    func heartbeat() { player.scheduleBuffer(heartbeatBuffer, completionHandler: nil) }

    private static func tone(_ format: AVAudioFormat, _ rate: Double, _ hz: Double, _ length: Double,
                             _ fade: Double, _ volume: Double, _ gl: Float, _ gr: Float) -> AVAudioPCMBuffer {
        let n = AVAudioFrameCount(max(1, (length * rate).rounded()))
        let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: n)!
        buf.frameLength = n
        let fadeN = max(1, Int(fade * rate))
        for i in 0..<Int(n) {
            let env = min(1, Double(i) / Double(fadeN), Double(Int(n) - 1 - i) / Double(fadeN))
            let v = Float(volume * env * sin(2 * .pi * hz * Double(i) / rate))
            buf.floatChannelData![0][i] = v * gl
            buf.floatChannelData![1][i] = v * gr
        }
        return buf
    }
}
