import Foundation
import Observation

@MainActor @Observable
final class Settings {
    static let heightRange = 80...180
    static let warnRanges: [Double] = [2, 3, 5]

    var onboarded: Bool { didSet { store.set(onboarded, forKey: "onboarded") } }
    var cameraHeightCm: Int { didSet { store.set(cameraHeightCm, forKey: "cameraHeightCm") } }
    var warnRangeM: Double { didSet { store.set(warnRangeM, forKey: "warnRangeM") } }
    /// Scripted alerts instead of the real pipeline; also the only mode without a camera (simulator).
    var demoMode: Bool { didSet { store.set(demoMode, forKey: "demoMode") } }

    private let store = UserDefaults.standard

    init() {
        #if targetEnvironment(simulator)
        let demoDefault = true
        #else
        let demoDefault = false
        #endif
        store.register(defaults: ["cameraHeightCm": 130, "warnRangeM": 3.0, "demoMode": demoDefault])
        onboarded = store.bool(forKey: "onboarded")
        cameraHeightCm = store.integer(forKey: "cameraHeightCm")
        warnRangeM = store.double(forKey: "warnRangeM")
        demoMode = store.bool(forKey: "demoMode")
    }
}
