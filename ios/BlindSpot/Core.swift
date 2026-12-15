import CoreVideo
import Foundation

/// Mirrors `blindspot.core.Alert`: the nearest-obstacle warning of one frame.
enum Direction: Int, CaseIterable {
    case left, center, right

    var spoken: String {
        switch self {
        case .left: "left"
        case .center: "ahead"
        case .right: "right"
        }
    }
}

struct Alert: Equatable {
    var direction: Direction
    var distanceM: Double
}

/// Interface of the later C++ core: frame in, alerts out.
/// shortcut: takes the raw camera frame, the real core also needs a depth map from Core ML, add that step then.
protocol AlertSource: AnyObject {
    func alerts(for frame: CVPixelBuffer?, cameraHeightM: Double, warnRangeM: Double) -> [Alert]
}

/// Device default until the C++ core exists: never warns.
final class NullAlertSource: AlertSource {
    func alerts(for frame: CVPixelBuffer?, cameraHeightM: Double, warnRangeM: Double) -> [Alert] { [] }
}

/// Scripted obstacle that walks across the view, for the simulator and for testing the sound.
final class DemoAlertSource: AlertSource {
    private let start = Date()
    private let steps: [(Double, Direction, Double)] = [
        (0, .left, 4.5), (3, .left, 2.5), (6, .center, 1.5), (9, .center, 0.6),
        (12, .right, 2.0), (15, .right, 4.0),
    ]

    func alerts(for frame: CVPixelBuffer?, cameraHeightM: Double, warnRangeM: Double) -> [Alert] {
        let t = Date().timeIntervalSince(start).truncatingRemainder(dividingBy: 18)
        guard t < 17, let s = steps.last(where: { $0.0 <= t }), s.2 <= warnRangeM else { return [] }
        return [Alert(direction: s.1, distanceM: s.2)]
    }
}
