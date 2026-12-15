import AVFoundation
import SwiftUI

/// Back camera with frames for the pipeline; reports a mean brightness for the covered/dark check.
final class CameraService: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    let session = AVCaptureSession()
    var onFrame: (@Sendable (CVPixelBuffer) -> Void)?
    /// Mean luma 0...1 of the last frame.
    private(set) var brightness: Double = 1
    private let queue = DispatchQueue(label: "camera")

    static var authorized: Bool { AVCaptureDevice.authorizationStatus(for: .video) == .authorized }

    /// Asks for permission if needed and starts the camera; false when there is no camera or no permission.
    func start() async -> Bool {
        guard await AVCaptureDevice.requestAccess(for: .video),
              let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: device) else { return false }
        session.beginConfiguration()
        session.sessionPreset = .vga640x480
        if session.inputs.isEmpty, session.canAddInput(input) { session.addInput(input) }
        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
        output.setSampleBufferDelegate(self, queue: queue)
        if session.outputs.isEmpty, session.canAddOutput(output) { session.addOutput(output) }
        session.commitConfiguration()
        queue.async { self.session.startRunning() }
        return true
    }

    func stop() { queue.async { self.session.stopRunning() } }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let px = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        CVPixelBufferLockBaseAddress(px, .readOnly)
        if let base = CVPixelBufferGetBaseAddressOfPlane(px, 0) {
            let w = CVPixelBufferGetWidthOfPlane(px, 0), h = CVPixelBufferGetHeightOfPlane(px, 0)
            let stride = CVPixelBufferGetBytesPerRowOfPlane(px, 0)
            let p = base.assumingMemoryBound(to: UInt8.self)
            var sum = 0, n = 0
            for y in Swift.stride(from: 0, to: h, by: 16) {
                for x in Swift.stride(from: 0, to: w, by: 16) { sum += Int(p[y * stride + x]); n += 1 }
            }
            brightness = Double(sum) / Double(max(n, 1)) / 255
        }
        CVPixelBufferUnlockBaseAddress(px, .readOnly)
        onFrame?(px)
    }
}

struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    func makeUIView(context: Context) -> PreviewView {
        let v = PreviewView()
        v.layer.session = session
        v.layer.videoGravity = .resizeAspectFill
        return v
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        override var layer: AVCaptureVideoPreviewLayer { super.layer as! AVCaptureVideoPreviewLayer }
    }
}
