import ARKit
import CoreImage
import ImageIO
import SceneKit
import SwiftUI

/// Uno scatto della cattura ambiente: colore, profondità LiDAR e posa della fotocamera.
/// L'immagine è nel verso nativo del sensore (orizzontale), 1036×784 (il doppio dell'ingresso di
/// Depth Anything), salvata in JPEG per non riempire la memoria con 150 scatti.
struct CapturedFrame: @unchecked Sendable {
    static let width = 1036
    static let height = 784

    let jpeg: Data
    /// Profondità LiDAR in metri (riga per riga) e confidenza 0–2; nil senza LiDAR.
    let lidar: [Float]?
    let confidence: [UInt8]?
    let lidarWidth: Int
    let lidarHeight: Int
    /// Intrinseci per l'immagine 1036×784: fx, fy, cx, cy in pixel.
    let fx: Float, fy: Float, cx: Float, cy: Float
    /// Fotocamera -> mondo ARKit (y su, metri). Assi fotocamera: x destra, y su, guarda verso -z.
    let worldFromCamera: simd_float4x4
}

/// Logica della cattura guidata: pallini 3D attorno al punto di partenza che si riempiono
/// quando li inquadri con il telefono fermo, più scatti automatici quando ti sposti.
@MainActor
final class CaptureModel: NSObject, ObservableObject, ARSessionDelegate {
    static let maxFrames = 150
    /// Pallini: ogni 30° in orizzontale, a tre altezze (-25°, 0°, +25°), a 1 m dal punto di partenza.
    private static let yawStep: Float = 30
    private static let pitches: [Float] = [-25, 0, 25]
    private static let dotDistance: Float = 1.0
    private static let aimTolerance: Float = 8 * .pi / 180
    private static let maxAngularSpeed: Float = 35 * .pi / 180   // rad/s per uno scatto nitido
    private static let maxLinearSpeed: Float = 0.5                // m/s

    @Published private(set) var frameCount = 0
    @Published private(set) var dotsFilled = 0
    @Published private(set) var message = "Muovi lentamente il telefono per avviare il tracciamento…"
    @Published private(set) var lidarAvailable = ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    let dotsTotal = Int(360 / CaptureModel.yawStep) * CaptureModel.pitches.count

    private(set) var frames: [CapturedFrame] = []
    private weak var sceneView: ARSCNView?
    private var dots: [(position: SIMD3<Float>, node: SCNNode, filled: Bool)] = []
    private var lastCaptureTime: TimeInterval = 0
    private var previous: (forward: SIMD3<Float>, position: SIMD3<Float>, time: TimeInterval)?
    private var captures: [(forward: SIMD3<Float>, position: SIMD3<Float>)] = []
    private var captureRequested = false
    private let ciContext = CIContext()

    func start(view: ARSCNView) {
        sceneView = view
        view.session.delegate = self
        let configuration = ARWorldTrackingConfiguration()
        configuration.worldAlignment = .gravity
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            configuration.frameSemantics.insert(.sceneDepth)
        }
        view.session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
        UIApplication.shared.isIdleTimerDisabled = true
    }

    func stop() {
        sceneView?.session.pause()
        UIApplication.shared.isIdleTimerDisabled = false
    }

    func requestCapture() {
        captureRequested = true
    }

    nonisolated func session(_ session: ARSession, didUpdate frame: ARFrame) {
        MainActor.assumeIsolated {
            self.handle(frame)
        }
    }

    private func handle(_ frame: ARFrame) {
        guard case .normal = frame.camera.trackingState else {
            if frames.isEmpty { message = "Muovi lentamente il telefono per avviare il tracciamento…" }
            return
        }
        let t = frame.camera.transform
        let position = SIMD3(t.columns.3.x, t.columns.3.y, t.columns.3.z)
        let forward = -simd_normalize(SIMD3(t.columns.2.x, t.columns.2.y, t.columns.2.z))
        if dots.isEmpty { placeDots(position: position, forward: forward) }

        // Velocità: si scatta solo con il telefono fermo (immagini nitide).
        var steady = false
        if let previous {
            let dt = Float(max(frame.timestamp - previous.time, 1e-3))
            let angle = acos(min(max(simd_dot(previous.forward, forward), -1), 1))
            steady = angle / dt < Self.maxAngularSpeed
                && simd_distance(previous.position, position) / dt < Self.maxLinearSpeed
        }
        previous = (forward, position, frame.timestamp)
        guard frames.count < Self.maxFrames else {
            message = "Raggiunto il massimo di \(Self.maxFrames) scatti: tocca Fine."
            return
        }

        if captureRequested {
            captureRequested = false
            capture(frame, forward: forward, position: position)
            return
        }
        guard steady, frame.timestamp - lastCaptureTime > 0.35 else { return }

        // 1) Pallino inquadrato?
        for i in dots.indices where !dots[i].filled {
            let toDot = simd_normalize(dots[i].position - position)
            if acos(min(max(simd_dot(toDot, forward), -1), 1)) < Self.aimTolerance {
                capture(frame, forward: forward, position: position)
                fill(i)
                return
            }
        }
        // 2) Punto di vista nuovo (ti sei spostato o guardi altrove rispetto agli scatti fatti).
        let novelty = captures.map { c -> Float in
            let angle = acos(min(max(simd_dot(c.forward, forward), -1), 1)) * 180 / .pi
            return simd_distance(c.position, position) / 0.5 + angle / 30
        }.min() ?? .infinity
        if !captures.isEmpty, novelty > 1 {
            capture(frame, forward: forward, position: position)
        }
    }

    private func placeDots(position: SIMD3<Float>, forward: SIMD3<Float>) {
        guard let root = sceneView?.scene.rootNode else { return }
        var horizontal = SIMD3(forward.x, 0, forward.z)
        if simd_length(horizontal) < 1e-3 { horizontal = SIMD3(0, 0, -1) }
        horizontal = simd_normalize(horizontal)
        for pitch in Self.pitches {
            var yaw: Float = 0
            while yaw < 360 {
                let h = simd_quatf(angle: yaw * .pi / 180, axis: SIMD3(0, 1, 0)).act(horizontal)
                let p = pitch * .pi / 180
                let direction = cos(p) * h + sin(p) * SIMD3<Float>(0, 1, 0)
                let dotPosition = position + direction * Self.dotDistance
                let sphere = SCNSphere(radius: 0.025)
                let material = SCNMaterial()
                material.diffuse.contents = UIColor.white.withAlphaComponent(0.85)
                material.lightingModel = .constant
                sphere.materials = [material]
                let node = SCNNode(geometry: sphere)
                node.simdPosition = dotPosition
                root.addChildNode(node)
                dots.append((dotPosition, node, false))
                yaw += Self.yawStep
            }
        }
        message = "Inquadra i pallini bianchi tenendo fermo il telefono. Poi cammina e guarda in giro."
    }

    private func fill(_ index: Int) {
        dots[index].filled = true
        dots[index].node.geometry?.firstMaterial?.diffuse.contents = UIColor.systemGreen
        dotsFilled = dots.filter(\.filled).count
    }

    private func capture(_ frame: ARFrame, forward: SIMD3<Float>, position: SIMD3<Float>) {
        let pixels = frame.capturedImage
        let w0 = Float(CVPixelBufferGetWidth(pixels))
        let h0 = Float(CVPixelBufferGetHeight(pixels))
        let sx = Float(CapturedFrame.width) / w0
        let sy = Float(CapturedFrame.height) / h0
        let scaled = CIImage(cvPixelBuffer: pixels)
            .transformed(by: CGAffineTransform(scaleX: CGFloat(sx), y: CGFloat(sy)))
            .cropped(to: CGRect(x: 0, y: 0, width: CapturedFrame.width, height: CapturedFrame.height))
        let quality = [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.9]
        guard let sRGB = CGColorSpace(name: CGColorSpace.sRGB),
              let jpeg = ciContext.jpegRepresentation(of: scaled, colorSpace: sRGB, options: quality) else { return }

        var lidar: [Float]?
        var confidence: [UInt8]?
        var lw = 0, lh = 0
        if let depth = frame.sceneDepth {
            let (values, w, h) = Self.copyFloats(depth.depthMap)
            lidar = values
            lw = w
            lh = h
            if let map = depth.confidenceMap { confidence = Self.copyBytes(map) }
        }

        let k = frame.camera.intrinsics
        frames.append(CapturedFrame(jpeg: jpeg, lidar: lidar, confidence: confidence,
                                    lidarWidth: lw, lidarHeight: lh,
                                    fx: k[0][0] * sx, fy: k[1][1] * sy,
                                    cx: k[2][0] * sx, cy: k[2][1] * sy,
                                    worldFromCamera: frame.camera.transform))
        captures.append((forward, position))
        lastCaptureTime = frame.timestamp
        frameCount = frames.count
    }

    private static func copyFloats(_ buffer: CVPixelBuffer) -> ([Float], Int, Int) {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let w = CVPixelBufferGetWidth(buffer)
        let h = CVPixelBufferGetHeight(buffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        var values = [Float](repeating: 0, count: w * h)
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return (values, w, h) }
        for y in 0..<h {
            let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float32.self)
            for x in 0..<w { values[y * w + x] = row[x] }
        }
        return (values, w, h)
    }

    private static func copyBytes(_ buffer: CVPixelBuffer) -> [UInt8] {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let w = CVPixelBufferGetWidth(buffer)
        let h = CVPixelBufferGetHeight(buffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        var values = [UInt8](repeating: 0, count: w * h)
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return values }
        for y in 0..<h {
            let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: UInt8.self)
            for x in 0..<w { values[y * w + x] = row[x] }
        }
        return values
    }
}

/// Vista della fotocamera con i pallini (ARKit + SceneKit).
private struct CaptureARView: UIViewRepresentable {
    let model: CaptureModel

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.automaticallyUpdatesLighting = false
        view.rendersCameraGrain = false
        model.start(view: view)
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {}

    static func dismantleUIView(_ uiView: ARSCNView, coordinator: ()) {
        uiView.session.pause()
    }
}

/// Schermata di cattura: fotocamera, contatori, Annulla / Scatta / Fine.
struct CaptureScreen: View {
    let onFinish: ([CapturedFrame]) -> Void
    let onCancel: () -> Void
    @StateObject private var model = CaptureModel()

    var body: some View {
        ZStack {
            CaptureARView(model: model)
                .ignoresSafeArea()
            VStack(spacing: 8) {
                VStack(spacing: 4) {
                    Text("Scatti \(model.frameCount)/\(CaptureModel.maxFrames) · Pallini \(model.dotsFilled)/\(model.dotsTotal)")
                        .font(.headline.monospacedDigit())
                    Text(model.lidarAvailable
                         ? model.message
                         : "Questo iPhone non ha il LiDAR: per ora la cattura ambiente funziona solo con il LiDAR.")
                        .font(.caption)
                        .multilineTextAlignment(.center)
                }
                .padding(10)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                .padding(.top, 8)
                Spacer()
                HStack(spacing: 16) {
                    Button("Annulla", role: .cancel) {
                        model.stop()
                        onCancel()
                    }
                    .buttonStyle(.bordered)
                    Button {
                        model.requestCapture()
                    } label: {
                        Label("Scatta", systemImage: "camera.circle.fill")
                    }
                    .buttonStyle(.bordered)
                    .disabled(!model.lidarAvailable)
                    Button("Fine") {
                        model.stop()
                        onFinish(model.frames)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(model.frameCount < 3)
                }
                .padding(.bottom, 24)
            }
            .padding(.horizontal)
        }
        .background(Color.black)
    }
}
