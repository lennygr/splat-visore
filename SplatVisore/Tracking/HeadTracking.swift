import ARKit
import CoreMotion
import QuartzCore
import simd
import UIKit

/// Posa della testa nel mondo (metri reali, prima della scala della scena).
struct HeadPose {
    var orientation: simd_quatf     // testa -> mondo
    var position: SIMD3<Float>      // posizione del centro della testa nel mondo
}

/// Fonte della posa della testa. Fase 2: giroscopio (CoreMotion).
/// Fase 3: ARKit con la fotocamera posteriore scoperta (stessa interfaccia).
protocol HeadPoseProvider: AnyObject {
    var neckModelEnabled: Bool { get set }
    func start()
    func stop()
    func recenter()
    func currentPose(interfaceOrientation: UIInterfaceOrientation) -> HeadPose?
}

/// Rotazione dal giroscopio/accelerometro (sensor fusion di CoreMotion) + modello del collo.
final class MotionHeadTracker: HeadPoseProvider {
    private let motion = CMMotionManager()
    private var yawOffset: Float = 0
    private var needsRecenter = true
    var neckModelEnabled = true

    func start() {
        guard motion.isDeviceMotionAvailable, !motion.isDeviceMotionActive else { return }
        motion.deviceMotionUpdateInterval = 1.0 / 120.0
        // xArbitraryCorrectedZVertical: Z verticale (gravità), deriva corretta col magnetometro se disponibile.
        let frame: CMAttitudeReferenceFrame =
            CMMotionManager.availableAttitudeReferenceFrames().contains(.xArbitraryCorrectedZVertical)
            ? .xArbitraryCorrectedZVertical : .xArbitraryZVertical
        // Modalità "pull": leggiamo `deviceMotion` a ogni fotogramma.
        motion.startDeviceMotionUpdates(using: frame)
        needsRecenter = true
    }

    func stop() {
        motion.stopDeviceMotionUpdates()
    }

    func recenter() {
        needsRecenter = true
    }

    func currentPose(interfaceOrientation: UIInterfaceOrientation) -> HeadPose? {
        guard let attitude = motion.deviceMotion?.attitude else { return nil }
        let q = attitude.quaternion
        // Orientamento del dispositivo nel riferimento CoreMotion (Z in alto).
        let referenceFromDevice = simd_quatf(ix: Float(q.x), iy: Float(q.y), iz: Float(q.z), r: Float(q.w))
        // Riferimento CoreMotion (Z su) -> mondo del progetto (Y su, avanti = -Z).
        let worldFromReference = simd_quatf(angle: -.pi / 2, axis: SIMD3(1, 0, 0))
        let deviceFromHead = Self.deviceFromHead(interfaceOrientation)
        var worldFromHead = worldFromReference * referenceFromDevice * deviceFromHead

        // Ricentratura: lo sguardo attuale diventa "avanti" (-Z), mantenendo l'orizzonte.
        let forward = worldFromHead.act(SIMD3<Float>(0, 0, -1))
        let currentYaw = atan2(-forward.x, -forward.z)
        if needsRecenter {
            yawOffset = currentYaw
            needsRecenter = false
        }
        worldFromHead = simd_quatf(angle: -yawOffset, axis: SIMD3(0, 1, 0)) * worldFromHead
        worldFromHead = simd_normalize(worldFromHead)

        let position = neckModelEnabled ? NeckModel.headPosition(for: worldFromHead) : .zero
        return HeadPose(orientation: worldFromHead, position: position)
    }

    /// Assi della testa espressi negli assi del telefono, con il telefono in orizzontale nel visore.
    /// Assi del telefono: x verso il bordo destro (in verticale), y verso l'alto, z fuori dallo schermo.
    /// Assi della testa: x a destra, y in alto, z indietro (lo sguardo va verso -z, fuori dal retro del telefono).
    private static func deviceFromHead(_ orientation: UIInterfaceOrientation) -> simd_quatf {
        let xHead: SIMD3<Float>
        let yHead: SIMD3<Float>
        switch orientation {
        case .landscapeLeft:
            // Tasto laterale/USB-C a sinistra: la parte alta del telefono è a destra.
            xHead = SIMD3(0, 1, 0)
            yHead = SIMD3(-1, 0, 0)
        default:
            // .landscapeRight (e fallback): la parte alta del telefono è a sinistra.
            xHead = SIMD3(0, -1, 0)
            yHead = SIMD3(1, 0, 0)
        }
        let zHead = simd_cross(xHead, yHead)
        return simd_quatf(simd_float3x3(columns: (xHead, yHead, zHead)))
    }
}

/// 6 gradi di libertà con ARKit (fotocamera posteriore scoperta): rotazione e spostamenti reali.
/// Se ARKit non dà una posa (permesso negato, fotocamera coperta, avvio), si usa il giroscopio.
final class ARKitHeadTracker: HeadPoseProvider {
    static var isSupported: Bool { ARWorldTrackingConfiguration.isSupported }

    private let session = ARSession()
    private let fallback = MotionHeadTracker()
    private var yawOffset: Float = 0
    private var origin: SIMD3<Float> = .zero
    private var needsRecenter = true
    /// Distanza tra la fotocamera del telefono e il centro della testa (metri).
    private let cameraToHead: Float = 0.08

    /// Con ARKit la posizione è reale: il modello del collo vale solo per il ripiego col giroscopio.
    var neckModelEnabled: Bool {
        get { fallback.neckModelEnabled }
        set { fallback.neckModelEnabled = newValue }
    }

    func start() {
        fallback.start()
        let configuration = ARWorldTrackingConfiguration()
        configuration.worldAlignment = .gravity
        session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
        needsRecenter = true
    }

    func stop() {
        session.pause()
        fallback.stop()
    }

    /// Ultima immagine della fotocamera posteriore (per il gesto del pizzico).
    var latestImage: CVPixelBuffer? {
        session.currentFrame?.capturedImage
    }

    func recenter() {
        needsRecenter = true
        fallback.recenter()
    }

    func currentPose(interfaceOrientation: UIInterfaceOrientation) -> HeadPose? {
        guard let camera = session.currentFrame?.camera, camera.trackingState != .notAvailable else {
            return fallback.currentPose(interfaceOrientation: interfaceOrientation)
        }
        // Assi della fotocamera ARKit: x lungo il lato lungo verso il basso del telefono, z fuori dallo
        // schermo. Coincidono con gli assi della testa in .landscapeRight; in .landscapeLeft sono
        // ruotati di 180° attorno a z (vedi MotionHeadTracker.deviceFromHead).
        let t = camera.transform
        let worldFromCamera = simd_quatf(simd_float3x3(columns: (
            SIMD3(t.columns.0.x, t.columns.0.y, t.columns.0.z),
            SIMD3(t.columns.1.x, t.columns.1.y, t.columns.1.z),
            SIMD3(t.columns.2.x, t.columns.2.y, t.columns.2.z))))
        let cameraFromHead = interfaceOrientation == .landscapeLeft
            ? simd_quatf(angle: .pi, axis: SIMD3(0, 0, 1))
            : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        var worldFromHead = simd_normalize(worldFromCamera * cameraFromHead)

        // Il centro della testa sta dietro al telefono (+z della testa = indietro).
        let cameraPosition = SIMD3(t.columns.3.x, t.columns.3.y, t.columns.3.z)
        var position = cameraPosition + worldFromHead.act(SIMD3<Float>(0, 0, cameraToHead))

        // Ricentratura: dove sei ora diventa l'origine e lo sguardo attuale diventa "avanti".
        let forward = worldFromHead.act(SIMD3<Float>(0, 0, -1))
        let yaw = atan2(-forward.x, -forward.z)
        if needsRecenter {
            yawOffset = yaw
            origin = position
            needsRecenter = false
        }
        let unyaw = simd_quatf(angle: -yawOffset, axis: SIMD3(0, 1, 0))
        worldFromHead = simd_normalize(unyaw * worldFromHead)
        position = unyaw.act(position - origin)
        return HeadPose(orientation: worldFromHead, position: position)
    }
}

/// Camminata virtuale sopra qualsiasi tracciamento: finché `isWalking` è vero si avanza
/// nella direzione dello sguardo, in orizzontale. Ricentrare riporta al punto di partenza.
final class WalkingTracker: HeadPoseProvider {
    private let inner: HeadPoseProvider
    var isWalking = false
    /// Velocità di camminata in metri al secondo.
    var speed: Float = 0.8
    /// v15: zona percorribile del mondo (nil = nessun limite).
    var zone: WalkZone?
    /// Distanza (m) della testa fuori dalla zona percorribile, prima dell'arresto morbido.
    private(set) var outsideDistance: Float = 0
    private var offset: SIMD3<Float> = .zero
    private var lastTime: CFTimeInterval?

    init(inner: HeadPoseProvider) {
        self.inner = inner
    }

    var neckModelEnabled: Bool {
        get { inner.neckModelEnabled }
        set { inner.neckModelEnabled = newValue }
    }

    func start() {
        offset = .zero
        lastTime = nil
        inner.start()
    }

    func stop() {
        inner.stop()
    }

    func recenter() {
        offset = .zero
        inner.recenter()
    }

    func currentPose(interfaceOrientation: UIInterfaceOrientation) -> HeadPose? {
        guard var pose = inner.currentPose(interfaceOrientation: interfaceOrientation) else { return nil }
        let now = CACurrentMediaTime()
        let dt = lastTime.map { Float(min(now - $0, 0.1)) } ?? 0
        lastTime = now
        if isWalking {
            var forward = pose.orientation.act(SIMD3<Float>(0, 0, -1))
            forward.y = 0
            let length = simd_length(forward)
            if length > 1e-3 {
                let step = forward / length * speed * dt
                // Camminando non si esce dalla zona: il passo vale solo se non allontana dal bordo.
                if let zone {
                    let before = zone.nearest(x: pose.position.x + offset.x, z: pose.position.z + offset.z).outside
                    let after = zone.nearest(x: pose.position.x + offset.x + step.x,
                                             z: pose.position.z + offset.z + step.z).outside
                    if after <= max(before, 0) || after < 0.05 { offset += step }
                } else {
                    offset += step
                }
            }
        }
        pose.position += offset
        // Fuori dalla zona (spostamento reale): la posizione si ferma dolcemente al bordo
        // (al massimo 0,3 m oltre), e la nebbia si infittisce (StereoRenderer).
        if let zone {
            let nearest = zone.nearest(x: pose.position.x, z: pose.position.z)
            outsideDistance = nearest.outside
            if nearest.outside > 0 {
                let p = SIMD2<Float>(pose.position.x, pose.position.z)
                let direction = (p - nearest.point) / nearest.outside
                let soft = nearest.point + direction * (0.3 * tanh(nearest.outside / 0.3))
                pose.position.x = soft.x
                pose.position.z = soft.y
            }
        }
        return pose
    }
}
