import CoreMotion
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
