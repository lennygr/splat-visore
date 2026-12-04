import CoreGraphics
import Foundation
import simd

// Porting in Swift del modello lenti del Google Cardboard SDK (Apache License 2.0,
// https://github.com/googlevr/cardboard): lens_distortion.cc,
// polynomial_radial_distortion.cc, distortion_mesh.cc, sensors/neck_model.cc.
// Stessa matematica e stessi parametri del visore Cardboard V1; nessuna
// dipendenza C++/CocoaPods. La lettura del QR del visore arriverà dopo.

enum Eye: Int, CaseIterable {
    case left = 0
    case right = 1
}

/// Parametri fisici del visore (gli stessi campi del proto `DeviceParams` di Cardboard).
struct ViewerParams: Codable, Equatable {
    enum VerticalAlignment: Int, Codable {
        case bottom = 0, center = 1, top = 2
    }

    var interLensDistance: Float        // metri
    var trayToLensDistance: Float       // metri
    var screenToLensDistance: Float     // metri
    var fovHalfDegrees: [Float]         // esterno, interno, basso, alto (occhio sinistro)
    var distortionCoefficients: [Float]
    var verticalAlignment: VerticalAlignment

    /// Valori di `qrcode/cardboard_v1/cardboard_v1.h`.
    static let cardboardV1 = ViewerParams(
        interLensDistance: 0.06,
        trayToLensDistance: 0.035,
        screenToLensDistance: 0.042,
        fovHalfDegrees: [40, 40, 40, 40],
        distortionCoefficients: [0.441, 0.156],
        verticalAlignment: .bottom
    )
}

struct PolynomialRadialDistortion {
    let coefficients: [Float]

    func distortionFactor(_ rSquared: Float) -> Float {
        var rFactor: Float = 1
        var factor: Float = 1
        for k in coefficients {
            rFactor *= rSquared
            factor += k * rFactor
        }
        return factor
    }

    func distortRadius(_ r: Float) -> Float {
        r * distortionFactor(r * r)
    }

    func distort(_ p: SIMD2<Float>) -> SIMD2<Float> {
        p * distortionFactor(simd_length_squared(p))
    }

    /// Inversa con il metodo della secante, come nell'SDK.
    func distortInverse(_ p: SIMD2<Float>) -> SIMD2<Float> {
        let radius = simd_length(p)
        if abs(radius) < Float.ulpOfOne { return .zero }
        var r0 = radius / 2
        var r1 = radius / 3
        var dr0 = radius - distortRadius(r0)
        var iterations = 0
        while abs(r1 - r0) > 0.0001 && iterations < 100 {
            let dr1 = radius - distortRadius(r1)
            let r2 = r1 - dr1 * ((r1 - r0) / (dr1 - dr0))
            r0 = r1
            r1 = r2
            dr0 = dr1
            iterations += 1
        }
        return (r1 / radius) * p
    }
}

struct DistortionMesh {
    static let resolution = 40
    var positions: [SIMD2<Float>] = []   // NDC dello schermo intero
    var uvs: [SIMD2<Float>] = []         // uv della texture dell'occhio (v=0 in basso)
    var indices: [UInt32] = []           // triangle strip
}

struct CardboardLens {
    let params: ViewerParams
    let screenWidthMeters: Float
    let screenHeightMeters: Float
    let distortion: PolynomialRadialDistortion

    private struct ViewportParams {
        var width: Float
        var height: Float
        var xEyeOffset: Float
        var yEyeOffset: Float
    }

    private static let defaultBorderSizeMeters: Float = 0.003

    /// - Parameters:
    ///   - widthPixels/heightPixels: schermo in orizzontale (larghezza > altezza)
    ///   - dpi: densità del display (iPhone 17 Pro: 460, dalla tabella `resolutions.csv` dell'SDK)
    init(params: ViewerParams, widthPixels: Int, heightPixels: Int, dpi: Float) {
        self.params = params
        let metersPerInch: Float = 0.0254
        screenWidthMeters = Float(widthPixels) / dpi * metersPerInch
        screenHeightMeters = Float(heightPixels) / dpi * metersPerInch
        distortion = PolynomialRadialDistortion(coefficients: params.distortionCoefficients)
    }

    /// Spostamento dell'occhio rispetto al centro della testa (metri, asse x della testa).
    func eyeOffset(_ eye: Eye) -> Float {
        eye == .left ? -params.interLensDistance / 2 : params.interLensDistance / 2
    }

    /// Semi-angoli del campo visivo in radianti: (sinistra, destra, basso, alto).
    func fieldOfView(_ eye: Eye) -> SIMD4<Float> {
        let left = calculateFovLeftEye()
        if eye == .left { return left }
        return SIMD4(left[1], left[0], left[2], left[3])
    }

    func projection(_ eye: Eye, near: Float, far: Float) -> simd_float4x4 {
        let fov = fieldOfView(eye)
        return MatrixMath.perspective(tanLeft: tan(fov[0]), tanRight: tan(fov[1]),
                                      tanBottom: tan(fov[2]), tanTop: tan(fov[3]),
                                      near: near, far: far)
    }

    func mesh(_ eye: Eye) -> DistortionMesh {
        let (screen, texture) = viewportParameters(eye, fov: fieldOfView(eye))
        let n = DistortionMesh.resolution
        var mesh = DistortionMesh()
        mesh.positions.reserveCapacity(n * n)
        mesh.uvs.reserveCapacity(n * n)
        for row in 0..<n {
            for col in 0..<n {
                let uTexture = Float(col) / Float(n - 1)
                let vTexture = Float(row) / Float(n - 1)
                let pTexture = SIMD2<Float>(uTexture * texture.width - texture.xEyeOffset,
                                            vTexture * texture.height - texture.yEyeOffset)
                let pScreen = distortion.distortInverse(pTexture)
                let uScreen = (pScreen.x + screen.xEyeOffset) / screen.width
                let vScreen = (pScreen.y + screen.yEyeOffset) / screen.height
                mesh.positions.append(SIMD2(2 * uScreen - 1, 2 * vScreen - 1))
                mesh.uvs.append(SIMD2(uTexture, vTexture))
            }
        }
        // Indici triangle strip (stesso schema a serpentina dell'SDK)
        let indexCount = 2 * (n - 1) * n + (n - 2)
        var indices = [UInt32](repeating: 0, count: indexCount)
        var indexOffset = 0
        var vertexOffset = 0
        for row in 0..<(n - 1) {
            if row > 0 {
                indices[indexOffset] = indices[indexOffset - 1]
                indexOffset += 1
            }
            for col in 0..<n {
                if col > 0 {
                    if row % 2 == 0 { vertexOffset += 1 } else { vertexOffset -= 1 }
                }
                indices[indexOffset] = UInt32(vertexOffset); indexOffset += 1
                indices[indexOffset] = UInt32(vertexOffset + n); indexOffset += 1
            }
            vertexOffset += n
        }
        mesh.indices = indices
        return mesh
    }

    // MARK: - Privati (porting diretto)

    /// Centro della lente sullo schermo, come frazione (x da sinistra, y dall'alto).
    func lensCenterFraction(_ eye: Eye) -> CGPoint {
        let x = eye == .left
            ? (screenWidthMeters - params.interLensDistance) / 2
            : (screenWidthMeters + params.interLensDistance) / 2
        return CGPoint(x: CGFloat(x / screenWidthMeters),
                       y: CGFloat(1 - yEyeOffsetMeters() / screenHeightMeters))
    }

    private func yEyeOffsetMeters() -> Float {
        switch params.verticalAlignment {
        case .center:
            return screenHeightMeters / 2
        case .bottom:
            return params.trayToLensDistance - Self.defaultBorderSizeMeters
        case .top:
            return screenHeightMeters - params.trayToLensDistance - Self.defaultBorderSizeMeters
        }
    }

    private func calculateFovLeftEye() -> SIMD4<Float> {
        let deviceFov = params.fovHalfDegrees.map { $0 * .pi / 180 }
        let eyeToScreen = params.screenToLensDistance
        let outerDistance = (screenWidthMeters - params.interLensDistance) / 2
        let innerDistance = params.interLensDistance / 2
        let bottomDistance = yEyeOffsetMeters()
        let topDistance = screenHeightMeters - bottomDistance
        let outerAngle = atan(distortion.distort(SIMD2(outerDistance / eyeToScreen, 0)).x)
        let innerAngle = atan(distortion.distort(SIMD2(innerDistance / eyeToScreen, 0)).x)
        let bottomAngle = atan(distortion.distort(SIMD2(0, bottomDistance / eyeToScreen)).y)
        let topAngle = atan(distortion.distort(SIMD2(0, topDistance / eyeToScreen)).y)
        return SIMD4(min(outerAngle, deviceFov[0]),
                     min(innerAngle, deviceFov[1]),
                     min(bottomAngle, deviceFov[2]),
                     min(topAngle, deviceFov[3]))
    }

    private func viewportParameters(_ eye: Eye, fov: SIMD4<Float>) -> (ViewportParams, ViewportParams) {
        let d = params.screenToLensDistance
        let screen = ViewportParams(
            width: screenWidthMeters / d,
            height: screenHeightMeters / d,
            xEyeOffset: eye == .left
                ? ((screenWidthMeters - params.interLensDistance) / 2) / d
                : ((screenWidthMeters + params.interLensDistance) / 2) / d,
            yEyeOffset: yEyeOffsetMeters() / d)
        let texture = ViewportParams(
            width: tan(fov[0]) + tan(fov[1]),
            height: tan(fov[2]) + tan(fov[3]),
            xEyeOffset: tan(fov[0]),
            yEyeOffset: tan(fov[2]))
        return (screen, texture)
    }
}

/// Modello del collo di Cardboard (sensors/neck_model.cc): ruotando la testa,
/// gli occhi si spostano un po' perché ruotano attorno al collo, non al centro della testa.
enum NeckModel {
    static let verticalOffset: Float = 0.075     // metri, asse Y
    static let horizontalOffset: Float = -0.080  // metri, asse Z

    static func headPosition(for orientation: simd_quatf, factor: Float = 1) -> SIMD3<Float> {
        let clamped = min(max(factor, 0), 1)
        let offset = orientation.act(SIMD3(0, verticalOffset, horizontalOffset)) - SIMD3(0, verticalOffset, 0)
        return offset * clamped
    }
}
