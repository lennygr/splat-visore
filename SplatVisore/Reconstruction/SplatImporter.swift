import Foundation
import Metal
import MetalSplatter
import simd
import SplatIO

/// Importa scene già pronte da altre app (Sapling, Scaniverse, Postshot…): PLY, SPZ o .splat.
///
/// - I PLY di SHARP (riconosciuti dall'elemento "intrinsic" nell'intestazione) sono già in metri
///   e in coordinate della fotocamera: l'origine resta dov'era la fotocamera.
/// - Gli altri file vengono ricentrati sul punto mediano della scena.
/// - Convenzione: OpenCV (x destra, y giù, z avanti) -> progetto (y su, avanti = -z),
///   cioè una rotazione di 180° attorno a x. Se un file arriva già "y su", si disattiva.
/// - Scala del mondo ×10 (decimetri), come GaussianConversion: le covarianze sono Float16.
enum SplatImporter {
    struct Settings {
        /// Frazione di splat da tenere (meno splat = visore più fluido).
        var keepFraction: Float = 1
        /// Unità del mondo per metro.
        var worldScale: Float = 10
        /// Gira la scena da OpenCV (y giù) a y su.
        var flipFromOpenCV: Bool = true
    }

    struct Result {
        let buffer: MetalBuffer<EncodedSplatPoint>
        let isSharp: Bool
    }

    enum ImportError: LocalizedError {
        case unsupported(String)
        case empty

        var errorDescription: String? {
            switch self {
            case .unsupported(let ext):
                return "Formato \".\(ext)\" non supportato: usa un file PLY, SPZ o .splat."
            case .empty:
                return "Il file non contiene splat utilizzabili."
            }
        }
    }

    static func load(url: URL, settings: Settings, device: MTLDevice) async throws -> Result {
        let ext = url.pathExtension.lowercased()
        guard ["ply", "spz", "splat"].contains(ext) else { throw ImportError.unsupported(ext) }
        let isSharp = ext == "ply" && plyHeader(url).contains("element intrinsic")

        var points: [SplatPoint] = []
        for try await batch in try await AutodetectSceneReader(url).read() {
            points.append(contentsOf: batch)
        }
        guard !points.isEmpty else { throw ImportError.empty }

        let center = isSharp ? SIMD3<Float>.zero : medianPosition(points)
        let s = settings.worldScale
        let axes: SIMD3<Float> = settings.flipFromOpenCV ? SIMD3(1, -1, -1) : SIMD3(1, 1, 1)
        let flip = settings.flipFromOpenCV
            ? simd_quatf(angle: .pi, axis: SIMD3<Float>(1, 0, 0))
            : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        let keepPerThousand = Int((min(max(settings.keepFraction, 0.01), 1) * 1000).rounded())
        let minOpacity: Float = 1.0 / 255.0

        let buffer = try MetalBuffer<EncodedSplatPoint>(device: device, capacity: points.count)
        var written = 0
        for (i, p) in points.enumerated() {
            if i % 1000 >= keepPerThousand { continue }
            let opacity = p.opacity.asLinearFloat
            if !(opacity >= minOpacity) { continue }
            let length = simd_length(p.rotation.vector)
            if !(length > 1e-8) { continue }

            let rotation = flip * simd_quatf(vector: p.rotation.vector / length)
            buffer.values[written] = EncodedSplatPoint(position: axes * (p.position - center) * s,
                                                       colorSH0: p.color.sh0,
                                                       opacity: min(opacity, 1),
                                                       scale: p.scale.asLinearFloat * s,
                                                       rotation: rotation)
            written += 1
        }
        guard written > 0 else { throw ImportError.empty }
        buffer.count = written
        return Result(buffer: buffer, isSharp: isSharp)
    }

    /// Intestazione testuale del PLY (fino a "end_header").
    private static func plyHeader(_ url: URL) -> String {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return "" }
        defer { try? handle.close() }
        let data = (try? handle.read(upToCount: 8192)) ?? Data()
        let text = String(decoding: data, as: UTF8.self)
        if let end = text.range(of: "end_header") {
            return String(text[..<end.lowerBound])
        }
        return text
    }

    /// Mediana per asse, stimata su un campione (robusta ai punti sparsi lontano).
    private static func medianPosition(_ points: [SplatPoint]) -> SIMD3<Float> {
        let step = max(1, points.count / 100_000)
        var xs: [Float] = [], ys: [Float] = [], zs: [Float] = []
        var i = 0
        while i < points.count {
            let p = points[i].position
            xs.append(p.x); ys.append(p.y); zs.append(p.z)
            i += step
        }
        func median(_ v: inout [Float]) -> Float {
            v.sort()
            return v[v.count / 2]
        }
        return SIMD3(median(&xs), median(&ys), median(&zs))
    }
}
