import Foundation
import Metal
import MetalSplatter
import simd
import SplatIO

/// Converte l'uscita di SHARP negli splat di MetalSplatter.
///
/// Passaggi (verificati contro ml-sharp: predict.py + utils/gaussians.py):
/// 1. Unproiezione NDC -> metri: è una scala diagonale diag(W/2f, H/2f, 1)
///    (inversa di ndc_matrix · K ridimensionata a 1536). Lo script sharp.swift
///    di Sharp-coreml salta questo passaggio: qui lo applichiamo.
/// 2. Da OpenCV (x destra, y giù, z avanti) al mondo del progetto (y su, avanti = -z).
/// 3. Scala del mondo ×10 (decimetri): le covarianze di MetalSplatter sono Float16,
///    e in metri quelle degli splat più piccoli finirebbero sotto la precisione minima.
/// La covarianza trasformata è L Σ Lᵀ con L diagonale; la passiamo a MetalSplatter
/// con l'inizializzatore aggiunto nel nostro fork (niente decomposizione).
enum GaussianConversion {
    struct Settings {
        /// Frazione di splat da tenere (per importanza = volume × opacità, come sharp.swift).
        var keepFraction: Float = 0.5
        /// Unità del mondo per metro.
        var worldScale: Float = 10
    }

    static func makeSplatBuffer(from output: SharpOutput,
                                imageWidth: Int,
                                imageHeight: Int,
                                focalLengthPixels: Double,
                                settings: Settings,
                                device: MTLDevice) throws -> MetalBuffer<EncodedSplatPoint> {
        let n = output.count
        let s = settings.worldScale
        let ax = Float(Double(imageWidth) / (2 * focalLengthPixels))
        let ay = Float(Double(imageHeight) / (2 * focalLengthPixels))
        let L = SIMD3<Float>(s * ax, -s * ay, -s)
        let LL = simd_float3x3(columns: (L * L.x, L * L.y, L * L.z)) // L_i * L_j (simmetrica)

        let threshold = importanceThreshold(output, keepFraction: settings.keepFraction)
        let minOpacity: Float = 1.0 / 255.0

        let buffer = try MetalBuffer<EncodedSplatPoint>(device: device, capacity: max(1, n))
        var written = 0
        let shC0 = SplatPoint.Color.SH_C0

        output.means.withUnsafeBufferPointer { means in
        output.scales.withUnsafeBufferPointer { scales in
        output.quaternions.withUnsafeBufferPointer { quats in
        output.colors.withUnsafeBufferPointer { colors in
        output.opacities.withUnsafeBufferPointer { opacities in
            for i in 0..<n {
                let opacity = opacities[i]
                if opacity < minOpacity { continue }
                let sv = SIMD3<Float>(scales[i * 3], scales[i * 3 + 1], scales[i * 3 + 2])
                if sv.x * sv.y * sv.z * opacity < threshold { continue }

                // Quaternione w, x, y, z
                var q = simd_quatf(ix: quats[i * 4 + 1], iy: quats[i * 4 + 2], iz: quats[i * 4 + 3], r: quats[i * 4])
                let len = simd_length(q.vector)
                if len < 1e-8 { continue }
                q = simd_quatf(vector: q.vector / len)

                let r = simd_float3x3(q)
                let d = simd_float3x3(diagonal: sv * sv)
                let sigma = r * d * r.transpose
                let cov = simd_float3x3(columns: (sigma.columns.0 * LL.columns.0,
                                                  sigma.columns.1 * LL.columns.1,
                                                  sigma.columns.2 * LL.columns.2))

                let mean = SIMD3<Float>(means[i * 3], means[i * 3 + 1], means[i * 3 + 2])
                let position = L * mean

                let linear = SIMD3<Float>(colors[i * 3], colors[i * 3 + 1], colors[i * 3 + 2])
                let srgb = linearToSRGB(simd_clamp(linear, .zero, .one))
                let sh0 = (srgb - 0.5) / shC0

                buffer.values[written] = EncodedSplatPoint(position: position,
                                                           colorSH0: sh0,
                                                           opacity: min(opacity, 1),
                                                           covariance: cov)
                written += 1
            }
        }}}}}
        buffer.count = written
        return buffer
    }

    /// Soglia di importanza per tenere circa `keepFraction` degli splat (stima su un campione).
    private static func importanceThreshold(_ output: SharpOutput, keepFraction: Float) -> Float {
        guard keepFraction < 0.999, output.count > 0 else { return -.infinity }
        let sampleCount = min(output.count, 200_000)
        let step = max(1, output.count / sampleCount)
        var sample: [Float] = []
        sample.reserveCapacity(sampleCount)
        var i = 0
        while i < output.count {
            let v = output.scales[i * 3] * output.scales[i * 3 + 1] * output.scales[i * 3 + 2] * output.opacities[i]
            sample.append(v)
            i += step
        }
        sample.sort()
        let index = Int(Float(sample.count - 1) * (1 - max(0.01, keepFraction)))
        return sample[max(0, min(sample.count - 1, index))]
    }

    private static func linearToSRGB(_ c: SIMD3<Float>) -> SIMD3<Float> {
        func f(_ x: Float) -> Float {
            x <= 0.0031308 ? 12.92 * x : 1.055 * pow(x, 1 / 2.4) - 0.055
        }
        return SIMD3(f(c.x), f(c.y), f(c.z))
    }
}
