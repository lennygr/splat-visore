import CoreGraphics
import Foundation
import Metal
import MetalSplatter
import simd
import SplatIO

/// Foto + mappa di profondità -> una gaussiana per pixel (ricostruzione "foto 3D", senza SHARP).
///
/// - La disparità di Depth Anything è relativa (scala e spostamento ignoti): la riportiamo
///   tra una distanza minima e una massima scelte dall'utente ("Ambiente").
/// - Bordi: dove la profondità salta, i pixel intermedi (che creerebbero "strisciate" tra
///   primo piano e sfondo) vengono agganciati al lato più vicino.
/// - Ogni gaussiana è un disco rivolto alla fotocamera, grande quanto il pixel a quella
///   distanza, con un po' di sovrapposizione per non lasciare fessure.
/// - Coordinate come GaussianConversion: OpenCV -> y su, avanti = -z, scala ×10.
enum DepthSplats {
    enum Scene: String, CaseIterable, Identifiable {
        case indoor, mixed, outdoor

        var id: String { rawValue }

        var label: String {
            switch self {
            case .indoor: return "Interno"
            case .mixed: return "Misto"
            case .outdoor: return "Esterno"
            }
        }

        /// Distanza minima e massima della scena in metri.
        var range: (near: Float, far: Float) {
            switch self {
            case .indoor: return (0.7, 6)
            case .mixed: return (1, 15)
            case .outdoor: return (1.5, 50)
            }
        }
    }

    struct Settings {
        var scene: Scene = .mixed
        /// Lato lungo della griglia di gaussiane (1280 -> circa 1,2 milioni di splat, come SHARP).
        var longSide: Int = 1280
        /// Unità del mondo per metro.
        var worldScale: Float = 10
    }

    enum DepthSplatError: LocalizedError {
        case cannotDraw
        var errorDescription: String? { "Non riesco a leggere i colori della foto." }
    }

    static func makeSplatBuffer(image: CGImage,
                                focalLengthPixels: Double,
                                depth: DepthMap,
                                settings: Settings,
                                device: MTLDevice) throws -> MetalBuffer<EncodedSplatPoint> {
        let scale = min(1, Double(settings.longSide) / Double(max(image.width, image.height)))
        let gw = max(2, Int((Double(image.width) * scale).rounded()))
        let gh = max(2, Int((Double(image.height) * scale).rounded()))
        let focal = Float((focalLengthPixels > 0 ? focalLengthPixels : 0.8 * Double(max(image.width, image.height))) * scale)

        let rgba = try colors(image, width: gw, height: gh)
        var z = metricDepth(depth, width: gw, height: gh, scene: settings.scene)
        snapEdges(&z, width: gw, height: gh)

        let s = settings.worldScale
        let shC0 = SplatPoint.Color.SH_C0
        let identity = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        let cx = Float(gw) / 2
        let cy = Float(gh) / 2
        let buffer = try MetalBuffer<EncodedSplatPoint>(device: device, capacity: gw * gh)
        var written = 0
        for y in 0..<gh {
            for x in 0..<gw {
                let i = y * gw + x
                let depthMeters = z[i]
                let pixel = depthMeters / focal
                // OpenCV: x destra, y giù, z avanti -> progetto: y su, avanti = -z
                let X = (Float(x) + 0.5 - cx) * pixel
                let Y = (Float(y) + 0.5 - cy) * pixel
                let position = SIMD3<Float>(X, -Y, -depthMeters) * s
                let radius = 0.7 * pixel * s
                let color = SIMD3<Float>(Float(rgba[i * 4]), Float(rgba[i * 4 + 1]), Float(rgba[i * 4 + 2])) / 255
                buffer.values[written] = EncodedSplatPoint(position: position,
                                                           colorSH0: (color - 0.5) / shC0,
                                                           opacity: 0.98,
                                                           scale: SIMD3(radius, radius, radius * 0.3),
                                                           rotation: identity)
                written += 1
            }
        }
        buffer.count = written
        return buffer
    }

    /// Colori sRGB (RGBA, 8 bit) della foto ridimensionata alla griglia.
    private static func colors(_ image: CGImage, width: Int, height: Int) throws -> [UInt8] {
        var data = [UInt8](repeating: 0, count: width * height * 4)
        let ok = data.withUnsafeMutableBytes { raw -> Bool in
            guard let context = CGContext(data: raw.baseAddress, width: width, height: height,
                                          bitsPerComponent: 8, bytesPerRow: width * 4,
                                          space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard ok else { throw DepthSplatError.cannotDraw }
        return data
    }

    /// Disparità relativa -> metri, campionata (bilineare) sulla griglia.
    private static func metricDepth(_ depth: DepthMap, width: Int, height: Int, scene: Scene) -> [Float] {
        // Estremi robusti (2° e 98° percentile) per ignorare pochi pixel anomali.
        let step = max(1, depth.values.count / 100_000)
        var sample: [Float] = []
        var k = 0
        while k < depth.values.count {
            if depth.values[k].isFinite { sample.append(depth.values[k]) }
            k += step
        }
        sample.sort()
        var lo: Float = sample.isEmpty ? 0 : sample[Int(Float(sample.count - 1) * 0.02)]
        var hi: Float = sample.isEmpty ? 1 : sample[Int(Float(sample.count - 1) * 0.98)]
        if !(hi - lo > 1e-6) { lo = 0; hi = max(lo + 1, hi) }

        let (near, far) = scene.range
        let invNear = 1 / near
        let invFar = 1 / far
        var z = [Float](repeating: far, count: width * height)
        let sx = Float(depth.width) / Float(width)
        let sy = Float(depth.height) / Float(height)
        for y in 0..<height {
            let fy = min(max((Float(y) + 0.5) * sy - 0.5, 0), Float(depth.height - 1))
            let y0 = Int(fy)
            let y1 = min(y0 + 1, depth.height - 1)
            let ty = fy - Float(y0)
            for x in 0..<width {
                let fx = min(max((Float(x) + 0.5) * sx - 0.5, 0), Float(depth.width - 1))
                let x0 = Int(fx)
                let x1 = min(x0 + 1, depth.width - 1)
                let tx = fx - Float(x0)
                let a = depth.values[y0 * depth.width + x0]
                let b = depth.values[y0 * depth.width + x1]
                let c = depth.values[y1 * depth.width + x0]
                let d = depth.values[y1 * depth.width + x1]
                var disparity = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty
                if !disparity.isFinite { disparity = lo }
                let t = min(max((disparity - lo) / (hi - lo), 0), 1)
                z[y * width + x] = 1 / (invFar + t * (invNear - invFar))
            }
        }
        return z
    }

    /// Dove la profondità salta di più del 10% nel vicinato 3×3, il pixel va sul lato più vicino.
    /// I valori ≤ 0 (profondità non valida) vengono ignorati.
    static func snapEdges(_ z: inout [Float], width: Int, height: Int) {
        let source = z
        for y in 1..<(height - 1) {
            for x in 1..<(width - 1) {
                let v = source[y * width + x]
                guard v > 0 else { continue }
                var zMin = Float.greatestFiniteMagnitude
                var zMax: Float = 0
                for dy in -1...1 {
                    for dx in -1...1 {
                        let n = source[(y + dy) * width + x + dx]
                        guard n > 0 else { continue }
                        zMin = min(zMin, n)
                        zMax = max(zMax, n)
                    }
                }
                guard zMax - zMin > 0.1 * zMin else { continue }
                z[y * width + x] = (v - zMin) < (zMax - v) ? zMin : zMax
            }
        }
    }
}
