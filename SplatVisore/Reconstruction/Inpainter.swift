import CoreGraphics
import CoreML
import CoreVideo
import Foundation

/// LaMa (advimman/lama, Apache 2.0) in Core ML (Dadm-n/lama-dilated-coreml, 512×512, 6 bit):
/// ridipinge le zone nascoste dietro gli oggetti in primo piano.
/// Ingressi "image" (RGB 0–1) e "mask" (1 = da riempire); uscita "inpainted_image" (RGB 0–1).
/// Nomi, tipi e dimensioni vengono letti dal modello; se manca, la ricostruzione va avanti senza.
final class Inpainter: @unchecked Sendable {
    static let resourceName = "LaMa"

    enum InpaintError: LocalizedError {
        case missing
        case badModel(String)

        var errorDescription: String? {
            switch self {
            case .missing: return "Modello LaMa non trovato nell'app."
            case .badModel(let detail): return "Modello LaMa non valido: \(detail)"
            }
        }
    }

    private let model: MLModel
    private let imageName: String
    private let maskName: String
    private let outputName: String
    private let width: Int
    private let height: Int

    private init(model: MLModel) throws {
        self.model = model
        let inputs = model.modelDescription.inputDescriptionsByName
        guard let mask = inputs.keys.first(where: { $0.lowercased().contains("mask") }),
              let image = inputs.keys.first(where: { $0 != mask }) else {
            throw InpaintError.badModel("ingressi \(inputs.keys.sorted())")
        }
        imageName = image
        maskName = mask
        let outputs = model.modelDescription.outputDescriptionsByName
        guard let output = outputs.keys.first(where: { $0.contains("inpaint") }) ?? outputs.keys.sorted().first else {
            throw InpaintError.badModel("nessuna uscita")
        }
        outputName = output
        let description = inputs[image]!
        if let shape = description.multiArrayConstraint?.shape.map(\.intValue), shape.count >= 2 {
            height = shape[shape.count - 2]
            width = shape[shape.count - 1]
        } else if let constraint = description.imageConstraint {
            width = constraint.pixelsWide
            height = constraint.pixelsHigh
        } else {
            width = 512
            height = 512
        }
    }

    static func load() throws -> Inpainter {
        let config = MLModelConfiguration()
        config.computeUnits = .all
        return try Inpainter(model: MLModel(contentsOf: try compiledURL(), configuration: config))
    }

    private static func compiledURL() throws -> URL {
        if let url = Bundle.main.url(forResource: resourceName, withExtension: "mlmodelc") { return url }
        guard let package = Bundle.main.url(forResource: resourceName, withExtension: "mlpackage") else {
            throw InpaintError.missing
        }
        let support = try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                                  appropriateFor: nil, create: true)
        let target = support.appendingPathComponent("\(resourceName).mlmodelc")
        if FileManager.default.fileExists(atPath: target.path) { return target }
        let compiled = try MLModel.compileModel(at: package)
        try? FileManager.default.removeItem(at: target)
        try FileManager.default.moveItem(at: compiled, to: target)
        return target
    }

    /// Riempie la maschera (gw×gh, true = da ridipingere) e restituisce i colori RGBA (8 bit)
    /// alla stessa risoluzione. Il modello lavora a 512×512: il risultato è più morbido della foto,
    /// ma serve solo per ciò che sta dietro gli oggetti.
    func inpaint(image: CGImage, mask: [Bool], gridWidth gw: Int, gridHeight gh: Int) throws -> [UInt8] {
        let rgba = try Self.draw(image, width: width, height: height)

        // Maschera ridotta: una cella è da riempire se lo è un pixel qualsiasi della griglia che copre.
        var small = [Bool](repeating: false, count: width * height)
        for y in 0..<gh {
            let sy = min(height - 1, y * height / gh)
            for x in 0..<gw where mask[y * gw + x] {
                small[sy * width + min(width - 1, x * width / gw)] = true
            }
        }

        let input = try MLDictionaryFeatureProvider(dictionary: [
            imageName: try imageFeature(rgba),
            maskName: try maskFeature(small),
        ])
        let output = try model.prediction(from: input)
        guard let value = output.featureValue(for: outputName) else {
            throw InpaintError.badModel("manca \"\(outputName)\"")
        }
        let filled = try readRGB(value)

        // Ingrandimento bilineare alla griglia.
        var result = [UInt8](repeating: 0, count: gw * gh * 4)
        let sx = Float(width) / Float(gw)
        let sy = Float(height) / Float(gh)
        for y in 0..<gh {
            let fy = min(max((Float(y) + 0.5) * sy - 0.5, 0), Float(height - 1))
            let y0 = Int(fy), y1 = min(Int(fy) + 1, height - 1), ty = fy - Float(Int(fy))
            for x in 0..<gw {
                let fx = min(max((Float(x) + 0.5) * sx - 0.5, 0), Float(width - 1))
                let x0 = Int(fx), x1 = min(Int(fx) + 1, width - 1), tx = fx - Float(Int(fx))
                for c in 0..<3 {
                    let a = filled[(y0 * width + x0) * 3 + c], b = filled[(y0 * width + x1) * 3 + c]
                    let d = filled[(y1 * width + x0) * 3 + c], e = filled[(y1 * width + x1) * 3 + c]
                    let v = (a * (1 - tx) + b * tx) * (1 - ty) + (d * (1 - tx) + e * tx) * ty
                    result[(y * gw + x) * 4 + c] = UInt8(min(max(v * 255, 0), 255))
                }
                result[(y * gw + x) * 4 + 3] = 255
            }
        }
        return result
    }

    private func imageFeature(_ rgba: [UInt8]) throws -> MLFeatureValue {
        let description = model.modelDescription.inputDescriptionsByName[imageName]!
        if description.type == .image {
            return MLFeatureValue(pixelBuffer: try Self.pixelBuffer(width: width, height: height) { x, y in
                let i = (y * self.width + x) * 4
                return (rgba[i], rgba[i + 1], rgba[i + 2])
            })
        }
        let type = description.multiArrayConstraint?.dataType ?? .float32
        let array = try MLMultiArray(shape: [1, 3, NSNumber(value: height), NSNumber(value: width)], dataType: type)
        let plane = width * height
        for i in 0..<plane {
            for c in 0..<3 {
                Self.set(array, c * plane + i, Float(rgba[i * 4 + c]) / 255)
            }
        }
        return MLFeatureValue(multiArray: array)
    }

    private func maskFeature(_ mask: [Bool]) throws -> MLFeatureValue {
        let description = model.modelDescription.inputDescriptionsByName[maskName]!
        if description.type == .image {
            var buffer: CVPixelBuffer?
            CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_OneComponent8,
                                [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &buffer)
            guard let buffer else { throw InpaintError.badModel("maschera non creata") }
            CVPixelBufferLockBaseAddress(buffer, [])
            defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
            let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
            let base = CVPixelBufferGetBaseAddress(buffer)!
            for y in 0..<height {
                let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: UInt8.self)
                for x in 0..<width { row[x] = mask[y * width + x] ? 255 : 0 }
            }
            return MLFeatureValue(pixelBuffer: buffer)
        }
        let type = description.multiArrayConstraint?.dataType ?? .float32
        let array = try MLMultiArray(shape: [1, 1, NSNumber(value: height), NSNumber(value: width)], dataType: type)
        for i in 0..<(width * height) {
            Self.set(array, i, mask[i] ? 1 : 0)
        }
        return MLFeatureValue(multiArray: array)
    }

    /// Uscita come RGB float 0–1, pixel per pixel (width×height×3).
    private func readRGB(_ value: MLFeatureValue) throws -> [Float] {
        var rgb = [Float](repeating: 0, count: width * height * 3)
        if let array = value.multiArrayValue {
            let shape = array.shape.map(\.intValue)
            let strides = array.strides.map(\.intValue)
            guard shape.count >= 3 else { throw InpaintError.badModel("forma d'uscita \(shape)") }
            let n = shape.count
            let (sc, sy, sx) = (strides[n - 3], strides[n - 2], strides[n - 1])
            var maxValue: Float = 0
            for y in 0..<height {
                for x in 0..<width {
                    for c in 0..<3 {
                        let v = Self.get(array, c * sc + y * sy + x * sx)
                        rgb[(y * width + x) * 3 + c] = v
                        maxValue = max(maxValue, v)
                    }
                }
            }
            if maxValue > 1.5 {   // uscita 0–255
                for i in rgb.indices { rgb[i] /= 255 }
            }
            return rgb
        }
        if let pixels = value.imageBufferValue {
            CVPixelBufferLockBaseAddress(pixels, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
            let rowBytes = CVPixelBufferGetBytesPerRow(pixels)
            let base = CVPixelBufferGetBaseAddress(pixels)!
            let bgra = CVPixelBufferGetPixelFormatType(pixels) == kCVPixelFormatType_32BGRA
            for y in 0..<min(height, CVPixelBufferGetHeight(pixels)) {
                let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: UInt8.self)
                for x in 0..<min(width, CVPixelBufferGetWidth(pixels)) {
                    let p = row.advanced(by: x * 4)
                    let (r, g, b) = bgra ? (p[2], p[1], p[0]) : (p[1], p[2], p[3])
                    rgb[(y * width + x) * 3] = Float(r) / 255
                    rgb[(y * width + x) * 3 + 1] = Float(g) / 255
                    rgb[(y * width + x) * 3 + 2] = Float(b) / 255
                }
            }
            return rgb
        }
        throw InpaintError.badModel("tipo d'uscita \(value.type.rawValue)")
    }

    private static func set(_ array: MLMultiArray, _ offset: Int, _ value: Float) {
        switch array.dataType {
        case .float16: array.dataPointer.assumingMemoryBound(to: Float16.self)[offset] = Float16(value)
        case .double: array.dataPointer.assumingMemoryBound(to: Double.self)[offset] = Double(value)
        default: array.dataPointer.assumingMemoryBound(to: Float.self)[offset] = value
        }
    }

    private static func get(_ array: MLMultiArray, _ offset: Int) -> Float {
        switch array.dataType {
        case .float16: return Float(array.dataPointer.assumingMemoryBound(to: Float16.self)[offset])
        case .double: return Float(array.dataPointer.assumingMemoryBound(to: Double.self)[offset])
        case .int32: return Float(array.dataPointer.assumingMemoryBound(to: Int32.self)[offset])
        default: return array.dataPointer.assumingMemoryBound(to: Float.self)[offset]
        }
    }

    private static func draw(_ image: CGImage, width: Int, height: Int) throws -> [UInt8] {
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
        guard ok else { throw InpaintError.badModel("contesto grafico non creato") }
        return data
    }

    private static func pixelBuffer(width: Int, height: Int,
                                    pixel: (Int, Int) -> (UInt8, UInt8, UInt8)) throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA,
                            [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &buffer)
        guard let buffer else { throw InpaintError.badModel("immagine non creata") }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        let base = CVPixelBufferGetBaseAddress(buffer)!
        for y in 0..<height {
            let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: UInt8.self)
            for x in 0..<width {
                let (r, g, b) = pixel(x, y)
                row[x * 4] = b; row[x * 4 + 1] = g; row[x * 4 + 2] = r; row[x * 4 + 3] = 255
            }
        }
        return buffer
    }
}
