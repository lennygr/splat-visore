import CoreGraphics
import CoreML
import CoreVideo
import Foundation

/// Mappa di disparità relativa (valori più alti = più vicino), riga per riga.
struct DepthMap: Sendable {
    let values: [Float]
    let width: Int
    let height: Int
}

/// Depth Anything V2 Small (Core ML di Apple, apple/coreml-depth-anything-v2-small, Apache 2.0).
/// Il modello è incluso nell'app: la build lo scarica in SplatVisore/Models.
/// Ingresso "image" (pixel buffer), uscita "depth" (immagine a un canale); i nomi
/// e le dimensioni accettate vengono comunque letti dal modello.
final class DepthModel: @unchecked Sendable {
    static let resourceName = "DepthAnythingV2SmallF16"

    enum DepthError: LocalizedError {
        case missing
        case badModel(String)
        case badOutput(String)

        var errorDescription: String? {
            switch self {
            case .missing: return "Modello di profondità non trovato nell'app."
            case .badModel(let detail): return "Modello di profondità non valido: \(detail)"
            case .badOutput(let detail): return "Uscita del modello di profondità non valida: \(detail)"
            }
        }
    }

    private let model: MLModel
    private let inputName: String
    private let outputName: String
    private let constraint: MLImageConstraint

    private init(model: MLModel) throws {
        self.model = model
        let inputs = model.modelDescription.inputDescriptionsByName
        guard let entry = inputs.first(where: { $0.value.type == .image }),
              let constraint = entry.value.imageConstraint else {
            throw DepthError.badModel("nessun ingresso immagine (\(inputs.keys.sorted()))")
        }
        inputName = entry.key
        self.constraint = constraint
        let outputs = model.modelDescription.outputDescriptionsByName
        if outputs["depth"] != nil {
            outputName = "depth"
        } else if let first = outputs.keys.sorted().first {
            outputName = first
        } else {
            throw DepthError.badModel("nessuna uscita")
        }
    }

    static func load() throws -> DepthModel {
        let config = MLModelConfiguration()
        config.computeUnits = .all
        return try DepthModel(model: MLModel(contentsOf: try compiledURL(), configuration: config))
    }

    /// Il modello compilato nell'app; se Xcode l'ha copiato come .mlpackage, lo compila una volta.
    private static func compiledURL() throws -> URL {
        if let url = Bundle.main.url(forResource: resourceName, withExtension: "mlmodelc") {
            return url
        }
        guard let package = Bundle.main.url(forResource: resourceName, withExtension: "mlpackage") else {
            throw DepthError.missing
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

    func predict(_ image: CGImage) throws -> DepthMap {
        let (w, h) = inputSize(for: image)
        let buffer = try makePixelBuffer(image, width: w, height: h)
        let input = try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(pixelBuffer: buffer)])
        let output = try model.prediction(from: input)
        guard let value = output.featureValue(for: outputName) else {
            throw DepthError.badOutput("manca \"\(outputName)\"")
        }
        if let pixels = value.imageBufferValue { return try Self.read(pixels) }
        if let array = value.multiArrayValue { return try Self.read(array) }
        throw DepthError.badOutput("tipo \(value.type.rawValue)")
    }

    /// Dimensione d'ingresso: 518×686 (o 686×518) se il modello la accetta, così si
    /// rispetta l'aspetto 3:4 delle foto di iPhone; altrimenti quella predefinita.
    private func inputSize(for image: CGImage) -> (Int, Int) {
        let portrait = image.height > image.width
        let preferred = portrait ? (518, 686) : (686, 518)
        let sizes = constraint.sizeConstraint
        switch sizes.type {
        case .range:
            if NSLocationInRange(preferred.0, sizes.pixelsWideRange),
               NSLocationInRange(preferred.1, sizes.pixelsHighRange) {
                return preferred
            }
        case .enumerated:
            let aspect = Double(image.width) / Double(image.height)
            if let best = sizes.enumeratedImageSizes.min(by: {
                abs(Double($0.pixelsWide) / Double($0.pixelsHigh) - aspect)
                    < abs(Double($1.pixelsWide) / Double($1.pixelsHigh) - aspect)
            }) {
                return (best.pixelsWide, best.pixelsHigh)
            }
        default:
            break
        }
        return (constraint.pixelsWide, constraint.pixelsHigh)
    }

    private func makePixelBuffer(_ image: CGImage, width: Int, height: Int) throws -> CVPixelBuffer {
        let format = constraint.pixelFormatType == kCVPixelFormatType_32ARGB
            ? kCVPixelFormatType_32ARGB : kCVPixelFormatType_32BGRA
        var buffer: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:]]
        CVPixelBufferCreate(kCFAllocatorDefault, width, height, format, attrs as CFDictionary, &buffer)
        guard let buffer else { throw DepthError.badModel("pixel buffer non creato") }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        let byteOrder = format == kCVPixelFormatType_32ARGB
            ? CGBitmapInfo.byteOrder32Big.rawValue : CGBitmapInfo.byteOrder32Little.rawValue
        guard let context = CGContext(data: CVPixelBufferGetBaseAddress(buffer),
                                      width: width, height: height, bitsPerComponent: 8,
                                      bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | byteOrder) else {
            throw DepthError.badModel("contesto grafico non creato")
        }
        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return buffer
    }

    private static func read(_ buffer: CVPixelBuffer) throws -> DepthMap {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let w = CVPixelBufferGetWidth(buffer)
        let h = CVPixelBufferGetHeight(buffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { throw DepthError.badOutput("buffer vuoto") }
        let format = CVPixelBufferGetPixelFormatType(buffer)
        var values = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            let row = base.advanced(by: y * rowBytes)
            for x in 0..<w {
                let v: Float
                switch format {
                case kCVPixelFormatType_OneComponent16Half, kCVPixelFormatType_DepthFloat16,
                     kCVPixelFormatType_DisparityFloat16:
                    v = Float(row.load(fromByteOffset: x * 2, as: Float16.self))
                case kCVPixelFormatType_OneComponent32Float, kCVPixelFormatType_DepthFloat32,
                     kCVPixelFormatType_DisparityFloat32:
                    v = row.load(fromByteOffset: x * 4, as: Float.self)
                case kCVPixelFormatType_OneComponent16, kCVPixelFormatType_16Gray:
                    v = Float(row.load(fromByteOffset: x * 2, as: UInt16.self))
                case kCVPixelFormatType_OneComponent8:
                    v = Float(row.load(fromByteOffset: x, as: UInt8.self))
                default:
                    throw DepthError.badOutput("formato pixel \(format)")
                }
                values[y * w + x] = v
            }
        }
        return DepthMap(values: values, width: w, height: h)
    }

    private static func read(_ array: MLMultiArray) throws -> DepthMap {
        let shape = array.shape.map(\.intValue)
        guard shape.count >= 2 else { throw DepthError.badOutput("forma \(shape)") }
        let h = shape[shape.count - 2]
        let w = shape[shape.count - 1]
        var key = [NSNumber](repeating: 0, count: shape.count)
        var values = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            key[shape.count - 2] = NSNumber(value: y)
            for x in 0..<w {
                key[shape.count - 1] = NSNumber(value: x)
                values[y * w + x] = array[key].floatValue
            }
        }
        return DepthMap(values: values, width: w, height: h)
    }
}
