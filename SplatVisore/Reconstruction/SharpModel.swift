import CoreGraphics
import CoreML
import Foundation

/// Uscita grezza di SHARP (spazio NDC del modello, prima dell'unproiezione).
struct SharpOutput {
    let count: Int
    let means: [Float]        // count * 3
    let scales: [Float]       // count * 3 (deviazioni standard, "singular values")
    let quaternions: [Float]  // count * 4, ordine w, x, y, z
    let colors: [Float]       // count * 3, RGB lineare 0...1
    let opacities: [Float]    // count
}

enum SharpError: LocalizedError {
    case modelMissing
    case badOutput(String)

    var errorDescription: String? {
        switch self {
        case .modelMissing:
            return "Modello SHARP non trovato. Mettilo nel progetto (Models/sharp.mlpackage) oppure copia sharp.mlpackage nella cartella Documenti dell'app (app File o Finder)."
        case .badOutput(let detail):
            return "Uscita del modello inattesa: \(detail)"
        }
    }
}

/// Su quale processore far girare SHARP (scelta nelle Impostazioni, per provare senza ricompilare).
enum ComputeChoice: String, CaseIterable, Identifiable {
    case cpuOnly, cpuAndGPU, all

    var id: String { rawValue }

    var label: String {
        switch self {
        case .cpuOnly: return "Solo CPU"
        case .cpuAndGPU: return "CPU + GPU"
        case .all: return "Neural Engine"
        }
    }

    var units: MLComputeUnits {
        switch self {
        case .cpuOnly: return .cpuOnly
        case .cpuAndGPU: return .cpuAndGPU
        case .all: return .all
        }
    }
}

/// Wrapper del modello Core ML di SHARP (conversione pubblica pearsonkyle/Sharp-coreml).
/// Ingressi: "image" float32 (1, 3, 1536, 1536) in [0, 1] sRGB; "disparity_factor" (1,) = focale_px / larghezza.
/// Licenza del modello Apple: solo ricerca, niente uso commerciale.
final class SharpModel: @unchecked Sendable {
    static let inputSize = 1536
    private let model: MLModel

    private init(model: MLModel) {
        self.model = model
    }

    /// Fase 1 (solo la prima volta): compila sharp.mlpackage in sharp.mlmodelc e lo tiene in cache.
    static func compiledModelURL() async throws -> URL {
        // 1) Modello incluso nell'app (Xcode compila Models/sharp.mlpackage in sharp.mlmodelc).
        if let url = Bundle.main.url(forResource: "sharp", withExtension: "mlmodelc") {
            return url
        }

        // 2) Modello copiato in Documenti: lo compiliamo una volta e teniamo la cache.
        let fm = FileManager.default
        let support = try fm.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                 appropriateFor: nil, create: true)
        let cached = support.appendingPathComponent("sharp.mlmodelc")
        if fm.fileExists(atPath: cached.path) {
            return cached
        }
        let documents = fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let package = documents.appendingPathComponent("sharp.mlpackage")
        guard fm.fileExists(atPath: package.path) else { throw SharpError.modelMissing }
        let compiled = try await MLModel.compileModel(at: package)
        try? fm.removeItem(at: cached)
        try fm.moveItem(at: compiled, to: cached)
        return cached
    }

    /// Fase 2: carica il modello compilato in memoria.
    /// Con .all il caricamento sull'iPhone 17 Pro superava i 30 minuti, con .cpuAndGPU i 700 s.
    static func load(from url: URL, compute: ComputeChoice) async throws -> SharpModel {
        let config = MLModelConfiguration()
        config.computeUnits = compute.units
        return SharpModel(model: try await MLModel.load(contentsOf: url, configuration: config))
    }

    func predict(image: CGImage, focalLengthPixels: Double) throws -> SharpOutput {
        let input = try Self.makeImageInput(image)
        let disparity = try MLMultiArray(shape: [1], dataType: .float32)
        // Stessa formula di ml-sharp: disparity_factor = f_px / larghezza dell'immagine originale.
        disparity[0] = NSNumber(value: Float(focalLengthPixels / Double(image.width)))

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(multiArray: input),
            "disparity_factor": MLFeatureValue(multiArray: disparity),
        ])
        let result = try model.prediction(from: provider)

        func output(_ exact: String, _ keywords: [String]) throws -> MLMultiArray {
            if let a = result.featureValue(for: exact)?.multiArrayValue { return a }
            for name in result.featureNames {
                let lower = name.lowercased()
                if keywords.contains(where: { lower.contains($0) }),
                   let a = result.featureValue(for: name)?.multiArrayValue { return a }
            }
            throw SharpError.badOutput("manca \(exact) (uscite: \(result.featureNames.sorted()))")
        }

        let means = try Self.read(try output("mean_vectors_3d_positions", ["mean", "position", "xyz"]), components: 3)
        let scales = try Self.read(try output("singular_values_scales", ["singular", "scale"]), components: 3)
        let quats = try Self.read(try output("quaternions_rotations", ["quaternion", "rotation"]), components: 4)
        let colors = try Self.read(try output("colors_rgb_linear", ["color", "rgb"]), components: 3)
        let opacities = try Self.read(try output("opacities_alpha_channel", ["opacit", "alpha"]), components: 1)

        let n = means.count / 3
        guard scales.count == n * 3, quats.count == n * 4, colors.count == n * 3, opacities.count == n else {
            throw SharpError.badOutput("dimensioni diverse tra le uscite")
        }
        return SharpOutput(count: n, means: means, scales: scales, quaternions: quats,
                           colors: colors, opacities: opacities)
    }

    // MARK: - Preprocessing

    /// Ridimensiona (stirando, come ml-sharp) a 1536×1536 in sRGB e scrive in CHW float32 [0,1].
    private static func makeImageInput(_ image: CGImage) throws -> MLMultiArray {
        let size = inputSize
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: size, height: size, bitsPerComponent: 8,
                                      bytesPerRow: size * 4, space: colorSpace,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { throw SharpError.badOutput("contesto grafico") }
        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: size, height: size))
        guard let pixels = context.data?.assumingMemoryBound(to: UInt8.self) else {
            throw SharpError.badOutput("pixel")
        }

        let array = try MLMultiArray(shape: [1, 3, NSNumber(value: size), NSNumber(value: size)], dataType: .float32)
        let strides = array.strides.map { $0.intValue }
        let out = array.dataPointer.assumingMemoryBound(to: Float.self)
        let inv: Float = 1.0 / 255.0
        for y in 0..<size {
            for x in 0..<size {
                let p = (y * size + x) * 4
                let base = y * strides[2] + x * strides[3]
                out[base] = Float(pixels[p]) * inv
                out[base + strides[1]] = Float(pixels[p + 1]) * inv
                out[base + 2 * strides[1]] = Float(pixels[p + 2]) * inv
            }
        }
        return array
    }

    // MARK: - Lettura tensori (rispetta strides e tipo)

    private static func read(_ a: MLMultiArray, components c: Int) throws -> [Float] {
        let shape = a.shape.map { $0.intValue }
        let strides = a.strides.map { $0.intValue }
        // Forme attese: (1, N, C), (N, C), (1, N) oppure (N)
        let n: Int
        let sN: Int
        let sC: Int
        switch shape.count {
        case 3: n = shape[1]; sN = strides[1]; sC = strides[2]
        case 2 where c == 1: n = shape[1]; sN = strides[1]; sC = 0
        case 2: n = shape[0]; sN = strides[0]; sC = strides[1]
        case 1: n = shape[0]; sN = strides[0]; sC = 0
        default: throw SharpError.badOutput("forma \(shape)")
        }
        if c > 1 && shape.last != c { throw SharpError.badOutput("forma \(shape), attesi \(c) componenti") }

        var values = [Float](repeating: 0, count: n * c)
        switch a.dataType {
        case .float32:
            let p = a.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<n { for j in 0..<c { values[i * c + j] = p[i * sN + j * sC] } }
        case .float16:
            let p = a.dataPointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<n { for j in 0..<c { values[i * c + j] = Float(p[i * sN + j * sC]) } }
        case .double:
            let p = a.dataPointer.assumingMemoryBound(to: Double.self)
            for i in 0..<n { for j in 0..<c { values[i * c + j] = Float(p[i * sN + j * sC]) } }
        default:
            throw SharpError.badOutput("tipo dati non gestito")
        }
        return values
    }
}
