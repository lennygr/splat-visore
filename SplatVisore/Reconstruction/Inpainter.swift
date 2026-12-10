import CoreGraphics
import CoreML
import CoreVideo
import Foundation

/// Modello che ridipinge un ritaglio alla propria risoluzione (LaMa, Moebius).
/// Ritagli, maschera allargata e reincollatura sono comuni (estensione qui sotto).
protocol CropInpainter: AnyObject {
    var modelWidth: Int { get }
    var modelHeight: Int { get }
    /// RGBA 8 bit e maschera (true = da riempire) alla risoluzione del modello
    /// -> RGB 0–1, pixel per pixel (modelWidth×modelHeight×3).
    func predict(rgba: [UInt8], mask: [Bool]) throws -> [Float]
}

extension CropInpainter {
    /// Riempie la maschera a risoluzione piena: un ritaglio (con contesto) per gruppo di zone,
    /// ognuno portato alla risoluzione del modello e reincollato solo nei pixel di `mask`.
    /// `rgba` è un'immagine della griglia (anche già composta da uno strato precedente).
    /// Al modello va la maschera allargata di 3 pixel, così il bordo colorato dell'oggetto
    /// non finisce nello sfondo. Restituisce i colori (RGBA, gw×gh) e il numero di ritagli.
    func inpaint(rgba: [UInt8], width gw: Int, height gh: Int, mask: [Bool]) throws -> (colors: [UInt8], crops: Int) {
        let modelMask = InpaintCrops.dilate(mask, width: gw, height: gh, steps: 3)
        let crops = InpaintCrops.plan(mask: modelMask, width: gw, height: gh)
        var result = rgba
        for crop in crops {
            try fill(crop: crop, source: rgba, into: &result, width: gw, height: gh, mask: mask, modelMask: modelMask)
        }
        return (result, crops.count)
    }

    /// Un ritaglio: `source` -> risoluzione del modello (bilineare; cella mascherata se lo è un
    /// pixel di `modelMask` che copre) -> modello -> reincollato (bilineare) nei pixel di `mask`.
    func fill(crop: InpaintCrops.Crop, source rgba: [UInt8], into result: inout [UInt8],
              width gw: Int, height gh: Int, mask: [Bool], modelMask lamaMask: [Bool]) throws {
        let width = modelWidth
        let height = modelHeight
        let cw = crop.x1 - crop.x0
        let ch = crop.y1 - crop.y0
        var small = [UInt8](repeating: 255, count: width * height * 4)
        var smallMask = [Bool](repeating: false, count: width * height)
        let sx = Float(cw) / Float(width)
        let sy = Float(ch) / Float(height)
        for y in 0..<height {
            let fy = min(max((Float(y) + 0.5) * sy - 0.5, 0), Float(ch - 1))
            let y0 = Int(fy), y1 = min(y0 + 1, ch - 1), ty = fy - Float(y0)
            let my0 = Int(Float(y) * sy), my1 = max(my0 + 1, min(ch, Int(Float(y + 1) * sy)))
            for x in 0..<width {
                let fx = min(max((Float(x) + 0.5) * sx - 0.5, 0), Float(cw - 1))
                let x0 = Int(fx), x1 = min(x0 + 1, cw - 1), tx = fx - Float(x0)
                let a = ((crop.y0 + y0) * gw + crop.x0 + x0) * 4, b = ((crop.y0 + y0) * gw + crop.x0 + x1) * 4
                let c = ((crop.y0 + y1) * gw + crop.x0 + x0) * 4, d = ((crop.y0 + y1) * gw + crop.x0 + x1) * 4
                for k in 0..<3 {
                    let v = (Float(rgba[a + k]) * (1 - tx) + Float(rgba[b + k]) * tx) * (1 - ty)
                        + (Float(rgba[c + k]) * (1 - tx) + Float(rgba[d + k]) * tx) * ty
                    small[(y * width + x) * 4 + k] = UInt8(min(max(v, 0), 255))
                }
                let mx0 = Int(Float(x) * sx), mx1 = max(mx0 + 1, min(cw, Int(Float(x + 1) * sx)))
                var masked = false
                var yy = my0
                while !masked && yy < my1 {
                    var xx = mx0
                    while xx < mx1 {
                        if lamaMask[(crop.y0 + yy) * gw + crop.x0 + xx] { masked = true; break }
                        xx += 1
                    }
                    yy += 1
                }
                smallMask[y * width + x] = masked
            }
        }
        let filled = try predict(rgba: small, mask: smallMask)
        let ix = Float(width) / Float(cw)
        let iy = Float(height) / Float(ch)
        for y in crop.y0..<crop.y1 {
            let fy = min(max((Float(y - crop.y0) + 0.5) * iy - 0.5, 0), Float(height - 1))
            let y0 = Int(fy), y1 = min(y0 + 1, height - 1), ty = fy - Float(y0)
            for x in crop.x0..<crop.x1 where mask[y * gw + x] {
                let fx = min(max((Float(x - crop.x0) + 0.5) * ix - 0.5, 0), Float(width - 1))
                let x0 = Int(fx), x1 = min(x0 + 1, width - 1), tx = fx - Float(x0)
                for k in 0..<3 {
                    let a = filled[(y0 * width + x0) * 3 + k], b = filled[(y0 * width + x1) * 3 + k]
                    let c = filled[(y1 * width + x0) * 3 + k], d = filled[(y1 * width + x1) * 3 + k]
                    let v = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty
                    result[(y * gw + x) * 4 + k] = UInt8(min(max(v * 255, 0), 255))
                }
                result[(y * gw + x) * 4 + 3] = 255
            }
        }
    }
}

/// Piano dei ritagli (stessa logica di tools/fill_behind_test.py).
enum InpaintCrops {
    /// Riquadro di pixel della griglia: x0..<x1, y0..<y1.
    struct Crop: Equatable {
        var x0: Int, y0: Int, x1: Int, y1: Int
        var area: Int { (x1 - x0) * (y1 - y0) }
        func overlaps(_ o: Crop) -> Bool { x0 < o.x1 && o.x0 < x1 && y0 < o.y1 && o.y0 < y1 }
        func union(_ o: Crop) -> Crop { Crop(x0: min(x0, o.x0), y0: min(y0, o.y0), x1: max(x1, o.x1), y1: max(y1, o.y1)) }
        func grown(_ m: Int) -> Crop { Crop(x0: x0 - m, y0: y0 - m, x1: x1 + m, y1: y1 + m) }
    }

    /// Allarga la maschera di `steps` pixel (vicinato a 4).
    static func dilate(_ mask: [Bool], width w: Int, height h: Int, steps: Int) -> [Bool] {
        var current = mask
        for _ in 0..<steps {
            var next = current
            for y in 0..<h {
                for x in 0..<w where !current[y * w + x] {
                    let i = y * w + x
                    if (x > 0 && current[i - 1]) || (x < w - 1 && current[i + 1])
                        || (y > 0 && current[i - w]) || (y < h - 1 && current[i + w]) {
                        next[i] = true
                    }
                }
            }
            current = next
        }
        return current
    }

    /// Riquadro di contesto attorno a una zona: quadrato con margine (50% del lato, almeno 128 px);
    /// se non entra nell'immagine, riquadro con margine ridotto tagliato ai bordi.
    static func cropFor(_ b: Crop, width w: Int, height h: Int) -> Crop {
        let side = max(b.x1 - b.x0, b.y1 - b.y0)
        let s = side + max(side / 2, 128)
        if s <= min(w, h) {
            let cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2
            let x0 = min(max(0, cx - s / 2), w - s), y0 = min(max(0, cy - s / 2), h - s)
            return Crop(x0: x0, y0: y0, x1: x0 + s, y1: y0 + s)
        }
        let m = max(side / 4, 64)
        return Crop(x0: max(0, b.x0 - m), y0: max(0, b.y0 - m), x1: min(w, b.x1 + m), y1: min(h, b.y1 + m))
    }

    /// Ritagli: uno per componente 8-connessa della maschera, uniti se i riquadri di contesto si
    /// sovrappongono (o distano meno di `gap` pixel: accorpa i ritagli vicini, per Moebius);
    /// oltre `maxCrops` il più piccolo viene accorpato a quello che allarga meno.
    static func plan(mask: [Bool], width w: Int, height h: Int, maxCrops: Int = 16, gap: Int = 0) -> [Crop] {
        // Componenti connesse -> riquadri che le contengono.
        var seen = [Bool](repeating: false, count: w * h)
        var boxes: [Crop] = []
        var stack: [Int] = []
        for start in 0..<(w * h) where mask[start] && !seen[start] {
            seen[start] = true
            stack.append(start)
            var box = Crop(x0: start % w, y0: start / w, x1: start % w + 1, y1: start / w + 1)
            while let p = stack.popLast() {
                let x = p % w, y = p / w
                box = box.union(Crop(x0: x, y0: y, x1: x + 1, y1: y + 1))
                for dy in -1...1 {
                    for dx in -1...1 {
                        let nx = x + dx, ny = y + dy
                        guard nx >= 0, nx < w, ny >= 0, ny < h else { continue }
                        let q = ny * w + nx
                        if mask[q] && !seen[q] { seen[q] = true; stack.append(q) }
                    }
                }
            }
            boxes.append(box)
        }

        // Inserimento con unione: i riquadri di contesto non si sovrappongono mai.
        func insert(_ box: Crop, into list: inout [Crop]) {
            var current = box
            var merged = true
            while merged {
                merged = false
                let crop = cropFor(current, width: w, height: h)
                if let i = list.firstIndex(where: { cropFor($0, width: w, height: h).grown(gap).overlaps(crop) }) {
                    current = current.union(list.remove(at: i))
                    merged = true
                }
            }
            list.append(current)
        }
        var list: [Crop] = []
        for box in boxes { insert(box, into: &list) }
        while list.count > maxCrops {
            let i = list.indices.min(by: { list[$0].area < list[$1].area })!
            let small = list.remove(at: i)
            let j = list.indices.min(by: { list[$0].union(small).area - list[$0].area < list[$1].union(small).area - list[$1].area })!
            let grown = list.remove(at: j).union(small)
            insert(grown, into: &list)
        }
        return list.map { cropFor($0, width: w, height: h) }
    }
}

/// LaMa (advimman/lama, Apache 2.0) in Core ML (Dadm-n/lama-dilated-coreml, 512×512, 6 bit):
/// ridipinge le zone nascoste dietro gli oggetti in primo piano.
/// Ingressi "image" (RGB 0–1) e "mask" (1 = da riempire); uscita "inpainted_image" (RGB 0–1).
/// Nomi, tipi e dimensioni vengono letti dal modello; se manca, la ricostruzione va avanti senza.
final class LaMaInpainter: CropInpainter, @unchecked Sendable {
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

    var modelWidth: Int { width }
    var modelHeight: Int { height }

    static func load() throws -> LaMaInpainter {
        let config = MLModelConfiguration()
        config.computeUnits = .all
        return try LaMaInpainter(model: MLModel(contentsOf: try compiledURL(), configuration: config))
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

        let filled = try predict(rgba: rgba, mask: small)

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

    /// Esegue LaMa su un'immagine RGBA e una maschera già alla risoluzione del modello.
    func predict(rgba: [UInt8], mask: [Bool]) throws -> [Float] {
        let input = try MLDictionaryFeatureProvider(dictionary: [
            imageName: try imageFeature(rgba),
            maskName: try maskFeature(mask),
        ])
        let output = try model.prediction(from: input)
        guard let value = output.featureValue(for: outputName) else {
            throw InpaintError.badModel("manca \"\(outputName)\"")
        }
        return try readRGB(value)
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
