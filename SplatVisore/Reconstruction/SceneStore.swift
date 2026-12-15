import Foundation
import ImageIO
import Metal
import MetalSplatter
import simd
import UIKit

/// Scena salvata: gli splat già convertiti, per riaprirli senza rifare la ricostruzione.
struct SavedScene: Codable, Identifiable, Hashable {
    let id: UUID
    var name: String
    let date: Date
    let splatCount: Int
    let isSpatial: Bool
    let baselineMeters: Double?
    /// v15: colore di nebbia (sRGB 0–1) dove non c'è niente; nil = nero (scene importate o catturate).
    var fogColor: [Float]? = nil
    /// v15: distanza D della nebbia (metri): 1 − exp(−d/D). nil = nessuna nebbia a distanza.
    var fogDistance: Float? = nil
    /// v15: "Mondo" creato da una foto (con zona percorribile).
    var isWorld: Bool? = nil
    /// v15: la foto ha i dati per "Crea mondo" (profondità, focale, pavimento).
    var hasBasis: Bool? = nil
    /// v15: "Ambiente" della foto (indoor/mixed/outdoor; v16 anche landscape).
    var sceneKind: String? = nil
    /// v16: splat dello strato lontano, in fondo al file (sola rotazione, niente nebbia).
    var farCount: Int? = nil
    /// v16: splat generati da "Crea mondo", subito prima dello strato lontano (nebbia a distanza).
    var generatedCount: Int? = nil
    /// v16: tipo per i filtri ("photo", "world", "capture", "import"; v17 "generated"); nil = scena precedente.
    var source: String? = nil
    /// v17 (Generato): foto 3D di partenza, seme e "Quanto in giro", per "Rigenera".
    var photoID: UUID? = nil
    var seed: UInt64? = nil
    var roam: String? = nil

    enum Kind: String, CaseIterable {
        case photo, world, capture, imported = "import"
        case generated

        var label: String {
            switch self {
            case .photo: return "Foto 3D"
            case .world: return "Mondo"
            case .capture: return "Cattura"
            case .imported: return "Importata"
            case .generated: return "Generato"
            }
        }
    }

    /// Tipo della scena; per quelle precedenti alla v16 si deduce dai dati salvati e dal nome.
    var kind: Kind {
        if let source, let kind = Kind(rawValue: source) { return kind }
        if isWorld == true { return .world }
        if hasBasis == true || name.hasPrefix("Foto 3D") || name.hasPrefix("Scena ") { return .photo }
        if name.hasPrefix("Ambiente") { return .capture }
        return .imported
    }

    /// "Crea mondo" possibile: foto 3D con i dati della foto (v15 e successive).
    var canMakeWorld: Bool { hasBasis == true }
}

/// Dati della foto per "Crea mondo", salvati accanto alla scena.
struct BasisInfo: Codable {
    var width: Int
    var height: Int
    var focal: Float
    var floor: FloorPlane?
    var fogColor: [Float]
    var scene: String
    /// v17: disparità metrica del cielo (Genera mondo); nil nelle foto 3D precedenti.
    var skyInverse: Float? = nil
}

enum SceneStore {
    static var folder: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let url = docs.appendingPathComponent("Scene", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private static func dataURL(_ id: UUID) -> URL { folder.appendingPathComponent("\(id.uuidString).splatbin") }
    private static func metaURL(_ id: UUID) -> URL { folder.appendingPathComponent("\(id.uuidString).json") }
    private static func zoneURL(_ id: UUID) -> URL { folder.appendingPathComponent("\(id.uuidString).zone") }
    private static func basisURL(_ id: UUID) -> URL { folder.appendingPathComponent("\(id.uuidString).basis") }
    private static func depthURL(_ id: UUID) -> URL { folder.appendingPathComponent("\(id.uuidString).depth") }
    private static func colorsURL(_ id: UUID) -> URL { folder.appendingPathComponent("\(id.uuidString).rgba") }
    static func panoramaColorURL(_ id: UUID) -> URL { folder.appendingPathComponent("\(id.uuidString).panorgb") }
    static func panoramaDepthURL(_ id: UUID) -> URL { folder.appendingPathComponent("\(id.uuidString).panodepth") }
    static func panoramaJPEGURL(_ id: UUID) -> URL { folder.appendingPathComponent("\(id.uuidString).pano.jpg") }
    static func thumbnailURL(_ id: UUID) -> URL { folder.appendingPathComponent("\(id.uuidString).jpg") }

    static func list() -> [SavedScene] {
        let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        let decoder = JSONDecoder()
        return files.filter { $0.pathExtension == "json" }
            .compactMap { try? decoder.decode(SavedScene.self, from: Data(contentsOf: $0)) }
            .sorted { $0.date > $1.date }
    }

    static func save(_ buffer: MetalBuffer<EncodedSplatPoint>, meta: SavedScene) throws {
        let bytes = buffer.count * MemoryLayout<EncodedSplatPoint>.stride
        let data = Data(bytes: UnsafeRawPointer(buffer.values), count: bytes)
        try data.write(to: dataURL(meta.id), options: .atomic)
        try JSONEncoder().encode(meta).write(to: metaURL(meta.id), options: .atomic)
    }

    /// Salva splat già in un array (es. il mondo: foto livellata + splat generati).
    static func save(points: UnsafeBufferPointer<EncodedSplatPoint>, extra: UnsafeBufferPointer<EncodedSplatPoint>?,
                     meta: SavedScene) throws {
        var data = Data(buffer: points)
        if let extra { data.append(Data(buffer: extra)) }
        try data.write(to: dataURL(meta.id), options: .atomic)
        try JSONEncoder().encode(meta).write(to: metaURL(meta.id), options: .atomic)
    }

    static func load(_ meta: SavedScene, device: MTLDevice) throws -> MetalBuffer<EncodedSplatPoint> {
        try loadLayers(meta, device: device).known
    }

    /// v16: i tre strati del file: splat noti (foto), generati (Crea mondo), lontani (in fondo).
    struct Layers {
        var known: MetalBuffer<EncodedSplatPoint>
        var generated: MetalBuffer<EncodedSplatPoint>?
        var far: MetalBuffer<EncodedSplatPoint>?
    }

    static func loadLayers(_ meta: SavedScene, device: MTLDevice) throws -> Layers {
        let data = try Data(contentsOf: dataURL(meta.id), options: .mappedIfSafe)
        let stride = MemoryLayout<EncodedSplatPoint>.stride
        let count = data.count / stride
        let far = min(max(meta.farCount ?? 0, 0), count)
        let generated = min(max(meta.generatedCount ?? 0, 0), count - far)
        let known = count - far - generated
        func buffer(_ start: Int, _ n: Int) throws -> MetalBuffer<EncodedSplatPoint> {
            let buffer = try MetalBuffer<EncodedSplatPoint>(device: device, capacity: max(1, n))
            data.withUnsafeBytes { raw in
                if let base = raw.baseAddress, n > 0 {
                    UnsafeMutableRawPointer(buffer.values).copyMemory(from: base + start * stride, byteCount: n * stride)
                }
            }
            buffer.count = n
            return buffer
        }
        return Layers(known: try buffer(0, known),
                      generated: generated > 0 ? try buffer(known, generated) : nil,
                      far: far > 0 ? try buffer(known + generated, far) : nil)
    }

    /// Salva strato noto e (facoltativo) strato lontano in fondo al file.
    static func save(known: MetalBuffer<EncodedSplatPoint>, far: MetalBuffer<EncodedSplatPoint>?, meta: SavedScene) throws {
        var data = Data(bytes: UnsafeRawPointer(known.values), count: known.count * MemoryLayout<EncodedSplatPoint>.stride)
        if let far, far.count > 0 {
            data.append(Data(bytes: UnsafeRawPointer(far.values), count: far.count * MemoryLayout<EncodedSplatPoint>.stride))
        }
        try data.write(to: dataURL(meta.id), options: .atomic)
        try JSONEncoder().encode(meta).write(to: metaURL(meta.id), options: .atomic)
    }

    /// Aggiorna solo i metadati (es. rinomina, colore di nebbia calcolato all'apertura).
    static func update(_ meta: SavedScene) {
        try? JSONEncoder().encode(meta).write(to: metaURL(meta.id), options: .atomic)
    }

    // MARK: - Miniature

    /// Miniatura JPEG (lato lungo 480 px).
    static func saveThumbnail(_ image: CGImage, for id: UUID) {
        let long = max(image.width, image.height)
        let scale = min(1, 480 / Double(max(long, 1)))
        let w = max(1, Int(Double(image.width) * scale)), h = max(1, Int(Double(image.height) * scale))
        guard let context = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return }
        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        guard let small = context.makeImage(),
              let destination = CGImageDestinationCreateWithURL(thumbnailURL(id) as CFURL, "public.jpeg" as CFString, 1, nil)
        else { return }
        CGImageDestinationAddImage(destination, small, [kCGImageDestinationLossyCompressionQuality: 0.8] as CFDictionary)
        CGImageDestinationFinalize(destination)
    }

    static func thumbnail(_ id: UUID) -> UIImage? {
        UIImage(contentsOfFile: thumbnailURL(id).path)
    }

    static func hasThumbnail(_ id: UUID) -> Bool {
        FileManager.default.fileExists(atPath: thumbnailURL(id).path)
    }

    /// Splat della scena come array (senza Metal), per "Crea mondo".
    static func loadPoints(_ meta: SavedScene) throws -> [EncodedSplatPoint] {
        let data = try Data(contentsOf: dataURL(meta.id), options: .mappedIfSafe)
        let stride = MemoryLayout<EncodedSplatPoint>.stride
        let count = data.count / stride
        return data.withUnsafeBytes { raw in
            Array(UnsafeBufferPointer(start: raw.baseAddress?.assumingMemoryBound(to: EncodedSplatPoint.self), count: count))
        }
    }

    // MARK: - Zona percorribile

    static func saveZone(_ zone: WalkZone, for id: UUID) throws {
        try JSONEncoder().encode(zone).write(to: zoneURL(id), options: .atomic)
    }

    static func loadZone(_ id: UUID) -> WalkZone? {
        guard let data = try? Data(contentsOf: zoneURL(id)) else { return nil }
        return try? JSONDecoder().decode(WalkZone.self, from: data)
    }

    // MARK: - Dati della foto per "Crea mondo"

    static func saveBasis(_ basis: DepthSplats.PhotoBasis, for id: UUID) throws {
        let info = BasisInfo(width: basis.width, height: basis.height, focal: basis.focal, floor: basis.floor,
                             fogColor: [basis.fogColor.x, basis.fogColor.y, basis.fogColor.z],
                             scene: basis.scene.rawValue, skyInverse: basis.skyInverse)
        try JSONEncoder().encode(info).write(to: basisURL(id), options: .atomic)
        try basis.depth.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: depthURL(id), options: .atomic)
        if basis.rgba.count == basis.width * basis.height * 4 {
            try Data(basis.rgba).write(to: colorsURL(id), options: .atomic)
        }
    }

    /// v17: colori della griglia della foto (RGBA), per "Genera mondo".
    static func loadColors(_ id: UUID, count: Int) -> [UInt8]? {
        guard let data = try? Data(contentsOf: colorsURL(id)), data.count == count * 4 else { return nil }
        return [UInt8](data)
    }

    /// v17: "Genera mondo" possibile (foto 3D v17 con colori e profondità della griglia).
    static func canGenerate(_ id: UUID) -> Bool {
        FileManager.default.fileExists(atPath: colorsURL(id).path) && FileManager.default.fileExists(atPath: basisURL(id).path)
    }

    /// v17: panorama del mondo generato: colore RGB 8 bit e raggio (Float32, metri; 0 = lontano).
    static func savePanorama(color: [UInt8], radius: [Float], jpeg: CGImage?, for id: UUID) throws {
        try Data(color).write(to: panoramaColorURL(id), options: .atomic)
        try radius.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: panoramaDepthURL(id), options: .atomic)
        if let jpeg, let destination = CGImageDestinationCreateWithURL(panoramaJPEGURL(id) as CFURL, "public.jpeg" as CFString, 1, nil) {
            CGImageDestinationAddImage(destination, jpeg, [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary)
            CGImageDestinationFinalize(destination)
        }
    }

    static func loadPanorama(_ id: UUID, count: Int) -> (color: [UInt8], radius: [Float])? {
        guard let color = try? Data(contentsOf: panoramaColorURL(id)), color.count == count * 3,
              let radius = try? Data(contentsOf: panoramaDepthURL(id), options: .mappedIfSafe),
              radius.count == count * MemoryLayout<Float>.stride else { return nil }
        return ([UInt8](color), radius.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) })
    }

    static func loadBasis(_ id: UUID) -> (info: BasisInfo, depth: [Float])? {
        guard let infoData = try? Data(contentsOf: basisURL(id)),
              let info = try? JSONDecoder().decode(BasisInfo.self, from: infoData),
              let depthData = try? Data(contentsOf: depthURL(id), options: .mappedIfSafe),
              depthData.count == info.width * info.height * MemoryLayout<Float>.stride else { return nil }
        let depth = depthData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        return (info, depth)
    }

    static func delete(_ meta: SavedScene) {
        for url in [dataURL(meta.id), metaURL(meta.id), zoneURL(meta.id), basisURL(meta.id), depthURL(meta.id),
                    thumbnailURL(meta.id), colorsURL(meta.id), panoramaColorURL(meta.id), panoramaDepthURL(meta.id),
                    panoramaJPEGURL(meta.id)] {
            try? FileManager.default.removeItem(at: url)
        }
    }
}
