import Foundation
import Metal
import MetalSplatter
import simd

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
    /// v15: "Ambiente" della foto (indoor/mixed/outdoor).
    var sceneKind: String? = nil
}

/// Dati della foto per "Crea mondo", salvati accanto alla scena.
struct BasisInfo: Codable {
    var width: Int
    var height: Int
    var focal: Float
    var floor: FloorPlane?
    var fogColor: [Float]
    var scene: String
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
        let data = try Data(contentsOf: dataURL(meta.id), options: .mappedIfSafe)
        let stride = MemoryLayout<EncodedSplatPoint>.stride
        let count = data.count / stride
        let buffer = try MetalBuffer<EncodedSplatPoint>(device: device, capacity: max(1, count))
        data.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                UnsafeMutableRawPointer(buffer.values).copyMemory(from: base, byteCount: count * stride)
            }
        }
        buffer.count = count
        return buffer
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
                             scene: basis.scene.rawValue)
        try JSONEncoder().encode(info).write(to: basisURL(id), options: .atomic)
        try basis.depth.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: depthURL(id), options: .atomic)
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
        for url in [dataURL(meta.id), metaURL(meta.id), zoneURL(meta.id), basisURL(meta.id), depthURL(meta.id)] {
            try? FileManager.default.removeItem(at: url)
        }
    }
}
