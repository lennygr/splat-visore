import Foundation
import Metal
import MetalSplatter

/// Scena salvata: gli splat già convertiti, per riaprirli senza rifare la ricostruzione.
struct SavedScene: Codable, Identifiable, Hashable {
    let id: UUID
    var name: String
    let date: Date
    let splatCount: Int
    let isSpatial: Bool
    let baselineMeters: Double?
}

enum SceneStore {
    private static var folder: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let url = docs.appendingPathComponent("Scene", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private static func dataURL(_ id: UUID) -> URL { folder.appendingPathComponent("\(id.uuidString).splatbin") }
    private static func metaURL(_ id: UUID) -> URL { folder.appendingPathComponent("\(id.uuidString).json") }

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

    static func delete(_ meta: SavedScene) {
        try? FileManager.default.removeItem(at: dataURL(meta.id))
        try? FileManager.default.removeItem(at: metaURL(meta.id))
    }
}
