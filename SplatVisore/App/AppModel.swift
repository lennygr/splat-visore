import Foundation
import Metal
import MetalSplatter
import PhotosUI
import SwiftUI

/// Scena pronta da mostrare nel visore.
struct LoadedScene: Identifiable {
    let id = UUID()
    let name: String
    let splats: MetalBuffer<EncodedSplatPoint>
}

@MainActor
final class AppModel: ObservableObject {
    @Published var status: String = "Scegli una foto spaziale (o normale) dalla libreria."
    @Published var isWorking = false
    @Published var lastError: String?
    @Published var scenes: [SavedScene] = SceneStore.list()
    @Published var activeScene: LoadedScene?

    let device: MTLDevice? = MTLCreateSystemDefaultDevice()
    private var sharp: SharpModel?

    /// Fase 1: foto -> SHARP -> splat -> salvataggio -> visore.
    /// - Parameter keepFraction: frazione di splat da tenere (meno splat = più fluido).
    func process(_ item: PhotosPickerItem, keepFraction: Double) async {
        guard let device else { lastError = "Metal non disponibile."; return }
        isWorking = true
        lastError = nil
        defer { isWorking = false }

        do {
            status = "Carico la foto…"
            guard let data = try await item.loadTransferable(type: Data.self) else {
                throw SpatialPhotoError.cannotOpen
            }
            let photo = try await Task.detached(priority: .userInitiated) {
                try SpatialPhotoLoader.load(data: data)
            }.value

            if photo.isSpatial {
                let baseline = photo.baselineMeters.map { String(format: "%.1f mm", $0 * 1000) } ?? "n/d"
                status = "Foto spaziale (baseline \(baseline)). Carico SHARP…"
            } else {
                status = "Foto normale. Carico SHARP…"
            }

            if sharp == nil {
                sharp = try await SharpModel.load()
            }
            guard let model = sharp else { throw SharpError.modelMissing }

            status = "Ricostruisco la scena in 3D (può richiedere un minuto)…"
            let start = Date()
            let settings = GaussianConversion.Settings(keepFraction: Float(keepFraction),
                                                       worldScale: ViewerSettings().worldScale)
            let buffer = try await Task.detached(priority: .userInitiated) {
                let output = try model.predict(image: photo.image, focalLengthPixels: photo.focalLengthPixels)
                return try GaussianConversion.makeSplatBuffer(from: output,
                                                              imageWidth: photo.image.width,
                                                              imageHeight: photo.image.height,
                                                              focalLengthPixels: photo.focalLengthPixels,
                                                              settings: settings,
                                                              device: device)
            }.value
            let seconds = Date().timeIntervalSince(start)

            let formatter = DateFormatter()
            formatter.dateStyle = .short
            formatter.timeStyle = .short
            let meta = SavedScene(id: UUID(),
                                  name: "Scena \(formatter.string(from: Date()))",
                                  date: Date(),
                                  splatCount: buffer.count,
                                  isSpatial: photo.isSpatial,
                                  baselineMeters: photo.baselineMeters)
            try SceneStore.save(buffer, meta: meta)
            scenes = SceneStore.list()

            status = String(format: "Fatto in %.0f s: %ld splat.", seconds, buffer.count)
            activeScene = LoadedScene(name: meta.name, splats: buffer)
        } catch {
            lastError = error.localizedDescription
            status = "Errore."
        }
    }

    func open(_ scene: SavedScene) {
        guard let device else { return }
        do {
            let buffer = try SceneStore.load(scene, device: device)
            activeScene = LoadedScene(name: scene.name, splats: buffer)
        } catch {
            lastError = error.localizedDescription
        }
    }

    func delete(_ scene: SavedScene) {
        SceneStore.delete(scene)
        scenes = SceneStore.list()
    }
}
