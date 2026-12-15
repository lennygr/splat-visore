import ImageIO
import PhotosUI
import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// Flusso "Foto 3D" o "Mondo dalla foto" (stessa schermata, titolo diverso).
enum PhotoFlowKind: String, Hashable, Identifiable {
    case photo, world, generate

    var id: String { rawValue }
    var title: String {
        switch self {
        case .photo: return "Foto 3D"
        case .world: return "Mondo dalla foto"
        case .generate: return "Genera mondo"
        }
    }
    var action: String {
        switch self {
        case .photo: return "Crea foto 3D"
        case .world: return "Crea mondo"
        case .generate: return "Genera mondo"
        }
    }
}

struct PhotoFlowView: View {
    let kind: PhotoFlowKind
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var moebiusDownloader: MoebiusDownloader
    @Environment(\.dismiss) private var dismiss
    @AppStorage("depthScene") private var ambient: Ambient = .auto
    @AppStorage("fillMethod") private var fillMethod: FillMethod = .auto
    @AppStorage("moebiusVariant") private var moebiusVariant: MoebiusVariant = .ftPlaces2
    @AppStorage("generateRoam") private var roam: WorldGenerator.Roam = .steps

    @State private var pickerItem: PhotosPickerItem?
    @State private var photo: SpatialPhoto?
    @State private var loading = false
    @State private var error: String?
    @State private var showCamera = false
    @State private var askMoebius = false

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    preview
                    HStack(spacing: 12) {
                        PhotosPicker(selection: $pickerItem, matching: .images, preferredItemEncoding: .current) {
                            Label("Galleria", systemImage: "photo.on.rectangle")
                        }
                        .buttonStyle(OutlineButtonStyle())
                        Button {
                            showCamera = true
                        } label: {
                            Label("Scatta", systemImage: "camera")
                        }
                        .buttonStyle(OutlineButtonStyle())
                        .disabled(!UIImagePickerController.isSourceTypeAvailable(.camera))
                    }
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Ambiente")
                            .font(.headline)
                            .foregroundStyle(Theme.text)
                        Picker("Ambiente", selection: $ambient) {
                            ForEach(Ambient.allCases) { Text($0.label).tag($0) }
                        }
                        .pickerStyle(.segmented)
                        Text(ambient.hint)
                            .font(.footnote)
                            .foregroundStyle(Theme.secondary)
                    }
                    if kind == .generate {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Quanto in giro")
                                .font(.headline)
                                .foregroundStyle(Theme.text)
                            Picker("Quanto in giro", selection: $roam) {
                                ForEach(WorldGenerator.Roam.allCases) { Text($0.label).tag($0) }
                            }
                            .pickerStyle(.segmented)
                            Text(roam.hint)
                                .font(.footnote)
                                .foregroundStyle(Theme.secondary)
                        }
                        Text("Le parti fuori dalla foto sono inventate dall'AI.")
                            .font(.footnote.weight(.semibold))
                            .foregroundStyle(Theme.text)
                    }
                    if let error {
                        Text(error).font(.footnote).foregroundStyle(Theme.destructive)
                    }
                    if let downloading = moebiusDownloader.downloading {
                        ProgressView(value: moebiusDownloader.progress) {
                            Text("Scarico Moebius (\(downloading.sizeLabel))…")
                                .font(.footnote)
                                .foregroundStyle(Theme.secondary)
                        }
                        .tint(Theme.accent)
                    }
                }
                .padding(16)
            }
            VStack(spacing: 6) {
                Button(kind.action) { start() }
                    .buttonStyle(PrimaryButtonStyle())
                    .disabled(photo == nil || model.isWorking || moebiusDownloader.downloading != nil)
                Text(estimate)
                    .font(.footnote)
                    .foregroundStyle(Theme.secondary)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)
            .background(Theme.background)
        }
        .background(Theme.background.ignoresSafeArea())
        .navigationTitle(kind.title)
        .navigationBarTitleDisplayMode(.inline)
        .onChange(of: pickerItem) { _, item in
            guard let item else { return }
            Task { await load(item) }
        }
        .sheet(isPresented: $showCamera) {
            CameraPicker { data in
                showCamera = false
                guard let data else { return }
                Task { await load(data) }
            }
            .ignoresSafeArea()
        }
        .confirmationDialog("Serve il modello Moebius (\(moebiusVariant.sizeLabel))", isPresented: $askMoebius,
                            titleVisibility: .visible) {
            Button("Scarica") { moebiusDownloader.start(moebiusVariant) }
            Button("Annulla", role: .cancel) {}
        } message: {
            Text(kind == .generate ? "Genera mondo inventa con Moebius ciò che la foto non mostra: si scarica una volta sola."
                 : "Hai scelto Moebius per il riempimento: si scarica una volta sola.")
        }
    }

    @ViewBuilder
    private var preview: some View {
        ZStack(alignment: .topLeading) {
            RoundedRectangle(cornerRadius: Theme.largeCorner, style: .continuous)
                .fill(Theme.surface)
                .overlay(RoundedRectangle(cornerRadius: Theme.largeCorner, style: .continuous).stroke(Theme.border, lineWidth: 1))
            if let photo {
                Image(uiImage: UIImage(cgImage: photo.image))
                    .resizable()
                    .scaledToFill()
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .clipShape(RoundedRectangle(cornerRadius: Theme.largeCorner, style: .continuous))
                    .accessibilityLabel("Anteprima della foto")
                BadgeLabel(text: "\(photo.isSpatial ? "Foto spaziale" : "Foto normale") · \(photo.image.width) × \(photo.image.height)")
                    .padding(10)
            } else {
                VStack(spacing: 8) {
                    if loading {
                        ProgressView().tint(Theme.accent)
                    } else {
                        Image(systemName: "photo")
                            .font(.system(size: 36))
                            .foregroundStyle(Theme.secondary)
                    }
                    Text(loading ? "Apro la foto…" : "Scegli una foto dalla galleria o scattala")
                        .font(.subheadline)
                        .foregroundStyle(Theme.secondary)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .frame(height: 260)
        .clipped()
    }

    private var estimate: String {
        let photoSeconds = model.photoEstimate()
        if kind == .photo { return "Tempo stimato: circa \(durationText(photoSeconds))" }
        if kind == .generate {
            let e = model.generateEstimate(roam)
            return "\(e.calls) chiamate a Moebius: circa \(durationText(e.seconds))"
        }
        return "Tempo stimato: circa \(durationText(photoSeconds + AppModel.worldEstimate(views: 30)))"
    }

    private func start() {
        guard let photo else { return }
        if (fillMethod == .moebius || kind == .generate) && !moebiusVariant.isInstalled {
            askMoebius = true
            return
        }
        let ambient = ambient
        let makeWorld = kind == .world
        let generate: WorldGenerator.Roam? = kind == .generate ? roam : nil
        Task { await model.createFromPhoto(photo, ambient: ambient, makeWorld: makeWorld, generate: generate) }
    }

    private func load(_ item: PhotosPickerItem) async {
        loading = true
        error = nil
        defer { loading = false }
        do {
            guard let data = try await item.loadTransferable(type: Data.self) else { throw SpatialPhotoError.cannotOpen }
            await load(data)
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func load(_ data: Data) async {
        loading = true
        error = nil
        defer { loading = false }
        do {
            photo = try await Task.detached(priority: .userInitiated) { try SpatialPhotoLoader.load(data: data) }.value
        } catch {
            self.error = error.localizedDescription
        }
    }
}

/// Fotocamera di sistema (foto normale): restituisce un JPEG dritto con i metadati EXIF (focale).
struct CameraPicker: UIViewControllerRepresentable {
    let onFinish: (Data?) -> Void

    func makeCoordinator() -> Coordinator { Coordinator(onFinish: onFinish) }

    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.cameraCaptureMode = .photo
        picker.delegate = context.coordinator
        return picker
    }

    func updateUIViewController(_ controller: UIImagePickerController, context: Context) {}

    final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let onFinish: (Data?) -> Void

        init(onFinish: @escaping (Data?) -> Void) {
            self.onFinish = onFinish
        }

        func imagePickerController(_ picker: UIImagePickerController,
                                   didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            guard let image = info[.originalImage] as? UIImage else { onFinish(nil); return }
            var metadata = info[.mediaMetadata] as? [String: Any] ?? [:]
            // Immagine raddrizzata: l'orientamento nei metadati torna a 1.
            let upright = UIGraphicsImageRenderer(size: image.size, format: {
                let format = UIGraphicsImageRendererFormat()
                format.scale = image.scale
                return format
            }()).image { _ in image.draw(in: CGRect(origin: .zero, size: image.size)) }
            metadata[kCGImagePropertyOrientation as String] = 1
            if var tiff = metadata[kCGImagePropertyTIFFDictionary as String] as? [String: Any] {
                tiff[kCGImagePropertyTIFFOrientation as String] = 1
                metadata[kCGImagePropertyTIFFDictionary as String] = tiff
            }
            guard let cgImage = upright.cgImage else { onFinish(nil); return }
            let data = NSMutableData()
            guard let destination = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else {
                onFinish(nil)
                return
            }
            metadata[kCGImageDestinationLossyCompressionQuality as String] = 0.95
            CGImageDestinationAddImage(destination, cgImage, metadata as CFDictionary)
            onFinish(CGImageDestinationFinalize(destination) ? data as Data : nil)
        }

        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) {
            onFinish(nil)
        }
    }
}
