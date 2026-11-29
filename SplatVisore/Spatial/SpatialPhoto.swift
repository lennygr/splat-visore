import CoreGraphics
import Foundation
import ImageIO
import simd

/// Una foto pronta per la ricostruzione: l'immagine principale con la sua focale in pixel,
/// più (se la foto è spaziale) la coppia stereo con baseline e intrinseci, per la fase 4.
struct SpatialPhoto {
    struct Eye {
        let image: CGImage
        /// Matrice intrinseca 3x3 (riga per riga), in pixel di `image`.
        let intrinsics: [Double]?
        /// Posizione della camera (metri) nel riferimento della camera sinistra.
        let position: SIMD3<Double>?
    }

    /// Immagine data a SHARP (già orientata e ridimensionata).
    let image: CGImage
    /// Focale in pixel di `image`.
    let focalLengthPixels: Double
    let left: Eye?
    let right: Eye?
    /// Distanza tra le due camere in metri (Apple: 19,2 mm sui video spaziali di iPhone 15 Pro).
    let baselineMeters: Double?
    /// Spostamento orizzontale consigliato da Apple, frazione della larghezza (es. 0,02).
    let disparityAdjustment: Double?

    var isSpatial: Bool { left != nil && right != nil }
}

enum SpatialPhotoError: LocalizedError {
    case cannotOpen
    case cannotDecode

    var errorDescription: String? {
        switch self {
        case .cannotOpen: return "Non riesco ad aprire la foto."
        case .cannotDecode: return "Non riesco a decodificare l'immagine."
        }
    }
}

enum SpatialPhotoLoader {
    /// Lato lungo massimo delle immagini caricate (SHARP lavora comunque a 1536×1536).
    static let maxPixelSize = 2048

    static func load(data: Data) throws -> SpatialPhoto {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else {
            throw SpatialPhotoError.cannotOpen
        }

        if let indexes = stereoImageIndexes(source) {
            let left = try loadEye(source, index: indexes.left)
            let right = try loadEye(source, index: indexes.right)
            let groupProps = groupProperties(source, index: indexes.left)
            let disparity = (groupProps?[kCGImagePropertyGroupImageDisparityAdjustment as String] as? Int).map { Double($0) / 1e4 }

            var baseline: Double?
            if let pl = left.eye.position, let pr = right.eye.position {
                baseline = simd_distance(pl, pr)
            }

            // Per SHARP usiamo l'occhio sinistro: ha intrinseci noti ed è il riferimento
            // per la profondità stereo della fase 4. (L'immagine mono di qualità più alta,
            // presente sugli iPhone 16 e successivi, ha un'inquadratura diversa.)
            let focal = left.focalPixels ?? defaultFocal(for: left.eye.image)
            return SpatialPhoto(image: left.eye.image,
                                focalLengthPixels: focal,
                                left: left.eye,
                                right: right.eye,
                                baselineMeters: baseline,
                                disparityAdjustment: disparity)
        }

        // Foto normale: immagine principale + focale dagli EXIF.
        let index = CGImageSourceGetPrimaryImageIndex(source)
        guard let image = orientedImage(source, index: index) else { throw SpatialPhotoError.cannotDecode }
        let props = CGImageSourceCopyPropertiesAtIndex(source, index, nil) as? [String: Any]
        let focal = exifFocalPixels(props, image: image) ?? defaultFocal(for: image)
        return SpatialPhoto(image: image, focalLengthPixels: focal, left: nil, right: nil,
                            baselineMeters: nil, disparityAdjustment: nil)
    }

    // MARK: - Gruppo stereo (documentazione Apple / forum, risposta accettata)

    static func stereoImageIndexes(_ source: CGImageSource) -> (left: Int, right: Int)? {
        guard let props = CGImageSourceCopyProperties(source, nil) as? [String: Any],
              let groups = props[kCGImagePropertyGroups as String] as? [[String: Any]],
              let group = groups.first(where: {
                  ($0[kCGImagePropertyGroupType as String] as? String) == (kCGImagePropertyGroupTypeStereoPair as String)
              }),
              let left = group[kCGImagePropertyGroupImageIndexLeft as String] as? Int,
              let right = group[kCGImagePropertyGroupImageIndexRight as String] as? Int
        else { return nil }
        return (left: left, right: right)
    }

    private static func groupProperties(_ source: CGImageSource, index: Int) -> [String: Any]? {
        guard let props = CGImageSourceCopyPropertiesAtIndex(source, index, nil) as? [String: Any] else { return nil }
        if let groups = props[kCGImagePropertyGroups as String] as? [[String: Any]] { return groups.first }
        return props[kCGImagePropertyGroups as String] as? [String: Any]
    }

    // MARK: - Singolo occhio

    private static func loadEye(_ source: CGImageSource, index: Int) throws -> (eye: SpatialPhoto.Eye, focalPixels: Double?) {
        guard let image = orientedImage(source, index: index) else { throw SpatialPhotoError.cannotDecode }
        let props = CGImageSourceCopyPropertiesAtIndex(source, index, nil) as? [String: Any]
        let heif = props?[kCGImagePropertyHEIFDictionary as String] as? [String: Any]

        let originalWidth = (props?[kCGImagePropertyPixelWidth as String] as? Int) ?? image.width
        let originalHeight = (props?[kCGImagePropertyPixelHeight as String] as? Int) ?? image.height
        let scale = Double(max(image.width, image.height)) / Double(max(originalWidth, originalHeight))

        var intrinsics: [Double]?
        var focal: Double?
        if let model = heif?[kIIOMetadata_CameraModelKey as String] as? [String: Any],
           let k = model[kIIOCameraModel_Intrinsics as String] as? [Double], k.count == 9 {
            // Riportiamo gli intrinseci alla risoluzione caricata.
            // Nota: se la foto avesse una rotazione EXIF di 90°, cx/cy andrebbero scambiati;
            // usiamo solo la focale (uguale su x e y nelle foto spaziali) e il centro immagine.
            intrinsics = [k[0] * scale, k[1], k[2] * scale,
                          k[3], k[4] * scale, k[5] * scale,
                          k[6], k[7], k[8]]
            focal = k[0] * scale
        }

        var position: SIMD3<Double>?
        if let extrinsics = heif?[kIIOMetadata_CameraExtrinsicsKey as String] as? [String: Any],
           let p = extrinsics[kIIOCameraExtrinsics_Position as String] as? [Double], p.count == 3 {
            position = SIMD3(p[0], p[1], p[2])
        }

        if focal == nil { focal = exifFocalPixels(props, image: image) }
        return (SpatialPhoto.Eye(image: image, intrinsics: intrinsics, position: position), focal)
    }

    /// Immagine con orientamento EXIF applicato e lato lungo ≤ maxPixelSize.
    private static func orientedImage(_ source: CGImageSource, index: Int) -> CGImage? {
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        return CGImageSourceCreateThumbnailAtIndex(source, index, options as CFDictionary)
    }

    private static func exifFocalPixels(_ props: [String: Any]?, image: CGImage) -> Double? {
        guard let exif = props?[kCGImagePropertyExifDictionary as String] as? [String: Any],
              let f35 = exif[kCGImagePropertyExifFocalLenIn35mmFilm as String] as? Double, f35 > 0
        else { return nil }
        // 36 mm = lato lungo del fotogramma 35 mm.
        return f35 / 36.0 * Double(max(image.width, image.height))
    }

    /// Circa 26 mm equivalenti (fotocamera principale iPhone).
    private static func defaultFocal(for image: CGImage) -> Double {
        26.0 / 36.0 * Double(max(image.width, image.height))
    }
}
