import Darwin
import Foundation
import MoebiusMLX
import UIKit

/// Variante del modello Moebius (hustvl/Moebius, Apache 2.0; conversione MLX q4 di iky1e).
/// - ft_places2: addestrata anche su Places2 (dataset solo per ricerca): migliore per scene e sfondi.
/// - pretrained: modello base, senza Places2: la scelta prudente per la versione in vendita.
enum MoebiusVariant: String, CaseIterable, Identifiable {
    case ftPlaces2 = "ft_places2"
    case pretrained

    var id: String { rawValue }

    var label: String {
        switch self {
        case .ftPlaces2: return "ft_places2 (scene)"
        case .pretrained: return "pretrained (base)"
        }
    }

    /// Repository Hugging Face e commit fissato (file e dimensioni dall'API di Hugging Face).
    var repo: String {
        switch self {
        case .ftPlaces2: return "iky1e/moebius-ft-places2-mlx-q4-ff-spatial-vae"
        case .pretrained: return "iky1e/moebius-pretrained-mlx-q4"
        }
    }

    var revision: String {
        switch self {
        case .ftPlaces2: return "dd5bbd8d755b2b9dd23334be021ca448babfe29c"
        case .pretrained: return "f192ee0082fa414f9912d5d17ee210b9d8328151"
        }
    }

    var files: [(path: String, size: Int64)] {
        switch self {
        case .ftPlaces2:
            return [("manifest.json", 1_094),
                    ("unet_quantized_pointwise_feedforward_spatial.safetensors", 275_220_092),
                    ("vae_decoder_quantized.safetensors", 27_947_338),
                    ("vae_encoder_quantized.safetensors", 19_333_818)]
        case .pretrained:
            return [("manifest.json", 665),
                    ("unet_quantized.safetensors", 422_412_033),
                    ("vae_decoder.safetensors", 98_995_758),
                    ("vae_encoder.safetensors", 68_339_216)]
        }
    }

    var totalBytes: Int64 { files.reduce(0) { $0 + $1.size } }

    var sizeLabel: String { String(format: "%.0f MB", Double(totalBytes) / 1_000_000) }

    /// Memoria libera minima per caricarlo ed eseguirlo (picchi misurati da Moebius-MLX con la guida
    /// in serie: ~2,0 GB per ft_places2 col VAE quantizzato, ~2,5 GB per pretrained), più margine.
    var minAvailableMB: Int {
        switch self {
        case .ftPlaces2: return 2_600
        case .pretrained: return 3_200
        }
    }

    /// Application Support/Moebius/<variante> (escluso dal backup di iCloud).
    var directory: URL {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return support.appendingPathComponent("Moebius", isDirectory: true)
            .appendingPathComponent(rawValue, isDirectory: true)
    }

    var isInstalled: Bool {
        files.allSatisfy { MoebiusDownloader.fileSize(directory.appendingPathComponent($0.path)) == $0.size }
    }
}

/// Moebius (inpainting a diffusione, 0,22 B parametri) eseguito con MLX sulla GPU.
/// Lavora a 512×512: ingresso NHWC RGB in [-1, 1], maschera 1 = da riempire, `pasteBack`, seme fisso.
/// Più lento e più pesante di LaMa: viene caricato solo quando serve e liberato alla fine.
final class MoebiusInpainter: CropInpainter, @unchecked Sendable {
    enum MoebiusFillError: LocalizedError {
        case notInstalled
        case lowMemory(Int)

        var errorDescription: String? {
            switch self {
            case .notInstalled: return "modello non scaricato"
            case .lowMemory(let mb): return "memoria insufficiente (\(mb) MB liberi)"
            }
        }
    }

    let modelWidth = 512
    let modelHeight = 512
    let variant: MoebiusVariant
    private(set) var options: MoebiusGenerationOptions
    private let steps: Int
    private let guidance: Float
    private var pipeline: MoebiusPipeline?
    /// Memoria del processo (phys_footprint) più alta vista durante caricamento ed esecuzione.
    private(set) var peakMB = 0

    private init(variant: MoebiusVariant, pipeline: MoebiusPipeline, options: MoebiusGenerationOptions,
                 steps: Int, guidance: Float) {
        self.variant = variant
        self.pipeline = pipeline
        self.options = options
        self.steps = steps
        self.guidance = guidance
    }

    /// v17: seme della prossima chiamata (Genera mondo: seme del mondo + indice del tassello).
    func setSeed(_ seed: UInt64) {
        options = MoebiusGenerationOptions(steps: steps, guidanceScale: guidance, seed: seed,
                                           strength: 0.99, pasteBack: true)
    }

    /// Carica il modello dal disco. Lancia un errore (senza caricare) se la memoria libera non basta.
    static func load(variant: MoebiusVariant, steps: Int, guidance: Float, seed: UInt64) throws -> MoebiusInpainter {
        guard variant.isInstalled else { throw MoebiusFillError.notInstalled }
        try checkMemory(variant)
        // Guida in serie (due passaggi della UNet invece di uno doppio): picco più basso di ~1,3 GB.
        setenv("MOEBIUS_MLX_SERIAL_CFG", "1", 1)
        let model = try MoebiusModel.load(from: variant.directory)
        let options = MoebiusGenerationOptions(steps: steps, guidanceScale: guidance, seed: seed,
                                               strength: 0.99, pasteBack: true)
        let inpainter = MoebiusInpainter(variant: variant, pipeline: MoebiusPipeline(model: model), options: options,
                                         steps: steps, guidance: guidance)
        inpainter.peakMB = Self.footprintMB()
        return inpainter
    }

    /// Libera il modello (pesi MLX e cache).
    func unload() {
        pipeline = nil
        MoebiusRuntime.clearTransientCache()
    }

    func predict(rgba: [UInt8], mask: [Bool]) throws -> [Float] {
        guard let pipeline else { throw MoebiusFillError.notInstalled }
        try Self.checkMemory(variant, loaded: true)
        let n = modelWidth * modelHeight
        var image = [Float](repeating: 0, count: n * 3)
        var maskValues = [Float](repeating: 0, count: n)
        for i in 0..<n {
            image[i * 3] = Float(rgba[i * 4]) / 127.5 - 1
            image[i * 3 + 1] = Float(rgba[i * 4 + 1]) / 127.5 - 1
            image[i * 3 + 2] = Float(rgba[i * 4 + 2]) / 127.5 - 1
            maskValues[i] = mask[i] ? 1 : 0
        }
        let input = MoebiusImageInput(imageNHWC: image, maskNHWC: maskValues)
        let output = try pipeline.runImageRGBFloats(input: input, options: options) { [weak self] _ in
            guard let self else { return }
            self.peakMB = max(self.peakMB, Self.footprintMB())
        }
        peakMB = max(peakMB, Self.footprintMB())
        MoebiusRuntime.clearTransientCache()
        guard output.count == n * 3 else { throw MoebiusError.invalidInput("uscita di \(output.count) valori") }
        return output
    }

    /// Senza abbastanza memoria iOS chiuderebbe l'app (non si può intercettare): meglio rinunciare prima.
    /// Con il modello già caricato basta circa metà del margine (servono solo le attivazioni).
    private static func checkMemory(_ variant: MoebiusVariant, loaded: Bool = false) throws {
        guard let available = MoebiusRuntime.availableMemoryMB() else { return }
        let needed = loaded ? variant.minAvailableMB / 2 : variant.minAvailableMB
        if available < needed { throw MoebiusFillError.lowMemory(available) }
    }

    /// Memoria usata dal processo (quella che conta per iOS), in MB.
    static func footprintMB() -> Int {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Int(info.phys_footprint / 1_000_000) : 0
    }
}

/// Scarica una variante di Moebius da Hugging Face (commit fissato) in Application Support.
/// Avanzamento in byte; i file completi vengono saltati e quelli interrotti ripresi (resume data).
@MainActor
final class MoebiusDownloader: ObservableObject {
    @Published private(set) var progress: Double = 0
    @Published private(set) var downloading: MoebiusVariant?
    @Published private(set) var installed: Set<MoebiusVariant> = Set(MoebiusVariant.allCases.filter(\.isInstalled))
    @Published var error: String?

    private let delegate = MoebiusDownloadDelegate()

    nonisolated static func fileSize(_ url: URL) -> Int64? {
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: url.path) else { return nil }
        return (attributes[.size] as? NSNumber)?.int64Value
    }

    /// v16: elimina i file scaricati di una variante.
    func remove(_ variant: MoebiusVariant) {
        guard downloading != variant else { return }
        try? FileManager.default.removeItem(at: variant.directory)
        installed = Set(MoebiusVariant.allCases.filter(\.isInstalled))
    }

    func start(_ variant: MoebiusVariant) {
        guard downloading == nil else { return }
        downloading = variant
        progress = 0
        error = nil
        UIApplication.shared.isIdleTimerDisabled = true
        Task {
            do {
                try await download(variant)
            } catch {
                self.error = error.localizedDescription + " Premi di nuovo Scarica: riprende da dove si è fermato."
            }
            installed = Set(MoebiusVariant.allCases.filter(\.isInstalled))
            downloading = nil
            UIApplication.shared.isIdleTimerDisabled = false
        }
    }

    private func download(_ variant: MoebiusVariant) async throws {
        var directory = variant.directory
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? directory.setResourceValues(values)

        let config = URLSessionConfiguration.default
        config.waitsForConnectivity = true
        config.timeoutIntervalForResource = 6 * 60 * 60
        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }

        let total = Double(variant.totalBytes)
        var completed: Int64 = 0
        for file in variant.files {
            let destination = directory.appendingPathComponent(file.path)
            let resumeURL = directory.appendingPathComponent(file.path + ".resume")
            if Self.fileSize(destination) == file.size {
                completed += file.size
                progress = Double(completed) / total
                continue
            }
            try? FileManager.default.removeItem(at: destination)
            let base = completed
            delegate.destination = destination
            delegate.resumeURL = resumeURL
            delegate.onProgress = { [weak self] written in
                DispatchQueue.main.async { self?.progress = Double(base + written) / total }
            }
            let url = URL(string: "https://huggingface.co/\(variant.repo)/resolve/\(variant.revision)/\(file.path)")!
            let resumeData = try? Data(contentsOf: resumeURL)
            do {
                try await run(session: session, url: url, resumeData: resumeData)
            } catch _ where resumeData != nil {
                // Ripresa rifiutata dal server: si ricomincia il file da capo.
                try? FileManager.default.removeItem(at: resumeURL)
                try await run(session: session, url: url, resumeData: nil)
            }
            try? FileManager.default.removeItem(at: resumeURL)
            guard Self.fileSize(destination) == file.size else {
                try? FileManager.default.removeItem(at: destination)
                throw ModelDownloader.DownloadError.sizeMismatch(file.path)
            }
            completed += file.size
            progress = Double(completed) / total
        }
    }

    private func run(session: URLSession, url: URL, resumeData: Data?) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            delegate.continuation = continuation
            let task = resumeData.map { session.downloadTask(withResumeData: $0) } ?? session.downloadTask(with: url)
            task.resume()
        }
    }
}

/// Delegate di URLSession (coda in background). Un download alla volta; in caso di errore salva
/// i dati di ripresa accanto al file.
private final class MoebiusDownloadDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    var destination: URL?
    var resumeURL: URL?
    var continuation: CheckedContinuation<Void, Error>?
    var onProgress: ((Int64) -> Void)?
    private var failure: Error?
    private var lastReported: Int64 = 0

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didWriteData bytesWritten: Int64, totalBytesWritten: Int64,
                    totalBytesExpectedToWrite: Int64) {
        if totalBytesWritten - lastReported >= 4_000_000 || totalBytesWritten < lastReported {
            lastReported = totalBytesWritten
            onProgress?(totalBytesWritten)
        }
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didFinishDownloadingTo location: URL) {
        if let http = downloadTask.response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            failure = ModelDownloader.DownloadError.http(http.statusCode)
            return
        }
        guard let destination else { return }
        do {
            try? FileManager.default.removeItem(at: destination)
            try FileManager.default.moveItem(at: location, to: destination)
        } catch {
            failure = error
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error, let data = (error as NSError).userInfo[NSURLSessionDownloadTaskResumeData] as? Data,
           let resumeURL {
            try? data.write(to: resumeURL)
        }
        let result = error ?? failure
        failure = nil
        lastReported = 0
        let pending = continuation
        continuation = nil
        if let result {
            pending?.resume(throwing: result)
        } else {
            pending?.resume()
        }
    }
}
