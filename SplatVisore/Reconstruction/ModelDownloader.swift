import Foundation
import UIKit

/// Scarica il modello SHARP (Core ML, ~2,7 GB) da Hugging Face direttamente nella cartella
/// Documenti dell'app: Documenti/sharp.mlpackage. Così non serve né un Mac né il PC.
/// File e dimensioni presi dall'API di Hugging Face (pearsonkyle/Sharp-coreml).
@MainActor
final class ModelDownloader: ObservableObject {
    struct Item {
        let path: String
        let size: Int64
    }

    enum DownloadError: LocalizedError {
        case http(Int)
        case sizeMismatch(String)

        var errorDescription: String? {
            switch self {
            case .http(let code): return "Download non riuscito (HTTP \(code)). Riprova."
            case .sizeMismatch(let path): return "File incompleto: \(path). Riprova."
            }
        }
    }

    static let baseURL = URL(string: "https://huggingface.co/pearsonkyle/Sharp-coreml/resolve/main/sharp.mlpackage/")!
    static let items = [
        Item(path: "Manifest.json", size: 617),
        Item(path: "Data/com.apple.CoreML/model.mlmodel", size: 938_769),
        Item(path: "Data/com.apple.CoreML/weights/weight.bin", size: 2_672_576_384),
    ]
    static var totalBytes: Int64 { items.reduce(0) { $0 + $1.size } }

    static var packageURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("sharp.mlpackage", isDirectory: true)
    }

    @Published private(set) var progress: Double = 0
    @Published private(set) var isDownloading = false
    @Published private(set) var isInstalled = ModelDownloader.checkInstalled()
    @Published var error: String?

    private let delegate = DownloadDelegate()

    /// Modello disponibile: incluso nell'app, già compilato in cache, oppure scaricato per intero.
    static func checkInstalled() -> Bool {
        if Bundle.main.url(forResource: "sharp", withExtension: "mlmodelc") != nil { return true }
        if let support = try? FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                                      appropriateFor: nil, create: false),
           FileManager.default.fileExists(atPath: support.appendingPathComponent("sharp.mlmodelc").path) {
            return true
        }
        return items.allSatisfy { fileSize(packageURL.appendingPathComponent($0.path)) == $0.size }
    }

    static func fileSize(_ url: URL) -> Int64? {
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: url.path) else { return nil }
        return (attributes[.size] as? NSNumber)?.int64Value
    }

    func start() {
        guard !isDownloading else { return }
        isDownloading = true
        error = nil
        UIApplication.shared.isIdleTimerDisabled = true
        Task {
            do {
                try await downloadAll()
            } catch {
                self.error = error.localizedDescription
            }
            isInstalled = Self.checkInstalled()
            isDownloading = false
            UIApplication.shared.isIdleTimerDisabled = false
        }
    }

    private func downloadAll() async throws {
        let config = URLSessionConfiguration.default
        config.waitsForConnectivity = true
        config.timeoutIntervalForResource = 6 * 60 * 60
        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }

        var completed: Int64 = 0
        let total = Double(Self.totalBytes)
        for item in Self.items {
            let destination = Self.packageURL.appendingPathComponent(item.path)
            // Già scaricato (es. download ripreso dopo un errore): salta.
            if Self.fileSize(destination) == item.size {
                completed += item.size
                progress = Double(completed) / total
                continue
            }
            try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(),
                                                    withIntermediateDirectories: true)
            try? FileManager.default.removeItem(at: destination)

            let base = completed
            delegate.destination = destination
            delegate.onProgress = { [weak self] written in
                DispatchQueue.main.async {
                    self?.progress = Double(base + written) / total
                }
            }
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                delegate.continuation = continuation
                session.downloadTask(with: Self.baseURL.appendingPathComponent(item.path)).resume()
            }
            guard Self.fileSize(destination) == item.size else { throw DownloadError.sizeMismatch(item.path) }
            completed += item.size
            progress = Double(completed) / total
        }
    }
}

/// Delegate di URLSession (gira su una coda in background). Un download alla volta.
private final class DownloadDelegate: NSObject, URLSessionDownloadDelegate {
    var destination: URL?
    var continuation: CheckedContinuation<Void, Error>?
    var onProgress: ((Int64) -> Void)?
    private var failure: Error?
    private var lastReported: Int64 = 0

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didWriteData bytesWritten: Int64, totalBytesWritten: Int64,
                    totalBytesExpectedToWrite: Int64) {
        // Aggiorna l'interfaccia ogni ~8 MB, non a ogni pacchetto.
        if totalBytesWritten - lastReported >= 8_000_000 || totalBytesWritten < lastReported {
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
        // Il file temporaneo va spostato prima che questo metodo ritorni.
        do {
            try? FileManager.default.removeItem(at: destination)
            try FileManager.default.moveItem(at: location, to: destination)
        } catch {
            failure = error
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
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
