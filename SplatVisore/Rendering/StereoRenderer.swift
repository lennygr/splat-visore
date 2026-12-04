import Metal
import MetalKit
import MetalSplatter
import os
import simd
import UIKit

/// Impostazioni del visore usate dal renderer.
struct ViewerSettings {
    var viewer: ViewerParams = .cardboardV1
    var neckModel: Bool = true
    /// Spostamenti reali con ARKit (fotocamera posteriore scoperta); altrimenti solo rotazione.
    var positionTracking: Bool = true
    /// "Guarda e pizzica": pizzico tenuto = cammina, doppio pizzico = ricentra (serve ARKit).
    var pinchGesture: Bool = true
    /// Risoluzione delle texture degli occhi rispetto all'altezza dello schermo.
    var renderScale: Float = 1.0
    /// Deve coincidere con GaussianConversion.Settings.worldScale.
    var worldScale: Float = 10
}

/// Disegna la scena due volte (occhio sinistro e destro) e applica la distorsione delle lenti.
///
/// MetalSplatter supporta già più viste per il Vision Pro (vertex amplification su una texture
/// array a 2 strati). Su iPhone usiamo lo stesso percorso: un solo passaggio per entrambi gli occhi.
/// Se il dispositivo non supportasse l'amplificazione, si disegna un occhio alla volta.
@MainActor
final class StereoRenderer: NSObject, MTKViewDelegate {
    private static let log = Logger(subsystem: Bundle.main.bundleIdentifier ?? "SplatVisore", category: "StereoRenderer")
    private static let maxFramesInFlight = 2

    let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let splatRenderer: SplatRenderer
    private let useAmplification: Bool
    private let distortionPipeline: MTLRenderPipelineState
    private let colorFormat: MTLPixelFormat
    private let inFlight = DispatchSemaphore(value: StereoRenderer.maxFramesInFlight)

    let tracker: HeadPoseProvider
    var settings: ViewerSettings {
        didSet {
            tracker.neckModelEnabled = settings.neckModel
            needsLayout = true
        }
    }

    private var lens: CardboardLens?

    /// Centri delle lenti sullo schermo (frazioni), per il mirino del pizzico.
    var lensCenterFractions: [CGPoint]? {
        lens.map { lens in Eye.allCases.map { lens.lensCenterFraction($0) } }
    }
    private var eyeTexture: MTLTexture?
    private var eyeSliceViews: [MTLTexture] = []
    private var eyeSize = 0
    private typealias MeshBuffers = (positions: MTLBuffer, uvs: MTLBuffer, indices: MTLBuffer, count: Int)
    private var meshes: [MeshBuffers] = []
    private var drawableSize: CGSize = .zero
    private var needsLayout = true

    static func make(device: MTLDevice,
                     view: MTKView,
                     splats: MetalBuffer<EncodedSplatPoint>,
                     settings: ViewerSettings,
                     tracker: HeadPoseProvider) async throws -> StereoRenderer {
        view.device = device
        view.colorPixelFormat = .bgra8Unorm_srgb
        view.depthStencilPixelFormat = .invalid
        view.sampleCount = 1
        view.preferredFramesPerSecond = 60
        view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)

        let amplification = device.supportsVertexAmplificationCount(2)
        let splatRenderer = try SplatRenderer(device: device,
                                              colorFormat: view.colorPixelFormat,
                                              depthFormat: .invalid,
                                              sampleCount: 1,
                                              maxViewCount: amplification ? 2 : 1,
                                              maxSimultaneousRenders: maxFramesInFlight * 2,
                                              highQualityDepth: false)
        let chunk = SplatChunk(splats: splats)
        await splatRenderer.addChunk(chunk)

        return try StereoRenderer(device: device, view: view, splatRenderer: splatRenderer,
                                  useAmplification: amplification, settings: settings, tracker: tracker)
    }

    private init(device: MTLDevice, view: MTKView, splatRenderer: SplatRenderer,
                 useAmplification: Bool, settings: ViewerSettings, tracker: HeadPoseProvider) throws {
        self.device = device
        guard let queue = device.makeCommandQueue() else { throw RendererError.metal("command queue") }
        self.commandQueue = queue
        self.splatRenderer = splatRenderer
        self.useAmplification = useAmplification
        self.settings = settings
        self.tracker = tracker
        self.colorFormat = view.colorPixelFormat

        guard let library = device.makeDefaultLibrary(),
              let vertex = library.makeFunction(name: "distortionVertex"),
              let fragment = library.makeFunction(name: "distortionFragment")
        else { throw RendererError.metal("shader di distorsione") }
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.label = "Distortion"
        descriptor.vertexFunction = vertex
        descriptor.fragmentFunction = fragment
        descriptor.colorAttachments[0].pixelFormat = view.colorPixelFormat
        self.distortionPipeline = try device.makeRenderPipelineState(descriptor: descriptor)

        super.init()
        tracker.neckModelEnabled = settings.neckModel
        Self.log.info("Amplificazione vertici: \(useAmplification)")
    }

    enum RendererError: LocalizedError {
        case metal(String)
        var errorDescription: String? {
            if case .metal(let what) = self { return "Errore Metal: \(what)" }
            return nil
        }
    }

    // MARK: - Layout

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        drawableSize = size
        needsLayout = true
    }

    private func layoutIfNeeded() {
        guard needsLayout, drawableSize.width > 0, drawableSize.height > 0 else { return }
        needsLayout = false

        // Schermo in orizzontale: larghezza = lato lungo.
        let width = Int(max(drawableSize.width, drawableSize.height))
        let height = Int(min(drawableSize.width, drawableSize.height))
        let lens = CardboardLens(params: settings.viewer, widthPixels: width, heightPixels: height,
                                 dpi: DisplayInfo.dpi)
        self.lens = lens

        meshes = Eye.allCases.compactMap { (eye: Eye) -> MeshBuffers? in
            let mesh = lens.mesh(eye)
            guard let p = device.makeBuffer(bytes: mesh.positions, length: mesh.positions.count * MemoryLayout<SIMD2<Float>>.stride),
                  let uv = device.makeBuffer(bytes: mesh.uvs, length: mesh.uvs.count * MemoryLayout<SIMD2<Float>>.stride),
                  let idx = device.makeBuffer(bytes: mesh.indices, length: mesh.indices.count * MemoryLayout<UInt32>.stride)
            else { return nil }
            return (positions: p, uvs: uv, indices: idx, count: mesh.indices.count)
        }

        // Texture degli occhi: quadrate (campo visivo 80°×80° con Cardboard V1).
        eyeSize = max(256, Int(Float(height) * settings.renderScale))
        let desc = MTLTextureDescriptor()
        desc.textureType = .type2DArray
        desc.arrayLength = 2
        desc.pixelFormat = colorFormat
        desc.width = eyeSize
        desc.height = eyeSize
        desc.usage = [.renderTarget, .shaderRead]
        desc.storageMode = .private
        eyeTexture = device.makeTexture(descriptor: desc)
        eyeSliceViews = (0..<2).compactMap { slice in
            eyeTexture?.makeTextureView(pixelFormat: colorFormat, textureType: .type2D,
                                        levels: 0..<1, slices: slice..<(slice + 1))
        }
    }

    // MARK: - Disegno

    func draw(in view: MTKView) {
        layoutIfNeeded()
        guard let lens, let eyeTexture, meshes.count == 2, splatRenderer.isReadyToRender else { return }
        guard let drawable = view.currentDrawable else { return }

        _ = inFlight.wait(timeout: .distantFuture)
        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            inFlight.signal()
            return
        }
        let semaphore = inFlight
        commandBuffer.addCompletedHandler { _ in semaphore.signal() }

        let orientation = view.window?.windowScene?.interfaceOrientation ?? .landscapeRight
        let pose = tracker.currentPose(interfaceOrientation: orientation)
            ?? HeadPose(orientation: simd_quatf(angle: 0, axis: SIMD3(0, 1, 0)), position: .zero)
        let viewports = Eye.allCases.map { viewport(for: $0, pose: pose, lens: lens) }

        var rendered = false
        do {
            if useAmplification {
                rendered = try splatRenderer.render(viewports: viewports,
                                                    colorTexture: eyeTexture,
                                                    colorStoreAction: .store,
                                                    depthTexture: nil,
                                                    rasterizationRateMap: nil,
                                                    renderTargetArrayLength: 2,
                                                    to: commandBuffer)
            } else if eyeSliceViews.count == 2 {
                let left = try splatRenderer.render(viewports: [viewports[0]], colorTexture: eyeSliceViews[0],
                                                    colorStoreAction: .store, depthTexture: nil,
                                                    rasterizationRateMap: nil, renderTargetArrayLength: 0,
                                                    to: commandBuffer)
                let right = try splatRenderer.render(viewports: [viewports[1]], colorTexture: eyeSliceViews[1],
                                                     colorStoreAction: .store, depthTexture: nil,
                                                     rasterizationRateMap: nil, renderTargetArrayLength: 0,
                                                     to: commandBuffer)
                rendered = left && right
            }
        } catch {
            Self.log.error("Render fallito: \(error.localizedDescription)")
        }

        if rendered {
            encodeDistortion(commandBuffer: commandBuffer, target: drawable.texture, eyes: eyeTexture)
            commandBuffer.present(drawable)
        }
        commandBuffer.commit()
    }

    private func viewport(for eye: Eye, pose: HeadPose, lens: CardboardLens) -> SplatRenderer.ViewportDescriptor {
        let s = settings.worldScale
        let headPosition = pose.position * s
        let eyeWorld = headPosition + pose.orientation.act(SIMD3(lens.eyeOffset(eye) * s, 0, 0))
        let worldFromEye = MatrixMath.translation(eyeWorld) * MatrixMath.rotation(pose.orientation)
        let viewMatrix = worldFromEye.inverse
        let projection = lens.projection(eye, near: 0.05 * s, far: 500 * s)
        let viewport = MTLViewport(originX: 0, originY: 0,
                                   width: Double(eyeSize), height: Double(eyeSize),
                                   znear: 0, zfar: 1)
        return SplatRenderer.ViewportDescriptor(viewport: viewport,
                                                projectionMatrix: projection,
                                                viewMatrix: viewMatrix,
                                                screenSize: SIMD2(eyeSize, eyeSize))
    }

    private func encodeDistortion(commandBuffer: MTLCommandBuffer, target: MTLTexture, eyes: MTLTexture) {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { return }
        encoder.label = "Distortion"
        encoder.setRenderPipelineState(distortionPipeline)
        encoder.setViewport(MTLViewport(originX: 0, originY: 0,
                                        width: Double(target.width), height: Double(target.height),
                                        znear: 0, zfar: 1))
        encoder.setFragmentTexture(eyes, index: 0)
        for eye in Eye.allCases {
            let mesh = meshes[eye.rawValue]
            var slice = UInt32(eye.rawValue)
            encoder.setVertexBuffer(mesh.positions, offset: 0, index: 0)
            encoder.setVertexBuffer(mesh.uvs, offset: 0, index: 1)
            encoder.setFragmentBytes(&slice, length: MemoryLayout<UInt32>.size, index: 0)
            encoder.drawIndexedPrimitives(type: .triangleStrip, indexCount: mesh.count,
                                          indexType: .uint32, indexBuffer: mesh.indices,
                                          indexBufferOffset: 0)
        }
        encoder.endEncoding()
    }
}

/// Densità dello schermo (punti per pollice), dalla tabella `resolutions.csv` del Cardboard SDK.
enum DisplayInfo {
    static var dpi: Float {
        var systemInfo = utsname()
        uname(&systemInfo)
        let machine = withUnsafePointer(to: &systemInfo.machine) {
            $0.withMemoryRebound(to: CChar.self, capacity: 1) { String(cString: $0) }
        }
        return table[machine] ?? 460
    }

    private static let table: [String: Float] = [
        "iPhone18,1": 460, // iPhone 17 Pro
        "iPhone18,2": 460, // iPhone 17 Pro Max
        "iPhone18,3": 460, // iPhone 17
        "iPhone18,4": 460, // iPhone Air
    ]
}
