// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
// SwiftUI view for displaying decoded video stream

import SwiftUI
import AVFoundation
import CoreVideo
import MetalKit
import os.log

private let videoViewLog = OSLog(subsystem: "com.pylux.stream", category: "StreamVideoView")

/// UIViewRepresentable that displays video via AVSampleBufferDisplayLayer.
/// Attach a PyluxVideoDecoder via setDecoder to receive decoded frames.
struct StreamVideoView: UIViewRepresentable {
    let aspectRatio: CGFloat
    var displayMode: DisplayMode = .fit
    var upscaleMode: UpscaleMode = .off
    var upscaleTarget: UpscaleTarget = .native
    var upscaleSharpness: Double = 0.45
    var onViewCreated: ((StreamVideoUIView) -> Void)?

    init(
        aspectRatio: CGFloat = 16.0 / 9.0,
        displayMode: DisplayMode = .fit,
        upscaleMode: UpscaleMode = .off,
        upscaleTarget: UpscaleTarget = .native,
        upscaleSharpness: Double = 0.45,
        onViewCreated: ((StreamVideoUIView) -> Void)? = nil
    ) {
        self.aspectRatio = aspectRatio
        self.displayMode = displayMode
        self.upscaleMode = upscaleMode
        self.upscaleTarget = upscaleTarget
        self.upscaleSharpness = upscaleSharpness
        self.onViewCreated = onViewCreated
    }

    private var renderConfig: MetalRenderConfig {
        MetalRenderConfig(
            displayMode: displayMode,
            upscaleMode: upscaleMode,
            upscaleTarget: upscaleTarget,
            sharpness: Float(upscaleSharpness)
        )
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(aspectRatio: aspectRatio)
    }

    func makeUIView(context: Context) -> StreamVideoUIView {
        let view = StreamVideoUIView()
        view.coordinator = context.coordinator
        view.setupDisplayLayer()
        view.updateRenderConfig(renderConfig)
        let b = view.bounds
        os_log(.default, log: videoViewLog, "[StreamVideoView] makeUIView created bounds=%.0fx%.0f (may be 0 before layout)", b.width, b.height)
        onViewCreated?(view)
        return view
    }

    func updateUIView(_ uiView: StreamVideoUIView, context: Context) {
        context.coordinator.aspectRatio = aspectRatio
        uiView.updateRenderConfig(renderConfig)
        let b = uiView.bounds
        if b.width > 0 && b.height > 0 && (context.coordinator.lastLoggedBounds?.width != b.width || context.coordinator.lastLoggedBounds?.height != b.height) {
            os_log(.default, log: videoViewLog, "[StreamVideoView] updateUIView bounds=%.0fx%.0f", b.width, b.height)
            context.coordinator.lastLoggedBounds = b
        }
    }

    class Coordinator {
        var aspectRatio: CGFloat
        var lastLoggedBounds: CGRect?
        init(aspectRatio: CGFloat) { self.aspectRatio = aspectRatio }
    }
}

/// UIView that hosts AVSampleBufferDisplayLayer for video display, with an optional
/// Metal overlay for Spatial Fill + CAS sharpening.
final class StreamVideoUIView: UIView {
    weak var coordinator: StreamVideoView.Coordinator?
    private var metalView: MTKView?
    private var metalRenderer: MetalStreamVideoRenderer?

    override class var layerClass: AnyClass { AVSampleBufferDisplayLayer.self }

    override init(frame: CGRect) {
        super.init(frame: frame)
        clipsToBounds = true
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        clipsToBounds = true
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        metalView?.frame = bounds
    }

    private func ensureMetalView() {
        guard metalView == nil else { return }
        let mv = MTKView(frame: bounds)
        mv.isOpaque = true
        mv.isUserInteractionEnabled = false
        mv.backgroundColor = .black
        mv.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        guard let renderer = MetalStreamVideoRenderer(metalView: mv) else { return }
        addSubview(mv)
        metalView = mv
        metalRenderer = renderer
    }

    /// Thread-safe: called from VideoToolbox decoder callback thread.
    func enqueuePixelBuffer(_ pixelBuffer: CVPixelBuffer) {
        metalRenderer?.enqueue(pixelBuffer)
    }

	func setupDisplayLayer() {
		guard let avLayer = layer as? AVSampleBufferDisplayLayer else { return }
		avLayer.videoGravity = .resizeAspect
		avLayer.backgroundColor = UIColor.black.cgColor
		os_log(.default, log: videoViewLog, "[StreamVideoUIView] setupDisplayLayer ok")
    }

    func updateRenderConfig(_ config: MetalRenderConfig) {
        let useMetal = (config.displayMode == .spatialFill) || (config.upscaleMode != .off)
        if useMetal {
            ensureMetalView()
        }
        metalRenderer?.updateConfig(config)
        metalRenderer?.setActive(useMetal)
        metalView?.isHidden = !useMetal

        let gravity: AVLayerVideoGravity
        switch config.displayMode {
        case .fit, .spatialFill: gravity = .resizeAspect
        case .zoom: gravity = .resizeAspectFill
        case .stretch: gravity = .resize
        }
        guard let avLayer = layer as? AVSampleBufferDisplayLayer else { return }
        if avLayer.videoGravity == gravity { return }
        avLayer.videoGravity = gravity
        // Nudge the layer to re-apply videoGravity (otherwise it can look like "fit" until layout/orientation changes).
        avLayer.flush()
        setNeedsLayout()
        layoutIfNeeded()
    }

    /// Display layer for attaching to VideoDecoder.
    var videoDisplayLayer: AVSampleBufferDisplayLayer? {
        layer as? AVSampleBufferDisplayLayer
    }
}
