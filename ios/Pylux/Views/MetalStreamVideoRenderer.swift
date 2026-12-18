// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
// Metal NV12 renderer with non-linear Spatial Fill (16:9 -> Duo) and CAS luma sharpening.

import CoreVideo
import Foundation
import Metal
import MetalKit
import os.lock
import os.log

private let metalLog = OSLog(subsystem: "com.pylux.stream", category: "MetalStreamVideo")

private struct SpatialFillVertexUniforms {
    var scaleX: Float
    var scaleY: Float
    var pad0: Float = 0
    var pad1: Float = 0
}

private struct SpatialFillFragmentUniforms {
    var warpStrength: Float
    var sharpenStrength: Float
    var invWidth: Float
    var invHeight: Float
    var useBT709: UInt32
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
    var pad2: UInt32 = 0
}

private struct FrameState: @unchecked Sendable {
    var pixelBuffer: CVPixelBuffer?
    var drawScheduled: Bool = false
    var active: Bool = false
}

private let spatialFillShaderSource = """
#include <metal_stdlib>
using namespace metal;

struct VertexUniforms {
    float scaleX;
    float scaleY;
    float pad0;
    float pad1;
};

struct FragmentUniforms {
    float warpStrength;
    float sharpenStrength;
    float invWidth;
    float invHeight;
    uint useBT709;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct VertexOut {
    float4 position [[position]];
    float2 texCoord;
};

vertex VertexOut sf_vertex(uint vid [[vertex_id]],
                           constant VertexUniforms &u [[buffer(0)]]) {
    const float2 positions[4] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2(-1.0,  1.0),
        float2( 1.0,  1.0)
    };
    const float2 uvs[4] = {
        float2(0.0, 1.0),
        float2(1.0, 1.0),
        float2(0.0, 0.0),
        float2(1.0, 0.0)
    };
    VertexOut out;
    out.position = float4(positions[vid].x * u.scaleX, positions[vid].y * u.scaleY, 0.0, 1.0);
    out.texCoord = uvs[vid];
    return out;
}

constexpr sampler linearSampler(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

inline float2 applySpatialFill(float2 uv, float warpStrength) {
    if (warpStrength <= 0.001f) return uv;
    float d = uv.x * 2.0f - 1.0f;
    float ad = abs(d);
    float warped = sign(d) * mix(ad, pow(ad, 1.35f), warpStrength);
    return float2(clamp(warped * 0.5f + 0.5f, 0.0f, 1.0f), uv.y);
}

inline float sampleLumaCAS(texture2d<float> lum, float2 uv, constant FragmentUniforms &u) {
    float c = lum.sample(linearSampler, uv).r;
    if (u.sharpenStrength <= 0.001f) return c;
    float n = lum.sample(linearSampler, uv + float2(0.0f, -u.invHeight)).r;
    float b = lum.sample(linearSampler, uv + float2(0.0f,  u.invHeight)).r;
    float w = lum.sample(linearSampler, uv + float2(-u.invWidth, 0.0f)).r;
    float e = lum.sample(linearSampler, uv + float2( u.invWidth, 0.0f)).r;
    float mn = min(c, min(min(n, b), min(w, e)));
    float mx = max(c, max(max(n, b), max(w, e)));
    float amp = clamp(min(mn, 1.0f - mx) / max(mx, 1e-4f), 0.0f, 1.0f);
    float weight = -u.sharpenStrength * 0.25f * sqrt(amp);
    return clamp((c + (n + b + w + e) * weight) / (1.0f + 4.0f * weight), 0.0f, 1.0f);
}

fragment float4 sf_fragment_nv12(VertexOut in [[stage_in]],
                                 constant FragmentUniforms &u [[buffer(0)]],
                                 texture2d<float> yTex [[texture(0)]],
                                 texture2d<float> cbcrTex [[texture(1)]]) {
    float2 uv = applySpatialFill(in.texCoord, u.warpStrength);
    float y = sampleLumaCAS(yTex, uv, u) - (16.0f / 255.0f);
    float2 cbcr = cbcrTex.sample(linearSampler, uv).rg - float2(0.5f, 0.5f);
    float yScaled = y * (255.0f / 219.0f);
    float3 rgb;
    if (u.useBT709 != 0u) {
        rgb.r = yScaled + 1.79274107f * cbcr.y;
        rgb.g = yScaled - 0.21324861f * cbcr.x - 0.53290933f * cbcr.y;
        rgb.b = yScaled + 2.11240179f * cbcr.x;
    } else {
        rgb.r = yScaled + 1.59602678f * cbcr.y;
        rgb.g = yScaled - 0.39176229f * cbcr.x - 0.81296765f * cbcr.y;
        rgb.b = yScaled + 2.01723214f * cbcr.x;
    }
    return float4(saturate(rgb), 1.0f);
}
"""

final class MetalStreamVideoRenderer: NSObject, MTKViewDelegate {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let pipelineState: MTLRenderPipelineState
    private var textureCache: CVMetalTextureCache
    private weak var metalView: MTKView?
    private let state = OSAllocatedUnfairLock(initialState: FrameState())

    init?(metalView: MTKView) {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            os_log(.error, log: metalLog, "Metal device or command queue unavailable")
            return nil
        }

        var cache: CVMetalTextureCache?
        let cacheStatus = CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache)
        guard cacheStatus == kCVReturnSuccess, let textureCache = cache else {
            os_log(.error, log: metalLog, "CVMetalTextureCacheCreate failed: %d", cacheStatus)
            return nil
        }

        do {
            let library = try device.makeLibrary(source: spatialFillShaderSource, options: nil)
            guard let vertexFn = library.makeFunction(name: "sf_vertex"),
                  let fragmentFn = library.makeFunction(name: "sf_fragment_nv12") else {
                os_log(.error, log: metalLog, "Metal shader functions missing")
                return nil
            }
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vertexFn
            desc.fragmentFunction = fragmentFn
            desc.colorAttachments[0].pixelFormat = metalView.colorPixelFormat
            self.pipelineState = try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            os_log(.error, log: metalLog, "Metal pipeline compile failed: %{public}@", error.localizedDescription)
            return nil
        }

        self.device = device
        self.commandQueue = queue
        self.textureCache = textureCache
        self.metalView = metalView
        super.init()

        metalView.device = device
        metalView.framebufferOnly = true
        metalView.isPaused = true
        metalView.enableSetNeedsDisplay = true
        metalView.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        metalView.delegate = self
    }

    func setActive(_ active: Bool) {
        state.withLock { s in
            s.active = active
            if !active {
                s.pixelBuffer = nil
                s.drawScheduled = false
            }
        }
    }

    /// Thread-safe: called from VideoToolbox decoder callback thread.
    func enqueue(_ pixelBuffer: CVPixelBuffer) {
        let shouldSchedule = state.withLock { s -> Bool in
            guard s.active else { return false }
            s.pixelBuffer = pixelBuffer
            if s.drawScheduled { return false }
            s.drawScheduled = true
            return true
        }
        guard shouldSchedule else { return }
        DispatchQueue.main.async { [weak self] in
            self?.metalView?.setNeedsDisplay()
        }
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        if size.width > 0 && size.height > 0 {
            view.setNeedsDisplay()
        }
    }

    func draw(in view: MTKView) {
        let pixelBuffer = state.withLock { s -> CVPixelBuffer? in
            s.drawScheduled = false
            return s.active ? s.pixelBuffer : nil
        }
        guard let pixelBuffer else { return }
        guard CVPixelBufferGetPlaneCount(pixelBuffer) >= 2 else { return }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let drawableSize = view.drawableSize
        guard width > 0, height > 0, drawableSize.width > 0, drawableSize.height > 0 else { return }

        var yTexRef: CVMetalTexture?
        var cbcrTexRef: CVMetalTexture?
        let yStatus = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, textureCache, pixelBuffer, nil, .r8Unorm, width, height, 0, &yTexRef
        )
        let uvStatus = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, textureCache, pixelBuffer, nil, .rg8Unorm, width / 2, height / 2, 1, &cbcrTexRef
        )
        guard yStatus == kCVReturnSuccess, uvStatus == kCVReturnSuccess,
              let yCVTex = yTexRef, let cbcrCVTex = cbcrTexRef,
              let yTex = CVMetalTextureGetTexture(yCVTex),
              let cbcrTex = CVMetalTextureGetTexture(cbcrCVTex),
              let drawable = view.currentDrawable,
              let passDesc = view.currentRenderPassDescriptor,
              let cmdBuf = commandQueue.makeCommandBuffer(),
              let encoder = cmdBuf.makeRenderCommandEncoder(descriptor: passDesc) else {
            return
        }

        let frameAspect = Float(width) / max(Float(height), 1.0)
        let drawableAspect = Float(drawableSize.width) / max(Float(drawableSize.height), 1.0)
        let useSpatialFill = (drawableAspect > 1.05) && (frameAspect > drawableAspect + 0.15)

        var scaleX: Float = 1.0
        var scaleY: Float = 1.0
        if !useSpatialFill {
            if frameAspect > drawableAspect {
                scaleY = drawableAspect / frameAspect
            } else {
                scaleX = frameAspect / drawableAspect
            }
        }

        let isUpscaling = (Double(width + 80) < drawableSize.width) || (Double(height + 80) < drawableSize.height)
        var useBT709: UInt32 = 1
        if let matrix = CVBufferCopyAttachment(pixelBuffer, kCVImageBufferYCbCrMatrixKey, nil) {
            if CFEqual(matrix, kCVImageBufferYCbCrMatrix_ITU_R_601_4) {
                useBT709 = 0
            }
        }

        var vUniforms = SpatialFillVertexUniforms(scaleX: scaleX, scaleY: scaleY)
        var fUniforms = SpatialFillFragmentUniforms(
            warpStrength: useSpatialFill ? 0.65 : 0.0,
            sharpenStrength: isUpscaling ? 0.45 : 0.0,
            invWidth: 1.0 / max(Float(width), 1.0),
            invHeight: 1.0 / max(Float(height), 1.0),
            useBT709: useBT709
        )

        encoder.setRenderPipelineState(pipelineState)
        encoder.setVertexBytes(&vUniforms, length: MemoryLayout<SpatialFillVertexUniforms>.stride, index: 0)
        encoder.setFragmentBytes(&fUniforms, length: MemoryLayout<SpatialFillFragmentUniforms>.stride, index: 0)
        encoder.setFragmentTexture(yTex, index: 0)
        encoder.setFragmentTexture(cbcrTex, index: 1)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        encoder.endEncoding()

        cmdBuf.present(drawable)
        cmdBuf.commit()
        CVMetalTextureCacheFlush(textureCache, 0)
    }
}
