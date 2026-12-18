// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
// Metal NV12 renderer with AMD FSR 1.0 (EASU + RCAS, MIT), Apple MetalFX Super Resolution,
// CAS luma sharpening, and non-linear Spatial Fill (16:9 -> Duo).

import CoreVideo
import Foundation
import Metal
import MetalKit
import os.lock
import os.log
#if canImport(MetalFX)
import MetalFX
#endif

private let metalLog = OSLog(subsystem: "com.pylux.stream", category: "MetalStreamVideo")

enum UpscaleMode: String, Codable, CaseIterable, Identifiable {
    case off
    case cas
    case fsr1
    case superRes

    var id: String { rawValue }

    var label: String {
        switch self {
        case .off: return "Off"
        case .cas: return "CAS Sharpen"
        case .fsr1: return "FSR 1.0"
        case .superRes: return "Super Res (MetalFX)"
        }
    }

    var shortLabel: String {
        switch self {
        case .off: return "Off"
        case .cas: return "CAS"
        case .fsr1: return "FSR 1"
        case .superRes: return "Super Res"
        }
    }
}

enum UpscaleTarget: String, Codable, CaseIterable, Identifiable {
    case native
    case qhd2k
    case uhd4k

    var id: String { rawValue }

    var label: String {
        switch self {
        case .native: return "Native (screen)"
        case .qhd2k: return "2K (1440p)"
        case .uhd4k: return "4K (2160p)"
        }
    }

    var shortLabel: String {
        switch self {
        case .native: return "Native"
        case .qhd2k: return "2K"
        case .uhd4k: return "4K"
        }
    }
}

struct MetalRenderConfig: Equatable, Sendable {
    var displayMode: DisplayMode = .fit
    var upscaleMode: UpscaleMode = .off
    var upscaleTarget: UpscaleTarget = .native
    var sharpness: Float = 0.45
}

private struct VertexUniforms {
    var scaleX: Float
    var scaleY: Float
    var pad0: Float = 0
    var pad1: Float = 0
}

private struct NV12FragmentUniforms {
    var warpStrength: Float
    var sharpenStrength: Float
    var invWidth: Float
    var invHeight: Float
    var useBT709: UInt32
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
    var pad2: UInt32 = 0
}

private struct EASUFragmentUniforms {
    var srcWidth: Float
    var srcHeight: Float
    var maxX: Int32
    var maxY: Int32
}

private struct BlitFragmentUniforms {
    var warpStrength: Float
    var sharpenStrength: Float
    var invWidth: Float
    var invHeight: Float
}

private struct FrameState: @unchecked Sendable {
    var pixelBuffer: CVPixelBuffer?
    var drawScheduled: Bool = false
    var active: Bool = false
    var config = MetalRenderConfig()
}

// FSR 1.0 EASU & RCAS algorithm: Copyright (c) 2021 Advanced Micro Devices, Inc. (MIT License).
private let streamShaderSource = """
#include <metal_stdlib>
using namespace metal;

struct VertexUniforms {
    float scaleX;
    float scaleY;
    float pad0;
    float pad1;
};

struct NV12FragmentUniforms {
    float warpStrength;
    float sharpenStrength;
    float invWidth;
    float invHeight;
    uint useBT709;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct EASUFragmentUniforms {
    float srcWidth;
    float srcHeight;
    int maxX;
    int maxY;
};

struct BlitFragmentUniforms {
    float warpStrength;
    float sharpenStrength;
    float invWidth;
    float invHeight;
};

struct VertexOut {
    float4 position [[position]];
    float2 texCoord;
};

vertex VertexOut sf_vertex(uint vid [[vertex_id]],
                           constant VertexUniforms &u [[buffer(0)]]) {
    const float2 positions[4] = {
        float2(-1.0f, -1.0f),
        float2( 1.0f, -1.0f),
        float2(-1.0f,  1.0f),
        float2( 1.0f,  1.0f)
    };
    const float2 uvs[4] = {
        float2(0.0f, 1.0f),
        float2(1.0f, 1.0f),
        float2(0.0f, 0.0f),
        float2(1.0f, 0.0f)
    };
    VertexOut out;
    out.position = float4(positions[vid].x * u.scaleX, positions[vid].y * u.scaleY, 0.0f, 1.0f);
    out.texCoord = uvs[vid];
    return out;
}

vertex VertexOut fs_vertex(uint vid [[vertex_id]]) {
    const float2 positions[4] = {
        float2(-1.0f, -1.0f),
        float2( 1.0f, -1.0f),
        float2(-1.0f,  1.0f),
        float2( 1.0f,  1.0f)
    };
    const float2 uvs[4] = {
        float2(0.0f, 1.0f),
        float2(1.0f, 1.0f),
        float2(0.0f, 0.0f),
        float2(1.0f, 0.0f)
    };
    VertexOut out;
    out.position = float4(positions[vid], 0.0f, 1.0f);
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

inline float3 nv12ToRGB(float yRaw, float2 cbcrRaw, uint useBT709) {
    float yScaled = (yRaw - (16.0f / 255.0f)) * (255.0f / 219.0f);
    float2 cbcr = cbcrRaw - float2(0.5f, 0.5f);
    float3 rgb;
    if (useBT709 != 0u) {
        rgb.r = yScaled + 1.79274107f * cbcr.y;
        rgb.g = yScaled - 0.21324861f * cbcr.x - 0.53290933f * cbcr.y;
        rgb.b = yScaled + 2.11240179f * cbcr.x;
    } else {
        rgb.r = yScaled + 1.59602678f * cbcr.y;
        rgb.g = yScaled - 0.39176229f * cbcr.x - 0.81296765f * cbcr.y;
        rgb.b = yScaled + 2.01723214f * cbcr.x;
    }
    return saturate(rgb);
}

inline float sampleLumaCAS(texture2d<float> lum, float2 uv, constant NV12FragmentUniforms &u) {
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
                                 constant NV12FragmentUniforms &u [[buffer(0)]],
                                 texture2d<float> yTex [[texture(0)]],
                                 texture2d<float> cbcrTex [[texture(1)]]) {
    float2 uv = applySpatialFill(in.texCoord, u.warpStrength);
    float y = sampleLumaCAS(yTex, uv, u);
    float2 cbcr = cbcrTex.sample(linearSampler, uv).rg;
    return float4(nv12ToRGB(y, cbcr, u.useBT709), 1.0f);
}

fragment float4 nv12_to_rgba_fragment(VertexOut in [[stage_in]],
                                      constant NV12FragmentUniforms &u [[buffer(0)]],
                                      texture2d<float> yTex [[texture(0)]],
                                      texture2d<float> cbcrTex [[texture(1)]]) {
    float y = yTex.sample(linearSampler, in.texCoord).r;
    float2 cbcr = cbcrTex.sample(linearSampler, in.texCoord).rg;
    return float4(nv12ToRGB(y, cbcr, u.useBT709), 1.0f);
}

// --- AMD FidelityFX FSR 1.0 EASU (MIT) ---

inline float fsrLuma(float3 c) {
    return 0.5f * c.g + 0.25f * (c.r + c.b);
}

inline void fsrEasuSet(thread float2 &dir, thread float &len, float2 pp,
                       bool biS, bool biT, bool biU, bool biV,
                       float lA, float lB, float lC, float lD, float lE) {
    float w = 0.0f;
    if (biS) w = (1.0f - pp.x) * (1.0f - pp.y);
    if (biT) w = pp.x * (1.0f - pp.y);
    if (biU) w = (1.0f - pp.x) * pp.y;
    if (biV) w = pp.x * pp.y;

    float dc = lD - lC;
    float cb = lC - lB;
    float lenX = max(abs(dc), abs(cb));
    lenX = (lenX > 1e-5f) ? (1.0f / lenX) : 0.0f;
    float dirX = lD - lB;
    dir.x += dirX * w;
    lenX = saturate(abs(dirX) * lenX);
    lenX *= lenX;
    len += lenX * w;

    float ec = lE - lC;
    float ca = lC - lA;
    float lenY = max(abs(ec), abs(ca));
    lenY = (lenY > 1e-5f) ? (1.0f / lenY) : 0.0f;
    float dirY = lE - lA;
    dir.y += dirY * w;
    lenY = saturate(abs(dirY) * lenY);
    lenY *= lenY;
    len += lenY * w;
}

inline void fsrEasuTap(thread float3 &aC, thread float &aW,
                       float2 off, float2 dir, float2 len,
                       float lob, float clp, float3 c) {
    float2 v;
    v.x = (off.x * dir.x) + (off.y * dir.y);
    v.y = (off.x * (-dir.y)) + (off.y * dir.x);
    v *= len;
    float d2 = min(dot(v, v), clp);
    float wB = (2.0f / 5.0f) * d2 - 1.0f;
    float wA = lob * d2 - 1.0f;
    wB *= wB;
    wA *= wA;
    wB = (25.0f / 16.0f) * wB - (25.0f / 16.0f - 1.0f);
    float w = wB * wA;
    aC += c * w;
    aW += w;
}

inline float3 readClamped(texture2d<float> tex, int2 base, int dx, int dy, int2 maxCoord) {
    int2 p = clamp(base + int2(dx, dy), int2(0, 0), maxCoord);
    return tex.read(uint2(p)).rgb;
}

fragment float4 fsr1_easu_fragment(VertexOut in [[stage_in]],
                                   constant EASUFragmentUniforms &u [[buffer(0)]],
                                   texture2d<float> srcTex [[texture(0)]]) {
    float2 pp = in.texCoord * float2(u.srcWidth, u.srcHeight) - float2(0.5f, 0.5f);
    float2 fp = floor(pp);
    pp -= fp;
    int2 base = int2(fp);
    int2 maxCoord = int2(u.maxX, u.maxY);

    // 12-tap cross around (f, g, j, k):
    //       b c
    //     e f g h
    //     i j k l
    //       n o
    float3 b = readClamped(srcTex, base,  0, -1, maxCoord);
    float3 c = readClamped(srcTex, base,  1, -1, maxCoord);
    float3 e = readClamped(srcTex, base, -1,  0, maxCoord);
    float3 f = readClamped(srcTex, base,  0,  0, maxCoord);
    float3 g = readClamped(srcTex, base,  1,  0, maxCoord);
    float3 h = readClamped(srcTex, base,  2,  0, maxCoord);
    float3 i = readClamped(srcTex, base, -1,  1, maxCoord);
    float3 j = readClamped(srcTex, base,  0,  1, maxCoord);
    float3 k = readClamped(srcTex, base,  1,  1, maxCoord);
    float3 l = readClamped(srcTex, base,  2,  1, maxCoord);
    float3 n = readClamped(srcTex, base,  0,  2, maxCoord);
    float3 o = readClamped(srcTex, base,  1,  2, maxCoord);

    float bL = fsrLuma(b), cL = fsrLuma(c);
    float eL = fsrLuma(e), fL = fsrLuma(f), gL = fsrLuma(g), hL = fsrLuma(h);
    float iL = fsrLuma(i), jL = fsrLuma(j), kL = fsrLuma(k), lL = fsrLuma(l);
    float nL = fsrLuma(n), oL = fsrLuma(o);

    float2 dir = float2(0.0f, 0.0f);
    float len = 0.0f;
    fsrEasuSet(dir, len, pp, true,  false, false, false, bL, eL, fL, gL, jL);
    fsrEasuSet(dir, len, pp, false, true,  false, false, cL, fL, gL, hL, kL);
    fsrEasuSet(dir, len, pp, false, false, true,  false, fL, iL, jL, kL, nL);
    fsrEasuSet(dir, len, pp, false, false, false, true,  gL, jL, kL, lL, oL);

    float2 dir2 = dir * dir;
    float dirR = dir2.x + dir2.y;
    bool zro = dirR < (1.0f / 32768.0f);
    dirR = zro ? 1.0f : rsqrt(dirR);
    dir.x = zro ? 1.0f : dir.x;
    dir *= dirR;

    len *= 0.5f;
    len *= len;
    float stretch = (dir.x * dir.x + dir.y * dir.y) / max(abs(dir.x), abs(dir.y));
    float2 len2 = float2(1.0f + (stretch - 1.0f) * len, 1.0f - 0.5f * len);
    float lob = 0.5f + ((1.0f / 4.0f - 0.04f) - 0.5f) * len;
    float clp = 1.0f / lob;

    float3 aC = float3(0.0f);
    float aW = 0.0f;
    fsrEasuTap(aC, aW, float2( 0.0f, -1.0f) - pp, dir, len2, lob, clp, b);
    fsrEasuTap(aC, aW, float2( 1.0f, -1.0f) - pp, dir, len2, lob, clp, c);
    fsrEasuTap(aC, aW, float2(-1.0f,  1.0f) - pp, dir, len2, lob, clp, i);
    fsrEasuTap(aC, aW, float2( 0.0f,  1.0f) - pp, dir, len2, lob, clp, j);
    fsrEasuTap(aC, aW, float2( 0.0f,  0.0f) - pp, dir, len2, lob, clp, f);
    fsrEasuTap(aC, aW, float2(-1.0f,  0.0f) - pp, dir, len2, lob, clp, e);
    fsrEasuTap(aC, aW, float2( 1.0f,  1.0f) - pp, dir, len2, lob, clp, k);
    fsrEasuTap(aC, aW, float2( 2.0f,  1.0f) - pp, dir, len2, lob, clp, l);
    fsrEasuTap(aC, aW, float2( 2.0f,  0.0f) - pp, dir, len2, lob, clp, h);
    fsrEasuTap(aC, aW, float2( 1.0f,  0.0f) - pp, dir, len2, lob, clp, g);
    fsrEasuTap(aC, aW, float2( 1.0f,  2.0f) - pp, dir, len2, lob, clp, o);
    fsrEasuTap(aC, aW, float2( 0.0f,  2.0f) - pp, dir, len2, lob, clp, n);

    float3 min4 = min(min(f, g), min(j, k));
    float3 max4 = max(max(f, g), max(j, k));
    float3 outRGB = clamp(aC / max(aW, 1e-5f), min4, max4);
    return float4(saturate(outRGB), 1.0f);
}

// --- AMD FidelityFX FSR 1.0 RCAS (MIT) + optional Spatial Fill blit ---

fragment float4 fsr1_rcas_blit_fragment(VertexOut in [[stage_in]],
                                        constant BlitFragmentUniforms &u [[buffer(0)]],
                                        texture2d<float> upTex [[texture(0)]]) {
    float2 uv = applySpatialFill(in.texCoord, u.warpStrength);
    float3 e = upTex.sample(linearSampler, uv).rgb;
    if (u.sharpenStrength <= 0.001f) {
        return float4(e, 1.0f);
    }

    float3 b = upTex.sample(linearSampler, uv + float2(0.0f, -u.invHeight)).rgb;
    float3 d = upTex.sample(linearSampler, uv + float2(-u.invWidth, 0.0f)).rgb;
    float3 f = upTex.sample(linearSampler, uv + float2( u.invWidth, 0.0f)).rgb;
    float3 h = upTex.sample(linearSampler, uv + float2(0.0f,  u.invHeight)).rgb;

    float bL = fsrLuma(b), dL = fsrLuma(d), eL = fsrLuma(e), fL = fsrLuma(f), hL = fsrLuma(h);
    float maxL = max(max(max(bL, dL), eL), max(fL, hL));
    float minL = min(min(min(bL, dL), eL), min(fL, hL));
    float nz = 0.25f * (bL + dL + fL + hL) - eL;
    nz = saturate(abs(nz) / max(maxL - minL, 1e-4f));
    nz = -0.5f * nz + 1.0f;

    float3 mn4 = min(min(b, d), min(f, h));
    float3 mx4 = max(max(b, d), max(f, h));
    float3 hitMin = min(mn4, e) / max(4.0f * mx4, float3(1e-4f));
    float3 hitMax = (1.0f - max(mx4, e)) / min(4.0f * mn4 - 4.0f, float3(-1e-4f));
    float3 lobeRGB = max(-hitMin, hitMax);

    float maxLobe = max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b));
    float lobe = max(-0.1875f, min(maxLobe, 0.0f)) * saturate(u.sharpenStrength) * nz;
    float rcpL = 1.0f / (4.0f * lobe + 1.0f);
    float3 outRGB = saturate((lobe * (b + d + f + h) + e) * rcpL);
    return float4(outRGB, 1.0f);
}
"""

final class MetalStreamVideoRenderer: NSObject, MTKViewDelegate {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let nv12BlitPipeline: MTLRenderPipelineState
    private let nv12ToRGBAPipeline: MTLRenderPipelineState
    private let fsr1EASUPipeline: MTLRenderPipelineState
    private let rcasBlitPipeline: MTLRenderPipelineState
    private var textureCache: CVMetalTextureCache
    private weak var metalView: MTKView?
    private let state = OSAllocatedUnfairLock(initialState: FrameState())

    // Cached render-thread-only intermediate textures and MetalFX scaler.
    private var srcTexture: MTLTexture?
    private var upTexture: MTLTexture?
    private var cachedSrcSize: (Int, Int) = (0, 0)
    private var cachedUpSize: (Int, Int) = (0, 0)
    private let supportsMetalFX: Bool
    #if canImport(MetalFX)
    private var metalFXScaler: MTLFXSpatialScaler?
    #endif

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

        let drawableFormat = metalView.colorPixelFormat
        do {
            let library = try device.makeLibrary(source: streamShaderSource, options: nil)
            guard let sfVert = library.makeFunction(name: "sf_vertex"),
                  let fsVert = library.makeFunction(name: "fs_vertex"),
                  let nv12Frag = library.makeFunction(name: "sf_fragment_nv12"),
                  let nv12ToRGBAFrag = library.makeFunction(name: "nv12_to_rgba_fragment"),
                  let easuFrag = library.makeFunction(name: "fsr1_easu_fragment"),
                  let rcasFrag = library.makeFunction(name: "fsr1_rcas_blit_fragment") else {
                os_log(.error, log: metalLog, "Metal shader functions missing")
                return nil
            }

            func makePipeline(vertex: MTLFunction, fragment: MTLFunction, format: MTLPixelFormat) throws -> MTLRenderPipelineState {
                let desc = MTLRenderPipelineDescriptor()
                desc.vertexFunction = vertex
                desc.fragmentFunction = fragment
                desc.colorAttachments[0].pixelFormat = format
                return try device.makeRenderPipelineState(descriptor: desc)
            }

            self.nv12BlitPipeline = try makePipeline(vertex: sfVert, fragment: nv12Frag, format: drawableFormat)
            self.nv12ToRGBAPipeline = try makePipeline(vertex: fsVert, fragment: nv12ToRGBAFrag, format: .rgba8Unorm)
            self.fsr1EASUPipeline = try makePipeline(vertex: fsVert, fragment: easuFrag, format: .rgba8Unorm)
            self.rcasBlitPipeline = try makePipeline(vertex: sfVert, fragment: rcasFrag, format: drawableFormat)
        } catch {
            os_log(.error, log: metalLog, "Metal pipeline compile failed: %{public}@", error.localizedDescription)
            return nil
        }

        self.device = device
        self.commandQueue = queue
        self.textureCache = textureCache
        self.metalView = metalView
        #if canImport(MetalFX)
        self.supportsMetalFX = MTLFXSpatialScalerDescriptor.supportsDevice(device)
        #else
        self.supportsMetalFX = false
        #endif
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
        if !active {
            DispatchQueue.main.async { [weak self] in
                self?.releaseIntermediateResources()
            }
        }
    }

    func updateConfig(_ config: MetalRenderConfig) {
        let shouldRedraw = state.withLock { s -> Bool in
            guard s.config != config else { return false }
            s.config = config
            return s.active && s.pixelBuffer != nil
        }
        if shouldRedraw {
            DispatchQueue.main.async { [weak self] in
                self?.metalView?.setNeedsDisplay()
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

    private func releaseIntermediateResources() {
        srcTexture = nil
        upTexture = nil
        cachedSrcSize = (0, 0)
        cachedUpSize = (0, 0)
        #if canImport(MetalFX)
        metalFXScaler = nil
        #endif
    }

    private func makePrivateTexture(width: Int, height: Int) -> MTLTexture? {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.storageMode = .private
        desc.usage = [.shaderRead, .shaderWrite, .renderTarget]
        return device.makeTexture(descriptor: desc)
    }

    private func ensureTextures(srcW: Int, srcH: Int, upW: Int, upH: Int, wantMetalFX: Bool) -> (MTLTexture, MTLTexture)? {
        var sizeChanged = false
        if srcTexture == nil || cachedSrcSize != (srcW, srcH) {
            srcTexture = makePrivateTexture(width: srcW, height: srcH)
            cachedSrcSize = (srcW, srcH)
            sizeChanged = true
        }
        if upTexture == nil || cachedUpSize != (upW, upH) {
            upTexture = makePrivateTexture(width: upW, height: upH)
            cachedUpSize = (upW, upH)
            sizeChanged = true
        }
        guard let src = srcTexture, let up = upTexture else { return nil }

        #if canImport(MetalFX)
        if wantMetalFX && supportsMetalFX && (upW > srcW || upH > srcH) {
            if sizeChanged || metalFXScaler == nil {
                let desc = MTLFXSpatialScalerDescriptor()
                desc.inputWidth = srcW
                desc.inputHeight = srcH
                desc.outputWidth = upW
                desc.outputHeight = upH
                desc.colorTextureFormat = .rgba8Unorm
                desc.outputTextureFormat = .rgba8Unorm
                desc.colorProcessingMode = .perceptual
                metalFXScaler = desc.makeSpatialScaler(device: device)
            }
        } else {
            metalFXScaler = nil
        }
        #endif
        return (src, up)
    }

    private func resolveTargetSize(srcW: Int, srcH: Int, drawableSize: CGSize, config: MetalRenderConfig) -> (Int, Int) {
        let sw = Double(srcW)
        let sh = Double(srcH)
        let desiredW: Double
        let desiredH: Double
        switch config.upscaleTarget {
        case .native:
            let dw = Double(drawableSize.width)
            let dh = Double(drawableSize.height)
            let scale = (config.displayMode == .fit) ? min(dw / sw, dh / sh) : max(dw / sw, dh / sh)
            desiredW = sw * scale
            desiredH = sh * scale
        case .qhd2k:
            let scale = min(2560.0 / sw, 1440.0 / sh)
            desiredW = sw * scale
            desiredH = sh * scale
        case .uhd4k:
            let scale = min(3840.0 / sw, 2160.0 / sh)
            desiredW = sw * scale
            desiredH = sh * scale
        }
        let maxW = min(srcW * 4, 4096)
        let maxH = min(srcH * 4, 4096)
        let clampedW = max(srcW, min(maxW, Int(desiredW.rounded())))
        let clampedH = max(srcH, min(maxH, Int(desiredH.rounded())))
        return (clampedW, clampedH)
    }

    private func computePresentation(frameW: Int, frameH: Int, drawableSize: CGSize, mode: DisplayMode) -> (Float, Float, Float) {
        let frameAspect = Float(frameW) / max(Float(frameH), 1.0)
        let drawableAspect = Float(drawableSize.width) / max(Float(drawableSize.height), 1.0)
        switch mode {
        case .stretch:
            return (1.0, 1.0, 0.0)
        case .zoom:
            if frameAspect > drawableAspect {
                return (frameAspect / drawableAspect, 1.0, 0.0)
            } else {
                return (1.0, drawableAspect / frameAspect, 0.0)
            }
        case .spatialFill:
            if drawableAspect > 1.05 && frameAspect > drawableAspect + 0.15 {
                return (1.0, 1.0, 0.65)
            }
            fallthrough
        case .fit:
            if frameAspect > drawableAspect {
                return (1.0, drawableAspect / frameAspect, 0.0)
            } else {
                return (frameAspect / drawableAspect, 1.0, 0.0)
            }
        }
    }

    func draw(in view: MTKView) {
        let (pixelBuffer, config) = state.withLock { s -> (CVPixelBuffer?, MetalRenderConfig) in
            s.drawScheduled = false
            return (s.active ? s.pixelBuffer : nil, s.config)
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
              let cmdBuf = commandQueue.makeCommandBuffer() else {
            return
        }

        let (scaleX, scaleY, warpStrength) = computePresentation(
            frameW: width, frameH: height, drawableSize: drawableSize, mode: config.displayMode
        )

        var useBT709: UInt32 = 1
        if let matrix = CVBufferCopyAttachment(pixelBuffer, kCVImageBufferYCbCrMatrixKey, nil) {
            if CFEqual(matrix, kCVImageBufferYCbCrMatrix_ITU_R_601_4) {
                useBT709 = 0
            }
        }

        let sharpness = max(0.0, min(1.0, config.sharpness))
        let useMultiPass = (config.upscaleMode == .fsr1 || config.upscaleMode == .superRes)

        if useMultiPass {
            let (upW, upH) = resolveTargetSize(srcW: width, srcH: height, drawableSize: drawableSize, config: config)
            let wantMetalFX = (config.upscaleMode == .superRes)
            if let (srcTex, upTex) = ensureTextures(srcW: width, srcH: height, upW: upW, upH: upH, wantMetalFX: wantMetalFX) {
                // Pass 1: NV12 -> RGBA intermediate at source resolution.
                let p1 = MTLRenderPassDescriptor()
                p1.colorAttachments[0].texture = srcTex
                p1.colorAttachments[0].loadAction = .dontCare
                p1.colorAttachments[0].storeAction = .store
                if let enc1 = cmdBuf.makeRenderCommandEncoder(descriptor: p1) {
                    var nv12U = NV12FragmentUniforms(
                        warpStrength: 0.0,
                        sharpenStrength: 0.0,
                        invWidth: 1.0 / Float(width),
                        invHeight: 1.0 / Float(height),
                        useBT709: useBT709
                    )
                    enc1.setRenderPipelineState(nv12ToRGBAPipeline)
                    enc1.setFragmentBytes(&nv12U, length: MemoryLayout<NV12FragmentUniforms>.stride, index: 0)
                    enc1.setFragmentTexture(yTex, index: 0)
                    enc1.setFragmentTexture(cbcrTex, index: 1)
                    enc1.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
                    enc1.endEncoding()
                }

                // Pass 2: Upscale srcTex -> upTex (MetalFX or FSR 1.0 EASU).
                var finalTex: MTLTexture = srcTex
                var finalW = width
                var finalH = height
                if upW > width || upH > height {
                    var scaledWithMetalFX = false
                    #if canImport(MetalFX)
                    if wantMetalFX, let scaler = metalFXScaler {
                        scaler.colorTexture = srcTex
                        scaler.outputTexture = upTex
                        scaler.encode(commandBuffer: cmdBuf)
                        scaledWithMetalFX = true
                    }
                    #endif
                    if !scaledWithMetalFX {
                        let p2 = MTLRenderPassDescriptor()
                        p2.colorAttachments[0].texture = upTex
                        p2.colorAttachments[0].loadAction = .dontCare
                        p2.colorAttachments[0].storeAction = .store
                        if let enc2 = cmdBuf.makeRenderCommandEncoder(descriptor: p2) {
                            var easuU = EASUFragmentUniforms(
                                srcWidth: Float(width),
                                srcHeight: Float(height),
                                maxX: Int32(max(width - 1, 0)),
                                maxY: Int32(max(height - 1, 0))
                            )
                            enc2.setRenderPipelineState(fsr1EASUPipeline)
                            enc2.setFragmentBytes(&easuU, length: MemoryLayout<EASUFragmentUniforms>.stride, index: 0)
                            enc2.setFragmentTexture(srcTex, index: 0)
                            enc2.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
                            enc2.endEncoding()
                        }
                    }
                    finalTex = upTex
                    finalW = upW
                    finalH = upH
                }

                // Pass 3: RCAS sharpen + presentation / spatial fill blit to drawable.
                if let enc3 = cmdBuf.makeRenderCommandEncoder(descriptor: passDesc) {
                    var vU = VertexUniforms(scaleX: scaleX, scaleY: scaleY)
                    var bU = BlitFragmentUniforms(
                        warpStrength: warpStrength,
                        sharpenStrength: sharpness,
                        invWidth: 1.0 / Float(max(finalW, 1)),
                        invHeight: 1.0 / Float(max(finalH, 1))
                    )
                    enc3.setRenderPipelineState(rcasBlitPipeline)
                    enc3.setVertexBytes(&vU, length: MemoryLayout<VertexUniforms>.stride, index: 0)
                    enc3.setFragmentBytes(&bU, length: MemoryLayout<BlitFragmentUniforms>.stride, index: 0)
                    enc3.setFragmentTexture(finalTex, index: 0)
                    enc3.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
                    enc3.endEncoding()
                }

                cmdBuf.present(drawable)
                cmdBuf.commit()
                CVMetalTextureCacheFlush(textureCache, 0)
                return
            }
        }

        // Single-pass NV12 + CAS directly to drawable (for .cas, .off + spatialFill, or fallback).
        guard let encoder = cmdBuf.makeRenderCommandEncoder(descriptor: passDesc) else { return }
        let casStrength: Float = (config.upscaleMode == .cas) ? sharpness : 0.0
        var vUniforms = VertexUniforms(scaleX: scaleX, scaleY: scaleY)
        var fUniforms = NV12FragmentUniforms(
            warpStrength: warpStrength,
            sharpenStrength: casStrength,
            invWidth: 1.0 / max(Float(width), 1.0),
            invHeight: 1.0 / max(Float(height), 1.0),
            useBT709: useBT709
        )
        encoder.setRenderPipelineState(nv12BlitPipeline)
        encoder.setVertexBytes(&vUniforms, length: MemoryLayout<VertexUniforms>.stride, index: 0)
        encoder.setFragmentBytes(&fUniforms, length: MemoryLayout<NV12FragmentUniforms>.stride, index: 0)
        encoder.setFragmentTexture(yTex, index: 0)
        encoder.setFragmentTexture(cbcrTex, index: 1)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        encoder.endEncoding()

        cmdBuf.present(drawable)
        cmdBuf.commit()
        CVMetalTextureCacheFlush(textureCache, 0)
    }
}
