#include <metal_stdlib>
using namespace metal;

// Passata di distorsione delle lenti, come il renderer Metal del Cardboard SDK
// (rendering/ios/metal_distortion_renderer.mm), ma con una texture array a 2 strati
// (strato 0 = occhio sinistro, 1 = destro).

struct DistortionOut {
    float4 position [[position]];
    float2 uv;
};

vertex DistortionOut distortionVertex(uint vid [[vertex_id]],
                                      const device float2 *positions [[buffer(0)]],
                                      const device float2 *uvs [[buffer(1)]]) {
    DistortionOut out;
    out.position = float4(positions[vid], 0.0, 1.0);
    // Le uv della mesh hanno v=0 in basso; nelle texture Metal y=0 è in alto.
    out.uv = float2(uvs[vid].x, 1.0 - uvs[vid].y);
    return out;
}

fragment half4 distortionFragment(DistortionOut in [[stage_in]],
                                  texture2d_array<half> eyes [[texture(0)]],
                                  constant uint &slice [[buffer(0)]]) {
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    if (any(in.uv < 0.0) || any(in.uv > 1.0)) {
        return half4(0.0, 0.0, 0.0, 1.0);
    }
    half4 c = eyes.sample(s, in.uv, slice);
    return half4(c.rgb, 1.0);
}
