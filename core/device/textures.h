#pragma once

// Texture lookups on the GPU. Include after `params` is declared.
//
// UV convention (Maya's): v = 0 at the bottom of the image. Images are stored top row first,
// so v is flipped on lookup. UDIM tile 1001 covers u 0..1, v 0..1; 1002 is u 1..2, and so on,
// ten tiles per row.

#include "launch_params.h"

namespace bv
{

// A texture's colours -> the rendering space (GpuTexture::m: from the host's colour management,
// or Rec.709 -> ACEScg).
__device__ __forceinline__ float4 toRenderingSpace(const GpuTexture& t, float4 c)
{
    return make_float4(t.m[0] * c.x + t.m[1] * c.y + t.m[2] * c.z, t.m[3] * c.x + t.m[4] * c.y + t.m[5] * c.z,
                       t.m[6] * c.x + t.m[7] * c.y + t.m[8] * c.z, c.w);
}

__device__ __forceinline__ float4 fetchTextureRaw(int32_t index, float2 uv, float uvFootprint);

// uvFootprint: how wide (in uv units) the ray's footprint is at the hit; picks the mip level whose
// texels are that size (0 = sharpest level).
__device__ __forceinline__ float4 fetchTexture(int32_t index, float2 uv, float uvFootprint = 0.0f)
{
    const float4 v = fetchTextureRaw(index, uv, uvFootprint);
    const GpuTexture& t = params.textures[index];
    return t.toRendering ? toRenderingSpace(t, v) : v;
}

__device__ __forceinline__ float4 fetchTextureRaw(int32_t index, float2 uv, float uvFootprint)
{
    const GpuTexture& t = params.textures[index];
    const float texels = uvFootprint * float(max(t.width, t.height));
    const float lod = texels > 1.0f ? __log2f(texels) : 0.0f;
    if (t.udim)
    {
        const float fu = floorf(uv.x), fv = floorf(uv.y);
        if (fu < 0.0f || fu > 9.0f || fv < 0.0f || fv > 9.0f)
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int32_t obj = params.udimMap[t.first + int(fv) * 10 + int(fu)];
        if (obj < 0)
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return tex2DLod<float4>(params.textureObjects[obj], uv.x - fu, 1.0f - (uv.y - fv), lod);
    }
    return tex2DLod<float4>(params.textureObjects[t.first], uv.x, 1.0f - uv.y, lod);
}

// The footprint in uv of a connected input (its repeat makes texels smaller on the surface).
__device__ __forceinline__ float refFootprint(const GpuTexRef& r, float uvFootprint)
{
    return uvFootprint * fmaxf(fabsf(r.scale.x), fabsf(r.scale.y));
}

__device__ __forceinline__ float2 refUv(const GpuTexRef& r, float2 uv)
{
    return make_float2(uv.x * r.scale.x + r.offset.x, uv.y * r.scale.y + r.offset.y);
}

// A colour input: the texture if connected, else the value.
__device__ __forceinline__ float3 texColor(const GpuTexRef& r, float2 uv, float3 value, float uvFootprint = 0.0f)
{
    if (r.texture < 0)
        return value;
    const float4 v = fetchTexture(r.texture, refUv(r, uv), refFootprint(r, uvFootprint));
    return f3(v.x, v.y, v.z);
}

// A single-value input: the chosen channel if connected, else the value.
__device__ __forceinline__ float texValue(const GpuTexRef& r, float2 uv, float value, float uvFootprint = 0.0f)
{
    if (r.texture < 0)
        return value;
    const float4 v = fetchTexture(r.texture, refUv(r, uv), refFootprint(r, uvFootprint));
    switch (r.channel)
    {
    case TexR: return v.x;
    case TexG: return v.y;
    case TexB: return v.z;
    case TexA: return v.w;
    default: return 0.2126f * v.x + 0.7152f * v.y + 0.0722f * v.z;
    }
}

} // namespace bv
