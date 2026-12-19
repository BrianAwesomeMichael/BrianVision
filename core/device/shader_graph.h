#pragma once

// Runs shader-node graphs on the GPU (see bv/shader_ops.h for the ops and their settings).
//
// The renderer turns the nodes feeding each material input into a list of ops; at a hit the list
// runs top to bottom, each op reading its inputs from registers (or its own values) and writing
// one RGBA result. The last op's result is the input's value.
//
// Include after `params` is declared and after textures.h.

#include "textures.h"

namespace bv
{

// What the nodes can see of the surface being shaded.
struct ShadeCtx
{
    float3 P;          // world position (cm)
    float3 Po;         // object-space position
    float3 N;          // shading normal (world), facing the viewer
    float3 No;         // shading normal in object space (not faced)
    float3 V;          // towards the viewer (world)
    float3 dpdu, dpdv; // world surface directions along u and v (bump steps)
    float3 dpduObj, dpdvObj;
    float2 uv;
    float2 bary;       // triangles: barycentrics of the hit
    uint32_t prim;     // triangle / sphere index in its geometry
    uint32_t instance;
    const HitGroupData* geom;
    uint32_t seed;     // random numbers for the ray-tracing nodes
    uint32_t bounce;   // 0 = seen by the camera
    uint32_t lobe;     // what the ray before came from: 0 matte, 1 reflection, 2 refraction
    float rayLength;   // distance the ray travelled to the hit
    float uvFootprint = 0.0f; // the ray's footprint at the hit, in uv units (texture mip level; 0 = sharpest)
    bool front;
};

// The ray footprint (cone width in cm at the hit) in uv units of the surface: uv per cm from how
// far the surface moves per unit of u and v.
__device__ __forceinline__ float uvFootprintOf(float coneWidth, float3 dpdu, float3 dpdv)
{
    const float3 c = cross(dpdu, dpdv);
    const float area = sqrtf(dot(c, c)); // cm^2 per uv^2
    return area > 1e-20f ? coneWidth * rsqrtf(area) : 0.0f;
}

// A shading context's texture footprint per Render Settings > Texture Sampling, at camera hits
// (later bounces always as Anisotropic):
//  0 Anisotropic: the ray cone's width across the ray (= the short side of its footprint on a
//    surface seen at a slant): sharp at a slant; the samples within a pixel do the rest. (Hardware
//    anisotropic filtering on top was tried 2026-11-26: it only blurred further, no less noise.)
//  1 Trilinear: the long side (width / cos of the angle, at most 16x): blurrier at a slant.
//  2 Bilinear: always the sharpest level.
__device__ __forceinline__ void setFootprint(ShadeCtx& ctx, float coneWidth, float3 dpdu, float3 dpdv, float3 dir,
                                             float3 ng, uint32_t bounce)
{
    const uint32_t mode = bounce == 0 ? params.textureSampling : 0u;
    if (mode == 2)
    {
        ctx.uvFootprint = 0.0f;
        return;
    }
    ctx.uvFootprint = uvFootprintOf(coneWidth, dpdu, dpdv);
    if (mode == 1)
        ctx.uvFootprint /= fmaxf(fabsf(dot(dir, ng)), 1.0f / 16.0f);
}

// Distance to the nearest surface along a ray, or -1 if nothing within tMax (pathtracer.cu).

// The nearest surface along a ray: distance (-1 if none), position, smoothed normal, instance (pathtracer.cu).
__device__ float traceSurface(float3 origin, float3 dir, float tMax, float time, float3& position, float3& normal,
                              uint32_t& instance);
// Whether anything is within tMax along a ray (cheaper: stops at the first surface found).
__device__ bool traceBlocked(float3 origin, float3 dir, float tMax, float time);

// Ray lengths for ambient occlusion with a fall-off: a blocker at distance d should count
// (1 - d / maxD)^falloff. A visibility ray of random length T, with P(T > d) equal to that,
// counts it exactly that often on average, so cheap yes/no rays give the same result.
__device__ __forceinline__ float aoRayLength(float maxD, float falloff, float u)
{
    if (!(maxD > 0.0f))
        return 1e16f;
    if (falloff <= 0.0f)
        return maxD;
    return maxD * (1.0f - powf(1.0f - u, 1.0f / falloff));
}

// --- helpers -------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t sgHash(uint32_t v)
{
    const uint32_t state = v * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
__device__ __forceinline__ float sgRand(uint32_t& s)
{
    s = sgHash(s);
    return (s >> 8) * (1.0f / 16777216.0f);
}
__device__ __forceinline__ uint32_t hash3i(int x, int y, int z, uint32_t seed)
{
    return sgHash(uint32_t(x) * 73856093u ^ sgHash(uint32_t(y) * 19349663u ^ sgHash(uint32_t(z) * 83492791u ^ seed)));
}

__device__ __forceinline__ float4 f4(float v) { return make_float4(v, v, v, v); }
__device__ __forceinline__ float4 f4(float3 c, float a) { return make_float4(c.x, c.y, c.z, a); }
__device__ __forceinline__ float3 rgb(float4 v) { return f3(v.x, v.y, v.z); }
__device__ __forceinline__ float lum(float3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
__device__ __forceinline__ float fracf(float v) { return v - floorf(v); }
__device__ __forceinline__ float lerpf(float a, float b, float t) { return a + (b - a) * t; }
__device__ __forceinline__ float3 mul3(float3 a, float3 b) { return f3(a.x * b.x, a.y * b.y, a.z * b.z); }
__device__ __forceinline__ float3 min3(float3 a, float3 b) { return f3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
__device__ __forceinline__ float3 max3(float3 a, float3 b) { return f3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
__device__ __forceinline__ float smooth01(float t) { return t * t * (3.0f - 2.0f * t); }

// Maya's place2dTexture: repeat and offset first, then Rotate UV about the tile's centre
// (order and direction measured against Maya's own sampler). `turns` = rotation / 360 degrees.
__device__ __forceinline__ float2 placeUv(float2 uv, float repeatU, float repeatV, float offsetU, float offsetV, float turns)
{
    uv = make_float2(uv.x * repeatU + offsetU, uv.y * repeatV + offsetV);
    if (turns != 0.0f)
    {
        const float c = cospif(2.0f * turns), s = sinpif(2.0f * turns);
        const float u = uv.x - 0.5f, v = uv.y - 0.5f;
        uv = make_float2(c * u - s * v + 0.5f, s * u + c * v + 0.5f);
    }
    return uv;
}

// Schlick's bias: 0.5 = unchanged, lower pushes values down, higher up.
__device__ __forceinline__ float biasCurve(float v, float b)
{
    b = fminf(fmaxf(b, 1e-4f), 1.0f - 1e-4f);
    return v / ((1.0f / b - 2.0f) * (1.0f - v) + 1.0f);
}

__device__ float3 rgbToHsv(float3 c)
{
    const float mx = fmaxf(c.x, fmaxf(c.y, c.z)), mn = fminf(c.x, fminf(c.y, c.z));
    const float d = mx - mn;
    float h = 0.0f;
    if (d > 1e-8f)
    {
        if (mx == c.x)
            h = (c.y - c.z) / d;
        else if (mx == c.y)
            h = 2.0f + (c.z - c.x) / d;
        else
            h = 4.0f + (c.x - c.y) / d;
        h = fracf(h / 6.0f);
    }
    return f3(h, mx > 1e-8f ? d / mx : 0.0f, mx);
}

__device__ float3 hsvToRgb(float3 hsv)
{
    const float h = fracf(hsv.x) * 6.0f, s = fminf(fmaxf(hsv.y, 0.0f), 1.0f), v = hsv.z;
    const int i = int(floorf(h)) % 6;
    const float f = h - floorf(h);
    const float p = v * (1.0f - s), q = v * (1.0f - s * f), t = v * (1.0f - s * (1.0f - f));
    switch (i)
    {
    case 0: return f3(v, t, p);
    case 1: return f3(q, v, p);
    case 2: return f3(p, v, t);
    case 3: return f3(p, q, v);
    case 4: return f3(t, p, v);
    default: return f3(v, p, q);
    }
}

// --- noise -----------------------------------------------------------------------------------

__device__ __forceinline__ float gradDot(uint32_t h, float x, float y, float z)
{
    // 12 cube-edge directions (Perlin's improved noise).
    switch (h % 12u)
    {
    case 0: return x + y;
    case 1: return -x + y;
    case 2: return x - y;
    case 3: return -x - y;
    case 4: return x + z;
    case 5: return -x + z;
    case 6: return x - z;
    case 7: return -x - z;
    case 8: return y + z;
    case 9: return -y + z;
    case 10: return y - z;
    default: return -y - z;
    }
}

__device__ __forceinline__ float fade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }

// Gradient noise, about -1..1.
__device__ float perlin(float3 p, uint32_t seed)
{
    const float fx = floorf(p.x), fy = floorf(p.y), fz = floorf(p.z);
    const int ix = int(fx), iy = int(fy), iz = int(fz);
    const float x = p.x - fx, y = p.y - fy, z = p.z - fz;
    const float u = fade(x), v = fade(y), w = fade(z);
    const float n000 = gradDot(hash3i(ix, iy, iz, seed), x, y, z);
    const float n100 = gradDot(hash3i(ix + 1, iy, iz, seed), x - 1, y, z);
    const float n010 = gradDot(hash3i(ix, iy + 1, iz, seed), x, y - 1, z);
    const float n110 = gradDot(hash3i(ix + 1, iy + 1, iz, seed), x - 1, y - 1, z);
    const float n001 = gradDot(hash3i(ix, iy, iz + 1, seed), x, y, z - 1);
    const float n101 = gradDot(hash3i(ix + 1, iy, iz + 1, seed), x - 1, y, z - 1);
    const float n011 = gradDot(hash3i(ix, iy + 1, iz + 1, seed), x, y - 1, z - 1);
    const float n111 = gradDot(hash3i(ix + 1, iy + 1, iz + 1, seed), x - 1, y - 1, z - 1);
    return lerpf(lerpf(lerpf(n000, n100, u), lerpf(n010, n110, u), v), lerpf(lerpf(n001, n101, u), lerpf(n011, n111, u), v),
                 w);
}

// Cellular noise: distances to the nearest (f1) and second nearest (f2) random point.
__device__ void worley(float3 p, uint32_t seed, float& f1, float& f2)
{
    const int ix = int(floorf(p.x)), iy = int(floorf(p.y)), iz = int(floorf(p.z));
    f1 = f2 = 1e9f;
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
            {
                uint32_t h = hash3i(ix + dx, iy + dy, iz + dz, seed);
                const float3 c = f3(float(ix + dx) + sgRand(h), float(iy + dy) + sgRand(h), float(iz + dz) + sgRand(h));
                const float3 d = c - p;
                const float dist = sqrtf(dot(d, d));
                if (dist < f1)
                {
                    f2 = f1;
                    f1 = dist;
                }
                else if (dist < f2)
                    f2 = dist;
            }
}

// The blend across a block's wall: flat in the block's middle, a smooth step towards its neighbours that
// takes up the outer part of the block (so blocks are slightly domed, not flat with hairline walls). 0.36:
// the blend takes 28% of the block's width. Chosen against Redshift's render of Maxon's Box Noise as a
// colour and as a bump (scratchpad calib/): 0.42 gave scratch-like lines as a bump, 0.25 was too blurred.
#ifndef BV_BOX_EDGE_START
#define BV_BOX_EDGE_START 0.36f
#endif
__device__ __forceinline__ float boxEdge(float t)
{
    t = fminf(fmaxf((t - BV_BOX_EDGE_START) / (1.0f - 2.0f * BV_BOX_EDGE_START), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ float boxCorner(int x, int y, int z, uint32_t seed)
{
    uint32_t h = hash3i(x, y, z, seed);
    return sgRand(h);
}

// Block noise, 0..1: one random value per unit block, blended only near the walls (crisp), or smoothly all
// the way across (soft: plain value noise).
__device__ float boxNoise(float3 p, uint32_t seed, bool crisp)
{
    const float fx = floorf(p.x), fy = floorf(p.y), fz = floorf(p.z);
    const int ix = int(fx), iy = int(fy), iz = int(fz);
    const float u = crisp ? boxEdge(p.x - fx) : fade(p.x - fx), v = crisp ? boxEdge(p.y - fy) : fade(p.y - fy),
                w = crisp ? boxEdge(p.z - fz) : fade(p.z - fz);
    return lerpf(lerpf(lerpf(boxCorner(ix, iy, iz, seed), boxCorner(ix + 1, iy, iz, seed), u),
                       lerpf(boxCorner(ix, iy + 1, iz, seed), boxCorner(ix + 1, iy + 1, iz, seed), u), v),
                 lerpf(lerpf(boxCorner(ix, iy, iz + 1, seed), boxCorner(ix + 1, iy, iz + 1, seed), u),
                       lerpf(boxCorner(ix, iy + 1, iz + 1, seed), boxCorner(ix + 1, iy + 1, iz + 1, seed), u), v),
                 w);
}

#include "procedural.h"

// A noise value in 0..1 at p. cycles: Maxon Mod Noise's bands.
__device__ float noiseValue(uint32_t type, float3 p, int octaves, float gain, float lacunarity, uint32_t seed, float cycles = 0.0f)
{
    octaves = max(1, min(octaves, 12));
    if (type >= NoiseMaxon)
    {
        // Maxon Noise: Box, Noise, Turbulence and Ridged Multi Fractal keep the looks fitted to Redshift before.
        const int t = int(type - NoiseMaxon);
        if (t == 1)
            type = NoiseBox;
        else if (t == 13 || t == 8)
            type = NoiseFractal;
        else if (t == 21)
            type = NoiseTurbulence;
        else if (t == 34)
            type = NoiseRidged;
        else
            return maxonValue(t, p, octaves, gain, lacunarity, seed, cycles);
    }
    if (type == NoiseBox)
    {
        float sum = 0.0f, amp = 1.0f, norm = 0.0f;
        for (int o = 0; o < octaves; ++o)
        {
            // The two biggest sizes of block have crisp walls; the detail inside them is soft (as Redshift's
            // render of Maxon's Box Noise looks: with every octave crisp the finest grid dominated a bump made
            // from it). Each octave is shifted, so walls don't line up.
            sum += amp * boxNoise(p + f3(0.31f, 0.67f, 0.43f) * float(o), seed + uint32_t(o) * 131u, o < 2);
            norm += amp;
            amp *= gain;
            p = p * lacunarity;
        }
        return sum / norm;
    }
    if (type == NoiseCell || type == NoiseVoronoiEdges)
    {
        float sum = 0.0f, amp = 1.0f, norm = 0.0f;
        for (int o = 0; o < octaves; ++o)
        {
            float f1, f2;
            worley(p, seed + uint32_t(o) * 131u, f1, f2);
            sum += amp * (type == NoiseCell ? fminf(f1, 1.0f) : fminf(f2 - f1, 1.0f));
            norm += amp;
            amp *= gain;
            p = p * lacunarity;
        }
        return sum / norm;
    }
    float sum = 0.0f, amp = 1.0f, norm = 0.0f, weight = 1.0f;
    for (int o = 0; o < octaves; ++o)
    {
        const float n = perlin(p, seed + uint32_t(o) * 131u);
        if (type == NoiseTurbulence)
            sum += amp * fabsf(n);
        else if (type == NoiseRidged)
        {
            float r = 1.0f - fabsf(n);
            r *= r * weight;
            weight = fminf(fmaxf(r * 2.0f, 0.0f), 1.0f);
            sum += amp * r;
        }
        else
            sum += amp * n;
        norm += amp;
        amp *= gain;
        p = p * lacunarity;
    }
    sum /= norm;
    if (type == NoiseFractal)
        return fminf(fmaxf(0.5f + 0.5f * sum * 1.4f, 0.0f), 1.0f);
    return fminf(fmaxf(sum * (type == NoiseTurbulence ? 1.6f : 1.0f), 0.0f), 1.0f);
}

// --- ramps and curves --------------------------------------------------------------------------

__device__ __forceinline__ float interpT(float t, uint32_t mode)
{
    switch (mode)
    {
    case 0: return 0.0f;                        // none (step)
    case 2: return t * t;                       // exponential up
    case 3: return 1.0f - (1.0f - t) * (1.0f - t); // exponential down
    case 4:
    case 5: return smooth01(t);                 // smooth, bump
    default: return t;                          // linear, spike
    }
}

// Maya ramp keys: (position, r, g, b) x count, sorted by position.
__device__ float3 rampColor(const float* keys, int count, float t, uint32_t interp)
{
    if (count <= 0)
        return f3(0.0f);
    if (t <= keys[0])
        return f3(keys[1], keys[2], keys[3]);
    for (int k = 0; k + 1 < count; ++k)
    {
        const float* a = keys + k * 4;
        const float* b = a + 4;
        if (t < b[0])
        {
            const float span = fmaxf(b[0] - a[0], 1e-8f);
            const float s = interpT((t - a[0]) / span, interp);
            return lerp3(f3(a[1], a[2], a[3]), f3(b[1], b[2], b[3]), s);
        }
    }
    const float* last = keys + (count - 1) * 4;
    return f3(last[1], last[2], last[3]);
}

// Maya remap curves: (position, value..., interp) with `width` floats per key, `channels` values.
// Per-key interpolation (Maya: 0 none, 1 linear, 2 smooth, 3 spline).
__device__ float3 curveValue(const float* keys, int count, int channels, float t)
{
    const int width = channels + 2;
    if (count <= 0)
        return f3(0.0f);
    auto val = [&](const float* k) {
        return channels == 1 ? f3(k[1]) : f3(k[1], k[2], k[3]);
    };
    if (t <= keys[0])
        return val(keys);
    for (int k = 0; k + 1 < count; ++k)
    {
        const float* a = keys + k * width;
        const float* b = a + width;
        if (t < b[0])
        {
            const float s = (t - a[0]) / fmaxf(b[0] - a[0], 1e-8f);
            const int mode = int(a[width - 1]);
            const float w = mode == 0 ? 0.0f : (mode >= 2 ? smooth01(s) : s);
            return lerp3(val(a), val(b), w);
        }
    }
    return val(keys + (count - 1) * width);
}

__device__ float3 distanceToSegment(float3 p, float3 a, float3 b)
{
    const float3 edge = b - a;
    return a + edge * clamp01(dot(p - a, edge) / fmaxf(dot(edge, edge), 1e-24f));
}

__device__ float4 distanceShader(const GpuShaderOp& op, const ShadeCtx& ctx,
                                 float3 nearColor, float3 farColor, float3 insideNear, float3 insideFar, float noise)
{
    const uint32_t self = params.instanceCrypto && ctx.geom ? __float_as_uint(params.instanceCrypto[ctx.instance].x) : 0u;
    const float* ramp = params.shaderTable ? params.shaderTable + op.i[0] : nullptr;
    const int falloffKeys = int(op.f[7]);
    const float* falloff = ramp ? ramp + 5 * op.i[1] : nullptr;
    const float* tree = falloff ? falloff + 3 * falloffKeys : nullptr;
    const float far = op.f[1];
    float best = far * far;
    float3 direction = f3(0.0f);
    bool interior = false;
    for (uint32_t offset = 0; offset < uint32_t(op.i[2]);)
    {
        const float* node = tree + offset;
        const float3 lower = f3(node[0], node[1], node[2]);
        const float3 upper = f3(node[3], node[4], node[5]);
        const float3 outside = max3(f3(0.0f), max3(lower - ctx.P, ctx.P - upper));
        if (dot(outside, outside) > best)
        {
            offset = __float_as_uint(node[6]);
            continue;
        }
        const int count = int(node[7]);
        offset += kDistanceBounds + count * kDistanceTriangle;
        const float* tri = node + kDistanceBounds;
        for (int k = 0; k < count; ++k, tri += kDistanceTriangle)
        {
            const bool sameObject = self == __float_as_uint(tri[9]);
            if ((op.i[3] == 0 && sameObject) || (op.i[3] == 1 && !sameObject))
                continue;
            const float3 a = f3(tri[0], tri[1], tri[2]), b = f3(tri[3], tri[4], tri[5]);
            const float3 c = f3(tri[6], tri[7], tri[8]);
            const float3 normal = cross(b - a, c - a);
            const float normal2 = dot(normal, normal);
            if (normal2 <= 1e-24f)
                continue;
            const float side = dot(normal, ctx.P - a);
            if (side < 0.0f && op.f[3] == 0.0f && op.f[4] == 0.0f)
                continue;
            float3 closest = ctx.P - normal * (side / normal2);
            if (dot(cross(b - a, closest - a), normal) < 0.0f ||
                dot(cross(c - b, closest - b), normal) < 0.0f ||
                dot(cross(a - c, closest - c), normal) < 0.0f)
            {
                closest = distanceToSegment(ctx.P, a, b);
                const float3 q = distanceToSegment(ctx.P, b, c);
                const float3 r = distanceToSegment(ctx.P, c, a);
                if (dot(q - ctx.P, q - ctx.P) < dot(closest - ctx.P, closest - ctx.P))
                    closest = q;
                if (dot(r - ctx.P, r - ctx.P) < dot(closest - ctx.P, closest - ctx.P))
                    closest = r;
            }
            const float3 delta = closest - ctx.P;
            const float distance2 = dot(delta, delta);
            if (distance2 > best || (sameObject && op.i[3] != 3 && distance2 < 1e-10f))
                continue;
            best = distance2;
            direction = distance2 > 0.0f ? delta * rsqrtf(distance2) : f3(0.0f);
            interior = side < 0.0f;
        }
    }
    const float distance = sqrtf(best);
    const float near = op.f[0];
    float t = far > near ? clamp01((distance - near) / (far - near)) : float(distance >= far);
    if (op.f[6] == 1.0f)
        return f4(direction, 1.0f);
    // bvDistance's Falloff curve: how much there is (1 solid .. 0 empty) across near .. far. The colours and the
    // gradient follow it (a straight line, the default, = as before).
    const float amount = falloffKeys > 0 ? clamp01(curveValue(falloff, falloffKeys, 1, t).x) : 1.0f - t;
    if (falloffKeys > 0)
        t = 1.0f - amount;
    if (op.f[6] == 2.0f)
    {
        // Alpha, broken up by the noise (0..1): an erosion threshold. Falloff Only: what is fully there stays and
        // what is empty stays empty; only the part fading out is eaten into. All: holes in the solid part too.
        float alpha = amount;
        const float mode = op.f[8], strength = op.f[9], soft = op.f[10];
        if (mode != 0.0f)
        {
            const float n = clamp01(noise);
            const float eroded = clamp01((amount - n * (1.0f - soft)) / soft);
            alpha = amount + (eroded - amount) * strength;
            if (mode == 2.0f) // holes where the noise is under half the amount (amount 1: about half of a 0..1 noise)
                alpha *= 1.0f + (clamp01((n - 0.5f * strength) / soft) - 1.0f) * strength;
        }
        return f4(alpha);
    }
    float3 color;
    if (op.i[1] > 0)
        color = curveValue(ramp, op.i[1], 3, t);
    else if (op.f[4] != 0.0f && interior)
        color = lerp3(insideNear, insideFar, op.f[5] == 1.0f || op.f[5] == 3.0f ? 0.0f : t);
    else
        color = lerp3(nearColor, farColor, op.f[4] != 0.0f && (op.f[5] == 2.0f || op.f[5] == 3.0f) ? 0.0f : t);
    return f4(color, op.f[2] != 0.0f ? t : distance);
}

// --- blending ------------------------------------------------------------------------------------

__device__ float3 blendColours(float3 a, float3 b, uint32_t mode)
{
    switch (mode)
    {
    case BlendAverage: return (a + b) * 0.5f;
    case BlendAdd: return a + b;
    case BlendSubtract: return a - b;
    case BlendMultiply: return mul3(a, b);
    case BlendDifference: return f3(fabsf(a.x - b.x), fabsf(a.y - b.y), fabsf(a.z - b.z));
    case BlendLighten: return max3(a, b);
    case BlendDarken: return min3(a, b);
    case BlendScreen: return f3(1.0f) - mul3(f3(1.0f) - a, f3(1.0f) - b);
    case BlendOverlay:
    case BlendHardlight:
    {
        const float3 base = mode == BlendOverlay ? a : b, top = mode == BlendOverlay ? b : a;
        auto ch = [](float x, float y) { return x < 0.5f ? 2.0f * x * y : 1.0f - 2.0f * (1.0f - x) * (1.0f - y); };
        return f3(ch(base.x, top.x), ch(base.y, top.y), ch(base.z, top.z));
    }
    case BlendSoftlight:
    {
        auto ch = [](float x, float y) { return (1.0f - 2.0f * y) * x * x + 2.0f * y * x; };
        return f3(ch(a.x, b.x), ch(a.y, b.y), ch(a.z, b.z));
    }
    case BlendBurn:
    {
        auto ch = [](float x, float y) { return y <= 0.0f ? 0.0f : fmaxf(0.0f, 1.0f - (1.0f - x) / y); };
        return f3(ch(a.x, b.x), ch(a.y, b.y), ch(a.z, b.z));
    }
    case BlendDodge:
    {
        auto ch = [](float x, float y) { return y >= 1.0f ? 1.0f : fminf(1.0f, x / (1.0f - y)); };
        return f3(ch(a.x, b.x), ch(a.y, b.y), ch(a.z, b.z));
    }
    case BlendExclusion: return a + b - mul3(a, b) * 2.0f;
    case BlendDivide:
        return f3(b.x != 0.0f ? a.x / b.x : 0.0f, b.y != 0.0f ? a.y / b.y : 0.0f, b.z != 0.0f ? a.z / b.z : 0.0f);
    case BlendSaturate: return mul3(a, f3(1.0f) + b);
    case BlendDesaturate: return mul3(a, f3(1.0f) - b);
    case BlendIlluminate: return mul3(a, b * 2.0f);
    default: return b; // normal, replace
    }
}

// --- surface helpers --------------------------------------------------------------------------

__device__ __forceinline__ float fresnelConductor(float cosi, float eta, float k)
{
    const float c2 = cosi * cosi;
    const float ek = eta * eta + k * k;
    const float rs = (ek - 2.0f * eta * cosi + c2) / (ek + 2.0f * eta * cosi + c2);
    const float rp = (ek * c2 - 2.0f * eta * cosi + 1.0f) / (ek * c2 + 2.0f * eta * cosi + 1.0f);
    return 0.5f * (rs + rp);
}

// Value of a vertex / particle / object attribute (slot), or false if this object doesn't have it.
__device__ bool attributeValue(const ShadeCtx& ctx, int slot, float4& out)
{
    if (slot < 0 || slot >= int(kMaxAttributes))
        return false;
    if (ctx.geom && ctx.geom->attributes[slot])
    {
        const float4* a = ctx.geom->attributes[slot];
        if (ctx.geom->type != GeomType::Triangles) // per sphere / per curve segment
            out = a[ctx.prim];
        else
        {
            const uint3 tri = ctx.geom->indices[ctx.prim];
            const float w0 = 1.0f - ctx.bary.x - ctx.bary.y;
            const float4 x = a[tri.x], y = a[tri.y], z = a[tri.z];
            out = make_float4(x.x * w0 + y.x * ctx.bary.x + z.x * ctx.bary.y, x.y * w0 + y.y * ctx.bary.x + z.y * ctx.bary.y,
                              x.z * w0 + y.z * ctx.bary.x + z.z * ctx.bary.y, x.w * w0 + y.w * ctx.bary.x + z.w * ctx.bary.y);
        }
        return true;
    }
    if (params.instanceAttributes)
    {
        const float4 v = params.instanceAttributes[size_t(ctx.instance) * kMaxAttributes + slot];
        if (!isnan(v.x))
        {
            out = v;
            return true;
        }
    }
    return false;
}

// Rotation by angles (turns) about X, then Y, then Z.
// A world point in a projection's placement box space (-1..1 inside; 12 floats, row-major 3x4, in the
// shader table at offset - 1).
__device__ __forceinline__ float3 placementPoint(int offsetPlus1, float3 p)
{
    const float* m = params.shaderTable + (offsetPlus1 - 1);
    return f3(m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3], m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
              m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]);
}

__device__ float3 rotateXYZ(float3 p, float rx, float ry, float rz)
{
    if (rx != 0.0f)
    {
        const float c = cospif(2.0f * rx), s = sinpif(2.0f * rx);
        p = f3(p.x, c * p.y - s * p.z, s * p.y + c * p.z);
    }
    if (ry != 0.0f)
    {
        const float c = cospif(2.0f * ry), s = sinpif(2.0f * ry);
        p = f3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
    }
    if (rz != 0.0f)
    {
        const float c = cospif(2.0f * rz), s = sinpif(2.0f * rz);
        p = f3(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
    }
    return p;
}

// --- the interpreter ----------------------------------------------------------------------------

// A graph being run. Runs can pause: ops that trace rays (ambient occlusion, curvature) ask the
// caller to trace one ray (needTrace), and continue from the same op with the answer. Tracing
// isn't allowed inside the callable program that runs the graph.
constexpr uint32_t kTraceDistance = 1u; // answer = distance to the nearest surface, -1 = none
constexpr uint32_t kTraceBlocked = 2u;  // answer = 1 if anything is within tMax, -1 if not
constexpr uint32_t kTraceSurface = 3u;  // as kTraceDistance; then origin / dir / tMax = hit point, normal, instance

struct GraphState
{
    ShadeCtx ctx;      // uv changes inside tri-planar projections
    float2 uv0;        // the surface's own uv
    float4 reg[kShaderRegisters];
    float4 result;
    int32_t start;
    uint32_t length;
    uint32_t pc;       // op to run next
    uint32_t canTrace; // 0: tracing ops give their unblocked value (shadow rays' any-hit)
    uint32_t needTrace;
    uint32_t ray;      // rays traced so far by the current op
    float accum;       // what those rays found
    float answer;      // distance the last ray travelled, -1 = nothing hit
    // The ray to trace; after a kTraceSurface trace: origin = where it hit, dir = that surface's normal,
    // tMax = its instance (as bits). (Kept to this size: the shadow rays' any-hit programs carry this
    // state too, and 40 more bytes cost every render 2.5%; measured 2026-11-26.)
    float3 origin, dir;
    float tMax;
    // Occlusion without tracing here: 1 = assume the ray is clear, 2 = assume it's blocked; the
    // ray to test is handed back (probe...). 0 = trace (through the caller) as usual.
    uint32_t aoAssume;
    uint32_t probeSet;
    float3 probeOrigin, probeDir;
    float probeTMax;
};

// The ambient-occlusion ray a hit's node graphs share (see GraphState::aoAssume).
struct AoProbe
{
    uint32_t set;
    float3 origin, dir;
    float tMax;
};

} // namespace bv

// Runs a graph (as an OptiX direct callable: one compiled copy, however many places call it).
extern "C" __device__ void __direct_callable__graph(bv::GraphState* stp)
{
    using namespace bv;
    GraphState& st = *stp;
    ShadeCtx& ctx = st.ctx;
    float4* reg = st.reg;
    st.needTrace = 0;
    for (uint32_t k = st.pc; k < st.length; ++k)
    {
        const GpuShaderOp& op = params.shaderOps[st.start + k];
        auto in = [&](int j) -> float4 {
            if (op.in[j] == 0xff)
                return op.c[j];
            const float4 v = reg[op.in[j]];
            switch (op.comp[j])
            {
            case 1: return f4(v.x);
            case 2: return f4(v.y);
            case 3: return f4(v.z);
            case 4: return f4(v.w);
            default: return v;
            }
        };
        float4 r = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        switch (op.op)
        {
        case OpDistance:
            r = distanceShader(op, ctx, rgb(in(0)), rgb(in(1)), rgb(in(2)), rgb(in(3)), in(4).x);
            break;
        case OpFile:
        {
            const float2 uv = placeUv(ctx.uv, op.f[0], op.f[1], op.f[2], op.f[3], op.f[4]);
            if (op.i[0] < 0)
            {
                r = in(2);
                break;
            }
            float4 t = fetchTexture(op.i[0], uv, ctx.uvFootprint * fmaxf(fabsf(op.f[0]), fabsf(op.f[1])));
            if (op.i[1])
                t.w = lum(rgb(t));
            float3 c = rgb(t);
            if (op.f[5] != 0.0f)
                c = f3(1.0f) - c;
            c = mul3(c, rgb(in(0))) + rgb(in(1));
            r = f4(c, t.w * op.f[6] + op.f[7]);
            break;
        }
        case OpChecker:
        {
            const float2 puv = placeUv(ctx.uv, op.f[1], op.f[2], op.f[3], op.f[4], op.f[5]);
            const float u = puv.x, v = puv.y;
            const bool odd = ((int(floorf(u * 2.0f)) + int(floorf(v * 2.0f))) & 1) != 0;
            const float3 a = rgb(in(0)), b = rgb(in(1)), mid = (a + b) * 0.5f;
            r = f4(lerp3(mid, odd ? b : a, op.f[0]), 1.0f);
            break;
        }
        case OpGrid:
        {
            // Coverage of lines centred on whole numbers, width w, over a box of width fw around x.
            auto lines = [](float x, float w, float fw) {
                auto integral = [w](float t) { const float s = t + 0.5f * w; return floorf(s) * w + fminf(fracf(s), w); };
                if (fw < 1e-4f)
                    return fracf(x + 0.5f * w) < w ? 1.0f : 0.0f;
                return clamp01((integral(x + 0.5f * fw) - integral(x - 0.5f * fw)) / fw);
            };
            const float2 puv = placeUv(ctx.uv, op.f[1], op.f[2], op.f[3], op.f[4], op.f[7]);
            const float u = puv.x, v = puv.y;
            // Turned: either repeat can lie along either axis, so filter by the larger.
            const float big = fmaxf(fabsf(op.f[1]), fabsf(op.f[2]));
            const float lu = lines(u, op.f[5], ctx.uvFootprint * (op.f[7] != 0.0f ? big : fabsf(op.f[1])));
            const float lv = lines(v, op.f[6], ctx.uvFootprint * (op.f[7] != 0.0f ? big : fabsf(op.f[2])));
            const float m = 1.0f - (1.0f - lu) * (1.0f - lv);
            const float3 a = rgb(in(0)), b = rgb(in(1)), mid = (a + b) * 0.5f;
            const float3 c = lerp3(b, a, m);
            r = f4(mid + (c - mid) * op.f[0], 0.5f + (m - 0.5f) * op.f[0]);
            break;
        }
        case OpRamp:
        {
            float u = op.f[4] != 0.0f ? in(0).x : ctx.uv.x * op.f[0] + op.f[2];
            float v = op.f[5] != 0.0f ? in(1).x : ctx.uv.y * op.f[1] + op.f[3];
            u = fracf(u);
            v = fracf(v);
            float t;
            switch (op.i[0])
            {
            case 1: t = u; break;
            case 2: t = (u + v) * 0.5f; break;
            case 3: t = atan2f(v - 0.5f, u - 0.5f) * (0.5f * kInvPi) + 0.5f; break;
            case 4: t = sqrtf((u - 0.5f) * (u - 0.5f) + (v - 0.5f) * (v - 0.5f)) * 2.0f; break;
            case 5: t = fmaxf(fabsf(u - 0.5f), fabsf(v - 0.5f)) * 2.0f; break;
            case 6: t = u * v; break;
            default: t = v; break;
            }
            r = f4(rampColor(params.shaderTable + op.i[2], op.i[3], t, uint32_t(op.i[1])), 1.0f);
            break;
        }
        case OpRemapValue:
        {
            const float x = in(0).x;
            const float t = (x - op.f[0]) / ((op.f[1] - op.f[0]) != 0.0f ? (op.f[1] - op.f[0]) : 1.0f);
            const float value = curveValue(params.shaderTable + op.i[0], op.i[1], 1, t).x;
            const float3 colour = curveValue(params.shaderTable + op.i[2], op.i[3], 3, t);
            const float scale = op.f[3] - op.f[2];
            r = f4(colour * scale + f3(op.f[2]), value * scale + op.f[2]);
            break;
        }
        case OpRemapColor:
        {
            float3 c = rgb(in(0));
            if (op.i[0])
                c = rgbToHsv(c);
            const float span = (op.f[1] - op.f[0]) != 0.0f ? (op.f[1] - op.f[0]) : 1.0f;
            const int n0 = op.i[2] & 1023, n1 = (op.i[2] >> 10) & 1023, n2 = (op.i[2] >> 20) & 1023;
            const float* t0 = params.shaderTable + op.i[1];
            const float* t1 = t0 + n0 * 3;
            const float* t2 = t1 + n1 * 3;
            float3 o = f3(curveValue(t0, n0, 1, (c.x - op.f[0]) / span).x, curveValue(t1, n1, 1, (c.y - op.f[0]) / span).x,
                          curveValue(t2, n2, 1, (c.z - op.f[0]) / span).x);
            o = o * (op.f[3] - op.f[2]) + f3(op.f[2]);
            if (op.i[0])
                o = hsvToRgb(o);
            r = f4(o, 1.0f);
            break;
        }
        case OpBlend:
        {
            const float b = in(2).x;
            const float4 a = in(0), c = in(1);
            r = make_float4(lerpf(c.x, a.x, b), lerpf(c.y, a.y, b), lerpf(c.z, a.z, b), lerpf(c.w, a.w, b));
            break;
        }
        case OpLayer:
        {
            const float4 below = in(0), layer = in(1);
            float alpha = fminf(fmaxf(in(2).x, 0.0f), 1.0f);
            if (op.i[0] == BlendReplace)
                alpha = 1.0f;
            const float3 mixed = blendColours(rgb(below), rgb(layer), uint32_t(op.i[0]));
            r = f4(lerp3(rgb(below), mixed, alpha), alpha + below.w * (1.0f - alpha));
            break;
        }
        case OpColorCorrect:
        {
            float3 c = max3(rgb(in(0)), f3(0.0f));
            const float g = fmaxf(op.f[0], 1e-4f);
            if (g != 1.0f)
                c = f3(powf(c.x, 1.0f / g), powf(c.y, 1.0f / g), powf(c.z, 1.0f / g));
            if (op.f[2] != 0.0f || op.f[3] != 1.0f)
            {
                float3 hsv = rgbToHsv(c);
                hsv.x += op.f[2] / 360.0f;
                hsv.y *= op.f[3];
                c = hsvToRgb(hsv);
            }
            if (op.f[1] != 0.5f)
                c = (c - f3(0.5f)) * (op.f[1] * 2.0f) + f3(0.5f);
            c = max3(c, f3(0.0f)) * op.f[4];
            r = f4(c, in(0).w);
            break;
        }
        case OpMath:
        {
            const float4 a = in(0), b = in(1);
            auto each = [&](float4 x, float4 y, auto fn) {
                return make_float4(fn(x.x, y.x), fn(x.y, y.y), fn(x.z, y.z), fn(x.w, y.w));
            };
            switch (op.i[0])
            {
            case MathAdd: r = a + b + in(2) + in(3); break;
            case MathSubtract: r = a - b - in(2) - in(3); break;
            case MathMultiply: r = each(a, b, [](float x, float y) { return x * y; }); break;
            case MathDivide: r = each(a, b, [](float x, float y) { return y != 0.0f ? x / y : 0.0f; }); break;
            case MathPower:
                r = each(a, b, [](float x, float y) { return x <= 0.0f && y != floorf(y) ? 0.0f : powf(x, y); });
                break;
            case MathAverage:
            {
                const int n = max(1, min(op.i[1], 4));
                float4 s = a;
                if (n > 1) s = s + b;
                if (n > 2) s = s + in(2);
                if (n > 3) s = s + in(3);
                r = s * (1.0f / float(n));
                break;
            }
            case MathReverse: r = f4(1.0f) - a; break;
            case MathClamp:
            {
                const float4 lo = b, hi = in(2);
                r = make_float4(fminf(fmaxf(a.x, lo.x), hi.x), fminf(fmaxf(a.y, lo.y), hi.y), fminf(fmaxf(a.z, lo.z), hi.z),
                                fminf(fmaxf(a.w, lo.w), hi.w));
                break;
            }
            case MathSetRange:
            {
                const float4 lo = b, hi = in(2), oldLo = in(3), oldHi = in(4);
                auto ch = [](float x, float l, float h, float ol, float oh) {
                    const float span = oh - ol;
                    return span != 0.0f ? l + (x - ol) / span * (h - l) : l;
                };
                r = make_float4(ch(a.x, lo.x, hi.x, oldLo.x, oldHi.x), ch(a.y, lo.y, hi.y, oldLo.y, oldHi.y),
                                ch(a.z, lo.z, hi.z, oldLo.z, oldHi.z), 1.0f);
                break;
            }
            case MathCondition:
            {
                const float x = a.x, y = b.x;
                bool c;
                switch (int(op.f[0]))
                {
                case 1: c = x != y; break;
                case 2: c = x > y; break;
                case 3: c = x >= y; break;
                case 4: c = x < y; break;
                case 5: c = x <= y; break;
                default: c = x == y; break;
                }
                r = c ? in(2) : in(3);
                break;
            }
            case MathLuminance: r = f4(lum(rgb(a))); break;
            case MathGamma:
                r = each(a, b, [](float x, float y) { return x > 0.0f && y != 0.0f ? powf(x, 1.0f / y) : 0.0f; });
                break;
            case MathRgbToHsv: r = f4(rgbToHsv(rgb(a)), a.w); break;
            case MathHsvToRgb: r = f4(hsvToRgb(rgb(a)), a.w); break;
            case MathMix:
            {
                const float t = in(2).x;
                r = a + (b - a) * t;
                break;
            }
            case MathMin: r = each(a, b, [](float x, float y) { return fminf(x, y); }); break;
            case MathMax: r = each(a, b, [](float x, float y) { return fmaxf(x, y); }); break;
            case MathAbs: r = make_float4(fabsf(a.x), fabsf(a.y), fabsf(a.z), fabsf(a.w)); break;
            case MathContrast:
            {
                // Maya contrast node: an S-curve around the bias.
                const float4 bias = in(2);
                auto ch = [](float x, float c, float bi) {
                    bi = fminf(fmaxf(bi, 1e-4f), 1.0f - 1e-4f);
                    if (x < bi)
                        return 0.5f * powf(fmaxf(x / bi, 0.0f), c) * 2.0f * bi;
                    return 1.0f - 0.5f * powf(fmaxf((1.0f - x) / (1.0f - bi), 0.0f), c) * 2.0f * (1.0f - bi);
                };
                r = make_float4(ch(a.x, b.x, bias.x), ch(a.y, b.y, bias.y), ch(a.z, b.z, bias.z), a.w);
                break;
            }
            default: r = a; break;
            }
            break;
        }
        case OpState:
            switch (op.i[0])
            {
            case StateFacingRatio: r = f4(fmaxf(dot(ctx.N, ctx.V), 0.0f)); break;
            case StateUv: r = make_float4(ctx.uv.x, ctx.uv.y, 0.0f, 1.0f); break;
            case StatePointWorld: r = f4(ctx.P, 1.0f); break;
            case StatePointObject: r = f4(ctx.Po, 1.0f); break;
            case StateNormalWorld: r = f4(ctx.front ? ctx.N : -ctx.N, 1.0f); break;
            case StateNormalObject: r = f4(ctx.No, 1.0f); break;
            case StateFlippedNormal: r = f4(ctx.front ? 0.0f : 1.0f); break;
            case StateRayLength: r = f4(ctx.rayLength); break;
            default: r = f4(-ctx.V, 1.0f); break;
            }
            break;
        case OpFresnel:
        {
            const float cosi = fminf(fmaxf(dot(ctx.N, ctx.V), 0.0f), 1.0f);
            float F, F0;
            if (op.f[0] != 0.0f)
            {
                const float eta = fmaxf(op.f[2], 1.0001f);
                if (op.i[0] == 1)
                {
                    F = fresnelConductor(cosi, eta, op.f[3]);
                    F0 = fresnelConductor(1.0f, eta, op.f[3]);
                }
                else
                {
                    F = fresnelDielectric(cosi, eta);
                    F0 = fresnelDielectric(1.0f, eta);
                }
                if (op.f[4] != 0.0f) // "correct intensity": facing = 0, edge = 1
                    F = (F - F0) / fmaxf(1.0f - F0, 1e-4f);
            }
            else
                F = powf(1.0f - cosi, fmaxf(op.f[1], 0.0f));
            F = fminf(fmaxf(F, 0.0f), 1.0f);
            r = f4(lerp3(rgb(in(0)), rgb(in(1)), F), F);
            break;
        }
        case OpOcclusion:
        {
            // Rays around the normal within the spread cone; at bounces one ray is enough
            // (passes average the noise away). Each ray is traced by the caller.
            if (st.aoAssume)
            {
                // The caller traces one ray for the hit later and picks the result of the run
                // that assumed what the ray found (see runHitGraphs). Every occlusion node of
                // the hit shares that ray (the first one met sets it).
                if (!st.probeSet)
                {
                    const float spread = fminf(fmaxf(op.f[0], 0.01f), 1.0f);
                    const float cosMax = cosf(spread * 0.5f * kPi);
                    float3 t, b;
                    basis(ctx.N, t, b);
                    uint32_t s = sgHash(ctx.seed ^ 0x2545F491u);
                    const float cosT = 1.0f - sgRand(s) * (1.0f - cosMax);
                    const float sinT = sqrtf(fmaxf(0.0f, 1.0f - cosT * cosT));
                    const float phi = 2.0f * kPi * sgRand(s);
                    st.probeOrigin = ctx.P + ctx.N * 1e-3f;
                    st.probeDir = t * (sinT * cosf(phi)) + b * (sinT * sinf(phi)) + ctx.N * cosT;
                    st.probeTMax = aoRayLength(op.f[2], op.f[1], sgRand(s));
                    st.probeSet = 1;
                }
                float open = st.aoAssume == 1 ? 1.0f : 0.0f;
                if (op.f[3] != 0.0f)
                    open = 1.0f - open;
                r = f4(lerp3(rgb(in(1)), rgb(in(0)), open), op.f[4] != 0.0f ? open : 1.0f);
                break;
            }
            const uint32_t rays = st.canTrace ? (ctx.bounce == 0 ? uint32_t(max(1, (op.i[0] + 15) / 16)) : 1u) : 0u;
            if (st.ray > 0 && st.answer >= 0.0f)
                st.accum += 1.0f; // blocked
            if (st.ray < rays)
            {
                const float spread = fminf(fmaxf(op.f[0], 0.01f), 1.0f);
                const float cosMax = cosf(spread * 0.5f * kPi);
                float3 t, b;
                basis(ctx.N, t, b);
                uint32_t s = sgHash(ctx.seed ^ (k * 7919u) ^ (st.ray * 104729u));
                const float cosT = 1.0f - sgRand(s) * (1.0f - cosMax);
                const float sinT = sqrtf(fmaxf(0.0f, 1.0f - cosT * cosT));
                const float phi = 2.0f * kPi * sgRand(s);
                st.origin = ctx.P + ctx.N * 1e-3f;
                st.dir = t * (sinT * cosf(phi)) + b * (sinT * sinf(phi)) + ctx.N * cosT;
                st.tMax = aoRayLength(op.f[2], op.f[1], sgRand(s));
                ++st.ray;
                st.needTrace = kTraceBlocked;
                st.pc = k;
                return;
            }
            float open = rays ? 1.0f - st.accum / float(rays) : 1.0f;
            st.ray = 0;
            st.accum = 0.0f;
            if (op.f[3] != 0.0f)
                open = 1.0f - open;
            r = f4(lerp3(rgb(in(1)), rgb(in(0)), open), op.f[4] != 0.0f ? open : 1.0f);
            break;
        }
        case OpNoise:
        {
            const bool fromInput = op.i[2] == NoiseFromInput;
            float3 p;
            if (fromInput)
                p = rgb(in(2));
            else
            {
                p = op.i[2] == NoiseUv ? f3(ctx.uv.x, ctx.uv.y, 0.0f) : (op.i[2] == NoiseWorld ? ctx.P : ctx.Po);
                p = mul3(p, f3(op.f[9], op.f[10], op.f[11])) + f3(op.f[12], op.f[13], op.f[14]);
            }
            p = p + f3(0.37f, 0.71f, 0.13f) * op.f[8]; // time
            const uint32_t seed = uint32_t(op.i[3]);
            if (op.f[6] != 0.0f)
            {
                const float3 q = p * (op.f[7] != 0.0f ? op.f[7] : 1.0f);
                p = p + f3(perlin(q, seed + 11u), perlin(q, seed + 23u), perlin(q, seed + 37u)) * op.f[6];
            }
            float v = noiseValue(uint32_t(op.i[0]), p, op.i[1], op.f[4], op.f[5], seed, fromInput ? op.f[11] : 0.0f);
            if (fromInput)
            {
                if (op.f[9] != 0.0f)
                    v = fabsf(v * 2.0f - 1.0f);
                v += op.f[10];
            }
            if (op.f[15] != 0.0f)
                v = fminf(fmaxf((v - 0.5f) * (1.0f + op.f[15]) + 0.5f, 0.0f), 1.0f);
            const float span = op.f[2] - op.f[1];
            v = span != 0.0f ? fminf(fmaxf((v - op.f[1]) / span, 0.0f), 1.0f) : (v >= op.f[1] ? 1.0f : 0.0f);
            v = biasCurve(v, op.f[3]);
            float3 a = rgb(in(0)), b = rgb(in(1));
            if (op.f[0] != 0.0f)
            {
                const float3 tmp = a;
                a = b;
                b = tmp;
            }
            r = f4(lerp3(a, b, v), v);
            break;
        }
        case OpCoord:
        {
            float3 p = op.i[0] == NoiseUv ? f3(ctx.uv.x, ctx.uv.y, 0.0f) : (op.i[0] == NoiseWorld ? ctx.P : ctx.Po);
            p = mul3(p + f3(op.f[9], op.f[10], op.f[11]), f3(op.f[0], op.f[1], op.f[2]));
            p = rotateXYZ(p, op.f[6], op.f[7], op.f[8]) + f3(op.f[3], op.f[4], op.f[5]);
            r = f4(p, 0.0f);
            break;
        }
        case OpPattern:
        {
            float3 p = rgb(in(2));
            if (op.f[11] > 0.0f && op.i[0] >= PatMandelbrot && op.i[0] <= PatMultibrot)
            {
                // A fractal is flat (x, y): in object / world space (f11 = 1 / 2) it lies across the axis the
                // surface faces most, seen the right way round from that side (as Maya's top / front / side views).
                const float3 n = op.f[11] > 1.5f ? ctx.N : ctx.No;
                const float ax = fabsf(n.x), ay = fabsf(n.y), az = fabsf(n.z);
                if (ay >= ax && ay >= az)
                    p = f3(p.x, -p.z * copysignf(1.0f, n.y), p.y);
                else if (ax >= az)
                    p = f3(-p.z * copysignf(1.0f, n.x), p.y, p.x);
                else
                    p = f3(p.x * copysignf(1.0f, n.z), p.y, p.z);
            }
            float v = fminf(fmaxf(patternValue(op, p, in(3).x), 0.0f), 1.0f);
            if (op.f[15] != 0.0f)
                v = 1.0f - v;
            r = f4(lerp3(rgb(in(0)), rgb(in(1)), v), v);
            break;
        }
        case OpAttribute:
        {
            float4 v;
            if (!attributeValue(ctx, op.i[0], v))
            {
                r = in(0);
                break;
            }
            if (op.i[1])
                v.w = lum(rgb(v));
            r = f4(mul3(rgb(v), rgb(in(1))) + rgb(in(2)), v.w * op.f[0] + op.f[1]);
            break;
        }
        case OpParticleInfo:
        {
            float4 v;
            const bool has = attributeValue(ctx, op.i[0], v);
            const bool sphere = ctx.geom && ctx.geom->type == GeomType::Spheres;
            float x = 0.0f;
            switch (op.i[1])
            {
            case ParticleIndex:
                x = has ? v.x : (sphere ? float(ctx.prim) : 0.0f);
                break;
            case ParticleRandom:
            {
                // Stays with the particle while others are born and die: from its id, not its place in the list.
                uint32_t h = has ? __float_as_uint(v.x) * 0x9E3779B1u
                                 : (ctx.instance + 1u) * 0x85EBCA6Bu ^ (sphere ? ctx.prim * 0x9E3779B1u : 0u);
                h = sgHash(h ^ 0x2545F491u);
                x = sgRand(h);
                break;
            }
            case ParticleAge:
                x = has ? v.y : 0.0f;
                break;
            case ParticleLifetime:
                x = has && v.z > 0.0f ? v.z : op.f[0];
                break;
            case ParticleAgeNormalized:
            {
                const float life = has && v.z > 0.0f ? v.z : op.f[0];
                x = has && life > 0.0f ? clamp01(v.y / life) : 0.0f;
                break;
            }
            case ParticleSize:
                x = has ? v.w : 0.0f;
                break;
            case ParticleSpeed:
                x = has ? v.w : 0.0f;
                break;
            case ParticleOpacity:
                x = has ? v.w : 1.0f;
                break;
            case ParticleVelocity:
            case ParticlePosition:
                r = has ? f4(rgb(v), op.i[1] == ParticleVelocity ? v.w : 1.0f) : f4(0.0f);
                break;
            case ParticleColor:
                r = has ? v : f4(1.0f);
                break;
            }
            if (op.i[1] != ParticleVelocity && op.i[1] != ParticlePosition && op.i[1] != ParticleColor)
                r = f4(x);
            break;
        }
        case OpJitter:
        {
            // An ID per object (or per particle in a sphere set), mixed with the seed.
            uint32_t id = op.i[0] == 0 ? ctx.instance + 1u : __float_as_uint(params.instanceCrypto[ctx.instance].x);
            if (ctx.geom && ctx.geom->type == GeomType::Spheres)
                id = sgHash(id ^ (ctx.prim * 0x9E3779B1u));
            else if (ctx.geom && ctx.geom->type == GeomType::Curves) // per strand
                id = sgHash(id ^ (__float_as_uint(ctx.geom->curveSegs[ctx.prim].x) * 0x9E3779B1u));
            uint32_t s = sgHash(id ^ uint32_t(op.i[1]) * 0x85EBCA6Bu);
            const float rh = sgRand(s), rs = sgRand(s), rv = sgRand(s), rf = sgRand(s);
            float3 hsv = rgbToHsv(max3(rgb(in(0)), f3(0.0f)));
            hsv.x += lerpf(op.f[0], op.f[1], rh);
            hsv.y = fminf(hsv.y * lerpf(op.f[2], op.f[3], rs), 1.0f);
            hsv.z *= lerpf(op.f[4], op.f[5], rv);
            r = f4(hsvToRgb(hsv), lerpf(op.f[6], op.f[7], rf));
            break;
        }
        case OpCurvature:
        {
            // Probe points around the surface a radius out along the normal; rays back down
            // find whether the surface bends away (convex) or rises (concave).
            const uint32_t rays = st.canTrace ? (ctx.bounce == 0 ? uint32_t(max(1, (op.i[1] + 7) / 8)) : 1u) : 0u;
            const float radius = fmaxf(op.f[0], 1e-4f);
            if (st.ray > 0)
                st.accum += st.answer < 0.0f ? -1.0f : fminf(fmaxf((radius - st.answer) / radius, -1.0f), 1.0f);
            if (st.ray < rays)
            {
                float3 t, b;
                basis(ctx.N, t, b);
                uint32_t s = sgHash(ctx.seed ^ (k * 7919u) ^ (st.ray * 104729u) ^ 0x51ed270bu);
                const float rr = radius * sqrtf(sgRand(s)), phi = 2.0f * kPi * sgRand(s);
                st.origin = ctx.P + (t * cosf(phi) + b * sinf(phi)) * rr + ctx.N * radius;
                st.dir = -ctx.N;
                st.tMax = 2.0f * radius;
                ++st.ray;
                st.needTrace = kTraceDistance;
                st.pc = k;
                return;
            }
            float c = 0.0f;
            if (rays)
            {
                const float h = st.accum / float(rays); // surface height around, -1..1 of the radius
                c = (op.i[0] == 1 || op.i[0] == 3) ? fmaxf(h, 0.0f) : fmaxf(-h, 0.0f);
            }
            st.ray = 0;
            st.accum = 0.0f;
            float v = (c - op.f[1]) / ((op.f[2] - op.f[1]) != 0.0f ? (op.f[2] - op.f[1]) : 1.0f);
            v = (v - op.f[4]) * op.f[3] + op.f[4];
            v = biasCurve(fminf(fmaxf(v, 0.0f), 1.0f), op.f[5]);
            // Gain: Perlin's gain curve (0.5 = none).
            {
                const float g = op.f[6];
                v = v < 0.5f ? biasCurve(2.0f * v, 1.0f - g) * 0.5f : 1.0f - biasCurve(2.0f - 2.0f * v, 1.0f - g) * 0.5f;
            }
            v = lerpf(op.f[7], op.f[8], v);
            if (op.f[9] != 0.0f)
                v = fminf(fmaxf(v, op.f[10]), op.f[11]);
            r = f4(v);
            break;
        }
        case OpRoundCorners:
        {
            // Redshift's way (measured 2026-12-16, scratchpad rcal/: slabs 0.35 mm .. 2 cm thick, radius 0.5 / 1 cm,
            // a wall on a floor; light kept below Redshift's sample clamp): rays run along the surface a tenth of the
            // radius below it (they leave through outward edges) and above it (they meet inward corners, where
            // objects join). A surface found whose normal differs is the other side of an edge: the normal turns
            // towards it by half the angle between them x (1 - s)^1.92, s = distance to that surface's plane /
            // radius (at the edge: halfway, as a bevel). The same whatever the thickness; walls thinner than the
            // probe depth aren't found (Redshift too). f5: Min Edge Angle (BrianVision's own).
            const uint32_t rays = st.canTrace ? (ctx.bounce == 0 ? uint32_t(max(2, op.i[0])) : 2u) : 0u;
            const float radius = fmaxf(op.f[0], 1e-4f);
            const float depth = 0.095f * radius;
            float3 t, b;
            basis(ctx.N, t, b);
            // Sum of the turned normals' change (xyz) and the edges found (w), in this op's own output register.
            if (st.ray == 0)
                reg[op.out] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (st.ray > 0 && st.answer > 0.0f)
            {
                const uint32_t hitInstance = __float_as_uint(st.tMax);
                const bool below = ((st.ray - 1) & 1u) == 0; // (the ray just traced: even = from below)
                bool counts = op.i[1] == 0 || hitInstance == ctx.instance;
                float3 n2 = st.dir;
                if (op.i[1] == 2)
                {
                    // Clip Geo (mesh cut): only the other side of the cut (cut face vs original surface) is an edge.
                    const float h = float(hitInstance);
                    counts = h >= op.f[2] && h < op.f[4] && ((h >= op.f[3]) != (float(ctx.instance) >= op.f[3]));
                    if (!ctx.front)
                        n2 = n2 * -1.0f;
                }
                else if (op.i[1] == 3 && params.clipInfo)
                {
                    // Render-time Clip Geo: only the partner across the cut (a cutter that caps this receiver / a
                    // receiver this cutter caps). A cutter's surface is a cut face seen from inside it: its normal
                    // turns round (it faces out of the receiver's material, as the receiver's own surface does).
                    const uint4 self = params.clipInfo[ctx.instance], other = params.clipInfo[hitInstance];
                    counts = (self.x & other.z) || (self.z & other.x);
                    if (other.w)
                        n2 = n2 * -1.0f;
                }
                else if (!ctx.front)
                    n2 = n2 * -1.0f; // the side the camera ray came from, as ctx.N
                const float c = dot(n2, ctx.N);
                const float3 way = st.origin - ctx.P;
                const float ahead = dot(way, n2);
                // From below: an edge is left through (its plane lies ahead along its normal); from above: a corner's
                // other face is met from its front.
                const bool sideOk = below ? ahead > 0.0f : ahead < 0.0f;
                const float s = fabsf(ahead) / radius;
                // Min Edge Angle (f5, degrees; 0 = every edge, as Redshift): gentler bends aren't edges (5 degree ramp).
                const float bend = acosf(fmaxf(-1.0f, fminf(1.0f, c)));
                const float keep = op.f[5] > 0.0f ? fminf(fmaxf((bend * (180.0f / kPi) - op.f[5]) * 0.1f + 0.5f, 0.0f), 1.0f) : 1.0f;
                if (counts && sideOk && c < 0.95f && c > -0.5f && s < 1.0f && keep > 0.0f)
                {
                    const float3 u = normalize(n2 - ctx.N * c);
                    const float turn = 0.5f * bend * __powf(1.0f - s, 1.92f) * keep;
                    const float3 d = ctx.N * (cosf(turn) - 1.0f) + u * sinf(turn);
                    reg[op.out] = make_float4(reg[op.out].x + d.x, reg[op.out].y + d.y, reg[op.out].z + d.z,
                                              reg[op.out].w + 1.0f);
                }
            }
            if (st.ray < rays)
            {
                uint32_t s = sgHash(ctx.seed ^ (k * 7919u) ^ (st.ray * 104729u) ^ 0x2b1d34e5u);
                const float phi = 2.0f * kPi * sgRand(s);
                const bool below = (st.ray & 1u) == 0;
                st.origin = ctx.P + ctx.N * (below ? -depth : depth);
                st.dir = t * cosf(phi) + b * sinf(phi);
                st.tMax = radius;
                ++st.ray;
                st.needTrace = kTraceSurface;
                st.pc = k;
                return;
            }
            float3 nr = ctx.N;
            if (reg[op.out].w > 0.0f)
                nr = normalize(ctx.N + rgb(reg[op.out]) * (1.0f / reg[op.out].w));
            st.ray = 0;
            r = make_float4(0.5f + 0.5f * nr.x, 0.5f + 0.5f * nr.y, 0.5f + 0.5f * nr.z, 1.0f);
            break;
        }
        case OpNormalTilt:
        {
            // The map's tilt (x / z, y / z of its normal) along the surface's u and v directions, around the given
            // normal (as detailNormal applies a normal map around the shading normal).
            float3 n = rgb(in(0)) * 2.0f - f3(1.0f);
            n = dot(n, n) > 1e-12f ? normalize(n) : ctx.N;
            float3 m = rgb(in(1)) * 2.0f - f3(1.0f);
            if (op.i[0])
                m.y = -m.y;
            float3 tu = ctx.dpdu - n * dot(n, ctx.dpdu);
            if (dot(tu, tu) > 1e-20f && m.z > 1e-4f)
            {
                tu = normalize(tu);
                float3 tv = cross(n, tu);
                if (dot(tv, ctx.dpdv) < 0.0f)
                    tv = tv * -1.0f;
                n = normalize(n + (tu * (m.x / m.z) + tv * (m.y / m.z)) * op.f[0]);
            }
            r = make_float4(0.5f + 0.5f * n.x, 0.5f + 0.5f * n.y, 0.5f + 0.5f * n.z, 1.0f);
            break;
        }
        case OpFlakes:
        {
            const float3 src = op.i[2] == 2 ? f3(ctx.uv.x, ctx.uv.y, 0.0f) : op.i[2] == 0 ? ctx.P : ctx.Po;
            const float3 q = src * (1.0f / fmaxf(op.f[0], 1e-6f));
            const float3 cell = f3(floorf(q.x), floorf(q.y), floorf(q.z));
            const uint32_t h = hash3i(int(cell.x), int(cell.y), int(cell.z), uint32_t(op.i[0]) * 2654435761u);
            float on = (h >> 8) * (1.0f / 16777216.0f) < op.f[1] ? 1.0f : 0.0f;
            const uint32_t h2 = sgHash(h);
            if (op.i[1] == 1)
            {
                // Normal map: a flake covers a ball of flake size around the cell's middle; tilted at random.
                const float3 d = q - cell - f3(0.5f);
                if (dot(d, d) > 0.25f * op.f[3] * op.f[3])
                    on = 0.0f;
                const uint32_t h3 = sgHash(h2);
                const float tx = ((h2 >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f) * op.f[2];
                const float ty = ((h3 >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f) * op.f[2];
                const float3 n = on > 0.0f ? normalize(f3(tx, ty, 1.0f)) : f3(0.0f, 0.0f, 1.0f);
                r = f4(n * 0.5f + f3(0.5f), on);
                break;
            }
            r = f4(f3(on), (h2 >> 8) * (1.0f / 16777216.0f));
            break;
        }
        case OpFauxVolume:
        {
            // The way in: straight on from the camera, or (Blur Inside, f5) tipped at random within a cone, the same
            // tip for every ray of this sample: averaged over a pixel's samples, holes and objects inside go soft.
            float3 dir = ctx.V * -1.0f;
            if (op.f[5] > 0.0f)
            {
                uint32_t s = sgHash(ctx.seed ^ (k * 6271u) ^ 0x5bd1e995u);
                const float z = 2.0f * sgRand(s) - 1.0f, phi = 2.0f * kPi * sgRand(s), rxy = sqrtf(fmaxf(1.0f - z * z, 0.0f));
                dir = normalize(dir + f3(rxy * cosf(phi), rxy * sinf(phi), z) * (op.f[5] * sqrtf(sgRand(s))));
                const float dn = dot(dir, ctx.N);
                if (dn > -0.05f)
                    dir = normalize(dir - ctx.N * (dn + 0.05f) * 2.0f); // keep it going into the object
            }
            // f6 = 1 (Solid): hollows inside count as filled: the length runs to the LAST way out found along the
            // ray (within Max Distance), kept in this op's own output register while the rays are traced.
            const bool solid = op.f[6] > 0.5f;
            float value = 0.0f;
            if (st.canTrace && ctx.front)
            {
                const float maxD = fmaxf(op.f[3], 1e-3f);
                bool again = st.ray == 0, found = false;
                float length = 0.0f;
                if (st.ray == 0)
                    reg[op.out].x = 0.0f;
                if (st.ray > 0 && st.answer >= 0.0f)
                {
                    // Another object inside (when asked), or a surface facing us (a fold of the same object): go on.
                    const bool other = op.i[0] != 0 && __float_as_uint(st.tMax) != ctx.instance;
                    const bool entering = dot(st.dir, dir) < 0.0f;
                    if (solid)
                    {
                        if (!other && !entering)
                            reg[op.out].x = st.accum + st.answer; // a way out: the last one so far
                        st.accum += st.answer + 1e-3f;
                        again = st.accum < maxD && st.ray < 16;
                        if (!again)
                        {
                            length = reg[op.out].x;
                            found = length > 0.0f;
                        }
                    }
                    else if ((other || entering) && st.ray < 6)
                    {
                        st.accum += st.answer + 1e-3f;
                        again = st.accum < maxD;
                    }
                    else
                    {
                        found = true;
                        length = st.accum + st.answer;
                    }
                }
                else if (st.ray > 0 && solid)
                {
                    // Nothing further along: the last way out found is the far side.
                    length = reg[op.out].x;
                    found = length > 0.0f;
                }
                if (again)
                {
                    st.origin = ctx.P + dir * (1e-3f + st.accum);
                    st.dir = dir;
                    st.tMax = maxD - st.accum;
                    ++st.ray;
                    st.needTrace = kTraceSurface;
                    st.pc = k;
                    return;
                }
                if (found)
                {
                    float density = op.f[0] * in(1).x;
                    if (op.f[2] > 0.0f && op.f[1] > 0.0f)
                    {
                        // One random point on the way through, in object space (the pattern moves with the object):
                        // the ray's direction rebuilt from the surface's own directions there.
                        uint32_t s = sgHash(ctx.seed ^ (k * 7919u) ^ 0x7f4a7c15u);
                        const float u = sgRand(s);
                        const float3 a = ctx.dpdu, b = ctx.dpdv, c = ctx.N;
                        const float det = dot(a, cross(b, c));
                        float3 po = ctx.Po;
                        if (fabsf(det) > 1e-20f)
                        {
                            const float ca = dot(dir, cross(b, c)) / det, cb = dot(dir, cross(c, a)) / det, cc = dot(dir, cross(a, b)) / det;
                            const float scale = sqrtf(dot(ctx.dpduObj, ctx.dpduObj) / fmaxf(dot(a, a), 1e-20f));
                            po = po + (ctx.dpduObj * ca + ctx.dpdvObj * cb + ctx.No * (cc * scale)) * (u * length);
                        }
                        const float n = noiseValue(NoiseFractal, po * (1.0f / op.f[1]), max(1, op.i[1]), 0.5f, 2.0f, uint32_t(op.i[3]));
                        density *= lerpf(1.0f, 2.0f * n, fminf(op.f[2], 1.0f));
                    }
                    const float tau = fmaxf(density, 0.0f) * length;
                    value = op.i[2] == 1 ? __expf(-tau) : 1.0f - __expf(-tau);
                }
            }
            st.ray = 0;
            st.accum = 0.0f;
            const float3 colour = rgb(in(0));
            r = make_float4(colour.x * value * op.f[4], colour.y * value * op.f[4], colour.z * value * op.f[4], value);
            break;
        }
        case OpSetUv:
        {
            if (op.i[0] == 0)
            {
                ctx.uv = st.uv0;
                r = f4(0.0f);
                break;
            }
            if (op.i[0] == 4)
            {
                // Matcap: the surface direction as the camera sees it (x right, y up).
                float3 n = ctx.N;
                if (op.i[1] != 0)
                {
                    const GpuCamera& cam = params.camera;
                    const float3 rgt = normalize(cam.right), up = normalize(cam.up);
                    n = f3(dot(ctx.N, rgt), dot(ctx.N, up), 0.0f);
                }
                float u = n.x * op.f[0], v = n.y * op.f[1];
                if (op.f[6] != 0.0f)
                {
                    const float c = cospif(2.0f * op.f[6]), s = sinpif(2.0f * op.f[6]);
                    const float ru = c * u - s * v, rv = s * u + c * v;
                    u = ru;
                    v = rv;
                }
                ctx.uv = make_float2(0.5f + 0.5f * u, 0.5f + 0.5f * v);
                r = f4(0.0f);
                break;
            }
            if (op.i[0] == 5)
            {
                // UV Projection: the point moved into the projection's frame (offset, turn, scale), then by kind.
                float3 p;
                if (op.i[3] > 0)
                    p = 0.5f * placementPoint(op.i[3], ctx.P); // placement box -1..1 -> the unit projection
                else
                {
                    p = (op.i[1] == 1 ? ctx.Po : ctx.P) - f3(op.f[3], op.f[4], op.f[5]);
                    p = rotateXYZ(p, -op.f[6], -op.f[7], -op.f[8]);
                    p = mul3(p, f3(op.f[0], op.f[1], op.f[2]));
                }
                float2 uv;
                const int kind = op.i[2];
                if (kind == 2 || kind == 3 || kind == 4)
                {
                    const float u = 0.5f + atan2f(p.x, p.z) / (2.0f * fmaxf(op.f[9], 1e-3f));
                    if (kind == 2)
                    {
                        const float lat = asinf(fminf(fmaxf(p.y / fmaxf(length(p), 1e-12f), -1.0f), 1.0f));
                        uv = make_float2(u, 0.5f + lat / (2.0f * fmaxf(op.f[10], 1e-3f)));
                    }
                    else if (kind == 3)
                        uv = make_float2(u, p.y + 0.5f);
                    else
                    {
                        // Ball: the whole image wrapped round from the front (+z) to a point at the back.
                        const float3 d = normalize(p);
                        const float a = acosf(fminf(fmaxf(d.z, -1.0f), 1.0f)) / kPi; // 0 front .. 1 back
                        const float l = sqrtf(d.x * d.x + d.y * d.y);
                        uv = l > 1e-9f ? make_float2(0.5f + 0.5f * a * d.x / l, 0.5f + 0.5f * a * d.y / l) : make_float2(0.5f, 0.5f);
                    }
                }
                else if (kind == 5)
                {
                    // Cubic: planar along the axis the surface faces most.
                    const float3 n = op.i[1] == 1 ? ctx.No : ctx.N;
                    const float ax = fabsf(n.x), ay = fabsf(n.y), az = fabsf(n.z);
                    uv = ax >= ay && ax >= az ? make_float2(p.z, p.y) : ay >= az ? make_float2(p.x, p.z) : make_float2(p.x, p.y);
                    uv = make_float2(uv.x + 0.5f, uv.y + 0.5f);
                }
                else
                    uv = make_float2(p.x + 0.5f, p.y + 0.5f); // planar, along z
                uv = make_float2(uv.x * op.f[11] + op.f[13], uv.y * op.f[12] + op.f[14]);
                if (op.f[15] != 0.0f)
                {
                    const float c = cospif(2.0f * op.f[15]), s = sinpif(2.0f * op.f[15]);
                    const float du = uv.x - 0.5f, dv = uv.y - 0.5f;
                    uv = make_float2(0.5f + c * du - s * dv, 0.5f + s * du + c * dv);
                }
                ctx.uv = uv;
                r = f4(0.0f);
                break;
            }
            float3 p;
            if (op.i[3] > 0)
                p = 0.5f * placementPoint(op.i[3], ctx.P) + f3(0.5f); // the placement box holds one image
            else
            {
                p = op.i[1] == 1 ? ctx.Po : ctx.P;
                p = rotateXYZ(p, op.f[6], op.f[7], op.f[8]);
                p = mul3(p, f3(op.f[0], op.f[1], op.f[2])) + f3(op.f[3], op.f[4], op.f[5]);
            }
            ctx.uv = op.i[0] == 1 ? make_float2(p.z, p.y) : (op.i[0] == 2 ? make_float2(p.x, p.z) : make_float2(p.x, p.y));
            r = f4(0.0f);
            break;
        }
        case OpTriPlanar:
        {
            float3 n = op.i[1] == 1 ? ctx.No : (ctx.front ? ctx.N : -ctx.N);
            if (op.i[3] > 0)
            {
                // Placement box: the axes are the box's.
                const float* m = params.shaderTable + (op.i[3] - 1);
                const float3 wn = ctx.front ? ctx.N : -ctx.N;
                n = normalize(f3(m[0] * wn.x + m[1] * wn.y + m[2] * wn.z, m[4] * wn.x + m[5] * wn.y + m[6] * wn.z,
                                 m[8] * wn.x + m[9] * wn.y + m[10] * wn.z));
            }
            const float sharp = fmaxf(1.0f, fmaxf(op.f[1], 1.0f) / fmaxf(op.f[0], 1e-3f));
            const float wx = powf(fabsf(n.x), sharp), wy = powf(fabsf(n.y), sharp), wz = powf(fabsf(n.z), sharp);
            const float inv = 1.0f / fmaxf(wx + wy + wz, 1e-8f);
            r = (in(0) * wx + in(1) * wy + in(2) * wz) * inv;
            break;
        }
        case OpMatCap:
            r = in(0);
            break;
        case OpUvProjection:
            r = f4(rgb(in(0)), in(1).x);
            break;
        case OpCameraMap:
        {
            // Where the hit is on the render camera's image (0..1, v up).
            const GpuCamera& cam = params.camera;
            const float3 d = ctx.P - cam.position;
            const float fl = length(cam.forward);
            const float z = dot(d, cam.forward) / fl;
            const float rl = length(cam.right), ul = length(cam.up);
            const float sx = z > 1e-6f ? dot(d, cam.right) / rl * (fl / z) / rl : 2.0f;
            const float sy = z > 1e-6f ? dot(d, cam.up) / ul * (fl / z) / ul : 2.0f;
            if (fabsf(sx) > 1.0f || fabsf(sy) > 1.0f || op.i[0] < 0)
            {
                r = in(0);
                break;
            }
            r = fetchTexture(op.i[0], make_float2(0.5f * sx + 0.5f, 0.5f * sy + 0.5f));
            break;
        }
        case OpRaySwitch:
            if (ctx.bounce == 0)
                r = (op.f[0] != 0.0f && !ctx.front) ? in(1) : in(0);
            else if (ctx.lobe == 1 && op.f[1] != 0.0f)
                r = in(2);
            else if (ctx.lobe == 2 && op.f[2] != 0.0f)
                r = in(3);
            else if (ctx.lobe == 0 && op.f[3] != 0.0f)
                r = in(4);
            else
                r = in(0);
            break;
        default:
            break;
        }
        reg[op.out] = r;
        st.result = r;
    }
    st.pc = st.length;
}

namespace bv
{

// Runs a material input's graph. kTrace: the caller may trace rays for it (false in any-hit).
template <bool kTrace> __device__ __forceinline__ float4 runGraph(const GpuTexRef& r, const ShadeCtx& ctx,
                                                                  uint32_t aoAssume = 0, AoProbe* probe = nullptr)
{
    GraphState st;
    st.aoAssume = aoAssume;
    st.probeSet = probe ? probe->set : 0u;
    if (probe && probe->set)
    {
        st.probeOrigin = probe->origin;
        st.probeDir = probe->dir;
        st.probeTMax = probe->tMax;
    }
    st.ctx = ctx;
    st.uv0 = ctx.uv;
    st.result = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    st.start = r.program;
    st.length = r.programLength;
    st.pc = 0;
    st.canTrace = kTrace ? 1u : 0u;
    st.ray = 0;
    st.accum = 0.0f;
    st.answer = -1.0f;
#pragma unroll 1
    for (int guard = 0; guard < 1024; ++guard)
    {
        optixDirectCall<void, GraphState*>(0, &st);
        if (!kTrace || !st.needTrace)
            break;
        if constexpr (kTrace)
        {
            // (Only closest-hit programs trace from graphs: the ray time is the hit ray's.)
            const float time = optixGetRayTime();
            if (st.needTrace == kTraceBlocked)
                st.answer = traceBlocked(st.origin, st.dir, st.tMax, time) ? 1.0f : -1.0f;
            else
            {
                float3 p = st.origin, n = st.dir;
                uint32_t instance = 0;
                st.answer = traceSurface(st.origin, st.dir, st.tMax, time, p, n, instance);
                st.origin = p;
                st.dir = n;
                st.tMax = __uint_as_float(instance);
            }
        }
    }
    if (probe && st.probeSet && !probe->set)
    {
        probe->set = 1;
        probe->origin = st.probeOrigin;
        probe->dir = st.probeDir;
        probe->tMax = st.probeTMax;
    }
    return st.result;
}

__device__ __forceinline__ float channelOf(float4 v, uint32_t channel)
{
    switch (channel)
    {
    case TexR: return v.x;
    case TexG: return v.y;
    case TexB: return v.z;
    case TexA: return v.w;
    default: return lum(rgb(v));
    }
}

template <bool kTrace = true> __device__ __forceinline__ float3 inputColor(const GpuTexRef& r, const ShadeCtx& ctx, float3 value)
{
    if (r.program >= 0)
        return rgb(runGraph<kTrace>(r, ctx));
    return texColor(r, ctx.uv, value, ctx.uvFootprint);
}

template <bool kTrace = true> __device__ __forceinline__ float inputValue(const GpuTexRef& r, const ShadeCtx& ctx, float value)
{
    if (r.program >= 0)
        return channelOf(runGraph<kTrace>(r, ctx), r.channel);
    return texValue(r, ctx.uv, value, ctx.uvFootprint);
}

} // namespace bv
