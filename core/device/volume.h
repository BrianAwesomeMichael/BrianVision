// Volumes on the GPU (OpenVDB grids as bricks, see GpuVolumeGrid in launch_params.h). Included by
// pathtracer.cu after lights.h; used only by the "full" path tracers (kHair).
//
// Rendering: unbiased tracking against a majorant per 8^3 cell (empty cells are skipped in one step).
//   Free-flight sampling (delta tracking, coloured media as pbrt-v4: event chances from the channels' average,
//   throughput reweighted per channel); emission counted at every tentative collision (rate x Le / majorant,
//   exact on average, smooth); shadow rays by ratio tracking (transmittance x (1 - extinction / majorant) at each
//   tentative collision, Russian roulette when small).
#pragma once

#include "blackbody.h"

namespace volume
{

__device__ __forceinline__ float3 xformPoint(const float* m, float3 p)
{
    return f3(m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3], m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
              m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]);
}
__device__ __forceinline__ float3 xformDir(const float* m, float3 d)
{
    return f3(m[0] * d.x + m[1] * d.y + m[2] * d.z, m[4] * d.x + m[5] * d.y + m[6] * d.z, m[8] * d.x + m[9] * d.y + m[10] * d.z);
}

// Cell number (or -1 outside the grid) of index-space cell c.
__device__ __forceinline__ int32_t cellIndex(const GpuVolumeGrid& g, int cx, int cy, int cz)
{
    cx -= g.cellLo[0];
    cy -= g.cellLo[1];
    cz -= g.cellLo[2];
    if (cx < 0 || cy < 0 || cz < 0 || cx >= g.cellCount[0] || cy >= g.cellCount[1] || cz >= g.cellCount[2])
        return -1;
    return (cz * g.cellCount[1] + cy) * g.cellCount[0] + cx;
}

// The grid's (trilinear) value at index-space point p.
__device__ __forceinline__ float sample(const GpuVolumeGrid& g, float3 p)
{
    const int cx = int(floorf(p.x * 0.125f)), cy = int(floorf(p.y * 0.125f)), cz = int(floorf(p.z * 0.125f));
    const int32_t ci = cellIndex(g, cx, cy, cz);
    if (ci < 0)
        return 0.0f;
    const int32_t b = g.cells[ci];
    if (b == kVolumeCellEmpty)
        return 0.0f;
    if (b == kVolumeCellConstant)
        return g.cellMax[ci];
    const uint32_t ax = g.atlasBricks[0], ay = g.atlasBricks[1];
    const uint32_t bx = uint32_t(b) % ax, by = (uint32_t(b) / ax) % ay, bz = uint32_t(b) / (ax * ay);
    const float lx = p.x - float(cx * 8), ly = p.y - float(cy * 8), lz = p.z - float(cz * 8);
    return tex3D<float>(cudaTextureObject_t(g.atlas), float(bx * 9) + lx + 0.5f, float(by * 9) + ly + 0.5f,
                        float(bz * 9) + lz + 0.5f);
}

// Ray against the volume's world box: [t0, t1] within [tMin, tMax]; false if it misses.
__device__ __forceinline__ bool clipBox(float3 lo, float3 hi, float3 o, float3 d, float tMin, float tMax, float& t0, float& t1)
{
    t0 = tMin;
    t1 = tMax;
    const float os[3] = {o.x, o.y, o.z}, ds[3] = {d.x, d.y, d.z}, los[3] = {lo.x, lo.y, lo.z}, his[3] = {hi.x, hi.y, hi.z};
    for (int a = 0; a < 3; ++a)
    {
        if (fabsf(ds[a]) < 1e-20f)
        {
            if (os[a] < los[a] || os[a] > his[a])
                return false;
            continue;
        }
        const float inv = 1.0f / ds[a];
        float ta = (los[a] - os[a]) * inv, tb = (his[a] - os[a]) * inv;
        if (ta > tb)
        {
            const float s = ta;
            ta = tb;
            tb = s;
        }
        t0 = fmaxf(t0, ta);
        t1 = fminf(t1, tb);
        if (t0 > t1)
            return false;
    }
    return true;
}

__device__ __forceinline__ float remapped(const GpuVolume& v, float raw) { return fmaxf(raw * v.densityScale + v.densityOffset, 0.0f); }

// Walks the density grid's cells along a ray (index space: oi + di t; t is the world ray's parameter) from t0
// to t1, calling visit(tStart, tEnd, majorant) for each cell with something in it. visit returns false to stop.
template <typename Visit>
__device__ __forceinline__ void walkCells(const GpuVolume& v, float3 oi, float3 di, float t0, float t1, Visit visit, float majScale = 1.0f)
{
    const GpuVolumeGrid& g = v.density;
    // Cells walked: the grid's own, or (motion blur) the bigger box of widened majorants.
    const bool blur = v.blurMax != nullptr;
    const int32_t* cLo = blur ? v.blurLo : g.cellLo;
    const int32_t* cCount = blur ? v.blurCount : g.cellCount;
    // (The cells' own box in index space: the world box can be larger when the grid is turned.)
    {
        const float3 lo = f3(float(cLo[0] * 8), float(cLo[1] * 8), float(cLo[2] * 8));
        const float3 hi = f3(float((cLo[0] + cCount[0]) * 8), float((cLo[1] + cCount[1]) * 8), float((cLo[2] + cCount[2]) * 8));
        if (!clipBox(lo, hi, oi, di, t0, t1, t0, t1))
            return;
    }
    const float3 p = oi + di * t0;
    int c[3] = {int(floorf(p.x * 0.125f)), int(floorf(p.y * 0.125f)), int(floorf(p.z * 0.125f))};
    const float os[3] = {oi.x, oi.y, oi.z}, ds[3] = {di.x, di.y, di.z};
    int step[3];
    float tNext[3], tDelta[3];
    for (int a = 0; a < 3; ++a)
    {
        c[a] = min(max(c[a], cLo[a]), cLo[a] + cCount[a] - 1);
        if (fabsf(ds[a]) < 1e-20f)
        {
            step[a] = 0;
            tNext[a] = 1e30f;
            tDelta[a] = 1e30f;
            continue;
        }
        step[a] = ds[a] > 0.0f ? 1 : -1;
        const float edge = float((c[a] + (ds[a] > 0.0f ? 1 : 0)) * 8);
        tNext[a] = (edge - os[a]) / ds[a];
        tDelta[a] = 8.0f / fabsf(ds[a]);
    }
    float t = t0;
    for (int guard = 0; guard < 4096 && t < t1; ++guard)
    {
        const int a = tNext[0] < tNext[1] ? (tNext[0] < tNext[2] ? 0 : 2) : (tNext[1] < tNext[2] ? 1 : 2);
        const float tEnd = fminf(tNext[a], t1);
        float maj = 0.0f;
        if (blur)
        {
            const int bx = c[0] - cLo[0], by = c[1] - cLo[1], bz = c[2] - cLo[2];
            if (bx < 0 || by < 0 || bz < 0 || bx >= cCount[0] || by >= cCount[1] || bz >= cCount[2])
                break;
            const float m = v.blurMax[(bz * cCount[1] + by) * cCount[0] + bx];
            maj = fmaxf(remapped(v, m), remapped(v, 0.0f)) * v.extinctionMax;
        }
        else
        {
            const int32_t ci = cellIndex(g, c[0], c[1], c[2]);
            if (ci < 0)
                break;
            if (g.cells[ci] != kVolumeCellEmpty)
                maj = fmaxf(remapped(v, g.cellMax[ci]), remapped(v, g.cellMin[ci])) * v.extinctionMax;
            else
                maj = remapped(v, 0.0f) * v.extinctionMax;
        }
        maj *= majScale;
        if (maj > 0.0f && tEnd > t && !visit(t, tEnd, maj))
            return;
        t = tEnd;
        c[a] += step[a];
        tNext[a] += tDelta[a];
    }
}

// A colour grid's value at world point x (white without one); clamp: to 0..1.
__device__ __forceinline__ float3 colourAt(const GpuVolumeGrid* c, float3 x, bool clamp)
{
    if (!c[0].atlas)
        return f3(1.0f);
    float3 v = f3(sample(c[0], xformPoint(c[0].worldToIndex, x)), sample(c[1], xformPoint(c[1].worldToIndex, x)),
                  sample(c[2], xformPoint(c[2].worldToIndex, x)));
    if (clamp)
        v = f3(fminf(fmaxf(v.x, 0.0f), 1.0f), fminf(fmaxf(v.y, 0.0f), 1.0f), fminf(fmaxf(v.z, 0.0f), 1.0f));
    return v;
}

// Emitted radiance per cm at world point x.
__device__ __forceinline__ float3 emissionAt(const GpuVolume& v, float3 x)
{
    if (v.emissionMode == 0 || !v.emission.atlas)
        return f3(0.0f);
    const float e = fmaxf(sample(v.emission, xformPoint(v.emission.worldToIndex, x)) * v.emissionScale + v.emissionOffset, 0.0f);
    if (e <= 0.0f)
        return f3(0.0f);
    if (v.emissionMode == 1)
    {
        float3 c = f3(e);
        if (v.emissionRamp)
        {
            // (the ramp: linear between its evenly spaced steps)
            const float f = fminf(e, 1.0f) * float(v.emissionRampSize - 1);
            const uint32_t i = min(uint32_t(f), v.emissionRampSize - 2);
            const float w = f - float(i);
            c = v.emissionRamp[i] * (1.0f - w) + v.emissionRamp[i + 1] * w;
        }
        return v.emissionTint * colourAt(v.emitColor, x, false) * c;
    }
    // Blackbody: physically brighter when hotter; value 1 (= Temperature) glows at luminance 1 x intensity.
    float r, g, b, Y;
    blackbodyRgb(e * v.blackbodyKelvin, r, g, b, Y);
    return v.emissionTint * colourAt(v.emitColor, x, false) * f3(r, g, b) * (v.blackbodyIntensity / v.blackbodyNorm);
}

// Motion blur: where the volume's content at world point x, ray time tau, was when the file was written.
__device__ __forceinline__ float3 blurredPoint(const GpuVolume& v, float3 x, float tau)
{
    const float dt = v.shutterOpen + tau * v.shutterSpan;
    const float3 u = f3(sample(v.velocity[0], xformPoint(v.velocity[0].worldToIndex, x)),
                        sample(v.velocity[1], xformPoint(v.velocity[1].worldToIndex, x)),
                        sample(v.velocity[2], xformPoint(v.velocity[2].worldToIndex, x)));
    const float* m = v.velocityToWorld;
    return x - f3(m[0] * u.x + m[1] * u.y + m[2] * u.z, m[3] * u.x + m[4] * u.y + m[5] * u.z, m[6] * u.x + m[7] * u.y + m[8] * u.z) * dt;
}

// Density (remapped) and the point glow is read at, for world point x / index point p on the ray, at ray time tau.
__device__ __forceinline__ float densityAt(const GpuVolume& v, float3 x, float3 p, float tau, float3& glowPoint)
{
    if (!v.velocity[0].atlas)
    {
        glowPoint = x;
        return remapped(v, sample(v.density, p));
    }
    glowPoint = blurredPoint(v, x, tau);
    return remapped(v, sample(v.density, xformPoint(v.density.worldToIndex, glowPoint)));
}

// Henyey-Greenstein: density of turning from travel direction to cosTheta with it.
__device__ __forceinline__ float hgPhase(float cosTheta, float g)
{
    const float d = 1.0f + g * g - 2.0f * g * cosTheta;
    return (1.0f - g * g) / (4.0f * kPi * d * sqrtf(fmaxf(d, 1e-12f)));
}

// A new direction around `forward` (the way the light was travelling); pdf = hgPhase.
__device__ __forceinline__ float3 hgSample(float3 forward, float g, float u1, float u2, float& pdf)
{
    float cosT;
    if (fabsf(g) < 1e-3f)
        cosT = 1.0f - 2.0f * u1;
    else
    {
        const float s = (1.0f - g * g) / (1.0f - g + 2.0f * g * u1);
        cosT = (1.0f + g * g - s * s) / (2.0f * g);
    }
    cosT = fminf(fmaxf(cosT, -1.0f), 1.0f);
    const float sinT = sqrtf(fmaxf(0.0f, 1.0f - cosT * cosT));
    const float phi = 2.0f * kPi * u2;
    float3 t, b;
    basis(forward, t, b);
    pdf = hgPhase(cosT, g);
    return normalize(t * (sinT * cosf(phi)) + b * (sinT * sinf(phi)) + forward * cosT);
}

// What happened along a ray segment.
struct Event
{
    int kind;       // 0 nothing (reached the end), 1 scattered, 2 absorbed
    float t;        // where (kind 1)
    uint32_t index; // which volume (kind 1)
};

__device__ __forceinline__ float channel(float3 v, uint32_t c) { return c == 0 ? v.x : c == 1 ? v.y : v.z; }

// Tracks a ray (o, d unit) through every volume it can see, up to tMax. throughput is reweighted, emission found
// on the way is added to Le (already x throughput). Volumes overlapping each other are taken one after another in
// the order the ray enters them (exact for volumes that don't overlap).
// Coloured media: each path picks its events by one colour channel (hero, chosen at random once per path) and the
// three choices are blended by multiple importance sampling (as pbrt-v4 / Cycles): heroR holds each channel's
// chance of this path relative to the hero's (kept summing to 3), throughput already carries the MIS weight.
// (Picking by the channels' average instead gave a channel far from it wild weights: tinted white furnace 0.915.)
__device__ inline Event track(float3 o, float3 d, float tMax, uint32_t visMask, Rng& rng, float3& throughput, float3& Le,
                              uint32_t hero, float3& heroR, bool countGlow = true, float tau = 0.5f)
{
    Event ev{0, tMax, 0};
    // Order of entry (few volumes: simple selection each round).
    uint32_t done = 0;
    for (uint32_t round = 0; round < params.volumeCount && round < 32; ++round)
    {
        float best = 1e30f, b0 = 0.0f, b1 = 0.0f;
        int bi = -1;
        for (uint32_t i = 0; i < params.volumeCount && i < 32; ++i)
        {
            if (done & (1u << i))
                continue;
            const GpuVolume& v = params.volumes[i];
            float t0, t1;
            if (!(v.visibility & visMask) || !clipBox(v.boundsLo, v.boundsHi, o, d, 0.0f, ev.t, t0, t1))
            {
                done |= 1u << i;
                continue;
            }
            if (t0 < best)
            {
                best = t0;
                b0 = t0;
                b1 = t1;
                bi = int(i);
            }
        }
        if (bi < 0)
            break;
        done |= 1u << uint32_t(bi);
        const GpuVolume& v = params.volumes[bi];
        const float3 oi = xformPoint(v.density.worldToIndex, o), di = xformDir(v.density.worldToIndex, d);
        // (countGlow false: glowing volumes are lights then, and this ray's glow comes from light sampling.)
        const bool emits = countGlow && v.emissionMode != 0 && v.emission.atlas;
        bool stop = false;
        walkCells(v, oi, di, b0, fminf(b1, ev.t), [&](float ta, float tb, float maj) {
            float t = ta;
            for (int guard = 0; guard < 256; ++guard)
            {
                t += -logf(fmaxf(1.0f - rng.next(), 1e-12f)) / maj;
                if (t >= tb)
                    return true; // on to the next cell
                float3 x = o + d * t;
                const float dens = densityAt(v, x, oi + di * t, tau, x);
                const float3 sS = v.scatter * colourAt(v.scatterColor, x, true) * dens;
                const float3 sA = v.absorb * colourAt(v.absorbColor, x, true) * dens;
                if (emits)
                    Le += throughput * emissionAt(v, x) * (1.0f / maj);
                const float3 sN = f3(fmaxf(maj - sS.x - sA.x, 0.0f), fmaxf(maj - sS.y - sA.y, 0.0f), fmaxf(maj - sS.z - sA.z, 0.0f));
                // The hero channel's chances: absorb, scatter, or a null collision (go on).
                const float cA = channel(sA, hero), cS = channel(sS, hero), cN = channel(sN, hero);
                const float u = rng.next() * (cA + cS + cN);
                if (u < cA)
                {
                    ev.kind = 2;
                    ev.t = t;
                    stop = true;
                    return false;
                }
                const bool scattered = u < cA + cS;
                const float3 w = scattered ? sS * (1.0f / cS) : sN * (1.0f / fmaxf(cN, 1e-30f));
                const float3 rw = heroR * w;
                const float sum = rw.x + rw.y + rw.z;
                if (!(sum > 0.0f))
                {
                    ev.kind = 2; // (no channel can continue)
                    ev.t = t;
                    stop = true;
                    return false;
                }
                throughput *= w * (3.0f / sum);
                heroR = rw * (3.0f / sum);
                if (scattered)
                {
                    ev.kind = 1;
                    ev.t = t;
                    ev.index = uint32_t(bi);
                    stop = true;
                    return false;
                }
            }
            return true;
        });
        if (stop)
            return ev; // (scattered or absorbed: volumes further on don't matter)
    }
    return ev;
}

// How much light gets through the volumes from o along d for distance tMax (shadow rays).
__device__ inline float3 transmittance(float3 o, float3 d, float tMax, uint32_t visMask, Rng& rng, float tau = 0.5f)
{
    float3 T = f3(1.0f);
    for (uint32_t i = 0; i < params.volumeCount && i < 32; ++i)
    {
        const GpuVolume& v = params.volumes[i];
        float t0, t1;
        if (!(v.visibility & visMask) || !clipBox(v.boundsLo, v.boundsHi, o, d, 0.0f, tMax, t0, t1))
            continue;
        const float3 oi = xformPoint(v.density.worldToIndex, o), di = xformDir(v.density.worldToIndex, d);
        bool zero = false;
        walkCells(v, oi, di, t0, t1, [&](float ta, float tb, float maj) {
            float t = ta;
            for (int guard = 0; guard < 256; ++guard)
            {
                t += -logf(fmaxf(1.0f - rng.next(), 1e-12f)) / maj;
                if (t >= tb)
                    return true;
                float3 at;
                const float dens = densityAt(v, o + d * t, oi + di * t, tau, at);
                const float3 sT = (v.scatter * colourAt(v.scatterColor, at, true) + v.absorb * colourAt(v.absorbColor, at, true)) *
                                  (dens * v.shadowDensityScale);
                T *= f3(fmaxf(1.0f - sT.x / maj, 0.0f), fmaxf(1.0f - sT.y / maj, 0.0f), fmaxf(1.0f - sT.z / maj, 0.0f));
                const float m = fmaxf(T.x, fmaxf(T.y, T.z));
                if (m < 0.1f)
                {
                    // Russian roulette: stop most nearly-dark shadow rays, boost the rest.
                    if (rng.next() >= m * 10.0f)
                    {
                        zero = true;
                        return false;
                    }
                    T *= 1.0f / (m * 10.0f);
                }
            }
            return true;
        }, fmaxf(v.shadowDensityScale, 1.0f)); // (a thicker shadow needs a bigger majorant)
        if (zero)
            return f3(0.0f);
    }
    return T;
}

} // namespace volume
