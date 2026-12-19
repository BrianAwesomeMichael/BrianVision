#pragma once

// BrianVision's extra procedural textures (included by shader_graph.h, after its noise helpers):
//   - the user's After Effects Noise Lab noises (effects/NoiseLab/NoiseCore.h), here in 3D,
//   - lookalikes of every Maxon Noise type Redshift offers (Maxon's own code isn't available: each is drawn to
//     look like the type's name and its swatch in Cinema 4D; similar, not identical),
//   - escape-time fractals (Mandelbrot, Julia, Burning Ship, Tricorn, Multibrot),
//   - Michelangelo's procedurals (the user's sculpt and paint app): its shared functions come unchanged from
//     michelangelo_kinds.h; Fibres, Tiles, Scratches and Swirl are written here after its CPU code.
// Every function returns 0..1 unless it says otherwise.

#include "michelangelo_kinds.h"

// --- base noises ------------------------------------------------------------------------------

// 3D simplex noise (Gustavson's), about -1..1.
__device__ float simplex3(float3 p, uint32_t seed)
{
    const float F3 = 1.0f / 3.0f, G3 = 1.0f / 6.0f;
    const float s = (p.x + p.y + p.z) * F3;
    const int i = int(floorf(p.x + s)), j = int(floorf(p.y + s)), k = int(floorf(p.z + s));
    const float t = float(i + j + k) * G3;
    const float x0 = p.x - (float(i) - t), y0 = p.y - (float(j) - t), z0 = p.z - (float(k) - t);
    int i1, j1, k1, i2, j2, k2;
    if (x0 >= y0)
    {
        if (y0 >= z0) { i1 = 1; j1 = 0; k1 = 0; i2 = 1; j2 = 1; k2 = 0; }
        else if (x0 >= z0) { i1 = 1; j1 = 0; k1 = 0; i2 = 1; j2 = 0; k2 = 1; }
        else { i1 = 0; j1 = 0; k1 = 1; i2 = 1; j2 = 0; k2 = 1; }
    }
    else
    {
        if (y0 < z0) { i1 = 0; j1 = 0; k1 = 1; i2 = 0; j2 = 1; k2 = 1; }
        else if (x0 < z0) { i1 = 0; j1 = 1; k1 = 0; i2 = 0; j2 = 1; k2 = 1; }
        else { i1 = 0; j1 = 1; k1 = 0; i2 = 1; j2 = 1; k2 = 0; }
    }
    const float xs[4] = {x0, x0 - float(i1) + G3, x0 - float(i2) + 2.0f * G3, x0 - 1.0f + 3.0f * G3};
    const float ys[4] = {y0, y0 - float(j1) + G3, y0 - float(j2) + 2.0f * G3, y0 - 1.0f + 3.0f * G3};
    const float zs[4] = {z0, z0 - float(k1) + G3, z0 - float(k2) + 2.0f * G3, z0 - 1.0f + 3.0f * G3};
    const int is[4] = {i, i + i1, i + i2, i + 1}, js[4] = {j, j + j1, j + j2, j + 1}, ks[4] = {k, k + k1, k + k2, k + 1};
    float n = 0.0f;
    for (int c = 0; c < 4; ++c)
    {
        float w = 0.6f - xs[c] * xs[c] - ys[c] * ys[c] - zs[c] * zs[c];
        if (w <= 0.0f)
            continue;
        w *= w;
        n += w * w * gradDot(hash3i(is[c], js[c], ks[c], seed), xs[c], ys[c], zs[c]);
    }
    return n * 32.0f;
}

// Value noise, -1..1 (smoothly blended random values per unit cube).
__device__ __forceinline__ float value3(float3 p, uint32_t seed) { return boxNoise(p, seed, false) * 2.0f - 1.0f; }

// Cells (Worley): distances to the nearest and second nearest feature point, the nearest one's hash and position.
// jitter 0 = points on a grid, 1 = anywhere in their cell. metric 1 Euclidean, 2 Manhattan, 3 Chebyshev.
struct CellHit
{
    float f1, f2;
    uint32_t id;
    float3 point;
};
__device__ CellHit cells3(float3 p, uint32_t seed, float jitter, int metric)
{
    const int ix = int(floorf(p.x)), iy = int(floorf(p.y)), iz = int(floorf(p.z));
    CellHit c;
    c.f1 = c.f2 = 1e9f;
    c.id = 0;
    c.point = p;
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
            {
                uint32_t h = hash3i(ix + dx, iy + dy, iz + dz, seed);
                const uint32_t id = h;
                const float3 q = f3(float(ix + dx) + 0.5f + jitter * (sgRand(h) - 0.5f),
                                    float(iy + dy) + 0.5f + jitter * (sgRand(h) - 0.5f),
                                    float(iz + dz) + 0.5f + jitter * (sgRand(h) - 0.5f));
                const float3 d = q - p;
                const float ax = fabsf(d.x), ay = fabsf(d.y), az = fabsf(d.z);
                const float dist = metric == 2 ? (ax + ay + az) * 0.577f
                                 : metric == 3 ? fmaxf(ax, fmaxf(ay, az))
                                               : sqrtf(ax * ax + ay * ay + az * az);
                if (dist < c.f1)
                {
                    c.f2 = c.f1;
                    c.f1 = dist;
                    c.id = id;
                    c.point = q;
                }
                else if (dist < c.f2)
                    c.f2 = dist;
            }
    return c;
}

__device__ __forceinline__ float hashUnit(uint32_t h) { return float(sgHash(h) >> 8) * (1.0f / 16777216.0f); }

// Sum of six sine waves in random directions (interference, water), about -1..1.
__device__ float waves3(float3 p, uint32_t seed)
{
    float n = 0.0f;
    for (int k = 0; k < 6; ++k)
    {
        uint32_t h = sgHash(seed * 7919u + uint32_t(k) * 104729u);
        const float z = sgRand(h) * 2.0f - 1.0f, a = 6.2831853f * sgRand(h), r = sqrtf(fmaxf(1.0f - z * z, 0.0f));
        const float3 dir = f3(r * cosf(a), r * sinf(a), z);
        const float freq = 0.7f + 0.6f * sgRand(h);
        n += sinf(6.2831853f * freq * dot(dir, p) + 6.2831853f * sgRand(h));
    }
    return n * 0.55f;
}

// Sparse convolution noise (Lewis): random-signed soft bumps at random points, about -1..1.
__device__ float sparseConvolution(float3 p, uint32_t seed)
{
    const int ix = int(floorf(p.x)), iy = int(floorf(p.y)), iz = int(floorf(p.z));
    float n = 0.0f;
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
            {
                uint32_t h = hash3i(ix + dx, iy + dy, iz + dz, seed);
                for (int k = 0; k < 2; ++k)
                {
                    const float3 q = f3(float(ix + dx) + sgRand(h), float(iy + dy) + sgRand(h), float(iz + dz) + sgRand(h));
                    const float w = sgRand(h) * 2.0f - 1.0f;
                    const float3 d = q - p;
                    const float r2 = dot(d, d);
                    if (r2 < 1.0f)
                    {
                        const float b = 1.0f - r2;
                        n += w * b * b * b;
                    }
                }
            }
    return n * 0.9f;
}

// --- the user's After Effects Noise Lab, in 3D ---------------------------------------------------

enum : int
{
    LabPerlin = 0, LabSimplex, LabValue, LabBlocky, LabCellF1, LabCellF2, LabCrackle, LabVoronoi, LabWaves
};

// One octave, about -1..1 (Noise Lab's scaling of each base).
__device__ float labBase(int type, float3 p, uint32_t seed, float jitter, int metric)
{
    switch (type)
    {
    case LabSimplex: return simplex3(p, seed);
    case LabValue: return value3(p, seed) * 1.2f;
    case LabBlocky: return hashUnit(hash3i(int(floorf(p.x)), int(floorf(p.y)), int(floorf(p.z)), seed)) * 2.0f - 1.0f;
    case LabCellF1:
    case LabCellF2:
    case LabCrackle:
    case LabVoronoi:
    {
        const CellHit c = cells3(p, seed, jitter, metric);
        if (type == LabCellF1)
            return c.f1 * 2.2f - 1.0f;
        if (type == LabCellF2)
            return c.f2 * 1.8f - 1.6f;
        if (type == LabCrackle)
            return fminf((c.f2 - c.f1) * 4.0f, 2.0f) - 1.0f;
        return hashUnit(c.id ^ 0x5bd1e995u) * 2.0f - 1.0f;
    }
    case LabWaves: return waves3(p, seed);
    default: return perlin(p, seed) * 1.4f;
    }
}

// Noise Lab's fractal modes: 1 basic (one octave), 2 FBM, 3 turbulence, 4 ridged, 5 hybrid. Each octave is turned
// by subTurn (radians, about Z) and shifted so octaves don't line up. About -1..1.
__device__ float labFractal(int type, int fractal, float3 p, float octaves, float lacunarity, float gain, float subTurn,
                            float jitter, int metric, uint32_t seed)
{
    const int n = fractal == 1 ? 1 : max(1, min(12, int(ceilf(octaves - 1e-4f))));
    const float last = fractal == 1 ? 1.0f : octaves - float(n - 1);
    float sum = 0.0f, norm = 0.0f, amp = 1.0f, freq = 1.0f, weight = 1.0f;
    const float cr = cosf(subTurn), sr = sinf(subTurn);
    for (int k = 0; k < n; ++k)
    {
        const float a = amp * (k == n - 1 ? last : 1.0f);
        const float v = labBase(type, p * freq + f3(float(k) * 17.31f, float(k) * 9.73f, float(k) * 5.17f), seed + uint32_t(k) * 1013u,
                                jitter, metric);
        if (fractal == 3)
            sum += a * (fabsf(v) * 2.0f - 1.0f);
        else if (fractal == 4)
        {
            float r = 1.0f - fabsf(v);
            r = r * r * weight;
            weight = fminf(fmaxf(r * 2.0f, 0.0f), 1.0f);
            sum += a * (r * 2.0f - 1.0f);
        }
        else if (fractal == 5)
        {
            const float sig = (v + 0.8f) * 0.6f;
            if (k == 0)
                weight = sig;
            sum += a * (k == 0 ? sig : fminf(weight, 1.0f) * sig);
            if (k > 0)
                weight *= sig * 1.6f;
        }
        else
            sum += a * v;
        norm += a;
        amp *= gain;
        freq *= lacunarity;
        p = f3(p.x * cr - p.y * sr, p.x * sr + p.y * cr, p.z);
    }
    float out = sum / fmaxf(norm, 1e-6f);
    if (fractal == 2)
        out *= 1.0f + 0.5f * float(min(n - 1, 3)) * gain; // averaging octaves flattens the contrast
    else if (fractal == 3)
        out = out * 1.6f + 0.5f;
    else if (fractal == 4)
        out = out * 1.3f + 0.35f;
    else if (fractal == 5)
        out = out * 2.0f - 1.0f;
    return out;
}

// --- escape-time fractals ---------------------------------------------------------------------

enum : int
{
    FracMandelbrot = 0, FracJulia, FracBurningShip, FracTricorn, FracMultibrot
};

// Smooth escape count / iterations (0..1); `inside` for points that never escape. Power: Multibrot's exponent.
__device__ float escapeFractal(int kind, float px, float py, int iterations, float power, float jx, float jy, float inside)
{
    iterations = max(1, min(iterations, 2000));
    const bool julia = kind == FracJulia;
    float zx = julia ? px : 0.0f, zy = julia ? py : 0.0f;
    const float cx = julia ? jx : px, cy = julia ? jy : py;
    const float bail = 256.0f;
    for (int i = 0; i < iterations; ++i)
    {
        float nx, ny;
        if (kind == FracMultibrot)
        {
            const float r = sqrtf(zx * zx + zy * zy), a = atan2f(zy, zx);
            const float rp = powf(fmaxf(r, 1e-20f), power);
            nx = rp * cosf(a * power) + cx;
            ny = rp * sinf(a * power) + cy;
        }
        else
        {
            if (kind == FracBurningShip)
            {
                zx = fabsf(zx);
                zy = fabsf(zy);
            }
            else if (kind == FracTricorn)
                zy = -zy;
            nx = zx * zx - zy * zy + cx;
            ny = 2.0f * zx * zy + cy;
        }
        zx = nx;
        zy = ny;
        const float m2 = zx * zx + zy * zy;
        if (m2 > bail * bail)
        {
            // Smooth count: the fraction of a step the escape came after (no bands between whole counts).
            const float p = kind == FracMultibrot ? fmaxf(power, 1.01f) : 2.0f;
            const float smooth = float(i + 1) - log2f(logf(m2) * 0.5f / logf(bail)) / log2f(p);
            return fminf(fmaxf(smooth / float(iterations), 0.0f), 1.0f);
        }
    }
    return inside;
}

// --- Maxon Noise lookalikes ---------------------------------------------------------------------

__device__ __forceinline__ float3 vecNoise(float3 p, uint32_t seed)
{
    return f3(perlin(p, seed + 11u), perlin(p + f3(5.2f, 1.3f, 2.8f), seed + 23u), perlin(p + f3(1.7f, 9.2f, 4.1f), seed + 37u));
}

// Octaves of perlin noise: about -1..1 (mode 0), or of its absolute value 0..1 (mode 1).
__device__ float octavesOf(float3 p, int octaves, float gain, float lacunarity, uint32_t seed, int mode)
{
    float sum = 0.0f, amp = 1.0f, norm = 0.0f;
    for (int o = 0; o < octaves; ++o)
    {
        const float n = perlin(p, seed + uint32_t(o) * 131u);
        sum += amp * (mode == 1 ? fabsf(n) : n);
        norm += amp;
        amp *= gain;
        p = p * lacunarity + f3(0.31f, 0.67f, 0.43f);
    }
    return mode == 1 ? fminf(sum / norm * 1.6f, 1.0f) : sum / norm * 1.4f;
}

// Octaves of a cell value (what: 0 F1, 1 F2, 2 F2 - F1, 3 flat random per cell, 4 dents sqrt F1, 5 dots, 6 facets).
__device__ float cellOctaves(float3 p, int octaves, float gain, float lacunarity, uint32_t seed, int what)
{
    float sum = 0.0f, amp = 1.0f, norm = 0.0f;
    for (int o = 0; o < octaves; ++o)
    {
        const CellHit c = cells3(p, seed + uint32_t(o) * 131u, 1.0f, 1);
        float v;
        switch (what)
        {
        case 1: v = fminf(c.f2 * 0.8f, 1.0f); break;
        case 2: v = fminf((c.f2 - c.f1) * 1.6f, 1.0f); break;
        case 3: v = hashUnit(c.id); break;
        case 4: v = sqrtf(fminf(c.f1 * 1.2f, 1.0f)); break;
        case 5: v = 1.0f - smooth01(fminf(fmaxf((c.f1 - 0.15f) / 0.25f, 0.0f), 1.0f)); break;
        case 6:
        {
            uint32_t h = c.id;
            const float3 dir = normalize(f3(sgRand(h) - 0.5f, sgRand(h) - 0.5f, sgRand(h) - 0.5f) + f3(1e-4f, 0.0f, 0.0f));
            v = fminf(fmaxf(hashUnit(c.id ^ 77u) * 0.7f + 0.15f + 0.6f * dot(p - c.point, dir), 0.0f), 1.0f);
            break;
        }
        default: v = fminf(c.f1, 1.0f);
        }
        sum += amp * v;
        norm += amp;
        amp *= gain;
        p = p * lacunarity + f3(0.31f, 0.67f, 0.43f);
    }
    return sum / norm;
}

__device__ __forceinline__ float to01(float v) { return fminf(fmaxf(0.5f + 0.5f * v, 0.0f), 1.0f); }

// Maxon Noise type t (Redshift's noise_type numbers: 1 Box .. 34 Ridged Multi Fractal), 0..1.
__device__ __noinline__ float maxonValue(int t, float3 p, int octaves, float gain, float lacunarity, uint32_t seed, float cycles)
{
    octaves = max(1, min(octaves, 12));
    switch (t)
    {
    case 2: // Blistered Turbulence: turbulence with round blisters raised on it
        return fminf(0.65f * octavesOf(p, octaves, gain, lacunarity, seed, 1) + 0.45f * cellOctaves(p * 0.8f, 2, 0.5f, 2.0f, seed + 7u, 5), 1.0f);
    case 3: // Buya: soft rounded billows
        return 1.0f - octavesOf(p, octaves, gain, lacunarity, seed, 1);
    case 4: // Cell Noise: a flat grey per cell
        return cellOctaves(p, max(1, octaves / 2), gain, lacunarity, seed, 3);
    case 5: // Cranal: winding brain-like ridges
        return 1.0f - fabsf(sinf(octavesOf(p * 0.6f, octaves, gain, lacunarity, seed, 0) * 7.0f));
    case 6: // Dents: hammered metal
        return cellOctaves(p, octaves, gain, lacunarity, seed, 4);
    case 7: // Displaced Turbulence
        return octavesOf(p + vecNoise(p * 0.5f, seed + 3u) * 0.8f, octaves, gain, lacunarity, seed, 1);
    case 8: // FBM
        return to01(octavesOf(p, octaves, gain, lacunarity, seed, 0));
    case 9: // Hama: soft cells under noise
        return fminf(fmaxf(0.55f * (1.0f - cellOctaves(p, 2, 0.5f, 2.0f, seed, 0)) + 0.45f * to01(octavesOf(p * 1.5f, octaves, gain, lacunarity, seed + 5u, 0)), 0.0f), 1.0f);
    case 10: // Luka: blotchy, high contrast
    {
        const float v = to01(octavesOf(p, octaves, gain, lacunarity, seed, 0) * 1.3f);
        return smooth01(fminf(fmaxf((v - 0.3f) / 0.4f, 0.0f), 1.0f));
    }
    case 11: // Mod Noise: noise wrapped into contour bands
        return fracf(to01(octavesOf(p, octaves, gain, lacunarity, seed, 0)) * (cycles > 0.0f ? cycles : 4.0f));
    case 12: // Naki: long streaks
        return to01(octavesOf(f3(p.x * 0.15f, p.y, p.z), octaves, gain, lacunarity, seed, 0));
    case 14: // Nutous: swirling tendrils
        return to01(octavesOf(p + vecNoise(p * 0.4f, seed + 9u) * 2.0f, octaves, gain, lacunarity, seed, 0));
    case 15: // Ober: terraces
    {
        const float v = to01(octavesOf(p, octaves, gain, lacunarity, seed, 0)) * 6.0f;
        const float f = floorf(v);
        return (f + smooth01(fminf(fmaxf((v - f - 0.8f) / 0.2f, 0.0f), 1.0f))) / 6.0f;
    }
    case 16: // Pezo: crinkled, pebbly ridges
        return 1.0f - cellOctaves(p, octaves, gain, lacunarity, seed, 2);
    case 17: // Poxo: pox spots
        return cellOctaves(p, max(1, octaves / 2), gain, lacunarity, seed, 5);
    case 19: // Sema: soft blobs with seams between them
    {
        const float3 q = p + vecNoise(p * 0.7f, seed + 4u) * 0.35f;
        return smooth01(fminf(cellOctaves(q, 2, 0.5f, 2.0f, seed, 2) * 2.5f, 1.0f));
    }
    case 20: // Stupl: fine stipple
    {
        const CellHit c = cells3(p * 4.0f, seed, 1.0f, 1);
        return (1.0f - smooth01(fminf(fmaxf((c.f1 - 0.1f) / 0.25f, 0.0f), 1.0f))) * (0.5f + 0.5f * hashUnit(c.id));
    }
    case 22: // VL Noise: noise whose place is pushed by another noise
        return to01(octavesOf(p + vecNoise(p + f3(3.3f, 7.1f, 1.9f), seed + 13u), octaves, gain, lacunarity, seed, 0));
    case 23: // Wavy Turbulence
        return 0.5f + 0.5f * sinf(p.x * 2.0f + octavesOf(p, octaves, gain, lacunarity, seed, 1) * 8.0f);
    case 24: // Cell Voronoi: distance to the cell's centre
        return cellOctaves(p, 1, gain, lacunarity, seed, 0);
    case 25: // Displaced Voronoi
        return cellOctaves(p + vecNoise(p * 0.5f, seed + 6u) * 0.6f, 1, gain, lacunarity, seed, 0);
    case 26: // Sparse Convolution
    {
        float sum = 0.0f, amp = 1.0f, norm = 0.0f;
        float3 q = p;
        for (int o = 0; o < octaves; ++o)
        {
            sum += amp * sparseConvolution(q, seed + uint32_t(o) * 131u);
            norm += amp;
            amp *= gain;
            q = q * lacunarity;
        }
        return to01(sum / norm * 1.3f);
    }
    case 27: // Voronoi 1: nearest point
        return cellOctaves(p, max(1, octaves / 3), gain, lacunarity, seed, 0);
    case 28: // Voronoi 2: second nearest
        return cellOctaves(p, max(1, octaves / 3), gain, lacunarity, seed, 1);
    case 29: // Voronoi 3: the walls between cells
        return cellOctaves(p, max(1, octaves / 3), gain, lacunarity, seed, 2);
    case 30: // Zada: crystal facets
        return cellOctaves(p, max(1, octaves / 3), gain, lacunarity, seed, 6);
    case 31: // Fire: flames licking upward
    {
        const float t = octavesOf(f3(p.x, p.y * 0.45f, p.z) + vecNoise(p * 0.3f, seed + 8u) * 0.5f, octaves, gain, lacunarity, seed, 1);
        return powf(fminf(t * 1.2f, 1.0f), 0.7f);
    }
    case 32: // Electric: thin bright arcs
    {
        const float n = octavesOf(p, octaves, gain, lacunarity, seed, 0);
        const float r = fmaxf(1.0f - fabsf(n) * 1.2f, 0.0f);
        return r * r * r * r * r * r;
    }
    case 33: // Gaseous: soft clouds
        return powf(to01(octavesOf(p * 0.7f, octaves, gain, lacunarity, seed, 0) * 1.2f), 1.4f);
    default: // 13 Noise and anything unknown: plain fractal noise (as before)
        return to01(octavesOf(p, octaves, gain, lacunarity, seed, 0));
    }
}

// --- Michelangelo's procedurals that live in its CPU code (NodeGraph.cpp), written again here -------------------

// Michelangelo's "Perlin, Fractal" noise (its noiseAt, about -0.55..0.55), from its shared gradient noise.
__device__ float mkFractal(float x, float y, float z, int octaves, int salt)
{
    float sum = 0.0f, amp = 1.0f, norm = 0.0f;
    for (int o = 0; o < octaves; ++o)
    {
        sum += amp * mk::shNoise3(x, y, z, salt + o * 37);
        norm += amp;
        amp *= 0.5f;
        x = x * 2.0f + 1.7f;
        y = y * 2.0f + 9.2f;
        z = z * 2.0f + 3.1f;
    }
    return sum / norm * 0.55f;
}

// Fibres: long strands running one way, swaying a little. thick, length, angle (degrees), wave, seed.
__device__ float mkFibres(float3 p, float thickIn, float lengthIn, float angleDeg, float wave, float seed)
{
    const float a = angleDeg * 0.01745329f, c = cosf(a), s = sinf(a);
    const float thick = fmaxf(thickIn, 1e-4f), longer = fmaxf(lengthIn, 1.0f);
    const float along = p.x * c + p.y * s, across = -p.x * s + p.y * c;
    const int sd = int(seed + 0.5f) + 1;
    const float bend = wave != 0.0f ? mkFractal(along / (thick * longer) * 2.0f, across / (thick * 12.0f), p.z / (thick * 12.0f), 2, sd * 7 + 77) * wave * 4.0f : 0.0f;
    return fminf(fmaxf(mkFractal(along / (thick * longer), across / thick + bend, p.z / (thick * longer), 3, sd * 7) * 0.9f + 0.5f, 0.0f), 1.0f);
}

__device__ __forceinline__ float mkNext(uint32_t& h)
{
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    h *= 0x297A2D39u;
    h ^= h >> 15;
    return float(h & 0xFFFFFFu) / float(0xFFFFFF);
}

// Swirl: patches of fine concentric rings, the newest on top; or one spin about the middle.
__device__ float mkSwirl(float3 p, float sizeIn, float ringsIn, float cover, float seedIn, float oneSpin, float arcsIn)
{
    const float size = fmaxf(sizeIn, 0.02f), rings = fmaxf(ringsIn, 0.1f), arcs = fminf(fmaxf(arcsIn, 0.0f), 1.0f);
    const int seed = int(seedIn + 0.5f);
    if (oneSpin > 0.5f)
    {
        const float r = sqrtf(p.x * p.x + p.y * p.y);
        return fminf(fmaxf(mkFractal(r * rings, atan2f(p.y, p.x) * (0.5f + 6.0f * arcs), 0.0f, 3, seed * 7 + 3) * 1.1f + 0.5f, 0.0f), 1.0f);
    }
    const float cx = p.x / size, cy = p.y / size;
    const int ix = int(floorf(cx)), iy = int(floorf(cy));
    float best = -1.0f, value = 0.5f;
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx)
        {
            uint32_t h = uint32_t(ix + dx) * 0x8DA6B343u ^ uint32_t(iy + dy) * 0xD8163841u ^ uint32_t(seed) * 0xCB1AB31Fu;
            if (mkNext(h) > cover)
                continue;
            const float px = float(ix + dx) + mkNext(h), py = float(iy + dy) + mkNext(h), radius = 0.8f + 0.9f * mkNext(h);
            const float order = mkNext(h), phase = mkNext(h) * 50.0f;
            const float ddx = cx - px, ddy = cy - py, d = sqrtf(ddx * ddx + ddy * ddy);
            if (d >= radius || order <= best)
                continue;
            best = order;
            const float edge = fminf(fmaxf((radius - d) / 0.08f, 0.0f), 1.0f);
            const float ring = fminf(fmaxf(mkFractal(d * size * rings + phase, atan2f(ddy, ddx) * (0.5f + 6.0f * arcs), phase * 0.37f, 3, seed * 7 + 3) * 1.1f + 0.5f, 0.0f), 1.0f);
            value = 0.5f + (ring - 0.5f) * edge;
        }
    return value;
}

// Scratches: short straight lines scattered over patches the size of one scratch.
__device__ float mkScratches(float3 p, float lengthIn, float widthIn, float countIn, float angleDeg, float spread, float seedIn, float crossed)
{
    const float length = fmaxf(lengthIn, 0.01f), width = fmaxf(widthIn, 0.0005f);
    const int count = max(1, min(int(countIn + 0.5f), 12)), seed = int(seedIn + 0.5f);
    const float cx = p.x / length, cy = p.y / length;
    const int ix = int(floorf(cx)), iy = int(floorf(cy));
    float lit = 0.0f;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
        {
            uint32_t h = uint32_t(ix + dx) * 0x9E3779B1u ^ uint32_t(iy + dy) * 0x85EBCA77u ^ uint32_t(seed) * 0xC2B2AE3Du;
            for (int k = 0; k < count; ++k)
            {
                const float mx = float(ix + dx) + mkNext(h), my = float(iy + dy) + mkNext(h);
                const float turn = (crossed > 0.5f && mkNext(h) < 0.5f ? 90.0f : 0.0f) + angleDeg + (mkNext(h) - 0.5f) * spread;
                const float a = turn * 0.01745329f, ux = cosf(a), uy = sinf(a), half = 0.25f + 0.35f * mkNext(h), bright = 0.35f + 0.65f * mkNext(h);
                const float rx = cx - mx, ry = cy - my, along = rx * ux + ry * uy;
                if (fabsf(along) > half)
                    continue;
                const float across = fabsf(-rx * uy + ry * ux) * length;
                const float taper = 1.0f - fabsf(along) / half;
                const float line = fminf(fmaxf(1.0f - across / (width * (0.3f + 0.7f * taper)), 0.0f), 1.0f);
                lit = fmaxf(lit, line * bright * fminf(1.0f, taper * 3.0f));
            }
        }
    return lit;
}

// Tiles (Michelangelo's Pattern): shapes in rows with a gap between and a rounded edge.
// shape 0 squares, 1 circles, 2 hexagons, 3 triangles, 4 bricks, 5 diamonds.
__device__ float mkTiles(float3 p, float shapeIn, float sizeIn, float fillIn, float bevelIn, float turnDeg, float random, float shiftRows, float seedIn)
{
    const int shape = max(0, min(int(shapeIn + 0.5f), 5));
    const float size = fmaxf(sizeIn, 1e-3f), fill = fminf(fmaxf(fillIn, 0.0f), 1.0f), bevel = fminf(fmaxf(bevelIn, 0.0f), 1.0f);
    const float turn = (turnDeg + (shape == 5 ? 45.0f : 0.0f)) * 0.01745329f, c = cosf(turn), sn = sinf(turn);
    const float u = (p.x * c + p.y * sn) / size, v = (-p.x * sn + p.y * c) / size;
    float edge = 0.0f, inner = 0.5f;
    int ix = 0, iy = 0;
    if (shape == 2)
    {
        const float j = v / 0.8660254f, i = u - 0.5f * j;
        const int i0 = int(floorf(i)), j0 = int(floorf(j));
        float best = 1e30f, qx = 0.0f, qy = 0.0f;
        for (int dj = 0; dj <= 1; ++dj)
            for (int di = 0; di <= 1; ++di)
            {
                const float cx = float(i0 + di) + 0.5f * float(j0 + dj), cy = 0.8660254f * float(j0 + dj);
                const float ddx = u - cx, ddy = v - cy, d = ddx * ddx + ddy * ddy;
                if (d < best)
                {
                    best = d;
                    ix = i0 + di;
                    iy = j0 + dj;
                    qx = ddx;
                    qy = ddy;
                }
            }
        const float far = fmaxf(fabsf(qx), fmaxf(fabsf(0.5f * qx + 0.8660254f * qy), fabsf(-0.5f * qx + 0.8660254f * qy)));
        edge = 0.5f - far;
    }
    else if (shape == 3)
    {
        const float s2 = v / 0.8660254f, s1 = u - 0.5f * s2;
        const int i0 = int(floorf(s1)), j0 = int(floorf(s2));
        const float f1 = s1 - float(i0), f2 = s2 - float(j0);
        const bool up = f1 + f2 > 1.0f;
        const float least = up ? fminf(fminf(1.0f - f1, 1.0f - f2), f1 + f2 - 1.0f) : fminf(fminf(f1, f2), 1.0f - f1 - f2);
        edge = least * 0.8660254f;
        inner = 0.2886751f;
        ix = i0 * 2 + (up ? 1 : 0);
        iy = j0;
    }
    else
    {
        const float wide = shape == 4 ? 2.0f : 1.0f;
        iy = int(floorf(v));
        const float shift = (shiftRows + (shape == 4 ? 0.5f : 0.0f)) * float(iy & 1);
        const float uu = u / wide + shift;
        ix = int(floorf(uu));
        const float fx = (uu - float(ix) - 0.5f) * wide, fy = v - float(iy) - 0.5f;
        if (shape == 1)
            edge = 0.5f * fill - sqrtf(fx * fx + fy * fy) + (1.0f - fill) * 0.5f;
        else if (shape == 4)
            edge = fminf(1.0f - fabsf(fx), 0.5f - fabsf(fy));
        else
            edge = 0.5f - fmaxf(fabsf(fx), fabsf(fy));
    }
    edge -= (1.0f - fill) * inner;
    const float t = fminf(fmaxf(edge / fmaxf(bevel * inner, 1e-4f), 0.0f), 1.0f);
    float g = sqrtf(t * (2.0f - t));
    if (random > 0.0f)
    {
        uint32_t h = uint32_t(ix) * 0x9E3779B1u ^ uint32_t(iy) * 0x85EBCA77u ^ uint32_t(int(seedIn + 0.5f)) * 0xC2B2AE3Du;
        g *= 1.0f - fminf(random, 1.0f) * mkNext(h);
    }
    return g;
}

// --- one OpPattern step -------------------------------------------------------------------------

// The value (0..1) of pattern op.i[0] at the point p. extra = in3.x (Stripes' Along, Muscle Ends' Bundles), hasExtra = i1.
__device__ __noinline__ float patternValue(const GpuShaderOp& op, float3 p, float extra)
{
    const float* f = op.f;
    const float hasExtra = op.i[1] ? 1.0f : 0.0f;
    const int kind = op.i[0];
    if (kind <= PatWood)
    {
        const int fractal = max(1, min(op.i[2], 5)), metric = max(1, min(op.i[3] & 15, 3)), shape = (op.i[3] >> 4) & 15;
        const uint32_t seed = uint32_t(f[12]) * 7919u + 17u;
        // Domain warp (Noise Lab's): the point pushed by a softer noise.
        if (f[5] > 0.0f)
        {
            const float3 w = p * f[6];
            p = p + f3(labFractal(LabSimplex, 2, w + f3(5.2f, 1.3f, 0.0f), 3.0f, 2.0f, 0.5f, 0.0f, 1.0f, 1, seed + 7777u),
                       labFractal(LabSimplex, 2, w + f3(1.7f, 9.2f, 0.0f), 3.0f, 2.0f, 0.5f, 0.0f, 1.0f, 1, seed + 8888u),
                       labFractal(LabSimplex, 2, w + f3(4.4f, 2.6f, 7.0f), 3.0f, 2.0f, 0.5f, 0.0f, 1.0f, 1, seed + 9999u)) * f[5];
        }
        float v;
        if (kind == PatMarble || kind == PatWood)
        {
            // Marble: stripes along X pushed about by turbulence; wood: rings round the Y axis.
            const float t = labFractal(LabPerlin, 3, p * 0.5f, f[0], f[1], f[2], 0.0f, 1.0f, 1, seed) * 0.5f + 0.5f;
            const float bands = fmaxf(f[9], 0.01f);
            if (kind == PatMarble)
                v = 0.5f + 0.5f * sinf((p.x * 0.5f + t * 2.0f) * bands);
            else
                v = fracf((sqrtf(p.x * p.x + p.z * p.z) + t * 0.4f) * bands);
        }
        else
            v = 0.5f + 0.5f * labFractal(kind, fractal, p, f[0], f[1], f[2], f[3], f[4], metric, seed);
        v = (v - 0.5f) * f[7] + 0.5f + f[8];
        if (kind < PatMarble)
        {
            if (shape == 2)
                v = fracf(v * f[9]);
            else if (shape == 3)
                v = 0.5f - 0.5f * cospif(2.0f * v * f[9]);
            else if (shape == 4)
            {
                const float steps = fmaxf(f[9], 2.0f);
                v = floorf(fminf(fmaxf(v, 0.0f), 0.9999f) * steps) / (steps - 1.0f);
            }
        }
        return v;
    }
    if (kind <= PatMultibrot)
    {
        // Growth (f10, 0..1): the set grows out of its centre and its detail builds up (iterations rise with it).
        const float growth = fminf(fmaxf(f[10], 1e-3f), 1.0f);
        const float scale = 1.0f / (fmaxf(f[1], 1e-6f) * growth);
        const int iterations = max(2, int(f[0] * sqrtf(growth) + 0.5f));
        return escapeFractal(kind - PatMandelbrot, f[2] + p.x * scale, f[3] + p.y * scale, iterations, f[6], f[4], f[5], f[9]);
    }
    switch (kind)
    {
    case PatMuscle: return mk::muscleAt(p.x, p.y, p.z, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8]);
    case PatMuscleEnds: return mk::muscleEndsAt(p.x, p.y, p.z, extra, hasExtra, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8]);
    case PatTendon: return mk::tendonAt(p.x, p.y, p.z, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8]);
    case PatFat: return mk::fatAt(p.x, p.y, p.z, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
    case PatFascia: return mk::fasciaAt(p.x, p.y, p.z, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
    case PatVessels: return mk::vesselsAt(p.x, p.y, p.z, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10]);
    case PatBone: return mk::boneAt(p.x, p.y, p.z, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
    case PatSuture: return mk::sutureAt(p.x, p.y, p.z, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
    case PatFibres: return mkFibres(p, f[0], f[1], f[2], f[3], f[4]);
    case PatWeave: return mk::weaveAt(p.x, p.y, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
    case PatKnit: return mk::knitAt(p.x, p.y, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
    case PatScales: return mk::scalesAt(p.x, p.y, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
    case PatStripes: return mk::stripesAt(p.x, p.y, extra, hasExtra, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
    case PatTiles: return mkTiles(p, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
    case PatShape: return mk::shapeAt(p.x, p.y, f[0], f[1], f[2], f[3], f[4], f[5], f[6]);
    case PatScratches: return mkScratches(p, f[0], f[1], f[2], f[3], f[4], f[5], f[6]);
    case PatSwirl: return mkSwirl(p, f[0], f[1], f[2], f[3], f[4], f[5]);
    default: return 0.5f;
    }
}
