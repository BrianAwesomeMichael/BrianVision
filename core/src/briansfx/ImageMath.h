// Copied from the user's After Effects plug-in project: AfterEffects/DEV/Plugins/BriansEffects/shared/ImageMath.h
// (unchanged; keep in step with that project).
#pragma once

// Pure image math shared by our effects - no After Effects dependencies.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace im
{

constexpr float kPi = 3.14159265358979f;

inline float Clamp01(float v) { return std::min(std::max(v, 0.0f), 1.0f); }

inline float Luma(float r, float g, float b) { return 0.2126f * r + 0.7152f * g + 0.0722f * b; }

inline float SmoothStep(float e0, float e1, float x)
{
    if (e1 <= e0)
        return x >= e0 ? 1.0f : 0.0f;
    const float t = Clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

// ---------------------------------------------------------------------------------------------
// Transfer functions (values given matching the GAMMA_* popup order, 1-based)

enum class Transfer
{
    Linear = 1,
    SRGB,
    Gamma22,
    Gamma24,
    Rec709
};

inline float Decode(Transfer t, float v)
{
    if (t == Transfer::Linear)
        return v;
    if (v <= 0.0f)
        return 0.0f;
    switch (t)
    {
    case Transfer::SRGB:
        return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
    case Transfer::Gamma22:
        return std::pow(v, 2.2f);
    case Transfer::Gamma24:
        return std::pow(v, 2.4f);
    case Transfer::Rec709:
        return v < 0.081f ? v / 4.5f : std::pow((v + 0.099f) / 1.099f, 1.0f / 0.45f);
    default:
        return v;
    }
}

inline float Encode(Transfer t, float v)
{
    if (t == Transfer::Linear)
        return v;
    if (v <= 0.0f)
        return 0.0f;
    switch (t)
    {
    case Transfer::SRGB:
        return v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
    case Transfer::Gamma22:
        return std::pow(v, 1.0f / 2.2f);
    case Transfer::Gamma24:
        return std::pow(v, 1.0f / 2.4f);
    case Transfer::Rec709:
        return v < 0.018f ? v * 4.5f : 1.099f * std::pow(v, 0.45f) - 0.099f;
    default:
        return v;
    }
}

// ---------------------------------------------------------------------------------------------
// Interleaved float image

struct Image
{
    int w = 0, h = 0, ch = 0;
    std::vector<float> data;

    void Alloc(int width, int height, int channels)
    {
        w = width;
        h = height;
        ch = channels;
        data.assign(static_cast<size_t>(w) * h * ch, 0.0f);
    }
    bool Empty() const { return data.empty(); }
    float* Row(int y) { return data.data() + static_cast<size_t>(y) * w * ch; }
    const float* Row(int y) const { return data.data() + static_cast<size_t>(y) * w * ch; }
    const float* At(int x, int y) const { return Row(y) + static_cast<size_t>(x) * ch; }
};

// Bilinear sample (pixel centers at integer coords). Outside the image is zero,
// or edge-clamped when clampEdges is set. Writes img.ch floats to out.
inline void Sample(const Image& img, float x, float y, float* out, bool clampEdges = false)
{
    for (int c = 0; c < img.ch; ++c)
        out[c] = 0.0f;

    if (clampEdges)
    {
        x = std::min(std::max(x, 0.0f), float(img.w - 1));
        y = std::min(std::max(y, 0.0f), float(img.h - 1));
    }
    if (!(x > -1.0f && y > -1.0f && x < img.w && y < img.h)) // also rejects NaN
        return;

    const float fx = std::floor(x), fy = std::floor(y);
    const int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy);
    const float tx = x - fx, ty = y - fy;

    const int xs[2] = {x0, x0 + 1};
    const int ys[2] = {y0, y0 + 1};
    const float wx[2] = {1.0f - tx, tx};
    const float wy[2] = {1.0f - ty, ty};

    for (int j = 0; j < 2; ++j)
    {
        if (ys[j] < 0 || ys[j] >= img.h)
            continue;
        for (int i = 0; i < 2; ++i)
        {
            const float w = wx[i] * wy[j];
            if (xs[i] < 0 || xs[i] >= img.w || w <= 0.0f)
                continue;
            const float* p = img.At(xs[i], ys[j]);
            for (int c = 0; c < img.ch; ++c)
                out[c] += w * p[c];
        }
    }
}

// Normalized 1D gaussian, size 2r+1 with r = ceil(3 sigma). sigma ~0 gives {1}.
inline std::vector<float> GaussianKernel(float sigma)
{
    if (sigma < 0.3f)
        return {1.0f};
    const int r = static_cast<int>(std::ceil(sigma * 3.0f));
    std::vector<float> k(2 * r + 1);
    float sum = 0.0f;
    for (int i = -r; i <= r; ++i)
    {
        k[i + r] = std::exp(-(i * i) / (2.0f * sigma * sigma));
        sum += k[i + r];
    }
    for (float& v : k)
        v /= sum;
    return k;
}

// Bokeh kernel: regular polygon (blades >= 3) or disc, rx/ry radii in pixels,
// rotated by 'rotation' radians before the aspect stretch. Taps grouped by row.
struct BokehRow
{
    int dy;
    std::vector<std::pair<int, float>> taps; // (dx, weight)
};

inline std::vector<BokehRow> BokehKernel(float rx, float ry, int blades, float rotation)
{
    std::vector<BokehRow> rows;
    if (rx < 0.5f && ry < 0.5f)
    {
        rows.push_back({0, {{0, 1.0f}}});
        return rows;
    }
    rx = std::max(rx, 0.5f);
    ry = std::max(ry, 0.5f);

    const int ex = static_cast<int>(std::ceil(rx)) + 1, ey = static_cast<int>(std::ceil(ry)) + 1;
    const float edgeScale = std::min(rx, ry); // ~pixels per unit radius, for antialiasing
    const float seg = blades >= 3 ? 2.0f * kPi / blades : 0.0f;
    const float apothem = blades >= 3 ? std::cos(kPi / blades) : 1.0f;
    const float cr = std::cos(-rotation), sr = std::sin(-rotation);

    float sum = 0.0f;
    for (int dy = -ey; dy <= ey; ++dy)
    {
        BokehRow row{dy, {}};
        for (int dx = -ex; dx <= ex; ++dx)
        {
            const float ux = dx / rx, uy = dy / ry;
            const float vx = cr * ux - sr * uy, vy = sr * ux + cr * uy;
            const float r = std::sqrt(vx * vx + vy * vy);

            float edge = 1.0f; // distance from center to the shape's edge in this direction
            if (blades >= 3)
            {
                float a = std::atan2(vy, vx) + 2.0f * kPi;
                a = std::fmod(a, seg) - seg * 0.5f;
                edge = apothem / std::cos(a);
            }
            const float w = Clamp01((edge - r) * edgeScale + 0.5f);
            if (w > 0.0f)
            {
                row.taps.push_back({dx, w});
                sum += w;
            }
        }
        if (!row.taps.empty())
            rows.push_back(std::move(row));
    }
    for (auto& row : rows)
        for (auto& t : row.taps)
            t.second /= sum;
    return rows;
}

// ---------------------------------------------------------------------------------------------
// Color: 3x3 matrices applied to linear RGB

struct Mat3
{
    float m[9];

    static Mat3 Identity() { return {{1, 0, 0, 0, 1, 0, 0, 0, 1}}; }

    Mat3 operator*(const Mat3& b) const
    {
        Mat3 r{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i * 3 + j] = m[i * 3 + 0] * b.m[0 * 3 + j] + m[i * 3 + 1] * b.m[1 * 3 + j] + m[i * 3 + 2] * b.m[2 * 3 + j];
        return r;
    }

    void Apply(float* rgb, float scale) const
    {
        const float r = rgb[0], g = rgb[1], b = rgb[2];
        rgb[0] = std::max(0.0f, (m[0] * r + m[1] * g + m[2] * b) * scale);
        rgb[1] = std::max(0.0f, (m[3] * r + m[4] * g + m[5] * b) * scale);
        rgb[2] = std::max(0.0f, (m[6] * r + m[7] * g + m[8] * b) * scale);
    }
};

// Applied in this order: tint toward 'tint' (linear RGB) by 'tintAmount' (0..1, keeps luminance),
// then hue shift (radians), then saturation (1 = unchanged).
inline Mat3 GlowColorMatrix(float saturation, float hue, const float tint[3], float tintAmount)
{
    const float L[3] = {0.2126f, 0.7152f, 0.0722f};

    Mat3 sat{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            sat.m[i * 3 + j] = (1.0f - saturation) * L[j] + (i == j ? saturation : 0.0f);

    // Luminance-preserving hue rotation (same as SVG feColorMatrix hueRotate).
    const float c = std::cos(hue), s = std::sin(hue);
    const Mat3 rot = {{
        0.213f + c * 0.787f - s * 0.213f, 0.715f - c * 0.715f - s * 0.715f, 0.072f - c * 0.072f + s * 0.928f,
        0.213f - c * 0.213f + s * 0.143f, 0.715f + c * 0.285f + s * 0.140f, 0.072f - c * 0.072f - s * 0.283f,
        0.213f - c * 0.213f - s * 0.787f, 0.715f - c * 0.715f + s * 0.715f, 0.072f + c * 0.928f + s * 0.072f,
    }};

    const float tl = std::max(Luma(tint[0], tint[1], tint[2]), 1e-4f);
    Mat3 tnt{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            tnt.m[i * 3 + j] = (i == j ? 1.0f - tintAmount : 0.0f) + tintAmount * (tint[i] / tl) * L[j];

    return sat * rot * tnt;
}

// ---------------------------------------------------------------------------------------------
// Procedural noise (hash based, no tables). All return roughly 0..1.

inline uint32_t Hash3(int x, int y, int z)
{
    uint32_t h = static_cast<uint32_t>(x) * 0x8da6b343u ^ static_cast<uint32_t>(y) * 0xd8163841u ^
        static_cast<uint32_t>(z) * 0xcb1ab31fu;
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    h ^= h >> 15;
    return h;
}

// Grain for hiding banding: -0.5..0.5 with a triangular distribution (two hashes summed - the
// best kind of dither). x, y in full-res pixels; size > 1 = softer, bigger grain.
inline float GrainHash(int x, int y, int seed)
{
    return ((Hash3(x, y, seed) & 0xffff) + (Hash3(x, y, seed + 7919) & 0xffff)) * (0.5f / 65535.0f) - 0.5f;
}

inline float Grain(float x, float y, float size, int seed)
{
    if (size <= 1.0f)
        return GrainHash(static_cast<int>(std::floor(x)), static_cast<int>(std::floor(y)), seed);
    x /= size;
    y /= size;
    const float fx = std::floor(x), fy = std::floor(y), tx = x - fx, ty = y - fy;
    const int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
    const float a = GrainHash(ix, iy, seed), b = GrainHash(ix + 1, iy, seed);
    const float c = GrainHash(ix, iy + 1, seed), d = GrainHash(ix + 1, iy + 1, seed);
    const float top = a + (b - a) * tx, bottom = c + (d - c) * tx;
    return (top + (bottom - top) * ty) * 1.6f; // interpolation loses contrast; roughly restore it
}

inline float Fade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }

inline float Grad(uint32_t h, float x, float y, float z)
{
    // Perlin's 12 edge directions (16 with 4 repeats)
    switch (h & 15)
    {
    case 0: case 12: return x + y;
    case 1: case 13: return -x + y;
    case 2: return x - y;
    case 3: return -x - y;
    case 4: return x + z;
    case 5: return -x + z;
    case 6: return x - z;
    case 7: return -x - z;
    case 8: return y + z;
    case 9: case 14: return -y + z;
    case 10: return y - z;
    default: return -y - z;
    }
}

// Gradient (Perlin) noise, about -1..1.
inline float Perlin3(float x, float y, float z)
{
    const float fx = std::floor(x), fy = std::floor(y), fz = std::floor(z);
    const int X = static_cast<int>(fx), Y = static_cast<int>(fy), Z = static_cast<int>(fz);
    x -= fx;
    y -= fy;
    z -= fz;
    const float u = Fade(x), v = Fade(y), w = Fade(z);
    auto g = [&](int i, int j, int k) { return Grad(Hash3(X + i, Y + j, Z + k), x - i, y - j, z - k); };
    auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
    return lerp(lerp(lerp(g(0, 0, 0), g(1, 0, 0), u), lerp(g(0, 1, 0), g(1, 1, 0), u), v),
        lerp(lerp(g(0, 0, 1), g(1, 0, 1), u), lerp(g(0, 1, 1), g(1, 1, 1), u), v), w);
}

// Worley / Voronoi: distance to the nearest random feature point, 0 at points, ~1 at cell borders.
inline float Voronoi3(float x, float y, float z)
{
    const int X = static_cast<int>(std::floor(x)), Y = static_cast<int>(std::floor(y)),
              Z = static_cast<int>(std::floor(z));
    float best = 1e9f;
    for (int k = -1; k <= 1; ++k)
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i)
            {
                const uint32_t h = Hash3(X + i, Y + j, Z + k);
                const float px = X + i + (h & 1023) / 1023.0f;
                const float py = Y + j + ((h >> 10) & 1023) / 1023.0f;
                const float pz = Z + k + ((h >> 20) & 1023) / 1023.0f;
                const float dx = px - x, dy = py - y, dz = pz - z;
                best = std::min(best, dx * dx + dy * dy + dz * dz);
            }
    return std::sqrt(best);
}

enum class Noise
{
    Off = 1,
    Perlin,
    Fractal,
    Turbulence,
    Voronoi
};

inline float NoiseValue(Noise type, float x, float y, float z)
{
    constexpr int kOctaves = 5;
    switch (type)
    {
    case Noise::Perlin:
        return Clamp01(0.5f + 0.75f * Perlin3(x, y, z));
    case Noise::Fractal:
    case Noise::Turbulence:
    {
        float sum = 0.0f, amp = 1.0f, norm = 0.0f, f = 1.0f;
        for (int o = 0; o < kOctaves; ++o, amp *= 0.5f, f *= 2.0f)
        {
            const float n = Perlin3(x * f, y * f, z * f + o * 17.0f);
            sum += amp * (type == Noise::Turbulence ? std::fabs(n) : n);
            norm += amp;
        }
        sum /= norm;
        return type == Noise::Turbulence ? Clamp01(sum * 2.5f) : Clamp01(0.5f + 0.9f * sum);
    }
    case Noise::Voronoi:
        return Clamp01(Voronoi3(x, y, z));
    default:
        return 0.5f;
    }
}

// ---------------------------------------------------------------------------------------------
// 1D squared distance transform (Felzenszwalb & Huttenlocher). d[q] = min_p f[p] + w2 * (q - p)^2.
// v (n ints) and z (n + 1 floats) are scratch.
inline void DistanceTransform1D(const float* f, float* d, int n, float w2, int* v, float* z)
{
    // Must be true infinity: intersections can be far beyond any "large" finite value.
    constexpr float kInf = std::numeric_limits<float>::infinity();
    int k = 0;
    v[0] = 0;
    z[0] = -kInf;
    z[1] = kInf;
    auto intersect = [&](int q, int p) {
        return ((f[q] + w2 * q * q) - (f[p] + w2 * p * p)) / (2.0f * w2 * (q - p));
    };
    for (int q = 1; q < n; ++q)
    {
        float s = intersect(q, v[k]);
        while (s <= z[k]) // z[0] = -inf, so this stops at k = 0
        {
            --k;
            s = intersect(q, v[k]);
        }
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = kInf;
    }
    k = 0;
    for (int q = 0; q < n; ++q)
    {
        while (z[k + 1] < q)
            ++k;
        const float dq = static_cast<float>(q - v[k]);
        d[q] = w2 * dq * dq + f[v[k]];
    }
}

// ---------------------------------------------------------------------------------------------
// Blend modes (values match the BLEND_* popup order, 1-based)

enum class Blend
{
    Screen = 1,
    Add,
    LinearLight,
    HardLight,
    Overlay,
    Multiply,
    Normal
};

// Modes with a 50% pivot are evaluated on display-encoded values; the rest in linear light.
inline bool BlendNeedsEncoding(Blend mode)
{
    return mode == Blend::LinearLight || mode == Blend::HardLight || mode == Blend::Overlay;
}

// Modes that emit light into transparent areas (they grow alpha).
inline bool BlendEmits(Blend mode) { return mode == Blend::Screen || mode == Blend::Add || mode == Blend::Normal; }

inline float BlendChannel(Blend mode, float b, float g)
{
    switch (mode)
    {
    case Blend::Screen:
        return b + g - Clamp01(b) * Clamp01(g); // HDR-safe screen
    case Blend::Add:
        return b + g;
    case Blend::LinearLight:
        return b + 2.0f * g - 1.0f;
    case Blend::HardLight:
        return g <= 0.5f ? 2.0f * b * g : 1.0f - 2.0f * (1.0f - b) * (1.0f - g);
    case Blend::Overlay:
        return b <= 0.5f ? 2.0f * b * g : 1.0f - 2.0f * (1.0f - b) * (1.0f - g);
    case Blend::Multiply:
        return b * g;
    case Blend::Normal:
        return g;
    }
    return b;
}

} // namespace im
