#include "postfx_gpu.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace bv
{
namespace
{

void check(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("Post FX (GPU): ") + what + ": " + cudaGetErrorString(e));
}

// A device image buffer that grows as needed.
struct Buf
{
    float4* p = nullptr;
    size_t n = 0;
    float4* need(size_t count)
    {
        if (count > n)
        {
            if (p)
                cudaFree(p);
            check(cudaMalloc(&p, count * sizeof(float4)), "out of GPU memory");
            n = count;
        }
        return p;
    }
    ~Buf()
    {
        if (p)
            cudaFree(p);
    }
};

constexpr int kMaxLevels = 12;
constexpr float kLevelSigma = 1.2f; // blur of mip level 1 relative to its own pixels (a 2x2 box + sigma 1)

// A pyramid of ever smaller, blurred copies: level k is 1/2^k the size with a blur of ~1.2 * 2^k
// full-size pixels. Blurs of any size read it (cost doesn't grow with the size).
struct Mip
{
    const float4* p[kMaxLevels];
    int w[kMaxLevels], h[kMaxLevels];
    int count;
};

__device__ __forceinline__ float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ float4 operator-(float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
__device__ __forceinline__ float4 operator*(float4 a, float k) { return make_float4(a.x * k, a.y * k, a.z * k, a.w * k); }
__device__ __forceinline__ float lum(float4 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

__device__ float4 bilinear(const float4* img, int w, int h, float u, float v)
{
    u = fminf(fmaxf(u, 0.0f), float(w - 1));
    v = fminf(fmaxf(v, 0.0f), float(h - 1));
    const int x0 = int(u), y0 = int(v), x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    const float fx = u - x0, fy = v - y0;
    const float4 a = img[y0 * w + x0] * (1 - fx) + img[y0 * w + x1] * fx;
    const float4 b = img[y1 * w + x0] * (1 - fx) + img[y1 * w + x1] * fx;
    return a * (1 - fy) + b * fy;
}

// Level `l` at full-size pixel (x, y).
__device__ float4 mipAt(const Mip& m, int l, float x, float y)
{
    const float s = float(1 << l);
    return bilinear(m.p[l], m.w[l], m.h[l], (x + 0.5f) / s - 0.5f, (y + 0.5f) / s - 0.5f);
}

// Gaussian-like blur of `sigma` full-size pixels at (x, y).
__device__ float4 mipBlur(const Mip& m, float x, float y, float sigma)
{
    if (sigma < 0.3f || m.count < 2)
        return mipAt(m, 0, x, y);
    const float s1 = kLevelSigma * 2.0f;
    float l = sigma < s1 ? sigma / s1 : 1.0f + log2f(sigma / s1);
    l = fminf(l, float(m.count - 1));
    const int l0 = int(l), l1 = min(l0 + 1, m.count - 1);
    const float t = l - l0;
    return mipAt(m, l0, x, y) * (1 - t) + mipAt(m, l1, x, y) * t;
}

#define BV_PIXEL                                                                                                        \
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;                    \
    if (x >= w || y >= h)                                                                                               \
        return;                                                                                                         \
    const int i = y * w + x;

__global__ void kLoad(const float4* sums, const float4* counts, bool single, float3 tint, float4* out, int w, int h,
                      int ratio = 0) // 1: divide by the sum's .y, 2: by its .z (guides that count their own samples)
{
    BV_PIXEL
    const float4 v = sums[i];
    const float c = ratio == 1 ? v.y : ratio == 2 ? v.z : counts[i].w;
    const float inv = c > 0.0f ? 1.0f / c : 0.0f;
    const float r = v.x * inv, g = (single ? v.x : v.y) * inv, b = (single ? v.x : v.z) * inv;
    out[i] = make_float4(isfinite(r) ? r * tint.x : 0.0f, isfinite(g) ? g * tint.y : 0.0f, isfinite(b) ? b * tint.z : 0.0f, 1.0f);
}

__global__ void kDown(const float4* src, int sw, int sh, float4* dst, int w, int h)
{
    BV_PIXEL
    const int x0 = min(2 * x, sw - 1), x1 = min(2 * x + 1, sw - 1), y0 = min(2 * y, sh - 1), y1 = min(2 * y + 1, sh - 1);
    dst[i] = (src[y0 * sw + x0] + src[y0 * sw + x1] + src[y1 * sw + x0] + src[y1 * sw + x1]) * 0.25f;
}

// Gaussian sigma 1 (7 taps), one direction.
__global__ void kBlur1(const float4* src, float4* dst, int w, int h, int dx, int dy)
{
    BV_PIXEL
    const float k[4] = {0.39894f, 0.24197f, 0.05399f, 0.00443f};
    float4 acc = src[i] * k[0];
    for (int t = 1; t <= 3; ++t)
    {
        const int xa = min(max(x + t * dx, 0), w - 1), ya = min(max(y + t * dy, 0), h - 1);
        const int xb = min(max(x - t * dx, 0), w - 1), yb = min(max(y - t * dy, 0), h - 1);
        acc = acc + (src[ya * w + xa] + src[yb * w + xb]) * k[t];
    }
    dst[i] = acc;
}

// Which objects a pixel shows: x = the main one's ID, y = how much of the pixel it covers, z / w =
// the second one. Edge pixels are part one object, part another (or part background, ID 0): with
// only one ID each, blurs and object groups had stair-stepped edges.
__global__ void kIds(const float* ids, const float4* cover, const float4* counts, float4* out, int w, int h)
{
    BV_PIXEL
    out[i] = make_float4(ids ? ids[i] : 0.0f, 1.0f, 0.0f, 0.0f);
    const float total = counts ? counts[i].w : 0.0f;
    if (!cover || total <= 0.0f || cover[i].y + cover[i].w <= 0.0f)
        return;
    // three candidates: the two counted objects and the background (the samples that hit nothing)
    float id[3] = {cover[i].x, cover[i].z, 0.0f};
    float c[3] = {cover[i].y / total, cover[i].w / total, 0.0f};
    c[2] = fmaxf(1.0f - c[0] - c[1], 0.0f);
    int first = 0;
    for (int k = 1; k < 3; ++k)
        if (c[k] > c[first])
            first = k;
    int second = first == 0 ? 1 : 0;
    for (int k = 0; k < 3; ++k)
        if (k != first && c[k] > c[second])
            second = k;
    out[i] = make_float4(id[first], c[first], id[second], c[second] > 0.004f ? c[second] : 0.0f);
}

// (From the Object ID pass instead: one object per pixel.)
__global__ void kIdsWhole(float4* out, int w, int h)
{
    BV_PIXEL
    out[i] = make_float4(out[i].x, 1.0f, 0.0f, 0.0f);
}

// Normals (xyz, unit) and depth (w) from the always-rendered normal buffer.
// The depth is the average over the samples that hit something (not over all of them: at an object's edge
// against the background that read as "very near", a dark outline in the Depth layer).
__global__ void kGuides(const float4* nsum, const float4* counts, const float4* cover, float4* out, int w, int h)
{
    BV_PIXEL
    const float c = counts[i].w;
    const float inv = c > 0.0f ? 1.0f / c : 0.0f;
    const float4 v = nsum[i];
    float3 n = make_float3(v.x * inv, v.y * inv, v.z * inv);
    const float l = sqrtf(n.x * n.x + n.y * n.y + n.z * n.z);
    n = l > 0.0f ? make_float3(n.x / l, n.y / l, n.z / l) : make_float3(0, 0, 0);
    const float hits = cover ? fminf(cover[i].w, c) : c;
    out[i] = make_float4(n.x, n.y, n.z, hits > 0.01f * c ? v.w / hits : v.w * inv);
}

// Edge-aware blur, one round of the "a-trous" filter (5x5 B3 spline, taps `step` apart): neighbours
// count less across edges: another object, a different normal (keeps bump detail), a depth jump.
__global__ void kAtrous(const float4* src, float4* dst, const float4* guide, const float4* ids, int step, bool normals,
                        int w, int h)
{
    BV_PIXEL
    const float k[3] = {0.375f, 0.25f, 0.0625f};
    const float4 g0 = guide[i];
    const float id0 = ids ? ids[i].x : 0.0f;
    float4 acc = make_float4(0, 0, 0, 0);
    float wsum = 0.0f;
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx)
        {
            const int qx = min(max(x + dx * step, 0), w - 1), qy = min(max(y + dy * step, 0), h - 1);
            const int q = qy * w + qx;
            const float4 g = guide[q];
            float wt = k[abs(dx)] * k[abs(dy)];
            if (ids)
            {
                // Only this pixel's main object counts; a neighbour it only partly covers is a mix of two
                // objects' light, so it counts for much less.
                const float4 qi = ids[q];
                const float cover = fabsf(qi.x - id0) < 0.25f ? qi.y : fabsf(qi.z - id0) < 0.25f ? qi.w : 0.0f;
                if (cover <= 0.0f)
                    continue;
                wt *= cover * cover;
            }
            if (normals)
            {
                const float nd = fmaxf(g.x * g0.x + g.y * g0.y + g.z * g0.z, 0.0f);
                const float n4 = nd * nd * nd * nd;
                wt *= n4 * n4 * n4 * n4; // ^16: a few degrees apart already counts much less
            }
            const float z0 = fmaxf(g0.w, 1e-3f);
            wt *= __expf(-fabsf(g.w - g0.w) / (0.02f * z0 * step + 1e-3f));
            acc = acc + src[q] * wt;
            wsum += wt;
        }
    dst[i] = wsum > 0.0f ? acc * (1.0f / wsum) : src[i];
}

// The edge-aware blur at any size: rounds 0..n-1 kept; blur after k rounds ~ sqrt((4^k - 1) / 3).
struct Stack
{
    const float4* p[9];
    int count;
};

__device__ float stackSigma(int k) { return sqrtf((float((1 << (2 * k))) - 1.0f) / 3.0f); }

__device__ float4 stackAt(const Stack& s, int x, int y, int w, float sigma)
{
    int k = 0;
    while (k + 1 < s.count && stackSigma(k + 1) < sigma)
        ++k;
    if (k + 1 >= s.count)
        return s.p[k][y * w + x];
    const float t = fminf(fmaxf((sigma - stackSigma(k)) / (stackSigma(k + 1) - stackSigma(k)), 0.f), 1.f);
    return s.p[k][y * w + x] * (1 - t) + s.p[k + 1][y * w + x] * t;
}

enum Blend
{
    BAdd,
    BScreen,
    BMultiply,
    BSoftLight,
    BOverlay,
    BNormal
};

__device__ float blendChannel(int mode, float b, float l)
{
    switch (mode)
    {
    case BAdd: return b + l;
    case BScreen: return b + l - fminf(fmaxf(b, 0.f), 1.f) * fminf(fmaxf(l, 0.f), 1.f);
    case BMultiply: return b * l;
    case BSoftLight:
    {
        const float bc = fminf(fmaxf(b, 0.f), 1.f), lc = fminf(fmaxf(l, 0.f), 1.f);
        const float d = bc <= 0.25f ? ((16 * bc - 12) * bc + 4) * bc : sqrtf(bc);
        const float r = lc <= 0.5f ? bc - (1 - 2 * lc) * bc * (1 - bc) : bc + (2 * lc - 1) * (d - bc);
        return r + (b - bc);
    }
    case BOverlay:
    {
        const float bc = fminf(fmaxf(b, 0.f), 1.f), lc = fminf(fmaxf(l, 0.f), 1.f);
        const float r = bc <= 0.5f ? 2 * bc * lc : 1 - 2 * (1 - bc) * (1 - lc);
        return r + (b - bc);
    }
    default: return l;
    }
}

constexpr int kMaxPassIds = 64;

struct PassFx
{
    float blur, depthBlur, distanceBlur, chroma, dispersion, bendBlur, bumpFollow;
    bool pureBump; // the relief map is bumps only (smooth normals were there): no ring average needed
    float power; // the layer was raised to this before blurring (highlights kept): undone after sampling
    bool weighted; // the layer is colour x weight with the weight in .w (hold strength): divided after sampling
    float medianDepth, medianDist;
    int mode;
    float amount;
    bool light, edge;
    float3 camRight, camUp;
    // Which objects the pass changes: none listed = all; else only those, or all but those.
    int idCount;
    bool idExclude;
    float idList[kMaxPassIds];
};

__device__ __forceinline__ float signedPow(float v, float p) { return v >= 0.0f ? powf(v, p) : -powf(-v, p); }

__global__ void kPower(float4* img, float p, int w, int h)
{
    BV_PIXEL
    img[i] = make_float4(signedPow(img[i].x, p), signedPow(img[i].y, p), signedPow(img[i].z, p), img[i].w);
}

// "Hold strength": colour x weight, weight in .w; the weight = reflection strength ^ (2 x hold).
__global__ void kWeigh(float4* img, const float4* strength, float hold, int w, int h)
{
    BV_PIXEL
    const float wt = powf(fminf(fmaxf(strength[i].x, 0.02f), 1.0f), 2.0f * hold);
    img[i] = make_float4(img[i].x * wt, img[i].y * wt, img[i].z * wt, wt);
}

__global__ void kClampPositive(float4* img, int w, int h)
{
    BV_PIXEL
    img[i] = make_float4(fmaxf(img[i].x, 0.0f), fmaxf(img[i].y, 0.0f), fmaxf(img[i].z, 0.0f), img[i].w);
}

// The blurred layer at a point; with `bend` (pixels) smeared along it, staying inside the object.
__device__ float4 passSample(const Mip& layer, const Stack& edge, const PassFx& f, const float4* allIds, float id, float px,
                             float py, float sigma, float2 bend, int w, int h)
{
    if (bend.x == 0.0f && bend.y == 0.0f)
        return f.edge ? stackAt(edge, min(max(int(px + 0.5f), 0), w - 1), min(max(int(py + 0.5f), 0), h - 1), w, sigma)
                      : mipBlur(layer, px, py, sigma);
    float4 sum = make_float4(0, 0, 0, 0);
    float weights = 0.0f;
    for (int k = -4; k <= 4; ++k)
    {
        const float t = 0.25f * k;
        const float qx = px + bend.x * t, qy = py + bend.y * t;
        const int ix = min(max(int(qx + 0.5f), 0), w - 1), iy = min(max(int(qy + 0.5f), 0), h - 1);
        if (k != 0 && allIds && fabsf(allIds[iy * w + ix].x - id) > 0.25f)
            continue; // another object: not what this glass shows
        const float wt = expf(-2.0f * t * t);
        sum = sum + (f.edge ? stackAt(edge, ix, iy, w, sigma) : mipBlur(layer, qx, qy, sigma)) * wt;
        weights += wt;
    }
    return sum * (1.0f / weights);
}

// passSample, with the "highlights kept" power undone.
__device__ float4 passLight(const Mip& layer, const Stack& edge, const PassFx& f, const float4* allIds, float id, float px,
                            float py, float sigma, float2 bend, int w, int h)
{
    float4 v = passSample(layer, edge, f, allIds, id, px, py, sigma, bend, w, h);
    if (f.weighted)
    {
        const float k = 1.0f / fmaxf(v.w, 1e-12f);
        v = make_float4(v.x * k, v.y * k, v.z * k, 1.0f);
    }
    if (f.power == 1.0f)
        return v;
    const float inv = 1.0f / f.power;
    return make_float4(signedPow(v.x, inv), signedPow(v.y, inv), signedPow(v.z, inv), v.w);
}

// How much the surface bulges towards the camera at a pixel, from the normals `r` pixels apart:
// positive on the tops of bumps and outward curves, negative in hollows.
__device__ float bulge(const float4* guide, int x, int y, int r, float3 right, float3 up, int w, int h)
{
    const float4 c = guide[y * w + x];
    if (c.w <= 0.0f)
        return 0.0f;
    const int xs[4] = {min(x + r, w - 1), max(x - r, 0), x, x};
    const int ys[4] = {y, y, max(y - r, 0), min(y + r, h - 1)};
    float v[4];
    bool ok[4];
    for (int k = 0; k < 4; ++k)
    {
        const float4 n = guide[ys[k] * w + xs[k]];
        ok[k] = n.w > 0.0f && fabsf(n.w - c.w) <= 0.05f * c.w; // not the background or another surface
        v[k] = k < 2 ? n.x * right.x + n.y * right.y + n.z * right.z : n.x * up.x + n.y * up.y + n.z * up.z;
    }
    // (A direction that runs off the surface counts nothing: no outlines at edges.)
    return 0.5f * ((ok[0] && ok[1] ? v[0] - v[1] : 0.0f) + (ok[2] && ok[3] ? v[2] - v[3] : 0.0f));
}

// The relief map for "follow bumps": x = bulge (fine + a little broader), w = 1 on a surface.
__global__ void kRelief(const float4* guide, float4* out, float3 right, float3 up, int w, int h)
{
    BV_PIXEL
    const float b = bulge(guide, x, y, 1, right, up, w, h) + bulge(guide, x, y, 4, right, up, w, h);
    out[i] = make_float4(b, 0.0f, 0.0f, guide[i].w > 0.0f ? 1.0f : 0.0f);
}

// The same from the bumps alone: the bulge of the bumped normals minus the bulge of the normals without
// bump maps (the Normals (No Bump) pass), each only between pixels of the same object. The mesh's own
// bevels, curves and the edges between objects (decals on a surface) cancel out.
__device__ float3 unitDir(float4 v)
{
    const float l = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
    return l > 0.0f ? make_float3(v.x / l, v.y / l, v.z / l) : make_float3(0.0f, 0.0f, 0.0f);
}

__device__ float bumpBulge(const float4* guide, const float4* smooth, const float4* ids, int x, int y, int r, float3 right,
                           float3 up, int w, int h)
{
    const int c = y * w + x;
    const float4 g0 = guide[c];
    const int xs[4] = {min(x + r, w - 1), max(x - r, 0), x, x};
    const int ys[4] = {y, y, max(y - r, 0), min(y + r, h - 1)};
    float vb[4], vs[4];
    bool ok[4];
    for (int k = 0; k < 4; ++k)
    {
        const int q = ys[k] * w + xs[k];
        const float4 g = guide[q];
        ok[k] = g.w > 0.0f && fabsf(g.w - g0.w) <= 0.05f * g0.w && (!ids || fabsf(ids[q].x - ids[c].x) < 0.25f);
        const float3 nb = make_float3(g.x, g.y, g.z);
        float3 ns = unitDir(smooth[q]);
        if (ns.x * nb.x + ns.y * nb.y + ns.z * nb.z < 0.0f)
            ns = make_float3(-ns.x, -ns.y, -ns.z); // (faced like the bumped guide)
        const float3 axis = k < 2 ? right : up;
        vb[k] = nb.x * axis.x + nb.y * axis.y + nb.z * axis.z;
        vs[k] = ns.x * axis.x + ns.y * axis.y + ns.z * axis.z;
    }
    const float bx = ok[0] && ok[1] ? (vb[0] - vb[1]) - (vs[0] - vs[1]) : 0.0f;
    const float by = ok[2] && ok[3] ? (vb[2] - vb[3]) - (vs[2] - vs[3]) : 0.0f;
    return 0.5f * (bx + by);
}

__global__ void kBumpRelief(const float4* guide, const float4* smooth, const float4* ids, float4* out, float3 right,
                            float3 up, int w, int h)
{
    BV_PIXEL
    if (guide[i].w <= 0.0f)
    {
        out[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const float b = bumpBulge(guide, smooth, ids, x, y, 1, right, up, w, h) + bumpBulge(guide, smooth, ids, x, y, 4, right, up, w, h);
    out[i] = make_float4(b, 0.0f, 0.0f, 1.0f);
}

// Spread: a soft "grow" of the highlights. Only light that stands out above its surroundings spreads
// (the pass minus its local average at the spread's size: a mirror reflecting an even sky doesn't wash
// out, a hot spot does). Each pixel takes the brightest of its neighbours' highlights, each dimmed by a
// bell over the distance (sigma px), so the light pushes outward at full strength and the source stays
// as it was. Done across, then down (the bell is the product of the two). edge: only from the same object.
__device__ __forceinline__ float lumOf(float4 v) { return 0.2126f * v.x + 0.7152f * v.y + 0.0722f * v.z; }

// The local average (a bell blur across or down; same object only when edge).
__global__ void kBellLine(const float4* src, float4* dst, const float4* ids, float sigma, bool edge, bool across, int w,
                          int h)
{
    BV_PIXEL
    const int reach = min(int(ceilf(2.5f * sigma)), 160);
    const float idc = ids ? ids[i].x : 0.0f;
    const float k = -0.5f / (sigma * sigma);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float wsum = 0.0f;
    for (int d = -reach; d <= reach; ++d)
    {
        const int qx = across ? x + d : x, qy = across ? y : y + d;
        if (qx < 0 || qy < 0 || qx >= w || qy >= h)
            continue;
        const int q = qy * w + qx;
        if (edge && ids && fabsf(ids[q].x - idc) > 0.25f)
            continue;
        const float g = __expf(k * float(d * d));
        const float4 v = src[q];
        sum = make_float4(sum.x + v.x * g, sum.y + v.y * g, sum.z + v.z * g, 0.0f);
        wsum += g;
    }
    const float inv = wsum > 0.0f ? 1.0f / wsum : 0.0f;
    dst[i] = make_float4(sum.x * inv, sum.y * inv, sum.z * inv, src[i].w);
}

__device__ __forceinline__ float4 standsOut(float4 v, float4 mean)
{
    return make_float4(fmaxf(v.x - mean.x, 0.0f), fmaxf(v.y - mean.y, 0.0f), fmaxf(v.z - mean.z, 0.0f), 0.0f);
}

// The spread runs on brightness squeezed into 0..1 (x / (1 + x)) and is expanded back after: a sun glint
// hundreds of times white then spreads as far as a plain highlight, not over the whole picture.
__device__ __forceinline__ float4 squeeze(float4 v)
{
    return make_float4(v.x / (1.0f + v.x), v.y / (1.0f + v.y), v.z / (1.0f + v.z), 0.0f);
}
__device__ __forceinline__ float unsqueeze(float c) { return c / fmaxf(1.0f - c, 1e-4f); }

// across: from the layer and its local average; down: from the across result, and writes what the spread
// adds over this pixel's own highlight (the light to add).
__global__ void kSpread(const float4* src, const float4* mean, const float4* layer, float4* dst, const float4* ids,
                        float sigma, bool edge, bool across, int w, int h)
{
    BV_PIXEL
    const int reach = min(int(ceilf(2.5f * sigma)), 160);
    const float idc = ids ? ids[i].x : 0.0f;
    auto value = [&](int q) { return across ? squeeze(standsOut(src[q], mean[q])) : src[q]; };
    float4 best = value(i);
    float bestL = lumOf(best);
    const float k = -0.5f / (sigma * sigma);
    for (int d = -reach; d <= reach; ++d)
    {
        if (d == 0)
            continue;
        const int qx = across ? x + d : x, qy = across ? y : y + d;
        if (qx < 0 || qy < 0 || qx >= w || qy >= h)
            continue;
        const int q = qy * w + qx;
        if (edge && ids && fabsf(ids[q].x - idc) > 0.25f)
            continue;
        const float g = __expf(k * float(d * d));
        const float4 v = value(q);
        const float l = lumOf(v) * g;
        if (l > bestL)
        {
            bestL = l;
            best = make_float4(v.x * g, v.y * g, v.z * g, 0.0f);
        }
    }
    if (!across)
    {
        const float4 own = standsOut(layer[i], mean[i]);
        best = make_float4(fmaxf(unsqueeze(best.x) - own.x, 0.0f), fmaxf(unsqueeze(best.y) - own.y, 0.0f),
                           fmaxf(unsqueeze(best.z) - own.z, 0.0f), 0.0f);
    }
    dst[i] = best;
}

// One pass as a comp layer: blurred (by depth, by ray distance, along the refraction's bend;
// edge-aware or not), red / blue split (lens chroma, and dispersion by how deep the light went),
// shaped by the surface's relief, blended in.
__global__ void kComposite(float4* img, const float4* original, Mip layer, Stack edge, const float4* guide,
                           const float4* ids, const float4* allIds, const float4* dist, const float4* vec, const float4* relief,
                           const float4* spread, PassFx f, int w, int h)
{
    BV_PIXEL
    // The pixel's two objects and how much of it each covers; for a group's pass, only the part
    // covered by the group's objects is changed (smooth group edges).
    const float4 objects = allIds ? allIds[i] : make_float4(0.0f, 1.0f, 0.0f, 0.0f);
    float partA = objects.y, partB = objects.w;
    if (f.idCount > 0)
    {
        bool listedA = false, listedB = false;
        for (int k = 0; k < f.idCount; ++k)
        {
            listedA = listedA || fabsf(f.idList[k] - objects.x) < 0.25f;
            listedB = listedB || fabsf(f.idList[k] - objects.z) < 0.25f;
        }
        if (listedA == f.idExclude)
            partA = 0.0f;
        if (listedB == f.idExclude)
            partB = 0.0f;
        if (partA + partB <= 0.0f)
            return;
    }
    const float4 g = guide[i];
    float sigma = 0.5f * f.blur;
    if (f.depthBlur > 0.0f)
        sigma += 0.5f * f.depthBlur * (g.w > 0.0f ? fminf(g.w / f.medianDepth, 4.0f) : 4.0f);
    const float d = dist ? dist[i].x : 0.0f;
    if (dist && f.distanceBlur > 0.0f)
        sigma += 0.5f * f.distanceBlur * fminf(d / f.medianDist, 4.0f);
    // Refractions: smear along the bend (image y runs down, the vector's y up).
    float2 bend = make_float2(0.0f, 0.0f);
    if (vec && f.bendBlur > 0.0f)
    {
        bend = make_float2(vec[i].x * f.bendBlur, -vec[i].y * f.bendBlur);
        const float len = sqrtf(bend.x * bend.x + bend.y * bend.y), longest = 0.15f * float(h);
        if (len > longest)
            bend = make_float2(bend.x * longest / len, bend.y * longest / len);
        if (len < 0.5f || !isfinite(len))
            bend = make_float2(0.0f, 0.0f);
        else
            sigma += fminf(0.125f * fminf(len, longest), 8.0f); // fills between the taps
    }
    const float id = allIds ? allIds[i].x : 0.0f;
    float4 l = passLight(layer, edge, f, allIds, id, float(x), float(y), sigma, bend, w, h);
    // Red / blue displacement: lens chroma (radial) and dispersion (along the surface's screen normal).
    float2 off = make_float2(0.0f, 0.0f);
    if (f.chroma != 0.0f)
    {
        const float cx = 0.5f * (w - 1), cy = 0.5f * (h - 1), k = f.chroma / sqrtf(cx * cx + cy * cy);
        off = make_float2((x - cx) * k, (y - cy) * k);
    }
    if (dist && f.dispersion != 0.0f)
    {
        const float sx = g.x * f.camRight.x + g.y * f.camRight.y + g.z * f.camRight.z;
        const float sy = -(g.x * f.camUp.x + g.y * f.camUp.y + g.z * f.camUp.z);
        const float len = sqrtf(sx * sx + sy * sy);
        if (len > 1e-3f)
        {
            const float amt = f.dispersion * fminf(d / f.medianDist, 4.0f) / len;
            off = make_float2(off.x + sx * amt, off.y + sy * amt);
        }
    }
    if (off.x != 0.0f || off.y != 0.0f)
    {
        const int rx = min(max(int(x - off.x + 0.5f), 0), w - 1), ry = min(max(int(y - off.y + 0.5f), 0), h - 1);
        const int bx = min(max(int(x + off.x + 0.5f), 0), w - 1), by = min(max(int(y + off.y + 0.5f), 0), h - 1);
        const bool sameR = !ids || fabsf(ids[ry * w + rx].x - (ids ? ids[i].x : 0.0f)) < 0.25f;
        const bool sameB = !ids || fabsf(ids[by * w + bx].x - (ids ? ids[i].x : 0.0f)) < 0.25f;
        if (sameR)
            l.x = passLight(layer, edge, f, allIds, id, x - off.x, y - off.y, sigma, bend, w, h).x;
        if (sameB)
            l.z = passLight(layer, edge, f, allIds, id, x + off.x, y + off.y, sigma, bend, w, h).z;
    }
    // An edge pixel is part a second object: that part gets the second object's blurred light, read
    // from the nearest pixel that is mostly that object. (Without this the edge pixel took the main
    // object's blur whole: stair steps along every outline.)
    float strength = 1.0f;
    if (allIds)
    {
        float4 lA = l, lB = l;
        if (objects.w > 0.02f && sigma > 0.3f)
        {
            // Both objects' light comes from the nearest pixel that is mostly that object (the same
            // way for the main and the second one: where they share a pixel half and half, which one
            // is "main" flips from pixel to pixel, and treating them differently drew a dotted line).
            int ax = x, ay = y, bx = -1, by = -1;
            float bestA = objects.y, bestB = 0.5f;
            for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx)
                {
                    const int qx = x + dx, qy = y + dy;
                    if (qx < 0 || qy < 0 || qx >= w || qy >= h)
                        continue;
                    const float4 q = allIds[qy * w + qx];
                    const float near = 0.02f * float(dx * dx + dy * dy);
                    if (fabsf(q.x - objects.x) < 0.25f && q.y - near > bestA)
                    {
                        bestA = q.y - near;
                        ax = qx;
                        ay = qy;
                    }
                    if (fabsf(q.x - objects.z) < 0.25f && q.y - near > bestB)
                    {
                        bestB = q.y - near;
                        bx = qx;
                        by = qy;
                    }
                }
            const float2 none = make_float2(0.0f, 0.0f);
            if (ax != x || ay != y)
                lA = passLight(layer, edge, f, allIds, objects.x, float(ax), float(ay), sigma, none, w, h);
            if (bx >= 0)
                lB = passLight(layer, edge, f, allIds, objects.z, float(bx), float(by), sigma, none, w, h);
        }
        const float mix = fminf(sigma / 1.5f, 1.0f); // (no blur: the pixel as rendered)
        const float both = fmaxf(partA + partB, 1e-6f);
        const float4 composite = (lA * partA + lB * partB) * (1.0f / both);
        l = l * (1.0f - mix) + composite * mix;
        strength = fminf(both / fmaxf(objects.y + objects.w, 1e-6f), 1.0f);
    }
    // Follow Bumps: brighter on the tops of the bumps, darker in the hollows.
    bool haveBump = false;
    float b = 0.0f;
    if (relief && f.bumpFollow > 0.0f && relief[i].w > 0.0f)
    {
        haveBump = true;
        b = relief[i].x;
        if (!f.pureBump)
        {
            // (No smooth normals: the bulge here against the average around it, two rings of taps on the
            // same object, so the plain curve of a tube or ball changes nothing.)
            float sum = relief[i].x, count = 1.0f;
            for (int k = 0; k < 16; ++k)
            {
                const float a = 0.3927f * k + 0.37f, rad = k & 1 ? 26.0f : 11.0f;
                const int qx = x + int(cosf(a) * rad), qy = y + int(sinf(a) * rad);
                if (qx < 0 || qy < 0 || qx >= w || qy >= h)
                    continue;
                const float4 q = relief[qy * w + qx];
                if (q.w <= 0.0f || (allIds && fabsf(allIds[qy * w + qx].x - id) > 0.25f))
                    continue;
                sum += q.x;
                count += 1.0f;
            }
            b = relief[i].x - sum / count;
        }
    }
    // Spread: what the grown highlights add here, kept off the hollows of the bumps when Follow Bumps is on.
    float4 extra = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (spread)
    {
        const float4 s = spread[i];
        const float keep = haveBump ? fminf(fmaxf(1.0f + f.bumpFollow * 6.0f * b, 0.0f), 1.0f) : 1.0f;
        extra = make_float4(s.x * keep, s.y * keep, s.z * keep, 0.0f);
    }
    if (haveBump)
    {
        const float k = fminf(fmaxf(1.0f + f.bumpFollow * 6.0f * b, 0.0f), 3.0f);
        l = make_float4(l.x * k, l.y * k, l.z * k, l.w);
    }
    l = make_float4(l.x + extra.x, l.y + extra.y, l.z + extra.z, l.w);
    const int mode = f.mode;
    const float amount = f.amount;
    const bool light = f.light;
    const float4 o = img[i], org = original[i];
    float4 r = o;
    const float bc[3] = {light ? o.x - org.x : o.x, light ? o.y - org.y : o.y, light ? o.z - org.z : o.z};
    const float lc[3] = {l.x, l.y, l.z};
    float res[3];
    for (int c = 0; c < 3; ++c)
        res[c] = mode == BAdd ? bc[c] + amount * lc[c] : bc[c] + amount * (blendChannel(mode, bc[c], lc[c]) - bc[c]);
    r.x = o.x + (res[0] - o.x) * strength;
    r.y = o.y + (res[1] - o.y) * strength;
    r.z = o.z + (res[2] - o.z) * strength;
    img[i] = r;
}

__global__ void kAddInto(float4* dst, const float4* add, int w, int h)
{
    BV_PIXEL
    const float4 a = add[i], d = dst[i];
    dst[i] = make_float4(d.x + a.x, d.y + a.y, d.z + a.z, d.w);
}

// "Bump Only" view: what Follow Bumps multiplies a pass by at strength 1, halved: grey 0.5 = flat,
// brighter = bump tops, black = hollows the light is cut out of. Background black.
__global__ void kReliefView(const float4* relief, const float4* ids, float4* out, bool ring, int w, int h)
{
    BV_PIXEL
    if (relief[i].w <= 0.0f)
    {
        out[i] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }
    float b = relief[i].x;
    if (ring)
    {
        const float id = ids ? ids[i].x : 0.0f;
        float sum = b, count = 1.0f;
        for (int k = 0; k < 16; ++k)
        {
            const float a = 0.3927f * k + 0.37f, rad = k & 1 ? 26.0f : 11.0f;
            const int qx = x + int(cosf(a) * rad), qy = y + int(sinf(a) * rad);
            if (qx < 0 || qy < 0 || qx >= w || qy >= h)
                continue;
            const float4 q = relief[qy * w + qx];
            if (q.w <= 0.0f || (ids && fabsf(ids[qy * w + qx].x - id) > 0.25f))
                continue;
            sum += q.x;
            count += 1.0f;
        }
        b -= sum / count;
    }
    const float v = 0.5f * fminf(fmaxf(1.0f + 6.0f * b, 0.0f), 2.0f);
    out[i] = make_float4(v, v, v, 1.0f);
}

__global__ void kScale(float4* img, float3 k, int w, int h)
{
    BV_PIXEL
    img[i] = make_float4(img[i].x * k.x, img[i].y * k.y, img[i].z * k.z, img[i].w);
}

// Lens blur from the Depth pass: every pixel gathers the bokeh discs (or polygons) of the pixels
// around it whose blur reaches it. Bright spots can be boosted into visible bokeh.
__global__ void kBokeh(const float4* src, Mip pre, const float4* depth, float4* dst, float focus, float strength,
                       float maxBlur, int blades, float rotation, float boost, float boostThreshold, int w, int h)
{
    BV_PIXEL
    auto coc = [&](int j) {
        const float z = depth[j].w;
        return z > 0.0f ? fminf(strength * fabsf(1.0f - focus / z), maxBlur) : maxBlur;
    };
    const float r = coc(i);
    if (r < 0.5f)
    {
        dst[i] = src[i];
        return;
    }
    // Enough samples to cover the disc, each read from a copy blurred by the gap between samples
    // (no dotted rings), the spiral turned per pixel (no pattern).
    const int n = min(256, max(24, int(r * r * 0.5f)));
    const float spacing = r * 1.7f / sqrtf(float(n));
    uint32_t hsh = uint32_t(i) * 747796405u + 2891336453u;
    hsh = ((hsh >> ((hsh >> 28u) + 4u)) ^ hsh) * 277803737u;
    const float spin = float((hsh >> 22u) ^ hsh) * (6.2831853f / 4294967296.0f);
    float4 acc = make_float4(0, 0, 0, 0);
    float wsum = 0.0f;
    const float golden = 2.39996323f;
    for (int k = 0; k < n; ++k)
    {
        // Spiral points over the unit disc, squeezed into a polygon for bladed apertures.
        const float t = (k + 0.5f) / n;
        float rad = sqrtf(t);
        const float a = k * golden + spin;
        if (blades >= 3)
        {
            const float seg = 6.2831853f / blades;
            const float ang = a - rotation;
            const float local = ang - seg * floorf(ang / seg + 0.5f);
            rad *= cosf(3.14159265f / blades) / cosf(local);
        }
        const float sx = x + cosf(a) * rad * r, sy = y + sinf(a) * rad * r;
        const int jx = min(max(int(sx + 0.5f), 0), w - 1), jy = min(max(int(sy + 0.5f), 0), h - 1);
        const int j = jy * w + jx;
        const float dist = rad * r;
        // The sample counts if its own blur reaches this pixel (keeps sharp things from smearing).
        float wt = fminf(fmaxf(coc(j) - dist + 1.0f, 0.0f), 1.0f);
        const float4 c = mipBlur(pre, sx, sy, spacing * 0.5f);
        if (boost > 0.0f)
            wt *= 1.0f + boost * fmaxf(lum(c) - boostThreshold, 0.0f);
        acc = acc + c * wt;
        wsum += wt;
    }
    dst[i] = wsum > 0.0f ? acc * (1.0f / wsum) : src[i];
    dst[i].w = src[i].w;
}

__global__ void kMotion(const float4* src, const float4* mv, float4* dst, bool raw, float maxPx, float shutter, int samples,
                        int w, int h)
{
    BV_PIXEL
    float vx = mv[i].x, vy = mv[i].y;
    if (!raw)
    {
        vx = (vx - 0.5f) * 2.0f * maxPx;
        vy = (vy - 0.5f) * 2.0f * maxPx;
    }
    vx *= shutter;
    vy *= -shutter;
    float4 acc = make_float4(0, 0, 0, 0);
    for (int k = 0; k < samples; ++k)
    {
        const float t = (k + 0.5f) / samples - 0.5f;
        acc = acc + bilinear(src, w, h, x + vx * t, y + vy * t);
    }
    dst[i] = acc * (1.0f / samples);
    dst[i].w = src[i].w;
}

// Diffusion / glow source: what scatters. mode 0 all, 1 above threshold (soft knee), 2 glow mask.
__global__ void kSource(const float4* src, float4* dst, int mode, float threshold, float softness, float3 tint, int w, int h)
{
    BV_PIXEL
    float4 c = src[i];
    const float l = lum(c);
    float k = 1.0f;
    if (mode == 1)
    {
        const float knee = 0.1f * fmaxf(threshold, 1e-3f);
        const float t = fminf(fmaxf((l - threshold + knee) / (2 * knee), 0.f), 1.f);
        k = l > 0.0f ? t * fmaxf(l - threshold, 0.0f) / l : 0.0f;
    }
    else if (mode == 2)
    {
        const float soft = fmaxf(threshold * softness, 1e-3f);
        k = fminf(fmaxf((l - threshold + soft) / (2 * soft), 0.f), 1.f);
    }
    dst[i] = make_float4(c.x * k * tint.x, c.y * k * tint.y, c.z * k * tint.z, c.w);
}

struct Octaves
{
    float sigma[kMaxLevels], weight[kMaxLevels];
    int count;
};

// img += intensity * scatter(source)   (energyFrom: also take intensity * source away, Camera Accurate)
__global__ void kScatterAdd(float4* img, const float4* source, Mip mip, Octaves oct, float intensity, bool energy, int w, int h)
{
    BV_PIXEL
    float4 s = make_float4(0, 0, 0, 0);
    for (int k = 0; k < oct.count; ++k)
        s = s + mipBlur(mip, float(x), float(y), oct.sigma[k]) * oct.weight[k];
    float4 o = img[i];
    float4 add = s * intensity;
    if (energy)
        add = add - source[i] * intensity;
    o.x += add.x;
    o.y += add.y;
    o.z += add.z;
    img[i] = o;
}

__global__ void kChroma(const float4* src, float4* dst, float pixels, int w, int h)
{
    BV_PIXEL
    const float cx = 0.5f * (w - 1), cy = 0.5f * (h - 1), k = pixels / sqrtf(cx * cx + cy * cy);
    float4 c = src[i];
    c.x = bilinear(src, w, h, cx + (x - cx) * (1 - k), cy + (y - cy) * (1 - k)).x;
    c.z = bilinear(src, w, h, cx + (x - cx) * (1 + k), cy + (y - cy) * (1 + k)).z;
    dst[i] = c;
}

struct GradeParams
{
    int on;
    float3 wb;
    float contrast, saturation, highlights, shadows;
    float inBlack, inWhite, gamma, outBlack, outWhite;
    const float* curve; // 256 entries on display values, or null
    int vignette;
    float vigAmount, vigSoftness;
};

__device__ float toDisplay(float v) { return v > 0.0f ? (v <= 1.0f ? powf(v, 1.0f / 2.2f) : 1.0f + (v - 1.0f) / 2.2f) : 0.0f; }
__device__ float toLinear(float e) { return e > 0.0f ? (e <= 1.0f ? powf(e, 2.2f) : 1.0f + (e - 1.0f) * 2.2f) : 0.0f; }

__global__ void kGrade(const float4* src, float4* dst, GradeParams g, int w, int h)
{
    BV_PIXEL
    float4 c = src[i];
    float v[3] = {c.x, c.y, c.z};
    if (g.on)
    {
        for (int k = 0; k < 3; ++k)
            v[k] *= (&g.wb.x)[k];
        // contrast around mid grey (in stops), saturation, highlights / shadows
        for (int k = 0; k < 3; ++k)
            if (v[k] > 0.0f)
                v[k] = 0.18f * powf(v[k] / 0.18f, g.contrast);
        const float l = 0.2126f * v[0] + 0.7152f * v[1] + 0.0722f * v[2];
        for (int k = 0; k < 3; ++k)
            v[k] = l + (v[k] - l) * g.saturation;
        const float d = toDisplay(l);
        const float hi = fminf(fmaxf((d - 0.5f) / 0.5f, 0.f), 1.f), lo = fminf(fmaxf((0.5f - d) / 0.5f, 0.f), 1.f);
        const float gain = exp2f(g.highlights * hi * hi + g.shadows * lo * lo);
        for (int k = 0; k < 3; ++k)
            v[k] *= gain;
        // levels and the curve on display values
        for (int k = 0; k < 3; ++k)
        {
            float e = toDisplay(fmaxf(v[k], 0.0f));
            e = (e - g.inBlack) / fmaxf(g.inWhite - g.inBlack, 1e-4f);
            e = e > 0.0f ? powf(e, 1.0f / fmaxf(g.gamma, 1e-3f)) : 0.0f;
            e = g.outBlack + e * (g.outWhite - g.outBlack);
            if (g.curve)
            {
                if (e <= 1.0f)
                {
                    const float p = fmaxf(e, 0.0f) * 255.0f;
                    const int a = min(int(p), 254);
                    e = g.curve[a] + (g.curve[a + 1] - g.curve[a]) * (p - a);
                }
                else
                    e = g.curve[255] + (e - 1.0f);
            }
            v[k] = toLinear(e);
        }
    }
    if (g.vignette && g.vigAmount != 0.0f)
    {
        const float cx = 0.5f * w, cy = 0.5f * h;
        const float r = sqrtf((x + 0.5f - cx) * (x + 0.5f - cx) + (y + 0.5f - cy) * (y + 0.5f - cy)) / sqrtf(cx * cx + cy * cy);
        const float soft = fminf(fmaxf(g.vigSoftness, 0.01f), 1.0f);
        const float t = fminf(fmaxf((r - (1.0f - soft)) / soft, 0.f), 1.f);
        const float k = 1.0f - g.vigAmount * t * t * (3 - 2 * t);
        for (int q = 0; q < 3; ++q)
            v[q] *= k;
    }
    dst[i] = make_float4(v[0], v[1], v[2], c.w);
}

// The Depth pass as a layer: 0 at `nearCm`, 1 at `farCm` and beyond (the background too), x tint.
__global__ void kDepthLayer(const float4* guide, const float4* counts, const float4* cover, float4* out, float nearCm,
                            float farCm, bool invert, bool envBlack, float3 tint, int w, int h)
{
    BV_PIXEL
    const float d = guide[i].w;
    float t = d > 0.0f ? fminf(fmaxf((d - nearCm) / fmaxf(farCm - nearCm, 1e-6f), 0.0f), 1.0f) : 1.0f;
    if (invert)
        t = 1.0f - t;
    // The background: far (white, or black when inverted), or black when asked. A pixel partly on an object
    // is that share of the object's value and the rest background.
    const float bg = (invert || envBlack) ? 0.0f : 1.0f;
    float share = d > 0.0f ? 1.0f : 0.0f;
    if (cover && counts && counts[i].w > 0.0f && d > 0.0f)
        share = fminf(fmaxf(cover[i].w / counts[i].w, 0.0f), 1.0f);
    t = share * t + (1.0f - share) * bg;
    out[i] = make_float4(t * tint.x, t * tint.y, t * tint.z, 1.0f);
}

int blendIndex(PostBlend b)
{
    switch (b)
    {
    case PostBlend::Screen: return BScreen;
    case PostBlend::Multiply: return BMultiply;
    case PostBlend::SoftLight: return BSoftLight;
    case PostBlend::Overlay: return BOverlay;
    case PostBlend::Normal: return BNormal;
    default: return BAdd;
    }
}

// Holy Diffusion's falloffs as octave weights (sum 1), sigmas from sigma0 down.
Octaves octavesFor(int falloff, float sigma0)
{
    Octaves o{};
    std::vector<float> s, wts;
    if (falloff == 0)
    {
        s = {sigma0};
        wts = {1.0f};
    }
    else if (falloff == 1)
    {
        const float w4[4] = {0.35f, 0.3f, 0.2f, 0.15f};
        for (int k = 0; k < 4; ++k)
        {
            s.push_back(sigma0 / float(1 << k));
            wts.push_back(w4[k]);
        }
    }
    else
    {
        const int n = std::min(kMaxLevels, 1 + std::max(0, int(std::floor(std::log2(std::max(sigma0, 1.0f))))));
        const float p = falloff == 3 ? 1.0f : falloff == 4 ? -1.0f : 0.0f;
        for (int k = 0; k < n; ++k)
        {
            s.push_back(sigma0 / float(1 << k));
            wts.push_back(std::pow(2.0f, -p * k));
        }
    }
    float sum = 0.0f;
    for (float v : wts)
        sum += v;
    o.count = int(s.size());
    for (int k = 0; k < o.count; ++k)
    {
        o.sigma[k] = s[size_t(k)];
        o.weight[k] = wts[size_t(k)] / sum;
    }
    return o;
}

// Monotone-ish curve through the points (Catmull-Rom, clamped), as 256 samples.
std::vector<float> curveLut(const std::vector<float>& pts)
{
    std::vector<std::pair<float, float>> p;
    for (size_t i = 0; i + 1 < pts.size(); i += 2)
        p.push_back({std::clamp(pts[i], 0.0f, 1.0f), pts[i + 1]});
    std::sort(p.begin(), p.end());
    if (p.empty() || p.front().first > 0.0f)
        p.insert(p.begin(), {0.0f, p.empty() ? 0.0f : p.front().second});
    if (p.back().first < 1.0f)
        p.push_back({1.0f, p.back().second});
    std::vector<float> lut(256);
    for (int i = 0; i < 256; ++i)
    {
        const float x = i / 255.0f;
        size_t k = 0;
        while (k + 2 < p.size() && p[k + 1].first < x)
            ++k;
        const auto& a = p[k];
        const auto& b = p[k + 1];
        const float span = std::max(b.first - a.first, 1e-5f);
        const float t = std::clamp((x - a.first) / span, 0.0f, 1.0f);
        const float m0 = k > 0 ? (b.second - p[k - 1].second) / std::max(b.first - p[k - 1].first, 1e-5f) * span
                               : b.second - a.second;
        const float m1 = k + 2 < p.size() ? (p[k + 2].second - a.second) / std::max(p[k + 2].first - a.first, 1e-5f) * span
                                          : b.second - a.second;
        const float t2 = t * t, t3 = t2 * t;
        lut[size_t(i)] = (2 * t3 - 3 * t2 + 1) * a.second + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * b.second +
                         (t3 - t2) * m1;
    }
    return lut;
}

} // namespace

struct PostFxGpu::Impl
{
    Buf img, tmp, tmp2, original, layer, source, guide, ids, dist, motion, vec, relief, smooth, spread, spreadTmp, spreadMean;
    Buf levels[kMaxLevels], blurTmp, edgeBufs[9];
    float* curve = nullptr;
    std::vector<float> curveKey;

    ~Impl()
    {
        if (curve)
            cudaFree(curve);
    }

    // Median of channel `c` (x or w) over pixels where it's > 0, from a small copy.
    float median(const float4* img, int w, int h, int c, float fallback, cudaStream_t st)
    {
        Mip dm = pyramid(img, w, h, float(w) / 32.0f, st);
        const int l = dm.count - 1;
        std::vector<float4> small(size_t(dm.w[l]) * dm.h[l]);
        check(cudaMemcpyAsync(small.data(), dm.p[l], small.size() * sizeof(float4), cudaMemcpyDeviceToHost, st), "median");
        check(cudaStreamSynchronize(st), "sync");
        std::vector<float> v;
        for (const float4& q : small)
        {
            const float x = c == 3 ? q.w : q.x;
            if (x > 0.0f)
                v.push_back(x);
        }
        if (v.empty())
            return fallback;
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return std::max(v[v.size() / 2], 1e-3f);
    }

    // Edge-aware blur rounds of `src` until their blur reaches `sigma` (round 0 = src).
    Stack edgeStack(const float4* src, const float4* guide, const float4* ids, int w, int h, float sigma, bool normals,
                    cudaStream_t st)
    {
        Stack s{};
        s.p[0] = src;
        s.count = 1;
        const dim3 block(16, 16), grid((w + 15) / 16, (h + 15) / 16);
        auto sig = [](int k) { return std::sqrt((float(1 << (2 * k)) - 1.0f) / 3.0f); };
        while (s.count < 9 && sig(s.count - 1) < sigma)
        {
            float4* dst = edgeBufs[s.count].need(size_t(w) * h);
            kAtrous<<<grid, block, 0, st>>>(s.p[s.count - 1], dst, guide, ids, 1 << (s.count - 1), normals, w, h);
            s.p[s.count] = dst;
            ++s.count;
        }
        return s;
    }

    // Builds the pyramid of `src` (level 0 = src itself) up to the level whose blur reaches `sigma`.
    Mip pyramid(const float4* src, int w, int h, float sigma, cudaStream_t st)
    {
        Mip m{};
        m.p[0] = src;
        m.w[0] = w;
        m.h[0] = h;
        m.count = 1;
        const dim3 block(16, 16);
        while (m.count < kMaxLevels && kLevelSigma * float(1 << (m.count - 1)) < sigma && m.w[m.count - 1] > 2 &&
               m.h[m.count - 1] > 2)
        {
            const int k = m.count;
            const int lw = std::max(1, m.w[k - 1] / 2), lh = std::max(1, m.h[k - 1] / 2);
            float4* dst = levels[k].need(size_t(lw) * lh);
            float4* t = blurTmp.need(size_t(lw) * lh);
            const dim3 grid((lw + 15) / 16, (lh + 15) / 16);
            kDown<<<grid, block, 0, st>>>(m.p[k - 1], m.w[k - 1], m.h[k - 1], dst, lw, lh);
            kBlur1<<<grid, block, 0, st>>>(dst, t, lw, lh, 1, 0);
            kBlur1<<<grid, block, 0, st>>>(t, dst, lw, lh, 0, 1);
            m.p[k] = dst;
            m.w[k] = lw;
            m.h[k] = lh;
            ++m.count;
        }
        return m;
    }
};

PostFxGpu::PostFxGpu() : m_(std::make_unique<Impl>()) {}
PostFxGpu::~PostFxGpu() = default;

void PostFxGpu::run(const PostFxSettings& s, const PostGpuInputs& in, float4* out, cudaStream_t st)
{
    Impl& m = *m_;
    const int w = in.width, h = in.height;
    const size_t n = size_t(w) * h;
    const dim3 block(16, 16), grid((w + 15) / 16, (h + 15) / 16);
    float4* img = m.img.need(n);
    check(cudaMemcpyAsync(img, in.beauty, n * sizeof(float4), cudaMemcpyDeviceToDevice, st), "copy");
    auto pass = [&](const std::string& key) -> const PostGpuInputs::Pass* {
        auto it = in.passes.find(key);
        return it == in.passes.end() || !it->second.sums ? nullptr : &it->second;
    };

    // Guides that come with every render: normals (xyz) and depth (w); depth's median.
    float4* guide = m.guide.need(n);
    if (in.normals)
        kGuides<<<grid, block, 0, st>>>(in.normals, in.counts, in.cover, guide, w, h);
    else
        check(cudaMemsetAsync(guide, 0, n * sizeof(float4), st), "guide");
    // One pass alone with its own settings (the eye buttons): on black, added plainly, nothing else.
    const bool solo = !s.solo.empty();
    std::vector<PostPass> soloPasses;
    if (solo)
    {
        bool whole = false;
        for (const PostPass& p : s.passes)
            if (p.key == s.solo && p.on)
            {
                soloPasses.push_back(p);
                whole = whole || p.group == 0;
            }
        if (!whole)
        {
            PostPass plain; // (switched off, or no line of its own: the pass as rendered)
            plain.key = s.solo;
            soloPasses.insert(soloPasses.begin(), plain);
        }
        kScale<<<grid, block, 0, st>>>(img, make_float3(0, 0, 0), w, h); // (keeps the alpha)
    }
    const std::vector<PostPass>& passes = solo ? soloPasses : s.passes;
    auto active = [&](const PostPass& q) { return solo ? true : passAdjusted(q); };
    bool usesDepth = s.dof.on || solo;
    for (const PostPass& p : s.passes)
        usesDepth = usesDepth || (passAdjusted(p) && (p.depthBlur > 0.0f || p.key == "depth"));
    const float medianDepth = usesDepth && in.normals ? m.median(guide, w, h, 3, 100.0f, st) : 100.0f;
    // The object ID pass, when rendered (edge-aware blurs stop at other objects).
    float4* ids = nullptr;
    if (in.objectIds)
    {
        ids = m.ids.need(n);
        kIds<<<grid, block, 0, st>>>(in.objectIds, in.objectCover, in.counts, ids, w, h); // (always there: no pass needed)
    }
    else if (const PostGpuInputs::Pass* ip = pass("object_id"))
    {
        ids = m.ids.need(n);
        kLoad<<<grid, block, 0, st>>>(ip->sums, in.counts, true, make_float3(1, 1, 1), ids, w, h);
        kIdsWhole<<<grid, block, 0, st>>>(ids, w, h);
    }

    // The "Bump Only" view (temporary look-at): the relief Follow Bumps reads, as grey.
    if (s.solo == "bump_relief")
    {
        float4* relief = m.relief.need(n);
        bool ring = true;
        if (const PostGpuInputs::Pass* sp = pass("normals_smooth"))
        {
            float4* smooth = m.smooth.need(n);
            check(cudaMemcpyAsync(smooth, sp->sums, n * sizeof(float4), cudaMemcpyDeviceToDevice, st), "smooth normals");
            kBumpRelief<<<grid, block, 0, st>>>(guide, smooth, ids, relief, in.camRight, in.camUp, w, h);
            ring = false;
        }
        else
            kRelief<<<grid, block, 0, st>>>(guide, relief, in.camRight, in.camUp, w, h);
        kReliefView<<<grid, block, 0, st>>>(relief, ids, out, ring, w, h);
        check(cudaGetLastError(), "kernel launch");
        return;
    }

    // 1. Passes as comp layers.
    for (size_t pi = 0; pi < passes.size(); ++pi)
    {
        const PostPass& p = passes[pi];
        const PostGpuInputs::Pass* src = pass(p.key);
        const bool depthLayer = p.key == "depth" && in.normals;
        if (!active(p) || (!src && !depthLayer))
            continue;
        // Groups: a group's pass changes only its objects; the whole-image pass (and later groups)
        // leave those objects alone, so nothing is changed twice.
        auto idsOf = [&](const PostPass& q) -> const std::vector<float>* {
            const auto it = in.groupIds.find(q.group);
            return it == in.groupIds.end() ? nullptr : &it->second;
        };
        std::vector<float> list;
        bool exclude = false;
        if (p.group != 0)
        {
            const std::vector<float>* own = ids ? idsOf(p) : nullptr;
            if (own)
                list = *own;
            for (size_t qi = 0; qi < pi; ++qi)
            {
                const PostPass& q = passes[qi];
                if (q.group != 0 && q.key == p.key && active(q))
                    if (const std::vector<float>* taken = idsOf(q))
                        for (float t : *taken)
                            list.erase(std::remove(list.begin(), list.end(), t), list.end());
            }
            if (list.empty())
                continue; // no objects of this group in the picture
        }
        else if (ids)
        {
            exclude = true;
            for (const PostPass& q : passes)
                if (q.group != 0 && q.key == p.key && active(q))
                    if (const std::vector<float>* taken = idsOf(q))
                        for (float t : *taken)
                            if (std::find(list.begin(), list.end(), t) == list.end())
                                list.push_back(t);
        }
        if (list.size() > size_t(kMaxPassIds))
            list.resize(size_t(kMaxPassIds));
        float4* original = m.original.need(n);
        float4* layer = m.layer.need(n);
        if (depthLayer)
        {
            const float farCm = p.depthFar > p.depthNear ? p.depthFar : std::max(2.0f * medianDepth, p.depthNear + 1.0f);
            kDepthLayer<<<grid, block, 0, st>>>(guide, in.counts, in.cover, layer, p.depthNear, farCm, p.invert, p.envBlack,
                                                make_float3(p.tint[0], p.tint[1], p.tint[2]), w, h);
            check(cudaMemsetAsync(original, 0, n * sizeof(float4), st), "depth layer");
        }
        else
        {
            kLoad<<<grid, block, 0, st>>>(src->sums, in.counts, src->single, make_float3(1, 1, 1), original, w, h);
            kLoad<<<grid, block, 0, st>>>(src->sums, in.counts, src->single, make_float3(p.tint[0], p.tint[1], p.tint[2]), layer,
                                          w, h);
        }
        if (p.key == "sss_scatter") // signed sums; the pass is what's above zero
        {
            kClampPositive<<<grid, block, 0, st>>>(original, w, h);
            kClampPositive<<<grid, block, 0, st>>>(layer, w, h);
        }
        // Ray distance guide (reflection distance, or refraction depth for the refraction pass).
        float4* dist = nullptr;
        float medianDist = 10.0f;
        if ((p.distanceBlur > 0.0f || p.dispersion != 0.0f) && p.key == "refractions")
            if (const PostGpuInputs::Pass* dg = pass("refr_depth"))
            {
                dist = m.dist.need(n);
                kLoad<<<grid, block, 0, st>>>(dg->sums, in.counts, true, make_float3(1, 1, 1), dist, w, h, 1);
                medianDist = m.median(dist, w, h, 0, 10.0f, st);
            }
        // Which way the glass bends the picture (pixels), for the refraction pass's bend blur.
        float4* vec = nullptr;
        if (p.bendBlur > 0.0f && p.key == "refractions")
            if (const PostGpuInputs::Pass* vg = pass("refr_vector"))
            {
                vec = m.vec.need(n);
                kLoad<<<grid, block, 0, st>>>(vg->sums, in.counts, false, make_float3(1, 1, 1), vec, w, h, 2);
            }
        const float maxSigma = 0.5f * p.blur + 2.0f * p.depthBlur + (dist ? 2.0f * p.distanceBlur : 0.0f) + (vec ? 8.0f : 0.0f);
        PassFx f{};
        f.blur = p.blur;
        f.depthBlur = p.depthBlur;
        f.distanceBlur = p.distanceBlur;
        f.chroma = p.chroma;
        f.dispersion = p.dispersion;
        f.bendBlur = p.bendBlur;
        f.idCount = int(list.size());
        f.idExclude = exclude;
        for (size_t k = 0; k < list.size(); ++k)
            f.idList[k] = list[k];
        f.bumpFollow = in.normals ? p.bumpFollow : 0.0f;
        f.medianDepth = medianDepth;
        f.medianDist = medianDist;
        f.mode = solo ? int(BAdd) : blendIndex(p.blend);
        f.amount = p.amount;
        f.light = !solo && isLightPass(p.key);
        f.edge = p.edgeAware && maxSigma > 0.3f;
        f.camRight = in.camRight;
        f.camUp = in.camUp;
        float4* spreadOut = nullptr;
        if (p.spread > 0.0f)
        {
            spreadOut = m.spread.need(n);
            float4* across = m.spreadTmp.need(n);
            float4* mean = m.spreadMean.need(n);
            const float sg = 0.5f * fminf(p.spread, 128.0f);
            kBellLine<<<grid, block, 0, st>>>(layer, across, ids, sg, p.edgeAware, true, w, h);
            kBellLine<<<grid, block, 0, st>>>(across, mean, ids, sg, p.edgeAware, false, w, h);
            kSpread<<<grid, block, 0, st>>>(layer, mean, layer, across, ids, sg, p.edgeAware, true, w, h);
            kSpread<<<grid, block, 0, st>>>(across, mean, layer, spreadOut, ids, sg, p.edgeAware, false, w, h);
            // Order: spread first, then the blur, then Follow Bumps (on everything, the spread included).
            kAddInto<<<grid, block, 0, st>>>(layer, spreadOut, w, h);
            spreadOut = nullptr;
        }
        f.power = p.highlights > 0.0f && maxSigma > 0.3f ? 1.0f + fminf(p.highlights, 8.0f) : 1.0f;
        if (f.power != 1.0f)
            kPower<<<grid, block, 0, st>>>(layer, f.power, w, h);
        // Hold strength: strongly reflecting surfaces count for more in the blur.
        if (p.holdStrength > 0.0f && maxSigma > 0.3f && (p.key == "reflections" || p.key == "specular_lighting"))
            if (const PostGpuInputs::Pass* sg = pass("refl_strength"))
            {
                float4* strength = m.dist.need(n); // (the ray-distance buffer: refractions only, never both)
                kLoad<<<grid, block, 0, st>>>(sg->sums, in.counts, true, make_float3(1, 1, 1), strength, w, h, 1);
                kWeigh<<<grid, block, 0, st>>>(layer, strength, fminf(p.holdStrength, 8.0f), w, h);
                f.weighted = true;
            }
        Mip mip{};
        Stack edge{};
        if (f.edge)
        {
            // Subsurface light runs round a shape under the skin: its blur stops at other objects and
            // depth jumps only, not where the surface turns (on thin tubes that left nothing to blur).
            const bool sss = p.key == "sss" || p.key == "sss_scatter";
            edge = m.edgeStack(layer, guide, ids, w, h, maxSigma, !sss, st);
        }
        else
            mip = m.pyramid(layer, w, h, maxSigma, st);
        float4* relief = nullptr;
        if (f.bumpFollow > 0.0f)
        {
            relief = m.relief.need(n);
            if (const PostGpuInputs::Pass* sp = pass("normals_smooth"))
            {
                float4* smooth = m.smooth.need(n);
                check(cudaMemcpyAsync(smooth, sp->sums, n * sizeof(float4), cudaMemcpyDeviceToDevice, st), "smooth normals");
                kBumpRelief<<<grid, block, 0, st>>>(guide, smooth, ids, relief, in.camRight, in.camUp, w, h);
                f.pureBump = true;
            }
            else
                kRelief<<<grid, block, 0, st>>>(guide, relief, in.camRight, in.camUp, w, h);
        }
        kComposite<<<grid, block, 0, st>>>(img, original, mip, edge, guide, p.edgeAware ? ids : nullptr, ids, dist, vec, relief,
                                           spreadOut, f, w, h);
    }

    if (solo)
    {
        check(cudaMemcpyAsync(out, img, n * sizeof(float4), cudaMemcpyDeviceToDevice, st), "solo");
        check(cudaGetLastError(), "kernel launch");
        return;
    }

    // 2. Exposure and white balance (before the effects, so thresholds see the graded light).
    float3 wb = make_float3(1, 1, 1);
    if (s.grade.on)
    {
        const float t = s.grade.temperature / 100.0f, g = s.grade.tint / 100.0f;
        wb = make_float3(1.0f + 0.3f * t, 1.0f - 0.3f * g, 1.0f - 0.3f * t);
        const float l = 0.2126f * wb.x + 0.7152f * wb.y + 0.0722f * wb.z;
        wb = make_float3(wb.x / l, wb.y / l, wb.z / l);
    }
    const float e = std::exp2(s.exposure);
    if (e != 1.0f || wb.x != 1.0f || wb.y != 1.0f || wb.z != 1.0f)
        kScale<<<grid, block, 0, st>>>(img, make_float3(e * wb.x, e * wb.y, e * wb.z), w, h);

    // 3. Lens blur with bokeh.
    if (s.dof.on && in.normals)
    {
        float4* t = m.tmp.need(n);
        const Mip pre = m.pyramid(img, w, h, s.dof.maxBlur, st);
        kBokeh<<<grid, block, 0, st>>>(img, pre, guide, t, s.dof.focus, s.dof.strength, s.dof.maxBlur, s.dof.blades,
                                       s.dof.rotation * 0.0174533f, s.dof.boost, s.dof.boostThreshold, w, h);
        std::swap(m.img.p, m.tmp.p);
        std::swap(m.img.n, m.tmp.n);
        img = m.img.p;
    }

    // 4. Motion blur from the motion vectors.
    if (s.motion.on)
        if (const PostGpuInputs::Pass* mv = pass("motion_vectors"))
        {
            float4* vec = m.motion.need(n);
            kLoad<<<grid, block, 0, st>>>(mv->sums, in.counts, false, make_float3(1, 1, 1), vec, w, h);
            float4* t = m.tmp.need(n);
            kMotion<<<grid, block, 0, st>>>(img, vec, t, in.motionRaw, in.motionMax, s.motion.shutter, s.motion.samples, w, h);
            std::swap(m.img.p, m.tmp.p);
            std::swap(m.img.n, m.tmp.n);
            img = m.img.p;
        }

    // 5. Holy Diffusion and 6. Glow.
    auto scatter = [&](const std::string& sourceKey, int mode, float threshold, float softness, float3 tint, int falloff,
                       float radiusPct, float intensity, bool energy) {
        const float4* base = img;
        if (sourceKey != "beauty")
        {
            const PostGpuInputs::Pass* p = pass(sourceKey);
            if (!p)
                return;
            float4* l = m.layer.need(n);
            kLoad<<<grid, block, 0, st>>>(p->sums, in.counts, p->single, make_float3(1, 1, 1), l, w, h);
            base = l;
        }
        float4* src = m.source.need(n);
        kSource<<<grid, block, 0, st>>>(base, src, mode, threshold, softness, tint, w, h);
        const float sigma0 = std::max(0.5f, radiusPct * 0.01f * w / 3.0f);
        const Octaves oct = octavesFor(falloff, sigma0);
        const Mip mip = m.pyramid(src, w, h, sigma0, st);
        kScatterAdd<<<grid, block, 0, st>>>(img, src, mip, oct, intensity, energy, w, h);
    };
    if (s.diffusion.on && s.diffusion.intensity != 0.0f)
        scatter(s.diffusion.source, s.diffusion.mode == 1 ? 1 : 0, s.diffusion.threshold, 0.0f, make_float3(1, 1, 1),
                s.diffusion.falloff, s.diffusion.radius, s.diffusion.intensity, s.diffusion.mode == 0);
    if (s.glow.on && s.glow.intensity != 0.0f)
        scatter(s.glow.source, 2, s.glow.threshold, s.glow.softness, make_float3(s.glow.tint[0], s.glow.tint[1], s.glow.tint[2]),
                2, s.glow.radius, s.glow.intensity, false);

    // 7. Chromatic aberration.
    if (s.chroma.on && s.chroma.amount != 0.0f)
    {
        float4* t = m.tmp.need(n);
        kChroma<<<grid, block, 0, st>>>(img, t, s.chroma.amount, w, h);
        std::swap(m.img.p, m.tmp.p);
        std::swap(m.img.n, m.tmp.n);
        img = m.img.p;
    }

    // 8. Grade and vignette, into `out`.
    GradeParams g{};
    g.on = s.grade.on ? 1 : 0;
    g.wb = make_float3(1, 1, 1); // (applied above)
    g.contrast = s.grade.contrast;
    g.saturation = s.grade.saturation;
    g.highlights = s.grade.highlights;
    g.shadows = s.grade.shadows;
    g.inBlack = s.grade.inBlack;
    g.inWhite = s.grade.inWhite;
    g.gamma = s.grade.gamma;
    g.outBlack = s.grade.outBlack;
    g.outWhite = s.grade.outWhite;
    g.curve = nullptr;
    if (s.grade.on && s.grade.curve.size() >= 4)
    {
        if (!m.curve)
            check(cudaMalloc(&m.curve, 256 * sizeof(float)), "curve");
        if (m.curveKey != s.grade.curve)
        {
            const std::vector<float> lut = curveLut(s.grade.curve);
            check(cudaMemcpyAsync(m.curve, lut.data(), 256 * sizeof(float), cudaMemcpyHostToDevice, st), "curve");
            m.curveKey = s.grade.curve;
        }
        g.curve = m.curve;
    }
    g.vignette = s.vignette.on ? 1 : 0;
    g.vigAmount = s.vignette.amount;
    g.vigSoftness = s.vignette.softness;
    kGrade<<<grid, block, 0, st>>>(img, out, g, w, h);
    check(cudaGetLastError(), "kernel launch");
}

} // namespace bv
