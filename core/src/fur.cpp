// Procedural fur (see bv/fur.h and docs/fur/PLAN.md): roots scattered on a mesh, hair grown from them
// following the Groom and Style maps (Shared Groom Map Spec v2), written as a CurveSet.

#include "bv/fur.h"

#include <mikktspace.h>
#include <stb_image.h>
#include <tinyexr.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <memory>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace bv
{
namespace
{

constexpr float kPi = 3.14159265358979f;

// --- small vector maths -----------------------------------------------------------------------

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(float s, Vec3 a) { return a * s; }
inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float length(Vec3 a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalize(Vec3 a, Vec3 fallback = {0, 1, 0})
{
    const float l = length(a);
    return l > 1e-12f ? a * (1.0f / l) : fallback;
}
inline Vec3 lerp(Vec3 a, Vec3 b, float t) { return a + (b - a) * t; }
inline float smoothstep(float e0, float e1, float x)
{
    if (e1 <= e0)
        return x >= e1 ? 1.0f : 0.0f;
    const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
// Any unit vector perpendicular to n.
inline Vec3 perpendicular(Vec3 n)
{
    const Vec3 a = std::fabs(n.x) < 0.9f ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
    return normalize(cross(n, a));
}
// v turned by angle (radians) about the unit axis k (Rodrigues).
inline Vec3 rotateAbout(Vec3 v, Vec3 k, float angle)
{
    const float c = std::cos(angle), s = std::sin(angle);
    return v * c + cross(k, v) * s + k * (dot(k, v) * (1.0f - c));
}

// --- random numbers: hashes of (hair id, stream), so every hair's numbers are its own -----------

inline uint32_t hash32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
inline uint32_t hash32(uint32_t a, uint32_t b) { return hash32(a ^ hash32(b + 0x9e3779b9u)); }
inline uint32_t hash32(uint32_t a, uint32_t b, uint32_t c) { return hash32(hash32(a, b), c); }
inline float toUnit(uint32_t h) { return float(h >> 8) * (1.0f / 16777216.0f); }
inline float rnd(uint32_t id, uint32_t stream) { return toUnit(hash32(id, stream, 0x51ed270bu)); }

// Streams of random numbers per hair (fixed: changing them changes every groom).
enum : uint32_t
{
    kRndDensity = 1,
    kRndKeep,
    kRndLength,
    kRndDirection,
    kRndCurlPhase,
    kRndCurlFreq,
    kRndCurlRadius,
    kRndFrizz,
    kRndHue,
    kRndValue,
    // (added for the GeoFur settings: new streams go at the end so existing grooms don't change)
    kRndTilt,
    kRndTiltSide,
    kRndThickness,
    kRndGravity,
    kRndDensityNoise,
};

// Smooth value noise in -1..1 (3D, for the direction noise; 1D per channel, for frizz).
float valueNoise3(float x, float y, float z, uint32_t seed)
{
    const float fx = std::floor(x), fy = std::floor(y), fz = std::floor(z);
    const int ix = int(fx), iy = int(fy), iz = int(fz);
    float tx = x - fx, ty = y - fy, tz = z - fz;
    tx = tx * tx * (3 - 2 * tx);
    ty = ty * ty * (3 - 2 * ty);
    tz = tz * tz * (3 - 2 * tz);
    auto h = [&](int i, int j, int k) {
        return toUnit(hash32(hash32(uint32_t(i) * 73856093u, uint32_t(j) * 19349663u, uint32_t(k) * 83492791u), seed)) * 2.0f -
               1.0f;
    };
    float c[2][2];
    for (int j = 0; j < 2; ++j)
        for (int k = 0; k < 2; ++k)
            c[j][k] = h(ix, iy + j, iz + k) + (h(ix + 1, iy + j, iz + k) - h(ix, iy + j, iz + k)) * tx;
    const float c0 = c[0][0] + (c[1][0] - c[0][0]) * ty, c1 = c[0][1] + (c[1][1] - c[0][1]) * ty;
    return c0 + (c1 - c0) * tz;
}
float valueNoise1(float x, uint32_t seed)
{
    const float f = std::floor(x);
    const int i = int(f);
    float t = x - f;
    t = t * t * (3 - 2 * t);
    const float a = toUnit(hash32(uint32_t(i), seed)) * 2.0f - 1.0f, b = toUnit(hash32(uint32_t(i + 1), seed)) * 2.0f - 1.0f;
    return a + (b - a) * t;
}

// --- colour helpers ---------------------------------------------------------------------------

inline float srgbToLinear(float c)
{
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}
Vec3 shiftHueValue(Vec3 c, float hueTurns, float valueScale)
{
    // RGB -> HSV, shift, back.
    const float mx = std::max({c.x, c.y, c.z}), mn = std::min({c.x, c.y, c.z});
    float h = 0.0f;
    const float d = mx - mn;
    if (d > 1e-9f)
    {
        if (mx == c.x)
            h = std::fmod((c.y - c.z) / d, 6.0f);
        else if (mx == c.y)
            h = (c.z - c.x) / d + 2.0f;
        else
            h = (c.x - c.y) / d + 4.0f;
        h /= 6.0f;
    }
    const float s = mx > 1e-9f ? d / mx : 0.0f;
    float v = std::max(0.0f, mx * valueScale);
    h = h + hueTurns;
    h -= std::floor(h);
    const float hh = h * 6.0f;
    const int i = int(hh) % 6;
    const float f = hh - std::floor(hh);
    const float p = v * (1 - s), q = v * (1 - s * f), t = v * (1 - s * (1 - f));
    switch (i)
    {
    case 0: return {v, t, p};
    case 1: return {q, v, p};
    case 2: return {p, v, t};
    case 3: return {p, q, v};
    case 4: return {t, p, v};
    default: return {v, p, q};
    }
}

// --- the surface: positions, normals, uvs and MikkTSpace frames per triangle corner ------------

struct MikkData
{
    const Mesh* mesh;
    std::vector<std::array<float, 4>>* out;
};

Vec3 faceNormal(const Mesh& m, size_t tri)
{
    const Vec3 a = m.positions[m.indices[tri * 3]], b = m.positions[m.indices[tri * 3 + 1]], c = m.positions[m.indices[tri * 3 + 2]];
    return normalize(cross(b - a, c - a));
}

std::vector<std::array<float, 4>> mikkTangents(const Mesh& mesh)
{
    std::vector<std::array<float, 4>> tangents(mesh.indices.size(), {1, 0, 0, 1});
    if (mesh.uvs.size() != mesh.positions.size() || mesh.indices.empty())
        return tangents;
    MikkData data{&mesh, &tangents};
    SMikkTSpaceInterface iface = {};
    auto meshOf = [](const SMikkTSpaceContext* c) -> const Mesh& { return *static_cast<MikkData*>(c->m_pUserData)->mesh; };
    iface.m_getNumFaces = [](const SMikkTSpaceContext* c) {
        return int(static_cast<MikkData*>(c->m_pUserData)->mesh->indices.size() / 3);
    };
    iface.m_getNumVerticesOfFace = [](const SMikkTSpaceContext*, const int) { return 3; };
    iface.m_getPosition = [](const SMikkTSpaceContext* c, float out[], const int face, const int vert) {
        const Mesh& m = *static_cast<MikkData*>(c->m_pUserData)->mesh;
        const Vec3 p = m.positions[m.indices[size_t(face) * 3 + size_t(vert)]];
        out[0] = p.x, out[1] = p.y, out[2] = p.z;
    };
    iface.m_getNormal = [](const SMikkTSpaceContext* c, float out[], const int face, const int vert) {
        const Mesh& m = *static_cast<MikkData*>(c->m_pUserData)->mesh;
        const Vec3 n = m.normals.size() == m.positions.size() ? m.normals[m.indices[size_t(face) * 3 + size_t(vert)]]
                                                               : faceNormal(m, size_t(face));
        out[0] = n.x, out[1] = n.y, out[2] = n.z;
    };
    iface.m_getTexCoord = [](const SMikkTSpaceContext* c, float out[], const int face, const int vert) {
        const Mesh& m = *static_cast<MikkData*>(c->m_pUserData)->mesh;
        const Vec2 t = m.uvs[m.indices[size_t(face) * 3 + size_t(vert)]];
        out[0] = t.x, out[1] = t.y;
    };
    iface.m_setTSpaceBasic = [](const SMikkTSpaceContext* c, const float t[], const float sign, const int face, const int vert) {
        (*static_cast<MikkData*>(c->m_pUserData)->out)[size_t(face) * 3 + size_t(vert)] = {t[0], t[1], t[2], sign};
    };
    (void)meshOf;
    SMikkTSpaceContext context = {};
    context.m_pInterface = &iface;
    context.m_pUserData = &data;
    genTangSpaceDefault(&context);
    return tangents;
}

Vec2 tileSelectionUv(Vec2 uv, Vec2 a, Vec2 b, Vec2 c)
{
    // At an exact integer edge, use the lower tile when the triangle extends only below that edge.
    // Nudge only the tile lookup coordinates so filtering still samples the exact edge.
    auto select = [](float x, float p0, float p1, float p2) {
        if (x == std::floor(x) && std::max({p0, p1, p2}) <= x && std::min({p0, p1, p2}) < x)
            return std::nextafter(x, -std::numeric_limits<float>::infinity());
        return x;
    };
    return {select(uv.x, a.x, b.x, c.x), select(uv.y, a.y, b.y, c.y)};
}

struct Surface
{
    const Mesh* mesh = nullptr;
    std::vector<std::array<float, 4>> tangents; // per triangle corner
    bool hasUvs = false;
    bool smoothNormals = false;

    explicit Surface(const Mesh& m) : mesh(&m)
    {
        hasUvs = m.uvs.size() == m.positions.size();
        smoothNormals = m.normals.size() == m.positions.size();
        if (hasUvs)
            tangents = mikkTangents(m);
    }

    struct Point
    {
        Vec3 p, n, u, v; // position, normal, surface directions along +U and +V (unit, perpendicular to n)
        Vec2 uv, tileUv;
    };

    Point at(uint32_t tri, float b1, float b2, bool tiled = false) const
    {
        const Mesh& m = *mesh;
        const float b0 = 1.0f - b1 - b2;
        const uint32_t i0 = m.indices[size_t(tri) * 3], i1 = m.indices[size_t(tri) * 3 + 1], i2 = m.indices[size_t(tri) * 3 + 2];
        Point s;
        s.p = m.positions[i0] * b0 + m.positions[i1] * b1 + m.positions[i2] * b2;
        const Vec3 fn = faceNormal(m, tri);
        s.n = smoothNormals ? normalize(m.normals[i0] * b0 + m.normals[i1] * b1 + m.normals[i2] * b2, fn) : fn;
        if (hasUvs)
        {
            s.uv = {m.uvs[i0].x * b0 + m.uvs[i1].x * b1 + m.uvs[i2].x * b2, m.uvs[i0].y * b0 + m.uvs[i1].y * b1 + m.uvs[i2].y * b2};
            s.tileUv = tiled ? tileSelectionUv(s.uv, m.uvs[i0], m.uvs[i1], m.uvs[i2]) : s.uv;
            const auto& t0 = tangents[size_t(tri) * 3];
            const auto& t1 = tangents[size_t(tri) * 3 + 1];
            const auto& t2 = tangents[size_t(tri) * 3 + 2];
            Vec3 t{t0[0] * b0 + t1[0] * b1 + t2[0] * b2, t0[1] * b0 + t1[1] * b1 + t2[1] * b2, t0[2] * b0 + t1[2] * b1 + t2[2] * b2};
            t = t - s.n * dot(t, s.n);
            s.u = normalize(t, perpendicular(s.n));
            const float sign = t0[3] < 0.0f ? -1.0f : 1.0f;
            s.v = cross(s.n, s.u) * sign; // MikkTSpace: bitangent = sign x (n x t), along +V
        }
        else
        {
            s.u = perpendicular(s.n);
            s.v = cross(s.n, s.u);
        }
        return s;
    }
};

float triangleArea(const Mesh& m, size_t tri)
{
    const Vec3 a = m.positions[m.indices[tri * 3]], b = m.positions[m.indices[tri * 3 + 1]], c = m.positions[m.indices[tri * 3 + 2]];
    return 0.5f * length(cross(b - a, c - a));
}

// Map values at a uv, with the spec's defaults for missing maps.
void groomAt(const FurMaps& maps, bool hasUvs, Vec2 uv, Vec2 tileUv, float g[4], float s[4])
{
    g[0] = g[1] = 0.5f;
    g[2] = g[3] = 1.0f;
    s[0] = s[1] = s[2] = s[3] = 1.0f;
    if (!hasUvs)
        return;
    maps.groom.trySample(uv, tileUv, g);
    maps.style.trySample(uv, tileUv, s);
}

// Estimated GPU memory of one hair of n segments, at its peak while the curve structure is built: ~215 bytes per
// segment, measured on the RTX 4080 (fur-head at 180k / 500k / 1.8M hairs: 225 / 200 / 213 bytes per segment above the
// renderer's own memory). Points, segment data, per-segment colours ~70 bytes; the rest is the curve BVH and its build.
constexpr size_t kBytesPerSegment = 215;
size_t bytesPerHair(uint32_t n) { return size_t(n) * kBytesPerSegment; }

unsigned threadCount()
{
    const unsigned n = std::thread::hardware_concurrency();
    return n ? n : 4;
}

// Runs f(begin, end, chunkIndex) over [0, count) in chunks on all cores. Chunks are numbered in order so the
// results can be put back together deterministically.
template <typename F> void parallelChunks(size_t count, size_t chunk, F&& f)
{
    const size_t chunks = (count + chunk - 1) / chunk;
    std::atomic<size_t> next{0};
    auto worker = [&]() {
        for (size_t c = next++; c < chunks; c = next++)
            f(c * chunk, std::min(count, (c + 1) * chunk), c);
    };
    const unsigned n = unsigned(std::min<size_t>(threadCount(), chunks));
    std::vector<std::thread> threads;
    for (unsigned i = 1; i < n; ++i)
        threads.emplace_back(worker);
    worker();
    for (auto& t : threads)
        t.join();
}

// --- clump guides ----------------------------------------------------------------------------

// Clump centres: clumpCount points spread over the rest surface by area (stratified along the cumulative
// area, so they're evenly spread and stable per seed).
std::vector<FurRoot> clumpRoots(const Mesh& rest, const FurParams& p)
{
    std::vector<FurRoot> out;
    const size_t tris = rest.indices.size() / 3;
    if (p.clumpCount == 0 || tris == 0)
        return out;
    std::vector<double> cdf(tris);
    double total = 0;
    for (size_t t = 0; t < tris; ++t)
        cdf[t] = total += triangleArea(rest, t);
    if (total <= 0)
        return out;
    out.reserve(p.clumpCount);
    for (uint32_t k = 0; k < p.clumpCount; ++k)
    {
        const uint32_t id = hash32(p.seed, k, 0xc1u);
        const double x = (double(k) + rnd(id, 1)) / double(p.clumpCount) * total;
        const size_t t = size_t(std::lower_bound(cdf.begin(), cdf.end(), x) - cdf.begin());
        const float a1 = rnd(id, 2), a2 = rnd(id, 3), s = std::sqrt(a1);
        FurRoot r;
        r.triangle = uint32_t(std::min(t, tris - 1));
        r.b1 = s * (1.0f - a2);
        r.b2 = s * a2;
        r.id = id;
        out.push_back(r);
    }
    return out;
}

// Nearest clump centre to a point (uniform grid of the centres' rest positions).
struct NearestGrid
{
    float cell = 1.0f;
    std::unordered_map<uint64_t, std::vector<uint32_t>> cells;
    std::vector<Vec3> points;

    static uint64_t key(int x, int y, int z)
    {
        return (uint64_t(uint32_t(x) & 0x1fffff) << 42) | (uint64_t(uint32_t(y) & 0x1fffff) << 21) | uint64_t(uint32_t(z) & 0x1fffff);
    }
    void build(const std::vector<Vec3>& pts, float cellSize)
    {
        points = pts;
        cell = std::max(cellSize, 1e-6f);
        for (uint32_t i = 0; i < pts.size(); ++i)
            cells[key(int(std::floor(pts[i].x / cell)), int(std::floor(pts[i].y / cell)), int(std::floor(pts[i].z / cell)))].push_back(i);
    }
    int nearest(Vec3 q) const
    {
        if (points.empty())
            return -1;
        const int cx = int(std::floor(q.x / cell)), cy = int(std::floor(q.y / cell)), cz = int(std::floor(q.z / cell));
        int best = -1;
        float bestD = 1e30f;
        for (int ring = 0; ring <= 6; ++ring)
        {
            for (int x = cx - ring; x <= cx + ring; ++x)
                for (int y = cy - ring; y <= cy + ring; ++y)
                    for (int z = cz - ring; z <= cz + ring; ++z)
                    {
                        if (std::max({std::abs(x - cx), std::abs(y - cy), std::abs(z - cz)}) != ring)
                            continue;
                        const auto it = cells.find(key(x, y, z));
                        if (it == cells.end())
                            continue;
                        for (uint32_t i : it->second)
                        {
                            const Vec3 d = points[i] - q;
                            const float dd = dot(d, d);
                            if (dd < bestD)
                                bestD = dd, best = int(i);
                        }
                    }
            // Anything in a further ring is at least ring x cell away.
            if (best >= 0 && std::sqrt(bestD) <= float(ring) * cell)
                return best;
        }
        if (best >= 0)
            return best;
        for (uint32_t i = 0; i < points.size(); ++i)
        {
            const Vec3 d = points[i] - q;
            if (dot(d, d) < bestD)
                bestD = dot(d, d), best = int(i);
        }
        return best;
    }
};

// --- growth ----------------------------------------------------------------------------------

struct Grower
{
    const FurParams& p;
    const FurMaps& maps;
    Vec3 down;

    // The hair's shape before clump / curl / frizz: from the root, leaning from the normal towards the comb
    // direction, bent by gravity. Returns the points at t = k / n (k = 0..n).
    struct Base
    {
        Vec3 root, normal, start; // start = first direction
        float length = 0;
        float gravity = 0;        // this hair's gravity (Gravity x its variation)
        float style[4];
        Vec2 uv, tileUv;
    };

    Base base(const Surface& surface, const Surface& rest, const FurRoot& r) const
    {
        const bool tiled = !maps.groom.tiles.empty() || !maps.style.tiles.empty() ||
                           !maps.color.tiles.empty() || !maps.tipColor.tiles.empty();
        const Surface::Point s = surface.at(r.triangle, r.b1, r.b2, tiled);
        Base b;
        b.root = s.p;
        b.normal = s.n;
        b.uv = s.uv;
        b.tileUv = s.tileUv;
        float g[4];
        groomAt(maps, surface.hasUvs, s.uv, s.tileUv, g, b.style);

        // Direction in the surface: the Groom map's (R, G), normalized after filtering; none below 0.02.
        const float du = (g[0] - 0.5f) * 2.0f, dv = (g[1] - 0.5f) * 2.0f;
        Vec3 d;
        bool have = std::sqrt(du * du + dv * dv) >= 0.02f;
        if (have)
            d = normalize(s.u * du + s.v * dv);
        else if (p.gravityWhenNoDirection && length(down - s.n * dot(down, s.n)) > 1e-3f)
            d = normalize(down - s.n * dot(down, s.n));
        else
        {
            const float a = p.defaultDirection * kPi / 180.0f;
            d = normalize(s.u * std::cos(a) + s.v * std::sin(a));
        }
        // Direction noise: coherent swirls (60%, from the rest position so it doesn't swim) plus per-hair jitter.
        if (p.directionNoise > 0.0f)
        {
            const Vec3 q = rest.at(r.triangle, r.b1, r.b2).p * (1.0f / std::max(p.directionNoiseScale, 1e-4f));
            const float n = 0.6f * valueNoise3(q.x, q.y, q.z, p.seed * 7919u + 17u) + 0.4f * (rnd(r.id, kRndDirection) * 2.0f - 1.0f);
            d = rotateAbout(d, s.n, n * p.directionNoise * kPi / 180.0f);
        }
        // Lean: flatness x Max Lean, from the normal towards the direction.
        const float lean = std::clamp(b.style[0], 0.0f, 1.0f) * p.maxLean * kPi / 180.0f;
        b.start = normalize(s.n * std::cos(lean) + d * std::sin(lean), s.n);
        // Tilt spread: off the start direction by up to Tilt Variation (x sqrt(random): even over the cone's area),
        // towards a random side, kept a little above the surface.
        if (p.tiltVariation > 0.0f)
        {
            const float a = std::min(p.tiltVariation, 180.0f) * kPi / 180.0f * std::sqrt(rnd(r.id, kRndTilt));
            const float side = 2.0f * kPi * rnd(r.id, kRndTiltSide);
            Vec3 e1 = s.u - b.start * dot(s.u, b.start);
            if (length(e1) < 1e-4f)
                e1 = s.v - b.start * dot(s.v, b.start);
            e1 = normalize(e1, s.u);
            const Vec3 e2 = cross(b.start, e1);
            Vec3 t = normalize(b.start * std::cos(a) + (e1 * std::cos(side) + e2 * std::sin(side)) * std::sin(a), b.start);
            const float up = dot(t, s.n);
            if (up < 0.05f)
                t = normalize(t + s.n * (0.05f - up), b.start);
            b.start = t;
        }
        const float lv = std::clamp(p.lengthVariance, 0.0f, 1.0f);
        const float lengthScale = p.lengthVarianceBothWays ? 1.0f + lv * (2.0f * rnd(r.id, kRndLength) - 1.0f)
                                                           : 1.0f - lv * rnd(r.id, kRndLength);
        b.length = p.length * std::max(g[2], 0.0f) * lengthScale;
        b.gravity = p.gravity;
        if (p.gravityVariance > 0.0f)
            b.gravity *= std::max(0.0f, 1.0f + std::clamp(p.gravityVariance, 0.0f, 1.0f) * (2.0f * rnd(r.id, kRndGravity) - 1.0f));
        if (p.rootOffset != 0.0f)
            b.root = b.root + s.n * p.rootOffset;
        return b;
    }

    // Direction at t: the start direction pulled towards world down by gravity x t, kept above the surface.
    Vec3 directionAt(const Base& b, float t) const
    {
        Vec3 d = normalize(b.start + down * (b.gravity * t), b.start);
        const float below = dot(d, b.normal);
        if (b.gravity > 0.0f && below < 0.0f)
            d = normalize(d - b.normal * below, b.start);
        return d;
    }

    void basePoints(const Base& b, uint32_t n, std::vector<Vec3>& out) const
    {
        out.resize(n + 1);
        out[0] = b.root;
        const float step = b.length / float(n);
        for (uint32_t k = 1; k <= n; ++k)
        {
            // Midpoint of the step, in 2 sub-steps, so the shape barely changes with the segment count (LOD).
            Vec3 q = out[k - 1];
            for (int sub = 0; sub < 2; ++sub)
            {
                const float t = (float(k - 1) + (float(sub) + 0.5f) * 0.5f) / float(n);
                q = q + directionAt(b, t) * (step * 0.5f);
            }
            out[k] = q;
        }
    }

    // Point at fraction t along a polyline of evenly spaced points.
    static Vec3 along(const std::vector<Vec3>& pts, float t)
    {
        if (pts.size() < 2)
            return pts.empty() ? Vec3{} : pts[0];
        const float x = std::clamp(t, 0.0f, 1.0f) * float(pts.size() - 1);
        const size_t i = std::min(size_t(x), pts.size() - 2);
        return lerp(pts[i], pts[i + 1], x - float(i));
    }

    // The whole hair: base, clump, curl, frizz. n segments. guide: the clump guide's base points (or null).
    void grow(const Base& b, const FurRoot& r, uint32_t n, const std::vector<Vec3>* guide, std::vector<Vec3>& pts) const
    {
        basePoints(b, n, pts);
        // Clump: pull towards the guide's point at the same fraction, by amount x Style B x t^shape.
        if (guide && p.clumpAmount > 0.0f)
        {
            const float amount = std::clamp(p.clumpAmount * std::max(b.style[2], 0.0f), 0.0f, 1.0f);
            for (uint32_t k = 1; k <= n; ++k)
            {
                const float t = float(k) / float(n);
                const float w = amount * std::pow(t, std::max(p.clumpShape, 0.0f));
                pts[k] = lerp(pts[k], along(*guide, t), w);
            }
        }
        // Curl: a helix around the hair. Frame carried along the hair (parallel transport).
        const float curlR = p.curlRadius * std::max(b.style[1], 0.0f) *
                            (1.0f + p.curlRandomness * (rnd(r.id, kRndCurlRadius) - 0.5f));
        const float frizzA = std::max(b.style[3], 0.0f);
        const bool frizz = frizzA > 0.0f && (p.frizzRoot > 0.0f || p.frizzTip > 0.0f);
        if ((curlR > 0.0f && b.length > 0.0f) || frizz)
        {
            std::vector<Vec3> src = pts;
            Vec3 u = perpendicular(normalize(src[1] - src[0], b.normal));
            const Vec3 t0 = normalize(src[1] - src[0], b.normal);
            {
                const Vec3 cand = b.normal - t0 * dot(b.normal, t0);
                if (length(cand) > 1e-3f)
                    u = normalize(cand);
            }
            const float freq = p.curlFrequency * (1.0f + p.curlRandomness * (rnd(r.id, kRndCurlFreq) - 0.5f));
            const float phase = 2.0f * kPi * rnd(r.id, kRndCurlPhase);
            const uint32_t fseed = hash32(r.id, kRndFrizz);
            for (uint32_t k = 1; k <= n; ++k)
            {
                const float t = float(k) / float(n);
                const Vec3 tan = normalize(k < n ? src[k + 1] - src[k - 1] : src[k] - src[k - 1], t0);
                u = normalize(u - tan * dot(u, tan), perpendicular(tan));
                const Vec3 v = cross(tan, u);
                Vec3 offset{0, 0, 0};
                if (curlR > 0.0f)
                {
                    const float ramp = smoothstep(p.curlStart, p.curlStart + 0.1f, t);
                    const float a = phase + 2.0f * kPi * freq * t * b.length;
                    // Centred on the hair (its distance from the uncurled hair is the radius); the ramp keeps
                    // the root where it is.
                    offset = offset + (u * std::cos(a) + v * std::sin(a)) * (curlR * ramp);
                }
                if (frizz)
                {
                    const float amp = (p.frizzRoot + (p.frizzTip - p.frizzRoot) * t) * frizzA * std::min(1.0f, t / 0.1f);
                    const float x = t * b.length * p.frizzFrequency;
                    offset = offset + Vec3{valueNoise1(x, fseed), valueNoise1(x, fseed ^ 0x68bc21ebu),
                                           valueNoise1(x, fseed ^ 0x02e5be93u)} *
                                          amp;
                }
                pts[k] = pts[k] + offset;
            }
        }
    }
};

uint32_t lodSegments(const FurParams& p, const Vec3& root, float len)
{
    uint32_t n = std::max<uint32_t>(p.segments, 1);
    if (p.autoLod && p.lodPixelAngle > 0.0f)
    {
        const float dist = std::max(length(root - p.lodCamera), 1e-3f);
        const float pixels = len / dist / p.lodPixelAngle;
        const uint32_t want = uint32_t(std::ceil(pixels / std::max(p.lodPixelsPerSegment, 0.5f)));
        n = std::clamp<uint32_t>(want, 2u, n);
    }
    return n;
}

// --- a tiny JSON reader (for .fur.json) ------------------------------------------------------

struct Json
{
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    double number = 0;
    bool boolean = false;
    std::string text;
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> members;

    const Json* get(const std::string& k) const
    {
        for (const auto& m : members)
            if (m.first == k)
                return &m.second;
        return nullptr;
    }
};

struct JsonParser
{
    const std::string& s;
    size_t i = 0;
    std::string error;

    void ws()
    {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r'))
            ++i;
    }
    bool fail(const std::string& what)
    {
        if (error.empty())
            error = what + " at character " + std::to_string(i);
        return false;
    }
    bool str(std::string& out)
    {
        if (s[i] != '"')
            return fail("expected a string");
        ++i;
        while (i < s.size() && s[i] != '"')
        {
            char c = s[i++];
            if (c == '\\' && i < s.size())
            {
                const char e = s[i++];
                switch (e)
                {
                case 'n': c = '\n'; break;
                case 't': c = '\t'; break;
                case 'r': c = '\r'; break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                case 'u':
                {
                    if (i + 4 > s.size())
                        return fail("bad \\u escape");
                    const unsigned code = unsigned(std::stoul(s.substr(i, 4), nullptr, 16));
                    i += 4;
                    if (code < 0x80)
                        out += char(code);
                    else if (code < 0x800)
                        out += char(0xc0 | (code >> 6)), out += char(0x80 | (code & 0x3f));
                    else
                        out += char(0xe0 | (code >> 12)), out += char(0x80 | ((code >> 6) & 0x3f)), out += char(0x80 | (code & 0x3f));
                    continue;
                }
                default: c = e; break;
                }
            }
            out += c;
        }
        if (i >= s.size())
            return fail("unterminated string");
        ++i;
        return true;
    }
    bool value(Json& v)
    {
        ws();
        if (i >= s.size())
            return fail("unexpected end");
        const char c = s[i];
        if (c == '{')
        {
            v.type = Json::Object;
            ++i;
            ws();
            if (i < s.size() && s[i] == '}')
                return ++i, true;
            while (true)
            {
                ws();
                std::string key;
                if (!str(key))
                    return false;
                ws();
                if (i >= s.size() || s[i] != ':')
                    return fail("expected ':'");
                ++i;
                Json m;
                if (!value(m))
                    return false;
                v.members.emplace_back(std::move(key), std::move(m));
                ws();
                if (i < s.size() && s[i] == ',')
                {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == '}')
                    return ++i, true;
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[')
        {
            v.type = Json::Array;
            ++i;
            ws();
            if (i < s.size() && s[i] == ']')
                return ++i, true;
            while (true)
            {
                Json m;
                if (!value(m))
                    return false;
                v.items.push_back(std::move(m));
                ws();
                if (i < s.size() && s[i] == ',')
                {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == ']')
                    return ++i, true;
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"')
        {
            v.type = Json::String;
            return str(v.text);
        }
        if (s.compare(i, 4, "true") == 0)
            return v.type = Json::Bool, v.boolean = true, i += 4, true;
        if (s.compare(i, 5, "false") == 0)
            return v.type = Json::Bool, v.boolean = false, i += 5, true;
        if (s.compare(i, 4, "null") == 0)
            return v.type = Json::Null, i += 4, true;
        const size_t start = i;
        while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '-' || s[i] == '+' || s[i] == '.' ||
                                s[i] == 'e' || s[i] == 'E'))
            ++i;
        if (i == start)
            return fail("unexpected character");
        v.type = Json::Number;
        v.number = std::strtod(s.substr(start, i - start).c_str(), nullptr);
        return true;
    }
};

} // namespace

// --- images ----------------------------------------------------------------------------------

void FurImage::sample(float u, float v, float out[4]) const
{
    if (!trySample({u, v}, {u, v}, out))
        out[0] = out[1] = out[2] = out[3] = 1.0f;
}

bool FurImage::trySample(Vec2 uv, Vec2 tileUv, float out[4]) const
{
    if (!tiles.empty())
    {
        if (!(tileUv.x >= 0.0f && tileUv.x < 10.0f && tileUv.y >= 0.0f && tileUv.y < 100.0f))
            return false;
        const float u = std::floor(tileUv.x), v = std::floor(tileUv.y);
        const auto tile = tiles.find(1001 + int(u) + 10 * int(v));
        if (tile == tiles.end())
            return false;
        return tile->second.trySample({uv.x - u, uv.y - v}, {}, out);
    }
    if (!valid())
        return false;
    const float u = uv.x, v = uv.y;
    // Texel centres at (i + 0.5) / size; v = 0 is the bottom row (row height - 1).
    const float x = u * float(width) - 0.5f, y = (1.0f - v) * float(height) - 0.5f;
    const float fx = std::floor(x), fy = std::floor(y);
    const float tx = x - fx, ty = y - fy;
    // Clamped at the edges (not repeated): a groom map painted in 0..1 must not bleed across the UV border
    // (density 1 at u = 0 grew hair at u = 1 in the first plane render).
    auto wrap = [](int a, int n) { return std::clamp(a, 0, n - 1); };
    const int x0 = wrap(int(fx), width), x1 = wrap(int(fx) + 1, width), y0 = wrap(int(fy), height), y1 = wrap(int(fy) + 1, height);
    const float* a = &rgba[(size_t(y0) * width + x0) * 4];
    const float* b = &rgba[(size_t(y0) * width + x1) * 4];
    const float* c = &rgba[(size_t(y1) * width + x0) * 4];
    const float* d = &rgba[(size_t(y1) * width + x1) * 4];
    for (int k = 0; k < 4; ++k)
    {
        const float top = a[k] + (b[k] - a[k]) * tx, bottom = c[k] + (d[k] - c[k]) * tx;
        out[k] = top + (bottom - top) * ty;
    }
    return true;
}

bool loadFurImage(const std::string& path, bool colour, FurImage& out, std::string& error)
{
    out = FurImage();
    out.path = path;
    std::string lower = path;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (lower.size() > 4 && lower.compare(lower.size() - 4, 4, ".exr") == 0)
    {
        float* data = nullptr;
        int w = 0, h = 0;
        const char* err = nullptr;
        if (LoadEXR(&data, &w, &h, path.c_str(), &err) != TINYEXR_SUCCESS)
        {
            error = err ? err : "could not read the EXR";
            if (err)
                FreeEXRErrorMessage(err);
            return false;
        }
        out.width = w, out.height = h;
        out.rgba.assign(data, data + size_t(w) * size_t(h) * 4);
        free(data);
        return true;
    }
    FILE* f = nullptr;
    if (fopen_s(&f, path.c_str(), "rb") != 0 || !f)
    {
        error = "file not found";
        return false;
    }
    int w = 0, h = 0, n = 0;
    if (stbi_is_hdr_from_file(f))
    {
        float* data = stbi_loadf_from_file(f, &w, &h, &n, 4);
        fclose(f);
        if (!data)
            return error = stbi_failure_reason() ? stbi_failure_reason() : "could not read the image", false;
        out.width = w, out.height = h;
        out.rgba.assign(data, data + size_t(w) * size_t(h) * 4);
        stbi_image_free(data);
        return true;
    }
    const bool sixteen = stbi_is_16_bit_from_file(f) != 0;
    fseek(f, 0, SEEK_SET);
    out.width = 0;
    std::vector<float> lut(sixteen ? 65536 : 256);
    for (size_t k = 0; k < lut.size(); ++k)
    {
        const float x = float(k) / float(lut.size() - 1);
        lut[k] = colour ? srgbToLinear(x) : x;
    }
    if (sixteen)
    {
        stbi_us* data = stbi_load_from_file_16(f, &w, &h, &n, 4);
        fclose(f);
        if (!data)
            return error = stbi_failure_reason() ? stbi_failure_reason() : "could not read the image", false;
        out.rgba.resize(size_t(w) * size_t(h) * 4);
        for (size_t k = 0; k < out.rgba.size(); ++k)
            out.rgba[k] = (k % 4 == 3) ? float(data[k]) / 65535.0f : lut[data[k]];
        stbi_image_free(data);
    }
    else
    {
        stbi_uc* data = stbi_load_from_file(f, &w, &h, &n, 4);
        fclose(f);
        if (!data)
            return error = stbi_failure_reason() ? stbi_failure_reason() : "could not read the image", false;
        out.rgba.resize(size_t(w) * size_t(h) * 4);
        for (size_t k = 0; k < out.rgba.size(); ++k)
            out.rgba[k] = (k % 4 == 3) ? float(data[k]) / 255.0f : lut[data[k]];
        stbi_image_free(data);
    }
    out.width = w, out.height = h;
    return true;
}

void loadFurMaps(const FurMapPaths& paths, FurMaps& maps, std::vector<std::string>& warnings)
{
    auto one = [&](const std::string& path, bool colour, FurImage& img, const char* what) {
        img = FurImage();
        if (path.empty())
            return;
        namespace fs = std::filesystem;
        const fs::path pattern(path);
        const std::string name = pattern.filename().string();
        const size_t token = name.find("<UDIM>");
        const size_t marker = token == std::string::npos ? name.find("<udim>") : token;
        if (marker != std::string::npos)
        {
            const std::string prefix = name.substr(0, marker), suffix = name.substr(marker + 6);
            const fs::path folder = pattern.has_parent_path() ? pattern.parent_path() : fs::path(".");
            std::error_code ec;
            bool matched = false;
            for (fs::directory_iterator file(folder, ec), end; !ec && file != end; file.increment(ec))
            {
                const std::string filename = file->path().filename().string();
                if (filename.size() != prefix.size() + 4 + suffix.size() ||
                    !filename.starts_with(prefix) || !filename.ends_with(suffix))
                    continue;
                const std::string digits = filename.substr(prefix.size(), 4);
                if (digits.find_first_not_of("0123456789") != std::string::npos)
                    continue;
                const int number = std::stoi(digits);
                std::error_code statusError;
                if (number < 1001 || number > 1999 || file->is_directory(statusError))
                    continue;
                matched = true;
                const std::string tilePath = file->path().string();
                FurImage tile;
                std::string error;
                if (loadFurImage(tilePath, colour, tile, error))
                    img.tiles.emplace(number, std::move(tile));
                else
                    warnings.push_back(std::string(what) + " tile '" + tilePath + "': " + error + " (treated as missing)");
            }
            if (!matched)
                warnings.push_back(std::string(what) + " '" + path + "': no matching UDIM files (treated as missing)");
            if (ec)
                warnings.push_back(std::string(what) + " '" + path + "': could not scan UDIM folder: " + ec.message());
            img.path = path;
            return;
        }
        std::string error;
        if (!loadFurImage(path, colour, img, error))
        {
            warnings.push_back(std::string(what) + " '" + path + "': " + error + " (treated as missing)");
            img = FurImage();
        }
    };
    one(paths.groom, false, maps.groom, "Groom Map");
    one(paths.style, false, maps.style, "Style Map");
    one(paths.color, true, maps.color, "Color Map");
    one(paths.tipColor, true, maps.tipColor, "Tip Color Map");
}

// --- scattering ------------------------------------------------------------------------------

std::vector<FurRoot> scatterFurRoots(const Mesh& rest, const FurParams& p, const FurMaps& maps, FurStats& stats)
{
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<FurRoot> roots;
    const size_t tris = rest.indices.size() / 3;
    const bool hasUvs = rest.uvs.size() == rest.positions.size();
    if (!hasUvs && (maps.groom.valid() || maps.style.valid() || maps.color.valid() || maps.tipColor.valid()))
        stats.warnings.push_back("The mesh has no UVs: the maps are ignored.");
    if (tris == 0 || p.density <= 0.0f)
        return roots;

    // Candidates per triangle: area x density, the fraction decided by a random number of the triangle's own.
    // Inside a triangle the candidates follow a low-discrepancy (R2) sequence: evenly spread, no clusters.
    // Each kept by the Groom map's density (A) with its own random number, so the subset is stable.
    const size_t chunk = 4096;
    const size_t chunks = (tris + chunk - 1) / chunk;
    std::vector<std::vector<FurRoot>> parts(chunks);
    std::vector<size_t> candidates(chunks, 0);
    parallelChunks(tris, chunk, [&](size_t begin, size_t end, size_t c) {
        auto& out = parts[c];
        for (size_t t = begin; t < end; ++t)
        {
            const float expected = triangleArea(rest, t) * p.density;
            const uint32_t th = hash32(p.seed, uint32_t(t), 0x7a3u);
            const uint32_t count = uint32_t(expected) + (toUnit(th) < expected - std::floor(expected) ? 1u : 0u);
            candidates[c] += count;
            const float off1 = toUnit(hash32(th, 1)), off2 = toUnit(hash32(th, 2));
            const uint32_t i0 = rest.indices[t * 3], i1 = rest.indices[t * 3 + 1], i2 = rest.indices[t * 3 + 2];
            // Jitter of half the spacing: on big triangles the plain sequence forms a visible lattice (rows of hair).
            const float jitter = 0.5f / std::sqrt(float(std::max(count, 1u)));
            for (uint32_t j = 0; j < count; ++j)
            {
                const uint32_t jh = hash32(th, j, 0x3c6ef372u);
                float a1 = off1 + 0.7548776662f * float(j + 1) + (toUnit(jh) - 0.5f) * jitter;
                float a2 = off2 + 0.5698402910f * float(j + 1) + (toUnit(hash32(jh)) - 0.5f) * jitter;
                a1 -= std::floor(a1);
                a2 -= std::floor(a2);
                const float s = std::sqrt(a1);
                FurRoot r;
                r.triangle = uint32_t(t);
                r.b1 = s * (1.0f - a2);
                r.b2 = s * a2;
                r.id = hash32(th, j, p.seed);
                r.keep = rnd(r.id, kRndKeep);
                if (hasUvs && maps.groom.valid())
                {
                    const float b0 = 1.0f - r.b1 - r.b2;
                    const float u = rest.uvs[i0].x * b0 + rest.uvs[i1].x * r.b1 + rest.uvs[i2].x * r.b2;
                    const float v = rest.uvs[i0].y * b0 + rest.uvs[i1].y * r.b1 + rest.uvs[i2].y * r.b2;
                    const Vec2 uv{u, v};
                    const Vec2 tileUv = maps.groom.tiles.empty() ? uv : tileSelectionUv(uv, rest.uvs[i0], rest.uvs[i1], rest.uvs[i2]);
                    float g[4];
                    if (maps.groom.trySample(uv, tileUv, g) && !(rnd(r.id, kRndDensity) < g[3]))
                        continue;
                }
                // Density noise: a smooth pattern (rest position / scale) removes up to Density Noise of the hairs.
                if (p.densityNoise > 0.0f)
                {
                    const float b0 = 1.0f - r.b1 - r.b2;
                    const Vec3 q = (rest.positions[i0] * b0 + rest.positions[i1] * r.b1 + rest.positions[i2] * r.b2) *
                                   (1.0f / std::max(p.densityNoiseScale, 1e-4f));
                    const float n01 = 0.5f + 0.5f * valueNoise3(q.x, q.y, q.z, p.seed * 2654435761u + 91u);
                    if (rnd(r.id, kRndDensityNoise) < std::clamp(p.densityNoise, 0.0f, 1.0f) * n01)
                        continue;
                }
                out.push_back(r);
            }
        }
    });
    size_t total = 0;
    for (size_t c = 0; c < chunks; ++c)
    {
        total += parts[c].size();
        stats.candidates += candidates[c];
    }
    roots.reserve(total);
    for (auto& part : parts)
        roots.insert(roots.end(), part.begin(), part.end());

    // Safety cap and memory budget: keep a stable random subset (hairs whose keep value is below the fraction).
    float fraction = 1.0f;
    if (p.maxHairs > 0 && roots.size() > p.maxHairs)
        fraction = float(p.maxHairs) / float(roots.size());
    const double budget = double(p.memoryBudgetMb) * 1024.0 * 1024.0;
    const double estimate = double(roots.size()) * double(bytesPerHair(std::max<uint32_t>(p.segments, 1)));
    if (budget > 0 && estimate * fraction > budget)
        fraction = float(budget / estimate);
    if (fraction < 1.0f)
        stats.warnings.push_back("Fur thinned to " + std::to_string(int(fraction * 1000.0f + 0.5f) / 10.0f).substr(0, 5) +
                                 "% of its hairs (Max Hair Count / memory budget); the rest are thickened to keep the look.");
    stats.thinning = fraction;
    const float keepAll = fraction * std::clamp(p.keepFraction, 0.0f, 1.0f);
    if (keepAll < 1.0f)
        roots.erase(std::remove_if(roots.begin(), roots.end(), [&](const FurRoot& r) { return r.keep >= keepAll; }), roots.end());
    stats.scatterSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return roots;
}

// --- growing ---------------------------------------------------------------------------------

namespace
{

struct GuideSet
{
    std::vector<FurRoot> roots;
    NearestGrid grid;
    std::vector<std::vector<Vec3>> curves; // base points per guide, on the mesh being grown
    static constexpr uint32_t kGuideSegments = 24;

    void build(const Mesh& rest, const Surface& restSurface, const FurParams& p)
    {
        roots = clumpRoots(rest, p);
        if (roots.empty())
            return;
        std::vector<Vec3> pts;
        pts.reserve(roots.size());
        double area = 0;
        for (size_t t = 0; t < rest.indices.size() / 3; ++t)
            area += triangleArea(rest, t);
        for (const FurRoot& r : roots)
            pts.push_back(restSurface.at(r.triangle, r.b1, r.b2).p);
        grid.build(pts, float(std::sqrt(area / double(roots.size()))));
    }
    void grow(const Grower& g, const Surface& surface, const Surface& restSurface)
    {
        curves.assign(roots.size(), {});
        parallelChunks(roots.size(), 256, [&](size_t b, size_t e, size_t) {
            for (size_t i = b; i < e; ++i)
                g.basePoints(g.base(surface, restSurface, roots[i]), kGuideSegments, curves[i]);
        });
    }
};

Vec3 downIn(const FurParams& p) { return normalize(p.gravityDirection, {0, -1, 0}); }

// How far along the root -> tip thickness change a point at t is (Taper Power; 1 = straight).
inline float taperAt(const FurParams& p, float t) { return p.taperPower == 1.0f ? t : std::pow(t, std::max(p.taperPower, 0.01f)); }

} // namespace

void growFur(const Mesh& mesh, const Mesh& rest, const std::vector<FurRoot>& roots, const FurParams& p, const FurMaps& maps,
             CurveSet& out, FurStats& stats, const Mesh* meshEnd)
{
    const auto t0 = std::chrono::steady_clock::now();
    out.points.clear();
    out.strandStarts.clear();
    out.motion.clear();
    out.attributes.clear();
    const Surface surface(mesh);
    const Surface restSurface(&rest == &mesh ? mesh : rest);
    std::unique_ptr<Surface> endSurface;
    if (meshEnd && meshEnd->positions.size() == mesh.positions.size() && meshEnd->indices.size() == mesh.indices.size())
        endSurface = std::make_unique<Surface>(*meshEnd);
    const Grower grower{p, maps, downIn(p)};

    GuideSet guides, guidesEnd;
    if (p.clumpCount > 0 && p.clumpAmount > 0.0f)
    {
        guides.build(rest, restSurface, p);
        guides.grow(grower, surface, restSurface);
        if (endSurface)
        {
            guidesEnd.roots = guides.roots;
            guidesEnd.grow(grower, *endSurface, restSurface);
        }
    }
    stats.clumps = guides.roots.size();

    // Hairs thinned by the cap / budget are thickened so the fur keeps its coverage (area ~ count x width).
    const float thicken = stats.thinning > 0.0f && stats.thinning < 1.0f ? 1.0f / std::sqrt(stats.thinning) : 1.0f;

    struct Part
    {
        std::vector<std::array<float, 4>> points;
        std::vector<Vec3> motion;
        std::vector<uint32_t> starts; // relative to the part
        std::vector<std::array<float, 4>> rootColors, tipColors;
    };
    const size_t chunk = 2048; // a "patch" of hairs grown by one thread
    const size_t chunks = (roots.size() + chunk - 1) / chunk;
    std::vector<Part> parts(chunks);
    parallelChunks(roots.size(), chunk, [&](size_t begin, size_t end, size_t c) {
        Part& part = parts[c];
        std::vector<Vec3> pts, ptsEnd;
        for (size_t h = begin; h < end; ++h)
        {
            const FurRoot& r = roots[h];
            const Grower::Base b = grower.base(surface, restSurface, r);
            if (b.length <= 1e-5f)
                continue; // Groom B = 0: no length
            const uint32_t n = lodSegments(p, b.root, b.length);
            const int gi = guides.roots.empty() ? -1 : guides.grid.nearest(restSurface.at(r.triangle, r.b1, r.b2).p);
            grower.grow(b, r, n, gi >= 0 ? &guides.curves[size_t(gi)] : nullptr, pts);
            // This hair's thickness (Thickness Variation) on top of the thinning compensation.
            const float hairThicken = thicken * (p.thicknessVariance > 0.0f
                ? std::max(0.05f, 1.0f + std::clamp(p.thicknessVariance, 0.0f, 1.0f) * (2.0f * rnd(r.id, kRndThickness) - 1.0f))
                : 1.0f);
            // Root sits on the surface: the tube's centre half a root width above it.
            const float rootRadius = 0.5f * p.thicknessRoot * hairThicken;
            const Vec3 lift = b.normal * rootRadius;
            Vec3 liftEnd = lift;
            if (endSurface)
            {
                const Grower::Base be = grower.base(*endSurface, restSurface, r);
                grower.grow(be, r, n, gi >= 0 ? &guidesEnd.curves[size_t(gi)] : nullptr, ptsEnd);
                liftEnd = be.normal * rootRadius;
            }
            part.starts.push_back(uint32_t(part.points.size()));
            for (uint32_t k = 0; k <= n; ++k)
            {
                const float t = float(k) / float(n);
                const float radius = 0.5f * (p.thicknessRoot + (p.thicknessTip - p.thicknessRoot) * taperAt(p, t)) * hairThicken;
                Vec3 q = pts[k] + lift;
                if (endSurface)
                {
                    const Vec3 qe = ptsEnd[k] + liftEnd;
                    part.motion.push_back(qe - q);
                    q = (q + qe) * 0.5f;
                }
                part.points.push_back({q.x, q.y, q.z, std::max(radius, 1e-6f)});
            }
            // Colours: root from the Color Map (else Default Color); tip from the Tip Color Map (else the root
            // colour) x Tip Tint; per-hair hue / value variation, the same for both ends.
            Vec3 root = p.defaultColor;
            float c4[4];
            if (surface.hasUvs && maps.color.trySample(b.uv, b.tileUv, c4))
            {
                root = {c4[0], c4[1], c4[2]};
            }
            Vec3 tip = root;
            if (surface.hasUvs && maps.tipColor.trySample(b.uv, b.tileUv, c4))
            {
                tip = {c4[0], c4[1], c4[2]};
            }
            tip = {tip.x * p.tipTint.x, tip.y * p.tipTint.y, tip.z * p.tipTint.z};
            if (p.hueVariation > 0.0f || p.valueVariation > 0.0f)
            {
                const float hue = p.hueVariation / 360.0f * (rnd(r.id, kRndHue) * 2.0f - 1.0f);
                const float value = std::max(0.0f, 1.0f + p.valueVariation * (rnd(r.id, kRndValue) * 2.0f - 1.0f));
                root = shiftHueValue(root, hue, value);
                tip = shiftHueValue(tip, hue, value);
            }
            part.rootColors.push_back({root.x, root.y, root.z, 1.0f});
            part.tipColors.push_back({tip.x, tip.y, tip.z, 1.0f});
        }
    });
    size_t points = 0, hairs = 0;
    for (const Part& part : parts)
        points += part.points.size(), hairs += part.starts.size();
    out.points.reserve(points);
    out.strandStarts.reserve(hairs);
    if (endSurface)
        out.motion.reserve(points);
    AttributeSet rootAttr, tipAttr;
    rootAttr.name = "furRootColor";
    tipAttr.name = "furTipColor";
    rootAttr.values.reserve(hairs);
    tipAttr.values.reserve(hairs);
    for (Part& part : parts)
    {
        const uint32_t base = uint32_t(out.points.size());
        for (uint32_t s : part.starts)
            out.strandStarts.push_back(base + s);
        out.points.insert(out.points.end(), part.points.begin(), part.points.end());
        out.motion.insert(out.motion.end(), part.motion.begin(), part.motion.end());
        rootAttr.values.insert(rootAttr.values.end(), part.rootColors.begin(), part.rootColors.end());
        tipAttr.values.insert(tipAttr.values.end(), part.tipColors.begin(), part.tipColors.end());
    }
    out.attributes.push_back(std::move(rootAttr));
    out.attributes.push_back(std::move(tipAttr));
    stats.hairs = hairs;
    stats.points = points;
    stats.estimatedBytes = (points - std::min(points, hairs)) * kBytesPerSegment;
    stats.growSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

FurStats generateFur(const Mesh& mesh, const FurParams& p, const FurMaps& maps, CurveSet& out, const Mesh* rest,
                     const Mesh* meshEnd)
{
    FurStats stats;
    const Mesh& r = rest && rest->indices.size() == mesh.indices.size() && rest->positions.size() == mesh.positions.size() ? *rest
                                                                                                                         : mesh;
    if (rest && &r != rest)
        stats.warnings.push_back("The rest mesh doesn't match the mesh (different point or triangle count): roots placed on the mesh itself.");
    if (p.ribbons)
        stats.warnings.push_back("Ribbons aren't built yet: hair is drawn as round tubes.");
    const std::vector<FurRoot> roots = scatterFurRoots(r, p, maps, stats);
    if (p.guidesOnly)
    {
        growFurGuides(mesh, p, maps, out);
        stats.hairs = out.strandStarts.size();
        stats.points = out.points.size();
        return stats;
    }
    growFur(mesh, r, roots, p, maps, out, stats, meshEnd);
    return stats;
}

void growFurGuides(const Mesh& mesh, const FurParams& p, const FurMaps& maps, CurveSet& out)
{
    out = CurveSet();
    const Surface surface(mesh);
    const Grower grower{p, maps, downIn(p)};
    GuideSet guides;
    FurParams q = p;
    if (q.clumpCount == 0)
        q.clumpCount = 200; // no clumps: show 200 sample hairs instead
    guides.build(mesh, surface, q);
    guides.grow(grower, surface, surface);
    for (size_t i = 0; i < guides.curves.size(); ++i)
    {
        out.strandStarts.push_back(uint32_t(out.points.size()));
        for (size_t k = 0; k < guides.curves[i].size(); ++k)
        {
            const float t = float(k) / float(guides.curves[i].size() - 1);
            const Vec3 v = guides.curves[i][k];
            out.points.push_back({v.x, v.y, v.z, 0.5f * (p.thicknessRoot + (p.thicknessTip - p.thicknessRoot) * taperAt(p, t))});
        }
    }
}

// --- material --------------------------------------------------------------------------------

Material furMaterial(const FurParams& p, std::vector<ShaderNode>& nodes, const std::string& name)
{
    Material m;
    m.name = name;
    m.hair = true;
    m.specularRoughness = std::clamp(p.longitudinalRoughness, 0.0f, 1.0f);
    m.hairRoughnessA = std::clamp(p.azimuthalRoughness, 0.0f, 1.0f);
    m.hairCuticle = p.cuticleTilt;
    m.specularIor = p.ior;
    m.hairTintR = {p.specularTint.x * p.specularStrength, p.specularTint.y * p.specularStrength, p.specularTint.z * p.specularStrength};
    m.hairTintTT = {p.transmission, p.transmission, p.transmission};
    if (p.colorMode == 1)
    {
        // Melanin: physical pigments, dyed. Value variation varies the melanin per strand.
        m.hairAlbedoMix = 0.0f;
        m.metalness = std::clamp(p.melanin, 0.0f, 1.0f);
        m.hairPheomelanin = std::clamp(p.pheomelanin, 0.0f, 1.0f);
        m.hairTint = p.dyeColor;
        m.hairMelaninVar = std::clamp(p.valueVariation, 0.0f, 1.0f);
        m.hairVarSeed = float(p.seed % 1000);
        return m;
    }
    // Colour: the strand's root and tip colours (per-strand attributes), blended along the hair.
    m.hairAlbedoMix = 1.0f;
    m.baseColor = p.defaultColor;
    auto add = [&](ShaderNode n) {
        nodes.push_back(std::move(n));
        return int32_t(nodes.size() - 1);
    };
    auto attribute = [&](const char* attr, Vec3 fallback) {
        ShaderNode n;
        n.name = name + "_" + attr;
        n.op = OpAttribute;
        n.attribute = attr;
        n.i = {-1, 0, 0, 0};
        n.in[0].set(fallback.x, fallback.y, fallback.z, 1.0f);
        n.in[1].set(1.0f);
        n.in[2].set(0.0f);
        n.f[0] = 1.0f;
        n.f[1] = 0.0f;
        return add(n);
    };
    const int32_t rootNode = attribute("furRootColor", p.defaultColor);
    const float blend = std::clamp(p.rootTipBlend, 0.0f, 1.0f);
    if (blend <= 1e-4f)
    {
        m.baseColorTexture.node = rootNode;
        return m;
    }
    const int32_t tipNode = attribute("furTipColor", p.defaultColor);
    ShaderNode state;
    state.name = name + "_uv";
    state.op = OpState;
    state.i = {int32_t(StateUv), 0, 0, 0};
    const int32_t stateNode = add(state);
    // w = clamp((v - (1 - blend)) / blend, 0, 1): 0 up to where the blend starts, 1 at the tip.
    ShaderNode range;
    range.name = name + "_blend";
    range.op = OpMath;
    range.i = {int32_t(MathSetRange), 0, 0, 0};
    range.in[0].node = stateNode;
    range.in[0].component = 2; // v
    range.in[1].set(0.0f);
    range.in[2].set(1.0f);
    range.in[3].set(1.0f - blend);
    range.in[4].set(1.0f);
    const int32_t rangeNode = add(range);
    ShaderNode clamp;
    clamp.name = name + "_blendClamp";
    clamp.op = OpMath;
    clamp.i = {int32_t(MathClamp), 0, 0, 0};
    clamp.in[0].node = rangeNode;
    clamp.in[1].set(0.0f);
    clamp.in[2].set(1.0f);
    const int32_t clampNode = add(clamp);
    ShaderNode mix;
    mix.name = name + "_colour";
    mix.op = OpMath;
    mix.i = {int32_t(MathMix), 0, 0, 0};
    mix.in[0].node = rootNode;
    mix.in[1].node = tipNode;
    mix.in[2].node = clampNode;
    m.baseColorTexture.node = add(mix);
    return m;
}

// --- presets ---------------------------------------------------------------------------------

bool loadFurPreset(const std::string& path, FurParams& p, FurMapPaths& maps, std::string& error)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return error = "can't open " + path, false;
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    JsonParser parser{text};
    Json root;
    if (!parser.value(root) || root.type != Json::Object)
        return error = parser.error.empty() ? "not a JSON object" : parser.error, false;
    const Json* spec = root.get("groomSpec");
    if (!spec || spec->type != Json::Number || int(spec->number) != 2)
        return error = "not a groom spec v2 preset (\"groomSpec\": 2 missing)", false;

    // Parameters: in "params", or at the top level.
    const Json* params = root.get("params");
    if (!params || params->type != Json::Object)
        params = &root;
    auto num = [&](const char* key, float& v) {
        if (const Json* j = params->get(key); j && j->type == Json::Number)
            v = float(j->number);
    };
    auto uint = [&](const char* key, uint32_t& v) {
        if (const Json* j = params->get(key); j && j->type == Json::Number)
            v = uint32_t(std::max(0.0, j->number));
    };
    auto flag = [&](const char* key, bool& v) {
        if (const Json* j = params->get(key); j && (j->type == Json::Bool || j->type == Json::Number))
            v = j->type == Json::Bool ? j->boolean : j->number != 0.0;
    };
    auto colour = [&](const char* key, Vec3& v) {
        if (const Json* j = params->get(key); j && j->type == Json::Array && j->items.size() >= 3)
            v = {float(j->items[0].number), float(j->items[1].number), float(j->items[2].number)};
    };
    num("density", p.density);
    uint("maxHairCount", p.maxHairs);
    uint("seed", p.seed);
    num("length", p.length);
    num("lengthVariance", p.lengthVariance);
    num("thicknessRoot", p.thicknessRoot);
    num("thicknessTip", p.thicknessTip);
    uint("segments", p.segments);
    flag("autoLod", p.autoLod);
    num("defaultDirection", p.defaultDirection);
    flag("gravityWhenNoDirection", p.gravityWhenNoDirection);
    num("maxLean", p.maxLean);
    num("directionNoise", p.directionNoise);
    num("directionNoiseScale", p.directionNoiseScale);
    num("gravity", p.gravity);
    num("tiltVariation", p.tiltVariation);
    flag("lengthVarianceBothWays", p.lengthVarianceBothWays);
    num("thicknessVariance", p.thicknessVariance);
    num("gravityVariance", p.gravityVariance);
    num("taperPower", p.taperPower);
    num("rootOffset", p.rootOffset);
    num("densityNoise", p.densityNoise);
    num("densityNoiseScale", p.densityNoiseScale);
    num("curlRadius", p.curlRadius);
    num("curlFrequency", p.curlFrequency);
    num("curlRandomness", p.curlRandomness);
    num("curlStart", p.curlStart);
    uint("clumpCount", p.clumpCount);
    num("clumpAmount", p.clumpAmount);
    num("clumpShape", p.clumpShape);
    num("frizzRoot", p.frizzRoot);
    num("frizzTip", p.frizzTip);
    num("frizzFrequency", p.frizzFrequency);
    colour("defaultColor", p.defaultColor);
    colour("tipTint", p.tipTint);
    num("rootTipBlend", p.rootTipBlend);
    num("hueVariation", p.hueVariation);
    num("valueVariation", p.valueVariation);
    if (const Json* j = params->get("colorMode"))
    {
        if (j->type == Json::Number)
            p.colorMode = uint32_t(j->number);
        else if (j->type == Json::String)
            p.colorMode = (j->text == "melanin" || j->text == "Melanin") ? 1u : 0u;
    }
    num("melanin", p.melanin);
    num("pheomelanin", p.pheomelanin);
    colour("dyeColor", p.dyeColor);
    num("specularStrength", p.specularStrength);
    colour("specularTint", p.specularTint);
    num("longitudinalRoughness", p.longitudinalRoughness);
    num("azimuthalRoughness", p.azimuthalRoughness);
    num("cuticleTilt", p.cuticleTilt);
    num("ior", p.ior);
    num("transmission", p.transmission);
    flag("ribbons", p.ribbons);
    num("memoryBudgetMb", p.memoryBudgetMb);

    // Maps: in "maps" (groom, style, color, tipColor), relative to the preset's folder.
    if (const Json* m = root.get("maps"); m && m->type == Json::Object)
    {
        std::string folder = path;
        const size_t slash = folder.find_last_of("/\\");
        folder = slash == std::string::npos ? std::string() : folder.substr(0, slash + 1);
        auto file = [&](const char* key, std::string& out) {
            const Json* j = m->get(key);
            if (!j || j->type != Json::String)
                return;
            out = j->text;
            const bool absolute = out.size() > 1 && (out[1] == ':' || out[0] == '/' || out[0] == '\\');
            if (!out.empty() && !absolute)
                out = folder + out;
        };
        file("groom", maps.groom);
        file("style", maps.style);
        file("color", maps.color);
        file("tipColor", maps.tipColor);
    }
    return true;
}

} // namespace bv
