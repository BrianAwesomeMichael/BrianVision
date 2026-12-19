// GPU programs for the path tracer (compiled to OptiX-IR, loaded at run time).
//
// One launch thread per pixel; each thread loops over its samples and its path bounces
// itself (no recursion), which is the usual fast layout for OptiX.
//
// Lights are found two ways and the two combined with multiple importance sampling:
// light sampling (pick a light, aim a shadow ray at it) and bounce rays that happen to hit
// one. Shadows pass through glass, tinted by it, and through cutouts. Caustics are off by default,
// as in Redshift: after a matte or rough bounce, only light sampling counts (see the raygen).
// With caustics on (brute force, as Redshift's) the path tracer is plain and unbiased: solid
// glass then blocks shadow rays and its light arrives through refracted paths instead.

#include <optix.h>

#include "bv_math.h"
#include "launch_params.h"

using namespace bv;

extern "C" {
__constant__ LaunchParams params;
}

#include "lights.h"
#include "standard_material.h"
#include "textures.h"
#include "shader_graph.h"
#include "mnode_gpu.h"

namespace
{

// What a radiance ray brings back from the closest hit.
struct Hit
{
    float3 position;
    float3 geomNormal;    // true surface normal (world)
    float3 shadingNormal; // smoothed normal (world)
    float3 dpdu, dpdv;    // how the surface moves with u and v (world), for bump maps
    float3 tangent;       // tangent for normal maps and anisotropy (world)
    float tangentSign;    // which way the bitangent points (MikkTSpace)
    float2 uv;
    float4 sphere;        // built-in spheres: world centre and radius (w = 0 for triangles)
    float distance;
    uint32_t materialId;
    float blendScale; // material blender with additive layers: what the picked material's light is multiplied by
    uint32_t instance; // instance index (for Cryptomatte)
    uint32_t found;
    // For shader nodes and motion vectors: the hit in the object's own space, and where on
    // which primitive of which geometry.
    float3 objPosition, objNormal, objDpdu, objDpdv;
    float2 bary;
    uint32_t prim;
    const HitGroupData* geom;
    struct HitShading* shading; // where the closest hit writes node-graph results (nullptr: none)
};

// Shader-node graph results for a hit, filled by the closest-hit program when the ray asked for
// shading (see runHitGraphs): material inputs (by MaterialInput), the normal map's colour and the
// bump map's heights at the hit and one step along u and v. Kept apart from Hit and never copied
// (copying it with every Hit made renders 3x slower).
struct HitShading
{
    float4 graph[14];
    float3 normalMapValue;
    float bumpHeight[3];
    // Graphs with ambient-occlusion nodes run twice: as if their ray is clear (above) and as if
    // it's blocked (below); the closest hit then traces it and keeps the right one.
    float4 graphBlocked[14];
    float3 normalMapBlocked;
    float bumpBlocked[3];
    // The ray's footprint (texture filtering): cone width at the ray's start (cm) and how fast it
    // grows per cm travelled. Set by the ray generation before each trace.
    float coneWidth, coneSpread;
    // Built-in spheres are hollow to OptiX: a ray that starts inside one never hits it (its manual,
    // "Back-face culling"), so glass particles bent light only on the way in and cut-out ones had no
    // far wall. While the path is inside a sphere it is kept here (w = 0: not inside one); the ray
    // is then cut off where it leaves the sphere, and the miss program makes that the hit.
    // (Kept here, in memory, and done in the miss program: as values and code inside the path
    // loop it slowed every render by 19%.)
    float4 insideSphere;
    uint32_t insideMaterial, insideInstance;
    uint32_t pixel; // the camera sample's pixel (custom passes are added from the graph hit program)
    uint32_t stratum;
};

// Order of the GpuTexRef members of GpuMaterial (they're read as one array).
enum MaterialInput : uint32_t
{
    InBaseColor = 0, InMetalness, InSpecularColor, InSpecularRoughness, InSpecularAnisotropy, InThinFilmThickness,
    InTransmissionColor, InSubsurfaceWeight, InSubsurfaceColor, InSheenColor, InCoatWeight, InCoatRoughness,
    InEmissionColor, InOpacity, InNormalMap, InBumpMap, InCount
};

// Closest-hit payload 2: kShade = run the material's shader-node graphs (camera and bounce rays;
// not for probes like subsurface walks or ambient occlusion); bounce number in bits 8+.
constexpr uint32_t kShade = 1u;
// Closest-hit payload 2: also fill the Hit's object-space fields (objPosition... geom). Writing
// them for every ray costs ~10%, so only rays that need them ask (motion vectors; closest hits
// that run node graphs fill them anyway).
constexpr uint32_t kObjectData = 2u;

// --- random numbers -------------------------------------------------------------------

__device__ __forceinline__ uint32_t pcgHash(uint32_t v)
{
    const uint32_t state = v * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Owen scrambling done with a hash (Burley, "Practical Hash-based Owen Scrambling", JCGT 2020; the hash is
// Laine and Karras's permutation as given there): shuffles a number so that sequences built from it keep
// their even spread but stop lining up with each other.
__device__ __forceinline__ uint32_t owenScramble(uint32_t x, uint32_t seed)
{
    x = __brev(x);
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return __brev(x);
}

// The numbers a path draws: hashed random numbers. Where in the pixel and where on the lens a camera sample starts
// come instead from a low-discrepancy pattern (patternPair): the first two Sobol dimensions (a (0,2)-sequence: any
// 2^k samples in a row cover the square evenly), Owen-scrambled per pixel, with the sample order shuffled anew for
// each pair (Burley 2020). A pixel's samples then spread evenly over the pixel and the lens: cleaner edges and
// depth of field at the same sample count, nothing biased.
// (Session 17 drew the first 16 numbers of every sample this way, through every Rng::next(): written out at every
// one of the dozens of places that draw a number it made every render 9-28% slower; in a function of its own, or
// read from a table, slower still. Measured 2026-12-02. So only these two pairs, drawn once per sample.)
__device__ __forceinline__ float2 patternPair(uint32_t index, uint32_t scramble, uint32_t pair)
{
    const uint32_t pairSeed = pcgHash(scramble + pair * 0x9E3779B9u);
    const uint32_t i = owenScramble(index, pairSeed);
    // Sobol dimension 1: the index's bits reversed. Dimension 2: its direction numbers follow
    // v ^= v >> 1 from 0x80000000.
    uint32_t y = 0;
    for (uint32_t n = i, v = 0x80000000u; n; n >>= 1, v ^= v >> 1)
        if (n & 1u)
            y ^= v;
    const uint32_t x = owenScramble(__brev(i), pairSeed ^ 0x68bc21ebu);
    y = owenScramble(y, pairSeed ^ 0x02e5be93u);
    return make_float2((x >> 8) * (1.0f / 16777216.0f), (y >> 8) * (1.0f / 16777216.0f));
}

struct Rng
{
    uint32_t state;
    __device__ __forceinline__ float next()
    {
        state = pcgHash(state);
        return (state >> 8) * (1.0f / 16777216.0f);
    }
};

// --- helpers ----------------------------------------------------------------------------

// Moves a ray start point off the surface so the ray doesn't hit the surface it left.
// Wächter and Binder, "A Fast and Robust Method for Avoiding Self-Intersection",
// Ray Tracing Gems (2019).
__device__ __forceinline__ float3 offsetRay(float3 p, float3 n)
{
    constexpr float kOrigin = 1.0f / 32.0f;
    constexpr float kFloatScale = 1.0f / 65536.0f;
    constexpr float kIntScale = 256.0f;
    const int ox = int(kIntScale * n.x), oy = int(kIntScale * n.y), oz = int(kIntScale * n.z);
    const float px = __int_as_float(__float_as_int(p.x) + (p.x < 0 ? -ox : ox));
    const float py = __int_as_float(__float_as_int(p.y) + (p.y < 0 ? -oy : oy));
    const float pz = __int_as_float(__float_as_int(p.z) + (p.z < 0 ? -oz : oz));
    return f3(fabsf(p.x) < kOrigin ? p.x + kFloatScale * n.x : px,
              fabsf(p.y) < kOrigin ? p.y + kFloatScale * n.y : py,
              fabsf(p.z) < kOrigin ? p.z + kFloatScale * n.z : pz);
}

__device__ __forceinline__ float3 sampleSphere(float u1, float u2)
{
    const float z = 1.0f - 2.0f * u1;
    const float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
    const float phi = 2.0f * kPi * u2;
    return f3(r * cosf(phi), r * sinf(phi), z);
}

// Power heuristic for combining two ways of finding the same light.
__device__ __forceinline__ float misWeight(float a, float b)
{
    const float a2 = a * a;
    return a2 / (a2 + b * b);
}

__device__ __forceinline__ void packPointer(void* p, uint32_t& lo, uint32_t& hi)
{
    const uint64_t v = reinterpret_cast<uint64_t>(p);
    lo = uint32_t(v);
    hi = uint32_t(v >> 32);
}

__device__ __forceinline__ Hit* hitPointer()
{
    const uint64_t v = uint64_t(optixGetPayload_0()) | (uint64_t(optixGetPayload_1()) << 32);
    return reinterpret_cast<Hit*>(v);
}

__device__ __forceinline__ bool isFinite(float3 v)
{
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
}

__device__ __forceinline__ float3 exp3(float3 v) { return f3(expf(v.x), expf(v.y), expf(v.z)); }

// Traces into `out` (the path loop's way: no Hit copies, one trace call for two uses).
__device__ __forceinline__ void traceInto(Hit* out, float3 origin, float3 dir, float tMax, uint32_t shade, uint32_t seed,
                                          HitShading* shading, uint32_t mask, float time)
{
    out->found = 0;
    out->shading = shading;
    uint32_t p0, p1, p2 = shade, p3 = seed;
    packPointer(out, p0, p1);
    optixTrace(params.scene, origin, dir, 0.0f, tMax, time, OptixVisibilityMask(mask),
               (params.cutoutAnyHit || params.clipInfo) ? OPTIX_RAY_FLAG_NONE : OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0, p0,
               p1, p2, p3);
}

// shade / seed: see kShade (0 = just find the surface).
__device__ __forceinline__ Hit traceClosest(float3 origin, float3 dir, float tMax, float time, uint32_t shade = 0,
                                           uint32_t seed = 0, HitShading* shading = nullptr, uint32_t mask = 255u)
{
    Hit hit;
    hit.found = 0;
    hit.shading = shading;
    uint32_t p0, p1, p2 = shade, p3 = seed;
    packPointer(&hit, p0, p1);
    optixTrace(params.scene, origin, dir, 0.0f, tMax, time, OptixVisibilityMask(mask),
               params.clipInfo ? OPTIX_RAY_FLAG_NONE : OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0, p0, p1, p2, p3);
    return hit;
}

constexpr uint32_t kShadowProbe = 0x80000000u; // __anyhit__shadow runs for probeMedia (nested glass), not a shadow
constexpr uint32_t kClipOnly = 0x20000000u;    // ... for traceBlocked: only leaves out clipped-away surface

// Render-time Clip Geo: the direction of the "am I inside?" rays (not along any axis or diagonal, so the ray
// doesn't run along the edges of boxy models).
__device__ __forceinline__ float3 clipRayDir() { return f3(0.48017f, 0.59986f, 0.64003f); }

// Is p inside one of the shapes (bits: cutters with clipTrees, receivers with clipReceiverTrees)? Counts the
// triangles a ray from p crosses (odd = inside), walking each shape's tree (LaunchParams::clipTable) without a stack.
__device__ __noinline__ bool clipInside(float3 p, uint32_t cutters, const uint2* trees)
{
    const float3 dir = clipRayDir();
    const float3 inv = f3(1.0f / dir.x, 1.0f / dir.y, 1.0f / dir.z);
    while (cutters)
    {
        const int c = __ffs(cutters) - 1;
        cutters &= cutters - 1;
        const uint2 tr = trees[c];
        const float* tree = params.clipTable + tr.x;
        uint32_t crossings = 0;
        for (uint32_t offset = 0; offset < tr.y;)
        {
            const float* node = tree + offset;
            const float3 a0 = (f3(node[0], node[1], node[2]) - p) * inv;
            const float3 a1 = (f3(node[3], node[4], node[5]) - p) * inv;
            const float tNear = fmaxf(fmaxf(fminf(a0.x, a1.x), fminf(a0.y, a1.y)), fmaxf(fminf(a0.z, a1.z), 0.0f));
            const float tFar = fminf(fminf(fmaxf(a0.x, a1.x), fmaxf(a0.y, a1.y)), fmaxf(a0.z, a1.z));
            if (tNear > tFar)
            {
                offset = __float_as_uint(node[6]);
                continue;
            }
            const int count = int(node[7]);
            offset += kDistanceBounds + count * kDistanceTriangle;
            const float* tri = node + kDistanceBounds;
            for (int k = 0; k < count; ++k, tri += kDistanceTriangle)
            {
                const float3 v0 = f3(tri[0], tri[1], tri[2]);
                const float3 e1 = f3(tri[3], tri[4], tri[5]) - v0, e2 = f3(tri[6], tri[7], tri[8]) - v0;
                const float3 q = cross(dir, e2);
                const float det = dot(e1, q);
                if (fabsf(det) < 1e-20f)
                    continue;
                const float invDet = 1.0f / det;
                const float3 s0 = p - v0;
                const float u = dot(s0, q) * invDet;
                if (u < 0.0f || u > 1.0f)
                    continue;
                const float3 r = cross(s0, e1);
                const float v = dot(dir, r) * invDet;
                if (v < 0.0f || u + v > 1.0f)
                    continue;
                if (dot(e2, r) * invDet > 0.0f)
                    ++crossings;
            }
        }
        if (crossings & 1u)
            return true;
    }
    return false;
}

// __anyhit__shadow's part for render-time Clip Geo, for every kind of ray: 1 = ignore this hit (a receiver's
// surface inside one of its cutters; a cutter's surface outside the receivers it cuts, or inside another of their
// cutters: so the cut faces are there for shadows, AO and subsurface too), 2 = accept it as it is (camera / bounce
// rays without cut-outs passed here; traceBlocked), 0 = go on as usual.
__device__ __noinline__ uint32_t clipAnyHit()
{
    const uint4 ci = params.clipInfo[optixGetInstanceId()];
    if (ci.y | ci.w)
    {
        const float3 p = optixGetWorldRayOrigin() + optixGetWorldRayDirection() * optixGetRayTmax();
        if (ci.y && clipInside(p, ci.y, params.clipTrees))
            return 1;
        if (ci.w && !clipInside(p, ci.z, params.clipReceiverTrees))
            return 1;
    }
    if (!(optixGetRayFlags() & OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT))
        return params.cutoutAnyHit ? 0u : 2u;
    return (optixGetPayload_3() & kClipOnly) ? 2u : 0u;
}

// Subsurface: the same body? (A Clip Geo receiver and its cut faces are one: the walk may leave through either.)
__device__ __forceinline__ bool sameBody(uint32_t a, uint32_t b)
{
    if (a == b)
        return true;
    if (!params.clipInfo)
        return false;
    const uint4 x = params.clipInfo[a], y = params.clipInfo[b];
    return (x.x & y.z) || (x.z & y.x) || (x.z & y.z) || (x.x && x.x == y.x); // (cut faces of one receiver too)
}

struct ProbeResult
{
    uint32_t exclude, front, frontMat;
    float frontT;
    uint32_t back;
    float coincide;
};

// Nested glass: what lies right ahead of a surface the path is crossing, found by a short ray whose
// any-hit (probe mode of __anyhit__shadow) notes every solid see-through surface except `exclude` (the
// one being crossed: walls lying on top of each other come back in either order, so the face culling
// of a plain ray can't tell them apart).
//   front / frontMat / frontT: the nearest surface the ray would enter, within the gap (~0u: none);
//   back: a surface it would leave at this very point (within `coincide`; ~0u: none).
__device__ __noinline__ void probeMedia(float3 p, float3 dir, float gap, uint32_t exclude, float time, ProbeResult& r)
{
    const float e = 1e-4f * fmaxf(1.0f, fmaxf(fabsf(p.x), fmaxf(fabsf(p.y), fabsf(p.z))));
    r.exclude = exclude;
    r.front = ~0u;
    r.frontMat = 0;
    r.frontT = 1e30f;
    r.back = ~0u;
    r.coincide = 3.0f * e;
    uint32_t p0, p1, p2 = 0, p3 = kShadowProbe;
    packPointer(&r, p0, p1);
    // (ENFORCE_ANYHIT: solid objects are flagged to skip any-hit programs; the probe wants every surface.)
    optixTrace(params.scene, p - dir * e, dir, 0.0f, e + fmaxf(gap, 2.0f * e), time, OptixVisibilityMask(VisProbe),
               OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | OPTIX_RAY_FLAG_ENFORCE_ANYHIT, 0, 1, 1, p0, p1, p2, p3);
}

// The medium a solid see-through object makes (IOR, absorption), from its material's plain values.
__device__ __forceinline__ void mediumOf(uint32_t materialId, float& ior, float3& sigmaA)
{
    const GpuMaterial& m = params.materials[materialId];
    ior = m.specularIor;
    sigmaA = f3(0.0f);
    if (m.transmissionDepth > 0.0f)
    {
        const float3 c = m.transmissionColor;
        sigmaA = f3(-logf(fminf(fmaxf(c.x, 1e-4f), 1.0f)), -logf(fminf(fmaxf(c.y, 1e-4f), 1.0f)),
                    -logf(fminf(fmaxf(c.z, 1e-4f), 1.0f))) * (1.0f / m.transmissionDepth);
    }
}

// Nested glass (kNested path tracers): the solid see-through objects a path is inside, the latest last.
// The latest decides what the ray travels through, so where a liquid overlaps the glass wall the liquid's
// surface is the boundary and the glass's inner wall is passed by. Kept in memory and handled in the two
// functions below, called only at such surfaces: the same code inside the path loop slowed every path
// ~70%, glass or not (measured 2026-11-26).
struct NestedState
{
    uint32_t instance[4], material[4];
    uint32_t count;
};
// What crossing the current surface does: far-side IOR / this side's, entries left and media entered.
struct NestedStep
{
    float eta;
    int leaveA, leaveB;
    uint32_t enterCount, enterInstance[2], enterMaterial[2];
    float3 sigmaA; // absorption of the medium after a change made by nestedCross itself
};

__device__ __forceinline__ int findMedium(const NestedState& st, uint32_t instance)
{
    int at = -1;
    for (uint32_t k = 0; k < st.count; ++k)
        if (st.instance[k] == instance)
            at = int(k);
    return at;
}

__device__ __forceinline__ void removeMedium(NestedState& st, int at)
{
    for (uint32_t k = uint32_t(at); k + 1 < st.count; ++k)
    {
        st.instance[k] = st.instance[k + 1];
        st.material[k] = st.material[k + 1];
    }
    --st.count;
}

// Crossing done (refracted, or the same IOR on both sides): returns the absorption of what the path is in now.
__device__ __noinline__ float3 nestedApply(NestedState& st, const NestedStep& sp)
{
    const int a = sp.leaveA > sp.leaveB ? sp.leaveA : sp.leaveB, b = sp.leaveA > sp.leaveB ? sp.leaveB : sp.leaveA;
    if (a >= 0)
        removeMedium(st, a);
    if (b >= 0)
        removeMedium(st, b);
    for (uint32_t k = 0; k < sp.enterCount; ++k)
    {
        if (st.count == 4u)
            removeMedium(st, 0); // too deep: forget the oldest
        st.instance[st.count] = sp.enterInstance[k];
        st.material[st.count] = sp.enterMaterial[k];
        ++st.count;
    }
    float ior;
    float3 sigmaA = f3(0.0f);
    if (st.count)
        mediumOf(st.material[st.count - 1], ior, sigmaA);
    return sigmaA;
}

// A path meets a solid see-through surface. Returns 0: shade it with sp.eta (sp says what a refraction
// does); 1: not a boundary, straight on; 2: straight on, and the medium changed (sp.sigmaA).
//   across: the direction through the surface (the probe measures gaps straight across).
__device__ __noinline__ uint32_t nestedCross(NestedState& st, NestedStep& sp, uint32_t instance, uint32_t materialId,
                                             bool front, float3 p, float3 across, float time)
{
    sp.eta = 0.0f;
    sp.leaveA = sp.leaveB = -1;
    sp.enterCount = 0;
    const int at = findMedium(st, instance);
    if (front ? at >= 0 : (at < 0 ? st.count > 0 : uint32_t(at) + 1 < st.count))
    {
        // Already inside it (entered where walls touch); leaving what it never entered; or a wall inside
        // something entered later. Not a boundary.
        if (!front && at >= 0)
            removeMedium(st, at);
        return 1;
    }
    if (!front && at < 0)
        return 0; // inside nothing it knows of (a camera under water): as without nesting (sp.eta 0)
    ProbeResult pr;
    probeMedia(p, across, front ? 0.0f : params.nestedGap, instance, time, pr); // (entering: only walls right here)
    if (!front)
        sp.leaveA = at;
    // A wall of something it is inside, at this very point: left here too.
    if (pr.back != ~0u)
        sp.leaveB = findMedium(st, pr.back);
    if (sp.leaveB == sp.leaveA)
        sp.leaveB = -1;
    if (front)
    {
        sp.enterInstance[sp.enterCount] = instance;
        sp.enterMaterial[sp.enterCount++] = materialId;
    }
    // Something entered right behind this surface: at this very point when entering (walls on top of each
    // other), within the gap when leaving (liquid against the glass).
    if (pr.front != ~0u && (!front || pr.frontT <= pr.coincide) && findMedium(st, pr.front) < 0)
    {
        sp.enterInstance[sp.enterCount] = pr.front;
        sp.enterMaterial[sp.enterCount++] = pr.frontMat;
    }
    // Far side: the last one entered, else what is left of the list.
    float n2 = 1.0f;
    if (sp.enterCount)
        n2 = params.materials[sp.enterMaterial[sp.enterCount - 1]].specularIor;
    else
        for (int k = int(st.count) - 1; k >= 0; --k)
            if (k != sp.leaveA && k != sp.leaveB)
            {
                n2 = params.materials[st.material[k]].specularIor;
                break;
            }
    const float n1 = st.count ? params.materials[st.material[st.count - 1]].specularIor : 1.0f;
    sp.eta = n2 / n1;
    if (fabsf(sp.eta - 1.0f) < 1e-4f)
    {
        // The same IOR on both sides: no boundary at all (refraction's half-vector would be undefined).
        sp.sigmaA = nestedApply(st, sp);
        return 2;
    }
    return 0;
}

} // namespace

// The nearest surface for node graphs (ambient occlusion, curvature, round corners): its distance (-1 if
// none), position, smoothed normal (as the mesh has it) and instance. One function for all of them: every
// trace call site in the module costs every render (measured 2026-11-26: a second one, +2.5%).
__device__ float bv::traceSurface(float3 origin, float3 dir, float tMax, float time, float3& position, float3& normal,
                                  uint32_t& instance)
{
    const Hit h = traceClosest(origin, dir, tMax, time);
    if (!h.found)
        return -1.0f;
    position = h.position;
    normal = h.shadingNormal;
    instance = h.instance;
    return h.distance;
}

namespace
{

// Shadow-ray flags in payload 3.
constexpr uint32_t kShadowReachedLight = 1u;
constexpr uint32_t kShadowPassedGlass = 2u;
constexpr uint32_t kShadowPassedCaster = 4u; // passed a caustic caster's glass (photon caustics' shadow override) // caustic casters' glass blocks this shadow ray (photon caustics bring that light)

} // namespace

#include "volume.h"

// A point in a glowing volume as a light sample: a cell by how brightly it can glow, a point in it; light =
// glow x the cell's volume / (its chance x distance^2) (distance kept at least half a voxel: a receiver inside the
// fire would otherwise get rare enormous values). Treated as a point light (no MIS): surfaces leave their smooth
// lobes to bounce rays (evalClosure noSharp) and rays after a matte / volume bounce don't count glow (track).
__device__ bool bv::volumeLightSample(const GpuLight& l, float3 x, float u1, float u2, LightSample& s, float tau)
{
    if (!params.volumeEmitCdf)
        return false;
    const GpuVolume& v = params.volumes[l.triFirst];
    const float* cdf = params.volumeEmitCdf + l.cdfFirst;
    float frac;
    const uint32_t k = findInterval(cdf, l.triCount, u1, frac);
    const int32_t c = params.volumeEmitCells[uint32_t(l.texture) + k];
    const GpuVolumeGrid& g = v.emission;
    const int32_t nx = g.cellCount[0], ny = g.cellCount[1];
    const int32_t cx = c % nx + g.cellLo[0], cy = (c / nx) % ny + g.cellLo[1], cz = c / (nx * ny) + g.cellLo[2];
    const uint32_t h = pcgHash(__float_as_uint(u2) ^ 0x2545F491u);
    const float u3 = float(h >> 8) * (1.0f / 16777216.0f);
    const float3 p = f3(float(cx * 8) + 8.0f * frac, float(cy * 8) + 8.0f * u2, float(cz * 8) + 8.0f * u3);
    float3 y = volume::xformPoint(g.indexToWorld, p);
    const float3 Le = volume::emissionAt(v, y);
    if (v.velocity[0].atlas)
        y = y + (y - volume::blurredPoint(v, y, tau)); // (motion blur: carried along its velocity to the ray's moment)
    if (Le.x + Le.y + Le.z <= 0.0f)
        return false;
    const float chance = cdf[k + 1] - cdf[k];
    const float3 d = y - x;
    const float d2 = dot(d, d);
    if (!(d2 > 0.0f) || !(chance > 0.0f))
        return false;
    const float dist = sqrtf(d2);
    s.wi = d * (1.0f / dist);
    s.distance = dist;
    s.delta = true;
    s.pdf = 1.0f;
    s.radiance = Le * (l.radius / (chance * fmaxf(d2, l.area * l.area)));
    return true;
}
// (Speed checks: -DBV_NO_VOLUMES compiles the volume code out of the full path tracers.)
#ifdef BV_NO_VOLUMES
constexpr bool kVolumes = false;
#else
constexpr bool kVolumes = true;
#endif

// Anything at all within tMax (ambient occlusion): no hit programs run, the first surface found ends it.
__device__ bool bv::traceBlocked(float3 origin, float3 dir, float tMax, float time)
{
    uint32_t r = 0, g = 0, b = 0, flags = kClipOnly;
    optixTrace(params.scene, origin, dir, 0.0f, tMax, time, OptixVisibilityMask(VisAO),
               (params.clipInfo ? OPTIX_RAY_FLAG_NONE : OPTIX_RAY_FLAG_DISABLE_ANYHIT) | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT |
                   OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT,
               0, 1, 1, r, g, b, flags);
    return !(flags & kShadowReachedLight);
}

namespace
{

// How much light gets from origin along dir up to tMax: 0 if blocked, tinted if it passes glass.
// passedGlass: the light came through glass on the way.
__device__ __forceinline__ float3 shadowTransmittance(float3 origin, float3 dir, float tMax, bool& passedGlass, float time,
                                                     bool* passedCaster = nullptr)
{
    uint32_t r = __float_as_uint(1.0f), g = r, b = r, flags = 0;
    // Solid objects (instances flagged DISABLE_ANYHIT, see applySolidFlags) end the ray at once, with no program
    // run: TERMINATE_ON_FIRST_HIT stops at the first ACCEPTED hit, and glass / cut-outs are never accepted (their
    // any-hit tints the light and ignores the hit), so the ray passes those and the miss then reports the light.
    optixTrace(params.scene, origin, dir, 0.0f, tMax, time, OptixVisibilityMask(VisShadow),
               OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0, 1, 1, // SBT offset, stride, miss index 1 (shadow)
               r, g, b, flags);
    passedGlass = (flags & kShadowPassedGlass) != 0;
    if (passedCaster)
        *passedCaster = (flags & kShadowPassedCaster) != 0;
    if (!(flags & kShadowReachedLight))
        return f3(0.0f);
    return f3(__uint_as_float(r), __uint_as_float(g), __uint_as_float(b));
}

// Shadow catcher: how much of one light sample reaches the point p (normal ng): 1 = lit, 0 = blocked, tinted
// through glass. The light is picked as for shading (by expected brightness), so the average over samples is the
// share of the light that gets through. A light below the surface tells nothing: counted as lit.
__device__ __noinline__ float3 catcherVisibility(float3 p, float3 ng, float u0, float u1, float u2, float time)
{
    if (params.lightCount == 0)
        return f3(1.0f);
    float pickPdf;
    const uint32_t index = pickLight(p, u0, pickPdf);
    const GpuLight& light = params.lights[index];
    LightSample ls;
    if (!light.shadows || !sampleLight(light, p, u1, u2, ls) || dot(ng, ls.wi) <= 0.0f)
        return f3(1.0f);
    bool passedGlass = false;
    return shadowTransmittance(offsetRay(p, ng), ls.wi, ls.distance * 0.9999f, passedGlass, time);
}

__device__ __forceinline__ float3 cosineAround(float3 n, float u1, float u2)
{
    float3 t, b;
    basis(n, t, b);
    const float3 l = cosineSample(u1, u2);
    return normalize(t * l.x + b * l.y + n * l.z);
}

// --- materials ---------------------------------------------------------------------------

// The material's values at a hit, with textures applied (node graphs ran in the closest hit).
template <bool kFull = false>
__device__ ResolvedMaterial resolveMaterial(const GpuMaterial& m, const Hit& hit, const ShadeCtx& ctx)
{
    const GpuTexRef* refs = &m.baseColorTex;
    const uint32_t fromGraph = m.graphInputs | m.networkInputs;
    const HitShading& sh = *hit.shading;
    auto graphValue = [&](uint32_t k) { return sh.graph[k]; };
    auto inputColor = [&](const GpuTexRef& ref, const ShadeCtx& c, float3 value) {
        const uint32_t k = uint32_t(&ref - refs);
        return (fromGraph >> k) & 1u ? rgb(graphValue(k)) : texColor(ref, c.uv, value, c.uvFootprint);
    };
    auto inputValue = [&](const GpuTexRef& ref, const ShadeCtx& c, float value) {
        const uint32_t k = uint32_t(&ref - refs);
        return (fromGraph >> k) & 1u ? channelOf(graphValue(k), ref.channel) : texValue(ref, c.uv, value, c.uvFootprint);
    };
    ResolvedMaterial r;
    r.baseColor = inputColor(m.baseColorTex, ctx, m.baseColor);
    r.baseWeight = m.baseWeight;
    r.metalness = clamp01(inputValue(m.metalnessTex, ctx, m.metalness));
    if constexpr (kFull) // (only the full programs use them; see prepareClosure)
    {
        r.diffuseRoughness = m.diffuseRoughness;
        r.specCurve = m.specCurve;
        r.coatCurve = m.coatCurve;
    }
    r.specularColor = inputColor(m.specularColorTex, ctx, m.specularColor);
    r.specularWeight = m.specularWeight;
    r.specularRoughness = clamp01(inputValue(m.specularRoughnessTex, ctx, m.specularRoughness));
    r.transmissionRoughness = m.transmissionRoughness;
    r.specularAnisotropy = clamp01(inputValue(m.specularAnisotropyTex, ctx, m.specularAnisotropy));
    r.specularRotation = m.specularRotation;
    r.specularIor = m.specularIor;
    r.thinFilmWeight = m.thinFilmWeight;
    const float filmSlot = inputValue(m.thinFilmThicknessTex, ctx, 1.0f); // (thin film's map, or the SSS radius map)
    r.thinFilmThickness = m.thinFilmThickness * filmSlot;
    r.thinFilmIor = m.thinFilmIor;
    r.transmissionColor = inputColor(m.transmissionColorTex, ctx, m.transmissionColor);
    r.transmissionWeight = m.transmissionWeight;
    r.transmissionSigmaA = f3(0.0f);
    if (m.transmissionDepth > 0.0f)
    {
        // Colour reached after travelling `depth` cm inside (Beer-Lambert).
        const float3 c = r.transmissionColor;
        r.transmissionSigmaA = f3(-logf(fminf(fmaxf(c.x, 1e-4f), 1.0f)), -logf(fminf(fmaxf(c.y, 1e-4f), 1.0f)),
                                  -logf(fminf(fmaxf(c.z, 1e-4f), 1.0f))) *
                               (1.0f / m.transmissionDepth);
    }
    r.subsurfaceColor = inputColor(m.subsurfaceColorTex, ctx, m.subsurfaceColor);
    r.subsurfaceWeight = clamp01(inputValue(m.subsurfaceWeightTex, ctx, m.subsurfaceWeight));
    r.subsurfaceRadius = (m.lobeFlags & LobeSssRadiusTex) ? m.subsurfaceRadius * fmaxf(filmSlot, 0.0f) : m.subsurfaceRadius;
    r.sheenColor = inputColor(m.sheenColorTex, ctx, m.sheenColor);
    r.sheenWeight = m.sheenWeight;
    r.sheenRoughness = m.sheenRoughness;
    r.coatColor = m.coatColor;
    r.coatTint = m.coatTint;
    r.diffuseUnderMetal = m.diffuseUnderMetal;
    r.coatWeight = clamp01(inputValue(m.coatWeightTex, ctx, m.coatWeight));
    r.coatRoughness = clamp01(inputValue(m.coatRoughnessTex, ctx, m.coatRoughness));
    r.coatIor = m.coatIor;
    r.emission = inputColor(m.emissionColorTex, ctx, m.emissionColor) * m.emissionWeight;
    r.opacity = clamp01(inputValue(m.opacityTex, ctx, m.opacity));
    r.thinWalled = m.thinWalled != 0;
    r.lobeFlags = m.lobeFlags;
    return r;
}

// Smoothed (and bumped) normals can lean so far from the true surface at silhouettes that the mirror
// direction of the view ray points into the object: the reflection there sees the object itself, and
// at that grazing angle Fresnel gives the reflection nearly all the weight, so a dark rim runs round
// every low-poly smooth object (BrianTest_Scene1's bent cylinders, 2026-12-11). Same idea as Cycles'
// ensure_valid_reflection and Redshift's shading-normal adaption: lean n towards the geometric normal
// ng just enough that the mirror direction stays above the surface. wo = towards the viewer, both
// normals faced to it. Only the few hits that need it pay for the search.
__device__ __forceinline__ float3 keepReflectionAbove(float3 n, float3 ng, float3 wo)
{
    const float cosG = dot(ng, wo);
    const float minUp = fminf(0.9f * cosG, 0.01f);
    float3 r = n * (2.0f * dot(n, wo)) - wo;
    if (dot(ng, r) >= minUp)
        return n;
    float lo = 0.0f, hi = 1.0f; // blend towards ng: hi always works (its mirror direction is wo's height)
    for (int i = 0; i < 8; ++i)
    {
        const float t = 0.5f * (lo + hi);
        const float3 m = normalize(n + (ng - n) * t);
        r = m * (2.0f * dot(m, wo)) - wo;
        if (dot(ng, r) >= minUp)
            hi = t;
        else
            lo = t;
    }
    return normalize(n + (ng - n) * hi);
}

// Bump maps made by node graphs: step in uv (with the matching step in space) between heights.
__device__ __forceinline__ bool hasPart(const GpuMaterial& m, unsigned k)
{
    return (m.networkParts & (1u << k)) != 0;
}

__device__ __forceinline__ mnode::Result evaluateNetwork(const GpuMaterial& m, const ShadeCtx& c, unsigned requested)
{
    MNodeCall call;
    call.program = m.network;
    call.point.position = {c.Po.x, c.Po.y, c.Po.z};
    call.point.normal = {c.No.x, c.No.y, c.No.z};
    call.point.u = c.uv.x;
    call.point.v = c.uv.y;
    call.requested = requested;
    call.footprint = c.uvFootprint;
    optixDirectCall<void, MNodeCall*>(m.network->callable, &call);
    return call.result;
}

constexpr float kGraphBumpStep = 1.0f / 2048.0f;

// Applies normal and bump maps to the (outward) shading normal n.
__device__ float3 detailNormal(const GpuMaterial& m, const Hit& hit, const ShadeCtx& ctx, float3 n)
{
    if (m.normalMapTex.texture >= 0 || m.normalMapTex.program >= 0)
    {
        const float3 c = m.normalMapTex.program >= 0 ? hit.shading->normalMapValue
                                                     : texColor(m.normalMapTex, ctx.uv, f3(0.5f, 0.5f, 1.0f), ctx.uvFootprint);
        float3 v = c * 2.0f - f3(1.0f);
        if (m.normalMapFlipY)
            v.y = -v.y;
        float3 t = hit.tangent - n * dot(n, hit.tangent);
        if (dot(t, t) > 1e-12f)
        {
            t = normalize(t);
            const float3 b = cross(n, t) * hit.tangentSign;
            const float3 mapped = normalize(t * v.x + b * v.y + n * v.z);
            n = normalize(lerp(n, mapped, m.normalMapStrength));
        }
    }
    if (m.networkBump != 0xff || m.bumpMapTex.texture >= 0 || m.bumpMapTex.program >= 0)
    {
        // Height differences one texel apart, turned into a tilt of the surface.
        const GpuTexRef& ref = m.bumpMapTex;
        float du = kGraphBumpStep, dv = kGraphBumpStep, h0, hu, hv;
        if (m.networkBump != 0xff || ref.program >= 0)
        {
            const float* h = hit.shading->bumpHeight;
            h0 = h[0];
            hu = h[1];
            hv = h[2];
        }
        else
        {
            const GpuTexture& tex = params.textures[ref.texture];
            // One texel apart, or the ray's footprint when that's wider (far away: the blurrier mip
            // level, a step as wide as what the pixel covers).
            du = fmaxf(1.0f / (fmaxf(float(tex.width), 1.0f) * fmaxf(fabsf(ref.scale.x), 1e-6f)), ctx.uvFootprint);
            dv = fmaxf(1.0f / (fmaxf(float(tex.height), 1.0f) * fmaxf(fabsf(ref.scale.y), 1e-6f)), ctx.uvFootprint);
            h0 = texValue(ref, hit.uv, 0.0f, ctx.uvFootprint);
            hu = texValue(ref, make_float2(hit.uv.x + du, hit.uv.y), 0.0f, ctx.uvFootprint);
            hv = texValue(ref, make_float2(hit.uv.x, hit.uv.y + dv), 0.0f, ctx.uvFootprint);
        }
        const float dhdu = (hu - h0) / du * m.bumpHeight;
        const float dhdv = (hv - h0) / dv * m.bumpHeight;
        float3 n0 = cross(hit.dpdu, hit.dpdv);
        float3 nb = cross(hit.dpdu + n * dhdu, hit.dpdv + n * dhdv);
        if (dot(n0, n0) > 1e-20f && dot(nb, nb) > 1e-20f)
        {
            if (dot(n0, n) < 0.0f)
            {
                n0 = -n0;
                nb = -nb;
            }
            n = normalize(n + normalize(nb) - normalize(n0));
        }
    }
    return n;
}

// --- lights ------------------------------------------------------------------------------

// Light sampling at a shading point: picks one light, aims a shadow ray at it.
// c: the material (nullptr = a plain diffuse exit point with normal n, after a subsurface walk).
// rough: the path already bounced off something matte or rough (with caustics off, from here the
// bounce ray won't count sun and area lights, so light sampling gets full weight; the dome is
// always combined normally).
// matte / refracted (optional, for AOVs): receive the parts of the result from matte lobes and
// from refraction; the rest is reflection.
template <bool kBeck = true, bool kHair = false>
__device__ float3 directLight(const Closure* c, float3 position, float3 ng, float3 n, bool rough, Rng& rng,
                              float3* matte = nullptr, float3* refracted = nullptr, bool receiveShadows = true,
                              float time = 0.5f, int sphereSide = 0, bool photonCaster = false, const float4* phase = nullptr,
                              int tile = -1)
{
    // tile: the screen tile whose learned light choice applies here (a path's first surface), -1 = none.
    // phase (kHair programs): a scattering point inside a volume instead of a surface: xyz = the direction the
    // light travels on (the path's ray), w = Henyey-Greenstein g. c is null then.
    // photonCaster (kHair programs): a caustic caster's smooth surface reached after a matte bounce. Its
    // reflection of a light that fires caustic photons is left out: those photons already bring that light
    // to the matte surface (counted twice, a metal ring's reflection caustic came out 27% too bright).
    // sphereSide: the surface is a built-in sphere's, seen from outside (1) or inside (-1); 0: not one.
    // A shadow ray that starts inside the sphere can't hit the sphere (OptiX: hollow) and would miss
    // its far wall. So one that heads into the sphere starts just OUTSIDE it instead: it then meets
    // the sphere at once, and __anyhit__shadow counts that as the one wall still to cross.
    // (Handing the material in to work the wall out here cost 23% on every render: its address taken.)
    const bool caustics = params.caustics != 0;
    if (params.lightCount == 0)
        return f3(0.0f);
    float pickPdf;
    const float* learned = tile >= 0 ? params.lightStats + size_t(tile) * kLightStatsStride : nullptr;
    const uint32_t index = pickLight(position, rng.next(), pickPdf, learned);
    const GpuLight& light = params.lights[index];

    // A glowing volume isn't light-sampled from inside a volume (the bounce ray collects its glow on the way: a
    // light sample a hair's breadth from a glowing voxel would be enormous). (The pick still counts: unbiased.)
    LightSample ls;
    bool sampled;
    if constexpr (kHair && kVolumes)
    {
        if (light.type == LightVolume)
        {
            if (phase)
                return f3(0.0f);
            sampled = volumeLightSample(light, position, rng.next(), rng.next(), ls, time);
        }
        else
            sampled = sampleLight(light, position, rng.next(), rng.next(), ls);
    }
    else
        sampled = sampleLight(light, position, rng.next(), rng.next(), ls);
    if (!sampled)
        return f3(0.0f);

    const float side = dot(ng, ls.wi);
    if (!(kHair && kVolumes && phase) && (c ? (side <= 0.0f && !closureTransmits(*c)) : (side <= 0.0f || dot(n, ls.wi) <= 0.0f)))
        return f3(0.0f);

    // The shadow ray first: whether the light came through glass decides what is evaluated below.
    // (Tried and dropped, both measured: keeping the smooth-lobe part in every evaluation, +10% on
    // all renders; evaluating twice in a loop around the shadow ray, +65%.)
    float3 tr = f3(1.0f);
    bool passedGlass = false;
    if (light.shadows && receiveShadows)
    {
        const bool intoSphere = sphereSide != 0 && (sphereSide > 0) == (side < 0.0f);
        bool passedCaster = false;
        tr = shadowTransmittance(offsetRay(position, (side > 0.0f) != intoSphere ? ng : -ng), ls.wi, ls.distance * 0.9999f,
                                 passedGlass, time, &passedCaster);
        // Photon caustics' Override Refraction Shadows (GpuLight::shadows bit 2, set only when this render
        // has photons): a caustic caster's glass blocks this light; its photons bring the light through.
        // (Told by the shadow ray afterwards: handing the switch into the ray cost every render ~0.8%.)
        if (passedCaster && (light.shadows & 2u))
            return f3(0.0f);
        // Volumes on the way (full path tracers only).
        if constexpr (kHair && kVolumes)
            if (params.volumeCount && (tr.x + tr.y + tr.z) > 0.0f)
                tr *= volume::transmittance(position, ls.wi, ls.distance * 0.9999f, VisShadow, rng, time);
    }
    if (tr.x + tr.y + tr.z <= 0.0f)
        return f3(0.0f);

    float3 f;
    float bsdfPdf, cosine;
    if (c)
    {
        const float3 local = toLocal(*c, ls.wi);
        const uint32_t glass = !rough ? GlassSkipEntering : (caustics ? GlassSkipThin : GlassSkipAll);
        // Light that came through glass onto a path that still sees lights by bouncing: the smooth
        // reflection lobes get it from the bounce (see evalClosure), not here as well.
        // (Glowing volumes too: their light reaches smooth lobes by bounce rays, see volumeLightSample.)
        const bool noSharp = (passedGlass && !rough && !caustics) || light.type == LightVolume;
        if (light.scaled)
        {
            // Redshift's ray contribution scales: matte, reflection and refraction parts apart.
            float3 m, r;
            f = evalClosure<kBeck, kHair>(*c, local, bsdfPdf, glass, &m, &r, noSharp);
            const float3 reflection = f - m - r;
            m *= light.scaleDiffuse;
            r *= light.scaleTransmission;
            f = m + r + reflection * light.scaleReflection;
            if (matte)
                *matte = m;
            if (refracted)
                *refracted = r;
        }
        else
            f = evalClosure<kBeck, kHair>(*c, local, bsdfPdf, glass, matte, refracted, noSharp);
        if constexpr (kHair)
            if (photonCaster && light.photonCount && params.photonCells[0])
            {
                float3 m, r;
                evalClosure<kBeck, kHair>(*c, local, bsdfPdf, glass, &m, &r, noSharp);
                f = m + r;
                if (matte)
                    *matte = m;
                if (refracted)
                    *refracted = r;
            }
        cosine = fabsf(local.z);
    }
    else if (kHair && kVolumes && phase)
    {
        // Inside a volume: the phase function (light turning from its way, -ls.wi reversed, to the ray's).
        const float p = volume::hgPhase(dot(ls.wi, f3(phase->x, phase->y, phase->z)), phase->w);
        f = f3(p);
        bsdfPdf = p;
        cosine = 1.0f;
    }
    else
    {
        cosine = dot(n, ls.wi);
        f = f3(kInvPi * light.scaleDiffuse); // subsurface exit: matte
        bsdfPdf = cosine * kInvPi;
        if (matte)
            *matte = f;
        if (refracted)
            *refracted = f3(0.0f);
    }
    if (f.x + f.y + f.z <= 0.0f)
        return f3(0.0f);

    // MIS with bounce rays, except where bounce rays won't count this light: after a rough
    // bounce with caustics off (sun and area lights), or where the light comes through glass (a
    // bounce ray in this direction would refract and isn't counted).
    const float lightPdf = ls.pdf * pickPdf;
    float w = 1.0f;
    if (!ls.delta && !passedGlass && (light.type == LightDome || !rough || caustics))
        w = misWeight(lightPdf, bsdfPdf);
    const float3 scale = tr * ls.radiance * (cosine * w / lightPdf);
    if (matte)
        *matte *= scale;
    if (refracted)
        *refracted *= scale;
    const float3 result = f * scale;
    if (learned)
    {
        // What this light gave here (as a share of all lights' light: the result x the chance of the pick).
        const float gave = (0.2126f * result.x + 0.7152f * result.y + 0.0722f * result.z) * pickPdf;
        if (gave > 0.0f && gave < 1e12f)
            atomicAdd(&params.lightStatsNew[size_t(tile) * kLightStatsStride + index], gave);
    }
    return result;
}

// A light's contribution scale for what the last bounce was (0 matte, 1 reflection, 2 refraction).
__device__ __forceinline__ float lobeScale(const GpuLight& l, uint32_t lobe)
{
    return lobe == 1 ? l.scaleReflection : lobe == 2 ? l.scaleTransmission : l.scaleDiffuse;
}

// --- AOVs and pixel filter ---------------------------------------------------------------

// Adds to an AOV's running sum (if that AOV is on).
__device__ __forceinline__ void addAov(uint32_t id, uint32_t pixel, float3 v)
{
    const int32_t slot = params.aovSlot[id];
    if (slot < 0 || !isFinite(v))
        return;
    float4& a = params.aovs[size_t(slot) * params.width * params.height + pixel];
    a.x += v.x;
    a.y += v.y;
    a.z += v.z;
}

// Counts one camera sample hitting `id` in the pixel's Cryptomatte cells for a type.
__device__ __forceinline__ void addCrypto(uint32_t type, uint32_t pixel, float id)
{
    const int32_t slot = params.cryptoSlot[type];
    if (slot < 0)
        return;
    uint2* cell = params.crypto + (size_t(slot) * params.width * params.height + pixel) * kCryptoSlots;
    const uint32_t bits = __float_as_uint(id);
    for (uint32_t k = 0; k < kCryptoSlots; ++k)
    {
        const uint2 c = cell[k];
        if (c.y == 0u) // empty cell: first sample of this ID
        {
            cell[k] = make_uint2(bits, __float_as_uint(1.0f));
            return;
        }
        if (c.x == bits)
        {
            cell[k].y = __float_as_uint(__uint_as_float(c.y) + 1.0f);
            return;
        }
    }
    // More than kCryptoSlots IDs in one pixel: the rest is dropped (tiny slivers).
}

// -1..1 with a triangle (tent) distribution.
__device__ __forceinline__ float sampleTent(float u)
{
    return u < 0.5f ? sqrtf(2.0f * u) - 1.0f : 1.0f - sqrtf(2.0f - 2.0f * u);
}

// Where in (or around) the pixel a camera ray goes, relative to the pixel centre. Samples are
// spread by the filter's shape and all count equally ("filter importance sampling"), which keeps
// each pixel's noise its own (good for the denoiser).
__device__ __forceinline__ float2 filterOffset(float u1, float u2)
{
    const float size = fmaxf(params.filterSize, 1e-3f);
    const float half = 0.5f * size;
    switch (params.filterType)
    {
    case FilterGauss:
    {
        // Gaussian cut off at +-size/2 (3 standard deviations).
        const float sigma = size * (1.0f / 6.0f);
        const float r = sigma * sqrtf(-2.0f * logf(fmaxf(1.0f - u1, 1e-12f)));
        const float phi = 2.0f * kPi * u2;
        return make_float2(fminf(fmaxf(r * cosf(phi), -half), half), fminf(fmaxf(r * sinf(phi), -half), half));
    }
    case FilterTriangle:
        return make_float2(sampleTent(u1) * half, sampleTent(u2) * half);
    default:
        return make_float2((u1 - 0.5f) * size, (u2 - 0.5f) * size);
    }
}

// --- AO and motion-vector AOVs --------------------------------------------------------------

// Ambient Occlusion AOV at a camera hit: one ray in the spread cone around n.
__device__ float3 aoAov(float3 p, float3 n, Rng& rng, float time)
{
    const float spread = fminf(fmaxf(params.aoSpread, 0.01f), 1.0f);
    const float cosMax = cosf(spread * 0.5f * kPi);
    float3 t, b;
    basis(n, t, b);
    const float cosT = 1.0f - rng.next() * (1.0f - cosMax);
    const float sinT = sqrtf(fmaxf(0.0f, 1.0f - cosT * cosT));
    const float phi = 2.0f * kPi * rng.next();
    const float3 d = t * (sinT * cosf(phi)) + b * (sinT * sinf(phi)) + n * cosT;
    const float length = aoRayLength(params.aoMaxDistance, params.aoFalloff, rng.next());
    const bool blocked = traceBlocked(offsetRay(p, n), d, length, time);
    return blocked ? params.aoDark : params.aoBright;
}

// Where a world point lands on the image of a camera, in pixels (x right, y up). False if behind.
__device__ bool projectToImage(const GpuCamera& cam, float3 p, float2& px)
{
    const float3 d = p - cam.position;
    const float fl = length(cam.forward);
    const float z = dot(d, cam.forward) / fl;
    if (z <= 1e-6f)
        return false;
    const float rl = length(cam.right), ul = length(cam.up);
    if (cam.orthographic)
    {
        px = make_float2((dot(d, cam.right) / (rl * rl) + 1.0f) * 0.5f * params.width,
                         (dot(d, cam.up) / (ul * ul) + 1.0f) * 0.5f * params.height);
        return true;
    }
    const float sx = dot(d, cam.right) / rl * (fl / z) / rl;
    const float sy = dot(d, cam.up) / ul * (fl / z) / ul;
    px = make_float2((sx + 1.0f) * 0.5f * params.width, (sy + 1.0f) * 0.5f * params.height);
    return true;
}

__device__ float3 xfPoint(const float4* rows, float3 p)
{
    return f3(rows[0].x * p.x + rows[0].y * p.y + rows[0].z * p.z + rows[0].w,
              rows[1].x * p.x + rows[1].y * p.y + rows[1].z * p.z + rows[1].w,
              rows[2].x * p.x + rows[2].y * p.y + rows[2].z * p.z + rows[2].w);
}

// Motion Vectors AOV at a camera hit: how far the point moves on the image over one frame.
__device__ float3 motionAov(const Hit& hit)
{
    float2 mv = make_float2(0.0f, 0.0f);
    if (params.instanceMotion)
    {
        float3 v = f3(0.0f); // the point's own movement (deforming meshes, particles), object space
        if (hit.geom && hit.geom->motion)
        {
            if (hit.geom->type == GeomType::Spheres)
                v = hit.geom->motion[hit.prim];
            else
            {
                const uint3 tri = hit.geom->indices[hit.prim];
                const float w0 = 1.0f - hit.bary.x - hit.bary.y;
                v = hit.geom->motion[tri.x] * w0 + hit.geom->motion[tri.y] * hit.bary.x + hit.geom->motion[tri.z] * hit.bary.y;
            }
        }
        const float4* m = params.instanceMotion + size_t(hit.instance) * 6;
        const float3 a = xfPoint(m, hit.objPosition - v * 0.5f);
        const float3 b = xfPoint(m + 3, hit.objPosition + v * 0.5f);
        float2 pa, pb;
        if (projectToImage(params.cameraStart, a, pa) && projectToImage(params.cameraEnd, b, pb))
            mv = make_float2(pb.x - pa.x, pb.y - pa.y);
    }
    mv = make_float2(mv.x / params.motionKeySpan, mv.y / params.motionKeySpan); // per frame
    if (params.motionRaw)
        return f3(mv.x, mv.y, 0.0f);
    const float inv = 1.0f / fmaxf(params.motionMax, 1e-3f);
    return f3(clamp01(mv.x * inv * 0.5f + 0.5f), clamp01(mv.y * inv * 0.5f + 0.5f), 0.0f);
}

// --- subsurface ----------------------------------------------------------------------------

// Distance from p (inside the sphere) along d to the sphere's surface.
__device__ __forceinline__ float sphereExitDistance(float3 p, float3 d, float4 sphere)
{
    const float3 oc = p - f3(sphere.x, sphere.y, sphere.z);
    const float b = dot(oc, d);
    const float c = dot(oc, oc) - sphere.w * sphere.w;
    return fmaxf(0.0f, -b + sqrtf(fmaxf(0.0f, b * b - c)));
}

// Random walk inside an object (Cycles' random-walk subsurface, simplified).
// Starts just inside at `entry` heading `dir`; on success returns the exit point and the
// outward normal there, and multiplies `throughput` by the walk's colour.
// sphere.w > 0: the object is a built-in sphere; the exit is then computed exactly instead
// of traced (exact, and much faster for particles; rays starting just inside a built-in
// sphere can also slip through it unseen).
// instance: the object walked through; other objects inside it (wires, cores) are passed through,
// like Redshift's "Only Self" (light leaving into them was lost before).
// surfacePoint / surfaceNormal: where the light came in (the normal facing out).
// With LobeSssSpread the light instead comes out near where it went in, at a distance drawn from a
// diffusion profile (Burley's two exponentials, width `radius` per channel): a probe ray along the
// normal (or, less often, along the surface) from a point that far away finds the surface there.
// It uses the walk's own trace below, as its first and only step.
__device__ bool subsurfaceWalk(const ResolvedMaterial& m, float4 sphere, float3 entry, float3 dir, float3& throughput,
                               Rng& rng, float3& exitPos, float3& exitNormal, float time, uint32_t instance,
                               float3 surfacePoint, float3 surfaceNormal)
{
    const float3 radius = f3(fmaxf(m.subsurfaceRadius.x, 1e-4f), fmaxf(m.subsurfaceRadius.y, 1e-4f),
                             fmaxf(m.subsurfaceRadius.z, 1e-4f));
    const bool spread = (m.lobeFlags & LobeSssSpread) != 0;
    float probeLength = 0.0f;
    float3 spreadWeight = f3(1.0f);
    // Light through thin parts (spread mode): Redshift's subsurface also lets light through from the far side.
    // Measured on sheets lit only from behind (Redshift 2026 SubSurfaceScatter, ray-traced; share of the lit
    // level that comes through, red channel: 26% through 0.2 cm, 6.4% through 0.5 cm, 1.2% through 1 cm) it
    // follows kSssThrough x (e^(-T/d) + 3 e^(-T/3d)) / 4 per channel, d = kSssThroughWidth x our spread width:
    // the diffusion profile's two exponentials summed over the far side. A share of the samples (kSssBackShare)
    // probes straight through from the entry point instead of along the surface. sssSideProbes bit 8: off.
    // (Render settings scale it: sssThroughAmount the strength, sssThroughDepth the reach; more samples go that
    // way as it grows.)
    const float kSssBackShare = fminf(0.15f * fmaxf(1.0f, sqrtf(params.sssThroughAmount * params.sssThroughDepth)), 0.5f);
    // (sssSpreadRatio: the reach was measured against the scatter radius; our spread width is that x a fitted factor.)
    const float kSssThrough = 0.45f * params.sssThroughAmount,
                kSssThroughWidth = 0.62f * params.sssSpreadRatio * fmaxf(params.sssThroughDepth, 1e-3f);
    bool backProbe = false;
    if (spread)
    {
        // A colour channel by how much light it carries, then a distance from its profile.
        const float3 carried = throughput * m.subsurfaceColor;
        const float sum = carried.x + carried.y + carried.z;
        if (!(sum > 0.0f))
            return false;
        const float3 chanProb = carried * (1.0f / sum);
        const float u = rng.next();
        const float d = u < chanProb.x ? radius.x : (u < chanProb.x + chanProb.y ? radius.y : radius.z);
        const float longShare = params.sssLongShare; // (Burley: three quarters)
        const float r = -logf(fmaxf(1.0f - rng.next(), 1e-12f)) * (rng.next() < longShare ? 3.0f * d : d);
        // (profile density at r for a width w: (1 - share) e^(-r/w)/w + share e^(-r/3w)/3w)
        const float a1 = 1.0f - longShare, a3 = longShare / 3.0f;
        const float3 density = f3((a1 * __expf(-r / radius.x) + a3 * __expf(-r / (3.0f * radius.x))) / radius.x,
                                  (a1 * __expf(-r / radius.y) + a3 * __expf(-r / (3.0f * radius.y))) / radius.y,
                                  (a1 * __expf(-r / radius.z) + a3 * __expf(-r / (3.0f * radius.z))) / radius.z);
        const float mixed = dot(chanProb, density);
        spreadWeight = m.subsurfaceColor * density * (1.0f / fmaxf(mixed, 1e-20f));
        // Where: a point r away from the entry in the surface's plane, found by a probe along the
        // normal. (Probing along the surface as well, as the textbook method does to reach round
        // curves, came out round the side of thin tubes: 10% of the red lost against Redshift.)
        float3 t1, t2;
        basis(surfaceNormal, t1, t2);
        const float pick = (params.sssSideProbes & 1u) ? rng.next() : 0.0f;
        const float3 axis = pick < 0.5f ? surfaceNormal : (pick < 0.75f ? t1 : t2);
        const float3 e1 = pick < 0.5f ? t1 : (pick < 0.75f ? t2 : surfaceNormal);
        const float3 e2 = pick < 0.5f ? t2 : (pick < 0.75f ? surfaceNormal : t1);
        const float phi = 2.0f * kPi * rng.next();
        const float3 offset = (e1 * cosf(phi) + e2 * sinf(phi)) * r;
        exitPos = surfacePoint;
        exitNormal = surfaceNormal;
        if (sphere.w > 0.0f)
        {
            // Built-in sphere: that point, pushed out onto the sphere.
            const float3 centre = f3(sphere.x, sphere.y, sphere.z);
            const float3 out = surfacePoint + offset - centre;
            if (dot(out, out) > 1e-12f)
            {
                exitNormal = normalize(out);
                exitPos = centre + exitNormal * sphere.w;
            }
            throughput *= spreadWeight;
            return isFinite(throughput);
        }
        backProbe = !(params.sssSideProbes & 8u) && rng.next() < kSssBackShare;
        if (backProbe)
        {
            // Straight through from (near) where the light went in, as far as light still comes through (1%).
            const float widest = kSssThroughWidth * fmaxf(radius.x, fmaxf(radius.y, radius.z));
            entry = surfacePoint + offset - surfaceNormal * 1e-3f;
            dir = -surfaceNormal;
            probeLength = 13.8f * widest;
        }
        else
        {
            const float reach = 1.5f * r + 2.0f * d;
            entry = surfacePoint + offset + axis * reach;
            dir = -axis;
            probeLength = 2.0f * reach;
            if (!(params.sssSideProbes & 8u))
                spreadWeight *= 1.0f / (1.0f - kSssBackShare);
        }
    }
    const float3 sigmaT = f3(1.0f / radius.x, 1.0f / radius.y, 1.0f / radius.z);
    const float3 albedo = f3(subsurfaceAlbedo(m.subsurfaceColor.x), subsurfaceAlbedo(m.subsurfaceColor.y),
                             subsurfaceAlbedo(m.subsurfaceColor.z));
    const float3 sigmaS = sigmaT * albedo;

    float3 pos = entry;
    float3 walkWeight = f3(1.0f);
    for (uint32_t step = 0; step < params.maxSubsurfaceSteps; ++step)
    {
        // Pick a colour channel to set the step length (by how much that channel still carries),
        // then weigh by the average over all channels so every colour stays correct.
        const float3 w = throughput * walkWeight;
        const float sum = w.x + w.y + w.z;
        if (!(sum > 0.0f))
            return false;
        const float3 chanProb = w * (1.0f / sum);
        float t = probeLength;
        if (!spread)
        {
            const float u = rng.next();
            const float st = u < chanProb.x ? sigmaT.x : (u < chanProb.x + chanProb.y ? sigmaT.y : sigmaT.z);
            t = -logf(fmaxf(1.0f - rng.next(), 1e-12f)) / st;
        }

        bool leaves = false;
        float leaveDistance = 0.0f;
        if (sphere.w > 0.0f)
        {
            leaveDistance = sphereExitDistance(pos, dir, sphere);
            if (leaveDistance < t)
            {
                leaves = true;
                exitPos = pos + dir * leaveDistance;
                const float3 centre = f3(sphere.x, sphere.y, sphere.z);
                exitNormal = normalize(exitPos - centre);
                exitPos = centre + exitNormal * sphere.w; // exactly on the surface
            }
        }
        else
        {
            // The nearest surface of this same object within t (others are skipped over). With LobeSssAll
            // (Redshift's Include Mode "All Objects") another object's surface counts too if its material has
            // subsurface: light then spreads across touching pieces of tissue as if they were one (measured in
            // Redshift: two slabs side by side read exactly as one slab; a matte neighbour gives nothing).
            const bool anyObject = (m.lobeFlags & LobeSssAll) != 0;
            // (Test switch, sssSideProbes bit 32: the straight-through probe takes any object's far side.)
            const bool backAny = backProbe && (params.sssSideProbes & 32u);
            Hit hit = traceClosest(pos, dir, t, time);
            float skipped = 0.0f;
            // What the ray passes by: other objects (unless they count, see above); for a probe straight through,
            // surfaces facing us (it looks for where the light leaves). A spread probe takes the nearest surface
            // either way round (seen from inside too: light that went in on a lit face close by), except a wall
            // met from inside whose far side is inside another subsurface object: a seam between two touching
            // pieces, which read as one piece in Redshift (measured). The probe goes on into the neighbour.
#pragma unroll 1
            for (int k = 0; k < 8 && hit.found; ++k)
            {
                const float facing = dot(hit.geomNormal, dir);
                bool pass = !sameBody(hit.instance, instance) && !(anyObject && params.materials[hit.materialId].subsurfaceWeight > 0.0f) && !backAny;
                float jump = 1e-4f;
                if (backProbe)
                    pass = pass || facing <= 0.0f;
                else if (spread && anyObject && !pass && facing > 0.0f)
                {
                    // (Is the far side of this wall inside another subsurface object? Then the next surface on is
                    // that object's, met from inside too. Walls lying exactly on each other give no second hit to
                    // go by, so a long look ahead it is.)
                    const Hit next = traceClosest(pos + dir * (skipped + hit.distance + 1e-4f), dir, 100.0f, time);
                    if (next.found && next.instance != hit.instance && dot(next.geomNormal, dir) > 0.0f &&
                        params.materials[next.materialId].subsurfaceWeight > 0.0f)
                        pass = true;
                }
                if (!pass)
                    break;
                skipped += hit.distance + jump;
                hit = traceClosest(pos + dir * skipped, dir, t - skipped, time);
            }
            if (hit.found && (backAny || sameBody(hit.instance, instance) || (anyObject && params.materials[hit.materialId].subsurfaceWeight > 0.0f)))
                hit.distance += skipped;
            else
                hit.found = 0;
            if (hit.found)
            {
                leaves = true;
                leaveDistance = hit.distance;
                float3 ng = hit.geomNormal;
                if (!spread && dot(ng, dir) < 0.0f)
                    ng = -ng; // outward = along the walk (the probe: the mesh's own outward normal)
                exitNormal = ng;
                exitPos = hit.position;
            }
        }
        if (spread)
        {
            // The probe found the surface there (exitPos / exitNormal), or nothing: then the light
            // comes out where it went in (set above), or is lost (sssSideProbes bit 2).
            if (!leaves && ((params.sssSideProbes & 2u) || backProbe))
                return false;
            if (backProbe)
            {
                const float3 w = radius * kSssThroughWidth;
                const float T = leaveDistance;
                spreadWeight = m.subsurfaceColor * (kSssThrough * 0.25f / kSssBackShare) *
                               f3(__expf(-T / w.x) + 3.0f * __expf(-T / (3.0f * w.x)), __expf(-T / w.y) + 3.0f * __expf(-T / (3.0f * w.y)),
                                  __expf(-T / w.z) + 3.0f * __expf(-T / (3.0f * w.z)));
            }
            throughput *= spreadWeight;
            return isFinite(throughput);
        }
        if (leaves)
        {
            // Left the object before scattering again.
            const float3 tr = exp3(sigmaT * -leaveDistance);
            const float pdf = dot(chanProb, tr);
            walkWeight *= tr * (1.0f / pdf);
            throughput *= walkWeight;
            return isFinite(throughput);
        }

        // Scatter inside: lose some light, pick a new direction (isotropic).
        const float3 tr = exp3(sigmaT * -t);
        const float pdf = dot(chanProb, sigmaT * tr);
        walkWeight *= sigmaS * tr * (1.0f / pdf);
        pos = pos + dir * t;
        dir = sampleSphere(rng.next(), rng.next());

        // Long walks that carry little light end early (and survivors are boosted).
        if (step > 8)
        {
            const float keep = fminf(maxComponent(walkWeight), 0.99f);
            if (rng.next() >= keep)
                return false;
            walkWeight *= 1.0f / keep;
        }
    }
    return false;
}

// Sphere latitude/longitude UVs and surface directions, in object space.
__device__ __forceinline__ void sphereUv(float3 nObj, float radius, float2& uv, float3& dpdu, float3& dpdv)
{
    const float phi = atan2f(nObj.z, nObj.x);
    const float theta = acosf(fminf(fmaxf(nObj.y, -1.0f), 1.0f));
    uv = make_float2(phi * (0.5f * kInvPi) + 0.5f, 1.0f - theta * kInvPi);
    const float st = sinf(theta), ct = cosf(theta), sp = sinf(phi), cp = cosf(phi);
    dpdu = f3(-st * sp, 0.0f, st * cp) * (2.0f * kPi * radius);
    dpdv = f3(ct * cp, -st, ct * sp) * (-kPi * radius);
}

// After a hit on a built-in sphere: the new ray heads into it (remember the sphere) or away from it.
__device__ __forceinline__ void enterOrLeaveSphere(HitShading& shading, const Hit& hit, float3 dir)
{
    shading.insideSphere = dot(dir, hit.geomNormal) < 0.0f ? hit.sphere : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    shading.insideMaterial = hit.materialId;
    shading.insideInstance = hit.instance;
}

// --- photon caustics ---------------------------------------------------------------------

__device__ __forceinline__ uint32_t photonHash(int x, int y, int z)
{
    return (uint32_t(x) * 73856093u) ^ (uint32_t(y) * 19349663u) ^ (uint32_t(z) * 83492791u);
}

// Unit normal <-> one 32-bit value (octahedral, 16 bits each).
__device__ __forceinline__ float packNormal(float3 n)
{
    const float s = fabsf(n.x) + fabsf(n.y) + fabsf(n.z);
    float u = n.x / s, v = n.y / s;
    if (n.z < 0.0f)
    {
        const float pu = (1.0f - fabsf(v)) * (u >= 0.0f ? 1.0f : -1.0f);
        const float pv = (1.0f - fabsf(u)) * (v >= 0.0f ? 1.0f : -1.0f);
        u = pu;
        v = pv;
    }
    const uint32_t qu = uint32_t(fminf(fmaxf(u * 0.5f + 0.5f, 0.0f), 1.0f) * 65535.0f + 0.5f);
    const uint32_t qv = uint32_t(fminf(fmaxf(v * 0.5f + 0.5f, 0.0f), 1.0f) * 65535.0f + 0.5f);
    return __uint_as_float(qu | (qv << 16));
}
__device__ __forceinline__ float3 unpackNormal(float packed)
{
    const uint32_t q = __float_as_uint(packed);
    float u = float(q & 0xFFFFu) / 65535.0f * 2.0f - 1.0f, v = float(q >> 16) / 65535.0f * 2.0f - 1.0f;
    float z = 1.0f - fabsf(u) - fabsf(v);
    if (z < 0.0f)
    {
        const float pu = (1.0f - fabsf(v)) * (u >= 0.0f ? 1.0f : -1.0f);
        const float pv = (1.0f - fabsf(u)) * (v >= 0.0f ? 1.0f : -1.0f);
        u = pu;
        v = pv;
    }
    return normalize(f3(u, v, z));
}

// Photons (on n's side) within `radius` of p, summed, using the grid of `level` (its cells at least that
// wide). count: how many.
__device__ __forceinline__ float3 photonSum(float3 p, float3 n, float radius, uint32_t level, uint32_t& count)
{
    const float cell = params.photonRadius / float(1u << level);
    const float inv = 1.0f / cell;
    const int cx = int(floorf(p.x * inv)), cy = int(floorf(p.y * inv)), cz = int(floorf(p.z * inv));
    const uint32_t* cells = params.photonCells[level];
    const uint32_t* index = params.photonIndex[level];
    const uint32_t mask = params.photonCellMask[level];
    const float r2 = radius * radius;
    float3 sum = f3(0.0f);
    count = 0;
#pragma unroll 1
    for (int dz = -1; dz <= 1; ++dz)
#pragma unroll 1
        for (int dy = -1; dy <= 1; ++dy)
#pragma unroll 1
            for (int dx = -1; dx <= 1; ++dx)
            {
                const uint32_t h = photonHash(cx + dx, cy + dy, cz + dz) & mask;
                const uint32_t end = cells[h + 1];
#pragma unroll 1
                for (uint32_t i = cells[h]; i < end; ++i)
                {
                    const PhotonRecord& ph = params.photonsSorted[index[i]];
                    const float3 d = f3(ph.position.x, ph.position.y, ph.position.z) - p;
                    if (dot(d, d) > r2 || dot(unpackNormal(ph.position.w), n) <= 0.0f)
                        continue;
                    sum += f3(ph.power.x, ph.power.y, ph.power.z);
                    ++count;
                }
            }
    return sum;
}

// Light arriving at p as caustic photons (irradiance), from the photons within the gather circle on this
// side of the surface (n). Where more than photonGather are within photonRadius, the circle shrinks so it
// holds about that many. The first guess comes from the grid's cell counts alone; the sum then walks only
// the cells of the level that fits the circle (dense caustics hold thousands of photons per wide cell).
// Called only by the kHair ("full") programs.
// Returns the irradiance (rgb) and the radius the gather used (w).
__device__ __noinline__ float4 gatherPhotons(float3 p, float3 n)
{
    const float r = params.photonRadius;
    if (p.x < params.photonLo.x - r || p.y < params.photonLo.y - r || p.z < params.photonLo.z - r ||
        p.x > params.photonHi.x + r || p.y > params.photonHi.y + r || p.z > params.photonHi.z + r)
        return make_float4(0.0f, 0.0f, 0.0f, r);
    const float k = float(params.photonGather);
    // Guess: the photons in the 27 cells around p (r wide), as if on a surface through them.
    const float inv = 1.0f / r;
    const int cx = int(floorf(p.x * inv)), cy = int(floorf(p.y * inv)), cz = int(floorf(p.z * inv));
    float inBlock = 0.0f;
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
            {
                const uint32_t h = photonHash(cx + dx, cy + dy, cz + dz) & params.photonCellMask[0];
                inBlock += float(params.photonCells[0][h + 1] - params.photonCells[0][h]);
            }
    if (inBlock <= 0.0f)
        return make_float4(0.0f, 0.0f, 0.0f, r);
    float radius = r;
    const float guess = inBlock * (kPi / 9.0f);
    if (guess > k)
        radius = r * sqrtf(k / guess);
    float3 sum = f3(0.0f);
#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass)
    {
        const uint32_t level = min(uint32_t(fmaxf(floorf(log2f(r / radius)), 0.0f)), params.photonLevels - 1u);
        uint32_t count;
        sum = photonSum(p, n, radius, level, count);
        // Far more than asked (the guess was off): shrink and sum again.
        if (float(count) <= 2.0f * k || pass == 2)
            break;
        radius *= sqrtf(k / float(count));
    }
    const float3 e = sum * (1.0f / (kPi * radius * radius));
    return make_float4(e.x, e.y, e.z, radius);
}

// Fast Irradiance: the irradiance near p blended from the photons nearest to it (each holds the irradiance
// gathered at its own place, photonIrradiance). Blend radius: about two photon spacings there (from the
// nearest photon's own gather radius: photonGather photons in that circle). Returns irradiance (rgb) and
// the gather radius (w).
__device__ __noinline__ float4 gatherFast(float3 p, float3 n)
{
    const float r = params.photonRadius;
    if (p.x < params.photonLo.x - r || p.y < params.photonLo.y - r || p.z < params.photonLo.z - r ||
        p.x > params.photonHi.x + r || p.y > params.photonHi.y + r || p.z > params.photonHi.z + r)
        return make_float4(0.0f, 0.0f, 0.0f, r);
    const float spacing = sqrtf(kPi / float(params.photonGather)); // photon spacing / gather radius
    // First guess from the coarse grid's cell counts (as gatherPhotons).
    const float inv = 1.0f / r;
    const int cx = int(floorf(p.x * inv)), cy = int(floorf(p.y * inv)), cz = int(floorf(p.z * inv));
    float inBlock = 0.0f;
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
            {
                const uint32_t h = photonHash(cx + dx, cy + dy, cz + dz) & params.photonCellMask[0];
                inBlock += float(params.photonCells[0][h + 1] - params.photonCells[0][h]);
            }
    if (inBlock <= 0.0f)
        return make_float4(0.0f, 0.0f, 0.0f, r);
    const float guess = inBlock * (kPi / 9.0f);
    float gatherR = guess > float(params.photonGather) ? r * sqrtf(float(params.photonGather) / guess) : r;
    // Pass 0 finds the nearest photon (cells about two photon spacings wide, from the guess); pass 1 blends
    // the photons within half of that photon's own gather radius (its neighbours, always the same rule, so
    // the blend doesn't jump between pixels).
    float rho = 2.0f * gatherR * spacing;
    float3 sum = f3(0.0f);
    float wsum = 0.0f;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass)
    {
        const uint32_t level = min(uint32_t(fmaxf(floorf(log2f(r / rho)), 0.0f)), params.photonLevels - 1u);
        const float cell = r / float(1u << level);
        const float ci = 1.0f / cell;
        const int ex = int(floorf(p.x * ci)), ey = int(floorf(p.y * ci)), ez = int(floorf(p.z * ci));
        const uint32_t* cells = params.photonCells[level];
        const uint32_t* index = params.photonIndex[level];
        const uint32_t mask = params.photonCellMask[level];
        const float limit2 = pass == 0 ? 9.0f * cell * cell : rho * rho;
        sum = f3(0.0f);
        wsum = 0.0f;
        float nearest2 = 1e30f, nearestR = -1.0f;
#pragma unroll 1
        for (int dz = -1; dz <= 1; ++dz)
#pragma unroll 1
            for (int dy = -1; dy <= 1; ++dy)
#pragma unroll 1
                for (int dx = -1; dx <= 1; ++dx)
                {
                    const uint32_t h = photonHash(ex + dx, ey + dy, ez + dz) & mask;
                    const uint32_t end = cells[h + 1];
#pragma unroll 1
                    for (uint32_t i = cells[h]; i < end; ++i)
                    {
                        const uint32_t k = index[i];
                        const PhotonRecord& ph = params.photonsSorted[k];
                        const float3 d = f3(ph.position.x, ph.position.y, ph.position.z) - p;
                        const float d2 = dot(d, d);
                        if (d2 > limit2 || dot(unpackNormal(ph.position.w), n) <= 0.0f)
                            continue;
                        const float4 e = params.photonIrradiance[k];
                        if (pass == 0)
                        {
                            if (d2 < nearest2)
                            {
                                nearest2 = d2;
                                nearestR = e.w;
                            }
                            continue;
                        }
                        const float w = 1.0f - sqrtf(d2) / rho; // tent
                        sum += f3(e.x, e.y, e.z) * w;
                        wsum += w;
                    }
                }
        if (pass == 0)
        {
            if (nearestR <= 0.0f)
                return make_float4(0.0f, 0.0f, 0.0f, gatherR);
            gatherR = nearestR;
            rho = 0.5f * nearestR;
        }
    }
    const float3 e = wsum > 0.0f ? sum * (1.0f / wsum) : f3(0.0f);
    return make_float4(e.x, e.y, e.z, gatherR);
}

// A photon leaving light l, aimed at the sphere around the caustic casters: origin, direction and power
// (before the per-launch multiplier). False: none from here (facing away, a light type without photons).
__device__ bool emitPhoton(const GpuLight& l, float4 target, Rng& rng, float3& o, float3& d, float3& power)
{
    const float3 c = f3(target.x, target.y, target.z);
    const float R = target.w;
    // Directions from x towards the target sphere: a cone (solid angle omega), or everywhere if inside it.
    auto aim = [&](float3 x, float& omega) {
        const float3 toC = c - x;
        const float d2 = dot(toC, toC);
        if (d2 <= R * R)
        {
            omega = 4.0f * kPi;
            return sampleSphere(rng.next(), rng.next());
        }
        const float cosMax = sqrtf(fmaxf(0.0f, 1.0f - R * R / d2));
        omega = 2.0f * kPi * (1.0f - cosMax);
        return sampleCone(toC * (1.0f / sqrtf(d2)), cosMax, rng.next(), rng.next());
    };
    float omega;
    switch (l.type)
    {
    case LightPoint:
    {
        // (A ball light fires from its centre with the same total: intensity = radiance x pi r^2.)
        const float3 I = l.radius > 0.0f ? l.radiance * (kPi * l.radius * l.radius) : l.radiance;
        o = l.position;
        d = aim(o, omega);
        power = I * (spotFactor(l, d) * omega);
        return true;
    }
    case LightRect:
    case LightDisk:
    {
        float a, b;
        if (l.type == LightRect)
        {
            a = 2.0f * rng.next() - 1.0f;
            b = 2.0f * rng.next() - 1.0f;
        }
        else
        {
            const float r = sqrtf(rng.next()), phi = 2.0f * kPi * rng.next();
            a = r * cosf(phi);
            b = r * sinf(phi);
        }
        o = l.position + l.axisU * a + l.axisV * b;
        d = aim(o, omega);
        float cosL = dot(d, l.direction);
        if (l.twoSided)
            cosL = fabsf(cosL);
        if (cosL <= 0.0f)
            return false;
        power = l.radiance * areaLightImage(l, a, b) * (cosL * l.area * omega);
        return true;
    }
    case LightDirectional:
    {
        // From a disc across the light's direction, as wide as the target sphere, behind it.
        d = l.cosAngle < 0.9999999f ? sampleCone(l.direction, l.cosAngle, rng.next(), rng.next()) : l.direction;
        float3 t, b;
        basis(l.direction, t, b);
        const float r = R * sqrtf(rng.next()), phi = 2.0f * kPi * rng.next();
        o = c - l.direction * (2.0f * R) + t * (r * cosf(phi)) + b * (r * sinf(phi));
        power = l.radiance * (kPi * R * R);
        return true;
    }
    case LightDome:
    {
        // A direction from the sky as light sampling picks it (the HDRI's bright parts more often), then from a
        // disc across it as wide as the target sphere, behind it: radiance x disc area / density.
        LightSample s;
        if (!sampleLight(l, c, rng.next(), rng.next(), s) || !(s.pdf > 0.0f))
            return false;
        d = -s.wi;
        float3 t, b;
        basis(d, t, b);
        const float r = R * sqrtf(rng.next()), phi = 2.0f * kPi * rng.next();
        o = c + s.wi * (2.0f * R) + t * (r * cosf(phi)) + b * (r * sinf(phi));
        power = s.radiance * (kPi * R * R / s.pdf);
        return true;
    }
    case LightCylinder:
    {
        // A point anywhere on the tube (uniform in length and angle: 1 / (4 pi) per unit), outward only. Once,
        // as the tube is seen in a mirror (brute-force caustics count it once too; the 2x of light sampling is
        // Redshift's matte-lighting quirk, see sampleLight).
        const float a = 2.0f * rng.next() - 1.0f;
        const float th = 2.0f * kPi * rng.next();
        const float cosT = cosf(th), sinT = sinf(th);
        float step;
        const float3 n = cylinderNormal(l, cosT, sinT, step);
        const float3 p = l.position + l.axisU * a + l.axisV * cosT + l.axisW * sinT;
        d = aim(p, omega);
        const float cosL = dot(d, n);
        if (cosL <= 0.0f || step <= 0.0f)
            return false;
        o = p + n * (1e-4f * (1.0f + fmaxf(fabsf(p.x), fmaxf(fabsf(p.y), fabsf(p.z)))));
        power = l.radiance * (cosL * 4.0f * kPi * step * omega);
        return true;
    }
    case LightMesh:
    {
        // A triangle by its share of the area, a point on it; front faces only, as the light shines.
        float frac;
        const uint32_t k = l.triFirst + findInterval(params.lightTriCdf + l.cdfFirst, l.triCount, rng.next(), frac);
        const float3 p0 = params.lightTris[3 * k], e1 = params.lightTris[3 * k + 1], e2 = params.lightTris[3 * k + 2];
        const float su = sqrtf(frac);
        const float3 p = p0 + e1 * (1.0f - su) + e2 * (rng.next() * su);
        const float3 n = normalize(cross(e1, e2));
        d = aim(p, omega);
        const float cosL = dot(d, n);
        if (cosL <= 0.0f || l.area <= 0.0f)
            return false;
        o = p + n * (1e-4f * (1.0f + fmaxf(fabsf(p.x), fmaxf(fabsf(p.y), fabsf(p.z)))));
        power = l.radiance * (cosL * l.area * omega);
        return true;
    }
    default:
        return false;
    }
}

} // namespace

// The photon pass: one thread per photon of light params.photonLight. A photon that bounces off or through
// the smooth surfaces of caustic casters (reflection / refraction no rougher than kPhotonAlpha) and then
// lands on a matte surface is stored there.
constexpr float kPhotonAlpha = 0.25f;

extern "C" __global__ void __raygen__photons()
{
    const uint32_t index = optixGetLaunchIndex().x;
    Rng rng{pcgHash(index * 9781u + pcgHash(params.photonLight * 0x9E3779B9u + params.seed * 0x85EBCA6Bu))};
    const GpuLight& light = params.lights[params.photonLight];
    float3 origin, dir, power;
    if (!emitPhoton(light, params.casterSphere, rng, origin, dir, power))
        return;
    power *= params.photonPower;
    HitShading shading;
    shading.insideSphere = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    shading.coneWidth = 0.0f;
    shading.coneSpread = 0.0f;
    float3 mediumSigmaA = f3(0.0f);
    uint32_t nRefl = 0, nRefr = 0, bounces = 0;
    for (;;)
    {
        Hit hit;
        const float tMax = shading.insideSphere.w > 0.0f ? sphereExitDistance(origin, dir, shading.insideSphere) : 1e16f;
        traceInto(&hit, origin, dir, tMax, kShade | (1u << 8), pcgHash(rng.state ^ 0x51ed27u), &shading,
                  VisGI | VisReflection | VisRefraction | VisShadow, 0.5f);
        if (!hit.found)
            return;
        if (mediumSigmaA.x + mediumSigmaA.y + mediumSigmaA.z > 0.0f)
            power *= exp3(mediumSigmaA * -hit.distance);
        const GpuMaterial& gm = params.materials[hit.materialId];
        const bool front = dot(hit.geomNormal, dir) < 0.0f;
        const float3 ng = front ? hit.geomNormal : -hit.geomNormal;
        ShadeCtx ctx;
        ctx.uv = hit.uv;
        setFootprint(ctx, 0.0f, hit.dpdu, hit.dpdv, dir, hit.geomNormal, 1);
        const ResolvedMaterial mat = resolveMaterial(gm, hit, ctx);
        power *= hit.blendScale; // additive blender layers (see pickBlendedMaterial)
        if (mat.opacity < 1.0f && (!params.cutoutAnyHit || hit.sphere.w > 0.0f) && rng.next() >= mat.opacity)
        {
            origin = offsetRay(hit.position, -ng);
            if (hit.sphere.w > 0.0f)
                enterOrLeaveSphere(shading, hit, dir);
            if (++bounces > 64)
                return;
            continue;
        }
        float3 n = detailNormal(gm, hit, ctx, hit.shadingNormal);
        if (!front)
            n = -n;
        if (dot(n, ng) <= 0.0f)
            n = ng;
        const Closure c = prepareClosure(mat, n, hit.tangent, -dir, front, 0.0f, params.ggxAlbedo, params.sheenAlbedo,
                                         params.anisoAlbedo, params.glassAlbedo);
        // Landed on something matte after at least one smooth bounce: a caustic photon.
        if (nRefl + nRefr > 0 && (c.weight[LobeDiffuse].x + c.weight[LobeDiffuse].y + c.weight[LobeDiffuse].z) > 0.0f)
        {
            const uint32_t slot = atomicAdd(params.photonCount, 1u);
            if (slot < params.photonCapacity)
            {
                PhotonRecord& rec = params.photons[slot];
                rec.position = make_float4(hit.position.x, hit.position.y, hit.position.z, packNormal(ng));
                rec.power = make_float4(power.x, power.y, power.z, 0.0f);
            }
            return;
        }
        if (!params.instanceFlags || !(params.instanceFlags[hit.instance] & InstCausticCaster))
            return; // only caustic casters pass photons on
        const ClosureSample bs = sampleClosure<true>(c, rng.next(), rng.next(), rng.next(), rng.next());
        if (!bs.valid || bs.kind == BounceKind::Diffuse || bs.kind == BounceKind::Subsurface || bs.alpha > kPhotonAlpha)
            return;
        if (bs.kind == BounceKind::Reflection && ++nRefl > params.photonMaxReflection)
            return;
        if (bs.kind == BounceKind::Refraction && ++nRefr > params.photonMaxRefraction)
            return;
        if (nRefl + nRefr > params.photonMaxCombined)
            return;
        power *= bs.weight;
        const float3 wi = toWorld(c, bs.wi);
        origin = offsetRay(hit.position, dot(wi, ng) < 0.0f ? -ng : ng);
        dir = wi;
        if (hit.sphere.w > 0.0f)
            enterOrLeaveSphere(shading, hit, dir);
        if (bs.kind == BounceKind::Refraction && !c.thin)
            mediumSigmaA = front ? mat.transmissionSigmaA : f3(0.0f);
    }
}

// Fast Irradiance: the irradiance at every stored photon (one thread each), gathered as a camera hit would.
extern "C" __global__ void __raygen__photonIrradiance()
{
    const uint32_t i = optixGetLaunchIndex().x;
    if (i >= params.photonStored)
        return;
    const PhotonRecord& ph = params.photonsSorted[i];
    params.photonIrradiance[i] = gatherPhotons(f3(ph.position.x, ph.position.y, ph.position.z), unpackNormal(ph.position.w));
}

// --- ray generation: one thread per pixel ---------------------------------------------

// kAov: also fill the AOVs. Two compiled versions of this function, so renders without AOVs
// carry none of the AOV code (it measurably slows the path loop even when switched off).
template <bool kAov, bool kBeck, bool kGuides, bool kNested = false, bool kHair = false>
__device__ __forceinline__ void renderPixel()
{
    const uint3 launch = optixGetLaunchIndex();
    uint2 idx = make_uint2(launch.x + params.regionX, launch.y + params.regionY); // render region
    uint32_t sampleOffset = params.sampleOffset, samplesThisLaunch = params.samplesPerLaunch;
    if (params.buckets)
    {
        // Bucket rendering: several buckets per launch, each with its own sample count.
        const BucketSlot slot = params.buckets[launch.z];
        if (launch.x >= slot.w || launch.y >= slot.h || slot.samples == 0)
            return;
        idx = make_uint2(slot.x + launch.x, slot.y + launch.y);
        sampleOffset = slot.sampleOffset;
        samplesThisLaunch = slot.samples;
    }
    const uint32_t pixel = idx.y * params.width + idx.x;
    const GpuCamera& cam = params.camera;
    const float pickPdf = params.lightCount ? 1.0f / float(params.lightCount) : 0.0f;

    // Adaptive sampling: stop once the noise (as seen on screen) is low enough here and in the
    // 8 neighbours. Neighbours too: a pixel whose first samples all happened to find nothing
    // (e.g. behind glass, where most paths die) looks noise-free on its own and stopped black.
    if (params.adaptiveSumL2)
    {
        bool done = params.beauty[pixel].w >= float(params.adaptiveMin);
        for (int dy = -1; dy <= 1 && done; ++dy)
            for (int dx = -1; dx <= 1 && done; ++dx)
            {
                const int x = int(idx.x) + dx, y = int(idx.y) + dy;
                if (x < 0 || y < 0 || x >= int(params.width) || y >= int(params.height))
                    continue;
                const uint32_t q = uint32_t(y) * params.width + uint32_t(x);
                const float4 b = params.beauty[q];
                if (b.w < float(params.adaptiveMin))
                {
                    if (b.w > 0.0f)
                        done = false; // a neighbour still starting (bucket edges: not yet started = ignore)
                    continue;
                }
                const float mean = luminance(f3(b.x, b.y, b.z)) / b.w;
                const float var = fmaxf(params.adaptiveSumL2[q] / b.w - mean * mean, 0.0f);
                const float stdErr = sqrtf(var / b.w);
                // Error on screen: brightness goes to the screen roughly as a 1/2.2 power.
                const float onScreen = stdErr * 0.4545f * powf(fmaxf(mean, 0.005f), -0.5455f);
                done = onScreen < params.adaptiveThreshold;
            }
        if (done)
            return;
        atomicAdd(&params.adaptiveActive[launch.z], 1u);
    }

    float3 sumBeauty = f3(0.0f), sumAlbedo = f3(0.0f), sumNormal = f3(0.0f);
    float sumDepth = 0.0f; // first surface's distance along the view (cm), in the normal buffer's 4th value
    float sumL2 = 0.0f;   // adaptive sampling: brightness squared
    float sumAlpha = 0.0f; // camera rays that hit something (cutouts let it through)
    const bool caustics = params.caustics != 0;
    constexpr bool aovOn = kAov;
    // The Post FX ray guides (reflection distance, refraction depth / vector) have their own
    // programs: their few lines inside the path loop cost every AOV render 17% (measured), on or off.
    constexpr bool guidesOn = kGuides;
    // AOVs: summed here for this launch's samples and written once at the end. (Adding to the AOV
    // images sample by sample from inside the path loop made any AOV cost +125%, measured
    // 2026-11-24: 6.7 s -> 16.5 s on the basic scene with only Depth on.)
    // Which AOVs are on is read once (a register): an AOV that is off costs a bit test, not a
    // memory read and its sums (all of them summed blindly was still +69%).
    const uint32_t aovMask = aovOn ? params.aovMask : 0u;
    auto aovIs = [&](uint32_t id) { return aovOn && ((aovMask >> id) & 1u) != 0u; };
    float3 aovSum[kAov ? AovCount : 1];
    if (aovOn)
        for (uint32_t k = 0; k < AovCount; ++k)
            aovSum[k] = f3(0.0f);
    auto addAov = [&](uint32_t id, uint32_t, float3 v) {
        if (aovIs(id) && isFinite(v))
            aovSum[id] += v;
    };
    // Which objects the camera samples of this pixel hit first, and how often (LaunchParams::objectCover).
    // (Kept small: the samples that hit the pixel's first object, and the last other object seen;
    // "hit anything" is sumAlpha. Four values with branches cost every AOV render 9%.)
    float coverMain = 0.0f, coverOther = 0.0f;
    // Photon caustics (kHair programs): the last gather at a camera hit of this pixel. The next sample
    // that lands within a fifth of that gather's circle (same object, same facing) reuses it: a
    // pixel's samples sit close together, and the estimate barely changes across the circle.
    float4 photonCache = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
    float3 photonCachePos = f3(0.0f), photonCacheN = f3(0.0f);
    uint32_t photonCacheInstance = 0xFFFFFFFFu;

    for (uint32_t s = 0; s < samplesThisLaunch; ++s)
    {
        Rng rng{pcgHash(pixel * 9781u + pcgHash(sampleOffset + s + params.seed * 0x9E3779B9u))};
        // Where in the pixel and on the lens: the low-discrepancy pattern (patternPair), unless BV_SAMPLER=random.
        const uint32_t patternIndex = sampleOffset + s;
        const uint32_t patternScramble = pcgHash(pixel * 0x85EBCA6Bu + params.seed * 0xC2B2AE35u + 0x27d4eb2fu);
        const bool usePattern = params.patternDims != 0u;

        // Motion blur: this sample's moment while the shutter is open (0..1), the camera there.
        // (No random number is drawn without motion blur, so those renders stay as they were.)
        const float rayTime = params.motionBlur ? rng.next() : 0.5f;
        GpuCamera camAt = params.camera;
        if (params.motionBlur)
        {
            const GpuCamera& a = params.cameraStart;
            const GpuCamera& b = params.cameraEnd;
            camAt.position = a.position + (b.position - a.position) * rayTime;
            camAt.forward = a.forward + (b.forward - a.forward) * rayTime;
            camAt.right = a.right + (b.right - a.right) * rayTime;
            camAt.up = a.up + (b.up - a.up) * rayTime;
        }
        const GpuCamera& cam = camAt;
        // Camera ray through a point of the pixel picked by the pixel filter.
        // (The random stream is drawn either way, so what follows sees the numbers it always did: skipping these four
        // lined the Material Blender's pick up with another choice and biased it, 0.66 instead of 0.75.)
        float2 pixelUv = make_float2(rng.next(), rng.next());
        float2 lensUv = make_float2(rng.next(), rng.next());
        if (usePattern)
        {
            pixelUv = patternPair(patternIndex, patternScramble, 0u);
            lensUv = patternPair(patternIndex, patternScramble, 1u);
        }
        const float2 jitter = filterOffset(pixelUv.x, pixelUv.y);
        const float sx = 2.0f * (idx.x + 0.5f + jitter.x) / params.width - 1.0f;
        const float sy = 1.0f - 2.0f * (idx.y + 0.5f + jitter.y) / params.height;
        const float3 focusPoint = cam.position + cam.forward + cam.right * sx + cam.up * sy;
        float3 origin = cam.position;
        if (cam.lensRadius > 0.0f)
        {
            float2 lens;
            if (cam.bladeCount >= 3)
            {
                // Polygonal aperture: one of the blade triangles, a uniform point in it.
                const float n = float(cam.bladeCount);
                const float k = floorf(rng.next() * n);
                const float a0 = cam.bladeAngle + 2.0f * kPi * k / n, a1 = a0 + 2.0f * kPi / n;
                float u = lensUv.x, v = lensUv.y;
                if (u + v > 1.0f)
                {
                    u = 1.0f - u;
                    v = 1.0f - v;
                }
                lens = make_float2(u * cosf(a0) + v * cosf(a1), u * sinf(a0) + v * sinf(a1));
            }
            else
            {
                const float r = sqrtf(lensUv.x);
                const float phi = 2.0f * kPi * lensUv.y;
                lens = make_float2(r * cosf(phi), r * sinf(phi));
            }
            origin = origin + normalize(cam.right) * (cam.lensRadius * lens.x) +
                     normalize(cam.up) * (cam.lensRadius * lens.y);
        }
        float3 dir = normalize(focusPoint - origin);
        if (cam.orthographic)
        {
            origin = cam.position + cam.right * sx + cam.up * sy;
            dir = normalize(cam.forward);
        }
        // Photographic exposure and vignetting: what the camera sees is scaled from the start
        // (so every pass agrees with the beauty).
        float camScale = cam.exposure;
        if (cam.vignetting > 0.0f)
        {
            const float c = dot(dir, normalize(cam.forward));
            camScale *= 1.0f - cam.vignetting * (1.0f - c * c * c * c);
        }

        float3 direct = f3(0.0f);   // light found at the first hit (never clamped)
        float3 indirect = f3(0.0f); // everything after (clamped if asked)
        float3 throughput = f3(camScale);
        float3 mediumSigmaA = f3(0.0f); // absorption of the glass we're inside, if any
        float prevPdf = 0.0f;           // density of the last bounce direction (for MIS)
        float3 pickFrom = origin;       // where that bounce left from (light sampling there chose its light from here)
        bool pickLearned = false;       // ... with the tile's learned choice
        const int lightTile = params.lightStats ? int((idx.y >> kLightTileShift) * params.lightTilesX + (idx.x >> kLightTileShift)) : -1;
        const float* lightLearned = params.lightStats ? params.lightStats + size_t(lightTile) * kLightStatsStride : nullptr;
        bool prevSpecular = true;       // the camera ray: lights it hits count in full
        // Caustics off (as Redshift and Cycles): once the path has bounced off something matte
        // or rough, later bounce rays don't count sun and area lights; light sampling alone
        // handles them from there. Otherwise glass and mirrors seen from such a surface throw
        // bright fireflies. The dome is low-frequency and always counted both ways.
        bool hadDiffuse = false;
        bool rayCanSeeLights = true; // for the ray currently being traced
        bool prevGlassSkipped = false; // last bounce went through glass whose light sampling was skipped
        // (kHair programs, photon caustics) the ray left a caustic caster's smooth surface after a matte bounce:
        // a dome it finds is left out where the dome fires photons (they bring that light already).
        bool casterChain = false;
        uint32_t nDiffuse = 0, nReflection = 0, nRefraction = 0, passThroughs = 0, nVolume = 0;
        bool afterVolume = false;      // (volumes) the last event was a volume scatter: this ray counts glow itself
        uint32_t volumeHero = 3u;      // (volumes) colour channel this path picks its events by; 3 = not yet
        float3 volumeR = f3(1.0f);     // (volumes) each channel's chance of the path relative to the hero's
        // AOVs: the first bounce decides which pass later light goes to. Lights found by the
        // first bounce ray are direct light (lightPass); everything after is indirect (pathPass).
        uint32_t lightPass = AovDiffuseLighting, pathPass = AovGI;
        // Post FX guides: 1 = the first bounce was a reflection (its ray's length is still to be noted),
        // 2 = it was a refraction and the path has only refracted since. (Nothing else is carried for
        // the guides: two more values kept along the path cost 17% on every render with an AOV.)
        uint32_t firstBounce = 0;
        // Refraction Vector guide: where the thing seen through the glass sits on the image, minus the pixel.
        auto refrSeen = [&](float3 point) {
            float2 px;
            if (aovIs(AovRefrVector) && projectToImage(cam, point, px))
            {
                const float farPx = 4.0f * float(params.width + params.height);
                addAov(AovRefrVector, pixel,
                       f3(fminf(fmaxf(px.x, -farPx), farPx) - (sx + 1.0f) * 0.5f * params.width,
                          fminf(fmaxf(px.y, -farPx), farPx) - (sy + 1.0f) * 0.5f * params.height, 1.0f));
            }
        };
        bool lightsOnly = false; // the current ray only collects lights (a depth limit was reached)
        uint32_t prevLobe = 0; // what the last bounce was: 0 matte, 1 reflection, 2 refraction (light contribution scales)
        HitShading shading; // node-graph results of the current hit
        shading.insideSphere = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        shading.pixel = pixel;
        if (params.networkSamples)
        {
            const unsigned side = params.networkGrid;
            shading.stratum = min(unsigned(pixelUv.y * side), side - 1) * side + min(unsigned(pixelUv.x * side), side - 1);
        }
        NestedState nested; // (kNested programs: see NestedState)
        nested.count = 0;
        float3 firstBounceLight = f3(0.0f);
        bool sssThrough = false; // (AOVs) the camera's surface let this path's light through from its far side
        // Ray cone for texture filtering: width at the ray's start (cm) and growth per cm; a camera
        // ray starts as wide as a pixel's angle, rough and matte bounces widen it.
        float coneWidth = 0.0f;
        float coneSpread = 2.0f * length(cam.up) / (length(cam.forward) * float(params.height));
        if (cam.orthographic)
        {
            coneWidth = 2.0f * length(cam.up) / float(params.height); // a pixel's width, the same at any distance
            coneSpread = 0.0f;
        }

        for (uint32_t bounce = 0;; ++bounce)
        {
            float3& L = bounce == 0 ? direct : indirect;
            // Lights this ray finds: direct light up to the first bounce ray (light sampling at the
            // first hit counts them as direct too). Redshift's "max overbright" clamp leaves a light
            // seen in a mirror alone (measured 2026-11-24: same at 1 and 4); it was capped here.
            float3& lightL = bounce <= 1 ? direct : indirect;
            const uint32_t want = (aovOn && bounce == 0 && aovIs(AovMotion)) ? kObjectData : 0u;
            Hit hit;
            // Which objects this ray sees: by what it is (camera, reflection, refraction, GI).
            const uint32_t mask = bounce == 0 ? VisCamera : prevLobe == 1 ? VisReflection : prevLobe == 2 ? VisRefraction : VisGI;
            shading.coneWidth = coneWidth;
            shading.coneSpread = coneSpread;
            // (Inside a built-in sphere: only as far as its wall; see HitShading::insideSphere.)
            const float tMax = shading.insideSphere.w > 0.0f ? sphereExitDistance(origin, dir, shading.insideSphere) : 1e16f;
            traceInto(&hit, origin, dir, tMax, kShade | want | (prevLobe << 4) | (bounce << 8),
                      pcgHash(rng.state ^ 0xa511e9b3u), &shading, mask, rayTime);
            const float tHit = hit.found ? hit.distance : 1e16f;
            if (hit.found)
                coneWidth += coneSpread * hit.distance;

            // Volumes (full path tracers): what the ray meets inside them before the surface it reached.
            if constexpr (kHair && kVolumes)
                if (params.volumeCount)
                {
                    float3 emitted = f3(0.0f);
                    if (volumeHero > 2u)
                        volumeHero = min(uint32_t(rng.next() * 3.0f), 2u); // (per path, at its first volume)
                    const volume::Event ve = volume::track(origin, dir, tHit, mask, rng, throughput, emitted, volumeHero, volumeR,
                                                               !hadDiffuse || afterVolume || params.volumeLightCount == 0, rayTime);
                    L += emitted;
                    if (aovOn && bounce == 0)
                        addAov(AovEmission, pixel, emitted);
                    if (ve.kind != 0)
                    {
                        if (bounce == 0)
                        {
                            sumAlpha += 1.0f; // (the volume covers this sample)
                            lightPass = pathPass = AovVolume; // (this path's light: the Volume Lighting pass)
                        }
                        if (ve.kind == 2 || lightsOnly)
                            break; // absorbed, or a ray past a depth limit that was only looking for lights
                        const GpuVolume& v = params.volumes[ve.index];
                        const float3 x = origin + dir * ve.t;
                        const float4 phase = make_float4(dir.x, dir.y, dir.z, v.anisotropy);
                        const float3 d = throughput * directLight<kBeck, kHair>(nullptr, x, dir, dir, true, rng, nullptr, nullptr, true,
                                                                                 rayTime, 0, false, &phase);
                        L += d;
                        if (aovOn && bounce == 0)
                            addAov(AovVolume, pixel, d);
                        if (++nVolume > params.maxVolume || bounce + 1 >= params.maxTotal)
                            break;
                        float pdf;
                        dir = volume::hgSample(dir, v.anisotropy, rng.next(), rng.next(), pdf);
                        origin = x;
                        pickFrom = x;
                        pickLearned = false;
                        prevPdf = pdf;
                        prevSpecular = false;
                        prevGlassSkipped = false;
                        hadDiffuse = true; // (as a matte bounce: sun and area lights from light sampling only)
                        afterVolume = true;
                        rayCanSeeLights = caustics;
                        casterChain = false;
                        prevLobe = 0;
                        coneSpread += 1.0f;
                        if (bounce >= 3)
                        {
                            const float keep = fminf(maxComponent(throughput), 0.95f);
                            if (rng.next() >= keep)
                                break;
                            throughput *= 1.0f / keep;
                        }
                        continue;
                    }
                }
            if (guidesOn && firstBounce)
            {
                // Post FX guides (nothing hit: far).
                const float d = hit.found ? hit.distance : 10000.0f;
                {
                    // Refraction: every ray counts while the path only refracts, so the sum ends at what
                    // is seen through the glass (its distance from the first surface).
                    addAov(AovRefrDepth, pixel, f3(d, 0.0f, 0.0f));
                    if (!hit.found)
                    {
                        refrSeen(origin + dir * 1.0e5f);
                        firstBounce = 0;
                    }
                }
            }

            // Lights with a surface that the ray passes before what it hits.
            for (uint32_t li = 0; li < params.lightCount; ++li)
            {
                const GpuLight& l = params.lights[li];
                if (bounce == 0 ? !l.visible : !rayCanSeeLights)
                    continue;
                float3 le;
                float lpdf;
                bool met = hitAreaLight(l, origin, dir, tHit, le, lpdf);
                if (l.type == LightMesh && hit.found && params.instanceLight[hit.instance] == int32_t(li))
                {
                    // A mesh light's surface is what the ray hit (the object itself is black).
                    const float cosL = -dot(hit.geomNormal, dir);
                    met = cosL > 1e-6f;
                    le = l.radiance;
                    lpdf = hit.distance * hit.distance / (cosL * l.area);
                }
                if (met)
                {
                    const float3 add = throughput * le * (prevSpecular ? 1.0f : misWeight(prevPdf, lpdf * lightPickPdf(pickFrom, li, pickLearned ? lightLearned : nullptr))) *
                                       (bounce == 0 ? 1.0f : lobeScale(l, prevLobe));
                    lightL += add;
                    if (aovOn && bounce == 0)
                        addAov(AovEmission, pixel, add);
                    else if (aovOn && bounce == 1)
                        firstBounceLight += add;
                }
            }

            if (!hit.found)
            {
                if (aovOn && bounce == 0 && !params.motionRaw)
                    addAov(AovMotion, pixel, f3(0.5f, 0.5f, 0.0f)); // background: still
                // The dome's back plate: what the camera sees behind everything (alpha 1, as Redshift).
                float3 plate;
                if (bounce == 0 && backPlateColor(make_float2(0.5f * (sx + 1.0f), 0.5f * (sy + 1.0f)), plate))
                {
                    direct += throughput * plate;
                    sumAlpha += 1.0f;
                    sumAlbedo += f3(fminf(plate.x, 1.0f), fminf(plate.y, 1.0f), fminf(plate.z, 1.0f));
                    if (aovOn)
                        addAov(AovBackground, pixel, throughput * plate);
                }
                // Sun discs and the dome.
                for (uint32_t li = 0; li < params.lightCount; ++li)
                {
                    const GpuLight& l = params.lights[li];
                    if (l.type == LightDirectional && l.cosAngle < 0.9999999f)
                    {
                        if ((bounce == 0 ? l.visible : rayCanSeeLights) && dot(dir, -l.direction) >= l.cosAngle)
                        {
                            const float pdf = conePdfFromCos(l.cosAngle);
                            const float3 add = throughput * l.radiance * pdf *
                                               (prevSpecular ? 1.0f : misWeight(prevPdf, pdf * lightPickPdf(pickFrom, li, pickLearned ? lightLearned : nullptr))) *
                                               (bounce == 0 ? 1.0f : lobeScale(l, prevLobe));
                            lightL += add;
                            if (aovOn && bounce == 0)
                                addAov(AovBackground, pixel, add);
                            else if (aovOn && bounce == 1)
                                firstBounceLight += add;
                        }
                    }
                    else if (l.type == LightDome && int32_t(li) == params.domeLight)
                    {
                        if (bounce == 0 && !l.visible)
                            continue;
                        const float3 le = domeRadiance(l, dir) * (bounce == 0 ? l.cameraScale : lobeScale(l, prevLobe));
                        // Through glass after a matte/rough bounce: the transparent shadows of
                        // light sampling already carried this light, so it isn't counted again.
                        const float w = prevSpecular                                         ? 1.0f
                                        : prevGlassSkipped                                   ? 0.0f
                                        : (kHair && casterChain && l.photonCount && params.photonCells[0]) ? 0.0f
                                                           : misWeight(prevPdf, domePdf(l, dir) * lightPickPdf(pickFrom, li, pickLearned ? lightLearned : nullptr));
                        lightL += throughput * le * w;
                        if (bounce == 0)
                        {
                            sumAlbedo += f3(fminf(le.x, 1.0f), fminf(le.y, 1.0f), fminf(le.z, 1.0f));
                            if (aovOn)
                                addAov(AovBackground, pixel, throughput * le * w);
                        }
                        else if (aovOn && bounce == 1)
                            firstBounceLight += throughput * le * w;
                    }
                }
                break;
            }
            if (lightsOnly)
                break; // past a depth limit: this ray was only for the lights it reaches

            // Absorption inside coloured glass (Beer-Lambert).
            if (mediumSigmaA.x + mediumSigmaA.y + mediumSigmaA.z > 0.0f)
                throughput *= exp3(mediumSigmaA * -hit.distance);

            // Shadow catcher (full programs): seen by the camera as its background darkened to the shadow colour by
            // how much the lights are blocked here; alpha likewise. Other rays shade its plain material.
            if constexpr (kHair)
            {
                const GpuMaterial& cm = params.materials[hit.materialId];
                if (bounce == 0 && (cm.lobeFlags & LobeShadowCatcher))
                {
                    const float3 ngc = dot(hit.geomNormal, dir) < 0.0f ? hit.geomNormal : -hit.geomNormal;
                    const float u0 = rng.next(), u1 = rng.next(), u2 = rng.next();
                    const float3 lit = catcherVisibility(hit.position, ngc, u0, u1, u2, rayTime);
                    float3 bg;
                    float bgAlpha = cm.catcherBackground.w;
                    if (cm.catcherBackground.x < 0.0f)
                    {
                        // The environment behind: the back plate, or the dome as the camera sees it.
                        bg = f3(0.0f);
                        bgAlpha = 0.0f;
                        float3 plate;
                        if (backPlateColor(make_float2(0.5f * (sx + 1.0f), 0.5f * (sy + 1.0f)), plate))
                            bg = plate;
                        else if (params.domeLight >= 0)
                        {
                            const GpuLight& dome = params.lights[params.domeLight];
                            if (dome.visible)
                                bg = domeRadiance(dome, dir) * dome.cameraScale;
                        }
                    }
                    else
                        bg = f3(cm.catcherBackground.x, cm.catcherBackground.y, cm.catcherBackground.z);
                    const float3 sh = f3(cm.catcherShadow.x, cm.catcherShadow.y, cm.catcherShadow.z);
                    const float3 col = bg * lit + sh * (f3(1.0f) - lit);
                    const float litMean = (lit.x + lit.y + lit.z) * (1.0f / 3.0f);
                    L += throughput * col;
                    sumAlpha += bgAlpha * litMean + cm.catcherShadow.w * (1.0f - litMean);
                    if (aovOn)
                        addAov(AovBackground, pixel, throughput * col);
                    break;
                }
            }

            // Per-object flags: matte (holdout / blackout) and shadows not received.
            bool receiveShadows = true;
            if (params.instanceFlags)
            {
                const uint32_t fl = params.instanceFlags[hit.instance];
                receiveShadows = !(fl & InstNoShadows);
                if ((fl & InstMatte) && (bounce == 0 || (fl & InstMatteSecondary)))
                {
                    // Black, or the background behind it; the camera's alpha as the object asks.
                    if (bounce == 0)
                    {
                        sumAlpha += params.instanceMatteAlpha[hit.instance];
                        if (aovOn && params.cryptoMask)
                        {
                            const float2 ids = params.instanceCrypto[hit.instance];
                            addCrypto(CryptoObject, pixel, ids.x);
                            addCrypto(CryptoAsset, pixel, ids.y);
                        }
                    }
                    if ((fl & InstMatteBackground) && params.domeLight >= 0)
                    {
                        const GpuLight& dome = params.lights[params.domeLight];
                        float3 plate;
                        if (bounce == 0 && backPlateColor(make_float2(0.5f * (sx + 1.0f), 0.5f * (sy + 1.0f)), plate))
                            L += throughput * plate;
                        else if (bounce > 0 || dome.visible)
                            L += throughput * domeRadiance(dome, dir) * (bounce == 0 ? dome.cameraScale : 1.0f);
                    }
                    break;
                }
            }
            const GpuMaterial& gm = params.materials[hit.materialId];
            const bool front = dot(hit.geomNormal, dir) < 0.0f;
            // Node graphs already ran in the closest hit; here only the uv is needed (textures).
            ShadeCtx ctx;
            ctx.uv = hit.uv;
            setFootprint(ctx, coneWidth, hit.dpdu, hit.dpdv, dir, hit.geomNormal, bounce);
            const ResolvedMaterial mat = resolveMaterial<kHair>(gm, hit, ctx);

            // Material blender: the picked material stands for the whole blend (see pickBlendedMaterial). Before the
            // opacity test, so what shows through a see-through pick is weighted too (an Add Shader's see-through part).
            throughput *= hit.blendScale;

            // Opacity: pass straight through by chance. Doesn't count as a bounce.
            const float3 ng = front ? hit.geomNormal : -hit.geomNormal;
            // (With LaunchParams::cutoutAnyHit the any-hit program already let the ray through cut-out parts of
            // meshes and strands; only built-in spheres are still decided here.)
            if (mat.opacity < 1.0f && (!params.cutoutAnyHit || hit.sphere.w > 0.0f) && rng.next() >= mat.opacity)
            {
                if (++passThroughs > params.maxTransparency)
                    break;
                origin = offsetRay(hit.position, -ng);
                if (hit.sphere.w > 0.0f)
                    enterOrLeaveSphere(shading, hit, dir);
                --bounce; // unsigned wrap is fine: the loop's ++ brings it back
                continue;
            }

            // Nested glass: what is on each side of this surface, from what the path is inside.
            NestedStep nestedStep;
            nestedStep.eta = 0.0f; // far-side IOR / this side's (0: air beyond, the usual)
            bool nestedInside = false; // the ray is inside another medium here
            if constexpr (kNested)
            {
                // (Only objects touching or overlapping another: other glass as usual, at full speed.)
                if (mat.transmissionWeight > 0.0f && !mat.thinWalled && params.instanceFlags &&
                    (params.instanceFlags[hit.instance] & InstNested))
                {
                    nestedInside = nested.count > 0;
                    const uint32_t r = nestedCross(nested, nestedStep, hit.instance, hit.materialId, front, hit.position, -ng, rayTime);
                    if (r)
                    {
                        if (r == 2)
                            mediumSigmaA = nestedStep.sigmaA;
                        if (++passThroughs > params.maxTransparency)
                            break;
                        origin = offsetRay(hit.position, -ng);
                        if (hit.sphere.w > 0.0f)
                            enterOrLeaveSphere(shading, hit, dir);
                        --bounce;
                        continue;
                    }
                }
            }
            const float etaNested = nestedStep.eta;

            // Shading normal with normal/bump maps, then faced towards the ray.
            float3 n = detailNormal(gm, hit, ctx, hit.shadingNormal);
            if (!front)
                n = -n;
            if (dot(n, ng) <= 0.0f)
                n = ng;
            if (!params.keepRawNormals)
                n = keepReflectionAbove(n, ng, -dir);

            // Caustics off: after a matte or rough bounce, sharp lobes are blurred ("filter glossy").
            // (A boundary between two nested media is shaded as from inside, whichever wall the ray met
            // first: no coat or film there, light sampling as inside glass. Entering the liquid's wall
            // as if from air sparkled where the glass-side order didn't.)
            const bool outside = front && !(kNested && etaNested > 0.0f && nestedInside);
            Closure c = prepareClosure<kHair>(mat, n, hit.tangent, -dir, outside,
                                       (hadDiffuse && !caustics) ? kFilterGlossyAlpha : 0.0f, params.ggxAlbedo,
                                       params.sheenAlbedo, params.anisoAlbedo, params.glassAlbedo, etaNested);
            // Hair: only the kHair programs have it (scenes with hair run those). Five calls into the hair
            // code in every Beckmann program made them 32% slower, hair or not (measured).
            if constexpr (kHair)
                if (gm.lobeFlags & LobeHair)
                    makeHairClosure(c, gm, mat, hit.tangent, n, -dir, hit.uv);
            // Photon caustics (also only in the kHair programs): a matte surface the camera sees, directly or
            // through mirrors and glass, takes the caustic photons that landed around it.
            if constexpr (kHair)
                if (params.photonCells[0] && !hadDiffuse && front &&
                    (c.weight[LobeDiffuse].x + c.weight[LobeDiffuse].y + c.weight[LobeDiffuse].z) > 0.0f)
                {
                    float4 g;
                    const float3 dp = hit.position - photonCachePos;
                    if (bounce == 0 && photonCache.w > 0.0f && hit.instance == photonCacheInstance &&
                        dot(dp, dp) < 0.04f * photonCache.w * photonCache.w && dot(n, photonCacheN) > 0.95f)
                        g = photonCache;
                    else
                    {
                        g = params.photonIrradiance ? gatherFast(hit.position, n) : gatherPhotons(hit.position, n);
                        if (bounce == 0)
                        {
                            photonCache = g;
                            photonCachePos = hit.position;
                            photonCacheN = n;
                            photonCacheInstance = hit.instance;
                        }
                    }
                    const float3 caustic = throughput * c.weight[LobeDiffuse] * f3(g.x, g.y, g.z) * kInvPi;
                    L += caustic;
                    if (aovOn && bounce == 0)
                        addAov(AovDiffuseLighting, pixel, caustic);
                }

            if (bounce == 0)
            {
                sumAlbedo += closureAlbedo(c, mat);
                sumNormal += n;
                sumDepth += dot(hit.position - cam.position, normalize(cam.forward));
                if (sampleOffset + s == 0u)
                    params.objectIds[pixel] = float(hit.instance + 1u); // (Post FX edge guide; once per pixel)
                sumAlpha += 1.0f;
                if (guidesOn)
                    addAov(AovReflStrength, pixel, f3(reflectStrength(c, mat), 1.0f, 0.0f));
                if (aovOn)
                {
                    const float objectId = float(hit.instance + 1u);
                    // (Read from the image each sample: carrying the main object's ID along instead
                    // measured slower, 9.3 -> 10.1 s.)
                    const bool isMain = objectId == params.objectIds[pixel];
                    coverMain += isMain ? 1.0f : 0.0f;
                    coverOther = isMain ? coverOther : objectId;
                    addAov(AovObjectId, pixel, f3(float(hit.instance + 1u)));
                    addAov(AovDiffuseFilter, pixel, c.weight[LobeDiffuse] + c.weight[LobeTranslucent]);
                    const float depth = dot(hit.position - cam.position, normalize(cam.forward));
                    addAov(AovDepth, pixel, f3(depth));
                    addAov(AovNormals, pixel, front ? n : -n);
                    if (aovIs(AovNormalsSmooth))
                    {
                        float3 sn = front ? hit.shadingNormal : -hit.shadingNormal;
                        if (dot(sn, ng) <= 0.0f)
                            sn = ng;
                        addAov(AovNormalsSmooth, pixel, front ? sn : -sn);
                    }
                    addAov(AovPosition, pixel, hit.position);
                    addAov(AovUV, pixel, f3(hit.uv.x, hit.uv.y, 0.0f));
                    if (aovIs(AovAO))
                        addAov(AovAO, pixel, aoAov(hit.position, n, rng, rayTime));
                    if (aovIs(AovMotion))
                        addAov(AovMotion, pixel, motionAov(hit));
                    if (params.cryptoMask)
                    {
                        const float2 ids = params.instanceCrypto[hit.instance];
                        addCrypto(CryptoObject, pixel, ids.x);
                        addCrypto(CryptoMaterial, pixel, params.materialCrypto[hit.materialId]);
                        addCrypto(CryptoAsset, pixel, ids.y);
                    }
                }
            }
            if (front)
            {
                L += throughput * mat.emission;
                if (aovOn && bounce == 0)
                    addAov(AovEmission, pixel, throughput * mat.emission);
            }

            const bool rough = hadDiffuse;
            bool photonCaster = false;
            {
                // One call site (a second inlined copy of the light code costs speed even unused).
                const bool split = bounce == 0 && (aovIs(AovDiffuseLighting) || aovIs(AovRefractions) || aovIs(AovSpecularLighting));
                float3 matte = f3(0.0f), refracted = f3(0.0f);
                if constexpr (kHair)
                    photonCaster = hadDiffuse && params.photonCells[0] && params.instanceFlags &&
                                   (params.instanceFlags[hit.instance] & InstCausticCaster) &&
                                   mat.specularRoughness * mat.specularRoughness <= kPhotonAlpha;
                const float3 d = throughput * directLight<kBeck, kHair>(&c, hit.position, ng, n, rough, rng, split ? &matte : nullptr,
                                                          split ? &refracted : nullptr, receiveShadows, rayTime,
                                                          hit.sphere.w > 0.0f ? (front ? 1 : -1) : 0, photonCaster, nullptr,
                                                          rough ? -1 : lightTile);
                L += d;
                if (split)
                {
                    addAov(AovDiffuseLighting, pixel, throughput * matte);
                    addAov(AovRefractions, pixel, throughput * refracted);
                    addAov(AovSpecularLighting, pixel, d - throughput * (matte + refracted));
                }
            }

            if (bounce + 1 >= params.maxTotal)
                break;

            const ClosureSample bs = sampleClosure<kBeck, kHair>(c, rng.next(), rng.next(), rng.next(), rng.next());
            afterVolume = false;
            if (!bs.valid)
                break;
            if constexpr (kHair)
                casterChain = photonCaster && (bs.kind == BounceKind::Reflection || bs.kind == BounceKind::Refraction) &&
                              bs.alpha <= kPhotonAlpha;
            if (guidesOn && firstBounce == 2 && bs.kind != BounceKind::Refraction)
            {
                refrSeen(hit.position); // the refractions end here: this is what the glass shows
                firstBounce = 0;
            }
            if (bounce == 0)
            {
                if (guidesOn)
                    firstBounce = bs.kind == BounceKind::Refraction ? 2u : 0u;
                if (guidesOn && firstBounce == 2)
                    addAov(AovRefrDepth, pixel, f3(0.0f, 1.0f, 0.0f)); // (one more sample that refracted)
                if (bs.kind == BounceKind::Subsurface)
                    lightPass = pathPass = AovSSS;
                else if (bs.kind == BounceKind::Refraction)
                    lightPass = pathPass = AovRefractions;
                else if (bs.kind == BounceKind::Reflection)
                {
                    lightPass = AovSpecularLighting;
                    pathPass = AovReflections;
                }
            }

            if (bs.kind == BounceKind::Subsurface)
            {
                // (At the GI limit the light at the exit still counts, as a matte surface's direct light does: only
                // the bounce after it is dropped. Before, subsurface rendered black with GI off.)
                const bool sssLast = nDiffuse >= params.maxDiffuse;
                ++nDiffuse;
                // Subsurface seen only in bounced light (after a matte bounce) is drawn as matte of the same
                // colour when the render asks for it (sssSideProbes bit 4): no walk, no probe ray.
                // (bit 16, Fast Subsurface: at the camera's surface too. The light still goes to the SSS pass.)
                const bool asMatte = (hadDiffuse && (params.sssSideProbes & 4u)) || (params.sssSideProbes & 16u);
                const int sssTile = hadDiffuse ? -1 : lightTile; // (the path's first matte surface: learned light choice)
                hadDiffuse = true;
                prevLobe = 0;
                throughput *= bs.weight;
                // Enter: diffuse direction into the surface.
                float3 exitPos, exitNormal;
                if (asMatte)
                {
                    exitPos = hit.position;
                    exitNormal = ng;
                    throughput *= mat.subsurfaceColor;
                }
                else if (!subsurfaceWalk(mat, hit.sphere, offsetRay(hit.position, -ng),
                                         cosineAround(-n, rng.next(), rng.next()), throughput, rng, exitPos, exitNormal,
                                         rayTime, hit.instance, hit.position, ng))
                    break;
                coneSpread += 1.0f; // (textures seen from here: blurry is fine)
                // Exit: a diffuse surface facing out, with the walk's colour.
                // SSS Scatter pass: the same light sample (same random numbers: less noise) is also taken
                // where the ray came in, as a matte surface would be lit; the pass is the difference.
                // Compiled only into the AOV programs. (As a loop around the one call it slowed every
                // subsurface render: a shadow ray inside a loop is very expensive, measured +65% elsewhere.)
                Rng entryRng = rng;
                const float3 exitLight = throughput * directLight<kBeck, kHair>(nullptr, exitPos, exitNormal, exitNormal, true, rng,
                                                                         nullptr, nullptr, true, rayTime, 0, false, nullptr, sssTile);
                // A sample that came straight through the wall (it leaves facing away from where it went in) is
                // scatter in full, and so is everything the path finds after it (added at the end of the path).
                if (aovOn && bounce == 0 && !asMatte && aovIs(AovSssScatter) && dot(exitNormal, ng) < 0.0f)
                {
                    sssThrough = true;
                    addAov(AovSssScatter, pixel, exitLight);
                }
                else if (aovOn && bounce == 0 && aovIs(AovSssScatter))
                {
                    const float3 entryLight = throughput * directLight<kBeck, kHair>(nullptr, offsetRay(hit.position, ng), ng, n, true,
                                                                              entryRng, nullptr, nullptr, true, rayTime, 0, false, nullptr,
                                                                              sssTile);
                    if (isFinite(exitLight - entryLight))
                        addAov(AovSssScatter, pixel, exitLight - entryLight);
                }
                // At the camera's first surface this is direct light, like a matte surface's: not capped by the
                // indirect clamp (it was, which dimmed strongly lit tissue).
                if (bounce == 0)
                {
                    direct += exitLight;
                    if (aovOn)
                        addAov(AovSSS, pixel, exitLight);
                }
                else
                    indirect += exitLight;
                if (sssLast)
                    break;
                dir = cosineAround(exitNormal, rng.next(), rng.next());
                if (hit.sphere.w > 0.0f)
                    shading.insideSphere.w = 0.0f; // (the walk left the sphere)
                origin = offsetRay(exitPos, exitNormal);
                pickFrom = origin;
                pickLearned = sssTile >= 0;
                prevPdf = dot(dir, exitNormal) * kInvPi;
                prevSpecular = false;
                prevGlassSkipped = false;
                rayCanSeeLights = caustics; // the exit's light sampling used MIS only with caustics on
                continue;
            }

            // Redshift-style trace depth. Past a limit the ray is still traced, but only to collect
            // the lights it reaches directly (lightsOnly): light sampling counted on this bounce
            // ray finding them (the two are blended), and stopping here lost that share - with GI
            // off, a dome lit a matte surface at under a fifth of its brightness.
            bool overLimit = false;
            if (bs.kind == BounceKind::Diffuse && ++nDiffuse > params.maxDiffuse)
                overLimit = true;
            if (bs.kind == BounceKind::Reflection && ++nReflection > params.maxReflection)
                overLimit = true;
            if (bs.kind == BounceKind::Refraction && ++nRefraction > params.maxRefraction)
                overLimit = true;
            if (bs.kind != BounceKind::Diffuse && nReflection + nRefraction > params.maxCombined)
                overLimit = true;
            lightsOnly = overLimit;

            throughput *= bs.weight;
            prevLobe = bs.kind == BounceKind::Reflection ? 1u : bs.kind == BounceKind::Refraction ? 2u : 0u;
            // The cone widens with the lobe's blur (a mirror keeps it; matte: wide).
            coneSpread += bs.kind == BounceKind::Diffuse ? 1.0f : 2.0f * bs.alpha;
            const float3 wi = toWorld(c, bs.wi);
            const bool below = dot(wi, ng) < 0.0f;
            origin = offsetRay(hit.position, below ? -ng : ng);
            pickFrom = origin;
            pickLearned = !rough && lightTile >= 0;
            dir = wi;
            if (hit.sphere.w > 0.0f)
                enterOrLeaveSphere(shading, hit, dir); // refracting in, reflecting off its inside, or leaving
            prevPdf = bs.pdf;
            prevSpecular = false;
            if (caustics)
            {
                // Only thin-walled glass still lets shadow rays through; light behind it was
                // counted by light sampling already.
                prevGlassSkipped = rough && bs.glass && c.thin && bs.kind == BounceKind::Refraction;
                rayCanSeeLights = !prevGlassSkipped;
            }
            else
            {
                prevGlassSkipped = rough && bs.glass;
                rayCanSeeLights = !rough;
            }

            if (bs.kind == BounceKind::Diffuse || bs.alpha > kCausticAlpha)
                hadDiffuse = true; // matte or rough: from here on lights come only from light sampling
            if (bs.kind == BounceKind::Refraction && !c.thin)
            {
                bool nestedDone = false;
                if constexpr (kNested)
                {
                    if (etaNested > 0.0f)
                    {
                        mediumSigmaA = nestedApply(nested, nestedStep);
                        nestedDone = true;
                    }
                }
                if (!nestedDone)
                    mediumSigmaA = front ? mat.transmissionSigmaA : f3(0.0f); // entering or leaving
            }

            // Russian roulette: stop dark paths early, boost the survivors so it stays unbiased.
            if (bounce >= 3)
            {
                const float keep = fminf(maxComponent(throughput), 0.95f);
                if (rng.next() >= keep)
                    break;
                throughput *= 1.0f / keep;
            }
        }

        float indirectScale = 1.0f;
        if (params.clampIndirect > 0.0f)
        {
            const float peak = maxComponent(indirect);
            if (peak > params.clampIndirect)
                indirectScale = params.clampIndirect / peak;
        }
        const float3 radiance = direct + indirect * indirectScale;
        if (isFinite(radiance))
        {
            sumBeauty += radiance;
            const float l = fminf(luminance(radiance), 64.0f); // a rare firefly shouldn't keep a pixel going forever
            sumL2 += l * l;
            if (aovOn)
            {
                addAov(lightPass, pixel, firstBounceLight);
                addAov(pathPass, pixel, indirect * indirectScale);
                if (sssThrough)
                    addAov(AovSssScatter, pixel, indirect * indirectScale);
            }
        }
    }

    if (aovOn)
        for (uint32_t k = 0; k < AovCount; ++k)
            if (aovIs(k))
                ::addAov(k, pixel, aovSum[k]);
    if (aovOn && params.objectCover)
    {
        // x = the pixel's first object and y = samples that hit it; z = another object seen here and
        // w = samples that hit any other object.
        float4& g = params.objectCover[pixel];
        g = make_float4(params.objectIds[pixel], g.y + coverMain, coverOther > 0.0f ? coverOther : g.z,
                        g.w + (sumAlpha - coverMain));
    }
    const float n = float(samplesThisLaunch);
    if (params.adaptiveSumL2)
        params.adaptiveSumL2[pixel] += sumL2;
    float4& b = params.beauty[pixel];
    b = make_float4(b.x + sumBeauty.x, b.y + sumBeauty.y, b.z + sumBeauty.z, b.w + n);
    // The albedo buffer's 4th value carries alpha (coverage); beauty's 4th is the sample count.
    float4& a = params.albedo[pixel];
    a = make_float4(a.x + sumAlbedo.x, a.y + sumAlbedo.y, a.z + sumAlbedo.z, a.w + sumAlpha);
    float4& nn = params.normal[pixel];
    nn = make_float4(nn.x + sumNormal.x, nn.y + sumNormal.y, nn.z + sumNormal.z, nn.w + sumDepth);
}

extern "C" __global__ void __raygen__render() { renderPixel<false, false, false>(); }
extern "C" __global__ void __raygen__renderAov() { renderPixel<true, false, false>(); }
extern "C" __global__ void __raygen__renderAovGuides() { renderPixel<true, false, true>(); }
// With Beckmann highlights (Redshift's classic Material): only used when a material needs them.
extern "C" __global__ void __raygen__renderBeck() { renderPixel<false, true, false>(); }
extern "C" __global__ void __raygen__renderAovBeck() { renderPixel<true, true, false>(); }
extern "C" __global__ void __raygen__renderAovGuidesBeck() { renderPixel<true, true, true>(); }
// Nested glass (solid see-through objects overlap): own programs, as their extra ray and list would cost
// every render. Both handle Beckmann; the AOV one also the guides.
extern "C" __global__ void __raygen__renderNested() { renderPixel<false, true, false, true>(); }
extern "C" __global__ void __raygen__renderAovNested() { renderPixel<true, true, true, true>(); }
// Scenes with hair (everything else in them too: Beckmann, nested glass, the AOV guides).
extern "C" __global__ void __raygen__renderHair() { renderPixel<false, true, false, true, true>(); }
extern "C" __global__ void __raygen__renderAovHair() { renderPixel<true, true, true, true, true>(); }

// Displacement (once, when the scene is built): moves each vertex of a mesh along its normal by
// its material's displacement map. One thread per vertex.
extern "C" __global__ void __raygen__displace()
{
    const DisplaceJob& job = params.displace;
    const uint32_t i = optixGetLaunchIndex().x;
    if (i >= job.count)
        return;
    const GpuMaterial& m = params.materials[job.material];
    const float3 p = job.positions[i], n = job.normals[i];
    ShadeCtx ctx;
    ctx.P = ctx.Po = p;
    ctx.N = ctx.No = ctx.V = n;
    ctx.dpdu = ctx.dpdv = ctx.dpduObj = ctx.dpdvObj = f3(0.0f);
    ctx.uv = job.uvs ? job.uvs[i] : make_float2(0.0f, 0.0f);
    ctx.bary = make_float2(0.0f, 0.0f);
    ctx.prim = 0;
    ctx.instance = 0;
    ctx.geom = nullptr;
    ctx.seed = i;
    ctx.bounce = 0;
    ctx.lobe = 0;
    ctx.rayLength = 0.0f;
    ctx.front = true;
    const float span = m.displacementOldMax - m.displacementOldMin;
    if (m.displacementVector && m.networkDisplace == 0xff)
    {
        // Vector displacement: three directions at once.
        const float3 raw = inputColor<false>(m.displacementTex, ctx, f3(0.0f));
        const float k = span != 0.0f ? (m.displacementNewMax - m.displacementNewMin) / span : 0.0f;
        const float3 v = (f3(m.displacementNewMin) + (raw - f3(m.displacementOldMin)) * k) * (m.displacementScale * job.scale);
        float3 moved = p + v; // the object's own axes
        if (m.displacementVector == 2 && job.tangents)
        {
            const float4 tw = job.tangents[i];
            float3 t = f3(tw.x, tw.y, tw.z);
            t = t - n * dot(n, t);
            if (dot(t, t) > 1e-20f)
            {
                t = normalize(t);
                moved = p + t * v.x + n * v.y + cross(n, t) * (tw.w * v.z);
            }
            else
                moved = p + n * v.y;
        }
        job.out[i] = moved;
        return;
    }
    const float v = m.networkDisplace != 0xff
                        ? evaluateNetwork(m, ctx, 1u << m.networkDisplace).value[m.networkDisplace].x
                        : inputValue<false>(m.displacementTex, ctx, 0.0f);
    const float t = span != 0.0f ? (v - m.displacementOldMin) / span : 0.0f;
    const float d = (m.displacementNewMin + t * (m.displacementNewMax - m.displacementNewMin)) * m.displacementScale * job.scale;
    job.out[i] = p + n * d;
}

// Averages the running sums into plain images for the denoiser (one thread per pixel).
extern "C" __global__ void __raygen__resolve()
{
    const uint3 idx = optixGetLaunchIndex();
    const uint32_t pixel = idx.y * params.width + idx.x;
    const float4 b = params.beauty[pixel];
    const float4 a = params.albedo[pixel];
    const float4 n = params.normal[pixel];
    const float inv = b.w > 0.0f ? 1.0f / b.w : 0.0f;
    const float invN = b.w > 0.0f ? 1.0f / b.w : 0.0f; // (normal.w holds depth; beauty.w the samples)
    params.resolvedBeauty[pixel] = make_float4(b.x * inv, b.y * inv, b.z * inv, a.w * inv);
    params.resolvedAlbedo[pixel] = make_float4(a.x * inv, a.y * inv, a.z * inv, 1.0f);
    // Camera space (x right, y up, z towards the camera): OptiX's denoiser reads only x and y,
    // as directions on screen. (World space gave it the wrong edges unless looking down -Z.)
    const float3 nw = f3(n.x * invN, n.y * invN, n.z * invN);
    const GpuCamera& cam = params.camera;
    params.resolvedNormal[pixel] = make_float4(dot(nw, normalize(cam.right)), dot(nw, normalize(cam.up)),
                                               -dot(nw, normalize(cam.forward)), 0.0f);
}

// --- misses ---------------------------------------------------------------------------

extern "C" __global__ void __miss__radiance()
{
    // Nothing hit: hit.found stays 0 and the ray generation adds the sky and lights. Unless the ray
    // was inside a built-in sphere (HitShading::insideSphere): it was cut off at the sphere's wall,
    // which OptiX can't hit from inside, and that wall is the hit.
    Hit* hit = hitPointer();
    const HitShading* shading = hit->shading;
    if (!shading || shading->insideSphere.w <= 0.0f)
        return;
    const float4 sphere = shading->insideSphere;
    const float3 centre = f3(sphere.x, sphere.y, sphere.z);
    const float3 out = normalize(optixGetWorldRayOrigin() + optixGetWorldRayDirection() * optixGetRayTmax() - centre);
    hit->position = centre + out * sphere.w;
    hit->geomNormal = hit->shadingNormal = out;
    sphereUv(out, sphere.w, hit->uv, hit->dpdu, hit->dpdv);
    hit->tangent = hit->dpdu;
    hit->tangentSign = 1.0f;
    hit->sphere = sphere;
    hit->distance = optixGetRayTmax();
    hit->materialId = shading->insideMaterial;
    hit->blendScale = 1.0f;
    hit->instance = shading->insideInstance;
    // (A material with shader nodes keeps the node results of the last hit, normally this sphere's near side.)
    hit->objPosition = out * sphere.w;
    hit->objNormal = out;
    hit->objDpdu = hit->dpdu;
    hit->objDpdv = hit->dpdv;
    hit->bary = make_float2(0.0f, 0.0f);
    hit->prim = 0;
    hit->geom = nullptr;
    hit->found = 1;
}

extern "C" __global__ void __miss__shadow()
{
    optixSetPayload_3(optixGetPayload_3() | kShadowReachedLight);
}

// --- shadow rays: pass through glass and cutouts, tinted; stop at anything solid --------

// Texture coordinates of the candidate hit (any-hit runs before the closest hit is known).
__device__ __forceinline__ float2 anyHitUv(const HitGroupData& d)
{
    if (d.type == GeomType::Triangles)
    {
        const float2 bc = optixGetTriangleBarycentrics();
        if (!d.uvs)
            return bc;
        const uint3 tri = d.indices[optixGetPrimitiveIndex()];
        const float w0 = 1.0f - bc.x - bc.y;
        const float2 a = d.uvs[tri.x], b = d.uvs[tri.y], c = d.uvs[tri.z];
        return make_float2(a.x * w0 + b.x * bc.x + c.x * bc.y, a.y * w0 + b.y * bc.x + c.y * bc.y);
    }
    if (d.type == GeomType::Curves)
    {
        const float4 seg = d.curveSegs[optixGetPrimitiveIndex()];
        return make_float2(seg.w, seg.y + (seg.z - seg.y) * optixGetCurveParameter());
    }
    const float4 s = d.spheres[optixGetPrimitiveIndex()];
    const float3 p = optixGetObjectRayOrigin() + optixGetObjectRayDirection() * optixGetRayTmax();
    float2 uv;
    float3 du, dv;
    sphereUv(normalize(p - f3(s.x, s.y, s.z)), s.w, uv, du, dv);
    return uv;
}

// Cutout and shadow rays need the same object normal as the material's triplanar projection.
__device__ __forceinline__ float3 networkNormal(const HitGroupData& d, float3 point);

// A network's opacity channel at an any-hit (cut-outs, shadows). Not inlined: a call into the network written at
// these places made every node-graph render slower.
__device__ __noinline__ float networkOpacity(const GpuMaterial& m, const HitGroupData& d, ShadeCtx c)
{
    c.No = networkNormal(d, c.Po);
    return evaluateNetwork(m, c, 1u << m.networkOpacity).value[m.networkOpacity].x;
}

__device__ __forceinline__ float3 networkNormal(const HitGroupData& d, float3 point)
{
    const unsigned index = optixGetPrimitiveIndex();
    if (d.type == GeomType::Spheres)
    {
        const float4 sphere = d.spheres[index];
        return normalize(point - f3(sphere.x, sphere.y, sphere.z));
    }
    if (d.type == GeomType::Triangles)
    {
        const uint3 t = d.indices[index];
        const float2 b = optixGetTriangleBarycentrics();
        const float3 n = d.normals
            ? d.normals[t.x] * (1 - b.x - b.y) + d.normals[t.y] * b.x + d.normals[t.z] * b.y
            : cross(d.positions[t.y] - d.positions[t.x], d.positions[t.z] - d.positions[t.x]);
        if (dot(n, n) > 1e-20f) return normalize(n);
    }
    return normalize(-optixGetObjectRayDirection());
}

extern "C" __global__ void __anyhit__shadow()
{
    const HitGroupData& d = *reinterpret_cast<const HitGroupData*>(optixGetSbtDataPointer());
    const GpuMaterial& m = params.materials[d.materialId];
    // Render-time Clip Geo (one call: scenes without it pay a branch only).
    if (params.clipInfo)
    {
        const uint32_t clip = clipAnyHit();
        if (clip == 1)
        {
            optixIgnoreIntersection();
            return;
        }
        if (clip == 2)
            return;
    }
    // (First: these rays' payload 3 is a random seed, not the shadow / probe flags tested below.)
    if (!(optixGetRayFlags() & OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT))
    {
        // A camera or bounce ray (LaunchParams::cutoutAnyHit): cut-out parts are passed right here, by chance
        // (opacity = the chance the surface is there), so a ray through a stack of see-through cards costs one
        // trace instead of a trip through the path loop per card. Accepting = returning.
        if (d.type == GeomType::Spheres ||
            (m.opacity >= 1.0f && m.opacityTex.texture < 0 && m.opacityTex.program < 0 && m.networkOpacity == 0xff))
            return;
        ShadeCtx c;
        c.uv = anyHitUv(d);
        if (m.networkOpacity != 0xff || m.opacityTex.program >= 0)
        {
            c.V = -optixGetWorldRayDirection();
            c.P = optixGetWorldRayOrigin() + optixGetWorldRayDirection() * optixGetRayTmax();
            c.Po = optixGetObjectRayOrigin() + optixGetObjectRayDirection() * optixGetRayTmax();
            // The surface's own (smoothed) normal, facing the ray: opacity from a Fresnel / facing-ratio node.
            float3 n = c.V;
            if (d.type == GeomType::Triangles)
            {
                const float2 bc = optixGetTriangleBarycentrics();
                const uint3 tri = d.indices[optixGetPrimitiveIndex()];
                float3 nObj;
                if (d.normals)
                    nObj = d.normals[tri.x] * (1.0f - bc.x - bc.y) + d.normals[tri.y] * bc.x + d.normals[tri.z] * bc.y;
                else
                    nObj = cross(d.positions[tri.y] - d.positions[tri.x], d.positions[tri.z] - d.positions[tri.x]);
                const float3 nw = optixTransformNormalFromObjectToWorldSpace(nObj);
                if (dot(nw, nw) > 0.0f)
                    n = normalize(nw);
                if (dot(n, c.V) < 0.0f)
                    n = -n;
            }
            c.N = n;
            c.No = f3(0.0f, 1.0f, 0.0f);
            c.dpdu = c.dpdv = c.dpduObj = c.dpdvObj = f3(0.0f);
            c.bary = d.type == GeomType::Triangles ? optixGetTriangleBarycentrics() : make_float2(0.0f, 0.0f);
            c.prim = optixGetPrimitiveIndex();
            c.instance = optixGetInstanceId();
            c.geom = &d;
            c.seed = optixGetPayload_3();
            c.bounce = optixGetPayload_2() >> 8;
            c.lobe = (optixGetPayload_2() >> 4) & 3u;
            c.rayLength = optixGetRayTmax();
            c.front = optixIsFrontFaceHit();
        }
        const float o = clamp01(m.networkOpacity != 0xff ? networkOpacity(m, d, c) : inputValue<false>(m.opacityTex, c, m.opacity));
        if (o >= 1.0f)
            return;
        const uint32_t h = pcgHash(optixGetPayload_3() ^ (optixGetPrimitiveIndex() * 0x9E3779B9u) ^
                                   (optixGetInstanceId() * 0x85EBCA6Bu));
        if (float(h >> 8) * (1.0f / 16777216.0f) >= o)
            optixIgnoreIntersection();
        return;
    }
    if (optixGetPayload_3() & kShadowProbe)
    {
        // probeMedia (nested glass): note solid see-through surfaces, let the ray go on.
        ProbeResult* r = reinterpret_cast<ProbeResult*>(uint64_t(optixGetPayload_0()) | (uint64_t(optixGetPayload_1()) << 32));
        const uint32_t inst = optixGetInstanceId();
        if (inst != r->exclude && m.transmissionWeight > 0.0f && !m.thinWalled)
        {
            const float t = optixGetRayTmax();
            if (optixIsFrontFaceHit())
            {
                if (t < r->frontT)
                {
                    r->front = inst;
                    r->frontMat = d.materialId;
                    r->frontT = t;
                }
            }
            else if (t <= r->coincide)
                r->back = inst;
        }
        optixIgnoreIntersection();
        return;
    }
    const bool graph = m.networkOpacity != 0xff || m.opacityTex.program >= 0 || m.transmissionColorTex.program >= 0;
    const bool textured = m.opacityTex.texture >= 0 || m.transmissionColorTex.texture >= 0 || graph;
    ShadeCtx ctx;
    ctx.uv = textured ? anyHitUv(d) : make_float2(0.0f, 0.0f);
    if (graph)
    {
        // What the nodes need (shadow rays don't run the closest hit).
        ctx.V = -optixGetWorldRayDirection();
        ctx.P = optixGetWorldRayOrigin() + optixGetWorldRayDirection() * optixGetRayTmax();
        ctx.Po = optixGetObjectRayOrigin() + optixGetObjectRayDirection() * optixGetRayTmax();
        ctx.N = ctx.V;
        ctx.No = f3(0.0f, 1.0f, 0.0f);
        ctx.dpdu = ctx.dpdv = ctx.dpduObj = ctx.dpdvObj = f3(0.0f);
        ctx.bary = d.type == GeomType::Triangles ? optixGetTriangleBarycentrics() : make_float2(0.0f, 0.0f);
        ctx.prim = optixGetPrimitiveIndex();
        ctx.instance = optixGetInstanceId();
        ctx.geom = &d;
        ctx.seed = 0;
        ctx.bounce = 1;
        ctx.lobe = 0;
        ctx.rayLength = optixGetRayTmax();
        ctx.front = true;
    }
    const float opacity = clamp01(m.networkOpacity != 0xff ? networkOpacity(m, d, ctx) : inputValue<false>(m.opacityTex, ctx, m.opacity));
    // With caustics on, solid glass blocks shadow rays (its light comes through refracted paths);
    // thin-walled glass still lets them through.
    float through = (params.caustics && !m.thinWalled)
                        ? 0.0f
                        : m.transmissionWeight * (1.0f - m.metalness) * (1.0f - m.coatWeight * 0.04f);
    // Photon caustics with Override Refraction Shadows: a caustic caster's glass blocks this light (its
    // photons carry the light through instead).

    if (through <= 0.0f && opacity >= 1.0f)
    {
        optixTerminateRay(); // solid: the miss never runs, so the light is blocked
        return;
    }
    // Cut-out part lets light through untouched; the glass part tints it with the same
    // surface colour the camera sees (absorbing glass: its colour once per surface).
    const float3 colour = inputColor<false>(m.transmissionColorTex, ctx, m.transmissionColor);
    const float3 tint = m.thinWalled ? colour : sqrt3(colour);
    float3 t = f3(1.0f - opacity) + tint * (opacity * through * (1.0f - 0.04f * m.specularWeight));
    // Built-in spheres report only the near wall (OptiX: hollow): the far one dims the light again.
    // Except right at the ray's start: a shadow ray from this sphere's own surface heading into it
    // (see directLight) has just the far wall to cross.
    if (d.type == GeomType::Spheres && optixGetRayTmax() > 1.0e-3f * d.spheres[optixGetPrimitiveIndex()].w)
        t = t * t;
    const float r = __uint_as_float(optixGetPayload_0()) * t.x;
    const float g = __uint_as_float(optixGetPayload_1()) * t.y;
    const float b = __uint_as_float(optixGetPayload_2()) * t.z;
    if (fmaxf(r, fmaxf(g, b)) < 1e-4f)
    {
        optixTerminateRay();
        return;
    }
    optixSetPayload_0(__float_as_uint(r));
    optixSetPayload_1(__float_as_uint(g));
    optixSetPayload_2(__float_as_uint(b));
    if (through > 0.0f && opacity > 0.0f)
        optixSetPayload_3(optixGetPayload_3() | kShadowPassedGlass |
                          (params.instanceFlags && (params.instanceFlags[optixGetInstanceId()] & InstCausticCaster)
                               ? kShadowPassedCaster : 0u));
    optixIgnoreIntersection();
}

// --- closest hits ---------------------------------------------------------------------

// A shading context for a closest hit (what node graphs see).
__device__ __forceinline__ ShadeCtx hitContext(const Hit& hit, const HitGroupData& d, float3 dir)
{
    const uint32_t shade = optixGetPayload_2();
    ShadeCtx ctx;
    ctx.front = dot(hit.geomNormal, dir) < 0.0f;
    ctx.P = hit.position;
    ctx.Po = hit.objPosition;
    ctx.N = ctx.front ? hit.shadingNormal : -hit.shadingNormal;
    ctx.No = hit.objNormal;
    ctx.V = -dir;
    ctx.dpdu = hit.dpdu;
    ctx.dpdv = hit.dpdv;
    ctx.dpduObj = hit.objDpdu;
    ctx.dpdvObj = hit.objDpdv;
    ctx.uv = hit.uv;
    ctx.bary = hit.bary;
    ctx.prim = hit.prim;
    ctx.instance = hit.instance;
    ctx.geom = &d;
    ctx.seed = optixGetPayload_3();
    ctx.bounce = shade >> 8;
    ctx.lobe = (shade >> 4) & 3u;
    ctx.rayLength = hit.distance;
    if (hit.shading)
        setFootprint(ctx, hit.shading->coneWidth + hit.shading->coneSpread * hit.distance, hit.dpdu, hit.dpdv, dir,
                     hit.geomNormal, ctx.bounce);
    return ctx;
}

// Material blender: picks the base or one of the layers for this hit, with the probability each
// would have in the blend (base, then each layer laid over what's below by its mask). An additive
// layer (Redshift's Additive Mode) is added on top without covering what's below, so the weights can
// sum to more than 1: the pick is by weight / total and the picked material's light is multiplied by
// the total (`scale`), which averages to exactly the sum. Without additive layers the total is 1.
__device__ uint32_t pickBlendedMaterial(const GpuMaterial& b, const Hit& hit, const HitGroupData& d, float3 dir,
                                        float& scale)
{
    const ShadeCtx ctx = hitContext(hit, d, dir);
    const GpuTexRef* masks = &b.baseColorTex;
    float weight[7];
    weight[0] = 1.0f;
    for (uint32_t k = 1; k < b.blendCount; ++k)
    {
        const GpuTexRef& r = masks[k - 1];
        float m = (b.blendMaskGraphs >> (k - 1)) & 1u ? channelOf(runGraph<false>(r, ctx), r.channel)
                                                       : texValue(r, ctx.uv, 0.0f, ctx.uvFootprint);
        m = clamp01(m);
        if (!((b.blendAdditive >> (k - 1)) & 1u))
            for (uint32_t j = 0; j < k; ++j)
                weight[j] *= 1.0f - m;
        weight[k] = m;
    }
    // The pick leans towards the materials that return more light (blendPick): a thin specular layer added
    // over tissue then takes a small share of the samples instead of half, and the picture is less noisy.
    // chance = weight x blendPick; the picked material's light is multiplied by its weight / its chance.
    float total = 0.0f;
    for (uint32_t k = 0; k < b.blendCount; ++k)
    {
        weight[k] *= b.blendPick[k];
        total += weight[k];
    }
    scale = 1.0f;
    if (!(total > 0.0f))
        return uint32_t(b.blendMaterial[0]);
    float u = (pcgHash(ctx.seed ^ 0x7f4a7c15u) >> 8) * (1.0f / 16777216.0f) * total;
    for (uint32_t k = b.blendCount - 1; k > 0; --k)
    {
        if (u < weight[k])
        {
            scale = total / b.blendPick[k];
            return uint32_t(b.blendMaterial[k]);
        }
        u -= weight[k];
    }
    scale = total / b.blendPick[0];
    return uint32_t(b.blendMaterial[0]);
}

// Runs the hit material's shader-node graphs (if any) into the Hit, when the ray asked for it.
// Done here rather than in the ray generation: a call to the graph program inside the path loop
// slows every render by ~4%, graphs or not.
// kStores: also write the material's custom passes (Store ... To AOV); only the *Stores closest hits.
// The material's Michelangelo network (mnode) at a closest hit: its channels into the inputs wired to them, the bump
// channel's heights.
__device__ __forceinline__ void runNetwork(const GpuMaterial& m, Hit* hit, HitShading& sh, const ShadeCtx& ctx,
                                        uint32_t materialId)
{
    // Each channel the material uses goes to the inputs wired to it (networkSlots); the bump channel's height
    // is read at three points one step apart.
    const unsigned bumpChannel = m.networkBump;
    const unsigned height = bumpChannel != 0xff ? 1u << bumpChannel : 0u;
    const bool bump = height && (!ctx.bounce || ctx.lobe || m.network->diffuseDetail);
    const unsigned surface = m.networkSurface;
    constexpr unsigned simple = (1u << mnode::Colour) | (1u << mnode::Metal) | (1u << mnode::Rough);
    // One channel's value into every input it feeds (single values spread over r, g, b).
    auto route = [&](unsigned k, float3 v) {
        constexpr unsigned colours = (1u << mnode::Colour) | (1u << mnode::Emission) | (1u << mnode::SSSColour);
        if (!((colours >> k) & 1u))
            v = f3(v.x);
        for (unsigned slots = m.networkSlots[k]; slots; slots &= slots - 1u)
            sh.graph[__ffs(slots) - 1u] = make_float4(v.x, v.y, v.z, v.x);
    };
    NetworkSample* cached = nullptr;
    bool reuse = false;
    if (params.networkSamples && !ctx.bounce && bump && !(surface & ~(simple | height)))
    {
        cached = params.networkSamples + size_t(sh.pixel) * params.networkGrid * params.networkGrid + sh.stratum;
        const float3 delta = cached->position - ctx.Po;
        const float radius = kGraphBumpStep * m.network->vm.span;
        reuse = cached->instancePlusOne == hit->instance + 1 && cached->material == materialId &&
                fabsf(cached->uv.x - ctx.uv.x) <= kGraphBumpStep && fabsf(cached->uv.y - ctx.uv.y) <= kGraphBumpStep &&
                dot(delta, delta) <= radius * radius && dot(cached->normal, ctx.No) > .99999f;
    }
    if (reuse && !params.networkOneTap)
    {
        route(mnode::Colour, cached->colour);
        route(mnode::Metal, f3(cached->metal));
        route(mnode::Rough, f3(cached->rough));
        for (int i = 0; i < 3; ++i) sh.bumpHeight[i] = cached->height[i];
    }
    else
    {
        if (!bump)
            sh.bumpHeight[0] = sh.bumpHeight[1] = sh.bumpHeight[2] = 0;
#pragma unroll 1
        for (int i = 0; i < (reuse ? 2 : bump ? 3 : 1); ++i)
        {
            ShadeCtx c = ctx;
            const float du = i == 1 ? kGraphBumpStep : 0, dv = i == 2 ? kGraphBumpStep : 0;
            c.Po = ctx.Po + ctx.dpduObj * du + ctx.dpdvObj * dv;
            c.uv = make_float2(ctx.uv.x + du, ctx.uv.y + dv);
            const unsigned wanted = i ? height : bump ? surface : surface & ~height;
            if (!wanted)
                continue;
            const auto r = evaluateNetwork(m, c, wanted);
            if (bump)
                sh.bumpHeight[i] = r.value[bumpChannel].x;
            if (i) continue;
            if (cached && !reuse)
            {
                cached->instancePlusOne = hit->instance + 1;
                cached->material = materialId;
                cached->position = ctx.Po;
                cached->normal = ctx.No;
                cached->uv = ctx.uv;
                const auto v = r.value[mnode::Colour];
                cached->colour = f3(v.x, v.y, v.z);
                cached->metal = r.value[mnode::Metal].x;
                cached->rough = r.value[mnode::Rough].x;
            }
#pragma unroll 1
            for (unsigned parts = m.networkParts; parts; parts &= parts - 1u)
            {
                const unsigned k = __ffs(parts) - 1u;
                route(k, f3(r.value[k].x, r.value[k].y, r.value[k].z));
            }
        }
        if (reuse)
            sh.bumpHeight[2] = sh.bumpHeight[0] + (cached->height[2] - cached->height[0]);
        else if (cached)
            for (int i = 0; i < 3; ++i) cached->height[i] = sh.bumpHeight[i];
    }
}

template <bool kStores = false>
__device__ __forceinline__ void runHitGraphs(Hit* hit, const HitGroupData& d)
{
#ifdef BV_NO_GRAPHS // build with -DBV_NO_GRAPHS to time renders without node graphs
    return;
#endif
    const uint32_t shade = optixGetPayload_2();
    if (!(shade & kShade) || !hit->shading)
        return;
    HitShading& sh = *hit->shading;
    const float3 dir = optixGetWorldRayDirection();
    uint32_t materialId = d.materialId;
    if (params.materials[materialId].blendCount)
        materialId = pickBlendedMaterial(params.materials[materialId], *hit, d, dir, hit->blendScale);
    hit->materialId = materialId;
    const GpuMaterial& m = params.materials[materialId];
    if (!m.network && !m.graphInputs && m.normalMapTex.program < 0 && m.bumpMapTex.program < 0 && !(kStores && m.aovStoreCount))
        return;
    ShadeCtx ctx;
    ctx.front = dot(hit->geomNormal, dir) < 0.0f;
    ctx.P = hit->position;
    ctx.Po = hit->objPosition;
    ctx.N = ctx.front ? hit->shadingNormal : -hit->shadingNormal;
    ctx.No = hit->objNormal;
    ctx.V = -dir;
    ctx.dpdu = hit->dpdu;
    ctx.dpdv = hit->dpdv;
    ctx.dpduObj = hit->objDpdu;
    ctx.dpdvObj = hit->objDpdv;
    ctx.uv = hit->uv;
    ctx.bary = hit->bary;
    ctx.prim = hit->prim;
    ctx.instance = hit->instance;
    ctx.geom = &d;
    ctx.seed = optixGetPayload_3();
    ctx.bounce = shade >> 8;
    ctx.lobe = (shade >> 4) & 3u;
    ctx.rayLength = hit->distance;
    setFootprint(ctx, sh.coneWidth + sh.coneSpread * hit->distance, hit->dpdu, hit->dpdv, dir, hit->geomNormal, ctx.bounce);
    // Inputs whose graphs hold ambient-occlusion nodes run twice (ray clear / blocked), without
    // tracing; then one ray decides. (Tracing in the middle of a graph run, with all its state
    // alive across the trace, made a floor with an AO node render twice as slowly; tracing from
    // the ray generation instead slowed every render, AO or not.)
    const uint32_t ao = m.occlusionInputs;
    AoProbe probe;
    probe.set = 0;
    const GpuTexRef* refs = &m.baseColorTex;
    // Normal and bump maps first: the other inputs' nodes then see the bumped surface (as in Redshift: an
    // AO or Fresnel node shows the bump, e.g. a Surface Shader AO pass over a shading group's Bump Map).
    if (m.normalMapTex.program >= 0)
    {
        const bool twice = (ao >> InNormalMap) & 1u;
        sh.normalMapValue = rgb(runGraph<true>(m.normalMapTex, ctx, twice ? 1u : 0u, &probe));
        if (twice)
            sh.normalMapBlocked = rgb(runGraph<true>(m.normalMapTex, ctx, 2u, &probe));
    }
    if (m.bumpMapTex.program >= 0)
    {
        const bool twice = (ao >> InBumpMap) & 1u;
#pragma unroll 1
        for (int q = 0; q < (twice ? 6 : 3); ++q)
        {
            ShadeCtx c = ctx;
            const int step = q % 3;
            const float du = step == 1 ? kGraphBumpStep : 0.0f, dv = step == 2 ? kGraphBumpStep : 0.0f;
            c.uv = make_float2(ctx.uv.x + du, ctx.uv.y + dv);
            c.P = ctx.P + hit->dpdu * du + hit->dpdv * dv;
            c.Po = ctx.Po + hit->objDpdu * du + hit->objDpdv * dv;
            const float h = channelOf(runGraph<true>(m.bumpMapTex, c, twice ? (q < 3 ? 1u : 2u) : 0u, &probe),
                                      m.bumpMapTex.channel);
            (q < 3 ? sh.bumpHeight : sh.bumpBlocked)[step] = h;
        }
    }
    if (m.graphInputs && !(m.lobeFlags & LobeNormalWorld) &&
        (m.normalMapTex.texture >= 0 || m.normalMapTex.program >= 0 || m.bumpMapTex.texture >= 0 ||
         m.bumpMapTex.program >= 0))
    {
        const float3 nb = detailNormal(m, *hit, ctx, hit->shadingNormal);
        ctx.N = ctx.front ? nb : -nb;
    }
    if constexpr (!kStores)
    {
        // (The loop exactly as it was before custom passes: reshaped, the plain graph programs ran 3% slower.)
#pragma unroll 1
        for (uint32_t mask = m.graphInputs; mask; mask &= mask - 1u)
        {
            const uint32_t k = __ffs(mask) - 1u;
            const bool twice = (ao >> k) & 1u;
            sh.graph[k] = runGraph<true>(refs[k], ctx, twice ? 1u : 0u, &probe);
            if (twice)
                sh.graphBlocked[k] = runGraph<true>(refs[k], ctx, 2u, &probe);
        }
    }
    else
    {
    // The material's inputs, then (camera hits) the custom passes' values (Store ... To AOV), through ONE call of the
    // graph interpreter: a second call site for the passes made every node-graph render 18% slower (measured).
    const uint32_t stores = ctx.bounce == 0 ? m.aovStoreCount : 0u;
    uint32_t store = 0;
#pragma unroll 1
    for (uint32_t mask = m.graphInputs; mask || store < stores;)
    {
        const bool isStore = mask == 0u;
        const uint32_t k = isStore ? 0u : __ffs(mask) - 1u;
        const GpuTexRef& ref = isStore ? m.aovStoreTex[store] : refs[k];
        float4 g;
        if (isStore && ref.program < 0)
        {
            const float4 base = m.aovStoreValue[store];
            g = ref.texture >= 0 ? f4(texColor(ref, ctx.uv, f3(base.x, base.y, base.z), ctx.uvFootprint), 1.0f) : base;
        }
        else
        {
            const bool twice = !isStore && ((ao >> k) & 1u);
            g = runGraph<true>(ref, ctx, twice ? 1u : 0u, &probe);
            if (twice)
                sh.graphBlocked[k] = runGraph<true>(ref, ctx, 2u, &probe);
        }
        if (!isStore)
        {
            sh.graph[k] = g;
            mask &= mask - 1u;
            continue;
        }
        const int32_t slot = params.aovSlot[m.aovStoreSlot[store]];
        ++store;
        const float3 v = (ref.program >= 0 && ref.channel) ? f3(channelOf(g, ref.channel)) : rgb(g);
        if (slot < 0 || !isFinite(v))
            continue;
        float4& a = params.aovs[size_t(slot) * params.width * params.height + sh.pixel];
        atomicAdd(&a.x, v.x);
        atomicAdd(&a.y, v.y);
        atomicAdd(&a.z, v.z);
    }
    }
    // The one occlusion ray, traced last (little else is alive across the trace, which keeps
    // it cheap), picks which run's results stand.
    if (probe.set && traceBlocked(probe.origin, probe.dir, probe.tMax, optixGetRayTime()))
    {
#pragma unroll 1
        for (uint32_t mask = m.graphInputs & ao; mask; mask &= mask - 1u)
        {
            const uint32_t k = __ffs(mask) - 1u;
            sh.graph[k] = sh.graphBlocked[k];
        }
        if ((ao >> InNormalMap) & 1u)
            sh.normalMapValue = sh.normalMapBlocked;
        if ((ao >> InBumpMap) & 1u)
            for (int q = 0; q < 3; ++q)
                sh.bumpHeight[q] = sh.bumpBlocked[q];
    }
    if constexpr (kStores) // (networks run only in the Stores closest hits: see materialStores in renderer.cpp)
        if (m.network)
            runNetwork(m, hit, sh, ctx, materialId);
    if (m.lobeFlags & LobeNormalWorld)
    {
        // Round Corners gives a world-space normal (facing the ray's side): written in the frame detailNormal
        // uses (the hit's tangent and smoothed normal), so it is applied like any normal map.
        float3 w = sh.normalMapValue * 2.0f - f3(1.0f);
        if (!ctx.front)
            w = w * -1.0f;
        const float3 n = hit->shadingNormal;
        float3 t = hit->tangent - n * dot(n, hit->tangent);
        float3 v = f3(0.0f, 0.0f, 1.0f);
        if (dot(t, t) > 1e-12f && dot(w, w) > 1e-12f)
        {
            t = normalize(t);
            const float3 b = cross(n, t) * hit->tangentSign;
            w = normalize(w);
            v = f3(dot(w, t), dot(w, b), dot(w, n));
        }
        sh.normalMapValue = v * 0.5f + f3(0.5f);
    }
}

// Two versions of each closest-hit program: plain, and one that also runs the material's node
// graphs (kGraphs). Each geometry gets the one its material needs, so objects without node graphs
// run no graph code at all.
template <bool kGraphs, bool kStores = false> __device__ __forceinline__ void hitTriangles()
{
    const HitGroupData& d = *reinterpret_cast<const HitGroupData*>(optixGetSbtDataPointer());
    const uint32_t prim = optixGetPrimitiveIndex();
    const uint3 tri = d.indices[prim];
    const float2 bc = optixGetTriangleBarycentrics();
    const float w0 = 1.0f - bc.x - bc.y;

    float3 p0 = d.positions[tri.x], p1 = d.positions[tri.y], p2 = d.positions[tri.z];
    if (params.motionBlur && d.motion)
    {
        // Deformation blur: the triangle where the ray met it (points move by `motion` over the shutter).
        const float k = optixGetRayTime() - 0.5f;
        p0 = p0 + d.motion[tri.x] * k;
        p1 = p1 + d.motion[tri.y] * k;
        p2 = p2 + d.motion[tri.z] * k;
    }
    const float3 pObj = p0 * w0 + p1 * bc.x + p2 * bc.y;
    const float3 ngObj = cross(p1 - p0, p2 - p0);
    float3 nObj = ngObj;
    if (d.normals)
        nObj = d.normals[tri.x] * w0 + d.normals[tri.y] * bc.x + d.normals[tri.z] * bc.y;

    // Texture coordinates and how the surface moves with them.
    float2 uv0 = make_float2(0.0f, 0.0f), uv1 = make_float2(1.0f, 0.0f), uv2 = make_float2(0.0f, 1.0f);
    if (d.uvs)
    {
        uv0 = d.uvs[tri.x];
        uv1 = d.uvs[tri.y];
        uv2 = d.uvs[tri.z];
    }
    const float2 uv = make_float2(uv0.x * w0 + uv1.x * bc.x + uv2.x * bc.y, uv0.y * w0 + uv1.y * bc.x + uv2.y * bc.y);
    const float du1 = uv1.x - uv0.x, dv1 = uv1.y - uv0.y, du2 = uv2.x - uv0.x, dv2 = uv2.y - uv0.y;
    const float det = du1 * dv2 - dv1 * du2;
    float3 dpdu, dpdv;
    if (fabsf(det) > 1e-12f)
    {
        const float inv = 1.0f / det;
        dpdu = ((p1 - p0) * dv2 - (p2 - p0) * dv1) * inv;
        dpdv = ((p2 - p0) * du1 - (p1 - p0) * du2) * inv;
    }
    else
    {
        basis(normalize(ngObj), dpdu, dpdv);
    }

    Hit* hit = hitPointer();
    hit->position = optixTransformPointFromObjectToWorldSpace(pObj);
    hit->geomNormal = normalize(optixTransformNormalFromObjectToWorldSpace(ngObj));
    hit->shadingNormal = normalize(optixTransformNormalFromObjectToWorldSpace(nObj));
    hit->dpdu = optixTransformVectorFromObjectToWorldSpace(dpdu);
    hit->dpdv = optixTransformVectorFromObjectToWorldSpace(dpdv);
    if (d.tangents)
    {
        const float4 t0 = d.tangents[prim * 3], t1 = d.tangents[prim * 3 + 1], t2 = d.tangents[prim * 3 + 2];
        const float3 t = f3(t0.x, t0.y, t0.z) * w0 + f3(t1.x, t1.y, t1.z) * bc.x + f3(t2.x, t2.y, t2.z) * bc.y;
        hit->tangent = optixTransformVectorFromObjectToWorldSpace(t);
        hit->tangentSign = t0.w < 0.0f ? -1.0f : 1.0f;
    }
    else
    {
        hit->tangent = hit->dpdu;
        hit->tangentSign = 1.0f;
    }
    hit->uv = uv;
    hit->sphere = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    hit->distance = optixGetRayTmax();
    hit->materialId = d.materialId;
    hit->blendScale = 1.0f;
    hit->instance = optixGetInstanceId();
    hit->found = 1;
    if (kGraphs || (optixGetPayload_2() & kObjectData))
    {
    hit->objPosition = pObj;
    hit->objNormal = normalize(nObj);
    hit->objDpdu = dpdu;
    hit->objDpdv = dpdv;
    hit->bary = bc;
    hit->prim = prim;
    hit->geom = &d;
    }
    if (kGraphs)
        runHitGraphs<kStores>(hit, d);
}

extern "C" __global__ void __closesthit__triangles() { hitTriangles<false>(); }
extern "C" __global__ void __closesthit__trianglesGraphs() { hitTriangles<true>(); }
extern "C" __global__ void __closesthit__trianglesStores() { hitTriangles<true, true>(); }

template <bool kGraphs, bool kStores = false> __device__ __forceinline__ void hitSpheres()
{
    const HitGroupData& d = *reinterpret_cast<const HitGroupData*>(optixGetSbtDataPointer());
    float4 s = d.spheres[optixGetPrimitiveIndex()];
    if (params.motionBlur && d.motion)
    {
        // Particle blur: the centre where the ray met it.
        const float3 v = d.motion[optixGetPrimitiveIndex()] * (optixGetRayTime() - 0.5f);
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
    }
    const float3 centre = f3(s.x, s.y, s.z);

    const float3 worldPos = optixGetWorldRayOrigin() + optixGetWorldRayDirection() * optixGetRayTmax();
    const float3 objPos = optixTransformPointFromWorldToObjectSpace(worldPos);
    const float3 nObj = normalize(objPos - centre);

    float2 uv;
    float3 dpdu, dpdv;
    sphereUv(nObj, s.w, uv, dpdu, dpdv);

    Hit* hit = hitPointer();
    // Snap the point onto the sphere: more precise than the ray distance alone.
    hit->position = optixTransformPointFromObjectToWorldSpace(centre + nObj * s.w);
    hit->geomNormal = normalize(optixTransformNormalFromObjectToWorldSpace(nObj));
    hit->shadingNormal = hit->geomNormal;
    hit->dpdu = optixTransformVectorFromObjectToWorldSpace(dpdu);
    hit->dpdv = optixTransformVectorFromObjectToWorldSpace(dpdv);
    hit->tangent = hit->dpdu;
    hit->tangentSign = 1.0f;
    hit->uv = uv;
    // World-space sphere for exact subsurface exits. Assumes uniform scale on the instance.
    const float3 worldCentre = optixTransformPointFromObjectToWorldSpace(centre);
    const float worldRadius = length(optixTransformVectorFromObjectToWorldSpace(f3(s.w, 0.0f, 0.0f)));
    hit->sphere = make_float4(worldCentre.x, worldCentre.y, worldCentre.z, worldRadius);
    hit->distance = optixGetRayTmax();
    hit->materialId = d.materialId;
    hit->blendScale = 1.0f;
    hit->instance = optixGetInstanceId();
    hit->found = 1;
    if (kGraphs || (optixGetPayload_2() & kObjectData))
    {
    hit->objPosition = centre + nObj * s.w;
    hit->objNormal = nObj;
    hit->objDpdu = dpdu;
    hit->objDpdv = dpdv;
    hit->bary = make_float2(0.0f, 0.0f);
    hit->prim = optixGetPrimitiveIndex();
    hit->geom = &d;
    }
    if (kGraphs)
        runHitGraphs<kStores>(hit, d);
}

extern "C" __global__ void __closesthit__spheres() { hitSpheres<false>(); }
extern "C" __global__ void __closesthit__spheresGraphs() { hitSpheres<true>(); }
extern "C" __global__ void __closesthit__spheresStores() { hitSpheres<true, true>(); }

// Hair strands (round Catmull-Rom curves). Texture coordinates: u = a random number per strand,
// v = 0 at the root .. 1 at the tip (a ramp on v colours root to tip). The tangent runs along the
// strand (the hair BSDF's fibre direction); the normal points from the strand's axis to the hit.
template <bool kGraphs, bool kStores = false> __device__ __forceinline__ void hitCurves()
{
    const HitGroupData& d = *reinterpret_cast<const HitGroupData*>(optixGetSbtDataPointer());
    const uint32_t prim = optixGetPrimitiveIndex();
    const float u = optixGetCurveParameter();
    float4 q[4];
    optixGetCatmullRomVertexData(q);
    // Catmull-Rom: the point on the axis and its derivative at u.
    const float u2 = u * u, u3 = u2 * u;
    const float b0 = 0.5f * (-u3 + 2.0f * u2 - u), b1 = 0.5f * (3.0f * u3 - 5.0f * u2 + 2.0f);
    const float b2 = 0.5f * (-3.0f * u3 + 4.0f * u2 + u), b3 = 0.5f * (u3 - u2);
    const float d0 = 0.5f * (-3.0f * u2 + 4.0f * u - 1.0f), d1 = 0.5f * (9.0f * u2 - 10.0f * u);
    const float d2 = 0.5f * (-9.0f * u2 + 8.0f * u + 1.0f), d3 = 0.5f * (3.0f * u2 - 2.0f * u);
    const float3 p0 = f3(q[0].x, q[0].y, q[0].z), p1 = f3(q[1].x, q[1].y, q[1].z);
    const float3 p2 = f3(q[2].x, q[2].y, q[2].z), p3 = f3(q[3].x, q[3].y, q[3].z);
    const float3 axis = p0 * b0 + p1 * b1 + p2 * b2 + p3 * b3;
    float3 along = p0 * d0 + p1 * d1 + p2 * d2 + p3 * d3;
    const float radius = fmaxf(q[0].w * b0 + q[1].w * b1 + q[2].w * b2 + q[3].w * b3, 1e-7f);
    if (dot(along, along) < 1e-20f)
        along = p2 - p1;
    const float3 tObj = normalize(along);
    const float3 worldPos = optixGetWorldRayOrigin() + optixGetWorldRayDirection() * optixGetRayTmax();
    const float3 objPos = optixTransformPointFromWorldToObjectSpace(worldPos);
    float3 nObj = objPos - axis;
    nObj = nObj - tObj * dot(nObj, tObj);
    if (dot(nObj, nObj) < 1e-20f)
    {
        float3 b;
        basis(tObj, nObj, b);
    }
    nObj = normalize(nObj);
    const float4 seg = d.curveSegs[prim];
    const float v = seg.y + (seg.z - seg.y) * u;

    Hit* hit = hitPointer();
    hit->position = worldPos;
    hit->geomNormal = normalize(optixTransformNormalFromObjectToWorldSpace(nObj));
    hit->shadingNormal = hit->geomNormal;
    const float3 dpdvObj = along * (1.0f / fmaxf(seg.z - seg.y, 1e-6f)); // along the strand per unit of v
    const float3 dpduObj = cross(tObj, nObj) * (2.0f * kPi * radius);   // around it
    hit->dpdu = optixTransformVectorFromObjectToWorldSpace(dpduObj);
    hit->dpdv = optixTransformVectorFromObjectToWorldSpace(dpdvObj);
    hit->tangent = optixTransformVectorFromObjectToWorldSpace(tObj);
    hit->tangentSign = 1.0f;
    hit->uv = make_float2(seg.w, v);
    hit->sphere = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    hit->distance = optixGetRayTmax();
    hit->materialId = d.materialId;
    hit->blendScale = 1.0f;
    hit->instance = optixGetInstanceId();
    hit->found = 1;
    if (kGraphs || (optixGetPayload_2() & kObjectData))
    {
    hit->objPosition = objPos;
    hit->objNormal = nObj;
    hit->objDpdu = dpduObj;
    hit->objDpdv = dpdvObj;
    hit->bary = make_float2(u, 0.0f);
    hit->prim = prim;
    hit->geom = &d;
    }
    if (kGraphs)
        runHitGraphs<kStores>(hit, d);
}

extern "C" __global__ void __closesthit__curves() { hitCurves<false>(); }
extern "C" __global__ void __closesthit__curvesGraphs() { hitCurves<true>(); }
extern "C" __global__ void __closesthit__curvesStores() { hitCurves<true, true>(); }
