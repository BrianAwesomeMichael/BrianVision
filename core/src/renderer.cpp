#include "bv/renderer.h"
#include <bv/distance_tree.h>

#include "launch_params.h"
#include "microfacet.h"
#include "image_denoise.h"
#include "postfx_gpu.h"

#include <mutex>
#include "oidn_denoise.h"
#include "shader_compiler.h"
#include "mnode_load.h"
#include "textures.h"
#include "volumes.h"

#include <mikktspace.h>
#include <functional>

#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h> // must appear in exactly one source file
#include <optix_stack_size.h>
#include <optix_stubs.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <unordered_map>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <thread>
#include <atomic>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#define BV_CUDA(call)                                                                                    \
    do                                                                                                   \
    {                                                                                                    \
        const cudaError_t e_ = (call);                                                                   \
        if (e_ != cudaSuccess)                                                                           \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e_) + " (" #call ")"); \
    } while (0)

#define BV_OPTIX(call)                                                                                   \
    do                                                                                                   \
    {                                                                                                    \
        const OptixResult r_ = (call);                                                                   \
        if (r_ != OPTIX_SUCCESS)                                                                         \
            throw std::runtime_error(std::string("OptiX error: ") + optixGetErrorName(r_) + " (" #call ")"); \
    } while (0)

namespace bv
{
namespace
{

// Hair curves' acceleration structures (the built-in curve module must be made with the same flags).
// Random vertex access: the closest hit reads the segment's control points.
constexpr unsigned kCurveBuildFlags = unsigned(OPTIX_BUILD_FLAG_PREFER_FAST_TRACE) | unsigned(OPTIX_BUILD_FLAG_ALLOW_COMPACTION) |
                                      unsigned(OPTIX_BUILD_FLAG_ALLOW_RANDOM_VERTEX_ACCESS);

// GPU memory that frees itself.
class DeviceBuffer
{
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() { release(); }
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)), size_(std::exchange(o.size_, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept
    {
        if (this != &o)
        {
            release();
            ptr_ = std::exchange(o.ptr_, nullptr);
            size_ = std::exchange(o.size_, 0);
        }
        return *this;
    }

    void alloc(size_t bytes)
    {
        release();
        if (bytes)
            BV_CUDA(cudaMalloc(&ptr_, bytes));
        size_ = bytes;
    }
    template <typename T> void upload(const T* data, size_t count)
    {
        alloc(count * sizeof(T));
        if (count)
            BV_CUDA(cudaMemcpy(ptr_, data, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void release()
    {
        if (ptr_)
            cudaFree(ptr_);
        ptr_ = nullptr;
        size_ = 0;
    }

    CUdeviceptr d() const { return reinterpret_cast<CUdeviceptr>(ptr_); }
    template <typename T> T* as() const { return static_cast<T*>(ptr_); }
    size_t size() const { return size_; }

private:
    void* ptr_ = nullptr;
    size_t size_ = 0;
};

template <typename T> struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord
{
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};
struct EmptyData
{
    int unused;
};

void optixLog(unsigned int level, const char* tag, const char* message, void*)
{
    std::fprintf(stderr, "[OptiX %u][%s] %s\n", level, tag, message);
}

float3 toF3(const Vec3& v) { return make_float3(v.x, v.y, v.z); }

float clampf(float v, float lo, float hi) { return std::min(std::max(v, lo), hi); }
float3 clampColor(const Vec3& v) { return make_float3(std::max(v.x, 0.0f), std::max(v.y, 0.0f), std::max(v.z, 0.0f)); }

// Directional albedo tables (see microfacet.h), by numerical integration with a stratified
// grid of samples. Takes a few milliseconds; done once per renderer.
std::vector<float> buildGgxAlbedoTable()
{
    constexpr int n = kAlbedoTableSize, grid = 64;
    std::vector<float> table(n * n);
    for (int j = 0; j < n; ++j)
    {
        const float roughness = float(j) / (n - 1);
        const float a = std::max(roughness * roughness, 1e-3f);
        for (int i = 0; i < n; ++i)
        {
            const float mu = std::max(float(i) / (n - 1), 1e-3f);
            const float3 wo = make_float3(std::sqrt(1.0f - mu * mu), 0.0f, mu);
            double sum = 0.0;
            for (int y = 0; y < grid; ++y)
                for (int x = 0; x < grid; ++x)
                {
                    const float3 m = ggxSampleVisible(wo, alpha2(a), (x + 0.5f) / grid, (y + 0.5f) / grid);
                    const float3 wi = reflectAbout(wo, m);
                    if (wi.z > 0.0f)
                        sum += ggxG2(wo, wi, alpha2(a)) / ggxG1(wo, alpha2(a)); // f cos / pdf with Fresnel = 1
                }
            table[j * n + i] = float(sum / (grid * grid));
        }
    }
    return table;
}

// Rough glass (axes in microfacet.h, lookupGlassAlbedo): what reflection + refraction return for one
// bounce, sampled as the renderer samples it.
std::vector<float> buildGlassAlbedoTable()
{
    constexpr int grid = 48;
    std::vector<float> table(kGlassTableSize);
    std::vector<std::thread> workers;
    const unsigned threads = std::max(1u, std::min(std::thread::hardware_concurrency(), unsigned(kGlassIor)));
    for (unsigned t = 0; t < threads; ++t)
        workers.emplace_back([&, t] {
            for (int k = int(t); k < kGlassIor; k += int(threads))
                for (int side = 0; side < 2; ++side)
                {
                    const float ior = 1.0f + (kGlassIorMax - 1.0f) * float(k) / (kGlassIor - 1);
                    const float eta = side ? 1.0f / ior : ior;
                    for (int r = 0; r < kGlassRough; ++r)
                    {
                        const float rough = float(r) / (kGlassRough - 1);
                        const float2 a = alpha2(std::max(rough * rough, 1e-3f));
                        for (int i = 0; i < kGlassMu; ++i)
                        {
                            const float mu = std::max(float(i) / (kGlassMu - 1), 1e-3f);
                            const float3 wo = make_float3(std::sqrt(1.0f - mu * mu), 0.0f, mu);
                            const float g1 = ggxG1(wo, a);
                            double sum = 0.0;
                            for (int y = 0; y < grid; ++y)
                                for (int x = 0; x < grid; ++x)
                                {
                                    const float3 m = ggxSampleVisible(wo, a, (x + 0.5f) / grid, (y + 0.5f) / grid);
                                    const float cosI = dot(wo, m);
                                    if (cosI <= 0.0f)
                                        continue;
                                    const float fr = fresnelDielectric(cosI, eta);
                                    const float3 wr = reflectAbout(wo, m);
                                    if (wr.z > 0.0f)
                                        sum += fr * ggxG2(wo, wr, a) / g1;
                                    const float sin2T = std::max(0.0f, 1.0f - cosI * cosI) / (eta * eta);
                                    if (fr < 1.0f && sin2T < 1.0f)
                                    {
                                        const float cosT = std::sqrt(1.0f - sin2T);
                                        const float3 wt = make_float3(-wo.x / eta + m.x * (cosI / eta - cosT),
                                                                      -wo.y / eta + m.y * (cosI / eta - cosT),
                                                                      -wo.z / eta + m.z * (cosI / eta - cosT));
                                        if (wt.z < 0.0f)
                                            sum += (1.0f - fr) * ggxG2(wo, wt, a) / g1;
                                    }
                                }
                            table[size_t(((side * kGlassIor + k) * kGlassRough + r) * kGlassMu + i)] =
                                std::min(float(sum / (grid * grid)), 1.0f);
                        }
                    }
                }
        });
    for (std::thread& w : workers)
        w.join();
    return table;
}

// Anisotropic GGX (axes in microfacet.h, lookupAnisoAlbedo).
std::vector<float> buildAnisoAlbedoTable()
{
    constexpr int grid = 48;
    std::vector<float> table(kAnisoTableSize);
    std::vector<std::thread> workers;
    const unsigned threads = std::max(1u, std::min(std::thread::hardware_concurrency(), unsigned(kAnisoRatio)));
    for (unsigned t = 0; t < threads; ++t)
        workers.emplace_back([&, t] {
            for (int q = int(t); q < kAnisoRatio; q += int(threads))
                for (int r = 0; r < kAnisoRough; ++r)
                {
                    const float rough = float(r) / (kAnisoRough - 1);
                    const float ax = std::max(rough * rough, 1e-3f);
                    const float2 a = make_float2(ax, std::max(ax * float(q) / (kAnisoRatio - 1), 1e-3f));
                    for (int p = 0; p < kAnisoPhi; ++p)
                    {
                        const float phi = 0.5f * kPi * float(p) / (kAnisoPhi - 1);
                        for (int i = 0; i < kAnisoMu; ++i)
                        {
                            const float mu = std::max(float(i) / (kAnisoMu - 1), 1e-3f);
                            const float st = std::sqrt(1.0f - mu * mu);
                            const float3 wo = make_float3(st * std::cos(phi), st * std::sin(phi), mu);
                            double sum = 0.0;
                            for (int y = 0; y < grid; ++y)
                                for (int x = 0; x < grid; ++x)
                                {
                                    const float3 m = ggxSampleVisible(wo, a, (x + 0.5f) / grid, (y + 0.5f) / grid);
                                    const float3 wi = reflectAbout(wo, m);
                                    if (wi.z > 0.0f)
                                        sum += ggxG2(wo, wi, a) / ggxG1(wo, a);
                                }
                            table[size_t(((q * kAnisoRough + r) * kAnisoPhi + p) * kAnisoMu + i)] = float(sum / (grid * grid));
                        }
                    }
                }
        });
    for (std::thread& w : workers)
        w.join();
    return table;
}

std::vector<float> buildSheenAlbedoTable()
{
    constexpr int n = kAlbedoTableSize, grid = 64;
    std::vector<float> table(n * n);
    for (int j = 0; j < n; ++j)
    {
        const float roughness = 0.05f + 0.95f * float(j) / (n - 1);
        for (int i = 0; i < n; ++i)
        {
            const float mu = std::max(float(i) / (n - 1), 1e-3f);
            const float3 wo = make_float3(std::sqrt(1.0f - mu * mu), 0.0f, mu);
            double sum = 0.0;
            for (int y = 0; y < grid; ++y)
                for (int x = 0; x < grid; ++x)
                {
                    const float3 wi = cosineSample((x + 0.5f) / grid, (y + 0.5f) / grid);
                    sum += kPi * sheenBrdf(wo, wi, roughness); // f cos / pdf, pdf = cos / pi
                }
            table[j * n + i] = std::min(float(sum / (grid * grid)), 1.0f);
        }
    }
    return table;
}

GpuMaterial toGpu(const Material& m, TextureManager& textures, ShaderCompiler& graphs, const std::string& folder,
                  const std::vector<GpuShaderOp>& ops)
{
    // An input's image file, or its shader-node graph.
    struct Refs
    {
        TextureManager& textures;
        ShaderCompiler& graphs;
        GpuTexRef reference(const TextureRef& ref, bool isColor, const std::string& folder)
        {
            if (ref.node < 0)
                return textures.reference(ref, isColor, folder);
            TextureRef plain = ref;
            plain.path.clear();
            plain.node = -1;
            GpuTexRef r = textures.reference(plain, isColor, folder); // channel, no texture
            graphs.compile(ref, isColor, r);
            return r;
        }
    } tex{textures, graphs};
    GpuMaterial g = {};
    g.networkBump = g.networkOpacity = g.networkDisplace = 0xff;
    g.baseColor = clampColor(m.baseColor);
    g.baseWeight = clampf(m.baseWeight, 0, 1);
    g.diffuseRoughness = clampf(m.diffuseRoughness, -1, 1);
    // (facing, edge, exponent); exponent 0 = off.
    auto curve = [](float facing, float edge, float exponent) {
        return exponent > 0.0f ? make_float3(clampf(facing, 0, 1), clampf(edge, 0, 1), exponent) : make_float3(0.0f, 0.0f, 0.0f);
    };
    g.specCurve = curve(m.specularCurveFacing, m.specularCurveEdge, m.specularCurve);
    g.coatCurve = curve(m.coatCurveFacing, m.coatCurveEdge, m.coatCurve);
    g.metalness = clampf(m.metalness, 0, 1);
    g.specularColor = clampColor(m.specularColor);
    g.specularWeight = clampf(m.specularWeight, 0, 1);
    g.specularRoughness = clampf(m.specularRoughness, 0, 1);
    g.transmissionRoughness = m.transmissionRoughness < 0 ? -1.0f : clampf(m.transmissionRoughness, 0, 1);
    g.specularIor = std::max(m.specularIor, 1.0001f);
    g.specularAnisotropy = clampf(m.specularAnisotropy, 0, 1);
    g.specularRotation = m.specularRotation;
    g.thinFilmWeight = clampf(m.thinFilmWeight, 0, 1);
    g.thinFilmThickness = std::max(m.thinFilmThickness, 0.0f);
    g.thinFilmIor = std::max(m.thinFilmIor, 1.0001f);
    g.transmissionColor = clampColor(m.transmissionColor);
    g.transmissionWeight = clampf(m.transmissionWeight, 0, 1);
    g.transmissionDepth = m.thinWalled ? 0.0f : std::max(m.transmissionDepth, 0.0f);
    g.subsurfaceColor = clampColor(m.subsurfaceColor);
    g.subsurfaceWeight = clampf(m.subsurfaceWeight, 0, 1);
    g.subsurfaceRadius = clampColor(m.subsurfaceRadius) * std::max(m.subsurfaceScale, 0.0f);
    g.sheenColor = clampColor(m.sheenColor);
    g.sheenWeight = clampf(m.sheenWeight, 0, 1);
    g.sheenRoughness = clampf(m.sheenRoughness, 0.05f, 1.0f);
    g.coatColor = clampColor(m.coatColor);
    g.coatTint = clampColor(m.coatTint);
    g.diffuseUnderMetal = clampColor(m.diffuseUnderMetal);
    g.coatWeight = clampf(m.coatWeight, 0, 1);
    g.coatRoughness = clampf(m.coatRoughness, 0, 1);
    g.coatIor = std::max(m.coatIor, 1.0001f);
    g.emissionColor = clampColor(m.emissionColor);
    g.emissionWeight = std::max(m.emissionWeight, 0.0f);
    g.opacity = clampf(m.opacity, 0, 1);
    g.normalMapStrength = clampf(m.normalMapStrength, 0, 1);
    g.normalMapFlipY = m.normalMapFlipY ? 1u : 0u;
    g.bumpHeight = m.bumpHeight;
    g.thinWalled = m.thinWalled ? 1u : 0u;
    g.lobeFlags = (m.beckmann ? LobeBeckmann : 0u) | (m.coatBeckmann ? LobeCoatBeckmann : 0u) |
                  (m.skipInsideReflections ? LobeSkipInsideRefl : 0u) | (m.rsTransmission ? LobeRsTransmission : 0u) |
                  (m.rsMetalness ? LobeRsMetalness : 0u) | (m.subsurfaceSpread ? LobeSssSpread : 0u) |
                  (m.normalMapWorld ? LobeNormalWorld : 0u) | (m.rsSheen ? LobeRsSheen : 0u) |
                  (m.subsurfaceAllObjects ? LobeSssAll : 0u);
    // Ashikhmin-Shirley highlights are sampled as Beckmann (refraction stays Beckmann).
    if (m.metalFullColour)
        g.lobeFlags |= LobeMetalFullColour;
    g.aovStoreCount = 0;
    for (const AovStore& st : m.aovStores)
    {
        if (g.aovStoreCount >= kCustomAovs || st.slot >= kCustomAovs)
            break;
        const uint32_t k = g.aovStoreCount++;
        g.aovStoreSlot[k] = AovCustom0 + st.slot;
        g.aovStoreValue[k] = make_float4(st.value.x, st.value.y, st.value.z, 1.0f);
        g.aovStoreTex[k] = tex.reference(st.texture, false, folder);
    }
    if (m.shadowCatcher)
    {
        g.lobeFlags |= LobeShadowCatcher;
        const Vec3 bg = m.catcherBackground, sh = m.catcherShadow;
        g.catcherBackground = m.catcherBackgroundIsEnvironment ? make_float4(-1.0f, -1.0f, -1.0f, 0.0f)
                                                              : make_float4(std::max(bg.x, 0.0f), std::max(bg.y, 0.0f), std::max(bg.z, 0.0f),
                                                                            clampf(m.catcherBackgroundAlpha, 0, 1));
        g.catcherShadow = make_float4(std::max(sh.x, 0.0f), std::max(sh.y, 0.0f), std::max(sh.z, 0.0f), clampf(m.catcherShadowAlpha, 0, 1));
    }
    if (m.ashikhmin)
        g.lobeFlags |= LobeAshikhmin | LobeBeckmann;
    if (m.coatAshikhmin)
        g.lobeFlags |= LobeCoatAshikhmin | LobeCoatBeckmann;

    g.baseColorTex = tex.reference(m.baseColorTexture, true, folder);
    g.metalnessTex = tex.reference(m.metalnessTexture, false, folder);
    g.specularColorTex = tex.reference(m.specularColorTexture, true, folder);
    g.specularRoughnessTex = tex.reference(m.specularRoughnessTexture, false, folder);
    g.specularAnisotropyTex = tex.reference(m.specularAnisotropyTexture, false, folder);
    g.thinFilmThicknessTex = tex.reference(m.thinFilmThicknessTexture, false, folder);
    if (m.subsurfaceRadiusTexture.connected() && !(m.thinFilmWeight > 0.0f))
    {
        // The subsurface radius map rides in thin film's slot (see LobeSssRadiusTex).
        g.thinFilmThicknessTex = tex.reference(m.subsurfaceRadiusTexture, false, folder);
        g.lobeFlags |= LobeSssRadiusTex;
    }
    g.transmissionColorTex = tex.reference(m.transmissionColorTexture, true, folder);
    g.subsurfaceWeightTex = tex.reference(m.subsurfaceWeightTexture, false, folder);
    g.subsurfaceColorTex = tex.reference(m.subsurfaceColorTexture, true, folder);
    g.sheenColorTex = tex.reference(m.sheenColorTexture, true, folder);
    g.coatWeightTex = tex.reference(m.coatWeightTexture, false, folder);
    g.coatRoughnessTex = tex.reference(m.coatRoughnessTexture, false, folder);
    g.emissionColorTex = tex.reference(m.emissionColorTexture, true, folder);
    g.opacityTex = tex.reference(m.opacityTexture, false, folder);
    g.normalMapTex = tex.reference(m.normalMap, false, folder);
    g.bumpMapTex = tex.reference(m.bumpMap, false, folder);
    if (m.displacementVector)
    {
        TextureRef raw = m.displacement; // directions, not colours: never converted
        if (raw.colorSpace == ColorSpace::Auto || raw.colorSpace == ColorSpace::SRGB)
            raw.colorSpace = ColorSpace::Raw;
        g.displacementTex = tex.reference(raw, true, folder);
    }
    else
        g.displacementTex = tex.reference(m.displacement, false, folder);
    g.displacementVector = uint32_t(std::clamp(m.displacementVector, 0, 2));
    g.displacementScale = m.displacementScale;
    g.displacementOldMin = m.displacementOldMin;
    g.displacementOldMax = m.displacementOldMax;
    g.displacementNewMin = m.displacementNewMin;
    g.displacementNewMax = m.displacementNewMax;
    if (m.hair)
    {
        g.lobeFlags |= LobeHair;
        g.hairPheomelanin = clampf(m.hairPheomelanin, 0, 1);
        g.hairAlbedoMix = clampf(m.hairAlbedoMix, 0, 1);
        g.hairRoughnessA = clampf(m.hairRoughnessA, 0, 1);
        g.hairCuticle = m.hairCuticle * 3.14159265f / 180.0f;
        g.hairTint = clampColor(m.hairTint);
        auto pos = [](Vec3 c) { return make_float3(std::max(c.x, 0.0f), std::max(c.y, 0.0f), std::max(c.z, 0.0f)); };
        g.hairTintR = pos(m.hairTintR);
        g.hairTintTT = pos(m.hairTintTT);
        g.hairTintTRT = pos(m.hairTintTRT);
        g.hairDiffuse = clampf(m.hairDiffuse, 0, 1);
        g.hairDiffuseColor = clampColor(m.hairDiffuseColor);
        g.hairMelaninVar = clampf(m.hairMelaninVar, 0, 1);
        g.hairPheomelaninVar = clampf(m.hairPheomelaninVar, 0, 1);
        g.hairRoughnessVar = clampf(m.hairRoughnessVar, 0, 1);
        g.hairRoughnessAVar = clampf(m.hairRoughnessAVar, 0, 1);
        g.hairVarSeed = m.hairVarSeed;
        g.hairStrayFraction = clampf(m.hairStrayFraction, 0, 1);
        g.hairStrayColor = clampColor(m.hairStrayColor);
        g.hairGlintSize = std::max(m.hairGlintSize, 1.0f);
        g.hairGlintStrength = clampf(m.hairGlintStrength, 0, 1);
        g.specularIor = std::max(m.specularIor, 1.01f);
    }
    const GpuTexRef* refs = &g.baseColorTex;
    for (uint32_t k = 0; k < 14; ++k) // up to opacityTex (normal and bump maps are run where they're used)
        if (refs[k].program >= 0)
            g.graphInputs |= 1u << k;
    for (uint32_t k = 0; k < 16; ++k)
        if (refs[k].program >= 0)
            for (uint32_t i = 0; i < refs[k].programLength; ++i)
                if (ops[refs[k].program + i].op == OpOcclusion)
                    g.occlusionInputs |= 1u << k;
    return g;
}

// MikkTSpace tangents, one per triangle corner (the tangent space bakers use).
struct MikkContext
{
    const Mesh* mesh;
    std::vector<float4>* out;
};

const Mesh& mikkMesh(const SMikkTSpaceContext* c) { return *static_cast<MikkContext*>(c->m_pUserData)->mesh; }

std::vector<float4> computeTangentsMikk(const Mesh& mesh);

// The same tangents MikkTSpace gives, worked out directly for our meshes, which are already welded (corners that
// share position, normal and uv share a vertex index): per triangle the direction of rising u (flipped where the
// uvs are mirrored), then per vertex the angle-weighted sum over its triangles of that direction laid into the
// plane of the vertex normal; mirrored and unmirrored triangles at a vertex are summed apart (MikkTSpace's
// groups). MikkTSpace itself spends its time finding which corners belong together (seconds per million
// triangles, on one thread); here the vertex index says so. Differs from it only where two fans of triangles
// touch at a single vertex without sharing an edge (MikkTSpace keeps those apart).
// BV_MIKK=1: the library instead. BV_TANGENT_CHECK=1: both, and prints how far apart they are.
std::vector<float4> computeTangents(const Mesh& mesh)
{
    if (std::getenv("BV_MIKK"))
        return computeTangentsMikk(mesh);
    const size_t triCount = mesh.indices.size() / 3;
    const size_t vertCount = mesh.positions.size();
    std::vector<float4> tangents(mesh.indices.size(), make_float4(1, 0, 0, 1));
    struct TriTangent
    {
        float3 os;      // direction of rising u, unit length (zero: degenerate uvs)
        bool mirrored;
    };
    std::vector<TriTangent> tris(triCount);
    const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    auto inParallel = [&](size_t count, const std::function<void(size_t, size_t)>& work) {
        if (count < 50000 || threads == 1)
        {
            work(0, count);
            return;
        }
        std::vector<std::thread> pool;
        const size_t step = (count + threads - 1) / threads;
        for (size_t begin = 0; begin < count; begin += step)
            pool.emplace_back(work, begin, std::min(count, begin + step));
        for (std::thread& t : pool)
            t.join();
    };
    auto pos = [&](uint32_t v) { return make_float3(mesh.positions[v].x, mesh.positions[v].y, mesh.positions[v].z); };
    auto nrm = [&](uint32_t v) { return make_float3(mesh.normals[v].x, mesh.normals[v].y, mesh.normals[v].z); };
    inParallel(triCount, [&](size_t begin, size_t end) {
        for (size_t t = begin; t < end; ++t)
        {
            const uint32_t i0 = mesh.indices[t * 3], i1 = mesh.indices[t * 3 + 1], i2 = mesh.indices[t * 3 + 2];
            const float3 d1 = pos(i1) - pos(i0), d2 = pos(i2) - pos(i0);
            const float t21x = mesh.uvs[i1].x - mesh.uvs[i0].x, t21y = mesh.uvs[i1].y - mesh.uvs[i0].y;
            const float t31x = mesh.uvs[i2].x - mesh.uvs[i0].x, t31y = mesh.uvs[i2].y - mesh.uvs[i0].y;
            const float area = t21x * t31y - t21y * t31x;
            float3 os = d1 * t31y - d2 * t21y;
            const float len = std::sqrt(dot(os, os));
            tris[t].mirrored = !(area > 0.0f);
            tris[t].os = (area != 0.0f && len > 0.0f) ? os * ((tris[t].mirrored ? -1.0f : 1.0f) / len) : make_float3(0, 0, 0);
        }
    });
    // Per vertex: one sum for unmirrored triangles, one for mirrored ones.
    std::vector<float3> sums(vertCount * 2, make_float3(0, 0, 0));
    for (size_t t = 0; t < triCount; ++t)
    {
        const float3 os = tris[t].os;
        if (os.x == 0.0f && os.y == 0.0f && os.z == 0.0f)
            continue;
        for (int c = 0; c < 3; ++c)
        {
            const uint32_t v = mesh.indices[t * 3 + c];
            const uint32_t va = mesh.indices[t * 3 + (c + 1) % 3], vb = mesh.indices[t * 3 + (c + 2) % 3];
            const float3 n = nrm(v);
            float3 e1 = pos(va) - pos(v), e2 = pos(vb) - pos(v);
            e1 = e1 - n * dot(n, e1);
            e2 = e2 - n * dot(n, e2);
            const float l1 = std::sqrt(dot(e1, e1)), l2 = std::sqrt(dot(e2, e2));
            float3 dir = os - n * dot(n, os);
            const float ld = std::sqrt(dot(dir, dir));
            if (!(l1 > 0.0f) || !(l2 > 0.0f) || !(ld > 0.0f))
                continue;
            const float cosA = std::min(1.0f, std::max(-1.0f, dot(e1, e2) / (l1 * l2)));
            const float angle = std::acos(cosA);
            float3& sum = sums[size_t(v) * 2 + (tris[t].mirrored ? 1 : 0)];
            sum = sum + dir * (angle / ld);
        }
    }
    inParallel(triCount, [&](size_t begin, size_t end) {
        for (size_t t = begin; t < end; ++t)
            for (int c = 0; c < 3; ++c)
            {
                const uint32_t v = mesh.indices[t * 3 + c];
                const float3 sum = sums[size_t(v) * 2 + (tris[t].mirrored ? 1 : 0)];
                const float len = std::sqrt(dot(sum, sum));
                const float sign = tris[t].mirrored ? -1.0f : 1.0f;
                tangents[t * 3 + c] = len > 0.0f ? make_float4(sum.x / len, sum.y / len, sum.z / len, sign)
                                                 : make_float4(1, 0, 0, sign);
            }
    });
    if (std::getenv("BV_TANGENT_CHECK"))
    {
        const std::vector<float4> ref = computeTangentsMikk(mesh);
        size_t off1 = 0, off5 = 0, off30 = 0, signs = 0;
        double worst = 1.0;
        for (size_t i = 0; i < ref.size(); ++i)
        {
            const double d = double(ref[i].x) * tangents[i].x + double(ref[i].y) * tangents[i].y + double(ref[i].z) * tangents[i].z;
            off1 += d < 0.99985 ? 1 : 0;  // more than 1 degree apart
            off5 += d < 0.9962 ? 1 : 0;   // 5 degrees
            off30 += d < 0.866 ? 1 : 0;   // 30 degrees
            signs += ref[i].w != tangents[i].w ? 1 : 0;
            worst = std::min(worst, d);
        }
        std::printf("BV_TANGENT_CHECK %zu corners: over 1 deg %.3f%%, over 5 deg %.3f%%, over 30 deg %.4f%%, sign differs %.4f%%, worst dot %.3f\n",
                    ref.size(), 100.0 * off1 / std::max<size_t>(ref.size(), 1), 100.0 * off5 / std::max<size_t>(ref.size(), 1),
                    100.0 * off30 / std::max<size_t>(ref.size(), 1), 100.0 * signs / std::max<size_t>(ref.size(), 1), worst);
        std::fflush(stdout);
    }
    return tangents;
}

std::vector<float4> computeTangentsMikk(const Mesh& mesh)
{
    std::vector<float4> tangents(mesh.indices.size(), make_float4(1, 0, 0, 1));
    MikkContext ctx{&mesh, &tangents};
    SMikkTSpaceInterface iface = {};
    iface.m_getNumFaces = [](const SMikkTSpaceContext* c) { return int(mikkMesh(c).indices.size() / 3); };
    iface.m_getNumVerticesOfFace = [](const SMikkTSpaceContext*, const int) { return 3; };
    iface.m_getPosition = [](const SMikkTSpaceContext* c, float out[], const int face, const int vert) {
        const Mesh& m = mikkMesh(c);
        const Vec3& p = m.positions[m.indices[face * 3 + vert]];
        out[0] = p.x;
        out[1] = p.y;
        out[2] = p.z;
    };
    iface.m_getNormal = [](const SMikkTSpaceContext* c, float out[], const int face, const int vert) {
        const Mesh& m = mikkMesh(c);
        const Vec3& n = m.normals[m.indices[face * 3 + vert]];
        out[0] = n.x;
        out[1] = n.y;
        out[2] = n.z;
    };
    iface.m_getTexCoord = [](const SMikkTSpaceContext* c, float out[], const int face, const int vert) {
        const Mesh& m = mikkMesh(c);
        const Vec2& t = m.uvs[m.indices[face * 3 + vert]];
        out[0] = t.x;
        out[1] = t.y;
    };
    iface.m_setTSpaceBasic = [](const SMikkTSpaceContext* c, const float t[], const float sign, const int face,
                                const int vert) {
        (*static_cast<MikkContext*>(c->m_pUserData)->out)[face * 3 + vert] = make_float4(t[0], t[1], t[2], sign);
    };
    SMikkTSpaceContext context = {};
    context.m_pInterface = &iface;
    context.m_pUserData = &ctx;
    genTangSpaceDefault(&context);
    return tangents;
}

float3 column(const Transform& t, int c) { return make_float3(t[c], t[4 + c], t[8 + c]); }

GpuLight toGpuLight(const Light& l)
{
    GpuLight g = {};
    g.texture = -1;
    g.visible = l.visibleToCamera ? 1u : 0u;
    g.cameraScale = l.cameraScale;
    g.backPlate = -1;
    g.backPlateScale = l.backPlateScale;
    g.backPlateSaturation = l.backPlateSaturation;
    g.backPlateHue = l.backPlateHue;
    g.scaleDiffuse = std::max(l.diffuseScale, 0.0f);
    g.scaleReflection = std::max(l.reflectionScale, 0.0f);
    g.scaleTransmission = std::max(l.transmissionScale, 0.0f);
    g.scaled = (g.scaleDiffuse != 1.0f || g.scaleReflection != 1.0f || g.scaleTransmission != 1.0f) ? 1u : 0u;
    g.shadows = l.castShadows ? 1u : 0u;
    g.twoSided = l.twoSided && (l.type == LightType::Rect || l.type == LightType::Disk) ? 1u : 0u;
    if (l.castShadows && l.causticPhotons > 0 && l.causticShadowOverride)
        g.shadows |= 2u; // (photon caustics' shadow override; cleared in lightBufferNoPhotons)
    g.photonCount = l.causticPhotons;
    g.decay = 0;
    g.falloffStart = g.falloffStop = 0.0f;
    const float3 scale = clampColor(l.color) * (std::max(l.intensity, 0.0f) * std::exp2(l.exposure));
    g.position = column(l.transform, 3);
    g.axisU = column(l.transform, 0);
    g.axisV = column(l.transform, 1);
    const float3 z = column(l.transform, 2);
    g.direction = length(z) > 0 ? normalize(z) * -1.0f : make_float3(0, 0, -1); // lights shine down -Z
    g.cosOuter = -2.0f; // no cone
    g.cosInner = -2.0f;
    const float deg = kPi / 180.0f;
    switch (l.type)
    {
    case LightType::Spot:
        g.cosInner = std::cos(clampf(l.coneAngle, 0.1f, 179.0f) * 0.5f * deg);
        g.cosOuter = std::cos(clampf(l.coneAngle * 0.5f + std::max(l.penumbraAngle, 0.0f), 0.1f, 179.0f) * deg);
        [[fallthrough]];
    case LightType::Point:
        g.type = LightPoint;
        g.radius = std::max(l.radius, 0.0f);
        g.decay = uint32_t(std::clamp(l.decay, 0, 2));
        g.falloffStart = l.falloffStart;
        g.falloffStop = l.falloffStop;
        if (g.decay != 0)
            g.radius = 0.0f; // (the other decays are worked out for a point: no ball)
        // Normalized ball: radiance such that from afar it gives the same light as a point.
        g.radiance = (g.radius > 0 && l.normalize) ? scale * (1.0f / (kPi * g.radius * g.radius)) : scale;
        break;
    case LightType::Rect:
    case LightType::Disk:
    {
        g.type = l.type == LightType::Rect ? LightRect : LightDisk;
        const float parallelogram = length(cross(g.axisU, g.axisV));
        g.area = l.type == LightType::Rect ? 4.0f * parallelogram : kPi * parallelogram;
        g.radiance = (l.normalize && g.area > 0) ? scale * (1.0f / g.area) : scale;
        break;
    }
    case LightType::Cylinder:
    {
        g.type = LightCylinder;
        g.axisW = z;
        // Normalize, as measured in Redshift: by 2 pi x (radius along Z) x length.
        g.area = 2.0f * kPi * length(z) * 2.0f * length(g.axisU);
        g.radiance = (l.normalize && g.area > 0) ? scale * (1.0f / g.area) : scale;
        break;
    }
    case LightType::Mesh:
        g.type = LightMesh;
        g.radiance = scale; // (divided by the area in uploadLights when normalized)
        break;
    case LightType::Directional:
        g.type = LightDirectional;
        g.radiance = scale; // irradiance
        g.cosAngle = std::cos(clampf(l.angularDiameter, 0.0f, 30.0f) * 0.5f * deg);
        break;
    case LightType::Dome:
        g.type = LightDome;
        g.radiance = scale;
        g.rotation = l.rotation / 360.0f;
        break;
    }
    return g;
}

// A mesh light's surface in world space: per triangle a corner and two edges, the running share
// of the area (triangles + 1 entries), the whole area, and the materials of its meshes.
struct MeshLightSurface
{
    std::vector<float3> tris;
    std::vector<float> cdf;
    float area = 0.0f;
    std::vector<uint32_t> materials;
};

MeshLightSurface meshLightSurface(const Scene& scene, const Light& l)
{
    MeshLightSurface out;
    std::vector<double> running{0.0};
    for (uint32_t index : l.meshInstances)
    {
        if (index >= scene.instances.size() || scene.instances[index].geometry >= scene.meshes.size())
            continue;
        const Instance& inst = scene.instances[index];
        const Mesh& mesh = scene.meshes[inst.geometry];
        const Transform& t = inst.transform;
        out.materials.push_back(mesh.materialId);
        // A mirrored object (negative scale) has its faces wound the other way round.
        const float det = t[0] * (t[5] * t[10] - t[6] * t[9]) - t[1] * (t[4] * t[10] - t[6] * t[8]) +
                          t[2] * (t[4] * t[9] - t[5] * t[8]);
        const auto world = [&](uint32_t v) {
            const Vec3& p = mesh.positions[v];
            return make_float3(t[0] * p.x + t[1] * p.y + t[2] * p.z + t[3], t[4] * p.x + t[5] * p.y + t[6] * p.z + t[7],
                               t[8] * p.x + t[9] * p.y + t[10] * p.z + t[11]);
        };
        for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3)
        {
            if (mesh.indices[i] >= mesh.positions.size() || mesh.indices[i + 1] >= mesh.positions.size() ||
                mesh.indices[i + 2] >= mesh.positions.size())
                continue;
            const float3 a = world(mesh.indices[i]);
            const float3 b = world(mesh.indices[det < 0 ? i + 2 : i + 1]), c = world(mesh.indices[det < 0 ? i + 1 : i + 2]);
            const float area = 0.5f * length(cross(b - a, c - a));
            if (!(area > 0.0f) || !std::isfinite(area))
                continue;
            out.tris.push_back(a);
            out.tris.push_back(b - a);
            out.tris.push_back(c - a);
            running.push_back(running.back() + double(area));
        }
    }
    out.area = float(running.back());
    for (double r : running)
        out.cdf.push_back(out.area > 0.0f ? float(r / running.back()) : 0.0f);
    if (!out.cdf.empty())
        out.cdf.back() = 1.0f;
    return out;
}

// The brightness a light's settings ask for (colour x intensity x 2^exposure), as toGpuLight's.
float3 lightScale(const Light& l) { return clampColor(l.color) * (std::max(l.intensity, 0.0f) * std::exp2(l.exposure)); }

std::vector<char> readFile(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("Can't find the GPU programs: " + path);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

} // namespace

static int aovRatioChannel(uint32_t id) // -1: divide by the pixel's samples; else by that channel of the sum
{
    return id == AovReflStrength || id == AovRefrDepth ? 1 : id == AovRefrVector ? 2 : -1;
}

const std::vector<AovInfo>& aovList()
{
    // Names follow Redshift's AOVs. EXR layers use Redshift's file names, so comp setups match.
    static const std::vector<AovInfo> list = {
        {AovDiffuseLighting, "diffuse_lighting", "Diffuse Lighting", "DiffuseLighting", 3, true},
        {AovGI, "gi", "Global Illumination", "GI", 3, true},
        {AovSpecularLighting, "specular_lighting", "Specular Lighting", "SpecularLighting", 3, true},
        {AovReflections, "reflections", "Reflections", "Reflections", 3, true},
        {AovRefractions, "refractions", "Refractions", "Refractions", 3, true},
        {AovSSS, "sss", "Sub Surface Scatter", "SSS", 3, true},
        {AovEmission, "emission", "Emission", "Emission", 3, true},
        {AovBackground, "background", "Background", "Background", 3, true},
        {AovVolume, "volume", "Volume Lighting", "VolumeLighting", 3, true},
        {AovDiffuseFilter, "diffuse_filter", "Diffuse Filter", "DiffuseFilter", 3, false},
        {AovDepth, "depth", "Depth", "Z", 1, false},
        {AovNormals, "normals", "Normals", "N", 3, false},
        {AovNormalsSmooth, "normals_smooth", "Normals (No Bump)", "NNoBump", 3, false},
        {AovPosition, "position", "World Position", "P", 3, false},
        {AovAO, "ao", "Ambient Occlusion", "AO", 3, false},
        {AovMotion, "motion_vectors", "Motion Vectors", "MotionVectors", 3, false},
        {AovUV, "uv", "UV", "UV", 3, false},
        {AovObjectId, "object_id", "Object ID", "ObjectID", 1, false},
        {AovReflStrength, "refl_strength", "Reflection Strength", "ReflStrength", 1, false},
        {AovRefrDepth, "refr_depth", "Refraction Depth", "RefrDepth", 1, false},
        {AovRefrVector, "refr_vector", "Refraction Vector", "RefrVector", 3, false},
        {AovSssScatter, "sss_scatter", "SSS Scatter", "SSSScatter", 3, false},
        // Custom passes (Store ... To AOV): files use the scene's names for them (AovImage::name).
        {AovCustom0 + 0, "custom0", "Custom 1", "Custom1", 3, false},
        {AovCustom0 + 1, "custom1", "Custom 2", "Custom2", 3, false},
        {AovCustom0 + 2, "custom2", "Custom 3", "Custom3", 3, false},
        {AovCustom0 + 3, "custom3", "Custom 4", "Custom4", 3, false},
        {AovCustom0 + 4, "custom4", "Custom 5", "Custom5", 3, false},
        {AovCustom0 + 5, "custom5", "Custom 6", "Custom6", 3, false},
        {AovCustom0 + 6, "custom6", "Custom 7", "Custom7", 3, false},
        {AovCustom0 + 7, "custom7", "Custom 8", "Custom8", 3, false},
    };
    return list;
}

static_assert(kMaxCustomAovs == kCustomAovs, "custom AOV counts must match");
uint32_t customAovId(uint32_t i)
{
    return AovCustom0 + i;
}

const AovInfo* findAov(const std::string& key)
{
    for (const AovInfo& a : aovList())
        if (key == a.key)
            return &a;
    return nullptr;
}

const std::vector<CryptoInfo>& cryptoList()
{
    static const std::vector<CryptoInfo> list = {
        {CryptoObject, "crypto_object", "Cryptomatte Object", "CryptoObject"},
        {CryptoMaterial, "crypto_material", "Cryptomatte Material", "CryptoMaterial"},
        {CryptoAsset, "crypto_asset", "Cryptomatte Asset", "CryptoAsset"},
    };
    return list;
}

const CryptoInfo* findCrypto(const std::string& key)
{
    for (const CryptoInfo& c : cryptoList())
        if (key == c.key)
            return &c;
    return nullptr;
}

namespace
{

// MurmurHash3 (x86, 32-bit, seed 0), the hash the Cryptomatte spec uses. Austin Appleby's
// public-domain algorithm.
uint32_t murmur3(const std::string& s)
{
    auto rotl = [](uint32_t x, int r) { return (x << r) | (x >> (32 - r)); };
    const uint8_t* data = reinterpret_cast<const uint8_t*>(s.data());
    const size_t len = s.size();
    const uint32_t c1 = 0xcc9e2d51u, c2 = 0x1b873593u;
    uint32_t h = 0;
    const size_t blocks = len / 4;
    for (size_t i = 0; i < blocks; ++i)
    {
        uint32_t k;
        std::memcpy(&k, data + i * 4, 4);
        k *= c1;
        k = rotl(k, 15);
        k *= c2;
        h ^= k;
        h = rotl(h, 13);
        h = h * 5 + 0xe6546b64u;
    }
    const uint8_t* tail = data + blocks * 4;
    uint32_t k1 = 0;
    switch (len & 3)
    {
    case 3:
        k1 ^= uint32_t(tail[2]) << 16;
        [[fallthrough]];
    case 2:
        k1 ^= uint32_t(tail[1]) << 8;
        [[fallthrough]];
    case 1:
        k1 ^= tail[0];
        k1 *= c1;
        k1 = rotl(k1, 15);
        k1 *= c2;
        h ^= k1;
    }
    h ^= uint32_t(len);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

// A name's Cryptomatte ID: the hash as float bits, nudged off denormals, inf and NaN (spec).
uint32_t cryptoBits(const std::string& name)
{
    uint32_t h = murmur3(name);
    const uint32_t exponent = (h >> 23) & 255u;
    if (exponent == 0u || exponent == 255u)
        h ^= 1u << 23;
    return h;
}

float bitsToFloat(uint32_t b)
{
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

std::string hex8(uint32_t v)
{
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%08x", v);
    return buf;
}

std::string jsonEscape(const std::string& s)
{
    std::string out;
    for (char c : s)
    {
        if (c == '"' || c == '\\')
            out += '\\';
        out += c;
    }
    return out;
}

// Preview colour for an ID (stable, bright enough to tell neighbours apart).
void cryptoColour(uint32_t bits, float rgb[3])
{
    const uint32_t h = murmur3(hex8(bits));
    rgb[0] = 0.15f + 0.85f * float((h >> 16) & 255u) / 255.0f;
    rgb[1] = 0.15f + 0.85f * float((h >> 8) & 255u) / 255.0f;
    rgb[2] = 0.15f + 0.85f * float(h & 255u) / 255.0f;
}

} // namespace

uint32_t objectCryptoId(const std::string& name)
{
    return cryptoBits(name);
}

std::vector<std::pair<std::string, std::string>> CryptoImage::attributes() const
{
    const std::string prefix = "cryptomatte/" + hex8(murmur3(info->layer)).substr(0, 7) + "/";
    return {{prefix + "name", info->layer},
            {prefix + "hash", "MurmurHash3_32"},
            {prefix + "conversion", "uint32_to_float32"},
            {prefix + "manifest", manifest}};
}

std::vector<ExrLayer> CryptoImage::exrLayers(std::vector<std::vector<float>>& storage) const
{
    std::vector<ExrLayer> layers{{info->layer, 3, preview.data()}};
    const size_t pixels = preview.size() / 3;
    for (uint32_t l = 0; l < depth / 2; ++l)
    {
        std::vector<float> rgba(pixels * 4);
        for (size_t i = 0; i < pixels; ++i)
            for (int c = 0; c < 4; ++c)
                rgba[i * 4 + c] = ranks[i * depth * 2 + l * 4 + c];
        storage.push_back(std::move(rgba));
        char name[64];
        std::snprintf(name, sizeof(name), "%s%02u", info->layer, l);
        layers.push_back({name, 4, storage.back().data(), true});
    }
    return layers;
}

const AovInfo* findAovById(uint32_t id)
{
    for (const AovInfo& a : aovList())
        if (a.id == id)
            return &a;
    return nullptr;
}

struct Renderer::Impl
{
    // Tangents kept between scene uploads (they took 10 s of every render of a 11M-triangle scene): by a hash
    // of the mesh's points, normals, uvs and triangles; an entry no upload used is dropped. BV_NO_TANGENT_CACHE=1 off.
    struct KeptTangents
    {
        std::shared_ptr<const std::vector<float4>> data;
        bool used = false;
    };
    std::unordered_map<uint64_t, KeptTangents> tangentCache;
    int device = 0;
    cudaStream_t stream = nullptr;
    OptixDeviceContext context = nullptr;
    OptixModule module = nullptr, mnodeModule = nullptr;
    OptixProgramGroup mnodeGroup = nullptr;
    // SBT slots 0 and 1 are the graph and VM. Identical programs share a
    // callable, but each reads its own live numbers and pictures.
    std::vector<std::string> specialKeys;
    std::vector<OptixModule> specialModules;
    std::vector<OptixProgramGroup> specialGroups;
    void selectCallable(MNodeInstance& network) const
    {
        const auto it = std::find(specialKeys.begin(), specialKeys.end(), network.instructions());
        network.setCallable(it == specialKeys.end() ? 1u : 2u + unsigned(it - specialKeys.begin()));
    }
    std::vector<std::unique_ptr<MNodeInstance>> networks;
    OptixModule sphereModule = nullptr;
    OptixModule curveModule = nullptr; // built-in round Catmull-Rom curves (hair)
    OptixProgramGroup hitCurvesGroup = nullptr, hitCurvesGraphsGroup = nullptr;
    OptixProgramGroup raygenGroup = nullptr;
    OptixProgramGroup resolveGroup = nullptr; // averages the sums for the denoiser
    OptixProgramGroup aovRaygenGroup = nullptr; // the path tracer with AOVs
    OptixProgramGroup graphGroup = nullptr;     // shader-node graphs (direct callable)
    OptixProgramGroup hitTrianglesGraphsGroup = nullptr; // closest hits that also run node graphs
    OptixProgramGroup hitSpheresGraphsGroup = nullptr;
    // Closest hits that run node graphs and write custom passes (Store ... To AOV): only materials with stores use
    // them (the store code in the plain graph programs cost every node-graph render 4-6%, measured).
    OptixProgramGroup hitTrianglesStoresGroup = nullptr, hitSpheresStoresGroup = nullptr, hitCurvesStoresGroup = nullptr;
    std::vector<bool> materialStores; // per material: writes custom passes

    // The closest-hit program for a geometry of this kind with this material.
    OptixProgramGroup hitGroupFor(GeomType type, uint32_t materialId) const
    {
        const bool g = materialId < materialGraphs.size() && materialGraphs[materialId];
        const bool st = materialId < materialStores.size() && materialStores[materialId];
        if (type == GeomType::Spheres)
            return st ? hitSpheresStoresGroup : g ? hitSpheresGraphsGroup : hitSpheresGroup;
        if (type == GeomType::Curves)
            return st ? hitCurvesStoresGroup : g ? hitCurvesGraphsGroup : hitCurvesGroup;
        return st ? hitTrianglesStoresGroup : g ? hitTrianglesGraphsGroup : hitTrianglesGroup;
    }
    OptixProgramGroup displaceGroup = nullptr; // displacement (run when the scene is built)
    OptixProgramGroup beckGroup = nullptr, aovBeckGroup = nullptr; // path tracers with Beckmann highlights
    DeviceBuffer beckRecord, aovBeckRecord;
    // AOV path tracers that also make the Post FX ray guides (reflection distance, refraction depth / vector).
    OptixProgramGroup guidesGroup = nullptr, guidesBeckGroup = nullptr;
    DeviceBuffer guidesRecord, guidesBeckRecord;
    // Path tracers that keep track of nested glass (used when solid see-through objects overlap).
    OptixProgramGroup nestedGroup = nullptr, aovNestedGroup = nullptr;
    DeviceBuffer nestedRecord, aovNestedRecord;
    bool anyNested = false, nestedStack = false;
    OptixStackSizes stackSizesNested = {}, stackSizesNestedGraphs = {};
    bool anyBeckmann = false; // some material uses Beckmann (then the Beck path tracers run)
    // Some material is hair: the hair path tracers run (with Beckmann and nested glass in them too).
    bool anyHair = false;
    // Volumes (OpenVDB grids) on the GPU; any -> the full (hair) path tracers run, which hold the volume code.
    VolumeUploader volumes;
    // Some material needs shading only the full programs have (rough diffuse, Ashikhmin-Shirley...).
    bool anyFullShading = false;
    std::vector<std::string> customAovNames; // the scene's custom passes (AovCustom0 + i)
    bool fullPrograms() const { return anyHair || anyFullShading || photonMap || volumes.count() > 0 || clipActive; }
    OptixProgramGroup hairGroup = nullptr, aovHairGroup = nullptr;
    DeviceBuffer hairRecord, aovHairRecord;
    // Photon caustics: per uploaded light, its photons per frame and their intensity; the world sphere around
    // the caustic casters (w = 0: none); the photon pass program and the map of the last render.
    std::vector<uint32_t> lightPhotons;
    std::vector<float> lightPhotonIntensity;
    float4 casterSphere = {0, 0, 0, 0};
    OptixProgramGroup photonGroup = nullptr, photonIrradianceGroup = nullptr;
    DeviceBuffer photonRecord, photonIrradianceRecord, photonBuffer, photonCountBuffer, photonSorted, photonIrradiance;
    DeviceBuffer photonCellBuffer[kPhotonLevels], photonIndexBuffer[kPhotonLevels];
    bool photonMap = false;
    uint32_t photonsStored = 0;
    bool buildPhotonMap(LaunchParams& lp, const RenderSettings& settings);
    DeviceBuffer displaceRecord, instanceFlags, instanceMatteAlpha;
    // Render-time Clip Geo (LaunchParams::clipInfo / clipTable / clipTrees); receivers run any-hit programs.
    DeviceBuffer clipInfo, clipTable, clipTrees, clipReceiverTrees;
    std::vector<uint8_t> clipReceiverInst;
    bool clipActive = false;
    OptixStackSizes stackSizes = {}, stackSizesGraphs = {};
    bool graphStack = false;

    // Stack for the plain programs, or for node graphs too (tracing a second level when nodes
    // trace rays: ambient occlusion, curvature).
    void setStackSize(bool graphs, bool tracing = false)
    {
        unsigned int dcFromTraversal = 0, dcFromState = 0, continuation = 0;
        // (The nested-glass programs need more; counted only when the scene uses them.)
        // (The hair programs hold the nested-glass code too.)
        const bool big = anyNested || fullPrograms(); // (a photon map runs the hair programs)
        const OptixStackSizes* sizes = graphs ? (big ? &stackSizesNestedGraphs : &stackSizesGraphs)
                                              : (big ? &stackSizesNested : &stackSizes);
        BV_OPTIX(optixUtilComputeStackSizes(sizes, tracing ? 2 : 1, 0, graphs ? 1 : 0, &dcFromTraversal, &dcFromState,
                                            &continuation));
        nestedStack = big;
        // instance -> geometry, or instance -> motion transform -> geometry with motion blur
        BV_OPTIX(optixPipelineSetStackSize(pipeline, dcFromTraversal, dcFromState, continuation, pipelineMotion ? 3 : 2));
        graphStack = graphs;
        traceStack = tracing;
    }
    bool traceStack = false;
    bool graphsTrace = false; // some node graph in the scene traces rays
    // Motion blur needs the GPU programs built for it (which slows every render a little): the
    // pipeline is rebuilt with it only for scenes that use it.
    bool pipelineMotion = false;
    std::string programDir;
    DeviceBuffer motionTransforms; // OptixMatrixMotionTransform per moving instance
    bool motionBlur = false;
    float motionKeySpan = 1.0f;
    OptixProgramGroup missRadianceGroup = nullptr;
    OptixProgramGroup missShadowGroup = nullptr;
    OptixProgramGroup hitTrianglesGroup = nullptr;
    OptixProgramGroup hitSpheresGroup = nullptr;
    OptixPipeline pipeline = nullptr;

    DeviceBuffer raygenRecord, resolveRecord, aovRaygenRecord, missRecords, hitRecords, callableRecords;
    uint32_t hitRecordCount = 0;

    // Scene on the GPU.
    std::vector<DeviceBuffer> geometryData; // vertex, normal, index and sphere arrays
    std::vector<DeviceBuffer> gasBuffers;
    DeviceBuffer iasBuffer, instanceBuffer, materialBuffer;
    std::vector<OptixInstance> instancesHost; // as uploaded (updateTransforms changes their matrices)
    // Per material: nothing gets through it (no cut-out, no glass). Instances of such materials are flagged so
    // OptiX never runs the shadow any-hit program on them: a shadow ray ends at the first one it meets.
    std::vector<bool> materialSolid;
    // The scene has cut-out (opacity) materials that camera / bounce rays can pass inside the traversal
    // (LaunchParams::cutoutAnyHit). Only with BV_CUTOUT_ANYHIT=1 (else the path loop passes them one by one).
    bool cutoutAnyHit = false;
    // Sets each instance's any-hit flag from its material; true if any changed (the top level needs a rebuild).
    bool applySolidFlags(std::vector<OptixInstance>& instances) const
    {
        bool changed = false;
        if (std::getenv("BV_NO_SOLID_FLAGS"))
            return false;
        for (OptixInstance& inst : instances)
        {
            if (inst.sbtOffset >= hostHitRecords.size())
                continue;
            const uint32_t mat = hostHitRecords[inst.sbtOffset].data.materialId;
            // (Clip Geo receivers: their any-hit program leaves out what the cutters cut away.)
            const bool clipped = inst.instanceId < clipReceiverInst.size() && clipReceiverInst[inst.instanceId];
            const unsigned int flags = mat < materialSolid.size() && materialSolid[mat] && !clipped
                                           ? OPTIX_INSTANCE_FLAG_DISABLE_ANYHIT
                                           : OPTIX_INSTANCE_FLAG_NONE;
            changed = changed || inst.flags != flags;
            inst.flags = flags;
        }
        return changed;
    }
    bool movingInstances = false;             // some instance has a motion transform (real motion blur)
    DeviceBuffer ggxAlbedoTable, sheenAlbedoTable, anisoAlbedoTable, glassAlbedoTable;
    DeviceBuffer lightBuffer, domeRowCdf, domeColCdf;
    // The lights with the photon shadow override switched off: used when a render has no photon map (the
    // override only holds with photons to bring the light through).
    DeviceBuffer lightBufferNoPhotons;
    bool anyPhotonShadows = false;
    DeviceBuffer lightTris, lightTriCdf, instanceLight; // mesh lights (see LaunchParams)
    bool meshLights = false;
    uint32_t lightCount = 0;
    int32_t domeLight = -1;
    uint32_t domeWidth = 0, domeHeight = 0;
    float domeMeanLum = 1.0f; // the dome image's average brightness
    bool lightPick = false;   // lights are chosen by expected brightness (see lightPickWeight in lights.h)
    float domeIntegral = 0;
    TextureManager textures;
    std::vector<std::string> warnings;
    DeviceBuffer beauty, albedo, normal; // accumulation of the render in progress
    DeviceBuffer aovBuffer;              // AOV sums, one width*height block per AOV that's on
    uint32_t aovMask = 0;
    int32_t aovSlot[AovCount] = {};
    // Cryptomatte: per-pixel (id, count) cells, IDs per material/instance, and ID -> name.
    DeviceBuffer cryptoBuffer, materialCrypto, instanceCrypto;
    uint32_t cryptoMask = 0;
    int32_t cryptoSlot[CryptoTypeCount] = {};
    std::array<std::unordered_map<uint32_t, std::string>, CryptoTypeCount> cryptoNames;
    std::vector<std::string> instanceNames; // object name per instance (object ID - 1): Post FX groups, picking

    // Ranked (id bits, coverage) per pixel for one type, best first, up to kCryptoSlots.
    void cryptoRanks(uint32_t type, std::vector<std::array<std::pair<uint32_t, float>, kCryptoSlots>>& out,
                     std::vector<uint32_t>& counts) const;
    uint32_t width = 0, height = 0;
    OptixTraversableHandle sceneHandle = 0;
    Camera camera;
    double sceneBuildSeconds = 0;
    // GPU memory the last scene upload took (free memory when it began, at its lowest, at its end).
    size_t memFreeStart = 0, memFreeLowest = 0, memFreeEnd = 0;
    // Free memory just after the CUDA context was made: what BrianVision holds on the GPU is measured from it
    // (other programs starting or ending meanwhile count too).
    size_t memFreeAtCreate = 0;
    void noteMemory()
    {
        size_t freeBytes = 0, total = 0;
        if (cudaMemGetInfo(&freeBytes, &total) == cudaSuccess && freeBytes < memFreeLowest)
            memFreeLowest = freeBytes;
    }
    uint32_t materialCount = 0;
    // Shader-node graphs, attribute names they read, per-instance user data and motion.
    DeviceBuffer shaderOps, shaderTable, instanceAttributes, instanceMotion;
    std::vector<std::string> attributeNames;
    std::vector<bool> materialGraphs; // per material: has node graphs (closest hit runs them)
    std::vector<int> materialVectorDisplacement; // per material: Material::displacementVector
    bool renderInAcescg = false;      // colour management (Scene::renderInAcescg)
    RenderSettings::DenoiseEngine denoiseEngine = RenderSettings::DenoiseEngine::Optix;
    int oidnQuality = 2;
    NlmSettings nlm;
    std::string denoiserUsed; // what the last denoisedImage() ran on
    // Post FX on the GPU: own stream; bufferMutex keeps render() from reallocating the passes
    // while Post FX reads them.
    std::unique_ptr<PostFxGpu> post;
    cudaStream_t postStream = nullptr;
    DeviceBuffer postIn, postOut;
    DeviceBuffer objectIds; // per pixel: the object the first sample hit (always written)
    DeviceBuffer objectCover; // per pixel: the two objects seen most, with sample counts (AOV renders)
    std::mutex bufferMutex;
    std::vector<uint32_t> activeBoxes; // bucket rendering: the buckets being worked on (x0 y0 x1 y1 each)
    std::vector<SbtRecord<HitGroupData>> hostHitRecords; // CPU copy (to switch closest-hit programs)
    bool cameraMotion = false;
    Camera cameraStart, cameraEnd;
    std::string domeCdfKey; // file the dome distribution was built from (reused when unchanged)

    // The last render's launch settings (for the resolve pass) and the denoiser.
    LaunchParams lastParams = {};
    bool haveParams = false;
    OptixDenoiser denoiser = nullptr;
    uint32_t denoiserWidth = 0, denoiserHeight = 0;
    DeviceBuffer denoiserState, denoiserScratch;
    DeviceBuffer resolvedBeauty, resolvedAlbedo, resolvedNormal, denoised;

    void buildDomeDistribution(const ImageRGBA& img);
    void uploadMaterials(const Scene& scene);
    void uploadPerElement(const std::vector<AttributeSet>& sets, const std::vector<Vec3>& motion, size_t count,
                          HitGroupData& data);
    void uploadInstanceData(const Scene& scene);
    Mesh displaceMesh(const Mesh& mesh);
    void uploadLights(const Scene& scene);
    void setCameraParams(LaunchParams& lp, uint32_t w, uint32_t h) const;
    void cameraParams(const Camera& c, GpuCamera& out, uint32_t w, uint32_t h) const;
    enum class Raygen
    {
        Render,
        RenderAov,
        Resolve,
        Displace,
        RenderBeck,
        RenderAovBeck,
        RenderGuides,
        RenderGuidesBeck,
        RenderNested,
        RenderAovNested,
        RenderHair,
        RenderAovHair,
        Photons,
        PhotonIrradiance
    };
    OptixShaderBindingTable sbt(Raygen raygen) const;

    void createPipeline(const std::string& programDir, bool motion = false);
    void destroyPipeline();
    OptixTraversableHandle buildAccel(const OptixBuildInput& input, DeviceBuffer& out, bool compact,
                                      bool motionKeys = false, unsigned extraFlags = 0);
};

// Nested glass: which solid see-through objects' bounds overlap another's (liquid in a glass, ice in water;
// `marks` per instance). Only when some do, the path tracers that keep track of it run, and only at those
// objects (BV_NO_NESTED=1: never).
// World-space box of one instance's geometry (meshes, sphere sets, curve sets); false if it has none.
static bool instanceBounds(const Scene& scene, const Instance& inst, float lo[3], float hi[3])
{
    float olo[3] = {1e30f, 1e30f, 1e30f}, ohi[3] = {-1e30f, -1e30f, -1e30f};
    auto grow = [&](float x, float y, float z, float r) {
        const float q[3] = {x, y, z};
        for (int a = 0; a < 3; ++a)
        {
            olo[a] = std::min(olo[a], q[a] - r);
            ohi[a] = std::max(ohi[a], q[a] + r);
        }
    };
    const size_t g = inst.geometry, nm = scene.meshes.size(), ns = scene.sphereSets.size();
    if (g < nm)
        for (const Vec3& q : scene.meshes[g].positions)
            grow(q.x, q.y, q.z, 0.0f);
    else if (g < nm + ns)
        for (const auto& s : scene.sphereSets[g - nm].spheres)
            grow(s[0], s[1], s[2], s[3]);
    else if (g < nm + ns + scene.curveSets.size())
        for (const auto& q : scene.curveSets[g - nm - ns].points)
            grow(q[0], q[1], q[2], q[3]);
    if (olo[0] > ohi[0])
        return false;
    const Transform& t = inst.transform;
    for (int a = 0; a < 3; ++a)
    {
        lo[a] = 1e30f;
        hi[a] = -1e30f;
    }
    for (int c = 0; c < 8; ++c)
    {
        const float x = (c & 1) ? ohi[0] : olo[0], y = (c & 2) ? ohi[1] : olo[1], z = (c & 4) ? ohi[2] : olo[2];
        for (int a = 0; a < 3; ++a)
        {
            const float w = t[a * 4] * x + t[a * 4 + 1] * y + t[a * 4 + 2] * z + t[a * 4 + 3];
            lo[a] = std::min(lo[a], w);
            hi[a] = std::max(hi[a], w);
        }
    }
    return true;
}

// A sphere around every caustic caster (photons are fired at it); w = 0: no casters.
static float4 causticCasterSphere(const Scene& scene)
{
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    bool any = false;
    for (const Instance& in : scene.instances)
    {
        float a[3], b[3];
        if (!in.causticCaster || !instanceBounds(scene, in, a, b))
            continue;
        any = true;
        for (int k = 0; k < 3; ++k)
        {
            lo[k] = std::min(lo[k], a[k]);
            hi[k] = std::max(hi[k], b[k]);
        }
    }
    if (!any)
        return make_float4(0, 0, 0, 0);
    const float cx = 0.5f * (lo[0] + hi[0]), cy = 0.5f * (lo[1] + hi[1]), cz = 0.5f * (lo[2] + hi[2]);
    const float dx = hi[0] - cx, dy = hi[1] - cy, dz = hi[2] - cz;
    return make_float4(cx, cy, cz, std::max(std::sqrt(dx * dx + dy * dy + dz * dz) * 1.001f, 1e-4f));
}

static bool nestedGlassNeeded(const Scene& scene, std::vector<uint8_t>& marks)
{
    marks.assign(scene.instances.size(), 0);
    if (const char* v = std::getenv("BV_NO_NESTED"); v && v[0] == '1')
        return false;
    const bool force = [] {
        const char* v = std::getenv("BV_FORCE_NESTED");
        return v && v[0] == '1';
    }(); // (test aid: every solid see-through object)
    auto solid = [&](uint32_t id) {
        return id < scene.materials.size() && scene.materials[id].transmissionWeight > 0.0f && !scene.materials[id].thinWalled;
    };
    struct Box
    {
        float lo[3], hi[3];
        size_t instance;
    };
    std::vector<Box> boxes;
    for (size_t ii = 0; ii < scene.instances.size(); ++ii)
    {
        const Instance& inst = scene.instances[ii];
        float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
        auto grow = [&](float x, float y, float z, float r) {
            const float p[3] = {x, y, z};
            for (int a = 0; a < 3; ++a)
            {
                lo[a] = std::min(lo[a], p[a] - r);
                hi[a] = std::max(hi[a], p[a] + r);
            }
        };
        if (inst.geometry < scene.meshes.size())
        {
            const Mesh& mesh = scene.meshes[inst.geometry];
            if (!solid(mesh.materialId))
                continue;
            for (const Vec3& p : mesh.positions)
                grow(p.x, p.y, p.z, 0.0f);
        }
        else if (inst.geometry - scene.meshes.size() < scene.sphereSets.size())
        {
            const SphereSet& set = scene.sphereSets[inst.geometry - scene.meshes.size()];
            if (!solid(set.materialId))
                continue;
            for (const auto& s : set.spheres)
                grow(s[0], s[1], s[2], s[3]);
        }
        else
            continue;
        if (lo[0] > hi[0])
            continue;
        // The object's box in the world: its eight corners through the transform.
        const Transform& t = inst.transform;
        Box b = {{1e30f, 1e30f, 1e30f}, {-1e30f, -1e30f, -1e30f}, ii};
        for (int c = 0; c < 8; ++c)
        {
            const float x = (c & 1) ? hi[0] : lo[0], y = (c & 2) ? hi[1] : lo[1], z = (c & 4) ? hi[2] : lo[2];
            for (int a = 0; a < 3; ++a)
            {
                const float w = t[a * 4] * x + t[a * 4 + 1] * y + t[a * 4 + 2] * z + t[a * 4 + 3];
                b.lo[a] = std::min(b.lo[a], w);
                b.hi[a] = std::max(b.hi[a], w);
            }
        }
        boxes.push_back(b);
        if (force)
            marks[ii] = 1;
    }
    if (boxes.size() > 4000)
    {
        for (const Box& b : boxes)
            marks[b.instance] = 1; // (lots of glass: keep track everywhere)
        return true;
    }
    const float gap = 0.5f; // (a little more than the touching distance)
    bool any = force && !boxes.empty();
    for (size_t i = 0; i < boxes.size(); ++i)
        for (size_t j = i + 1; j < boxes.size(); ++j)
        {
            bool overlap = true;
            for (int a = 0; a < 3; ++a)
                overlap = overlap && boxes[i].lo[a] <= boxes[j].hi[a] + gap && boxes[j].lo[a] <= boxes[i].hi[a] + gap;
            if (overlap)
            {
                marks[boxes[i].instance] = marks[boxes[j].instance] = 1;
                any = true;
            }
        }
    return any;
}

Renderer::Renderer(const std::string& programDir, int cudaDevice) : impl_(std::make_unique<Impl>())
{
    {
        // The number asked for counts GPUs the way nvidia-smi and the render farm do: in the order of their
        // slots on the motherboard (PCI bus). CUDA's own numbering puts the fastest first, so on a PC with two
        // different cards "GPU 1" could be the other one.
        int count = 0;
        BV_CUDA(cudaGetDeviceCount(&count));
        if (cudaDevice < 0 || cudaDevice >= count)
            throw std::runtime_error("CUDA error: GPU " + std::to_string(cudaDevice) + " was asked for, but this PC has " +
                                     std::to_string(count) + " NVIDIA GPU(s) (numbered from 0).");
        std::vector<std::pair<uint64_t, int>> byBus;
        for (int i = 0; i < count; ++i)
        {
            cudaDeviceProp prop;
            BV_CUDA(cudaGetDeviceProperties(&prop, i));
            byBus.push_back({(uint64_t(uint32_t(prop.pciDomainID)) << 32) | (uint64_t(uint32_t(prop.pciBusID)) << 8) |
                                 uint64_t(uint32_t(prop.pciDeviceID)),
                             i});
        }
        std::sort(byBus.begin(), byBus.end());
        cudaDevice = byBus[size_t(cudaDevice)].second;
    }
    impl_->device = cudaDevice;
    BV_CUDA(cudaSetDevice(cudaDevice));
    BV_CUDA(cudaFree(nullptr)); // creates the CUDA context
    {
        size_t total = 0;
        cudaMemGetInfo(&impl_->memFreeAtCreate, &total);
    }
    BV_CUDA(cudaStreamCreate(&impl_->stream));

    BV_OPTIX(optixInit());
    OptixDeviceContextOptions options = {};
    options.logCallbackFunction = &optixLog;
    options.logCallbackLevel = std::getenv("BV_OPTIX_STATS") ? 4 : 3; // fatal, errors, warnings
    BV_OPTIX(optixDeviceContextCreate(nullptr, &options, &impl_->context));

    impl_->programDir = programDir;
    // Link the pipeline once the scene has supplied its material programs.

    const std::vector<float> ggx = buildGgxAlbedoTable();
    const std::vector<float> sheen = buildSheenAlbedoTable();
    impl_->ggxAlbedoTable.upload(ggx.data(), ggx.size());

    const std::vector<float> aniso = buildAnisoAlbedoTable();
    impl_->anisoAlbedoTable.upload(aniso.data(), aniso.size());
    const std::vector<float> glass = buildGlassAlbedoTable();
    impl_->glassAlbedoTable.upload(glass.data(), glass.size());
    impl_->sheenAlbedoTable.upload(sheen.data(), sheen.size());
}

Renderer::~Renderer()
{
    Impl& m = *impl_;
    // Let any GPU work finish, then free memory and textures while CUDA and OptiX are still up,
    // and only then close OptiX and the stream.
    if (m.stream)
        cudaStreamSynchronize(m.stream);
    m.networks.clear();
    m.textures.releaseAll();
    if (m.denoiser)
        optixDenoiserDestroy(m.denoiser);
    m.post.reset();
    if (m.postStream)
        cudaStreamDestroy(m.postStream);
    m.denoiserState.release();
    m.denoiserScratch.release();
    m.resolvedBeauty.release();
    m.resolvedAlbedo.release();
    m.resolvedNormal.release();
    m.denoised.release();
    m.beauty.release();
    m.albedo.release();
    m.normal.release();
    m.lightBuffer.release();
    m.lightTris.release();
    m.lightTriCdf.release();
    m.instanceLight.release();
    m.domeRowCdf.release();
    m.domeColCdf.release();
    m.destroyPipeline();
    m.geometryData.clear();
    m.gasBuffers.clear();
    m.iasBuffer.release();
    m.instanceBuffer.release();
    m.materialBuffer.release();
    m.ggxAlbedoTable.release();
    m.anisoAlbedoTable.release();
    m.glassAlbedoTable.release();
    m.sheenAlbedoTable.release();
    m.raygenRecord.release();
    m.resolveRecord.release();
    m.aovRaygenRecord.release();
    m.missRecords.release();
    m.callableRecords.release();
    m.hitRecords.release();
    if (m.context)
        optixDeviceContextDestroy(m.context);
    if (m.stream)
        cudaStreamDestroy(m.stream);
}

double Renderer::gpuMemoryPeakMb() const
{
    Impl& m = *impl_;
    m.noteMemory();
    return double(m.memFreeAtCreate > m.memFreeLowest ? m.memFreeAtCreate - m.memFreeLowest : 0) / (1024.0 * 1024.0);
}

GpuInfo Renderer::gpuInfo() const
{
    cudaDeviceProp p = {};
    BV_CUDA(cudaGetDeviceProperties(&p, impl_->device));
    return {p.name, p.major, p.minor, p.totalGlobalMem};
}

void Renderer::Impl::destroyPipeline()
{
    if (pipeline)
        optixPipelineDestroy(pipeline);
    for (OptixProgramGroup* g : {&raygenGroup, &resolveGroup, &aovRaygenGroup, &graphGroup, &mnodeGroup, &hitTrianglesGraphsGroup,
                                 &hitSpheresGraphsGroup, &displaceGroup, &missRadianceGroup, &missShadowGroup,
                                 &hitTrianglesGroup, &hitSpheresGroup, &beckGroup, &aovBeckGroup, &guidesGroup,
                                 &guidesBeckGroup, &nestedGroup, &aovNestedGroup, &hitCurvesGroup, &hitCurvesGraphsGroup,
                                 &hairGroup, &aovHairGroup, &photonGroup, &photonIrradianceGroup, &hitTrianglesStoresGroup,
                                 &hitSpheresStoresGroup, &hitCurvesStoresGroup})
        if (*g)
        {
            optixProgramGroupDestroy(*g);
            *g = nullptr;
        }
    pipeline = nullptr;
    for (auto group : specialGroups)
        if (group) optixProgramGroupDestroy(group);
    specialGroups.clear();
    for (auto compiled : specialModules)
        if (compiled) optixModuleDestroy(compiled);
    specialModules.clear();
    for (OptixModule* compiled : {&module, &mnodeModule, &sphereModule, &curveModule})
    {
        if (*compiled)
            optixModuleDestroy(*compiled);
        *compiled = nullptr;
    }
    stackSizes = {};
    stackSizesGraphs = {};
    stackSizesNested = {};
    stackSizesNestedGraphs = {};
}

void Renderer::Impl::createPipeline(const std::string& programDir, bool motion)
{
    pipelineMotion = motion;
    const std::vector<char> ir = readFile(programDir + "/pathtracer.optixir");

    OptixModuleCompileOptions moduleOptions = {};
    moduleOptions.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    moduleOptions.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    moduleOptions.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;

    OptixPipelineCompileOptions pipelineOptions = {};
    pipelineOptions.usesMotionBlur = motion ? 1 : 0;
    pipelineOptions.traversableGraphFlags = motion ? OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY
                                                   : OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    pipelineOptions.numPayloadValues = 4; // hit pointer (2), or shadow colour (3) + visible flag
    pipelineOptions.numAttributeValues = 2;
    pipelineOptions.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pipelineOptions.pipelineLaunchParamsVariableName = "params";
    pipelineOptions.usesPrimitiveTypeFlags =
        unsigned(OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE) | unsigned(OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE) |
        unsigned(OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CATMULLROM);

    char log[4096];
    size_t logSize = sizeof(log);
    BV_OPTIX(optixModuleCreate(context, &moduleOptions, &pipelineOptions, ir.data(), ir.size(), log, &logSize, &module));

    const auto mn = readFile(programDir + "/mnode.optixir");
    logSize = sizeof(log);
    BV_OPTIX(optixModuleCreate(context, &moduleOptions, &pipelineOptions, mn.data(), mn.size(), log, &logSize, &mnodeModule));

    OptixBuiltinISOptions sphereOptions = {};
    sphereOptions.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_SPHERE;
    sphereOptions.usesMotionBlur = motion ? 1 : 0;
    sphereOptions.buildFlags = unsigned(OPTIX_BUILD_FLAG_PREFER_FAST_TRACE) | unsigned(OPTIX_BUILD_FLAG_ALLOW_COMPACTION);
    BV_OPTIX(optixBuiltinISModuleGet(context, &moduleOptions, &pipelineOptions, &sphereOptions, &sphereModule));
    OptixBuiltinISOptions curveOptions = {};
    curveOptions.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_ROUND_CATMULLROM;
    curveOptions.usesMotionBlur = motion ? 1 : 0;
    curveOptions.buildFlags = kCurveBuildFlags;
    curveOptions.curveEndcapFlags = OPTIX_CURVE_ENDCAP_DEFAULT;
    BV_OPTIX(optixBuiltinISModuleGet(context, &moduleOptions, &pipelineOptions, &curveOptions, &curveModule));

    constexpr unsigned fixedGroups = 27;
    const unsigned kGroups = fixedGroups + unsigned(specialKeys.size());
    std::vector<OptixProgramGroupDesc> desc(kGroups);
    desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[0].raygen.module = module;
    desc[0].raygen.entryFunctionName = "__raygen__render";
    desc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    desc[1].miss.module = module;
    desc[1].miss.entryFunctionName = "__miss__radiance";
    desc[2].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    desc[2].miss.module = module;
    desc[2].miss.entryFunctionName = "__miss__shadow";
    desc[3].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    desc[3].hitgroup.moduleCH = module;
    desc[3].hitgroup.entryFunctionNameCH = "__closesthit__triangles";
    desc[3].hitgroup.moduleAH = module;
    desc[3].hitgroup.entryFunctionNameAH = "__anyhit__shadow";
    desc[4].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    desc[4].hitgroup.moduleCH = module;
    desc[4].hitgroup.entryFunctionNameCH = "__closesthit__spheres";
    desc[4].hitgroup.moduleAH = module;
    desc[4].hitgroup.entryFunctionNameAH = "__anyhit__shadow";
    desc[4].hitgroup.moduleIS = sphereModule;
    desc[4].hitgroup.entryFunctionNameIS = nullptr;
    desc[5].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[5].raygen.module = module;
    desc[5].raygen.entryFunctionName = "__raygen__resolve";
    desc[6].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[6].raygen.module = module;
    desc[6].raygen.entryFunctionName = "__raygen__renderAov";
    desc[7].kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
    desc[7].callables.moduleDC = module;
    desc[7].callables.entryFunctionNameDC = "__direct_callable__graph";
    // Closest hits for materials with shader-node graphs.
    desc[8] = desc[3];
    desc[8].hitgroup.entryFunctionNameCH = "__closesthit__trianglesGraphs";
    desc[9] = desc[4];
    desc[9].hitgroup.entryFunctionNameCH = "__closesthit__spheresGraphs";
    desc[10].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[10].raygen.module = module;
    desc[10].raygen.entryFunctionName = "__raygen__displace";
    desc[11].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[11].raygen.module = module;
    desc[11].raygen.entryFunctionName = "__raygen__renderBeck";
    desc[12].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[12].raygen.module = module;
    desc[12].raygen.entryFunctionName = "__raygen__renderAovBeck";

    desc[13].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[13].raygen.module = module;
    desc[13].raygen.entryFunctionName = "__raygen__renderAovGuides";
    desc[14].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[14].raygen.module = module;
    desc[14].raygen.entryFunctionName = "__raygen__renderAovGuidesBeck";
    desc[15].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[15].raygen.module = module;
    desc[15].raygen.entryFunctionName = "__raygen__renderNested";
    desc[16].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[16].raygen.module = module;
    desc[16].raygen.entryFunctionName = "__raygen__renderAovNested";

    desc[17] = desc[4];
    desc[17].hitgroup.entryFunctionNameCH = "__closesthit__curves";
    desc[17].hitgroup.moduleIS = curveModule;
    desc[18] = desc[17];
    desc[18].hitgroup.entryFunctionNameCH = "__closesthit__curvesGraphs";

    desc[19].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[19].raygen.module = module;
    desc[19].raygen.entryFunctionName = "__raygen__renderHair";
    desc[20].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[20].raygen.module = module;
    desc[20].raygen.entryFunctionName = "__raygen__renderAovHair";

    desc[21].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[21].raygen.module = module;
    desc[21].raygen.entryFunctionName = "__raygen__photons";

    desc[22].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[22].raygen.module = module;
    desc[22].raygen.entryFunctionName = "__raygen__photonIrradiance";

    desc[23] = desc[8];
    desc[23].hitgroup.entryFunctionNameCH = "__closesthit__trianglesStores";
    desc[24] = desc[9];
    desc[24].hitgroup.entryFunctionNameCH = "__closesthit__spheresStores";
    desc[25] = desc[18];
    desc[25].hitgroup.entryFunctionNameCH = "__closesthit__curvesStores";

    desc[26].kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
    desc[26].callables.moduleDC = mnodeModule;
    desc[26].callables.entryFunctionNameDC = "__direct_callable__mnode";
    specialModules.resize(specialKeys.size());
    specialGroups.resize(specialKeys.size());
    for (size_t i = 0; i < specialKeys.size(); ++i)
    {
        const auto ptx = compileMNode(specialKeys[i]);
        logSize = sizeof(log);
        BV_OPTIX(optixModuleCreate(context, &moduleOptions, &pipelineOptions, ptx.data(), ptx.size(),
                                   log, &logSize, &specialModules[i]));
        auto& entry = desc[fixedGroups + i];
        entry.kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
        entry.callables.moduleDC = specialModules[i];
        entry.callables.entryFunctionNameDC = "__direct_callable__special";
    }
    std::vector<OptixProgramGroup> groups(kGroups);
    OptixProgramGroupOptions groupOptions = {};
    logSize = sizeof(log);
    BV_OPTIX(optixProgramGroupCreate(context, desc.data(), kGroups, &groupOptions, log, &logSize, groups.data()));
    raygenGroup = groups[0];
    missRadianceGroup = groups[1];
    missShadowGroup = groups[2];
    hitTrianglesGroup = groups[3];
    hitSpheresGroup = groups[4];
    resolveGroup = groups[5];
    aovRaygenGroup = groups[6];
    graphGroup = groups[7];
    mnodeGroup = groups[26];
    std::copy(groups.begin() + fixedGroups, groups.end(), specialGroups.begin());
    hitTrianglesGraphsGroup = groups[8];
    hitSpheresGraphsGroup = groups[9];
    displaceGroup = groups[10];
    beckGroup = groups[11];
    aovBeckGroup = groups[12];
    guidesGroup = groups[13];
    guidesBeckGroup = groups[14];
    nestedGroup = groups[15];
    aovNestedGroup = groups[16];
    hitCurvesGroup = groups[17];
    hitCurvesGraphsGroup = groups[18];
    hairGroup = groups[19];
    aovHairGroup = groups[20];
    photonGroup = groups[21];
    photonIrradianceGroup = groups[22];
    hitTrianglesStoresGroup = groups[23];
    hitSpheresStoresGroup = groups[24];
    hitCurvesStoresGroup = groups[25];

    OptixPipelineLinkOptions linkOptions = {};
    // The ray generation traces the paths itself; closest hits trace one level more for the
    // shader nodes that need rays (ambient occlusion, curvature).
    linkOptions.maxTraceDepth = 2;
    logSize = sizeof(log);
    BV_OPTIX(optixPipelineCreate(context, &pipelineOptions, &linkOptions, groups.data(), kGroups, log, &logSize, &pipeline));

    // Stack sizes: without and with the node-graph programs (the graph closest hits trace a second
    // level and need far more stack; sizing every render for them cost ~4%).
    for (unsigned i = 0; i < kGroups; ++i)
    {
        if (std::getenv("BV_OPTIX_STATS") && (i == 8 || i == 9 || i >= 26))
        {
            OptixStackSizes stack{};
            BV_OPTIX(optixProgramGroupGetStackSize(groups[i], &stack, pipeline));
            std::fprintf(stderr, "OptiX group %u cssCH=%u dssDC=%u\n", i, stack.cssCH, stack.dssDC);
        }
        const bool graphs = i >= fixedGroups || groups[i] == mnodeGroup || groups[i] == graphGroup || groups[i] == hitTrianglesGraphsGroup ||
                            groups[i] == hitSpheresGraphsGroup || groups[i] == displaceGroup ||
                            groups[i] == hitCurvesGraphsGroup || groups[i] == hitTrianglesStoresGroup ||
                            groups[i] == hitSpheresStoresGroup || groups[i] == hitCurvesStoresGroup;
        const bool nested = groups[i] == nestedGroup || groups[i] == aovNestedGroup || groups[i] == hairGroup ||
                            groups[i] == aovHairGroup;
        if (!graphs)
        {
            if (!nested)
                BV_OPTIX(optixUtilAccumulateStackSizes(groups[i], &stackSizes, pipeline));
            BV_OPTIX(optixUtilAccumulateStackSizes(groups[i], &stackSizesNested, pipeline));
        }
        if (!nested)
            BV_OPTIX(optixUtilAccumulateStackSizes(groups[i], &stackSizesGraphs, pipeline));
        BV_OPTIX(optixUtilAccumulateStackSizes(groups[i], &stackSizesNestedGraphs, pipeline));
    }
    setStackSize(false);

    SbtRecord<EmptyData> rg = {};
    BV_OPTIX(optixSbtRecordPackHeader(raygenGroup, &rg));
    raygenRecord.upload(&rg, 1);
    SbtRecord<EmptyData> rs = {};
    BV_OPTIX(optixSbtRecordPackHeader(resolveGroup, &rs));
    resolveRecord.upload(&rs, 1);
    SbtRecord<EmptyData> ra = {};
    BV_OPTIX(optixSbtRecordPackHeader(aovRaygenGroup, &ra));
    aovRaygenRecord.upload(&ra, 1);

    SbtRecord<EmptyData> rb = {};
    BV_OPTIX(optixSbtRecordPackHeader(beckGroup, &rb));
    beckRecord.upload(&rb, 1);
    SbtRecord<EmptyData> rab = {};
    BV_OPTIX(optixSbtRecordPackHeader(aovBeckGroup, &rab));
    aovBeckRecord.upload(&rab, 1);
    SbtRecord<EmptyData> rgd = {};
    BV_OPTIX(optixSbtRecordPackHeader(guidesGroup, &rgd));
    guidesRecord.upload(&rgd, 1);
    SbtRecord<EmptyData> rgb = {};
    BV_OPTIX(optixSbtRecordPackHeader(guidesBeckGroup, &rgb));
    guidesBeckRecord.upload(&rgb, 1);
    SbtRecord<EmptyData> rn = {};
    BV_OPTIX(optixSbtRecordPackHeader(nestedGroup, &rn));
    nestedRecord.upload(&rn, 1);
    SbtRecord<EmptyData> ran = {};
    BV_OPTIX(optixSbtRecordPackHeader(aovNestedGroup, &ran));
    aovNestedRecord.upload(&ran, 1);
    SbtRecord<EmptyData> rh = {};
    BV_OPTIX(optixSbtRecordPackHeader(hairGroup, &rh));
    hairRecord.upload(&rh, 1);
    SbtRecord<EmptyData> rah = {};
    BV_OPTIX(optixSbtRecordPackHeader(aovHairGroup, &rah));
    aovHairRecord.upload(&rah, 1);
    SbtRecord<EmptyData> rph = {};
    BV_OPTIX(optixSbtRecordPackHeader(photonGroup, &rph));
    photonRecord.upload(&rph, 1);
    SbtRecord<EmptyData> rpi = {};
    BV_OPTIX(optixSbtRecordPackHeader(photonIrradianceGroup, &rpi));
    photonIrradianceRecord.upload(&rpi, 1);

    SbtRecord<EmptyData> dr = {};
    BV_OPTIX(optixSbtRecordPackHeader(displaceGroup, &dr));
    displaceRecord.upload(&dr, 1);

    std::vector<SbtRecord<EmptyData>> dc(2 + specialGroups.size());
    BV_OPTIX(optixSbtRecordPackHeader(graphGroup, &dc[0]));
    BV_OPTIX(optixSbtRecordPackHeader(mnodeGroup, &dc[1]));
    for (size_t i = 0; i < specialGroups.size(); ++i)
        BV_OPTIX(optixSbtRecordPackHeader(specialGroups[i], &dc[i + 2]));
    callableRecords.upload(dc.data(), dc.size());

    SbtRecord<EmptyData> ms[2] = {};
    BV_OPTIX(optixSbtRecordPackHeader(missRadianceGroup, &ms[0]));
    BV_OPTIX(optixSbtRecordPackHeader(missShadowGroup, &ms[1]));
    missRecords.upload(ms, 2);
}

OptixTraversableHandle Renderer::Impl::buildAccel(const OptixBuildInput& input, DeviceBuffer& out, bool compact,
                                                  bool motionKeys, unsigned extraFlags)
{
    OptixAccelBuildOptions options = {};
    if (motionKeys)
    {
        options.motionOptions.numKeys = 2; // shutter open and close
        options.motionOptions.timeBegin = 0.0f;
        options.motionOptions.timeEnd = 1.0f;
    }
    options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    if (compact)
        options.buildFlags |= OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    options.buildFlags |= extraFlags;
    options.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes = {};
    BV_OPTIX(optixAccelComputeMemoryUsage(context, &options, &input, 1, &sizes));

    DeviceBuffer temp, built, compactedSize;
    temp.alloc(sizes.tempSizeInBytes);
    built.alloc(sizes.outputSizeInBytes);
    compactedSize.alloc(sizeof(uint64_t));

    OptixAccelEmitDesc emit = {};
    emit.result = compactedSize.d();
    emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;

    OptixTraversableHandle handle = 0;
    BV_OPTIX(optixAccelBuild(context, stream, &options, &input, 1, temp.d(), temp.size(), built.d(), built.size(),
                             &handle, compact ? &emit : nullptr, compact ? 1 : 0));
    BV_CUDA(cudaStreamSynchronize(stream));
    noteMemory(); // (the build's temporary memory is still held: the upload's peak)

    if (compact)
    {
        // Compaction shrinks the structure, often to half. Matters on 8 GB cards.
        uint64_t size = 0;
        BV_CUDA(cudaMemcpy(&size, compactedSize.as<void>(), sizeof(size), cudaMemcpyDeviceToHost));
        if (size < built.size())
        {
            out.alloc(size);
            BV_OPTIX(optixAccelCompact(context, stream, handle, out.d(), size, &handle));
            BV_CUDA(cudaStreamSynchronize(stream));
            return handle;
        }
    }
    out = std::move(built);
    return handle;
}

void Renderer::setScene(const Scene& scene)
{
    Impl& m = *impl_;
    BV_CUDA(cudaSetDevice(m.device)); // may be called from a different thread than the one that made us
    const auto start = std::chrono::steady_clock::now();

    if (scene.instances.empty() && scene.volumes.empty())
        throw std::runtime_error("The scene has nothing in it to render.");

    m.motionBlur = scene.motionBlur;
    m.motionKeySpan = scene.motionKeySpan > 0.0f ? scene.motionKeySpan : 1.0f;
    m.geometryData.clear();
    m.gasBuffers.clear();
    {
        size_t total = 0;
        cudaMemGetInfo(&m.memFreeStart, &total);
        m.memFreeLowest = m.memFreeEnd = m.memFreeStart;
    }
    m.camera = scene.camera;
    m.textures.clear();
    m.warnings.clear();
    // (domeCdfKey is kept: the dome's light distribution is reused while its file is unchanged.)

    m.renderInAcescg = scene.renderInAcescg;
    m.textures.renderInAcescg = scene.renderInAcescg;
    // BV_TIMING=1: how long each part of the scene upload takes (printed).
    static const bool timing = std::getenv("BV_TIMING") != nullptr;
    double tDisplace = 0, tTangents = 0, tAccel = 0;
    auto since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    };
    auto tStage = std::chrono::steady_clock::now();
    m.uploadMaterials(scene);
    std::vector<std::string> keys;
    for (const auto& network : m.networks)
    {
        if (!network) continue;
        auto key = network->instructions();
        if (!key.empty() && std::find(keys.begin(), keys.end(), key) == keys.end())
            keys.push_back(std::move(key));
    }
    if (!m.pipeline || scene.motionBlur != m.pipelineMotion || keys != m.specialKeys)
    {
        m.destroyPipeline();
        m.specialKeys = std::move(keys);
        try
        {
            m.createPipeline(m.programDir, scene.motionBlur);
        }
        catch (const std::exception& e)
        {
            m.destroyPipeline();
            if (m.specialKeys.empty()) throw;
            std::fprintf(stderr, "MNode specialization failed, using VM: %s\n", e.what());
            m.specialKeys.clear();
            m.createPipeline(m.programDir, scene.motionBlur);
        }
        for (auto& network : m.networks)
            if (network) m.selectCallable(*network);
    }
    const uint32_t materialCount = m.materialCount;
    {
        // Room the textures must leave for the rest of the scene: ~200 bytes a triangle for geometry and its
        // acceleration structure (measured on BV_Test.mb: 1.8 GB besides textures at 10.9M triangles, with
        // tangents and the dome = 165 bytes a triangle), plus 768 MB for the dome, frame buffers and working memory.
        size_t triangles = 0;
        for (const Mesh& mesh : scene.meshes)
            triangles += mesh.indices.size() / 3;
        m.textures.reserveBytes = (size_t(768) << 20) + triangles * 200;
    }
    for (const Light& l : scene.lights)
    {
        m.textures.keepForLater(l.texture, scene.textureFolder);
        m.textures.keepForLater(l.backPlate, scene.textureFolder);
    }
    m.textures.upload(); // displacement maps are read while the geometry is built
    if (timing)
        std::printf("BV_TIMING materials + textures %.2f s (%u files loaded, %u reused, %.0f MB on the GPU)\n", since(tStage),
                    m.textures.filesLoaded, m.textures.filesReused, double(m.textures.gpuBytes) / (1024.0 * 1024.0));

    std::vector<OptixTraversableHandle> gasHandles;
    std::vector<SbtRecord<HitGroupData>> hitRecords;
    // Any-hit runs only for shadow rays (to let light through glass); camera and bounce rays
    // switch it off with a ray flag. Single call per primitive so a tint isn't applied twice.
    const unsigned int geometryFlags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;

    // Displacement first (on the GPU, one mesh at a time), then tangents for every mesh that needs
    // them on several CPU threads at once, then the uploads and acceleration structures.
    const size_t meshCount = scene.meshes.size();
    std::vector<Mesh> displacedMeshes(meshCount);
    std::vector<const Mesh*> meshPtrs(meshCount);
    for (size_t i = 0; i < meshCount; ++i)
    {
        const Mesh& sourceMesh = scene.meshes[i];
        if (sourceMesh.indices.empty() || sourceMesh.indices.size() % 3 != 0)
            throw std::runtime_error("A mesh has no triangles or a broken index list.");
        meshPtrs[i] = &sourceMesh;
        if (sourceMesh.displace && sourceMesh.materialId < scene.materials.size() && !sourceMesh.normals.empty() &&
            (scene.materials[sourceMesh.materialId].displacement.connected() ||
             (!scene.materials[sourceMesh.materialId].mnodeFile.empty() && m.networks[sourceMesh.materialId] &&
              (m.networks[sourceMesh.materialId]->parts() & (1u << mnode::Sculpt)))))
        {
            const auto t = std::chrono::steady_clock::now();
            displacedMeshes[i] = m.displaceMesh(sourceMesh);
            tDisplace += since(t);
            meshPtrs[i] = &displacedMeshes[i];
        }
    }
    // MikkTSpace tangents are only read by normal maps and anisotropic highlights (elsewhere the
    // surface's own u direction serves), so only meshes whose material (or blend layers) has one.
    auto materialNeedsTangents = [&](uint32_t id) {
        auto needs = [&](uint32_t k) {
            if (k >= scene.materials.size())
                return false;
            const Material& mat = scene.materials[k];
            return (mat.normalMap.connected() && !mat.normalMapWorld) || mat.specularAnisotropy > 0.0f || mat.specularAnisotropyTexture.connected();
        };
        if (id >= scene.materials.size())
            return false;
        const Material& mat = scene.materials[id];
        bool r = needs(id) || (mat.blendBase >= 0 && needs(uint32_t(mat.blendBase)));
        for (const auto& layer : mat.blendLayers)
            r = r || needs(layer.first);
        return r;
    };
    std::vector<std::shared_ptr<const std::vector<float4>>> tangentData(meshCount);
    uint32_t tangentsReused = 0;
    {
        static const bool keep = std::getenv("BV_NO_TANGENT_CACHE") == nullptr;
        // (8 bytes at a time: ~1 GB/s a thread)
        auto hashBytes = [](uint64_t h, const void* data, size_t bytes) {
            const unsigned char* p = static_cast<const unsigned char*>(data);
            size_t i = 0;
            for (; i + 8 <= bytes; i += 8)
            {
                uint64_t v;
                std::memcpy(&v, p + i, 8);
                h = (h ^ v) * 0x9E3779B97F4A7C15ull;
                h ^= h >> 29;
            }
            for (; i < bytes; ++i)
                h = (h ^ p[i]) * 0x100000001B3ull;
            return h ^ bytes;
        };
        auto meshHash = [&](const Mesh& mesh) {
            uint64_t h = 0xCBF29CE484222325ull;
            h = hashBytes(h, mesh.positions.data(), mesh.positions.size() * sizeof(Vec3));
            h = hashBytes(h, mesh.normals.data(), mesh.normals.size() * sizeof(Vec3));
            h = hashBytes(h, mesh.uvs.data(), mesh.uvs.size() * sizeof(Vec2));
            h = hashBytes(h, mesh.indices.data(), mesh.indices.size() * sizeof(uint32_t));
            return h;
        };
        std::vector<uint64_t> hashes(meshCount, 0);
        std::mutex cacheMutex;
        for (auto& e : m.tangentCache)
            e.second.used = false;
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<size_t> todo;
        for (size_t i = 0; i < meshCount; ++i)
        {
            const Mesh& mesh = *meshPtrs[i];
            if (mesh.normals.size() == mesh.positions.size() && mesh.uvs.size() == mesh.positions.size() &&
                materialNeedsTangents(mesh.materialId))
                todo.push_back(i);
        }
        // Biggest first, so one large mesh doesn't start last.
        std::sort(todo.begin(), todo.end(), [&](size_t a, size_t b) { return meshPtrs[a]->indices.size() > meshPtrs[b]->indices.size(); });
        std::atomic<size_t> next{0};
        auto work = [&]() {
            for (size_t k = next++; k < todo.size(); k = next++)
            {
                const size_t i = todo[k];
                if (keep)
                {
                    hashes[i] = meshHash(*meshPtrs[i]);
                    std::lock_guard<std::mutex> lock(cacheMutex);
                    auto it = m.tangentCache.find(hashes[i]);
                    if (it != m.tangentCache.end() && it->second.data->size() == meshPtrs[i]->indices.size())
                    {
                        it->second.used = true;
                        tangentData[i] = it->second.data;
                        ++tangentsReused;
                        continue;
                    }
                }
                auto made = std::make_shared<const std::vector<float4>>(computeTangents(*meshPtrs[i]));
                tangentData[i] = made;
                if (keep)
                {
                    std::lock_guard<std::mutex> lock(cacheMutex);
                    m.tangentCache[hashes[i]] = {made, true};
                }
            }
        };
        const size_t threads = std::min<size_t>(todo.size(), std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
        std::vector<std::thread> workers;
        for (size_t t = 1; t < threads; ++t)
            workers.emplace_back(work);
        work();
        for (std::thread& t : workers)
            t.join();
        for (auto it = m.tangentCache.begin(); it != m.tangentCache.end();)
            it = it->second.used ? std::next(it) : m.tangentCache.erase(it);
        tTangents = since(t0);
    }

    for (size_t meshIndex = 0; meshIndex < meshCount; ++meshIndex)
    {
        const Mesh& mesh = *meshPtrs[meshIndex];
        DeviceBuffer positions, normals, uvs, tangents, indices;
        static_assert(sizeof(Vec3) == sizeof(float3), "Vec3 must match float3");
        static_assert(sizeof(Vec2) == sizeof(float2), "Vec2 must match float2");
        positions.upload(reinterpret_cast<const float3*>(mesh.positions.data()), mesh.positions.size());
        const bool hasNormals = mesh.normals.size() == mesh.positions.size();
        const bool hasUvs = mesh.uvs.size() == mesh.positions.size();
        if (hasNormals)
            normals.upload(reinterpret_cast<const float3*>(mesh.normals.data()), mesh.normals.size());
        if (hasUvs)
            uvs.upload(reinterpret_cast<const float2*>(mesh.uvs.data()), mesh.uvs.size());
        if (tangentData[meshIndex] && !tangentData[meshIndex]->empty())
        {
            tangents.upload(tangentData[meshIndex]->data(), tangentData[meshIndex]->size());
            tangentData[meshIndex].reset();
        }
        indices.upload(mesh.indices.data(), mesh.indices.size());

        // Deformation blur: the points at shutter open and close (Mesh::motion = end - start).
        const bool deform = scene.motionBlur && scene.deformationBlur && mesh.motion.size() == mesh.positions.size();
        DeviceBuffer keyStart, keyEnd;
        if (deform)
        {
            std::vector<float3> a(mesh.positions.size()), b(mesh.positions.size());
            for (size_t i = 0; i < a.size(); ++i)
            {
                const Vec3 p = mesh.positions[i], d = mesh.motion[i];
                a[i] = make_float3(p.x - 0.5f * d.x, p.y - 0.5f * d.y, p.z - 0.5f * d.z);
                b[i] = make_float3(p.x + 0.5f * d.x, p.y + 0.5f * d.y, p.z + 0.5f * d.z);
            }
            keyStart.upload(a.data(), a.size());
            keyEnd.upload(b.data(), b.size());
        }
        const CUdeviceptr vertexBuffers[2] = {deform ? keyStart.d() : positions.d(), keyEnd.d()};
        OptixBuildInput input = {};
        input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        input.triangleArray.vertexStrideInBytes = sizeof(float3);
        input.triangleArray.numVertices = uint32_t(mesh.positions.size());
        input.triangleArray.vertexBuffers = vertexBuffers;
        input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        input.triangleArray.indexStrideInBytes = sizeof(uint3);
        input.triangleArray.numIndexTriplets = uint32_t(mesh.indices.size() / 3);
        input.triangleArray.indexBuffer = indices.d();
        input.triangleArray.flags = &geometryFlags;
        input.triangleArray.numSbtRecords = 1;

        DeviceBuffer gas;
        const auto tA = std::chrono::steady_clock::now();
        gasHandles.push_back(m.buildAccel(input, gas, true, deform)); // still meshes: one key
        tAccel += since(tA);
        m.gasBuffers.push_back(std::move(gas));

        SbtRecord<HitGroupData> rec = {};
        rec.data.type = GeomType::Triangles;
        rec.data.materialId = mesh.materialId < materialCount ? mesh.materialId : 0;
        BV_OPTIX(optixSbtRecordPackHeader(m.hitGroupFor(GeomType::Triangles, rec.data.materialId), &rec));
        rec.data.positions = positions.as<float3>();
        rec.data.normals = normals.size() ? normals.as<float3>() : nullptr;
        rec.data.uvs = uvs.size() ? uvs.as<float2>() : nullptr;
        rec.data.tangents = tangents.size() ? tangents.as<float4>() : nullptr;
        rec.data.indices = indices.as<uint3>();
        m.uploadPerElement(mesh.attributes, mesh.motion, mesh.positions.size(), rec.data);
        hitRecords.push_back(rec);

        m.geometryData.push_back(std::move(positions));
        m.geometryData.push_back(std::move(normals));
        m.geometryData.push_back(std::move(uvs));
        m.geometryData.push_back(std::move(tangents));
        m.geometryData.push_back(std::move(indices));
    }
    if (timing)
        std::printf("BV_TIMING meshes %.2f s (displacement %.2f, tangents %.2f with %u kept from before, acceleration %.2f)\n",
                    since(tStage), tDisplace, tTangents, tangentsReused, tAccel);
    tStage = std::chrono::steady_clock::now();

    for (const SphereSet& set : scene.sphereSets)
    {
        if (set.spheres.empty())
            throw std::runtime_error("A sphere set is empty.");
        DeviceBuffer spheres;
        spheres.upload(reinterpret_cast<const float4*>(set.spheres.data()), set.spheres.size());

        // Particle blur: centres at shutter open and close (SphereSet::motion = end - start).
        const bool moving = scene.motionBlur && scene.deformationBlur && set.motion.size() == set.spheres.size();
        DeviceBuffer keyStart, keyEnd;
        if (moving)
        {
            std::vector<float4> a(set.spheres.size()), b(set.spheres.size());
            for (size_t i = 0; i < a.size(); ++i)
            {
                const auto& s = set.spheres[i];
                const Vec3 d = set.motion[i];
                a[i] = make_float4(s[0] - 0.5f * d.x, s[1] - 0.5f * d.y, s[2] - 0.5f * d.z, s[3]);
                b[i] = make_float4(s[0] + 0.5f * d.x, s[1] + 0.5f * d.y, s[2] + 0.5f * d.z, s[3]);
            }
            keyStart.upload(a.data(), a.size());
            keyEnd.upload(b.data(), b.size());
        }
        const CUdeviceptr centres[2] = {moving ? keyStart.d() : spheres.d(), keyEnd.d()};
        const CUdeviceptr radii[2] = {(moving ? keyStart.d() : spheres.d()) + 3 * sizeof(float),
                                      keyEnd.d() + 3 * sizeof(float)};
        OptixBuildInput input = {};
        input.type = OPTIX_BUILD_INPUT_TYPE_SPHERES;
        input.sphereArray.vertexBuffers = centres;
        input.sphereArray.vertexStrideInBytes = sizeof(float4);
        input.sphereArray.numVertices = uint32_t(set.spheres.size());
        input.sphereArray.radiusBuffers = radii;
        input.sphereArray.radiusStrideInBytes = sizeof(float4);
        input.sphereArray.flags = &geometryFlags;
        input.sphereArray.numSbtRecords = 1;

        DeviceBuffer gas;
        gasHandles.push_back(m.buildAccel(input, gas, true, moving)); // still particles: one key
        m.gasBuffers.push_back(std::move(gas));

        SbtRecord<HitGroupData> rec = {};
        rec.data.type = GeomType::Spheres;
        rec.data.materialId = set.materialId < materialCount ? set.materialId : 0;
        BV_OPTIX(optixSbtRecordPackHeader(m.hitGroupFor(GeomType::Spheres, rec.data.materialId), &rec));
        rec.data.spheres = spheres.as<float4>();
        m.uploadPerElement(set.attributes, set.motion, set.spheres.size(), rec.data);
        hitRecords.push_back(rec);

        m.geometryData.push_back(std::move(spheres));
    }

    // Hair: each strand a round Catmull-Rom curve through its points. A curve only reaches from its
    // second point to its second-last, so each strand gets an extra point at both ends (continuing its
    // first / last step) and then passes through all of its own.
    for (const CurveSet& set : scene.curveSets)
    {
        std::vector<float4> points;
        std::vector<uint32_t> segments;
        std::vector<float4> segInfo;
        const size_t strandCount = set.strandStarts.size();
        points.reserve(set.points.size() + 2 * strandCount);
        // Deformation blur (fur on a deforming mesh): the points at shutter open and close (CurveSet::motion =
        // end - start), each strand with its own end points, as a two-key curve GAS.
        const bool moving = scene.motionBlur && scene.deformationBlur && set.motion.size() == set.points.size();
        std::vector<float4> keyPoints[2];
        uint32_t rng = 0x9E3779B9u;
        for (size_t s = 0; s < strandCount; ++s)
        {
            const size_t a = set.strandStarts[s];
            const size_t b = s + 1 < strandCount ? set.strandStarts[s + 1] : set.points.size();
            rng = rng * 747796405u + 2891336453u;
            const float random = float((rng >> 8) & 0xFFFFFFu) / 16777216.0f;
            if (b <= a + 1 || b > set.points.size())
                continue; // fewer than two points: nothing to draw
            const size_t n = b - a;
            auto pt = [&](size_t i) {
                const auto& p = set.points[a + i];
                return make_float4(p[0], p[1], p[2], std::max(p[3], 1e-6f));
            };
            const float4 p0 = pt(0), p1 = pt(1), pl = pt(n - 1), pk = pt(n - 2);
            const uint32_t first = uint32_t(points.size());
            points.push_back(make_float4(2 * p0.x - p1.x, 2 * p0.y - p1.y, 2 * p0.z - p1.z, p0.w));
            for (size_t i = 0; i < n; ++i)
                points.push_back(pt(i));
            points.push_back(make_float4(2 * pl.x - pk.x, 2 * pl.y - pk.y, 2 * pl.z - pk.z, pl.w));
            if (moving)
                for (int key = 0; key < 2; ++key)
                {
                    const float side = key == 0 ? -0.5f : 0.5f;
                    auto kp = [&](size_t i) {
                        const float4 q = pt(i);
                        const Vec3 m = set.motion[a + i];
                        return make_float4(q.x + side * m.x, q.y + side * m.y, q.z + side * m.z, q.w);
                    };
                    const float4 k0 = kp(0), k1 = kp(1), kl = kp(n - 1), kk = kp(n - 2);
                    keyPoints[key].push_back(make_float4(2 * k0.x - k1.x, 2 * k0.y - k1.y, 2 * k0.z - k1.z, k0.w));
                    for (size_t i = 0; i < n; ++i)
                        keyPoints[key].push_back(kp(i));
                    keyPoints[key].push_back(make_float4(2 * kl.x - kk.x, 2 * kl.y - kk.y, 2 * kl.z - kk.z, kl.w));
                }
            uint32_t strandBits;
            const uint32_t strand = uint32_t(s);
            std::memcpy(&strandBits, &strand, 4);
            float strandAsFloat;
            std::memcpy(&strandAsFloat, &strandBits, 4);
            for (size_t i = 0; i + 1 < n; ++i)
            {
                segments.push_back(first + uint32_t(i));
                segInfo.push_back(make_float4(strandAsFloat, float(i) / float(n - 1), float(i + 1) / float(n - 1), random));
            }
        }
        if (segments.empty())
            throw std::runtime_error("A curve set has no strand with two or more points.");
        DeviceBuffer pointBuf, indexBuf, infoBuf, keyBuf[2];
        pointBuf.upload(points.data(), points.size());
        indexBuf.upload(segments.data(), segments.size());
        infoBuf.upload(segInfo.data(), segInfo.size());
        if (moving)
            for (int key = 0; key < 2; ++key)
                keyBuf[key].upload(keyPoints[key].data(), keyPoints[key].size());
        const CUdeviceptr vertices[2] = {moving ? keyBuf[0].d() : pointBuf.d(), keyBuf[1].d()};
        const CUdeviceptr widths[2] = {(moving ? keyBuf[0].d() : pointBuf.d()) + 3 * sizeof(float), keyBuf[1].d() + 3 * sizeof(float)};
        OptixBuildInput input = {};
        input.type = OPTIX_BUILD_INPUT_TYPE_CURVES;
        input.curveArray.curveType = OPTIX_PRIMITIVE_TYPE_ROUND_CATMULLROM;
        input.curveArray.numPrimitives = uint32_t(segments.size());
        input.curveArray.vertexBuffers = vertices;
        input.curveArray.numVertices = uint32_t(points.size());
        input.curveArray.vertexStrideInBytes = sizeof(float4);
        input.curveArray.widthBuffers = widths;
        input.curveArray.widthStrideInBytes = sizeof(float4);
        input.curveArray.indexBuffer = indexBuf.d();
        input.curveArray.indexStrideInBytes = sizeof(uint32_t);
        input.curveArray.flag = geometryFlags;
        input.curveArray.endcapFlags = OPTIX_CURVE_ENDCAP_DEFAULT;

        DeviceBuffer gas;
        gasHandles.push_back(m.buildAccel(input, gas, true, moving, kCurveBuildFlags)); // still strands: one key
        m.gasBuffers.push_back(std::move(gas));
        if (moving)
            for (int key = 0; key < 2; ++key)
                m.geometryData.push_back(std::move(keyBuf[key])); // the closest hit reads the keys (random vertex access)

        SbtRecord<HitGroupData> rec = {};
        rec.data.type = GeomType::Curves;
        rec.data.materialId = set.materialId < materialCount ? set.materialId : 0;
        BV_OPTIX(optixSbtRecordPackHeader(m.hitGroupFor(GeomType::Curves, rec.data.materialId), &rec));
        rec.data.curveSegs = infoBuf.as<float4>();
        // Per-strand values (attribute nodes) are read per segment: spread each strand's over its segments.
        std::vector<AttributeSet> perSegment;
        for (const AttributeSet& a : set.attributes)
        {
            if (a.values.size() != strandCount)
                continue;
            AttributeSet out;
            out.name = a.name;
            out.values.reserve(segInfo.size());
            for (const float4& info : segInfo)
            {
                uint32_t strand;
                std::memcpy(&strand, &info.x, 4);
                out.values.push_back(a.values[strand]);
            }
            perSegment.push_back(std::move(out));
        }
        m.uploadPerElement(perSegment, {}, segInfo.size(), rec.data);
        hitRecords.push_back(rec);

        m.geometryData.push_back(std::move(pointBuf));
        m.geometryData.push_back(std::move(indexBuf));
        m.geometryData.push_back(std::move(infoBuf));
    }

    m.hitRecords.upload(hitRecords.data(), hitRecords.size());
    m.hitRecordCount = uint32_t(hitRecords.size());
    m.hostHitRecords = hitRecords;
    bool anyGraphs = false;
    for (bool g : m.materialGraphs)
        anyGraphs = anyGraphs || g;
    std::vector<uint8_t> nestedMarks;
    m.anyNested = nestedGlassNeeded(scene, nestedMarks);
    if (anyGraphs != m.graphStack || m.graphsTrace != m.traceStack || (m.anyNested || m.fullPrograms()) != m.nestedStack)
        m.setStackSize(anyGraphs, m.graphsTrace);
    if (timing)
        std::printf("BV_TIMING   %s %.2f s\n", "after spheres + stack size", since(tStage));

    // Top level: one entry per placed copy. Instancing is how millions of cells stay cheap.
    std::vector<OptixInstance> instances;
    instances.reserve(scene.instances.size());
    // Moving objects (motion blur): a two-key matrix motion transform between the instance and
    // its geometry. The instance's own transform is then identity.
    auto moves = [&](const Instance& in) {
        bool zero = true, same = true;
        for (int k = 0; k < 12; ++k)
        {
            zero = zero && in.motionStart[k] == 0.0f;
            same = same && in.motionStart[k] == in.motionEnd[k];
        }
        return scene.motionBlur && !zero && !same;
    };
    std::vector<OptixMatrixMotionTransform> motionXforms;
    std::vector<size_t> motionOwner;
    for (size_t i = 0; i < scene.instances.size(); ++i)
        if (moves(scene.instances[i]) && scene.instances[i].geometry < gasHandles.size())
        {
            OptixMatrixMotionTransform t = {};
            t.child = gasHandles[scene.instances[i].geometry];
            t.motionOptions.numKeys = 2;
            t.motionOptions.timeBegin = 0.0f;
            t.motionOptions.timeEnd = 1.0f;
            for (int k = 0; k < 12; ++k)
            {
                t.transform[0][k] = scene.instances[i].motionStart[k];
                t.transform[1][k] = scene.instances[i].motionEnd[k];
            }
            motionXforms.push_back(t);
            motionOwner.push_back(i);
        }
    std::vector<OptixTraversableHandle> motionHandles(scene.instances.size(), 0);
    m.motionTransforms.release();
    if (!motionXforms.empty())
    {
        static_assert(sizeof(OptixMatrixMotionTransform) % OPTIX_TRANSFORM_BYTE_ALIGNMENT == 0, "motion transform size");
        m.motionTransforms.upload(motionXforms.data(), motionXforms.size());
        for (size_t k = 0; k < motionXforms.size(); ++k)
            BV_OPTIX(optixConvertPointerToTraversableHandle(
                m.context, m.motionTransforms.d() + k * sizeof(OptixMatrixMotionTransform),
                OPTIX_TRAVERSABLE_TYPE_MATRIX_MOTION_TRANSFORM, &motionHandles[motionOwner[k]]));
    }
    for (size_t i = 0; i < scene.instances.size(); ++i)
    {
        const Instance& src = scene.instances[i];
        if (src.geometry >= gasHandles.size())
            throw std::runtime_error("An instance points at geometry that doesn't exist.");
        OptixInstance inst = {};
        for (int k = 0; k < 12; ++k)
            inst.transform[k] = motionHandles[i] ? (k % 5 == 0 ? 1.0f : 0.0f) : src.transform[k];
        inst.instanceId = uint32_t(i);
        inst.sbtOffset = src.geometry; // one SBT record per geometry, one ray type
        inst.visibilityMask = (src.visibleToCamera ? VisCamera : 0u) | (src.castsShadows ? VisShadow : 0u) |
                              (src.visibleInReflections ? VisReflection : 0u) |
                              (src.visibleInRefractions ? VisRefraction : 0u) | (src.visibleToGI ? VisGI : 0u) |
                              (src.visibleToAO ? VisAO : 0u) | VisProbe;
        for (const Light& l : scene.lights)
            if (l.type == LightType::Mesh && std::find(l.meshInstances.begin(), l.meshInstances.end(), uint32_t(i)) != l.meshInstances.end())
                inst.visibilityMask = (l.visibleToCamera ? VisCamera : 0u) | VisReflection | VisRefraction | VisGI | VisProbe;
        inst.flags = OPTIX_INSTANCE_FLAG_NONE;
        inst.traversableHandle = motionHandles[i] ? motionHandles[i] : gasHandles[src.geometry];
        instances.push_back(inst);
    }
    m.clipReceiverInst.assign(scene.instances.size(), 0);
    m.clipActive = false;
    for (size_t i = 0; i < scene.instances.size(); ++i)
    {
        m.clipReceiverInst[i] = scene.instances[i].clipCutBy != 0 || scene.instances[i].clipCutter != 0;
        m.clipActive = m.clipActive || scene.instances[i].clipCutBy != 0;
    }
    m.applySolidFlags(instances);
    m.instanceBuffer.upload(instances.data(), instances.size());
    m.instancesHost = instances;
    m.movingInstances = !motionXforms.empty();
    if (timing)
        std::printf("BV_TIMING   %s %.2f s\n", "after instances", since(tStage));

    // Cryptomatte IDs per instance: object and asset.
    std::vector<float2> instanceIds;
    m.cryptoNames[CryptoObject].clear();
    m.cryptoNames[CryptoAsset].clear();
    m.instanceNames.clear();
    for (size_t i = 0; i < scene.instances.size(); ++i)
    {
        const Instance& src = scene.instances[i];
        const std::string name = src.name.empty() ? "object" + std::to_string(i) : src.name;
        m.instanceNames.push_back(name);
        const std::string asset = src.asset.empty() ? name : src.asset;
        const uint32_t o = cryptoBits(name), a = cryptoBits(asset);
        m.cryptoNames[CryptoObject][o] = name;
        m.cryptoNames[CryptoAsset][a] = asset;
        instanceIds.push_back(make_float2(bitsToFloat(o), bitsToFloat(a)));
    }
    if (instanceIds.empty())
        instanceIds.push_back(make_float2(0.0f, 0.0f));
    m.instanceCrypto.upload(instanceIds.data(), instanceIds.size());
    m.uploadInstanceData(scene);
    // Matte and shadow-receiving flags, only uploaded when some object uses them.
    {
        std::vector<uint32_t> flags(scene.instances.size(), 0u);
        std::vector<float> alpha(scene.instances.size(), 1.0f);
        bool any = false;
        for (size_t i = 0; i < scene.instances.size(); ++i)
        {
            const Instance& in = scene.instances[i];
            flags[i] = (in.matte ? InstMatte : 0u) | (in.matteSecondary ? InstMatteSecondary : 0u) |
                       (in.matteShowBackground ? InstMatteBackground : 0u) | (in.receivesShadows ? 0u : InstNoShadows) |
                       (nestedMarks[i] ? InstNested : 0u) | (in.causticCaster ? InstCausticCaster : 0u);
            alpha[i] = in.matteAlpha;
            any = any || in.matte || !in.receivesShadows || nestedMarks[i] || in.causticCaster;
        }
        m.instanceFlags.release();
        m.instanceMatteAlpha.release();
        if (any)
        {
            m.instanceFlags.upload(flags.data(), flags.size());
            m.instanceMatteAlpha.upload(alpha.data(), alpha.size());
        }
    }
    // Render-time Clip Geo.
    m.clipInfo.release();
    m.clipTable.release();
    m.clipTrees.release();
    m.clipReceiverTrees.release();
    if (m.clipActive && !scene.clipTable.empty() && !scene.clipTrees.empty())
    {
        // Each receiver's shape as rendered (subdivided, displaced: meshPtrs), in world space, as one tree per
        // receiver bit after the cutters' trees: what "is this cut face inside its receiver?" is tested against.
        std::vector<float> table = scene.clipTable;
        std::vector<uint2> receiverTrees(32, make_uint2(0, 0));
        for (uint32_t bit = 0; bit < 32; ++bit)
        {
            std::vector<bvtree::DistanceTriangle> tris;
            for (const Instance& in : scene.instances)
            {
                if (in.clipReceiver != (1u << bit) || in.geometry >= meshPtrs.size() || !meshPtrs[in.geometry])
                    continue;
                const Mesh& mesh = *meshPtrs[in.geometry];
                const Transform& t = in.transform;
                auto world = [&](uint32_t v) {
                    const Vec3& q = mesh.positions[v];
                    return std::array<float, 3>{t[0] * q.x + t[1] * q.y + t[2] * q.z + t[3],
                                                t[4] * q.x + t[5] * q.y + t[6] * q.z + t[7],
                                                t[8] * q.x + t[9] * q.y + t[10] * q.z + t[11]};
                };
                for (size_t k = 0; k + 2 < mesh.indices.size(); k += 3)
                    tris.push_back({{world(mesh.indices[k]), world(mesh.indices[k + 1]), world(mesh.indices[k + 2])}, bit});
            }
            if (tris.empty())
                continue;
            const size_t start = table.size();
            bvtree::packDistanceTree(tris.begin(), tris.end(), table, start);
            receiverTrees[bit] = make_uint2(uint32_t(start), uint32_t(table.size() - start));
        }
        std::vector<uint4> info(scene.instances.size());
        for (size_t i = 0; i < scene.instances.size(); ++i)
        {
            const Instance& in = scene.instances[i];
            info[i] = make_uint4(in.clipReceiver, in.clipCutBy, in.clipCaps, in.clipCutter);
        }
        std::vector<uint2> trees;
        for (const auto& t : scene.clipTrees)
            trees.push_back(make_uint2(t[0], t[1]));
        m.clipInfo.upload(info.data(), info.size());
        m.clipTable.upload(table.data(), table.size());
        m.clipReceiverTrees.upload(receiverTrees.data(), receiverTrees.size());
        m.clipTrees.upload(trees.data(), trees.size());
    }
    else
        m.clipActive = false;
    m.casterSphere = causticCasterSphere(scene);
    m.cameraMotion = scene.cameraMotion;
    m.cameraStart = scene.cameraStart;
    m.cameraEnd = scene.cameraEnd;

    OptixBuildInput iasInput = {};
    iasInput.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    iasInput.instanceArray.instances = m.instanceBuffer.d();
    iasInput.instanceArray.numInstances = uint32_t(instances.size());
    m.sceneHandle = m.buildAccel(iasInput, m.iasBuffer, false);
    if (timing)
        std::printf("BV_TIMING   %s %.2f s\n", "after top-level build", since(tStage));

    // (Volumes first: glowing ones become lights.)
    m.volumes.upload(scene.volumes, m.warnings);
    if (timing)
        std::printf("BV_TIMING   after volumes %.2f s (%.0f MB on the GPU)\n", since(tStage), double(m.volumes.gpuBytes()) / 1048576.0);
    m.uploadLights(scene);
    if (timing)
        std::printf("BV_TIMING   after lights %.2f s\n", since(tStage));
    m.textures.upload();
    m.warnings.insert(m.warnings.end(), m.textures.warnings.begin(), m.textures.warnings.end());

    m.sceneBuildSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    {
        size_t total = 0;
        cudaMemGetInfo(&m.memFreeEnd, &total);
        m.noteMemory();
    }
    if (timing)
        std::printf("BV_TIMING rest (spheres, instances, lights, dome) %.2f s; upload total %.2f s\n", since(tStage),
                    m.sceneBuildSeconds);
    std::fflush(stdout);
}

void Renderer::updateTransforms(const std::vector<Transform>& transforms)
{
    Impl& m = *impl_;
    if (transforms.size() != m.instancesHost.size())
        throw std::runtime_error("the number of objects changed");
    if (m.movingInstances)
        throw std::runtime_error("the scene has motion blur");
    if (m.meshLights)
        throw std::runtime_error("the scene has mesh lights"); // (their surface is kept in world space)
    if (transforms.empty())
        return;
    BV_CUDA(cudaSetDevice(m.device));
    for (size_t i = 0; i < transforms.size(); ++i)
        for (int k = 0; k < 12; ++k)
            m.instancesHost[i].transform[k] = transforms[i][k];
    m.instanceBuffer.upload(m.instancesHost.data(), m.instancesHost.size());
    OptixBuildInput iasInput = {};
    iasInput.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    iasInput.instanceArray.instances = m.instanceBuffer.d();
    iasInput.instanceArray.numInstances = uint32_t(m.instancesHost.size());
    m.sceneHandle = m.buildAccel(iasInput, m.iasBuffer, false);
}

void Renderer::Impl::uploadMaterials(const Scene& scene)
{
    std::vector<GpuMaterial> materials;
    CompiledShaders compiled;
    ShaderCompiler graphs(scene.shaderNodes, textures, scene.textureFolder, compiled, warnings);
    networks.resize(scene.materials.size());
    for (const Material& mat : scene.materials)
    {
        auto& instance = networks[materials.size()];
        auto& g = materials.emplace_back(toGpu(mat, textures, graphs, scene.textureFolder, compiled.ops));
        // Which network, and where each of its channels goes. bvrender --mnode: the whole surface in fixed places.
        // Maya's bvMNode: each material input wired to one of the node's outputs.
        static_assert(mnode::Channels == 11, "GpuMaterial::networkSlots has one entry per mnode channel");
        std::string file;
        const std::vector<std::string>* settings = nullptr;
        uint16_t slots[mnode::Channels] = {};
        uint8_t bump = 0xff, opacity = 0xff, displace = 0xff;
        float displaceLow = -1.0f, displaceHigh = 1.0f; // --mnode: (2h - 1) x scale
        if (!mat.mnodeFile.empty())
        {
            file = mat.mnodeFile;
            settings = &mat.mnodeSettings;
            // Same order as MaterialInput in pathtracer.cu.
            constexpr int fixed[mnode::Channels] = {0, 1, 3, -1, 13, 12, -1, 7, 8, -1, -1};
            for (unsigned k = 0; k < mnode::Channels; ++k)
                if (fixed[k] >= 0)
                    slots[k] = uint16_t(1u << fixed[k]);
            bump = mnode::Height;
            opacity = mnode::Opacity;
            displace = mnode::Sculpt;
        }
        else
        {
            // In MaterialInput order (the thin-film slot carries the SSS radius map: not from a network).
            const TextureRef* inputs[] = {&mat.baseColorTexture, &mat.metalnessTexture, &mat.specularColorTexture,
                                          &mat.specularRoughnessTexture, &mat.specularAnisotropyTexture,
                                          &mat.thinFilmThicknessTexture, &mat.transmissionColorTexture,
                                          &mat.subsurfaceWeightTexture, &mat.subsurfaceColorTexture,
                                          &mat.sheenColorTexture, &mat.coatWeightTexture, &mat.coatRoughnessTexture,
                                          &mat.emissionColorTexture, &mat.opacityTexture, &mat.normalMap, &mat.bumpMap,
                                          &mat.displacement};
            int source = -1;
            auto take = [&](const TextureRef& ref) {
                if (ref.mnode < 0 || size_t(ref.mnode) >= scene.mnodes.size() || ref.mnodeChannel >= mnode::Channels)
                    return false;
                if (source >= 0 && source != ref.mnode)
                {
                    warnings.push_back("Material '" + mat.name + "': inputs come from two MNode files; only '" +
                                       scene.mnodes[source].file + "' is used.");
                    return false;
                }
                source = ref.mnode;
                return true;
            };
            for (unsigned slot = 0; slot < sizeof(inputs) / sizeof(inputs[0]); ++slot)
            {
                const TextureRef& ref = *inputs[slot];
                if (!take(ref))
                    continue;
                const uint8_t k = uint8_t(ref.mnodeChannel);
                if (slot == 14)
                    warnings.push_back("Material '" + mat.name + "': an MNode output as a normal map isn't read; plug "
                                       "its Height into a Bump node instead.");
                else if (slot == 15)
                    bump = k;
                else if (slot == 16)
                    displace = k;
                else
                {
                    slots[k] |= uint16_t(1u << slot);
                    if (slot == 13)
                        opacity = k;
                }
            }
            if (source >= 0)
            {
                file = scene.mnodes[source].file;
                settings = &scene.mnodes[source].settings; // (a displacement node's ranges apply as for a texture)
            }
        }
        if (file.empty())
        {
            instance.reset();
            continue;
        }
        if (!instance || !instance->current(file))
        {
            try
            {
                instance = std::make_unique<MNodeInstance>(file);
            }
            catch (const std::exception& e)
            {
                if (!mat.mnodeFile.empty())
                    throw; // (bvrender --mnode: the file is the whole point)
                warnings.push_back("PROBLEM: material '" + mat.name + "': can't read '" + file + "': " + e.what() + ".");
                instance.reset();
                continue;
            }
        }
        try
        {
            instance->apply(*settings);
        }
        catch (const std::exception& e)
        {
            // (A wrong setting leaves the file's own values; the render goes on.)
            warnings.push_back("Material '" + mat.name + "', '" + file + "': " + e.what() + ".");
            instance->apply({});
        }
        selectCallable(*instance);
        const uint32_t has = instance->parts();
        g.network = instance->device();
        // Only channels the file has: a missing one leaves the input as it was.
        for (unsigned k = 0; k < mnode::Channels; ++k)
        {
            if (!(has & (1u << k)))
            {
                if (mat.mnodeFile.empty() && (slots[k] || bump == k || displace == k))
                    warnings.push_back("Material '" + mat.name + "': '" + file + "' has no " + mnode::names[k] +
                                       " channel; that input keeps its own value.");
                slots[k] = 0;
                continue;
            }
            g.networkSlots[k] = slots[k];
            g.networkInputs |= slots[k];
            if (slots[k])
                g.networkParts |= 1u << k;
        }
        auto keep = [&](uint8_t k) { return k < mnode::Channels && (has & (1u << k)) ? k : uint8_t(0xff); };
        g.networkBump = keep(bump);
        g.networkOpacity = keep(opacity);
        g.networkDisplace = keep(displace);
        g.networkSurface = uint16_t(g.networkParts);
        if (g.networkBump != 0xff)
        {
            g.networkParts |= 1u << g.networkBump;
            g.networkSurface |= uint16_t(1u << g.networkBump);
        }
        if (g.networkDisplace != 0xff)
        {
            g.networkParts |= 1u << g.networkDisplace;
            if (!mat.mnodeFile.empty())
            {
                g.displacementOldMin = 0.0f;
                g.displacementOldMax = 1.0f;
                g.displacementNewMin = displaceLow;
                g.displacementNewMax = displaceHigh;
            }
        }
        if (!g.networkParts)
        {
            g.network = nullptr;
            continue;
        }
        // Glow wired from the network: on even if the material's emission weight was left at 0.
        if (((g.networkInputs >> 12) & 1u) && g.emissionWeight <= 0.0f)
            g.emissionWeight = 1;
        if (!mat.mnodeFile.empty() && g.networkDisplace != 0xff)
            std::fprintf(stderr, "MNode Sculpt: displacement on enabled meshes, scale %g cm, midlevel 0.5\n",
                         g.displacementScale);
    }
    if (materials.empty())
        materials.push_back(toGpu(Material{}, textures, graphs, scene.textureFolder, compiled.ops));
    // Mesh lights: their objects' materials become the light's surface (only emission).
    for (const Light& l : scene.lights)
    {
        if (l.type != LightType::Mesh)
            continue;
        const MeshLightSurface surface = meshLightSurface(scene, l);
        if (!(surface.area > 0.0f))
            continue;
        Material blank;
        blank.baseWeight = 0.0f;
        blank.specularWeight = 0.0f;
        GpuMaterial g = toGpu(blank, textures, graphs, scene.textureFolder, compiled.ops);
        // (Black: what the light gives is added where a ray meets it; see instanceLight.)
        for (uint32_t id : surface.materials)
            if (id < materials.size())
                materials[id] = g;
    }
    anyBeckmann = false;
    anyFullShading = false;
    customAovNames = scene.customAovs;
    for (const Material& mat : scene.materials)
    {
        anyBeckmann = anyBeckmann || mat.beckmann || mat.coatBeckmann || mat.ashikhmin || mat.coatAshikhmin;
        anyFullShading = anyFullShading || mat.diffuseRoughness != 0.0f || mat.ashikhmin || mat.coatAshikhmin ||
                         mat.specularCurve > 0.0f || mat.coatCurve > 0.0f || mat.metalFullColour || mat.shadowCatcher;
    }
    anyHair = false;
    for (const Material& mat : scene.materials)
        anyHair = anyHair || mat.hair;
    // Material blenders: everything as their base material (shadows, opacity), plus the layer
    // list and masks. The closest hit picks the material per hit.
    for (size_t i = 0; i < scene.materials.size(); ++i)
    {
        const Material& mat = scene.materials[i];
        if (mat.blendBase < 0)
            continue;
        if (size_t(mat.blendBase) >= scene.materials.size() || scene.materials[mat.blendBase].blendBase >= 0)
        {
            warnings.push_back("Material blender '" + mat.name + "': its base must be a plain material.");
            continue;
        }
        GpuMaterial g = materials[mat.blendBase];
        g.blendCount = 1;
        g.blendMaterial[0] = mat.blendBase;
        // How much light a material is expected to return (a rough guess from its plain values; a textured
        // colour counts as mid grey): the blender's pick leans towards the brighter ones by its square root.
        // BV_BLEND_PICK=0: plain pick by weight.
        auto pickOf = [&](const Material& x) {
            if (const char* e = std::getenv("BV_BLEND_PICK"); e && e[0] == '0')
                return 1.0f;
            auto lum = [](const Vec3& c, const TextureRef& t) {
                return t.connected() ? 0.5f : 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
            };
            const float base = lum(x.baseColor, x.baseColorTexture);
            const float sss = lum(x.subsurfaceColor, x.subsurfaceColorTexture);
            float est = x.baseWeight * base * (1.0f - x.subsurfaceWeight) + x.subsurfaceWeight * sss;
            est = est * (1.0f - x.metalness) + x.metalness * base;
            est = est * (1.0f - x.transmissionWeight) + x.transmissionWeight * 0.8f;
            est += 0.08f * x.specularWeight + 0.05f * x.coatWeight + (x.emissionWeight > 0.0f ? 1.0f : 0.0f);
            // Mostly see-through (an Add Shader's see-through part): what shows through counts as fairly bright.
            if (!x.opacityTexture.connected())
                est = est * x.opacity + (1.0f - x.opacity) * 0.8f;
            if (x.subsurfaceWeightTexture.connected() || x.metalnessTexture.connected())
                est = std::max(est, 0.5f);
            return std::sqrt(std::clamp(est, 0.04f, 1.0f));
        };
        g.blendPick[0] = pickOf(scene.materials[mat.blendBase]);
        g.blendMaskGraphs = 0;
        g.blendAdditive = 0;
        GpuTexRef* masks = &g.baseColorTex;
        for (size_t entry = 0; entry < mat.blendLayers.size(); ++entry)
        {
            const auto& [layer, mask] = mat.blendLayers[entry];
            if (g.blendCount >= 7 || layer >= scene.materials.size() || scene.materials[layer].blendBase >= 0)
                continue;
            if ((mat.blendAdditive >> entry) & 1u)
                g.blendAdditive |= 1u << (g.blendCount - 1);
            GpuTexRef r;
            if (mask.node >= 0)
            {
                TextureRef plain = mask;
                plain.node = -1;
                plain.path.clear();
                r = textures.reference(plain, false, scene.textureFolder);
                graphs.compile(mask, false, r);
                if (r.program >= 0)
                    g.blendMaskGraphs |= 1u << (g.blendCount - 1);
            }
            else
                r = textures.reference(mask, false, scene.textureFolder);
            masks[g.blendCount - 1] = r;
            g.blendPick[g.blendCount] = pickOf(scene.materials[layer]);
            g.blendMaterial[g.blendCount++] = int32_t(layer);
        }
        if (mat.blendShadowOpacity >= 0.0f) // an Add Shader: shadows see the sum's see-through parts
        {
            g.opacity = std::clamp(mat.blendShadowOpacity, 0.0f, 1.0f);
            g.opacityTex = GpuTexRef{};
            g.opacityTex.texture = -1;
            g.opacityTex.program = -1;
        }
        materials[i] = g;
    }
    materialBuffer.upload(materials.data(), materials.size());
    materialCount = uint32_t(materials.size());
    if (compiled.ops.empty())
        compiled.ops.push_back(GpuShaderOp{});
    if (compiled.table.empty())
        compiled.table.push_back(0.0f);
    materialSolid.assign(materials.size(), false);
    for (size_t i = 0; i < materials.size(); ++i)
        materialSolid[i] = materials[i].networkOpacity == 0xff &&
                           materials[i].opacity >= 1.0f && materials[i].opacityTex.texture < 0 &&
                           materials[i].opacityTex.program < 0 && !(materials[i].transmissionWeight > 0.0f);
    {
        auto cutout = [](const GpuMaterial& g) {
            return g.networkOpacity != 0xff || g.opacity < 1.0f ||
                   g.opacityTex.texture >= 0 || g.opacityTex.program >= 0;
        };
        bool any = false, inBlender = false;
        for (const GpuMaterial& g : materials)
        {
            any = any || cutout(g);
            if (g.blendCount > 0)
            {
                // (The any-hit sees a blender's base only; a cut-out layer must be decided per picked layer.)
                inBlender = inBlender || cutout(g);
                for (uint32_t k = 0; k < g.blendCount; ++k)
                    if (g.blendMaterial[k] >= 0 && size_t(g.blendMaterial[k]) < materials.size())
                        inBlender = inBlender || cutout(materials[size_t(g.blendMaterial[k])]);
            }
        }
        cutoutAnyHit = any && !inBlender && std::getenv("BV_CUTOUT_ANYHIT"); // off by default: measured no gain (ICE_Reflect, 2026-12-01)
    }
    // Which materials run node graphs in their closest hit (decides the hit program per geometry).
    materialGraphs.assign(materials.size(), false);
    materialVectorDisplacement.assign(materials.size(), 0);
    for (size_t i = 0; i < scene.materials.size() && i < materials.size(); ++i)
        materialVectorDisplacement[i] = scene.materials[i].displacementVector;
    for (size_t i = 0; i < materials.size(); ++i)
        materialGraphs[i] = materials[i].network || materials[i].graphInputs || materials[i].normalMapTex.program >= 0 ||
                            materials[i].bumpMapTex.program >= 0 || materials[i].blendCount > 0 ||
                            materials[i].aovStoreCount > 0; // (custom passes are written by the graph hit program)
    // The "Stores" closest hits also run Michelangelo networks (mnode): that code inside the ordinary graph programs
    // made every node-graph render 6% slower (measured), so only materials with a network (or a blender with one
    // among its layers) use them.
    materialStores.assign(materials.size(), false);
    for (size_t i = 0; i < materials.size(); ++i)
    {
        bool network = materials[i].network != nullptr;
        for (uint32_t k = 0; k < materials[i].blendCount; ++k)
            network = network || (size_t(materials[i].blendMaterial[k]) < materials.size() &&
                                  materials[materials[i].blendMaterial[k]].network != nullptr);
        materialStores[i] = materials[i].aovStoreCount > 0 || network;
    }
    graphsTrace = false;
    for (const GpuShaderOp& op : compiled.ops)
        graphsTrace = graphsTrace || op.op == OpOcclusion || op.op == OpCurvature || op.op == OpRoundCorners || op.op == OpFauxVolume;
    shaderOps.upload(compiled.ops.data(), compiled.ops.size());
    shaderTable.upload(compiled.table.data(), compiled.table.size());
    attributeNames = compiled.attributes;

    // Cryptomatte IDs per material.
    std::vector<float> ids;
    cryptoNames[CryptoMaterial].clear();
    for (size_t i = 0; i < materials.size(); ++i)
    {
        const std::string name = i < scene.materials.size() && !scene.materials[i].name.empty()
                                     ? scene.materials[i].name
                                     : "material" + std::to_string(i);
        const uint32_t b = cryptoBits(name);
        cryptoNames[CryptoMaterial][b] = name;
        ids.push_back(bitsToFloat(b));
    }
    materialCrypto.upload(ids.data(), ids.size());
}

// Per vertex / per sphere data of one geometry: the attribute sets the shader nodes read (in
// attribute-slot order) and motion. Buffers are kept in geometryData.
void Renderer::Impl::uploadPerElement(const std::vector<AttributeSet>& sets, const std::vector<Vec3>& motion, size_t count,
                                      HitGroupData& data)
{
    for (uint32_t k = 0; k < kMaxAttributes; ++k)
        data.attributes[k] = nullptr;
    for (size_t k = 0; k < attributeNames.size() && k < kMaxAttributes; ++k)
        for (const AttributeSet& a : sets)
            if (a.name == attributeNames[k] && a.values.size() == count)
            {
                DeviceBuffer b;
                b.upload(reinterpret_cast<const float4*>(a.values.data()), a.values.size());
                data.attributes[k] = b.as<float4>();
                geometryData.push_back(std::move(b));
                break;
            }
    data.motion = nullptr;
    if (motion.size() == count && count)
    {
        DeviceBuffer b;
        b.upload(reinterpret_cast<const float3*>(motion.data()), motion.size());
        data.motion = b.as<float3>();
        geometryData.push_back(std::move(b));
    }
}

// Displaces a mesh on the GPU (its material's displacement map along the vertex normals), then
// works out smooth normals for the new shape. Vertices split for uv seams move together and
// share their new normal (grouped by their original position and normal).
Mesh Renderer::Impl::displaceMesh(const Mesh& mesh)
{
    Mesh out = mesh;
    const size_t n = mesh.positions.size();
    DeviceBuffer pos, nrm, uv, result, params;
    pos.upload(reinterpret_cast<const float3*>(mesh.positions.data()), n);
    nrm.upload(reinterpret_cast<const float3*>(mesh.normals.data()), n);
    if (mesh.uvs.size() == n)
        uv.upload(reinterpret_cast<const float2*>(mesh.uvs.data()), n);
    result.alloc(n * sizeof(float3));
    LaunchParams lp = {};
    lp.materials = materialBuffer.as<GpuMaterial>();
    lp.shaderOps = shaderOps.as<GpuShaderOp>();
    lp.shaderTable = shaderTable.as<float>();
    lp.textureObjects = textures.deviceObjects();
    lp.textures = textures.deviceTextures();
    lp.udimMap = textures.deviceUdimMap();
    lp.renderInAcescg = renderInAcescg ? 1u : 0u;
    lp.displace.positions = pos.as<float3>();
    lp.displace.normals = nrm.as<float3>();
    lp.displace.uvs = uv.size() ? uv.as<float2>() : nullptr;
    lp.displace.out = result.as<float3>();
    lp.displace.count = uint32_t(n);
    lp.displace.material = mesh.materialId;
    lp.displace.scale = mesh.displacementScale;
    // Tangent-space vector displacement: each vertex's u direction, averaged from its triangles,
    // and whether v runs to its left or right (mirrored UVs).
    DeviceBuffer tangentBuffer;
    if (mesh.materialId < materialVectorDisplacement.size() && materialVectorDisplacement[mesh.materialId] == 2 &&
        mesh.uvs.size() == n)
    {
        std::vector<float3> tu(n, make_float3(0, 0, 0)), tv(n, make_float3(0, 0, 0));
        for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3)
        {
            const uint32_t a = mesh.indices[t], b = mesh.indices[t + 1], c = mesh.indices[t + 2];
            if (a >= n || b >= n || c >= n)
                continue;
            const auto P = [&](uint32_t v) { return make_float3(mesh.positions[v].x, mesh.positions[v].y, mesh.positions[v].z); };
            const float3 e1 = P(b) - P(a), e2 = P(c) - P(a);
            const float du1 = mesh.uvs[b].x - mesh.uvs[a].x, dv1 = mesh.uvs[b].y - mesh.uvs[a].y;
            const float du2 = mesh.uvs[c].x - mesh.uvs[a].x, dv2 = mesh.uvs[c].y - mesh.uvs[a].y;
            const float det = du1 * dv2 - du2 * dv1;
            if (std::fabs(det) < 1e-20f)
                continue;
            const float3 du = (e1 * dv2 - e2 * dv1) * (1.0f / det), dv = (e2 * du1 - e1 * du2) * (1.0f / det);
            for (uint32_t v : {a, b, c})
            {
                tu[v] = tu[v] + du;
                tv[v] = tv[v] + dv;
            }
        }
        std::vector<float4> tangents(n);
        for (size_t v = 0; v < n; ++v)
        {
            const float3 nn = make_float3(mesh.normals[v].x, mesh.normals[v].y, mesh.normals[v].z);
            const float side = dot(cross(nn, tu[v]), tv[v]) < 0.0f ? -1.0f : 1.0f;
            tangents[v] = make_float4(tu[v].x, tu[v].y, tu[v].z, side);
        }
        tangentBuffer.upload(tangents.data(), tangents.size());
        lp.displace.tangents = tangentBuffer.as<float4>();
    }
    params.upload(&lp, 1);
    const OptixShaderBindingTable table = sbt(Raygen::Displace);
    if (!graphStack)
        setStackSize(true, graphsTrace); // the displacement program runs node graphs
    BV_OPTIX(optixLaunch(pipeline, stream, params.d(), sizeof(LaunchParams), &table, uint32_t(n), 1, 1));
    BV_CUDA(cudaStreamSynchronize(stream));
    BV_CUDA(cudaMemcpy(out.positions.data(), result.as<void>(), n * sizeof(float3), cudaMemcpyDeviceToHost));

    if (mesh.autoBump)
        return out; // shading normals stay the smooth surface's; the material's bump adds the detail

    // Smooth normals of the displaced shape, shared by vertices that were one point before.
    std::map<std::array<float, 6>, uint32_t> group;
    std::vector<uint32_t> groupOf(n);
    for (size_t i = 0; i < n; ++i)
    {
        const Vec3 &p = mesh.positions[i], &q = mesh.normals[i];
        groupOf[i] = group.try_emplace({p.x, p.y, p.z, q.x, q.y, q.z}, uint32_t(group.size())).first->second;
    }
    std::vector<float3> sum(group.size(), make_float3(0, 0, 0));
    for (size_t t = 0; t + 2 < out.indices.size(); t += 3)
    {
        const uint32_t a = out.indices[t], b = out.indices[t + 1], c = out.indices[t + 2];
        const float3 pa = toF3(out.positions[a]), pb = toF3(out.positions[b]), pc = toF3(out.positions[c]);
        const float3 fn = cross(pb - pa, pc - pa); // length = twice the area: area-weighted
        for (uint32_t v : {a, b, c})
            sum[groupOf[v]] = sum[groupOf[v]] + fn;
    }
    for (size_t i = 0; i < n; ++i)
    {
        const float3 s = sum[groupOf[i]];
        const float l = length(s);
        if (l > 0.0f)
            out.normals[i] = {s.x / l, s.y / l, s.z / l};
    }
    return out;
}

// Per-instance user data (by attribute slot) and motion transforms.
void Renderer::Impl::uploadInstanceData(const Scene& scene)
{
    instanceAttributes.release();
    if (!attributeNames.empty())
    {
        std::vector<float4> values(scene.instances.size() * kMaxAttributes, make_float4(NAN, 0.0f, 0.0f, 0.0f));
        for (size_t i = 0; i < scene.instances.size(); ++i)
            for (const auto& [name, v] : scene.instances[i].userData)
                for (size_t k = 0; k < attributeNames.size(); ++k)
                    if (attributeNames[k] == name)
                        values[i * kMaxAttributes + k] = make_float4(v[0], v[1], v[2], v[3]);
        instanceAttributes.upload(values.data(), values.size());
    }

    instanceMotion.release();
    bool anyMotion = scene.cameraMotion;
    for (const Instance& inst : scene.instances)
        anyMotion = anyMotion || inst.hasMotion();
    for (const Mesh& mesh : scene.meshes)
        anyMotion = anyMotion || !mesh.motion.empty();
    for (const SphereSet& set : scene.sphereSets)
        anyMotion = anyMotion || !set.motion.empty();
    if (!anyMotion)
        return;
    std::vector<float4> rows;
    rows.reserve(scene.instances.size() * 6);
    for (const Instance& inst : scene.instances)
    {
        const Transform& a = inst.hasMotion() ? inst.motionStart : inst.transform;
        const Transform& b = inst.hasMotion() ? inst.motionEnd : inst.transform;
        for (const Transform* t : {&a, &b})
            for (int r = 0; r < 3; ++r)
                rows.push_back(make_float4((*t)[r * 4], (*t)[r * 4 + 1], (*t)[r * 4 + 2], (*t)[r * 4 + 3]));
    }
    instanceMotion.upload(rows.data(), rows.size());
}

// Lights. The first dome is the one used for the background and light sampling.
void Renderer::Impl::uploadLights(const Scene& scene)
{
    std::vector<GpuLight> gpuLights;
    lightPhotons.clear();
    lightPhotonIntensity.clear();
    std::vector<float3> meshTris;
    std::vector<float> meshCdf;
    std::vector<std::pair<size_t, int32_t>> meshLightOf; // scene light -> its place in gpuLights
    domeLight = -1;
    bool domeKept = false;
    for (const Light& l : scene.lights)
    {
        GpuLight g = toGpuLight(l);
        if (l.type == LightType::Dome)
        {
            if (domeLight >= 0)
            {
                warnings.push_back("More than one dome light: only '" + scene.lights[domeLight].name + "' is used.");
                continue;
            }
            if (l.texture.connected())
            {
                g.texture = textures.reference(l.texture, true, scene.textureFolder).texture;
                // The light distribution depends only on the image: rebuild it only for a new file
                // (big HDRIs take a moment to read; IPR changes intensity and rotation a lot).
                std::string key = l.texture.path + "|" + scene.textureFolder;
                {
                    // + the file's date and size, so an edited HDRI is read again.
                    std::error_code ec;
                    std::filesystem::path file(l.texture.path);
                    if (file.is_relative() && !scene.textureFolder.empty())
                        file = std::filesystem::path(scene.textureFolder) / file;
                    const auto size = std::filesystem::file_size(file, ec);
                    const auto time = std::filesystem::last_write_time(file, ec);
                    if (!ec)
                        key += "|" + std::to_string(size) + "@" + std::to_string(time.time_since_epoch().count());
                }
                if (g.texture >= 0 && key == domeCdfKey && domeWidth > 0)
                    domeKept = true;
                else
                {
                    ImageRGBA img;
                    const auto tDome = std::chrono::steady_clock::now();
                    if (g.texture >= 0 && textures.loadLinear(l.texture, scene.textureFolder, img))
                    {
                        buildDomeDistribution(img);
                        if (std::getenv("BV_TIMING"))
                            std::printf("BV_TIMING     dome distribution %ux%u %.2f s\n", img.width, img.height,
                                        std::chrono::duration<double>(std::chrono::steady_clock::now() - tDome).count());
                        domeCdfKey = key;
                        domeKept = true;
                    }
                    else
                        g.texture = -1;
                }
            }
            if (l.backPlate.connected())
            {
                g.backPlate = textures.reference(l.backPlate, true, scene.textureFolder).texture;
                // Not brightened by the camera's photographic exposure unless asked (Redshift's
                // Apply Camera Exposure Compensation, off by default).
                if (!l.backPlateCameraExposure && scene.camera.exposure > 0.0f)
                    g.backPlateScale /= scene.camera.exposure;
            }
            domeLight = int32_t(gpuLights.size());
        }
        else if ((l.type == LightType::Rect || l.type == LightType::Disk) && l.texture.connected())
            g.texture = textures.reference(l.texture, true, scene.textureFolder).texture; // softbox image
        else if (l.type == LightType::Mesh)
        {
            const MeshLightSurface surface = meshLightSurface(scene, l);
            if (!(surface.area > 0.0f))
            {
                warnings.push_back("Mesh light '" + l.name + "' has no mesh (or an empty one): it gives no light.");
                continue;
            }
            g.triFirst = uint32_t(meshTris.size() / 3);
            g.triCount = uint32_t(surface.tris.size() / 3);
            g.cdfFirst = uint32_t(meshCdf.size());
            g.area = surface.area;
            if (l.normalize)
                g.radiance = g.radiance * (1.0f / surface.area);
            meshLightOf.push_back({size_t(&l - scene.lights.data()), int32_t(gpuLights.size())});
            meshTris.insert(meshTris.end(), surface.tris.begin(), surface.tris.end());
            meshCdf.insert(meshCdf.end(), surface.cdf.begin(), surface.cdf.end());
        }
        lightPhotons.push_back(l.causticPhotons); // (every kind of light fires them)
        lightPhotonIntensity.push_back(l.causticIntensity);
        gpuLights.push_back(g);
    }
    // Glowing volumes: one light each (made by the volume upload). BV_NO_VOLUME_LIGHTS=1: none (test aid: rays then
    // find the glow by chance only).
    for (const auto& e : volumes.emitters())
    {
        if (std::getenv("BV_NO_VOLUME_LIGHTS"))
            break;
        GpuLight g = toGpuLight(Light{});
        g.type = LightVolume;
        g.visible = 0;
        g.radiance = make_float3(1.0f, 1.0f, 1.0f);
        g.triFirst = e.volume;
        g.triCount = e.count;
        g.cdfFirst = e.cdfFirst;
        g.texture = int32_t(e.cellFirst);
        g.radius = e.cellVolume;
        g.area = e.halfVoxel;
        lightPhotons.push_back(0u);
        lightPhotonIntensity.push_back(1.0f);
        gpuLights.push_back(g);
    }
    meshLights = !meshTris.empty();
    if (meshLights)
    {
        // Which instance is which light's surface (by the light's place in the uploaded list).
        std::vector<int32_t> owner(scene.instances.size(), -1);
        for (size_t k = 0; k < meshLightOf.size(); ++k)
            for (uint32_t index : scene.lights[meshLightOf[k].first].meshInstances)
                if (index < owner.size())
                    owner[index] = meshLightOf[k].second;
        instanceLight.upload(owner.data(), owner.size());
        lightTris.upload(meshTris.data(), meshTris.size());
        lightTriCdf.upload(meshCdf.data(), meshCdf.size());
    }
    if (!domeKept)
    {
        domeWidth = domeHeight = 0;
        domeRowCdf.release();
        domeColCdf.release();
        domeCdfKey.clear();
    }
    // Choosing which light to sample by how much each should give (lights.h lightPickWeight): GpuLight::pick is
    // the light's brightness in the units that function expects. Only for the light kinds it knows, and few
    // enough lights that weighing them all at every shading point stays cheap. BV_LIGHT_PICK=0: even choice.
    lightPick = gpuLights.size() >= 2 && gpuLights.size() <= 16;
    for (GpuLight& g : gpuLights)
    {
        const float lum = 0.2126f * g.radiance.x + 0.7152f * g.radiance.y + 0.0722f * g.radiance.z;
        switch (g.type)
        {
        case LightPoint: g.pick = g.radius > 0.0f ? lum * kPi * g.radius * g.radius : lum; break; // as an intensity
        case LightRect:
        case LightDisk: g.pick = lum * g.area; break;
        case LightDirectional: g.pick = lum; break;
        case LightDome: g.pick = lum * kPi * (g.texture >= 0 ? domeMeanLum : 1.0f); break;
        default: lightPick = false; break; // cylinder, mesh, glowing volume: even choice for the whole scene
        }
    }
    if (const char* e = std::getenv("BV_LIGHT_PICK"))
        lightPick = lightPick && e[0] != '0';
    lightBuffer.upload(gpuLights.data(), gpuLights.size());
    anyPhotonShadows = false;
    for (GpuLight& g : gpuLights)
    {
        anyPhotonShadows = anyPhotonShadows || (g.shadows & 2u);
        g.shadows &= 1u;
    }
    if (anyPhotonShadows)
        lightBufferNoPhotons.upload(gpuLights.data(), gpuLights.size());
    else
        lightBufferNoPhotons.release();
    lightCount = uint32_t(gpuLights.size());
}

void Renderer::setCamera(const Camera& camera)
{
    impl_->camera = camera;
    // A quick camera update (IPR) has no motion keys: the camera holds still until the next full read.
    impl_->cameraMotion = false;
    impl_->cameraStart = impl_->cameraEnd = camera;
}

void Renderer::updateShading(const Scene& scene)
{
    Impl& m = *impl_;
    BV_CUDA(cudaSetDevice(m.device));
    const uint32_t count = uint32_t(std::max<size_t>(scene.materials.size(), 1));
    if (!m.sceneHandle || count != m.materialCount)
        throw std::runtime_error("updateShading: the materials changed in number; the scene needs a full update.");
    m.camera = scene.camera;
    m.renderInAcescg = scene.renderInAcescg;
    m.textures.renderInAcescg = scene.renderInAcescg;
    m.warnings.clear();
    m.textures.warnings.clear();
    const std::vector<std::string> names = m.attributeNames;
    const std::vector<bool> graphs = m.materialGraphs;
    m.uploadMaterials(scene);
    if (m.attributeNames != names)
        throw std::runtime_error("updateShading: node graphs read different attributes; the scene needs a full update.");
    if (m.materialGraphs != graphs)
    {
        // A material gained or lost node graphs: switch its geometry's closest-hit program.
        bool anyGraphs = false;
        for (SbtRecord<HitGroupData>& rec : m.hostHitRecords)
        {
            const bool g = m.materialGraphs[rec.data.materialId];
            anyGraphs = anyGraphs || g;
            const GeomType type = rec.data.type;
            BV_OPTIX(optixSbtRecordPackHeader(m.hitGroupFor(type, rec.data.materialId), &rec));
        }
        m.hitRecords.upload(m.hostHitRecords.data(), m.hostHitRecords.size());
        if (anyGraphs != m.graphStack)
            m.setStackSize(anyGraphs, m.graphsTrace);
    }
    if (m.graphsTrace != m.traceStack || (m.anyNested || m.fullPrograms()) != m.nestedStack)
        m.setStackSize(m.graphStack, m.graphsTrace); // an occlusion/curvature node or hair came or went
    if (m.applySolidFlags(m.instancesHost))
    {
        // A material became see-through or solid: its objects' shadow handling changes (top level rebuilt).
        m.instanceBuffer.upload(m.instancesHost.data(), m.instancesHost.size());
        OptixBuildInput iasInput = {};
        iasInput.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        iasInput.instanceArray.instances = m.instanceBuffer.d();
        iasInput.instanceArray.numInstances = uint32_t(m.instancesHost.size());
        m.sceneHandle = m.buildAccel(iasInput, m.iasBuffer, false);
    }
    m.uploadLights(scene);
    m.textures.upload();
    m.warnings.insert(m.warnings.end(), m.textures.warnings.begin(), m.textures.warnings.end());
}

// A distribution over the HDRI proportional to brightness (times sin(latitude), since rows near
// the poles cover less of the sphere), so light sampling picks the bright parts: the sun in an
// HDRI, windows, softboxes. Built at up to 1024 pixels wide; fine for choosing directions.
void Renderer::Impl::buildDomeDistribution(const ImageRGBA& img)
{
    const uint32_t step = std::max(1u, (img.width + 1023) / 1024);
    const uint32_t w = std::max(1u, img.width / step), h = std::max(1u, img.height / step);
    std::vector<float> lum(size_t(w) * h);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
        {
            double sum = 0;
            for (uint32_t sy = 0; sy < step; ++sy)
                for (uint32_t sx = 0; sx < step; ++sx)
                {
                    const float* p = &img.pixels[(size_t(y * step + sy) * img.width + (x * step + sx)) * 4];
                    sum += 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
                }
            lum[size_t(y) * w + x] = float(std::max(sum / (step * step), 0.0));
        }
    // Each entry takes the brightest of its neighbours: the texture is read with bilinear
    // filtering, which spreads a small bright spot (an HDRI sun) half a pixel outwards. Without
    // this, bounce rays hitting that rim find bright light the distribution calls dim, and
    // throw fireflies.
    std::vector<float> f(size_t(w) * h);
    for (uint32_t y = 0; y < h; ++y)
    {
        const float sinTheta = std::sin(kPi * (y + 0.5f) / h);
        for (uint32_t x = 0; x < w; ++x)
        {
            float m = 0.0f;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                {
                    const int yy = std::clamp(int(y) + dy, 0, int(h) - 1);
                    const int xx = (int(x) + dx + int(w)) % int(w);
                    m = std::max(m, lum[size_t(yy) * w + xx]);
                }
            f[size_t(y) * w + x] = m * sinTheta;
        }
    }

    std::vector<float> rowCdf(h + 1, 0.0f), colCdf(size_t(h) * (w + 1), 0.0f);
    for (uint32_t y = 0; y < h; ++y)
    {
        float* c = &colCdf[size_t(y) * (w + 1)];
        double run = 0;
        for (uint32_t x = 0; x < w; ++x)
        {
            run += f[size_t(y) * w + x];
            c[x + 1] = float(run);
        }
        for (uint32_t x = 1; x <= w; ++x)
            c[x] = run > 0 ? float(c[x] / run) : float(x) / w;
        rowCdf[y + 1] = rowCdf[y] + float(run);
    }
    const float total = rowCdf[h];
    for (uint32_t y = 1; y <= h; ++y)
        rowCdf[y] = total > 0 ? rowCdf[y] / total : float(y) / h;

    domeRowCdf.upload(rowCdf.data(), rowCdf.size());
    domeColCdf.upload(colCdf.data(), colCdf.size());
    domeWidth = w;
    domeHeight = h;
    domeIntegral = total;
    {
        // Average brightness over the sphere (for choosing which light to sample).
        double sum = 0, weight = 0;
        for (uint32_t y = 0; y < h; ++y)
        {
            const double sinTheta = std::sin(kPi * (y + 0.5f) / h);
            for (uint32_t x = 0; x < w; ++x)
                sum += lum[size_t(y) * w + x] * sinTheta;
            weight += sinTheta * w;
        }
        domeMeanLum = weight > 0 ? float(sum / weight) : 1.0f;
    }
}

const std::vector<std::string>& Renderer::warnings() const { return impl_->warnings; }

void Renderer::currentBeauty(std::vector<float>& rgb) const
{
    const Impl& m = *impl_;
    const size_t pixels = size_t(m.width) * m.height;
    rgb.assign(pixels * 3, 0.0f);
    if (!pixels || m.beauty.size() < pixels * sizeof(float4))
        return;
    std::vector<float4> host(pixels);
    BV_CUDA(cudaMemcpy(host.data(), m.beauty.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < pixels; ++i)
    {
        const float inv = host[i].w > 0 ? 1.0f / host[i].w : 0.0f;
        rgb[i * 3 + 0] = host[i].x * inv;
        rgb[i * 3 + 1] = host[i].y * inv;
        rgb[i * 3 + 2] = host[i].z * inv;
    }
}

void Renderer::currentImage(std::vector<float>& rgba, uint32_t& width, uint32_t& height) const
{
    const Impl& m = *impl_;
    width = m.width;
    height = m.height;
    const size_t pixels = size_t(m.width) * m.height;
    rgba.assign(pixels * 4, 0.0f);
    if (!pixels || m.beauty.size() < pixels * sizeof(float4) || m.albedo.size() < pixels * sizeof(float4))
        return;
    BV_CUDA(cudaSetDevice(m.device));
    std::vector<float4> b(pixels), a(pixels);
    BV_CUDA(cudaMemcpy(b.data(), m.beauty.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
    BV_CUDA(cudaMemcpy(a.data(), m.albedo.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < pixels; ++i)
    {
        const float inv = b[i].w > 0 ? 1.0f / b[i].w : 0.0f;
        rgba[i * 4 + 0] = b[i].x * inv;
        rgba[i * 4 + 1] = b[i].y * inv;
        rgba[i * 4 + 2] = b[i].z * inv;
        rgba[i * 4 + 3] = a[i].w * inv;
    }
}

namespace
{
// Position of (x, y) along a Hilbert curve filling an n x n grid (n a power of two).
uint64_t hilbertIndex(uint32_t n, uint32_t x, uint32_t y)
{
    uint64_t d = 0;
    for (uint32_t s = n / 2; s > 0; s /= 2)
    {
        const uint32_t rx = (x & s) ? 1 : 0, ry = (y & s) ? 1 : 0;
        d += uint64_t(s) * s * ((3 * rx) ^ ry);
        if (ry == 0)
        {
            if (rx == 1)
            {
                x = s - 1 - x;
                y = s - 1 - y;
            }
            std::swap(x, y);
        }
    }
    return d;
}

// The buckets covering a w x h area at (x0, y0), in the order asked for.
std::vector<BucketSlot> bucketOrder(uint32_t x0, uint32_t y0, uint32_t w, uint32_t h, uint32_t bs,
                                    RenderSettings::BucketOrder kind)
{
    const uint32_t cols = (w + bs - 1) / bs, rows = (h + bs - 1) / bs;
    auto make = [&](uint32_t c, uint32_t r) {
        const uint32_t x = c * bs, y = r * bs;
        return BucketSlot{x0 + x, y0 + y, std::min(bs, w - x), std::min(bs, h - y), 0, 0};
    };
    std::vector<BucketSlot> out;
    out.reserve(size_t(cols) * rows);
    if (kind == RenderSettings::BucketOrder::Spiral)
    {
        // Square spiral out from the centre bucket: right, down, left, up, each leg growing.
        int c = int((cols - 1) / 2), r = int((rows - 1) / 2);
        const int dc[4] = {1, 0, -1, 0}, dr[4] = {0, 1, 0, -1};
        int dir = 0, leg = 1;
        const size_t total = size_t(cols) * rows;
        const size_t side = size_t(std::max(cols, rows)) + 2;
        size_t guard = 0;
        while (out.size() < total && guard < side * side * 2)
        {
            for (int twice = 0; twice < 2 && out.size() < total; ++twice)
            {
                for (int i = 0; i < leg && out.size() < total; ++i)
                {
                    if (c >= 0 && r >= 0 && c < int(cols) && r < int(rows))
                        out.push_back(make(uint32_t(c), uint32_t(r)));
                    c += dc[dir];
                    r += dr[dir];
                    ++guard;
                }
                dir = (dir + 1) % 4;
            }
            ++leg;
        }
        return out;
    }
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < cols; ++c)
            out.push_back(make(c, r));
    if (kind == RenderSettings::BucketOrder::Hilbert)
    {
        uint32_t n = 1;
        while (n < cols || n < rows)
            n *= 2;
        std::stable_sort(out.begin(), out.end(), [&](const BucketSlot& a, const BucketSlot& b) {
            return hilbertIndex(n, (a.x - x0) / bs, (a.y - y0) / bs) < hilbertIndex(n, (b.x - x0) / bs, (b.y - y0) / bs);
        });
    }
    return out;
}
} // namespace

// Photon caustics: fires each light's caustic photons at the casters, then sorts the stored ones into a hash
// grid (cells photonRadius wide) the path tracer gathers from. Fills lp's photon fields; false = no map.
bool Renderer::Impl::buildPhotonMap(LaunchParams& lp, const RenderSettings& settings)
{
    for (uint32_t l = 0; l < kPhotonLevels; ++l)
    {
        lp.photonCells[l] = nullptr;
        lp.photonIndex[l] = nullptr;
    }
    lp.photonsSorted = nullptr;
    lp.photonIrradiance = nullptr;
    photonsStored = 0;
    uint64_t total = 0;
    for (uint32_t n : lightPhotons)
        total += n;
    if (!settings.photonCaustics || settings.caustics || casterSphere.w <= 0.0f || total == 0 || !(settings.photonRadius > 0.0f))
        return false;
    const uint32_t capacity = uint32_t(std::min<uint64_t>(total, 16u << 20));
    photonBuffer.alloc(size_t(capacity) * sizeof(PhotonRecord));
    photonCountBuffer.alloc(sizeof(uint32_t));
    BV_CUDA(cudaMemset(photonCountBuffer.as<void>(), 0, sizeof(uint32_t)));
    LaunchParams pp = lp;
    pp.photons = photonBuffer.as<PhotonRecord>();
    pp.photonCount = photonCountBuffer.as<uint32_t>();
    pp.photonCapacity = capacity;
    pp.casterSphere = casterSphere;
    pp.photonMaxReflection = settings.photonMaxReflection;
    pp.photonMaxRefraction = settings.photonMaxRefraction;
    pp.photonMaxCombined = settings.photonMaxCombined;
    const OptixShaderBindingTable table = sbt(Raygen::Photons);
    DeviceBuffer paramsBuffer;
    for (uint32_t li = 0; li < lightPhotons.size(); ++li)
    {
        const uint32_t n = lightPhotons[li];
        if (!n)
            continue;
        pp.photonLight = li;
        pp.photonPower = lightPhotonIntensity[li] / float(n);
        paramsBuffer.upload(&pp, 1);
        BV_OPTIX(optixLaunch(pipeline, stream, paramsBuffer.d(), sizeof(LaunchParams), &table, n, 1, 1));
    }
    BV_CUDA(cudaStreamSynchronize(stream));
    uint32_t stored = 0;
    BV_CUDA(cudaMemcpy(&stored, photonCountBuffer.as<void>(), sizeof(uint32_t), cudaMemcpyDeviceToHost));
    stored = std::min(stored, capacity);
    photonsStored = stored;
    if (!stored)
        return false;
    std::vector<PhotonRecord> photons(stored);
    BV_CUDA(cudaMemcpy(photons.data(), photonBuffer.as<void>(), stored * sizeof(PhotonRecord), cudaMemcpyDeviceToHost));
    photonSorted.upload(photons.data(), photons.size());
    // One hash grid per level (cells photonRadius / 2^level wide): counting sort of photon indices by cell.
    uint32_t tableSize = 1;
    while (tableSize < 2 * stored)
        tableSize <<= 1;
    std::vector<uint32_t> cells(tableSize + 1), cellIndex(stored), order(stored), fill(tableSize);
    for (uint32_t level = 0; level < kPhotonLevels; ++level)
    {
        const float inv = float(1u << level) / settings.photonRadius;
        std::fill(cells.begin(), cells.end(), 0u);
        for (uint32_t i = 0; i < stored; ++i)
        {
            const PhotonRecord& r = photons[i];
            const int x = int(std::floor(r.position.x * inv)), y = int(std::floor(r.position.y * inv)),
                      z = int(std::floor(r.position.z * inv));
            cellIndex[i] = ((uint32_t(x) * 73856093u) ^ (uint32_t(y) * 19349663u) ^ (uint32_t(z) * 83492791u)) & (tableSize - 1);
            ++cells[cellIndex[i] + 1];
        }
        for (uint32_t h = 0; h < tableSize; ++h)
            cells[h + 1] += cells[h];
        std::copy(cells.begin(), cells.end() - 1, fill.begin());
        for (uint32_t i = 0; i < stored; ++i)
            order[fill[cellIndex[i]]++] = i;
        photonCellBuffer[level].upload(cells.data(), cells.size());
        photonIndexBuffer[level].upload(order.data(), order.size());
        lp.photonCells[level] = photonCellBuffer[level].as<uint32_t>();
        lp.photonIndex[level] = photonIndexBuffer[level].as<uint32_t>();
        lp.photonCellMask[level] = tableSize - 1;
    }
    lp.photonLevels = kPhotonLevels;
    float3 lo = make_float3(1e30f, 1e30f, 1e30f), hi = make_float3(-1e30f, -1e30f, -1e30f);
    for (const PhotonRecord& r : photons)
    {
        lo = make_float3(std::min(lo.x, r.position.x), std::min(lo.y, r.position.y), std::min(lo.z, r.position.z));
        hi = make_float3(std::max(hi.x, r.position.x), std::max(hi.y, r.position.y), std::max(hi.z, r.position.z));
    }
    lp.photonLo = lo;
    lp.photonHi = hi;
    lp.photonsSorted = photonSorted.as<PhotonRecord>();
    lp.photonRadius = settings.photonRadius;
    lp.photonGather = std::max(settings.photonGather, 1u);
    lp.photonStored = stored;
    if (settings.photonFastIrradiance)
    {
        photonIrradiance.alloc(size_t(stored) * sizeof(float4));
        LaunchParams ip = lp;
        ip.photonIrradiance = photonIrradiance.as<float4>();
        DeviceBuffer ipBuffer;
        ipBuffer.upload(&ip, 1);
        const OptixShaderBindingTable itable = sbt(Raygen::PhotonIrradiance);
        BV_OPTIX(optixLaunch(pipeline, stream, ipBuffer.d(), sizeof(LaunchParams), &itable, stored, 1, 1));
        BV_CUDA(cudaStreamSynchronize(stream));
        lp.photonIrradiance = ip.photonIrradiance;
    }
    return true;
}

RenderResult Renderer::render(const RenderSettings& settings, const std::function<bool(uint32_t, uint32_t)>& progress)
{
    Impl& m = *impl_;
    BV_CUDA(cudaSetDevice(m.device)); // may be called from a different thread than the one that made us
    if (!m.sceneHandle)
        throw std::runtime_error("render() called before setScene().");

    const uint32_t w = settings.width, h = settings.height;
    const size_t pixels = size_t(w) * h;
    std::unique_lock<std::mutex> buffersLock(m.bufferMutex); // until the buffers are set up
    m.width = w;
    m.height = h;

    DeviceBuffer& beauty = m.beauty;
    DeviceBuffer& albedo = m.albedo;
    DeviceBuffer& normal = m.normal;
    for (DeviceBuffer* b : {&beauty, &albedo, &normal})
    {
        b->alloc(pixels * sizeof(float4));
        BV_CUDA(cudaMemset(b->as<void>(), 0, b->size()));
    }

    // AOVs: one block of sums per AOV that's on.
    m.aovMask = settings.aovMask & ((1u << AovCount) - 1u);
    uint32_t aovCount = 0;
    for (uint32_t i = 0; i < AovCount; ++i)
        m.aovSlot[i] = (m.aovMask & (1u << i)) ? int32_t(aovCount++) : -1;
    if (aovCount)
    {
        m.aovBuffer.alloc(pixels * aovCount * sizeof(float4));
        BV_CUDA(cudaMemset(m.aovBuffer.as<void>(), 0, m.aovBuffer.size()));
    }
    else
        m.aovBuffer.release();
    m.cryptoMask = settings.cryptoMask & ((1u << CryptoTypeCount) - 1u);
    uint32_t cryptoCount = 0;
    for (uint32_t i = 0; i < CryptoTypeCount; ++i)
        m.cryptoSlot[i] = (m.cryptoMask & (1u << i)) ? int32_t(cryptoCount++) : -1;
    if (cryptoCount)
    {
        m.cryptoBuffer.alloc(pixels * cryptoCount * kCryptoSlots * sizeof(uint2));
        BV_CUDA(cudaMemset(m.cryptoBuffer.as<void>(), 0, m.cryptoBuffer.size()));
    }
    else
        m.cryptoBuffer.release();

    LaunchParams lp = {};
    lp.beauty = beauty.as<float4>();
    lp.albedo = albedo.as<float4>();
    lp.normal = normal.as<float4>();
    lp.width = w;
    lp.height = h;
    lp.maxDiffuse = settings.maxDiffuse;
    lp.maxReflection = settings.maxReflection;
    lp.maxRefraction = settings.maxRefraction;
    lp.maxTotal = std::max(settings.maxTotal, 1u);
    lp.maxCombined = settings.maxCombined;
    lp.maxTransparency = settings.maxTransparency;
    lp.cutoutAnyHit = m.cutoutAnyHit ? 1u : 0u;
    lp.keepRawNormals = std::getenv("BV_RAW_NORMALS") ? 1u : 0u;
    {
        // BV_SAMPLER=random: plain random numbers throughout (as before 2026-12-01); otherwise the pixel and lens
        // positions come from the low-discrepancy pattern (any patternDims > 0; see patternPair in pathtracer.cu).
        const char* sampler = std::getenv("BV_SAMPLER");
        const char* dims = std::getenv("BV_PATTERN_DIMS");
        lp.patternDims = sampler && std::string(sampler) == "random" ? 0u : dims ? uint32_t(std::max(0, std::atoi(dims))) : 16u;
    }
    lp.maxSubsurfaceSteps = settings.maxSubsurfaceSteps;
    lp.clampIndirect = settings.clampIndirect;
    lp.caustics = settings.caustics ? 1u : 0u;
    lp.textureSampling = settings.textureSampling;
    lp.nestedGap = std::max(settings.nestedGlassGap, 0.0f);
    lp.filterType = std::min(settings.filterType, uint32_t(FilterGauss));
    lp.filterSize = std::max(settings.filterSize, 0.01f);
    lp.aovs = aovCount ? m.aovBuffer.as<float4>() : nullptr;
    lp.aovMask = m.aovMask;
    std::copy(m.aovSlot, m.aovSlot + AovCount, lp.aovSlot);
    lp.crypto = cryptoCount ? m.cryptoBuffer.as<uint2>() : nullptr;
    lp.cryptoMask = m.cryptoMask;
    std::copy(m.cryptoSlot, m.cryptoSlot + CryptoTypeCount, lp.cryptoSlot);
    lp.materialCrypto = m.materialCrypto.as<float>();
    lp.instanceCrypto = m.instanceCrypto.as<float2>();
    lp.materials = m.materialBuffer.as<GpuMaterial>();
    lp.shaderOps = m.shaderOps.as<GpuShaderOp>();
    lp.shaderTable = m.shaderTable.as<float>();
    lp.instanceAttributes = m.instanceAttributes.size() ? m.instanceAttributes.as<float4>() : nullptr;
    lp.instanceMotion = m.instanceMotion.size() ? m.instanceMotion.as<float4>() : nullptr;
    lp.instanceFlags = m.instanceFlags.size() ? m.instanceFlags.as<uint32_t>() : nullptr;
    lp.instanceMatteAlpha = m.instanceMatteAlpha.size() ? m.instanceMatteAlpha.as<float>() : nullptr;
    lp.clipInfo = m.clipActive ? m.clipInfo.as<uint4>() : nullptr;
    lp.clipTable = m.clipActive ? m.clipTable.as<float>() : nullptr;
    lp.clipTrees = m.clipActive ? m.clipTrees.as<uint2>() : nullptr;
    lp.clipReceiverTrees = m.clipActive ? m.clipReceiverTrees.as<uint2>() : nullptr;
    lp.aoBright = toF3(settings.aoBright);
    lp.aoDark = toF3(settings.aoDark);
    lp.aoSpread = settings.aoSpread;
    lp.aoFalloff = settings.aoFalloff;
    lp.aoMaxDistance = settings.aoMaxDistance;
    lp.motionRaw = settings.motionRaw ? 1u : 0u;
    lp.motionMax = settings.motionMax;
    lp.ggxAlbedo = m.ggxAlbedoTable.as<float>();
    lp.anisoAlbedo = m.anisoAlbedoTable.as<float>();
    lp.glassAlbedo = m.glassAlbedoTable.as<float>();
    // Fitted to Redshift's classic-material SSS (2026-11-25, scratchpad ssscal: the shadow edge on a
    // slab, orthographic in both renderers): one exponential (no long tail), probes along the normal
    // only; a probe that finds no surface gives its light back where it came in.
    // (Bit 2 = such a probe loses its light instead: that matched Redshift on a thin tube under one
    // hard light, 0.196 against 0.200, but under the soft light of the first big artist scene it
    // took 19% of the red where Redshift's own SSS changes 1%. Bit 1 = probes along the surface too.)
    lp.sssLongShare = 0.0f;
    // 2026-11-30: probes along the surface are ON (bit 1), with the spread width 2.3 times what the slab fit gave
    // (kSssWider in the Maya translator). Fitted to an artist's back-lit scene (balls and a cube on a floor, dark red
    // shader, one light from behind; Redshift's own render): rims, cube edges and faces round the corner from
    // the light within ~10%, thick bodies dark. The flat-slab shadow edge still fits (within 0.012), because on a
    // flat surface the sideways probes find nothing and hand their light back where it went in.
    lp.sssSideProbes = (settings.subsurfaceInGi ? 0u : 4u) | 1u; // bit 4: subsurface in bounced light drawn as matte
    lp.sssThroughAmount = std::max(settings.subsurfaceThinAmount, 0.0f);
    lp.sssSpreadRatio = 1.0f / 2.3f;
    if (const char* e = std::getenv("BV_SSS_WIDER")) // (test knob: see kSssWider in the Maya translator)
        lp.sssSpreadRatio = 1.0f / std::max(float(std::atof(e)), 1e-3f);
    lp.sssThroughDepth = std::max(settings.subsurfaceThinDepth, 0.0f);
    if (settings.subsurfaceFast)
        lp.sssSideProbes |= 16u; // bit 16: everywhere (no scatter rays; the SSS pass is kept)
    if (const char* e = std::getenv("BV_SSS_TAIL")) // (tuning against Redshift; see CLAUDE.md)
        lp.sssLongShare = std::clamp(float(std::atof(e)), 0.0f, 1.0f);
    if (const char* e = std::getenv("BV_SSS_SIDE"))
        lp.sssSideProbes = uint32_t(std::atoi(e));
    lp.sheenAlbedo = m.sheenAlbedoTable.as<float>();
    lp.scene = m.sceneHandle;
    m.setCameraParams(lp, w, h);
    lp.cameraStart = lp.camera;
    lp.cameraEnd = lp.camera;
    if (m.cameraMotion)
    {
        m.cameraParams(m.cameraStart, lp.cameraStart, w, h);
        m.cameraParams(m.cameraEnd, lp.cameraEnd, w, h);
    }
    lp.textureObjects = m.textures.deviceObjects();
    lp.textures = m.textures.deviceTextures();
    lp.udimMap = m.textures.deviceUdimMap();
    lp.renderInAcescg = m.renderInAcescg ? 1u : 0u;
    lp.motionBlur = m.motionBlur ? 1u : 0u;
    lp.seed = settings.seed;
    lp.motionKeySpan = m.motionKeySpan;
    lp.lights = m.lightBuffer.as<GpuLight>();
    lp.lightCount = m.lightCount;
    lp.lightPick = m.lightPick ? 1u : 0u;
    lp.domeLight = m.domeLight;
    lp.lightTris = m.meshLights ? m.lightTris.as<float3>() : nullptr;
    lp.lightTriCdf = m.meshLights ? m.lightTriCdf.as<float>() : nullptr;
    lp.instanceLight = m.meshLights ? m.instanceLight.as<int32_t>() : nullptr;
    lp.domeRowCdf = m.domeRowCdf.as<float>();
    lp.domeColCdf = m.domeColCdf.as<float>();
    lp.domeWidth = m.domeWidth;
    lp.domeHeight = m.domeHeight;
    lp.domeIntegral = m.domeIntegral;
    lp.volumes = m.volumes.device();
    lp.volumeCount = m.volumes.count();
    lp.maxVolume = settings.maxVolume;
    lp.volumeEmitCdf = m.volumes.emitCdf();
    lp.volumeEmitCells = m.volumes.emitCells();
    lp.volumeLightCount = std::getenv("BV_NO_VOLUME_LIGHTS") ? 0u : uint32_t(m.volumes.emitters().size());

    // Render region (clamped to the image); the launch covers only that part.
    uint32_t launchW = w, launchH = h;
    if (settings.regionX1 > settings.regionX0 && settings.regionY1 > settings.regionY0)
    {
        const uint32_t x0 = std::min(settings.regionX0, w - 1), y0 = std::min(settings.regionY0, h - 1);
        const uint32_t x1 = std::clamp(settings.regionX1, x0 + 1, w), y1 = std::clamp(settings.regionY1, y0 + 1, h);
        lp.regionX = x0;
        lp.regionY = y0;
        launchW = x1 - x0;
        launchH = y1 - y0;
    }
    if (m.objectIds.size() < pixels * sizeof(float))
        m.objectIds.alloc(pixels * sizeof(float));
    // (A region render keeps the IDs outside it.)
    if (m.objectCover.size() < pixels * sizeof(float4))
    {
        m.objectCover.alloc(pixels * sizeof(float4));
        BV_CUDA(cudaMemset(m.objectCover.as<void>(), 0, pixels * sizeof(float4)));
    }
    if (!lp.regionX && !lp.regionY && launchW == w && launchH == h)
    {
        BV_CUDA(cudaMemset(m.objectIds.as<void>(), 0, pixels * sizeof(float)));
        BV_CUDA(cudaMemset(m.objectCover.as<void>(), 0, pixels * sizeof(float4)));
    }
    lp.objectIds = m.objectIds.as<float>();
    lp.objectCover = m.objectCover.as<float4>();
    {
        const auto t0 = std::chrono::steady_clock::now();
        m.photonMap = m.buildPhotonMap(lp, settings);
        if (!m.photonMap && m.anyPhotonShadows)
            lp.lights = m.lightBufferNoPhotons.as<GpuLight>();
        // The path tracers that gather photons need the bigger stack (as nested glass / hair).
        if ((m.anyNested || m.fullPrograms()) != m.nestedStack)
            m.setStackSize(m.graphStack, m.traceStack);
        if (m.photonMap && std::getenv("BV_TIMING"))
            std::printf("BV_TIMING photon map: %u photons stored, %.3f s\n", m.photonsStored,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    m.lastParams = lp;
    m.haveParams = true;
    buffersLock.unlock();

    const bool aovProgram = aovCount || cryptoCount;
    const bool guides = (m.aovMask & ((1u << AovReflStrength) | (1u << AovRefrDepth) | (1u << AovRefrVector))) != 0;
    const bool nested = m.anyNested && settings.nestedGlass;
    // (Scenes with hair run the hair programs: they hold Beckmann, the guides and nested glass too. Nested
    // glass can't be switched off in them.)
    const OptixShaderBindingTable sbt =
        m.fullPrograms() ? m.sbt(aovProgram ? Impl::Raygen::RenderAovHair : Impl::Raygen::RenderHair) :
        nested ? m.sbt(aovProgram ? Impl::Raygen::RenderAovNested : Impl::Raygen::RenderNested) :
        m.sbt(m.anyBeckmann ? (guides ? Impl::Raygen::RenderGuidesBeck : aovProgram ? Impl::Raygen::RenderAovBeck
                                                                                     : Impl::Raygen::RenderBeck)
                            : (guides ? Impl::Raygen::RenderGuides : aovProgram ? Impl::Raygen::RenderAov
                                                                                 : Impl::Raygen::Render));
    DeviceBuffer paramsBuffer;
    paramsBuffer.alloc(sizeof(LaunchParams));

    const auto start = std::chrono::steady_clock::now();
    const uint32_t perLaunch = settings.samplesPerLaunch ? settings.samplesPerLaunch : 1;
    DeviceBuffer networkSamples;
    // Subpixel reuse is approximate. Keep it opt-in and reserve at least
    // half of free device memory for the rest of the frame.
    if (const char* grid = std::getenv("BV_MNODE_CACHE"); grid && !m.networks.empty() &&
        !lp.motionBlur && !lp.camera.lensRadius && !std::getenv("BV_MNODE_FILTER"))
    {
        const unsigned side = std::clamp(std::atoi(grid), 0, 16);
        const size_t bytes = size_t(pixels) * side * side * sizeof(NetworkSample);
        size_t available, total;
        BV_CUDA(cudaMemGetInfo(&available, &total));
        if (side && settings.samples > side * side && bytes <= available / 2)
        {
            networkSamples.alloc(bytes);
            BV_CUDA(cudaMemset(networkSamples.as<void>(), 0, bytes));
            lp.networkSamples = networkSamples.as<NetworkSample>();
            lp.networkGrid = side;
            lp.networkOneTap = std::getenv("BV_MNODE_ONE_TAP") != nullptr;
        }
    }
    m.denoiseEngine = settings.denoiseEngine;
    m.oidnQuality = settings.oidnQuality;
    m.nlm.lumaStrength = settings.nlmLumaStrength;
    m.nlm.chromaStrength = settings.nlmChromaStrength;
    m.nlm.searchRadius = settings.nlmSearchRadius;

    // Bucket rendering: the buckets in order, worked on a few at a time (one 128 x 128 bucket
    // alone would leave most of a big GPU idle). Each launch gives every active bucket a few
    // more samples; a bucket that's done (all samples, or every pixel clean enough) makes room
    // for the next one, so the buckets stream through like Redshift's.
    const uint32_t bs = std::max(settings.bucketSize, 16u);
    const std::vector<BucketSlot> order =
        settings.bucket ? bucketOrder(lp.regionX, lp.regionY, launchW, launchH, bs, settings.bucketOrder)
                        : std::vector<BucketSlot>{};
    // (How many pixels are worked on at once: BV_BUCKET_POOL=<side>, as side x side pixels. Test aid.)
    uint32_t poolSide = 1024u; // (measured on an RTX 5080, 1080p: 384 -> 1024 = 5% faster, 2048 no better)
    if (const char* e = std::getenv("BV_BUCKET_POOL"))
        poolSide = uint32_t(std::clamp(std::atoi(e), 64, 8192));
    const uint32_t slotCount =
        settings.bucket ? std::clamp((poolSide * poolSide) / (bs * bs), 1u, uint32_t(order.size())) : 1u;

    // Adaptive sampling buffers (one "still working" counter per bucket slot).
    DeviceBuffer sumL2, active, slotsBuffer;
    const bool adaptive = settings.adaptive && settings.minSamples < settings.samples;
    if (adaptive)
    {
        sumL2.alloc(pixels * sizeof(float));
        BV_CUDA(cudaMemset(sumL2.as<void>(), 0, sumL2.size()));
        active.alloc(slotCount * sizeof(uint32_t));
        lp.adaptiveSumL2 = sumL2.as<float>();
        lp.adaptiveActive = active.as<uint32_t>();
        lp.adaptiveMin = std::max(settings.minSamples, 1u);
        lp.adaptiveThreshold = std::max(settings.adaptiveThreshold, 1e-5f);
    }

    // Learned light choice: per 8 x 8 pixel tile, what sampling each light has returned so far (see lights.h).
    // The GPU adds to one copy during a launch and reads the other; they are made equal between launches.
    // BV_LIGHT_LEARN=0: off.
    DeviceBuffer lightStats, lightStatsNew;
    {
        const char* e = std::getenv("BV_LIGHT_LEARN");
        if (m.lightPick && m.lightCount <= kLightStatsStride && !(e && e[0] == '0'))
        {
            const uint32_t tilesX = (w + (1u << kLightTileShift) - 1) >> kLightTileShift;
            const uint32_t tilesY = (h + (1u << kLightTileShift) - 1) >> kLightTileShift;
            const size_t bytes = size_t(tilesX) * tilesY * kLightStatsStride * sizeof(float);
            lightStats.alloc(bytes);
            lightStatsNew.alloc(bytes);
            BV_CUDA(cudaMemset(lightStats.as<void>(), 0, bytes));
            BV_CUDA(cudaMemset(lightStatsNew.as<void>(), 0, bytes));
            lp.lightStats = lightStats.as<float>();
            lp.lightStatsNew = lightStatsNew.as<float>();
            lp.lightTilesX = tilesX;
        }
    }
    auto shareLightStats = [&]() {
        if (lp.lightStats)
            BV_CUDA(cudaMemcpyAsync(lightStats.as<void>(), lightStatsNew.as<void>(), lightStats.size(),
                                    cudaMemcpyDeviceToDevice, m.stream));
    };

    bool stopped = false;
    if (!settings.bucket)
    {
        uint32_t done = 0;
        while (done < settings.samples)
        {
            lp.sampleOffset = done;
            lp.samplesPerLaunch = std::min(perLaunch, settings.samples - done);
            if (adaptive)
                BV_CUDA(cudaMemsetAsync(active.as<void>(), 0, sizeof(uint32_t), m.stream));
            BV_CUDA(cudaMemcpyAsync(paramsBuffer.as<void>(), &lp, sizeof(lp), cudaMemcpyHostToDevice, m.stream));
            BV_OPTIX(optixLaunch(m.pipeline, m.stream, paramsBuffer.d(), sizeof(lp), &sbt, launchW, launchH, 1));
            shareLightStats();
            BV_CUDA(cudaStreamSynchronize(m.stream));
            done += lp.samplesPerLaunch;
            bool finished = false;
            if (adaptive && done > lp.adaptiveMin)
            {
                uint32_t stillGoing = 0;
                BV_CUDA(cudaMemcpy(&stillGoing, active.as<void>(), sizeof(uint32_t), cudaMemcpyDeviceToHost));
                finished = stillGoing == 0;
            }
            if (progress && !progress(finished ? settings.samples : done, settings.samples))
                break;
            if (finished)
                break;
        }
    }
    else
    {
        slotsBuffer.alloc(slotCount * sizeof(BucketSlot));
        lp.buckets = slotsBuffer.as<BucketSlot>();
        std::vector<BucketSlot> slots(slotCount, BucketSlot{0, 0, 0, 0, 0, 0});
        std::vector<uint32_t> stillGoing(slotCount, 0);
        size_t next = 0, finishedCount = 0;
        auto fill = [&]() {
            for (BucketSlot& s : slots)
                if (s.w == 0 && next < order.size())
                    s = order[next++];
        };
        fill();
        m.activeBoxes.clear();
        while (finishedCount < order.size())
        {
            uint32_t largest = 0;
            for (BucketSlot& s : slots)
            {
                s.samples = s.w ? std::min(perLaunch, settings.samples - s.sampleOffset) : 0;
                largest = std::max(largest, s.w);
            }
            m.activeBoxes.clear();
            for (const BucketSlot& s : slots)
                if (s.w)
                    m.activeBoxes.insert(m.activeBoxes.end(), {s.x, s.y, s.x + s.w, s.y + s.h});
            if (adaptive)
                BV_CUDA(cudaMemsetAsync(active.as<void>(), 0, slotCount * sizeof(uint32_t), m.stream));
            BV_CUDA(cudaMemcpyAsync(slotsBuffer.as<void>(), slots.data(), slotCount * sizeof(BucketSlot),
                                    cudaMemcpyHostToDevice, m.stream));
            BV_CUDA(cudaMemcpyAsync(paramsBuffer.as<void>(), &lp, sizeof(lp), cudaMemcpyHostToDevice, m.stream));
            BV_OPTIX(optixLaunch(m.pipeline, m.stream, paramsBuffer.d(), sizeof(lp), &sbt, largest, bs, slotCount));
            shareLightStats();
            if (adaptive)
                BV_CUDA(cudaMemcpyAsync(stillGoing.data(), active.as<void>(), slotCount * sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, m.stream));
            BV_CUDA(cudaStreamSynchronize(m.stream));

            // Progress in "samples of the whole image": finished buckets count whole, the
            // active ones by their share of the samples.
            double fraction = double(finishedCount);
            for (size_t i = 0; i < slots.size(); ++i)
            {
                BucketSlot& s = slots[i];
                if (!s.w)
                    continue;
                s.sampleOffset += s.samples;
                const bool clean = adaptive && s.sampleOffset > lp.adaptiveMin && stillGoing[i] == 0;
                if (clean || s.sampleOffset >= settings.samples)
                {
                    s = BucketSlot{0, 0, 0, 0, 0, 0};
                    ++finishedCount;
                    fraction += 1.0;
                }
                else
                    fraction += double(s.sampleOffset) / settings.samples;
            }
            fill();
            const double share = fraction / double(order.size());
            if (progress && !progress(uint32_t(std::min(share, 1.0) * settings.samples + 0.5), settings.samples))
            {
                stopped = true;
                break;
            }
        }
        m.activeBoxes.clear();
        lp.buckets = nullptr;
    }
    (void)stopped;
    m.lastParams.adaptiveSumL2 = nullptr; // (freed with this call)
    m.lastParams.adaptiveActive = nullptr;
    m.lastParams.buckets = nullptr;
    m.lastParams.lightStats = nullptr;
    m.lastParams.lightStatsNew = nullptr;
    return finishRender(start, w, h);
}

void Renderer::setDenoiser(RenderSettings::DenoiseEngine engine, int oidnQuality, float nlmLuma, float nlmChroma,
                           int nlmRadius)
{
    impl_->denoiseEngine = engine;
    impl_->oidnQuality = oidnQuality;
    impl_->nlm.lumaStrength = nlmLuma;
    impl_->nlm.chromaStrength = nlmChroma;
    impl_->nlm.searchRadius = nlmRadius;
}

bool Renderer::postFx(const PostFxSettings& settings, const float* beauty, uint32_t width, uint32_t height,
                      std::vector<float>& out, bool motionRaw, float motionMax)
{
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lock(m.bufferMutex);
    const size_t pixels = size_t(width) * height;
    if (width != m.width || height != m.height || !pixels || m.beauty.size() < pixels * sizeof(float4))
        return false;
    BV_CUDA(cudaSetDevice(m.device));
    if (!m.post)
    {
        m.post = std::make_unique<PostFxGpu>();
        BV_CUDA(cudaStreamCreateWithFlags(&m.postStream, cudaStreamNonBlocking));
    }
    if (m.postIn.size() < pixels * sizeof(float4))
    {
        m.postIn.alloc(pixels * sizeof(float4));
        m.postOut.alloc(pixels * sizeof(float4));
    }
    BV_CUDA(cudaMemcpyAsync(m.postIn.as<void>(), beauty, pixels * sizeof(float4), cudaMemcpyHostToDevice, m.postStream));
    PostGpuInputs in;
    in.width = int(width);
    in.height = int(height);
    in.beauty = m.postIn.as<float4>();
    in.counts = m.beauty.as<float4>();
    in.motionRaw = motionRaw;
    in.motionMax = motionMax;
    for (const AovInfo& a : aovList())
        if ((m.aovMask & (1u << a.id)) && m.aovSlot[a.id] >= 0 &&
            m.aovBuffer.size() >= (size_t(m.aovSlot[a.id]) + 1) * pixels * sizeof(float4))
            in.passes[a.key] = {m.aovBuffer.as<float4>() + size_t(m.aovSlot[a.id]) * pixels, a.channels == 1,
                                aovRatioChannel(a.id) == 1};
    // Always there (no pass needed): normals and depth from the denoiser's normal buffer.
    in.normals = m.normal.as<float4>();
    in.cover = m.albedo.as<float4>();
    in.objectIds = m.objectIds.size() >= pixels * sizeof(float) ? m.objectIds.as<float>() : nullptr;
    in.objectCover = m.objectCover.size() >= pixels * sizeof(float4) ? m.objectCover.as<float4>() : nullptr;
    // Post FX groups name their objects: the IDs those have in this scene.
    for (const auto& [group, names] : settings.groups)
    {
        std::vector<float>& ids = in.groupIds[group];
        for (size_t i = 0; i < m.instanceNames.size(); ++i)
            if (std::find(names.begin(), names.end(), m.instanceNames[i]) != names.end())
                ids.push_back(float(i + 1));
    }
    in.camRight = normalize(m.lastParams.camera.right);
    in.camUp = normalize(m.lastParams.camera.up);
    m.post->run(settings, in, m.postOut.as<float4>(), m.postStream);
    out.resize(pixels * 4);
    BV_CUDA(cudaMemcpyAsync(out.data(), m.postOut.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost, m.postStream));
    BV_CUDA(cudaStreamSynchronize(m.postStream));
    return true;
}

bool Renderer::objectIdImage(std::vector<float>& ids) const
{
    const Impl& m = *impl_;
    const size_t pixels = size_t(m.width) * m.height;
    if (!pixels || m.objectIds.size() < pixels * sizeof(float))
        return false;
    ids.resize(pixels);
    BV_CUDA(cudaSetDevice(m.device));
    BV_CUDA(cudaMemcpy(ids.data(), m.objectIds.as<float>(), pixels * sizeof(float), cudaMemcpyDeviceToHost));
    return true;
}

std::vector<uint32_t> Renderer::objectIdsNamed(const std::vector<std::string>& names) const
{
    const Impl& m = *impl_;
    std::vector<uint32_t> ids;
    for (size_t i = 0; i < m.instanceNames.size(); ++i)
        if (std::find(names.begin(), names.end(), m.instanceNames[i]) != names.end())
            ids.push_back(uint32_t(i + 1));
    return ids;
}

std::string Renderer::objectAt(uint32_t x, uint32_t y) const
{
    const Impl& m = *impl_;
    const size_t pixels = size_t(m.width) * m.height;
    if (x >= m.width || y >= m.height || m.objectIds.size() < pixels * sizeof(float))
        return {};
    float id = 0.0f;
    BV_CUDA(cudaSetDevice(m.device));
    BV_CUDA(cudaMemcpy(&id, m.objectIds.as<float>() + size_t(y) * m.width + x, sizeof(float), cudaMemcpyDeviceToHost));
    const size_t index = size_t(id + 0.5f);
    return index >= 1 && index <= m.instanceNames.size() ? m.instanceNames[index - 1] : std::string();
}

bool Renderer::aovPixel(uint32_t id, uint32_t x, uint32_t y, float rgba[4]) const
{
    const Impl& m = *impl_;
    const size_t pixels = size_t(m.width) * m.height;
    if (id >= AovCount || !(m.aovMask & (1u << id)) || m.aovSlot[id] < 0 || x >= m.width || y >= m.height)
        return false;
    const size_t i = size_t(y) * m.width + x;
    float4 b, v;
    BV_CUDA(cudaSetDevice(m.device));
    BV_CUDA(cudaMemcpy(&b, m.beauty.as<float4>() + i, sizeof(float4), cudaMemcpyDeviceToHost));
    BV_CUDA(cudaMemcpy(&v, m.aovBuffer.as<float4>() + size_t(m.aovSlot[id]) * pixels + i, sizeof(float4),
                       cudaMemcpyDeviceToHost));
    const float inv = b.w > 0 ? 1.0f / b.w : 0.0f;
    rgba[0] = v.x * inv;
    rgba[1] = v.y * inv;
    rgba[2] = v.z * inv;
    rgba[3] = 1.0f;
    return true;
}

std::string Renderer::denoiserUsed() const
{
    return impl_->denoiserUsed;
}

std::vector<uint32_t> Renderer::activeBuckets() const
{
    return impl_->activeBoxes;
}

void Renderer::Impl::setCameraParams(LaunchParams& lp, uint32_t w, uint32_t h) const
{
    cameraParams(camera, lp.camera, w, h);
}

void Renderer::Impl::cameraParams(const Camera& c, GpuCamera& out, uint32_t w, uint32_t h) const
{
    // Camera from Maya-style settings. Scene units are centimetres; film sizes are millimetres.
    {
        const float3 pos = toF3(c.position);
        const float3 toTarget = toF3(c.target) - pos;
        const float3 fwd = normalize(toTarget);
        const float3 right = normalize(cross(fwd, toF3(c.up)));
        const float3 up = cross(right, fwd);
        const float focus = c.focusDistance > 0 ? c.focusDistance : length(toTarget);
        const float halfWidth = focus * (c.horizontalFilmApertureMm * 0.5f) / c.focalLengthMm;
        const float halfHeight = halfWidth * float(h) / float(w);
        out.position = pos;
        out.forward = fwd * focus;
        out.right = right * halfWidth;
        out.up = up * halfHeight;
        out.lensRadius = c.fStop > 0 ? (c.focalLengthMm / c.fStop) * 0.5f * 0.1f : 0.0f; // mm -> cm
        out.bladeCount = c.bladeCount >= 3 ? c.bladeCount : 0u;
        out.bladeAngle = c.bladeAngle * 0.017453292f;
        out.exposure = c.exposure > 0.0f ? c.exposure : 1.0f;
        out.vignetting = std::clamp(c.vignetting, 0.0f, 1.0f);
        out.orthographic = 0;
        if (c.orthographicWidth > 0.0f)
        {
            out.orthographic = 1;
            out.right = right * (0.5f * c.orthographicWidth);
            out.up = up * (0.5f * c.orthographicWidth * float(h) / float(w));
            out.lensRadius = 0.0f;
            out.vignetting = 0.0f;
        }
    }
}

OptixShaderBindingTable Renderer::Impl::sbt(Raygen raygen) const
{
    OptixShaderBindingTable t = {};
    t.raygenRecord = raygen == Raygen::Resolve     ? resolveRecord.d()
                     : raygen == Raygen::RenderAov ? aovRaygenRecord.d()
                     : raygen == Raygen::Displace  ? displaceRecord.d()
                     : raygen == Raygen::RenderBeck    ? beckRecord.d()
                     : raygen == Raygen::RenderAovBeck ? aovBeckRecord.d()
                     : raygen == Raygen::RenderGuides     ? guidesRecord.d()
                     : raygen == Raygen::RenderGuidesBeck ? guidesBeckRecord.d()
                     : raygen == Raygen::RenderNested     ? nestedRecord.d()
                     : raygen == Raygen::RenderAovNested  ? aovNestedRecord.d()
                     : raygen == Raygen::RenderHair       ? hairRecord.d()
                     : raygen == Raygen::RenderAovHair    ? aovHairRecord.d()
                     : raygen == Raygen::Photons          ? photonRecord.d()
                     : raygen == Raygen::PhotonIrradiance ? photonIrradianceRecord.d()
                                                   : raygenRecord.d();
    t.missRecordBase = missRecords.d();
    t.missRecordStrideInBytes = sizeof(SbtRecord<EmptyData>);
    t.missRecordCount = 2;
    t.hitgroupRecordBase = hitRecords.d();
    t.hitgroupRecordStrideInBytes = sizeof(SbtRecord<HitGroupData>);
    t.hitgroupRecordCount = hitRecordCount;
    t.callablesRecordBase = callableRecords.d();
    t.callablesRecordStrideInBytes = sizeof(SbtRecord<EmptyData>);
    t.callablesRecordCount = 2 + unsigned(specialGroups.size());
    return t;
}

RenderResult Renderer::finishRender(std::chrono::steady_clock::time_point start, uint32_t w, uint32_t h)
{
    Impl& m = *impl_;
    const size_t pixels = size_t(w) * h;
    DeviceBuffer& beauty = m.beauty;
    DeviceBuffer& albedo = m.albedo;
    DeviceBuffer& normal = m.normal;

    RenderResult result;
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result.sceneBuildSeconds = m.sceneBuildSeconds;
    result.sceneMemoryMb = double(m.memFreeStart > m.memFreeEnd ? m.memFreeStart - m.memFreeEnd : 0) / (1024.0 * 1024.0);
    result.sceneMemoryPeakMb = double(m.memFreeStart > m.memFreeLowest ? m.memFreeStart - m.memFreeLowest : 0) / (1024.0 * 1024.0);
    m.noteMemory(); // (the frame's buffers are still held)
    result.gpuPeakMb = gpuMemoryPeakMb();
    result.width = w;
    result.height = h;

    std::vector<float4> host(pixels);
    auto download = [&](const DeviceBuffer& src, std::vector<float>& dst) {
        BV_CUDA(cudaMemcpy(host.data(), src.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
        dst.resize(pixels * 3);
        for (size_t i = 0; i < pixels; ++i)
        {
            const float inv = host[i].w > 0 ? 1.0f / host[i].w : 0.0f;
            dst[i * 3 + 0] = host[i].x * inv;
            dst[i * 3 + 1] = host[i].y * inv;
            dst[i * 3 + 2] = host[i].z * inv;
        }
    };
    download(beauty, result.beauty);
    {
        // Normals: averaged over the beauty's sample count (the normal buffer's 4th value is depth).
        std::vector<float4> c(pixels), nrm(pixels);
        BV_CUDA(cudaMemcpy(c.data(), beauty.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
        BV_CUDA(cudaMemcpy(nrm.data(), normal.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
        result.normal.resize(pixels * 3);
        for (size_t i = 0; i < pixels; ++i)
        {
            const float inv = c[i].w > 0 ? 1.0f / c[i].w : 0.0f;
            result.normal[i * 3 + 0] = nrm[i].x * inv;
            result.normal[i * 3 + 1] = nrm[i].y * inv;
            result.normal[i * 3 + 2] = nrm[i].z * inv;
        }
    }
    // Albedo: averaged over the beauty's sample count (its own 4th value is alpha).
    std::vector<float4> counts(pixels);
    BV_CUDA(cudaMemcpy(counts.data(), beauty.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
    BV_CUDA(cudaMemcpy(host.data(), albedo.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
    result.albedo.resize(pixels * 3);
    result.alpha.resize(pixels);
    for (size_t i = 0; i < pixels; ++i)
    {
        const float inv = counts[i].w > 0 ? 1.0f / counts[i].w : 0.0f;
        result.albedo[i * 3 + 0] = host[i].x * inv;
        result.albedo[i * 3 + 1] = host[i].y * inv;
        result.albedo[i * 3 + 2] = host[i].z * inv;
        result.alpha[i] = host[i].w * inv;
    }
    {
        double total = 0;
        for (size_t i = 0; i < pixels; ++i)
            total += counts[i].w;
        result.averageSamples = pixels ? total / double(pixels) : 0.0;
    }

    // AOVs: averaged over the sample count like the beauty.
    for (const AovInfo& info : aovList())
    {
        const int32_t slot = m.aovSlot[info.id];
        if (!(m.aovMask & (1u << info.id)) || slot < 0)
            continue;
        BV_CUDA(cudaMemcpy(host.data(), m.aovBuffer.as<float4>() + size_t(slot) * pixels, pixels * sizeof(float4),
                           cudaMemcpyDeviceToHost));
        AovImage img;
        img.info = &info;
        if (info.id >= AovCustom0 && info.id < AovCustom0 + kCustomAovs && info.id - AovCustom0 < m.customAovNames.size())
            img.name = m.customAovNames[info.id - AovCustom0];
        img.pixels.resize(pixels * info.channels);
        // Ray distance guides: summed distance / samples that had one.
        const int ratio = aovRatioChannel(info.id);
        for (size_t i = 0; i < pixels; ++i)
        {
            const float by = ratio == 1 ? host[i].y : ratio == 2 ? host[i].z : counts[i].w;
            const float inv = by > 0 ? 1.0f / by : 0.0f;
            if (ratio == 2)
                host[i].z = 0.0f;
            if (info.id == AovSssScatter)
                host[i] = make_float4(std::max(host[i].x, 0.0f), std::max(host[i].y, 0.0f), std::max(host[i].z, 0.0f), 0.0f);
            if (info.channels == 1)
                img.pixels[i] = host[i].x * inv;
            else
            {
                img.pixels[i * 3 + 0] = host[i].x * inv;
                img.pixels[i * 3 + 1] = host[i].y * inv;
                img.pixels[i * 3 + 2] = host[i].z * inv;
            }
        }
        result.aovs.push_back(std::move(img));
    }

    // Cryptomatte: rank the IDs in each pixel, keep the best 6 (3 RGBA layers), plus a preview.
    for (const CryptoInfo& info : cryptoList())
    {
        if (!(m.cryptoMask & (1u << info.id)))
            continue;
        std::vector<std::array<std::pair<uint32_t, float>, kCryptoSlots>> ranks;
        std::vector<uint32_t> unused;
        m.cryptoRanks(info.id, ranks, unused);
        CryptoImage img;
        img.info = &info;
        img.depth = 6;
        img.ranks.assign(pixels * img.depth * 2, 0.0f);
        img.preview.assign(pixels * 3, 0.0f);
        std::unordered_map<uint32_t, bool> seen;
        for (size_t i = 0; i < pixels; ++i)
            for (uint32_t k = 0; k < kCryptoSlots; ++k)
            {
                const auto [bits, coverage] = ranks[i][k];
                if (coverage <= 0.0f)
                    break;
                seen[bits] = true;
                if (k < img.depth)
                {
                    img.ranks[(i * img.depth + k) * 2 + 0] = bitsToFloat(bits);
                    img.ranks[(i * img.depth + k) * 2 + 1] = coverage;
                }
                float c[3];
                cryptoColour(bits, c);
                for (int j = 0; j < 3; ++j)
                    img.preview[i * 3 + j] += c[j] * coverage;
            }
        std::string manifest = "{";
        bool first = true;
        for (const auto& [bits, name] : m.cryptoNames[info.id])
            if (seen.count(bits))
            {
                manifest += std::string(first ? "" : ",") + "\"" + jsonEscape(name) + "\":\"" + hex8(bits) + "\"";
                first = false;
            }
        img.manifest = manifest + "}";
        result.crypto.push_back(std::move(img));
    }
    return result;
}

void Renderer::Impl::cryptoRanks(uint32_t type, std::vector<std::array<std::pair<uint32_t, float>, kCryptoSlots>>& out,
                                 std::vector<uint32_t>& counts) const
{
    const size_t pixels = size_t(width) * height;
    out.assign(pixels, {});
    if (!(cryptoMask & (1u << type)) || cryptoSlot[type] < 0)
        return;
    std::vector<uint2> cells(pixels * kCryptoSlots);
    BV_CUDA(cudaMemcpy(cells.data(), cryptoBuffer.as<uint2>() + size_t(cryptoSlot[type]) * pixels * kCryptoSlots,
                       cells.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
    std::vector<float4> b(pixels);
    BV_CUDA(cudaMemcpy(b.data(), beauty.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
    counts.resize(pixels);
    for (size_t i = 0; i < pixels; ++i)
    {
        const float inv = b[i].w > 0 ? 1.0f / b[i].w : 0.0f;
        counts[i] = uint32_t(b[i].w);
        auto& r = out[i];
        for (uint32_t k = 0; k < kCryptoSlots; ++k)
        {
            const uint2 c = cells[i * kCryptoSlots + k];
            r[k] = {c.x, bitsToFloat(c.y) * inv};
        }
        std::sort(r.begin(), r.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    }
}

bool Renderer::currentCrypto(uint32_t type, std::vector<float>& rgba, uint32_t& width, uint32_t& height) const
{
    const Impl& m = *impl_;
    width = m.width;
    height = m.height;
    if (type >= CryptoTypeCount || !(m.cryptoMask & (1u << type)) || !m.cryptoBuffer.size())
        return false;
    BV_CUDA(cudaSetDevice(m.device));
    std::vector<std::array<std::pair<uint32_t, float>, kCryptoSlots>> ranks;
    std::vector<uint32_t> counts;
    m.cryptoRanks(type, ranks, counts);
    const size_t pixels = size_t(m.width) * m.height;
    rgba.assign(pixels * 4, 0.0f);
    for (size_t i = 0; i < pixels; ++i)
    {
        float total = 0.0f;
        for (const auto& [bits, coverage] : ranks[i])
        {
            if (coverage <= 0.0f)
                break;
            float c[3];
            cryptoColour(bits, c);
            for (int j = 0; j < 3; ++j)
                rgba[i * 4 + j] += c[j] * coverage;
            total += coverage;
        }
        rgba[i * 4 + 3] = total;
    }
    return true;
}

std::vector<std::pair<std::string, float>> Renderer::cryptoNamesAt(uint32_t type, uint32_t x, uint32_t y) const
{
    const Impl& m = *impl_;
    std::vector<std::pair<std::string, float>> names;
    if (type >= CryptoTypeCount || !(m.cryptoMask & (1u << type)) || x >= m.width || y >= m.height)
        return names;
    BV_CUDA(cudaSetDevice(m.device));
    const size_t pixel = size_t(y) * m.width + x;
    uint2 cells[kCryptoSlots];
    BV_CUDA(cudaMemcpy(cells, m.cryptoBuffer.as<uint2>() + (size_t(m.cryptoSlot[type]) * m.width * m.height + pixel) *
                                   kCryptoSlots,
                       sizeof(cells), cudaMemcpyDeviceToHost));
    float4 b;
    BV_CUDA(cudaMemcpy(&b, m.beauty.as<float4>() + pixel, sizeof(float4), cudaMemcpyDeviceToHost));
    const float inv = b.w > 0 ? 1.0f / b.w : 0.0f;
    for (const uint2& c : cells)
    {
        if (c.y == 0u)
            break;
        const auto it = m.cryptoNames[type].find(c.x);
        names.push_back({it != m.cryptoNames[type].end() ? it->second : hex8(c.x), bitsToFloat(c.y) * inv});
    }
    std::sort(names.begin(), names.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    return names;
}

bool Renderer::currentAov(uint32_t id, std::vector<float>& rgba, uint32_t& width, uint32_t& height) const
{
    const Impl& m = *impl_;
    width = m.width;
    height = m.height;
    const size_t pixels = size_t(m.width) * m.height;
    if (id >= AovCount || !(m.aovMask & (1u << id)) || m.aovSlot[id] < 0)
    {
        // Normals, depth and the object ID come with every render (the denoiser's normal buffer and the
        // object-ID image): shown from those when the pass itself wasn't asked for.
        if ((id != AovNormals && id != AovDepth && id != AovObjectId) || !pixels || !m.haveParams ||
            m.normal.size() < pixels * sizeof(float4) || m.albedo.size() < pixels * sizeof(float4))
            return false;
        if (id == AovObjectId && m.objectIds.size() < pixels * sizeof(float))
            return false;
        BV_CUDA(cudaSetDevice(m.device));
        std::vector<float4> b(pixels), a(pixels), nrm(pixels);
        std::vector<float> ids;
        BV_CUDA(cudaMemcpy(b.data(), m.beauty.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
        BV_CUDA(cudaMemcpy(a.data(), m.albedo.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
        BV_CUDA(cudaMemcpy(nrm.data(), m.normal.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
        if (id == AovObjectId)
        {
            ids.resize(pixels);
            BV_CUDA(cudaMemcpy(ids.data(), m.objectIds.as<float>(), pixels * sizeof(float), cudaMemcpyDeviceToHost));
        }
        rgba.resize(pixels * 4);
        for (size_t i = 0; i < pixels; ++i)
        {
            const float inv = b[i].w > 0 ? 1.0f / b[i].w : 0.0f;
            float* o = &rgba[i * 4];
            if (id == AovObjectId)
                o[0] = o[1] = o[2] = ids[i];
            else if (id == AovDepth)
                o[0] = o[1] = o[2] = nrm[i].w * inv;
            else
            {
                const float l = std::sqrt(nrm[i].x * nrm[i].x + nrm[i].y * nrm[i].y + nrm[i].z * nrm[i].z);
                const float s = l > 0 ? 1.0f / l : 0.0f;
                o[0] = nrm[i].x * s;
                o[1] = nrm[i].y * s;
                o[2] = nrm[i].z * s;
            }
            o[3] = a[i].w * inv;
        }
        return true;
    }
    if (!pixels || m.aovBuffer.size() < (size_t(m.aovSlot[id]) + 1) * pixels * sizeof(float4))
        return false;
    BV_CUDA(cudaSetDevice(m.device));
    std::vector<float4> b(pixels), a(pixels), v(pixels);
    BV_CUDA(cudaMemcpy(b.data(), m.beauty.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
    BV_CUDA(cudaMemcpy(a.data(), m.albedo.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
    BV_CUDA(cudaMemcpy(v.data(), m.aovBuffer.as<float4>() + size_t(m.aovSlot[id]) * pixels, pixels * sizeof(float4),
                       cudaMemcpyDeviceToHost));
    const bool single = findAovById(id) && findAovById(id)->channels == 1;
    const int ratio = aovRatioChannel(id);
    rgba.resize(pixels * 4);
    for (size_t i = 0; i < pixels; ++i)
    {
        const float by = ratio == 1 ? v[i].y : ratio == 2 ? v[i].z : b[i].w;
        const float inv = by > 0 ? 1.0f / by : 0.0f;
        if (ratio == 2)
            v[i].z = 0.0f;
        if (id == AovSssScatter)
            v[i] = make_float4(std::max(v[i].x, 0.0f), std::max(v[i].y, 0.0f), std::max(v[i].z, 0.0f), 0.0f);
        rgba[i * 4 + 0] = v[i].x * inv;
        rgba[i * 4 + 1] = (single ? v[i].x : v[i].y) * inv;
        rgba[i * 4 + 2] = (single ? v[i].x : v[i].z) * inv;
        rgba[i * 4 + 3] = a[i].w * inv;
    }
    return true;
}

} // namespace bv

namespace bv
{

void Renderer::denoisedImage(std::vector<float>& rgba, uint32_t& width, uint32_t& height)
{
    Impl& m = *impl_;
    width = m.width;
    height = m.height;
    rgba.clear();
    const uint32_t w = m.width, h = m.height;
    const size_t pixels = size_t(w) * h;
    if (!m.haveParams || !pixels)
        return;
    BV_CUDA(cudaSetDevice(m.device));

    // OIDN and the image-only filters run on the host side copies; only OptiX needs its denoiser.
    const bool oidn = m.denoiseEngine != RenderSettings::DenoiseEngine::Optix;
    // The denoiser (made once), sized for this image.
    if (!m.denoiser && !oidn)
    {
        OptixDenoiserOptions options = {};
        options.guideAlbedo = 1;
        options.guideNormal = 1;
        options.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;
        BV_OPTIX(optixDenoiserCreate(m.context, OPTIX_DENOISER_MODEL_KIND_AOV, &options, &m.denoiser));
        m.denoiserWidth = m.denoiserHeight = 0; // set it up below (buffers may exist from OIDN already)
    }
    if (m.denoiserWidth != w || m.denoiserHeight != h)
    {
        if (m.denoiser)
        {
            OptixDenoiserSizes sizes = {};
            BV_OPTIX(optixDenoiserComputeMemoryResources(m.denoiser, w, h, &sizes));
            m.denoiserState.alloc(sizes.stateSizeInBytes);
            m.denoiserScratch.alloc(sizes.withoutOverlapScratchSizeInBytes);
            BV_OPTIX(optixDenoiserSetup(m.denoiser, m.stream, w, h, m.denoiserState.d(), m.denoiserState.size(),
                                        m.denoiserScratch.d(), m.denoiserScratch.size()));
        }
        for (DeviceBuffer* b : {&m.resolvedBeauty, &m.resolvedAlbedo, &m.resolvedNormal, &m.denoised})
            b->alloc(pixels * sizeof(float4));
        m.denoiserWidth = w;
        m.denoiserHeight = h;
    }

    // Averaged beauty, albedo and normal from the running sums.
    LaunchParams lp = m.lastParams;
    lp.beauty = m.beauty.as<float4>();
    lp.albedo = m.albedo.as<float4>();
    lp.normal = m.normal.as<float4>();
    lp.resolvedBeauty = m.resolvedBeauty.as<float4>();
    lp.resolvedAlbedo = m.resolvedAlbedo.as<float4>();
    lp.resolvedNormal = m.resolvedNormal.as<float4>();
    DeviceBuffer paramsBuffer;
    paramsBuffer.upload(&lp, 1);
    const OptixShaderBindingTable sbt = m.sbt(Impl::Raygen::Resolve);
    BV_OPTIX(optixLaunch(m.pipeline, m.stream, paramsBuffer.d(), sizeof(lp), &sbt, w, h, 1));

    if (oidn)
    {
        // Intel Open Image Denoise: on the host side buffers (it runs on its own CUDA device).
        BV_CUDA(cudaStreamSynchronize(m.stream));
        std::vector<float> beauty(pixels * 4), albedo(pixels * 4), normal(pixels * 4);
        BV_CUDA(cudaMemcpy(beauty.data(), m.resolvedBeauty.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
        BV_CUDA(cudaMemcpy(albedo.data(), m.resolvedAlbedo.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
        BV_CUDA(cudaMemcpy(normal.data(), m.resolvedNormal.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
        rgba = beauty; // alpha stays the render's
        std::string error, device;
        bool ok = false;
        switch (m.denoiseEngine)
        {
        case RenderSettings::DenoiseEngine::Oidn:
            ok = oidnDenoise(beauty.data(), albedo.data(), normal.data(), rgba.data(), w, h, m.oidnQuality, error, &device);
            break;
        case RenderSettings::DenoiseEngine::AiScunetReal:
            ok = imageDenoise(ImageDenoiser::ScunetReal, rgba.data(), w, h, m.nlm, error, &device);
            break;
        case RenderSettings::DenoiseEngine::AiScunetRealGan:
            ok = imageDenoise(ImageDenoiser::ScunetRealGan, rgba.data(), w, h, m.nlm, error, &device);
            break;
        case RenderSettings::DenoiseEngine::AiNafnet:
            ok = imageDenoise(ImageDenoiser::Nafnet, rgba.data(), w, h, m.nlm, error, &device);
            break;
        default:
            ok = imageDenoise(ImageDenoiser::NonLocalMeans, rgba.data(), w, h, m.nlm, error, &device);
            break;
        }
        if (ok)
        {
            m.denoiserUsed = device;
            return;
        }
        // Not available: OptiX instead (and say why once).
        if (m.denoiserUsed.find(error) == std::string::npos)
            std::fprintf(stderr, "BrianVision: %s - using OptiX\n", error.c_str());
        m.denoiserUsed = "OptiX (" + error + ")";
        m.denoiseEngine = RenderSettings::DenoiseEngine::Optix;
        denoisedImage(rgba, width, height);
        m.denoiserUsed = "OptiX (" + error + ")";
        return;
    }
    m.denoiserUsed = "OptiX";

    auto image = [&](const DeviceBuffer& b) {
        OptixImage2D i = {};
        i.data = b.d();
        i.width = w;
        i.height = h;
        i.rowStrideInBytes = w * uint32_t(sizeof(float4));
        i.pixelStrideInBytes = sizeof(float4);
        i.format = OPTIX_PIXEL_FORMAT_FLOAT4;
        return i;
    };
    OptixDenoiserGuideLayer guide = {};
    guide.albedo = image(m.resolvedAlbedo);
    guide.normal = image(m.resolvedNormal); // camera space (only x, y are read)
    OptixDenoiserLayer layer = {};
    layer.input = image(m.resolvedBeauty);
    layer.output = image(m.denoised);
    OptixDenoiserParams params = {}; // brightness and average colour worked out automatically
    BV_OPTIX(optixDenoiserInvoke(m.denoiser, m.stream, &params, m.denoiserState.d(), m.denoiserState.size(), &guide,
                                 &layer, 1, 0, 0, m.denoiserScratch.d(), m.denoiserScratch.size()));
    BV_CUDA(cudaStreamSynchronize(m.stream));

    rgba.resize(pixels * 4);
    BV_CUDA(cudaMemcpy(rgba.data(), m.denoised.as<void>(), pixels * sizeof(float4), cudaMemcpyDeviceToHost));
}

} // namespace bv
