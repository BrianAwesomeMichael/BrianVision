#pragma once

// The Standard Material on the GPU: how a surface reflects, refracts and scatters light.
//
// Layers, top to bottom (OpenPBR / Redshift Standard Material order):
//   coat      clear (or tinted) varnish with its own roughness and IOR
//   sheen     soft fuzz at grazing angles (velvet, fine hair, some tissue)
//   base      either metal (metalness), or a dielectric: specular reflection on top of
//             refraction (transmission), subsurface scattering, or diffuse.
//             The base reflection can be anisotropic and carry a thin film.
//
// Each layer is a "lobe". To shade, we pick one lobe at random (weighted by how much
// light it carries), sample a direction from it, then weigh the result with ALL lobes
// (one-sample multiple importance sampling). This keeps noise low whichever lobe matters.
//
// Microfacet reflection uses GGX with visible-normal sampling (Heitz 2018) and
// height-correlated masking. Rough refraction follows Walter et al. 2007 as written in
// pbrt-v4. Metal edge colour uses the F82-tint model from OpenPBR.
//
// Directions are in the local shading frame: z = shading normal facing the viewer,
// x = the (rotated) tangent the anisotropy stretches along.
// wo points to the viewer, wi points to the light. Both point away from the surface.

#include "bv_math.h"
#include "launch_params.h"
#include "microfacet.h"
#include "hair.h"

namespace bv
{

enum Lobe : uint32_t
{
    LobeCoat = 0,
    LobeSheen,
    LobeMetal,
    LobeSpecular,
    LobeGlass,
    LobeDiffuse,
    LobeTranslucent, // thin-walled subsurface: diffuse light through to the other side
    LobeSubsurface,  // random walk inside the object (handled by the path tracer)
    LobeCount
};

// What kind of bounce a sample was, for Redshift-style trace depth limits.
enum class BounceKind : uint32_t
{
    Diffuse,
    Reflection,
    Refraction,
    Subsurface
};

// The material's values at one hit point, after textures have been applied.
struct ResolvedMaterial
{
    float3 baseColor;
    float baseWeight;
    float metalness;
    float diffuseRoughness;
    float3 specCurve, coatCurve; // reflection strength curves (full programs), see GpuMaterial

    float3 specularColor;
    float specularWeight;
    float specularRoughness;
    float transmissionRoughness; // < 0: same as specularRoughness
    float specularAnisotropy;
    float specularRotation; // 0..1 = full turn
    float specularIor;

    float thinFilmWeight;
    float thinFilmThickness; // nm
    float thinFilmIor;

    float3 transmissionColor;
    float transmissionWeight;
    float3 transmissionSigmaA; // absorption per cm inside (0 = tint at the surface)

    float3 subsurfaceColor;
    float subsurfaceWeight;
    float3 subsurfaceRadius;

    float3 sheenColor;
    float sheenWeight;
    float sheenRoughness;

    float3 coatColor;
    float3 coatTint;
    float3 diffuseUnderMetal;
    float coatWeight;
    float coatRoughness;
    float coatIor;

    float3 emission;
    float opacity;
    bool thinWalled;
    uint32_t lobeFlags; // LobeFlag bits (Beckmann, skip inside reflections)
};

__device__ __forceinline__ float luminance(float3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
__device__ __forceinline__ float3 sqrt3(float3 c) { return f3(sqrtf(c.x), sqrtf(c.y), sqrtf(c.z)); }
__device__ __forceinline__ float3 lerp3(float3 a, float3 b, float t) { return a + (b - a) * t; }

// Reflection: f (without the cosine) and the density of sampling wi through h. beck: Beckmann.
__device__ __forceinline__ float mfReflection(float3 wo, float3 wi, float2 a, float3 h, float& pdf, bool beck)
{
    const float woh = dot(wo, h);
    if (woh <= 0.0f)
    {
        pdf = 0.0f;
        return 0.0f;
    }
    const float d = mfD(h, a, beck);
    pdf = mfPdf(wo, h, a, beck) / (4.0f * woh);
    return d * mfG2(wo, wi, a, beck) / (4.0f * wo.z * fabsf(wi.z));
}

// Refracts wo through a microfacet m. eta = IOR inside / IOR outside (the side wo is on).
__device__ __forceinline__ bool refractAbout(float3 wo, float3 m, float eta, float3& wi)
{
    const float cosI = dot(wo, m);
    const float sin2T = fmaxf(0.0f, 1.0f - cosI * cosI) / (eta * eta);
    if (sin2T >= 1.0f)
        return false; // total internal reflection
    const float cosT = sqrtf(1.0f - sin2T);
    wi = -wo * (1.0f / eta) + m * (cosI / eta - cosT);
    return true;
}

// --- the material at one hit point ------------------------------------------------------

struct Closure
{
    float3 t, b, n; // shading frame in world space (n faces the viewer)
    float3 wo;      // view direction, local
    float eta;      // relative IOR across the surface for refraction
    bool front;     // the ray hit the outside

    float3 weight[LobeCount]; // colour each lobe carries
    float prob[LobeCount];    // chance of picking each lobe

    // Values the lobes need.
    float2 coatAlpha, specAlpha;
    float2 refrAlpha;   // refraction roughness (the glass's transmission)
    bool refrSplit;     // refrAlpha differs from specAlpha (glass then picks reflection or refraction first)
    float glassReflect; // with refrSplit: chance of sampling the glass's reflection
    float coatIor, specWeight, sheenRoughness;
    float3 metalF0, metalTint, specColor, glassTint;
    float filmWeight, filmThickness, filmIor; // thin film on the base reflection (0 = none)
    bool thin;
    bool beck, coatBeck; // Beckmann highlight shape (reflection/refraction, coat)
    bool noInsideReflect; // inside glass with Skip Inside Reflections: only refraction
    bool rsTransmission;  // refraction not reduced by the surface's reflection (Redshift match)
    // Read only by the full programs (kHair): the plain ones drop them (written, never read).
    float diffRough;      // rough diffuse: > 0 EON, < 0 classic Oren-Nayar (-value), 0 = Lambert
    float3 specCurve, coatCurve; // reflection strength curves: (facing, edge, exponent), exponent 0 = off
    bool ashik, coatAshik; // Ashikhmin-Shirley highlights (beck / coatBeck are on too: sampled as Beckmann)
    // Hair fibres (makeHairClosure; only in the kHair programs) reuse the fields above (glassReflect < 0
    // marks them). (A HairParams member here made the programs carrying it 57% slower, hair or not.)
};

__device__ __forceinline__ float3 toLocal(const Closure& c, float3 w) { return f3(dot(w, c.t), dot(w, c.b), dot(w, c.n)); }
__device__ __forceinline__ float3 toWorld(const Closure& c, float3 w) { return c.t * w.x + c.b * w.y + c.n * w.z; }

// A reflection strength curve (Redshift's Car Paint / Architectural BRDF curve): facing + (edge - facing) (1 - cos)^e.
__device__ __forceinline__ float curveFresnel(float3 curve, float cosI)
{
    const float x = fminf(fmaxf(1.0f - cosI, 0.0f), 1.0f);
    return curve.x + (curve.y - curve.x) * powf(x, curve.z);
}

// Dielectric base reflection colour for a facet, with the thin film blended in. kFull: the full programs, which
// also draw strength curves.
template <bool kFull = false>
__device__ __forceinline__ float3 specularFresnel(const Closure& c, float cosI)
{
    if (kFull && c.specCurve.z > 0.0f) // (at the viewing angle, not the facet's: as Redshift's, measured)
        return f3(curveFresnel(c.specCurve, c.wo.z));
    const float f = fresnelDielectric(cosI, c.eta);
    if (c.filmWeight <= 0.0f)
        return f3(f);
    return lerp3(f3(f), thinFilmDielectric(cosI, c.filmIor, c.filmThickness, c.eta), c.filmWeight);
}

__device__ __forceinline__ float3 metalFresnel(const Closure& c, float cosI)
{
    const float3 f = fresnelF82(c.metalF0, c.metalTint, cosI);
    if (c.filmWeight <= 0.0f)
        return f;
    return lerp3(f, thinFilmMetal(cosI, c.filmIor, c.filmThickness, c.metalF0, c.metalTint), c.filmWeight);
}

// How strongly the surface reflects towards this viewer (0 = matte, 1 = a mirror): coat, metal and
// the base reflection with their Fresnel at this angle, glass by its surface reflection. Not what is
// reflected: a chrome ball in a black room still reads 1. (Post FX guide "Reflection Strength".)
__device__ __forceinline__ float reflectStrength(const Closure& c, const ResolvedMaterial& m)
{
    const float nv = fmaxf(c.wo.z, 1e-4f);
    const float coat = luminance(c.weight[LobeCoat]) * fresnelDielectric(nv, m.coatIor);
    const float metal = luminance(c.weight[LobeMetal] * metalFresnel(c, nv));
    const float spec = luminance(c.weight[LobeSpecular] * specularFresnel(c, nv));
    const float glass = luminance(c.weight[LobeGlass]) * fresnelDielectric(nv, c.eta);
    return fminf(coat + metal + spec + glass, 1.0f);
}

// Prepares the lobes for one hit. n faces the viewer; woWorld points to the viewer.
// tangent: surface direction the anisotropy follows (any length; zero = none).
// minAlpha blurs very sharp lobes ("filter glossy"): used once a path has gone matte or
// rough, where sharp reflections would only add noise to soft indirect light.
// ggxTable / sheenTable: the directional-albedo tables (see microfacet.h).
template <bool kFull = false>
__device__ inline Closure prepareClosure(const ResolvedMaterial& m, float3 n, float3 tangent, float3 woWorld, bool front,
                                         float minAlpha, const float* ggxTable, const float* sheenTable,
                                         const float* anisoTable, const float* glassTable, float etaNested = 0.0f)
{
    Closure c;
    c.n = n;
    // Shading frame: tangent made perpendicular to n, then turned by the rotation.
    float3 t = tangent - n * dot(n, tangent);
    if (dot(t, t) > 1e-12f)
    {
        t = normalize(t);
        const float3 b = cross(n, t);
        if (m.specularRotation != 0.0f)
        {
            const float ang = 2.0f * kPi * m.specularRotation;
            t = t * cosf(ang) + b * sinf(ang);
        }
        c.t = t;
        c.b = cross(n, t);
    }
    else
    {
        basis(n, c.t, c.b);
    }
    c.wo = toLocal(c, woWorld);
    if (c.wo.z < 1e-4f) // smoothed normals can tilt away from the viewer
        c.wo = normalize(f3(c.wo.x, c.wo.y, 1e-4f));
    c.front = front;
    c.thin = m.thinWalled;
    c.beck = (m.lobeFlags & LobeBeckmann) != 0;
    c.coatBeck = (m.lobeFlags & LobeCoatBeckmann) != 0;
    c.noInsideReflect = !front && !m.thinWalled && (m.lobeFlags & LobeSkipInsideRefl) != 0;
    // Skip Inside Reflections: the light that would reflect inside leaves instead (Redshift: a glass ball
    // with it reads 1.000 in a white dome; dropping that light lost 4%, measured 2026-12-01).
    c.rsTransmission = (m.lobeFlags & LobeRsTransmission) != 0 || c.noInsideReflect;
    // Only the full programs read these; written only there (the closure is passed by address to directLight, so
    // the plain programs would keep the writes and pay for them: measured +14-31% before this).
    if constexpr (kFull)
    {
        c.diffRough = m.diffuseRoughness;
        c.specCurve = m.specCurve;
        c.coatCurve = m.coatCurve;
        c.ashik = (m.lobeFlags & LobeAshikhmin) != 0;
        c.coatAshik = (m.lobeFlags & LobeCoatAshikhmin) != 0;
    }
    // Seen from inside the material only where there is an inside: solid glass. The back of an opaque
    // surface (a plane from behind, the inside of a cut-out shell) is a surface in air like its front;
    // it was shaded with glass-from-inside reflectance (a mirror past 42 degrees, losing 7% in the furnace).
    const bool inside = !front && !c.thin && m.transmissionWeight > 0.0f;
    c.eta = inside ? 1.0f / m.specularIor : m.specularIor;
    // Nested glass (liquid in glass): the IOR on the far side over the IOR on the ray's side, from what
    // the path is inside (pathtracer.cu); 0 = air on the other side, as above.
    if (etaNested > 0.0f)
        c.eta = etaNested;
    const float minA = fmaxf(minAlpha, 1e-3f);
    const float coatA = fmaxf(m.coatRoughness * m.coatRoughness, minA);
    c.coatAlpha = make_float2(coatA, coatA);
    c.specAlpha = anisotropicAlpha(m.specularRoughness, m.specularAnisotropy, minA);
    c.refrAlpha = m.transmissionRoughness >= 0.0f ? anisotropicAlpha(m.transmissionRoughness, m.specularAnisotropy, minA)
                                                  : c.specAlpha;
    // Separate refraction roughness only where light enters from outside; inside the glass (where
    // total internal reflection is common) the exact single-roughness glass is used.
    c.refrSplit = (front || m.thinWalled) && (c.refrAlpha.x != c.specAlpha.x || c.refrAlpha.y != c.specAlpha.y);
    if (!c.refrSplit)
        c.refrAlpha = c.specAlpha;
    c.glassReflect = 0.0f;
    c.coatIor = m.coatIor;
    c.specWeight = m.specularWeight;
    const bool rsSheen = (m.lobeFlags & LobeRsSheen) != 0;
    c.sheenRoughness = rsSheen ? -fmaxf(m.sheenRoughness, 0.02f) : m.sheenRoughness; // (negative: Redshift's formula in sheenBrdf)
    c.metalF0 = (kFull && (m.lobeFlags & LobeMetalFullColour)) ? m.baseColor : m.baseColor * m.baseWeight;
    c.metalTint = m.specularColor;
    c.specColor = m.specularColor;
    if (c.refrSplit)
        c.glassReflect = fminf(fmaxf(fresnelDielectric(c.wo.z, c.eta) * c.specWeight, 0.05f), 0.95f);
    c.filmWeight = inside ? 0.0f : m.thinFilmWeight;
    c.filmThickness = m.thinFilmThickness;
    c.filmIor = m.thinFilmIor;
    // With an absorption depth the colour comes from the inside; otherwise tint at the
    // surface (square root for solids, since the ray crosses two surfaces).
    const bool absorbs = m.transmissionSigmaA.x + m.transmissionSigmaA.y + m.transmissionSigmaA.z > 0.0f;
    c.glassTint = absorbs ? f3(1.0f) : (c.thin ? m.transmissionColor : sqrt3(m.transmissionColor));

    const float nv = c.wo.z;

    // Coat sits on the outside only.
    const float coatW = inside ? 0.0f : m.coatWeight; // (not on the inside of solid glass)
    const float coatF = coatW > 0.0f ? ((kFull && m.coatCurve.z > 0.0f) ? curveFresnel(m.coatCurve, nv) : fresnelDielectric(nv, m.coatIor)) : 0.0f;
    float3 below = f3(1.0f - coatW * coatF) * lerp(f3(1.0f), m.coatColor, coatW);

    // Sheen. The light it reflects (from the table, for this view angle) is taken from the
    // layers below, so the material stays energy conserving.
    const float sheenAlbedo = m.sheenWeight > 0.0f ? lookupAlbedo(sheenTable, nv, sheenTableV(m.sheenRoughness)) : 0.0f;
    const float3 sheen = below * m.sheenColor * m.sheenWeight;
    if (!rsSheen) // (Redshift's classic sheen adds on top without dimming what is below: measured)
        below = below * (1.0f - m.sheenWeight * maxComponent(m.sheenColor) * sheenAlbedo);

    const float metal = m.metalness;
    const float3 dielectric = below * (1.0f - metal);
    const float trans = m.transmissionWeight;
    const float3 specF3 = specularFresnel<kFull>(c, nv);
    const float specF = luminance(specF3) * m.specularWeight;
    const float3 underSpec = dielectric * ((1.0f - trans) * (1.0f - specF));
    const float sss = m.subsurfaceWeight;

    // Rough metal loses the light that bounces between microfacets more than once; give it
    // back (Turquin 2019: scale by 1 + F0 (1 - E) / E, E from the table).
    float3 metalBoost = f3(1.0f);
    if (metal > 0.0f && !c.beck) // Beckmann loses almost nothing this way (furnace 0.998 at r0.5 without)
    {
        // (Anisotropic: its own table; one roughness can't stand in for it.)
        const bool stretched = c.specAlpha.x != c.specAlpha.y;
        const float e = fmaxf(stretched ? lookupAnisoAlbedo(anisoTable, c.wo, c.specAlpha)
                                        : lookupAlbedo(ggxTable, nv, sqrtf(c.specAlpha.x)), 0.05f);
        metalBoost = f3(1.0f) + c.metalF0 * ((1.0f - e) / e);
    }

    c.weight[LobeCoat] = m.coatTint * coatW;
    c.weight[LobeSheen] = sheen;
    const float metalWeight = (m.lobeFlags & LobeRsMetalness) ? 1.0f : m.specularWeight;
    c.weight[LobeMetal] = below * (metal * metalWeight) * metalBoost;
    c.weight[LobeSpecular] = dielectric * ((1.0f - trans) * m.specularWeight) * m.specularColor;
    c.weight[LobeGlass] = dielectric * trans;
    if (trans > 0.0f && !c.beck && !c.refrSplit && !c.noInsideReflect && alphaMean(c.specAlpha) > 1.0e-3f)
    {
        // Rough glass: give back the light lost between microfacets (as for metal above). Thin walls
        // reflect or pass straight through: the plain GGX table. (Not for Beckmann, which loses
        // little; nor where reflection and refraction have their own roughness.)
        const float rough = sqrtf(alphaMean(c.specAlpha));
        const float e = c.thin ? lookupAlbedo(ggxTable, nv, rough)
                               : etaNested > 0.0f ? lookupGlassAlbedo(glassTable, nv, rough, fmaxf(c.eta, 1.0f / c.eta), c.eta < 1.0f)
                                                  : lookupGlassAlbedo(glassTable, nv, rough, m.specularIor, inside);
        c.weight[LobeGlass] *= 1.0f / fmaxf(e, 0.5f);
    }
    c.weight[LobeDiffuse] = underSpec * (1.0f - sss) * m.baseColor * m.baseWeight;
    // Redshift's classic metal modes: a diffuse under the metal, lit by what the metal doesn't
    // reflect at this angle (measured: Redshift's diffuse weight 0 darkens those bands ~40%).
    if (metal > 0.0f && (m.diffuseUnderMetal.x + m.diffuseUnderMetal.y + m.diffuseUnderMetal.z) > 0.0f)
    {
        // (Lit by what the metal doesn't reflect; a reflection weight below 1 leaves more: Redshift's
        // Architectural conductor, measured.)
        const float3 fm = metalFresnel(c, nv) * metalWeight;
        c.weight[LobeDiffuse] += below * metal * (f3(1.0f) - fm) * m.diffuseUnderMetal;
    }
    // Thin walls: translucency tinted by the colour here. Solid: the random walk makes the colour
    // itself (its scattering albedo comes from subsurfaceColor), so the lobe isn't tinted again
    // (it was until 2026-11-24: coloured SSS came out roughly colour^2, far too dark and saturated).
    const float3 subsurface = underSpec * sss;
    c.weight[LobeTranslucent] = c.thin ? subsurface * m.subsurfaceColor : f3(0.0f);
    c.weight[LobeSubsurface] = c.thin ? f3(0.0f) : subsurface;

    // Pick lobes by roughly how much light each returns towards this viewer.
    c.prob[LobeCoat] = coatW * coatF;
    c.prob[LobeSheen] = luminance(sheen) * sheenAlbedo;
    c.prob[LobeMetal] = luminance(c.weight[LobeMetal] * metalFresnel(c, nv));
    c.prob[LobeSpecular] = luminance(c.weight[LobeSpecular] * specF3);
    c.prob[LobeGlass] = luminance(c.weight[LobeGlass]);
    c.prob[LobeDiffuse] = luminance(c.weight[LobeDiffuse]);
    c.prob[LobeTranslucent] = luminance(c.weight[LobeTranslucent]);
    c.prob[LobeSubsurface] = luminance(c.weight[LobeSubsurface]);
    float sum = 0.0f;
    for (int i = 0; i < LobeCount; ++i)
        sum += c.prob[i];
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int i = 0; i < LobeCount; ++i)
        c.prob[i] *= inv;
    return c;
}

// Hair fibres (Redshift's Principled Hair, hair.h). tangent: along the fibre; n: the surface normal
// facing the viewer (on a strand's tube: from its axis to the hit). Works on meshes too (hair cards:
// the fibres run along the tangent). The hair's colour goes in the diffuse weight (denoiser albedo,
// Diffuse Filter AOV); the translucent chance is set so light from behind is sampled.
// The closure's own fields carry the hair's values (see Closure):
//   glassReflect -1 = hair, metalF0 = absorption, specColor / glassTint / metalTint = R / TT / TRT tints,
//   weight[LobeSheen] = matte colour x amount, sheenRoughness = matte amount, coatIor = h,
//   specAlpha = (longitudinal, azimuthal roughness), refrAlpha.x = cuticle tilt, eta = IOR.
struct HairFrame
{
    float3 t, b, n, wo, sigmaA, colour;
    float h;
};

__device__ __noinline__ HairFrame hairFrame(float3 tangent, float3 n, float3 woWorld, float melanin, float pheomelanin,
                                            float albedoMix, float3 albedo, float3 tint, float betaN)
{
    HairFrame f;
    float3 t = dot(tangent, tangent) > 1e-20f ? normalize(tangent) : f3(0.0f);
    float3 b;
    if (dot(t, t) == 0.0f)
        basis(n, t, b);
    float3 z = woWorld - t * dot(woWorld, t);
    if (dot(z, z) < 1e-12f)
        z = n - t * dot(n, t);
    if (dot(z, z) < 1e-12f)
        basis(t, z, b);
    z = normalize(z);
    f.t = t;
    f.n = z;
    f.b = cross(z, t);
    f.wo = f3(dot(woWorld, f.t), dot(woWorld, f.b), dot(woWorld, f.n));
    f.h = fminf(fmaxf(dot(n, f.b), -1.0f), 1.0f);
    const float3 mel = hairSigmaFromMelanin(melanin, pheomelanin);
    const float3 col = hairSigmaFromColor(albedo, betaN);
    f.sigmaA = mel + (col - mel) * albedoMix + hairSigmaFromColor(tint, betaN);
    f.colour = hairColorFromSigma(f.sigmaA, betaN);
    return f;
}

__device__ __forceinline__ uint32_t hairHash(uint32_t v)
{
    v = v * 747796405u + 2891336453u;
    const uint32_t w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}
__device__ __forceinline__ float hairRand(uint32_t& s)
{
    s = hairHash(s);
    return float(s >> 8) * (1.0f / 16777216.0f);
}

// uv: the hit's (curves: u = a random number per strand, v = 0 root .. 1 tip).
__device__ __forceinline__ void makeHairClosure(Closure& c, const GpuMaterial& g, const ResolvedMaterial& m, float3 tangent,
                                                float3 n, float3 woWorld, float2 uv)
{
    float melanin = m.metalness, pheomelanin = g.hairPheomelanin, roughL = m.specularRoughness, roughA = g.hairRoughnessA;
    float albedoMix = g.hairAlbedoMix;
    float3 albedo = m.baseColor;
    float3 tintTRT = g.hairTintTRT;
    if (g.hairMelaninVar + g.hairPheomelaninVar + g.hairRoughnessVar + g.hairRoughnessAVar + g.hairStrayFraction +
            g.hairGlintStrength > 0.0f)
    {
        // Per strand: random numbers from the strand's own u and the seed.
        uint32_t s = hairHash(__float_as_uint(uv.x) ^ hairHash(__float_as_uint(g.hairVarSeed) + 0x68e31da4u));
        const float vary[4] = {hairRand(s), hairRand(s), hairRand(s), hairRand(s)};
        melanin = clamp01(melanin * (1.0f + g.hairMelaninVar * (2.0f * vary[0] - 1.0f)));
        pheomelanin = clamp01(pheomelanin * (1.0f + g.hairPheomelaninVar * (2.0f * vary[1] - 1.0f)));
        roughL = clamp01(roughL * (1.0f + g.hairRoughnessVar * (2.0f * vary[2] - 1.0f)));
        roughA = clamp01(roughA * (1.0f + g.hairRoughnessAVar * (2.0f * vary[3] - 1.0f)));
        if (hairRand(s) < g.hairStrayFraction)
        {
            albedo = g.hairStrayColor; // a stray: coloured as its own albedo
            albedoMix = 1.0f;
        }
        if (g.hairGlintStrength > 0.0f)
        {
            // Sparkles along the strand: a spot per 1 / glintSize of its length, bright where a high power of a
            // random number is (8 r^7 averages 1).
            uint32_t q = hairHash(s ^ uint32_t(floorf(uv.y * g.hairGlintSize)) * 0x9E3779B9u);
            const float r = hairRand(q);
            const float r2 = r * r, r4 = r2 * r2;
            tintTRT = tintTRT * (1.0f + g.hairGlintStrength * (8.0f * r4 * r2 * r - 1.0f));
        }
    }
    const HairFrame f = hairFrame(tangent, n, woWorld, melanin, pheomelanin, albedoMix, albedo, g.hairTint, roughA);
    c.t = f.t;
    c.b = f.b;
    c.n = f.n;
    c.wo = f.wo;
    c.front = true;
    c.thin = false;
    c.beck = c.coatBeck = c.noInsideReflect = c.rsTransmission = c.refrSplit = false;
    c.eta = m.specularIor;
    c.glassReflect = -1.0f;
    c.metalF0 = f.sigmaA;
    c.specColor = g.hairTintR;
    c.glassTint = g.hairTintTT;
    c.metalTint = tintTRT;
    c.sheenRoughness = g.hairDiffuse;
    c.coatIor = f.h;
    c.specAlpha = make_float2(roughL, roughA);
    c.refrAlpha = make_float2(g.hairCuticle, 0.0f);
    c.filmWeight = 0.0f;
    for (int i = 0; i < LobeCount; ++i)
    {
        c.weight[i] = f3(0.0f);
        c.prob[i] = 0.0f;
    }
    c.weight[LobeDiffuse] = f.colour * g.hairTintTRT * (1.0f - g.hairDiffuse); // (albedo pass: without glints)
    c.weight[LobeSheen] = g.hairDiffuseColor * g.hairDiffuse;
    c.prob[LobeTranslucent] = 1.0f;
}

__device__ __forceinline__ bool isHair(const Closure& c) { return c.glassReflect < 0.0f; }

__device__ __forceinline__ HairParams hairParams(const Closure& c)
{
    HairParams hp;
    hp.wo = c.wo;
    hp.sigmaA = c.metalF0;
    hp.tintR = c.specColor;
    hp.tintTT = c.glassTint;
    hp.tintTRT = c.metalTint;
    hp.diffuse = c.sheenRoughness;
    hp.diffuseColor = c.sheenRoughness > 0.0f ? c.weight[LobeSheen] * (1.0f / c.sheenRoughness) : f3(0.0f);
    hp.h = c.coatIor;
    hp.eta = c.eta;
    hp.betaM = c.specAlpha.x;
    hp.betaN = c.specAlpha.y;
    hp.alpha = c.refrAlpha.x;
    return hp;
}

// Colour for the denoiser's albedo pass.
__device__ inline float3 closureAlbedo(const Closure& c, const ResolvedMaterial& m)
{
    const float3 a = c.weight[LobeDiffuse] + c.weight[LobeTranslucent] + c.weight[LobeSubsurface] * m.subsurfaceColor +
                     c.weight[LobeMetal] * m.baseColor + c.weight[LobeGlass] * m.transmissionColor +
                     c.weight[LobeSheen] + c.weight[LobeSpecular] * 0.04f;
    return f3(clamp01(a.x), clamp01(a.y), clamp01(a.z));
}

// Evaluates every lobe except the subsurface walk for a light direction (local).
// Returns f (without the cosine); pdf is the density of sampleClosure picking wi.
// glass: which of the glass lobe's light to leave out. Used for light sampling where
// transparent shadows already carry the light through glass (counting it here too would add a
// second, blurred caustic): GlassSkipAll once caustics are off, GlassSkipThin (thin-walled glass
// only lets light through) with caustics on.
// matte / refracted (optional): receive the parts of f from the matte lobes (diffuse, sheen,
// translucency) and from refraction, for the AOVs. The rest of f is reflection.
// GlassSkipEntering: light sampling where light would refract INTO solid glass. A shadow ray
// from there runs straight through the object, ignoring the bend where light leaves it, so the
// refraction lobe would get the wrong light, and through a narrow lobe as rare bright fireflies.
// The bounce ray that actually refracts carries that light (it meets the far side, where light
// sampling is right again).
// Bounces rougher than this count as "rough" for the caustics-off rule (GGX alpha 0.1 =
// roughness ~0.32). Smoother bounces still let the path see lights directly. (It was 0.01:
// glass with refraction roughness 0.1, common in Redshift scenes, then blurred everything seen
// through it and looked frosted.)
constexpr float kCausticAlpha = 0.1f;

enum GlassMode : uint32_t
{
    GlassAll = 0,
    GlassSkipAll,
    GlassSkipThin,
    GlassSkipEntering
};

template <bool kBeck = true, bool kHair = false>
__device__ inline float3 evalClosure(const Closure& c, float3 wi, float& pdf, uint32_t glass = GlassAll,
                                     float3* matte = nullptr, float3* refracted = nullptr, bool noSharp = false)
{
    // noSharp: leave out the reflection lobes smooth enough (alpha <= kCausticAlpha) that the path's
    // bounce ray still counts the lights it reaches. For a light sample that arrives through glass:
    // the bounce brings the same light, refracted (both counted = glass seen in a glossy surface came
    // out up to twice as bright). Asked for only then (a second evaluation): keeping the sharp part
    // in every evaluation cost 10% on all renders.
    if (kHair && isHair(c))
    {
        // Hair (only in the kHair programs). Its surface reflection counts as reflection, the rest as matte.
        const HairEval e = hairEval(hairParams(c), wi);
        pdf = e.pdf;
        if (matte)
            *matte = e.matte;
        if (refracted)
            *refracted = f3(0.0f);
        return e.f;
    }
    const bool noCoat = noSharp && alphaMean(c.coatAlpha) <= kCausticAlpha;
    const bool noSpec = noSharp && alphaMean(c.specAlpha) <= kCausticAlpha;
    // kBeck = false: no Beckmann code at all (scenes without Beckmann materials; it cost ~5%).
    const bool beck = kBeck && c.beck, coatBeck = kBeck && c.coatBeck;
    const bool skipGlass = glass == GlassSkipAll;
    const bool skipThrough = skipGlass || (glass == GlassSkipThin && c.thin) || // light through the glass
                             (glass == GlassSkipEntering && !c.thin && c.front);
    // Reflection inside solid glass: the shadow ray would also run straight through the glass.
    const bool skipGlassReflect = skipGlass || (glass == GlassSkipEntering && !c.thin && !c.front);
    float3 fMatte = f3(0.0f), fRefr = f3(0.0f);
    const float3 wo = c.wo;
    float3 f = f3(0.0f);
    pdf = 0.0f;
    float lobePdf;

    if (wi.z > 0.0f)
    {
        const float3 h = normalize(wo + wi);
        const float woh = dot(wo, h);

        // Ashikhmin-Shirley (full programs only): same sampling as Beckmann, its own lobe value.
        auto reflect = [&](float2 a, bool bk, bool as, float& p) {
            return (kHair && as) ? ashikhminReflection(wo, wi, a, h, p) : mfReflection(wo, wi, a, h, p, bk);
        };
        if (c.prob[LobeCoat] > 0.0f)
        {
            const float g = reflect(c.coatAlpha, coatBeck, c.coatAshik, lobePdf);
            if (!noCoat)
                f += c.weight[LobeCoat] * (((kHair && c.coatCurve.z > 0.0f) ? curveFresnel(c.coatCurve, wo.z) : fresnelDielectric(woh, c.coatIor)) * g);
            pdf += c.prob[LobeCoat] * lobePdf;
        }
        if (c.prob[LobeSheen] > 0.0f)
        {
            fMatte += c.weight[LobeSheen] * sheenBrdf(wo, wi, c.sheenRoughness);
            pdf += c.prob[LobeSheen] * wi.z * kInvPi;
        }
        if (c.prob[LobeMetal] > 0.0f)
        {
            const float g = reflect(c.specAlpha, beck, c.ashik, lobePdf);
            if (!noSpec)
                f += c.weight[LobeMetal] * metalFresnel(c, fmaxf(0.0f, woh)) * g;
            pdf += c.prob[LobeMetal] * lobePdf;
        }
        if (c.prob[LobeSpecular] > 0.0f || c.prob[LobeGlass] > 0.0f)
        {
            const float g = reflect(c.specAlpha, beck, c.ashik, lobePdf);
            const float3 fr3 = specularFresnel<kHair>(c, woh);
            if (!noSpec)
                f += c.weight[LobeSpecular] * fr3 * g;
            pdf += c.prob[LobeSpecular] * lobePdf;
            if (c.noInsideReflect)
            {
                // Skip Inside Reflections: only total internal reflection (no way out) reflects.
                if (fresnelDielectric(woh, c.eta) >= 1.0f)
                {
                    if (!skipGlassReflect)
                        f += c.weight[LobeGlass] * c.specColor * g;
                    pdf += c.prob[LobeGlass] * lobePdf;
                }
            }
            else
            {
                const float reflect = c.refrSplit ? c.glassReflect                             // chosen up front
                                                  : fresnelDielectric(woh, c.eta) * c.specWeight; // glass: chance of reflecting
                if (!skipGlassReflect)
                    f += c.weight[LobeGlass] * c.specColor * fr3 * (c.specWeight * g);
                pdf += c.prob[LobeGlass] * reflect * lobePdf; // (the bounce's full density, for MIS)
            }
        }
        if (c.prob[LobeDiffuse] > 0.0f)
        {
            // Rough diffuse (EON) only in the full programs (the scene's materials picked them).
            if (kHair && c.diffRough > 0.0f)
                fMatte += eonBrdf(c.weight[LobeDiffuse], c.diffRough, wo, wi);
            else if (kHair && c.diffRough < 0.0f)
                fMatte += orenNayarBrdf(c.weight[LobeDiffuse], -c.diffRough, wo, wi);
            else
                fMatte += c.weight[LobeDiffuse] * kInvPi;
            pdf += c.prob[LobeDiffuse] * wi.z * kInvPi;
        }
    }
    else if (wi.z < 0.0f)
    {
        if (c.prob[LobeGlass] > 0.0f && !skipThrough)
        {
            if (c.thin)
            {
                // Thin glass: light goes straight through, spread by roughness.
                const float3 mirrored = f3(wi.x, wi.y, -wi.z);
                const float3 h = normalize(wo + mirrored);
                const float g = mfReflection(wo, mirrored, c.refrAlpha, h, lobePdf, beck);
                const float through = 1.0f - fresnelDielectric(dot(wo, h), c.eta) * c.specWeight;
                fRefr += c.weight[LobeGlass] * c.glassTint * ((c.rsTransmission ? 1.0f : through) * g);
                pdf += c.prob[LobeGlass] * (c.refrSplit ? 1.0f - c.glassReflect : through) * lobePdf;
            }
            else
            {
                // Rough refraction (pbrt-v4's dielectric BTDF).
                float3 m = normalize(wi * c.eta + wo);
                if (m.z < 0.0f)
                    m = -m;
                const float wim = dot(wi, m), wom = dot(wo, m);
                if (wim < 0.0f && wom > 0.0f)
                {
                    const float denom = (wim + wom / c.eta) * (wim + wom / c.eta);
                    const float d = mfD(m, c.refrAlpha, beck);
                    const float through = 1.0f - fresnelDielectric(wom, c.eta) * c.specWeight;
                    const float g = d * mfG2(wo, wi, c.refrAlpha, beck) * fabsf(wim * wom / (wi.z * wo.z * denom));
                    fRefr += c.weight[LobeGlass] * c.glassTint * ((c.rsTransmission ? 1.0f : through) * g);
                    const float pick = c.noInsideReflect ? 1.0f : c.refrSplit ? 1.0f - c.glassReflect : through;
                    pdf += c.prob[LobeGlass] * pick * mfPdf(wo, m, c.refrAlpha, beck) * fabsf(wim) / denom;
                }
            }
        }
        if (c.prob[LobeTranslucent] > 0.0f)
        {
            fMatte += c.weight[LobeTranslucent] * kInvPi;
            pdf += c.prob[LobeTranslucent] * -wi.z * kInvPi;
        }
    }
    if (matte)
        *matte = fMatte;
    if (refracted)
        *refracted = fRefr;
    return f + fMatte + fRefr;
}

// True if some lobe lets light through to the far side (for light sampling from behind).
__device__ __forceinline__ bool closureTransmits(const Closure& c)
{
    return c.prob[LobeGlass] > 0.0f || c.prob[LobeTranslucent] > 0.0f;
}

struct ClosureSample
{
    float3 wi;     // local
    float3 weight; // f * cos / pdf
    float pdf;
    float alpha;   // roughness (GGX alpha) of the lobe that was picked; 1 for matte lobes
    BounceKind kind;
    bool glass;    // the glass lobe was picked
    bool valid;
};

// After such a bounce, sharp lobes are blurred to at least this alpha (roughness ~0.39).
constexpr float kFilterGlossyAlpha = 0.15f;

template <bool kBeck = true, bool kHair = false>
__device__ inline ClosureSample sampleClosure(const Closure& c, float uLobe, float u1, float u2, float u3)
{
    const bool beck = kBeck && c.beck, coatBeck = kBeck && c.coatBeck;
    ClosureSample s;
    s.valid = false;
    s.glass = false;
    s.pdf = 0.0f;
    s.alpha = 1.0f;
    s.weight = f3(0.0f);
    s.kind = BounceKind::Diffuse;
    if (kHair && isHair(c))
    {
        // Hair: through a fibre counts as refraction (trace depth), the surface and inner bounces as
        // reflection, the matte lobe as diffuse. Roughness for the caustics rule: the lobe's spread.
        const HairEval e = hairSample(hairParams(c), uLobe, u1, u2, u3);
        if (!(e.pdf > 0.0f) || fabsf(e.wi.z) <= 0.0f)
            return s;
        s.wi = e.wi;
        s.pdf = e.pdf;
        s.weight = e.f * (fabsf(e.wi.z) / e.pdf);
        s.kind = e.lobe < 0 ? BounceKind::Diffuse : e.lobe == 1 ? BounceKind::Refraction : BounceKind::Reflection;
        const float bm = fminf(fmaxf(c.specAlpha.x, 0.01f), 1.0f);
        s.alpha = e.lobe < 0 ? 1.0f : (0.726f * bm + 0.812f * bm * bm) * (e.lobe >= 2 ? 2.0f : e.lobe == 1 ? 0.5f : 1.0f);
        s.valid = isfinite(s.weight.x + s.weight.y + s.weight.z);
        return s;
    }

    int lobe = 0;
    float cdf = 0.0f;
    for (; lobe < LobeCount - 1; ++lobe)
    {
        cdf += c.prob[lobe];
        if (uLobe < cdf)
            break;
    }
    if (c.prob[lobe] <= 0.0f)
        return s;

    const float3 wo = c.wo;
    float3 wi;
    switch (lobe)
    {
    case LobeCoat:
        wi = reflectAbout(wo, mfSample(wo, c.coatAlpha, coatBeck, u1, u2));
        s.kind = BounceKind::Reflection;
        s.alpha = alphaMean(c.coatAlpha);
        break;
    case LobeMetal:
    case LobeSpecular:
        wi = reflectAbout(wo, mfSample(wo, c.specAlpha, beck, u1, u2));
        s.kind = BounceKind::Reflection;
        s.alpha = alphaMean(c.specAlpha);
        break;
    case LobeGlass:
    {
        s.alpha = alphaMean(c.specAlpha);
        s.glass = true;
        if (c.noInsideReflect)
        {
            // Skip Inside Reflections: refract out; reflect only where nothing can get out (total
            // internal reflection). The partial reflection of light that does get out is dropped.
            const float3 m = mfSample(wo, c.specAlpha, beck, u1, u2);
            if (dot(wo, m) <= 0.0f)
                return s;
            if (refractAbout(wo, m, c.eta, wi))
                s.kind = BounceKind::Refraction;
            else
            {
                wi = reflectAbout(wo, m);
                s.kind = BounceKind::Reflection;
            }
            break;
        }
        if (c.refrSplit)
        {
            // Different reflection and refraction roughness: pick which first (by the Fresnel
            // chance at the surface), then a facet of that roughness.
            if (u3 < c.glassReflect)
            {
                wi = reflectAbout(wo, mfSample(wo, c.specAlpha, beck, u1, u2));
                s.kind = BounceKind::Reflection;
            }
            else
            {
                s.alpha = alphaMean(c.refrAlpha);
                const float3 m = mfSample(wo, c.refrAlpha, beck, u1, u2);
                if (dot(wo, m) <= 0.0f)
                    return s; // (Beckmann samples facets the viewer can't see)
                if (c.thin)
                {
                    wi = reflectAbout(wo, m);
                    wi.z = -wi.z;
                }
                else if (!refractAbout(wo, m, c.eta, wi))
                    return s; // total internal reflection: this sample is lost (small bias)
                s.kind = BounceKind::Refraction;
            }
            break;
        }
        const float3 m = mfSample(wo, c.specAlpha, beck, u1, u2);
        if (dot(wo, m) <= 0.0f)
            return s;
        const float reflect = fresnelDielectric(dot(wo, m), c.eta) * c.specWeight;
        if (u3 < reflect)
        {
            wi = reflectAbout(wo, m);
            s.kind = BounceKind::Reflection;
        }
        else if (c.thin)
        {
            wi = reflectAbout(wo, m);
            wi.z = -wi.z;
            s.kind = BounceKind::Refraction;
        }
        else if (refractAbout(wo, m, c.eta, wi))
        {
            s.kind = BounceKind::Refraction;
        }
        else
        {
            wi = reflectAbout(wo, m); // total internal reflection
            s.kind = BounceKind::Reflection;
        }
        break;
    }
    case LobeTranslucent:
        wi = cosineSample(u1, u2);
        wi.z = -wi.z;
        s.kind = BounceKind::Diffuse;
        break;
    case LobeSubsurface:
        // The path tracer runs the random walk; the weight is this lobe's share.
        s.kind = BounceKind::Subsurface;
        s.weight = c.weight[LobeSubsurface] * (1.0f / c.prob[LobeSubsurface]);
        s.valid = true;
        return s;
    default: // sheen, diffuse
        wi = cosineSample(u1, u2);
        s.kind = BounceKind::Diffuse;
        break;
    }

    // Reflections must stay above the surface, transmissions below.
    if ((s.kind == BounceKind::Reflection && wi.z <= 0.0f) || (s.kind != BounceKind::Reflection && wi.z == 0.0f))
        return s;

    float pdf;
    const float3 f = evalClosure<kBeck, kHair>(c, wi, pdf);
    if (pdf <= 0.0f)
        return s;
    s.wi = wi;
    s.pdf = pdf;
    s.weight = f * (fabsf(wi.z) / pdf);
    s.valid = true;
    return s;
}

// Subsurface: single-scattering albedo that gives the wanted surface colour after many
// bounces (van de Hulst, as fitted by Christensen and Burley 2015; also used by Cycles).
__device__ __forceinline__ float subsurfaceAlbedo(float colour)
{
    const float a = clamp01(colour);
    const float s = 4.09712f + 4.20863f * a - sqrtf(9.59217f + 41.6808f * a + 17.7126f * a * a);
    return clamp01(1.0f - s * s);
}

} // namespace bv
