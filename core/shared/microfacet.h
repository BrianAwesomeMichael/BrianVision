#pragma once

// Reflection maths shared by the GPU programs and the CPU (which uses it to build the
// energy tables). Local shading frame: z = normal.
//
// GGX with visible-normal sampling (Heitz 2018) and height-correlated masking; Fresnel for
// dielectrics and OpenPBR's F82-tint for metals; Estevez-Kulla "Charlie" sheen.

#include "bv_math.h"

namespace bv
{

BV_HD float pow5(float x)
{
    const float x2 = x * x;
    return x2 * x2 * x;
}

// --- Fresnel ---------------------------------------------------------------------------

// Unpolarised Fresnel reflectance of a dielectric. eta = IOR on the far side / IOR on the
// near side. Returns 1 for total internal reflection.
BV_HD float fresnelDielectric(float cosI, float eta)
{
    const float c = fabsf(cosI);
    const float g2 = eta * eta - 1.0f + c * c;
    if (g2 <= 0.0f)
        return 1.0f;
    const float g = sqrtf(g2);
    const float a = (g - c) / (g + c);
    const float b = (c * (g + c) - 1.0f) / (c * (g - c) + 1.0f);
    return 0.5f * a * a * (1.0f + b * b);
}

BV_HD float3 schlick(float3 f0, float mu)
{
    return f0 + (f3(1.0f) - f0) * pow5(1.0f - mu);
}

// Metal reflectance: base colour straight on, edge tint near grazing (OpenPBR F82-tint).
BV_HD float3 fresnelF82(float3 f0, float3 tint, float mu)
{
    const float muBar = 1.0f / 7.0f;
    const float denom = muBar * 0.39656163f; // muBar * (1 - muBar)^6
    const float3 a = schlick(f0, muBar) * (f3(1.0f) - tint) * (1.0f / denom);
    const float om = 1.0f - mu;
    const float om6 = om * om * om * om * om * om;
    const float3 f = schlick(f0, mu) - a * (mu * om6);
    return f3(clamp01(f.x), clamp01(f.y), clamp01(f.z));
}

// --- GGX (anisotropic) -------------------------------------------------------------------
// a = (alpha along the tangent, alpha along the bitangent). Isotropic: a.x == a.y.

BV_HD float2 alpha2(float a) { return make_float2(a, a); }

BV_HD float ggxD(float3 m, float2 a)
{
    if (m.z <= 0.0f)
        return 0.0f;
    const float x = m.x / a.x, y = m.y / a.y;
    const float d = x * x + y * y + m.z * m.z;
    return 1.0f / (kPi * a.x * a.y * d * d);
}

BV_HD float ggxLambda(float3 w, float2 a)
{
    const float c2 = w.z * w.z;
    if (c2 <= 0.0f)
        return 0.0f;
    const float t = (a.x * a.x * w.x * w.x + a.y * a.y * w.y * w.y) / c2;
    return 0.5f * (sqrtf(1.0f + t) - 1.0f);
}

BV_HD float ggxG1(float3 w, float2 a) { return 1.0f / (1.0f + ggxLambda(w, a)); }
BV_HD float ggxG2(float3 wo, float3 wi, float2 a) { return 1.0f / (1.0f + ggxLambda(wo, a) + ggxLambda(wi, a)); }

// Samples a microfacet normal as seen from v (Heitz 2018). v.z > 0.
BV_HD float3 ggxSampleVisible(float3 v, float2 a, float u1, float u2)
{
    const float3 vh = normalize(f3(a.x * v.x, a.y * v.y, v.z));
    const float lensq = vh.x * vh.x + vh.y * vh.y;
    const float3 t1 = lensq > 0.0f ? f3(-vh.y, vh.x, 0.0f) * (1.0f / sqrtf(lensq)) : f3(1.0f, 0.0f, 0.0f);
    const float3 t2 = cross(vh, t1);
    const float r = sqrtf(u1);
    const float phi = 2.0f * kPi * u2;
    const float p1 = r * cosf(phi);
    float p2 = r * sinf(phi);
    const float s = 0.5f * (1.0f + vh.z);
    p2 = (1.0f - s) * sqrtf(fmaxf(0.0f, 1.0f - p1 * p1)) + s * p2;
    const float3 nh = t1 * p1 + t2 * p2 + vh * sqrtf(fmaxf(0.0f, 1.0f - p1 * p1 - p2 * p2));
    return normalize(f3(a.x * nh.x, a.y * nh.y, fmaxf(1e-6f, nh.z)));
}

// Density of ggxSampleVisible choosing m.
BV_HD float ggxVisiblePdf(float3 v, float3 m, float2 a)
{
    return ggxG1(v, a) * fmaxf(0.0f, dot(v, m)) * ggxD(m, a) / v.z;
}

// --- Beckmann (anisotropic) ---------------------------------------------------------------
// Redshift's classic Material default ("Beckmann (Cook-Torrance)"): a sharper peak than GGX
// with almost no glow around it. Same alpha meaning (roughness^2).

BV_HD float beckmannD(float3 m, float2 a)
{
    if (m.z <= 0.0f)
        return 0.0f;
    const float z2 = m.z * m.z;
    const float x = m.x / a.x, y = m.y / a.y;
    return expf(-(x * x + y * y) / z2) / (kPi * a.x * a.y * z2 * z2);
}

// Smith Lambda, Walter et al. 2007's rational fit.
BV_HD float beckmannLambda(float3 w, float2 a)
{
    const float c2 = w.z * w.z;
    if (c2 <= 0.0f)
        return 0.0f;
    const float at = sqrtf((a.x * a.x * w.x * w.x + a.y * a.y * w.y * w.y) / c2); // alpha * tan(theta)
    if (at <= 0.0f)
        return 0.0f;
    const float c = 1.0f / at;
    if (c >= 1.6f)
        return 0.0f;
    return (1.0f - 1.259f * c + 0.396f * c * c) / (3.535f * c + 2.181f * c * c);
}

// Samples a microfacet normal by D(m) cos(m) (slope space: a Gaussian).
BV_HD float3 beckmannSample(float2 a, float u1, float u2)
{
    const float r = sqrtf(-logf(fmaxf(1.0f - u1, 1e-12f)));
    const float phi = 2.0f * kPi * u2;
    return normalize(f3(-r * a.x * cosf(phi), -r * a.y * sinf(phi), 1.0f));
}

// --- either shape: beck = Beckmann, else GGX ---
BV_HD float mfD(float3 m, float2 a, bool beck) { return beck ? beckmannD(m, a) : ggxD(m, a); }
BV_HD float mfLambda(float3 w, float2 a, bool beck) { return beck ? beckmannLambda(w, a) : ggxLambda(w, a); }
BV_HD float mfG1(float3 w, float2 a, bool beck) { return 1.0f / (1.0f + mfLambda(w, a, beck)); }
BV_HD float mfG2(float3 wo, float3 wi, float2 a, bool beck)
{
    return 1.0f / (1.0f + mfLambda(wo, a, beck) + mfLambda(wi, a, beck));
}
BV_HD float3 mfSample(float3 v, float2 a, bool beck, float u1, float u2)
{
    return beck ? beckmannSample(a, u1, u2) : ggxSampleVisible(v, a, u1, u2);
}
// Density of mfSample choosing m (seen from v).
BV_HD float mfPdf(float3 v, float3 m, float2 a, bool beck)
{
    return beck ? beckmannD(m, a) * fmaxf(m.z, 0.0f) : ggxVisiblePdf(v, m, a);
}

// --- Ashikhmin-Shirley (2000) ------------------------------------------------------------
// Redshift's third highlight shape. A Phong-like lobe (exponent from alpha as Blinn-Phong matches
// Beckmann: e = 2 / alpha^2 - 2) with no masking: f = D F / (4 (h.wo) max(n.wo, n.wi)). Sampled as
// Beckmann (close to the same lobe), so mfPdf(.., beck = true) is its density.
BV_HD float ashikhminD(float3 m, float2 a)
{
    if (m.z <= 0.0f)
        return 0.0f;
    const float ex = fmaxf(2.0f / (a.x * a.x) - 2.0f, 0.0f), ey = fmaxf(2.0f / (a.y * a.y) - 2.0f, 0.0f);
    const float s2 = fmaxf(1.0f - m.z * m.z, 0.0f);
    const float e = s2 > 1e-12f ? (ex * m.x * m.x + ey * m.y * m.y) / s2 : 0.5f * (ex + ey);
    // ((e + 2): normalised as Blinn-Phong; the paper's e + 1 read 7% darker than Redshift at roughness 0.6.)
    return sqrtf((ex + 2.0f) * (ey + 2.0f)) * (0.5f / kPi) * powf(m.z, e);
}

// f (without Fresnel and the cosine) and the density of the Beckmann sample that picks wi through h.
BV_HD float ashikhminReflection(float3 wo, float3 wi, float2 a, float3 h, float& pdf)
{
    const float woh = dot(wo, h);
    if (woh <= 0.0f || wi.z <= 0.0f)
    {
        pdf = 0.0f;
        return 0.0f;
    }
    pdf = beckmannD(h, a) * fmaxf(h.z, 0.0f) / (4.0f * woh);
    return ashikhminD(h, a) / (4.0f * woh * fmaxf(fmaxf(wo.z, wi.z), 1e-4f));
}

// --- rough diffuse: EON (Portsmouth, d'Eon et al. 2025; OpenPBR's base_diffuse_roughness) ------
// Fujii's Oren-Nayar for the light that bounces once among the rough bumps, plus the light that
// bounces more than once, so a white rough surface still returns all light (white furnace 1.0).
// r: roughness 0..1. rho: the diffuse colour. Returns f (without the cosine). Cosine sampling suits it.
constexpr float kEonC1 = 0.5f - 2.0f / (3.0f * kPi);
constexpr float kEonC2 = 2.0f / 3.0f - 28.0f / (15.0f * kPi);

// How much light the single-bounce part returns for a direction mu = cos(theta) (the paper's fit).
BV_HD float eonAlbedo(float mu, float r)
{
    const float mc = 1.0f - mu;
    const float gOverPi = mc * (0.0571085289f + mc * (0.491881867f + mc * (-0.332181442f + mc * 0.0714429953f)));
    return (1.0f + r * gOverPi) / (1.0f + kEonC1 * r);
}

BV_HD float3 eonBrdf(float3 rho, float r, float3 wo, float3 wi)
{
    const float muI = wi.z, muO = wo.z;
    const float s = dot(wi, wo) - muI * muO;
    const float sOverT = s > 0.0f ? s / fmaxf(fmaxf(muI, muO), 1e-6f) : s;
    const float aF = 1.0f / (1.0f + kEonC1 * r);
    const float3 single = rho * (kInvPi * aF * (1.0f + r * sOverT));
    const float avg = aF * (1.0f + kEonC2 * r);
    const float3 d = f3(1.0f) - rho * (1.0f - avg);
    const float3 rhoMs = rho * rho * avg * f3(1.0f / d.x, 1.0f / d.y, 1.0f / d.z);
    const float eps = 1.0e-7f;
    const float ms = fmaxf(eps, 1.0f - eonAlbedo(muO, r)) * fmaxf(eps, 1.0f - eonAlbedo(muI, r)) / fmaxf(eps, 1.0f - avg);
    return single + rhoMs * (kInvPi * ms);
}

// Classic Oren-Nayar (the 1994 paper's simplified form), as Redshift's "Oren-Nayar" diffuse model: measured
// against Redshift 2026 (2026-12-01) under directional, rectangle and point lights, sigma = pi x roughness radians
// fits (0.559 / 0.516 of Lambert at roughness 0.5 / 1, measured 0.562 / 0.517). Loses light (not energy
// preserving). (Redshift's dome lights it brighter, nearly as EON: not copied.)
BV_HD float3 orenNayarBrdf(float3 rho, float roughness, float3 wo, float3 wi)
{
    const float s = kPi * roughness, s2 = s * s;
    const float a = 1.0f - 0.5f * s2 / (s2 + 0.33f), b = 0.45f * s2 / (s2 + 0.09f);
    const float ci = fminf(fmaxf(wi.z, 0.0f), 1.0f), co = fminf(fmaxf(wo.z, 0.0f), 1.0f);
    const float li = sqrtf(wi.x * wi.x + wi.y * wi.y), lo = sqrtf(wo.x * wo.x + wo.y * wo.y);
    const float cphi = li > 1e-6f && lo > 1e-6f ? (wi.x * wo.x + wi.y * wo.y) / (li * lo) : 0.0f;
    const float cmin = fminf(ci, co), cmax = fmaxf(fmaxf(ci, co), 1e-4f);
    const float sinAlpha = sqrtf(fmaxf(1.0f - cmin * cmin, 0.0f));
    const float tanBeta = sqrtf(fmaxf(1.0f - cmax * cmax, 0.0f)) / cmax;
    return rho * (kInvPi * (a + b * fmaxf(cphi, 0.0f) * sinAlpha * tanBeta));
}

// OpenPBR anisotropy: roughness and anisotropy (0..1) -> alpha along tangent and bitangent.
BV_HD float2 anisotropicAlpha(float roughness, float anisotropy, float minAlpha)
{
    const float a = roughness * roughness;
    const float k = 1.0f - anisotropy;
    const float at = a * sqrtf(2.0f / (1.0f + k * k));
    return make_float2(fmaxf(at, minAlpha), fmaxf(at * k, minAlpha));
}

// One number for "how rough" (for tables and thresholds).
BV_HD float alphaMean(float2 a) { return sqrtf(a.x * a.y); }

// --- thin film -------------------------------------------------------------------------
// Interference in a thin layer on top of the reflection (soap bubbles, oil, iridescence).
// Airy summation of the two reflections, for s and p polarisation, at three wavelengths
// standing in for red, green and blue. (A spectral version would give slightly smoother
// colours for thick films; this is the common real-time approximation.)

// Complex numbers, just enough for metal bases.
struct Cx
{
    float re, im;
};
BV_HD Cx cx(float r, float i = 0.0f) { return {r, i}; }
BV_HD Cx operator+(Cx a, Cx b) { return {a.re + b.re, a.im + b.im}; }
BV_HD Cx operator-(Cx a, Cx b) { return {a.re - b.re, a.im - b.im}; }
BV_HD Cx operator*(Cx a, Cx b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
BV_HD Cx operator/(Cx a, Cx b)
{
    const float d = b.re * b.re + b.im * b.im;
    return {(a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d};
}
BV_HD float cxAbs2(Cx a) { return a.re * a.re + a.im * a.im; }
BV_HD Cx cxSqrt(Cx a)
{
    const float r = sqrtf(sqrtf(cxAbs2(a)));
    const float t = 0.5f * atan2f(a.im, a.re);
    return {r * cosf(t), r * sinf(t)};
}

// Reflectance of air -> film (IOR filmIor, thickness nm) -> base (complex IOR n3 + i k3)
// at one wavelength, for cos of the incoming angle in air.
BV_HD float thinFilmReflectance(float cosI, float filmIor, float thicknessNm, Cx n3, float wavelengthNm)
{
    const float n1 = 1.0f, n2 = filmIor;
    const float sin2I = fmaxf(0.0f, 1.0f - cosI * cosI);
    const float cos2Sq = 1.0f - sin2I * (n1 * n1) / (n2 * n2);
    if (cos2Sq <= 0.0f)
        return 1.0f; // total reflection at the film
    const float cos2 = sqrtf(cos2Sq);
    // Into the base (complex Snell): cos3 = sqrt(1 - (n1 sinI / n3)^2)
    const Cx s3 = cx(n1 * n1 * sin2I) / (n3 * n3);
    const Cx cos3 = cxSqrt(cx(1.0f) - s3);

    // Fresnel amplitudes, s and p.
    const float r12s = (n1 * cosI - n2 * cos2) / (n1 * cosI + n2 * cos2);
    const float r12p = (n2 * cosI - n1 * cos2) / (n2 * cosI + n1 * cos2);
    const Cx r23s = (cx(n2 * cos2) - n3 * cos3) / (cx(n2 * cos2) + n3 * cos3);
    const Cx r23p = (n3 * cx(cos2) - cx(n2) * cos3) / (n3 * cx(cos2) + cx(n2) * cos3);

    // Phase gained crossing the film twice.
    const float phase = 4.0f * kPi * n2 * thicknessNm * cos2 / wavelengthNm;
    const Cx e = cx(cosf(phase), sinf(phase));

    const Cx rs = (cx(r12s) + r23s * e) / (cx(1.0f) + cx(r12s) * r23s * e);
    const Cx rp = (cx(r12p) + r23p * e) / (cx(1.0f) + cx(r12p) * r23p * e);
    return fminf(1.0f, 0.5f * (cxAbs2(rs) + cxAbs2(rp)));
}

// Complex IOR of a metal from its colour straight on (r) and its edge tint (g), per channel
// (Gulbrandsen 2014, "Artist Friendly Metallic Fresnel").
BV_HD Cx metalIor(float r, float g)
{
    r = fminf(fmaxf(r, 0.0f), 0.99f);
    const float sr = sqrtf(r);
    const float n = g * (1.0f - r) / (1.0f + r) + (1.0f - g) * (1.0f + sr) / (1.0f - sr);
    const float k2 = fmaxf(0.0f, (r * (n + 1.0f) * (n + 1.0f) - (n - 1.0f) * (n - 1.0f)) / (1.0f - r));
    return cx(n, sqrtf(k2));
}

// Thin-film reflectance in RGB over a dielectric base (IOR baseIor).
BV_HD float3 thinFilmDielectric(float cosI, float filmIor, float thicknessNm, float baseIor)
{
    const Cx n3 = cx(baseIor);
    return f3(thinFilmReflectance(cosI, filmIor, thicknessNm, n3, 650.0f),
              thinFilmReflectance(cosI, filmIor, thicknessNm, n3, 532.0f),
              thinFilmReflectance(cosI, filmIor, thicknessNm, n3, 450.0f));
}

// Thin-film reflectance in RGB over a metal (colour f0, edge tint).
BV_HD float3 thinFilmMetal(float cosI, float filmIor, float thicknessNm, float3 f0, float3 tint)
{
    return f3(thinFilmReflectance(cosI, filmIor, thicknessNm, metalIor(f0.x, tint.x), 650.0f),
              thinFilmReflectance(cosI, filmIor, thicknessNm, metalIor(f0.y, tint.y), 532.0f),
              thinFilmReflectance(cosI, filmIor, thicknessNm, metalIor(f0.z, tint.z), 450.0f));
}

BV_HD float3 reflectAbout(float3 wo, float3 m) { return m * (2.0f * dot(wo, m)) - wo; }

BV_HD float3 cosineSample(float u1, float u2)
{
    const float r = sqrtf(u1);
    const float phi = 2.0f * kPi * u2;
    return f3(r * cosf(phi), r * sinf(phi), sqrtf(fmaxf(0.0f, 1.0f - u1)));
}

// Sheen: Estevez and Kulla "Charlie" distribution with Ashikhmin's visibility.
BV_HD float sheenBrdf(float3 wo, float3 wi, float roughness)
{
    const float3 h = normalize(wo + wi);
    if (roughness < 0.0f)
    {
        // The classic Redshift Material's sheen (roughness handed in negative), as measured on a ball under a
        // headlight and under a white dome (Redshift 2026, roughness 0.1 and 0.3): the same sin^(1/r) lobe, but a
        // plain quarter of it (no rise towards grazing angles: ours was 4-5 times brighter at the rim), and
        // weaker at low roughness (0.57 of it at 0.1, 0.94 at 0.3; a straight line between and beyond).
        const float r = -roughness;
        const float invR = 1.0f / r;
        const float sin2 = fmaxf(0.0f, 1.0f - h.z * h.z);
        const float strength = fminf(fmaxf(0.3775f + 1.875f * r, 0.3f), 1.0f);
        return strength * (2.0f + invR) * powf(sin2, 0.5f * invR) / (8.0f * kPi);
    }
    const float invR = 1.0f / roughness;
    const float sin2 = fmaxf(0.0f, 1.0f - h.z * h.z);
    const float d = (2.0f + invR) * powf(sin2, 0.5f * invR) / (2.0f * kPi);
    const float v = 1.0f / (4.0f * (wi.z + wo.z - wi.z * wo.z));
    return d * v;
}

// --- energy tables ---------------------------------------------------------------------
// Directional albedo E(mu, roughness): how much light a lobe returns for a view angle.
// Built once on the CPU, looked up on the GPU. Used to keep rough metals from going dark
// (light bouncing between microfacets more than once) and to balance sheen with the base.

constexpr int kAlbedoTableSize = 32;

// Table axes: u = cos(view angle) 0..1, v = roughness 0..1 (GGX) or 0.05..1 (sheen).
BV_HD float lookupAlbedo(const float* table, float u, float v)
{
    const float n1 = float(kAlbedoTableSize - 1);
    const float x = clamp01(u) * n1, y = clamp01(v) * n1;
    const int x0 = int(x), y0 = int(y);
    const int x1 = x0 < kAlbedoTableSize - 1 ? x0 + 1 : x0, y1 = y0 < kAlbedoTableSize - 1 ? y0 + 1 : y0;
    const float fx = x - float(x0), fy = y - float(y0);
    const float a = table[y0 * kAlbedoTableSize + x0] * (1 - fx) + table[y0 * kAlbedoTableSize + x1] * fx;
    const float b = table[y1 * kAlbedoTableSize + x0] * (1 - fx) + table[y1 * kAlbedoTableSize + x1] * fx;
    return a * (1 - fy) + b * fy;
}

BV_HD float sheenTableV(float roughness) { return (roughness - 0.05f) / 0.95f; }

// Rough glass (GGX): reflection and refraction together return less than all the light, the
// rest being light that would bounce between microfacets again (furnace: 0.964 at roughness 0.3).
// Table of what one bounce returns: cos(view angle), roughness, IOR (1 .. kGlassIorMax), and the
// side (0 = from outside, 1 = from inside the glass).
constexpr int kGlassMu = 16, kGlassRough = 12, kGlassIor = 8;
constexpr float kGlassIorMax = 2.6f;
constexpr int kGlassTableSize = kGlassMu * kGlassRough * kGlassIor * 2;

BV_HD float lookupGlassAlbedo(const float* table, float mu, float roughness, float ior, bool inside)
{
    const float coord[3] = {clamp01(mu) * (kGlassMu - 1), clamp01(roughness) * (kGlassRough - 1),
                            clamp01((ior - 1.0f) / (kGlassIorMax - 1.0f)) * (kGlassIor - 1)};
    const int size[3] = {kGlassMu, kGlassRough, kGlassIor};
    int i0[3];
    float f[3];
    for (int d = 0; d < 3; ++d)
    {
        i0[d] = int(coord[d]);
        if (i0[d] > size[d] - 2)
            i0[d] = size[d] - 2;
        f[d] = coord[d] - float(i0[d]);
    }
    const float* side = table + (inside ? kGlassMu * kGlassRough * kGlassIor : 0);
    float sum = 0.0f;
    for (int corner = 0; corner < 8; ++corner)
    {
        float w = 1.0f;
        int index = 0, stride = 1;
        for (int d = 0; d < 3; ++d)
        {
            const int bit = (corner >> d) & 1;
            w *= bit ? f[d] : 1.0f - f[d];
            index += (i0[d] + bit) * stride;
            stride *= size[d];
        }
        sum += w * side[index];
    }
    return sum;
}

// Anisotropic GGX: its albedo depends on which way round the surface is seen (along or across the
// stretch), which no single roughness reproduces (the nearest, the rms of the two alphas, is off by
// up to 0.2 near grazing: measured 2026-11-25). So a 4D table: cos(view angle), the view's turn
// from the stretched axis (0..90 degrees, the rest by symmetry), sqrt(alpha along the stretch), and
// alpha across / alpha along.
constexpr int kAnisoMu = 16, kAnisoPhi = 6, kAnisoRough = 10, kAnisoRatio = 6;
constexpr int kAnisoTableSize = kAnisoMu * kAnisoPhi * kAnisoRough * kAnisoRatio;

// wo: view direction in the shading frame (x = the stretched tangent); a = (alpha along x, alpha along y), a.x >= a.y.
BV_HD float lookupAnisoAlbedo(const float* table, float3 wo, float2 a)
{
    const float len = sqrtf(wo.x * wo.x + wo.y * wo.y);
    const float turn = len > 1e-6f ? acosf(fminf(fabsf(wo.x) / len, 1.0f)) * (2.0f / kPi) : 0.0f; // 0 along, 1 across
    const float coord[4] = {clamp01(wo.z) * (kAnisoMu - 1), clamp01(turn) * (kAnisoPhi - 1),
                            clamp01(sqrtf(a.x)) * (kAnisoRough - 1), clamp01(a.y / fmaxf(a.x, 1e-6f)) * (kAnisoRatio - 1)};
    const int size[4] = {kAnisoMu, kAnisoPhi, kAnisoRough, kAnisoRatio};
    int i0[4];
    float f[4];
    for (int d = 0; d < 4; ++d)
    {
        i0[d] = int(coord[d]);
        if (i0[d] > size[d] - 2)
            i0[d] = size[d] - 2;
        f[d] = coord[d] - float(i0[d]);
    }
    float sum = 0.0f;
    for (int corner = 0; corner < 16; ++corner)
    {
        float w = 1.0f;
        int index = 0, stride = 1;
        for (int d = 0; d < 4; ++d)
        {
            const int bit = (corner >> d) & 1;
            w *= bit ? f[d] : 1.0f - f[d];
            index += (i0[d] + bit) * stride;
            stride *= size[d];
        }
        sum += w * table[index];
    }
    return sum;
}

} // namespace bv
