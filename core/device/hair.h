// Hair BSDF: Chiang, Bitterli, Tappan and Burley 2016, "A Practical and Controllable Hair and Fur
// Model for Production Path Tracing" (the model behind Redshift's / Arnold's / Cycles' principled
// hair). Written from the paper and its description in pbrt-v3 (Pharr, Jakob, Humphreys), not
// copied from either.
//
// The fibre is a cylinder; the BSDF is evaluated in a frame where x runs along the hair, z is the
// view direction made perpendicular to the hair and y completes it. h (-1..1) is where across the
// fibre's width the ray met it. Light leaves by reflecting off the surface (R, p = 0), passing
// through (TT, p = 1), bouncing once inside (TRT, p = 2) and the rest summed (p = 3). Each has a
// longitudinal spread (Mp, from the roughness), an azimuthal spread (Np, from the radial roughness)
// and an attenuation (Ap: Fresnel and absorption sigmaA inside, per unit of the fibre's radius).
//
// f is returned divided by |wi.z| (the caller multiplies by |wi.z|, as for every other lobe).

#pragma once

#include "bv_math.h"

namespace bv
{

struct HairParams
{
    float3 wo;      // view direction, local (x along the hair)
    float3 sigmaA;  // absorption inside the fibre per unit radius
    float3 tintR, tintTT, tintTRT; // colour per lobe (1 = physical)
    float3 diffuseColor;
    float diffuse;  // share of a plain matte lobe around the fibre (0..1)
    float h;        // offset across the fibre, -1..1
    float eta;      // IOR of the fibre
    float betaM;    // longitudinal roughness 0..1
    float betaN;    // azimuthal (radial) roughness 0..1
    float alpha;    // cuticle tilt, radians
};

struct HairEval
{
    float3 f;      // (divided by |wi.z|)
    float3 matte;  // the part of f that isn't the surface reflection (R): for the light AOVs
    float pdf;
    float3 wi; // hairSample: the direction picked (local)
    int lobe;  // hairSample: 0 R, 1 TT, 2 TRT, 3 the rest, -1 the matte lobe
};

// Absorption from the two pigments, each an amount 0..1: eumelanin (brown-black) and pheomelanin
// (red-yellow), as Redshift's Principled Hair: more pheomelanin darkens the hair too (measured in Redshift
// 2026-11-27; a "redness share" of one melanin amount, as Cycles has it, went redder instead). Amount ->
// concentration as Cycles (-log(1 - x)), the pigments' absorption per unit radius from d'Eon et al.
__device__ __forceinline__ float3 hairSigmaFromMelanin(float melanin, float pheomelanin)
{
    const float eu = -logf(fmaxf(1.0f - fminf(fmaxf(melanin, 0.0f), 1.0f), 1e-4f));
    const float pheo = -logf(fmaxf(1.0f - fminf(fmaxf(pheomelanin, 0.0f), 1.0f), 1e-4f));
    return f3(0.506f, 0.841f, 1.653f) * eu + f3(0.343f, 0.733f, 1.924f) * pheo;
}

// Absorption that gives roughly this colour after many bounces through hair (Chiang's fit).
__device__ __forceinline__ float hairDenom(float bn)
{
    const float b2 = bn * bn, b3 = b2 * bn, b4 = b3 * bn, b5 = b4 * bn;
    return 5.969f - 0.215f * bn + 2.532f * b2 - 10.73f * b3 + 5.574f * b4 + 0.245f * b5;
}
__device__ __forceinline__ float3 hairSigmaFromColor(float3 c, float betaN)
{
    const float d = hairDenom(betaN);
    auto one = [&](float x) {
        const float l = logf(fminf(fmaxf(x, 1e-4f), 1.0f)) / d;
        return l * l;
    };
    return f3(one(c.x), one(c.y), one(c.z));
}
// The inverse: the colour a hair of this absorption looks (denoiser albedo, Diffuse Filter AOV).
__device__ __forceinline__ float3 hairColorFromSigma(float3 s, float betaN)
{
    const float d = hairDenom(betaN);
    return f3(expf(-sqrtf(fmaxf(s.x, 0.0f)) * d), expf(-sqrtf(fmaxf(s.y, 0.0f)) * d), expf(-sqrtf(fmaxf(s.z, 0.0f)) * d));
}

namespace hair
{

constexpr int kP = 3; // lobes R, TT, TRT, then the rest

__device__ __forceinline__ float safeSqrt(float x) { return sqrtf(fmaxf(x, 0.0f)); }
__device__ __forceinline__ float safeAsin(float x) { return asinf(fminf(fmaxf(x, -1.0f), 1.0f)); }

// Modified Bessel function of the first kind, order 0 (series).
__device__ __forceinline__ float besselI0(float x)
{
    float val = 0.0f, x2i = 1.0f, fact = 1.0f, i4 = 1.0f;
#pragma unroll
    for (int i = 0; i < 10; ++i)
    {
        if (i > 1)
            fact *= float(i);
        val += x2i / (i4 * fact * fact);
        x2i *= x * x;
        i4 *= 4.0f;
    }
    return val;
}

__device__ __forceinline__ float logBesselI0(float x)
{
    if (x > 12.0f)
        return x + 0.5f * (-logf(2.0f * kPi) + logf(1.0f / x) + 1.0f / (8.0f * x));
    return logf(besselI0(x));
}

// Longitudinal scattering (d'Eon et al. 2011), variance v.
__device__ __forceinline__ float mp(float cosI, float cosO, float sinI, float sinO, float v)
{
    const float a = cosI * cosO / v, b = sinI * sinO / v;
    if (v <= 0.1f)
        return expf(logBesselI0(a) - b - 1.0f / v + 0.6931f + logf(1.0f / (2.0f * v)));
    return expf(-b) * besselI0(a) / (sinhf(1.0f / v) * 2.0f * v);
}

__device__ __forceinline__ float logistic(float x, float s)
{
    x = fabsf(x);
    const float e = expf(-x / s);
    return e / (s * (1.0f + e) * (1.0f + e));
}
__device__ __forceinline__ float logisticCdf(float x, float s) { return 1.0f / (1.0f + expf(-x / s)); }
__device__ __forceinline__ float trimmedLogistic(float x, float s, float a, float b)
{
    return logistic(x, s) / (logisticCdf(b, s) - logisticCdf(a, s));
}
__device__ __forceinline__ float sampleTrimmedLogistic(float u, float s, float a, float b)
{
    const float k = logisticCdf(b, s) - logisticCdf(a, s);
    const float x = -s * logf(1.0f / (u * k + logisticCdf(a, s)) - 1.0f);
    return fminf(fmaxf(x, a), b);
}

__device__ __forceinline__ float phiOf(int p, float gammaO, float gammaT)
{
    return 2.0f * p * gammaT - 2.0f * gammaO + p * kPi;
}

// Azimuthal scattering.
__device__ __forceinline__ float np(float phi, int p, float s, float gammaO, float gammaT)
{
    float d = phi - phiOf(p, gammaO, gammaT);
    while (d > kPi)
        d -= 2.0f * kPi;
    while (d < -kPi)
        d += 2.0f * kPi;
    return trimmedLogistic(d, s, -kPi, kPi);
}

// What the fibre setup gives for one view direction: per-lobe colour and sampling weight.
struct Setup
{
    float sinO, cosO, phiO, gammaO, gammaT, s;
    float v[kP + 1];
    float sin2k[3], cos2k[3];
    float3 ap[kP + 1];
    float apPdf[kP + 1];
};

__device__ __forceinline__ void setup(const HairParams& hp, Setup& S)
{
    S.sinO = hp.wo.x;
    S.cosO = safeSqrt(1.0f - S.sinO * S.sinO);
    S.phiO = atan2f(hp.wo.z, hp.wo.y);
    S.gammaO = safeAsin(hp.h);
    const float bm = fminf(fmaxf(hp.betaM, 0.01f), 1.0f), bn = fminf(fmaxf(hp.betaN, 0.01f), 1.0f);
    const float bm2 = bm * bm, bm4 = bm2 * bm2, bm8 = bm4 * bm4, bm16 = bm8 * bm8, bm20 = bm16 * bm4;
    const float v0 = (0.726f * bm + 0.812f * bm2 + 3.7f * bm20);
    S.v[0] = v0 * v0;
    S.v[1] = 0.25f * S.v[0];
    S.v[2] = 4.0f * S.v[0];
    S.v[3] = S.v[2];
    const float bn2 = bn * bn, bn4 = bn2 * bn2, bn8 = bn4 * bn4, bn16 = bn8 * bn8, bn22 = bn16 * bn4 * bn2;
    S.s = 0.626657069f * (0.265f * bn + 1.194f * bn2 + 5.372f * bn22); // sqrt(pi / 8)
    S.sin2k[0] = sinf(hp.alpha);
    S.cos2k[0] = safeSqrt(1.0f - S.sin2k[0] * S.sin2k[0]);
#pragma unroll
    for (int i = 1; i < 3; ++i)
    {
        S.sin2k[i] = 2.0f * S.cos2k[i - 1] * S.sin2k[i - 1];
        S.cos2k[i] = S.cos2k[i - 1] * S.cos2k[i - 1] - S.sin2k[i - 1] * S.sin2k[i - 1];
    }
    // Inside the fibre: the refracted direction and the path length across it.
    const float sinT = S.sinO / hp.eta;
    const float cosT = safeSqrt(1.0f - sinT * sinT);
    const float etap = safeSqrt(hp.eta * hp.eta - S.sinO * S.sinO) / fmaxf(S.cosO, 1e-5f);
    const float sinGammaT = hp.h / etap;
    const float cosGammaT = safeSqrt(1.0f - sinGammaT * sinGammaT);
    S.gammaT = safeAsin(sinGammaT);
    const float len = 2.0f * cosGammaT / fmaxf(cosT, 1e-5f);
    const float3 T = f3(expf(-hp.sigmaA.x * len), expf(-hp.sigmaA.y * len), expf(-hp.sigmaA.z * len));
    // Attenuation per lobe.
    const float cosGammaO = safeSqrt(1.0f - hp.h * hp.h);
    const float f = fresnelDielectric(S.cosO * cosGammaO, hp.eta);
    S.ap[0] = f3(f);
    S.ap[1] = T * ((1.0f - f) * (1.0f - f));
    S.ap[2] = S.ap[1] * T * f;
    const float3 tf = T * f;
    S.ap[3] = S.ap[2] * T * f3(f / fmaxf(1.0f - tf.x, 1e-4f), f / fmaxf(1.0f - tf.y, 1e-4f), f / fmaxf(1.0f - tf.z, 1e-4f));
    S.ap[0] = S.ap[0] * hp.tintR;
    S.ap[1] = S.ap[1] * hp.tintTT;
    S.ap[2] = S.ap[2] * hp.tintTRT;
    S.ap[3] = S.ap[3] * hp.tintTRT;
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p <= kP; ++p)
    {
        const float3 a = S.ap[p];
        S.apPdf[p] = fmaxf(0.2126f * a.x + 0.7152f * a.y + 0.0722f * a.z, 0.0f);
        sum += S.apPdf[p];
    }
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
    for (int p = 0; p <= kP; ++p)
        S.apPdf[p] = sum > 0.0f ? S.apPdf[p] * inv : (p == 0 ? 1.0f : 0.0f);
}

// The view direction tilted by the cuticle scales for lobe p.
__device__ __forceinline__ void tilt(const Setup& S, int p, float& sinOp, float& cosOp)
{
    if (p == 0)
    {
        sinOp = S.sinO * S.cos2k[1] - S.cosO * S.sin2k[1];
        cosOp = S.cosO * S.cos2k[1] + S.sinO * S.sin2k[1];
    }
    else if (p == 1)
    {
        sinOp = S.sinO * S.cos2k[0] + S.cosO * S.sin2k[0];
        cosOp = S.cosO * S.cos2k[0] - S.sinO * S.sin2k[0];
    }
    else if (p == 2)
    {
        sinOp = S.sinO * S.cos2k[2] + S.cosO * S.sin2k[2];
        cosOp = S.cosO * S.cos2k[2] - S.sinO * S.sin2k[2];
    }
    else
    {
        sinOp = S.sinO;
        cosOp = S.cosO;
    }
    cosOp = fabsf(cosOp);
}

__device__ __forceinline__ HairEval evalWith(const HairParams& hp, const Setup& S, float3 wi)
{
    HairEval e;
    const float sinI = wi.x;
    const float cosI = safeSqrt(1.0f - sinI * sinI);
    const float phi = atan2f(wi.z, wi.y) - S.phiO;
    float3 f = f3(0.0f), matte = f3(0.0f);
    float pdf = 0.0f;
#pragma unroll
    for (int p = 0; p < kP; ++p)
    {
        float sinOp, cosOp;
        tilt(S, p, sinOp, cosOp);
        const float m = mp(cosI, cosOp, sinI, sinOp, S.v[p]);
        const float n = np(phi, p, S.s, S.gammaO, S.gammaT);
        const float3 add = S.ap[p] * (m * n);
        f += add;
        if (p > 0)
            matte += add;
        pdf += m * S.apPdf[p] * n;
    }
    const float m3 = mp(cosI, S.cosO, sinI, S.sinO, S.v[kP]);
    const float3 rest = S.ap[kP] * (m3 * (0.5f * kInvPi));
    f += rest;
    matte += rest;
    pdf += m3 * S.apPdf[kP] * (0.5f * kInvPi);
    // A plain matte lobe around the fibre (Redshift's Diffuse Amount).
    if (hp.diffuse > 0.0f)
    {
        const float3 nLocal = f3(0.0f, hp.h, safeSqrt(1.0f - hp.h * hp.h));
        const float c = fmaxf(dot(wi, nLocal), 0.0f);
        const float3 fd = hp.diffuseColor * (c * kInvPi);
        f = f * (1.0f - hp.diffuse) + fd * hp.diffuse;
        matte = matte * (1.0f - hp.diffuse) + fd * hp.diffuse;
        pdf = pdf * (1.0f - hp.diffuse) + c * kInvPi * hp.diffuse;
    }
    const float inv = 1.0f / fmaxf(fabsf(wi.z), 1e-5f);
    e.f = f * inv;
    e.matte = matte * inv;
    e.pdf = pdf;
    return e;
}

} // namespace hair

__device__ __noinline__ HairEval hairEval(HairParams hp, float3 wi)
{
    hair::Setup S;
    hair::setup(hp, S);
    return hair::evalWith(hp, S, wi);
}

// Picks a lobe by its share of the light, then a direction from it (exactly what evalWith's pdf
// describes). u0 picks the lobe, u1 / u2 the longitudinal angle, u3 the azimuth.
// (pdf 0 = failed.)
__device__ __noinline__ HairEval hairSample(HairParams hp, float u0, float u1, float u2, float u3)
{
    hair::Setup S;
    hair::setup(hp, S);
    float3 wi;
    int lobe = -1; // the matte lobe
    if (hp.diffuse > 0.0f && u0 < hp.diffuse)
    {
        const float3 nLocal = f3(0.0f, hp.h, hair::safeSqrt(1.0f - hp.h * hp.h));
        float3 t, b;
        basis(nLocal, t, b);
        const float r = sqrtf(u1), ph = 2.0f * kPi * u2;
        const float z = hair::safeSqrt(1.0f - u1);
        wi = normalize(t * (r * cosf(ph)) + b * (r * sinf(ph)) + nLocal * z);
    }
    else
    {
        if (hp.diffuse > 0.0f)
            u0 = (u0 - hp.diffuse) / (1.0f - hp.diffuse);
        int p = 0;
        for (; p < hair::kP; ++p)
        {
            if (u0 < S.apPdf[p])
                break;
            u0 -= S.apPdf[p];
        }
        lobe = p;
        float sinOp, cosOp;
        hair::tilt(S, p, sinOp, cosOp);
        const float v = S.v[p];
        u1 = fmaxf(u1, 1e-5f);
        const float cosTheta = 1.0f + v * logf(u1 + (1.0f - u1) * expf(-2.0f / v));
        const float sinTheta = hair::safeSqrt(1.0f - cosTheta * cosTheta);
        const float cosPhi = cosf(2.0f * kPi * u2);
        const float sinI = fminf(fmaxf(-cosTheta * sinOp + sinTheta * cosPhi * cosOp, -1.0f), 1.0f);
        const float cosI = hair::safeSqrt(1.0f - sinI * sinI);
        const float dphi = p < hair::kP ? hair::phiOf(p, S.gammaO, S.gammaT) + hair::sampleTrimmedLogistic(u3, S.s, -kPi, kPi)
                                        : 2.0f * kPi * u3;
        const float phiI = S.phiO + dphi;
        wi = f3(sinI, cosI * cosf(phiI), cosI * sinf(phiI));
    }
    HairEval e = hair::evalWith(hp, S, wi);
    e.wi = wi;
    e.lobe = lobe;
    return e;
}

} // namespace bv
