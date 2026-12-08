#pragma once

// Lights on the GPU: sampling a point on a light (light sampling), finding a light with a
// bounce ray (so both can be combined with MIS), and the dome's HDRI lookups.
// Include after `params` is declared and after textures.h.
//
// Dome mapping (latitude-longitude): the image's centre column looks down -Z, the top row
// is straight up. rotation turns it around Y.

#include "bv_math.h"
#include "launch_params.h"
#include "textures.h"

namespace bv
{

__device__ __forceinline__ float3 sampleCone(float3 axis, float cosMax, float u1, float u2)
{
    const float cosT = 1.0f - u1 * (1.0f - cosMax);
    const float sinT = sqrtf(fmaxf(0.0f, 1.0f - cosT * cosT));
    const float phi = 2.0f * kPi * u2;
    float3 t, b;
    basis(axis, t, b);
    return normalize(t * (sinT * cosf(phi)) + b * (sinT * sinf(phi)) + axis * cosT);
}

// 1 / solid angle of a cone, from sin^2 of its half angle (stable for tiny cones).
__device__ __forceinline__ float conePdfFromSin2(float sin2)
{
    const float oneMinusCos = sin2 / (1.0f + sqrtf(fmaxf(0.0f, 1.0f - sin2)));
    return 1.0f / (2.0f * kPi * fmaxf(oneMinusCos, 1e-12f));
}

__device__ __forceinline__ float conePdfFromCos(float cosMax)
{
    return conePdfFromSin2(fmaxf(0.0f, 1.0f - cosMax * cosMax));
}

// Spot cone falloff for light leaving towards `dirFromLight`. 1 for plain point lights.
__device__ __forceinline__ float spotFactor(const GpuLight& l, float3 dirFromLight)
{
    if (l.cosOuter < -1.0f)
        return 1.0f;
    const float c = dot(dirFromLight, l.direction);
    if (c <= l.cosOuter)
        return 0.0f;
    if (c >= l.cosInner)
        return 1.0f;
    const float t = (c - l.cosOuter) / fmaxf(l.cosInner - l.cosOuter, 1e-6f);
    return t * t * (3.0f - 2.0f * t);
}

// --- choosing which light to sample ----------------------------------------------------------
// One light is sampled per shading point. Chosen evenly, a dim fill light gets as many samples as the key
// light, and the picture is much noisier than it need be. With LaunchParams::lightPick the choice follows
// what each light is expected to give at the point if nothing is in the way (GpuLight::pick x distance /
// facing), mixed with an even choice (kPickEven) so that a light the guess gets wrong is still sampled.
// Bounce rays that find a light weigh it with the same chance (lightPickPdf), so nothing is counted twice.
#define kPickEven 0.15f

__device__ __forceinline__ float lightPickWeight(const GpuLight& l, float3 x)
{
    if (l.type == LightPoint)
    {
        const float3 d = x - l.position;
        const float d2 = fmaxf(dot(d, d), l.radius * l.radius + 1e-8f);
        float w = l.pick;
        if (l.decay == 0u)
            w /= d2;
        else if (l.decay == 2u)
        {
            const float dist = sqrtf(d2);
            w *= l.falloffStop > l.falloffStart
                     ? fminf(fmaxf((l.falloffStop - dist) / (l.falloffStop - l.falloffStart), 0.0f), 1.0f)
                     : (dist <= l.falloffStart ? 1.0f : 0.0f);
        }
        if (l.cosOuter >= -1.0f && dot(d, l.direction) <= l.cosOuter * sqrtf(d2) && l.radius <= 0.0f)
            w = 0.0f; // outside a spot's cone
        return w;
    }
    if (l.type == LightRect || l.type == LightDisk)
    {
        const float3 d = x - l.position;
        const float d2 = dot(d, d);
        float facing = dot(d, l.direction) / sqrtf(fmaxf(d2, 1e-12f));
        if (l.twoSided)
            facing = fabsf(facing);
        // (Close to a big light its centre says little about how it faces the point: never below a quarter.)
        if (facing <= 0.0f && d2 > l.area)
            return 0.0f; // well behind a one-sided light
        return l.pick * fmaxf(facing, 0.25f) / fmaxf(d2, 0.25f * l.area);
    }
    return l.pick; // directional, dome: the same everywhere
}

// Learned choice (`learned` = a screen tile's running sums of what sampling each light returned there, or null):
// the guess above cannot know what is in the way. Inside a cavity most lights are blocked, and the samples sent
// to them are wasted. So the first surface of a path chooses mostly by what each light has actually given at
// that part of the picture so far, mixed (kPickLearnMix) with the guess so that nothing is ever left out.
#define kPickLearnMix 0.25f

// The chance that light `li` is the one chosen at x.
__device__ inline float lightPickPdf(float3 x, uint32_t li, const float* learned = nullptr)
{
    const float even = 1.0f / float(params.lightCount);
    if (!params.lightPick)
        return even;
    float total = 0.0f, mine = 0.0f;
    for (uint32_t i = 0; i < params.lightCount; ++i)
    {
        const float w = lightPickWeight(params.lights[i], x);
        total += w;
        if (i == li)
            mine = w;
    }
    const float guess = total > 0.0f ? (1.0f - kPickEven) * mine / total + kPickEven * even : even;
    if (!learned)
        return guess;
    float seen = 0.0f;
    for (uint32_t i = 0; i < params.lightCount; ++i)
        seen += learned[i];
    return seen > 0.0f ? (1.0f - kPickLearnMix) * learned[li] / seen + kPickLearnMix * guess : guess;
}

__device__ inline uint32_t pickLight(float3 x, float u, float& pdf);

// The same with a tile's learned sums (null: the guess alone).
__device__ inline uint32_t pickLight(float3 x, float u, float& pdf, const float* learned)
{
    const uint32_t n = params.lightCount;
    if (learned && params.lightPick)
    {
        float seen = 0.0f;
        for (uint32_t i = 0; i < n; ++i)
            seen += learned[i];
        if (seen > 0.0f)
        {
            uint32_t index = n - 1;
            if (u >= kPickLearnMix)
            {
                const float target = (u - kPickLearnMix) / (1.0f - kPickLearnMix) * seen;
                float run = 0.0f;
                for (uint32_t i = 0; i < n; ++i)
                {
                    run += learned[i];
                    if (target < run)
                    {
                        index = i;
                        break;
                    }
                }
            }
            else
            {
                float guessPdf;
                index = pickLight(x, u / kPickLearnMix, guessPdf); // the guess takes this share
            }
            pdf = lightPickPdf(x, index, learned);
            return index;
        }
    }
    return pickLight(x, u, pdf);
}

// Chooses the light to sample at x with the random number u; pdf = the chance of that choice.
__device__ inline uint32_t pickLight(float3 x, float u, float& pdf)
{
    const uint32_t n = params.lightCount;
    const float even = 1.0f / float(n);
    pdf = even;
    if (!params.lightPick)
        return min(uint32_t(u * n), n - 1);
    float total = 0.0f;
    for (uint32_t i = 0; i < n; ++i)
        total += lightPickWeight(params.lights[i], x);
    if (!(total > 0.0f))
        return min(uint32_t(u * n), n - 1);
    uint32_t index;
    if (u < kPickEven)
        index = min(uint32_t(u / kPickEven * n), n - 1);
    else
    {
        const float target = (u - kPickEven) / (1.0f - kPickEven) * total;
        float run = 0.0f;
        index = n - 1;
        for (uint32_t i = 0; i < n; ++i)
        {
            run += lightPickWeight(params.lights[i], x);
            if (target < run)
            {
                index = i;
                break;
            }
        }
    }
    pdf = (1.0f - kPickEven) * lightPickWeight(params.lights[index], x) / total + kPickEven * even;
    return index;
}

// --- dome --------------------------------------------------------------------------------

__device__ __forceinline__ float2 domeUv(const GpuLight& l, float3 dir)
{
    float u = atan2f(dir.x, -dir.z) * (0.5f * kInvPi) + 0.5f - l.rotation;
    u -= floorf(u);
    const float v = acosf(fminf(fmaxf(dir.y, -1.0f), 1.0f)) * kInvPi; // 0 = straight up
    return make_float2(u, v);
}

__device__ __forceinline__ float3 domeDirection(const GpuLight& l, float u, float v)
{
    const float phi = 2.0f * kPi * (u - 0.5f + l.rotation);
    const float theta = kPi * v;
    const float st = sinf(theta);
    return f3(st * sinf(phi), cosf(theta), -st * cosf(phi));
}

__device__ __forceinline__ float3 domeRadiance(const GpuLight& l, float3 dir)
{
    if (l.texture < 0)
        return l.radiance;
    const float2 uv = domeUv(l, dir);
    const float4 t = fetchTexture(l.texture, make_float2(uv.x, 1.0f - uv.y)); // image rows run top-down
    return l.radiance * f3(t.x, t.y, t.z);
}

__device__ __forceinline__ bool domeImportance(const GpuLight& l)
{
    return l.texture >= 0 && params.domeWidth > 0;
}

// Density (per solid angle) of sampleLight choosing `dir` on the dome.
__device__ __forceinline__ float domePdf(const GpuLight& l, float3 dir)
{
    if (!domeImportance(l))
        return 0.25f * kInvPi;
    const float2 uv = domeUv(l, dir);
    const uint32_t w = params.domeWidth, h = params.domeHeight;
    const uint32_t i = min(uint32_t(uv.x * w), w - 1), j = min(uint32_t(uv.y * h), h - 1);
    const float* row = params.domeColCdf + size_t(j) * (w + 1);
    const float pdfUv = (row[i + 1] - row[i]) * (params.domeRowCdf[j + 1] - params.domeRowCdf[j]) * float(w) * float(h);
    const float sinTheta = sinf(kPi * uv.y);
    if (sinTheta <= 1e-6f)
        return 0.0f;
    return pdfUv / (2.0f * kPi * kPi * sinTheta);
}

// Finds the bin whose cumulative range holds u. cdf has n + 1 entries, cdf[0] = 0, cdf[n] = 1.
__device__ __forceinline__ uint32_t findInterval(const float* cdf, uint32_t n, float u, float& frac)
{
    uint32_t lo = 0, hi = n;
    while (hi - lo > 1)
    {
        const uint32_t mid = (lo + hi) / 2;
        if (cdf[mid] <= u)
            lo = mid;
        else
            hi = mid;
    }
    const float width = cdf[lo + 1] - cdf[lo];
    frac = width > 0.0f ? fminf((u - cdf[lo]) / width, 0.99999f) : 0.5f;
    return lo;
}

// An image across a rect / disk light: a, b = position on the light, -1..1 along local X / Y.
// The image reads the right way round looking into the light (as Redshift: u runs along local -X;
// measured 2026-11-24 with a one-corner image seen in a mirror).
__device__ __forceinline__ float3 areaLightImage(const GpuLight& l, float a, float b)
{
    if (l.texture < 0)
        return f3(1.0f);
    const float4 t = fetchTexture(l.texture, make_float2(0.5f - 0.5f * a, 0.5f * b + 0.5f));
    return f3(t.x, t.y, t.z);
}

// The dome's back plate at a screen position (0..1, bottom-left origin, as texture uv) for a camera ray that
// missed everything. False if there's none.
__device__ inline bool backPlateColor(float2 screen, float3& colour)
{
    if (params.domeLight < 0)
        return false;
    const GpuLight& d = params.lights[params.domeLight];
    if (d.backPlate < 0)
        return false;
    // Footprint of a pixel, so a plate bigger than the render reads a matching mip level.
    const float pixel = 1.0f / float(min(params.width, params.height));
    const float4 t = fetchTexture(d.backPlate, screen, pixel);
    float3 c = f3(t.x, t.y, t.z);
    if (d.backPlateHue != 0.0f)
    {
        // Hue turned around the grey axis (luminance kept), degrees as Redshift's Hue.
        const float a = d.backPlateHue * (kPi / 180.0f), cs = cosf(a), sn = sinf(a);
        const float3 r0 = f3(0.213f + cs * 0.787f - sn * 0.213f, 0.715f - cs * 0.715f - sn * 0.715f, 0.072f - cs * 0.072f + sn * 0.928f);
        const float3 r1 = f3(0.213f - cs * 0.213f + sn * 0.143f, 0.715f + cs * 0.285f + sn * 0.140f, 0.072f - cs * 0.072f - sn * 0.283f);
        const float3 r2 = f3(0.213f - cs * 0.213f - sn * 0.787f, 0.715f - cs * 0.715f + sn * 0.715f, 0.072f + cs * 0.928f + sn * 0.072f);
        c = f3(dot(r0, c), dot(r1, c), dot(r2, c));
    }
    if (d.backPlateSaturation != 1.0f)
    {
        const float y = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
        c = f3(y) + (c - f3(y)) * d.backPlateSaturation;
    }
    colour = c * d.backPlateScale;
    return true;
}

// --- cylinder lights ------------------------------------------------------------------------
// A tube: points position + axisU x + axisV cos(theta) + axisW sin(theta), x in -1..1. Only the
// outside shines; the ends are open.

// The surface at (theta): its outward normal and the area of a unit step in (x, theta).
__device__ __forceinline__ float3 cylinderNormal(const GpuLight& l, float cosT, float sinT, float& areaStep)
{
    const float3 around = l.axisW * cosT - l.axisV * sinT; // d(point) / d(theta)
    float3 n = cross(l.axisU, around);
    areaStep = length(n);
    n = n * (1.0f / fmaxf(areaStep, 1e-20f));
    return dot(n, l.axisV * cosT + l.axisW * sinT) < 0.0f ? -n : n;
}

// A point in the light's own coordinates (x along the tube, y / z across).
__device__ __forceinline__ float3 cylinderLocal(const GpuLight& l, float3 v)
{
    const float3 cu = cross(l.axisV, l.axisW), cv = cross(l.axisW, l.axisU), cw = cross(l.axisU, l.axisV);
    const float inv = 1.0f / dot(l.axisU, cu);
    return f3(dot(v, cu) * inv, dot(v, cv) * inv, dot(v, cw) * inv);
}

// --- sampling a light from a shading point -----------------------------------------------

struct LightSample
{
    float3 wi;       // towards the light
    float distance;  // to the light (1e16 for sun and dome)
    float3 radiance; // radiance arriving; for delta lights the light's contribution itself
    float pdf;       // per solid angle (1 for delta lights)
    bool delta;      // can't be hit by a bounce ray (point of zero size, sun of zero size)
};

// A glowing volume (LightVolume): in pathtracer.cu, after the volume code. Not a case of sampleLight: that cost every
// render 1.5% (measured); only the full path tracers' directLight calls it.
__device__ bool volumeLightSample(const GpuLight& l, float3 x, float u1, float u2, LightSample& s, float tau);

__device__ inline bool sampleLight(const GpuLight& l, float3 x, float u1, float u2, LightSample& s)
{
    s.delta = false;
    s.distance = 1e16f;
    switch (l.type)
    {
    case LightPoint:
    {
        const float3 toC = l.position - x;
        const float d2 = dot(toC, toC);
        if (l.radius <= 0.0f)
        {
            const float d = sqrtf(d2);
            s.wi = toC * (1.0f / d);
            s.distance = d;
            // Fade with distance: real light (1 / d^2), none (as at 1 cm), or linear between two distances.
            float fade = 1.0f / d2;
            if (l.decay == 1u)
                fade = 1.0f;
            else if (l.decay == 2u)
                fade = l.falloffStop > l.falloffStart
                           ? fminf(fmaxf((l.falloffStop - d) / (l.falloffStop - l.falloffStart), 0.0f), 1.0f)
                           : (d <= l.falloffStart ? 1.0f : 0.0f);
            s.radiance = l.radiance * (spotFactor(l, -s.wi) * fade);
            s.pdf = 1.0f;
            s.delta = true;
            return d2 > 0.0f;
        }
        const float r2 = l.radius * l.radius;
        if (d2 <= r2)
            return false; // inside the light
        const float sin2 = r2 / d2;
        const float3 axis = toC * (1.0f / sqrtf(d2));
        s.wi = sampleCone(axis, sqrtf(1.0f - sin2), u1, u2);
        const float b = dot(toC, s.wi);
        s.distance = b - sqrtf(fmaxf(0.0f, b * b - (d2 - r2)));
        s.pdf = conePdfFromSin2(sin2);
        s.radiance = l.radiance * spotFactor(l, -axis);
        return true;
    }
    case LightRect:
    case LightDisk:
    {
        float a, b;
        if (l.type == LightRect)
        {
            a = 2.0f * u1 - 1.0f;
            b = 2.0f * u2 - 1.0f;
        }
        else
        {
            const float r = sqrtf(u1), phi = 2.0f * kPi * u2;
            a = r * cosf(phi);
            b = r * sinf(phi);
        }
        const float3 p = l.position + l.axisU * a + l.axisV * b;
        const float3 d = p - x;
        const float d2 = dot(d, d);
        const float dist = sqrtf(d2);
        s.wi = d * (1.0f / dist);
        float cosL = -dot(s.wi, l.direction);
        if (l.twoSided)
            cosL = fabsf(cosL);
        if (cosL <= 1e-6f || l.area <= 0.0f)
            return false; // behind the light
        s.distance = dist;
        s.pdf = d2 / (cosL * l.area);
        s.radiance = l.radiance * areaLightImage(l, a, b);
        return true;
    }
    case LightCylinder:
    {
        // A point anywhere on the tube; one on the far side is swapped for the point straight
        // across (which faces us whenever the first doesn't face away for being edge-on), so
        // every point we can see is reached two ways: density 2 / (4 pi) per unit (x, theta).
        const float a = 2.0f * u1 - 1.0f;
        float cosT = cosf(2.0f * kPi * u2), sinT = sinf(2.0f * kPi * u2);
        float step;
        float3 n = cylinderNormal(l, cosT, sinT, step);
        float3 p = l.position + l.axisU * a + l.axisV * cosT + l.axisW * sinT;
        if (dot(n, x - p) <= 0.0f)
        {
            cosT = -cosT;
            sinT = -sinT;
            n = cylinderNormal(l, cosT, sinT, step);
            p = l.position + l.axisU * a + l.axisV * cosT + l.axisW * sinT;
        }
        const float3 d = p - x;
        const float d2 = dot(d, d);
        const float dist = sqrtf(d2);
        s.wi = d * (1.0f / dist);
        const float cosL = -dot(s.wi, n);
        if (cosL <= 1e-6f || step <= 0.0f)
            return false; // inside the tube, or edge-on
        s.distance = dist;
        s.pdf = d2 / (cosL * 2.0f * kPi * step);
        // Twice: Redshift's cylinder lights a matte or rough surface twice as much as the tube you
        // see in a mirror would (measured 2026-11-25 at 20 and 60 cm: 1.97, 2.05; as if the far wall
        // shone through the near one), while a sharp reflection shows it once. Copied, so tube
        // lights in converted scenes keep their brightness.
        s.radiance = l.radiance * 2.0f;
        return true;
    }
    case LightMesh:
    {
        // A triangle by its share of the area, then a point on it.
        float frac;
        const uint32_t k = l.triFirst + findInterval(params.lightTriCdf + l.cdfFirst, l.triCount, u1, frac);
        const float3 p0 = params.lightTris[3 * k], e1 = params.lightTris[3 * k + 1], e2 = params.lightTris[3 * k + 2];
        const float su = sqrtf(frac);
        const float3 p = p0 + e1 * (1.0f - su) + e2 * (u2 * su);
        const float3 n = normalize(cross(e1, e2));
        const float3 d = p - x;
        const float d2 = dot(d, d);
        const float dist = sqrtf(d2);
        s.wi = d * (1.0f / dist);
        const float cosL = -dot(s.wi, n);
        if (cosL <= 1e-6f || l.area <= 0.0f)
            return false; // its back
        s.distance = dist * 0.9999f; // (stops short of the light's own surface)
        s.pdf = d2 / (cosL * l.area);
        s.radiance = l.radiance;
        return true;
    }
    case LightDirectional:
        if (l.cosAngle >= 0.9999999f)
        {
            s.wi = -l.direction;
            s.radiance = l.radiance;
            s.pdf = 1.0f;
            s.delta = true;
            return true;
        }
        s.wi = sampleCone(-l.direction, l.cosAngle, u1, u2);
        s.pdf = conePdfFromCos(l.cosAngle);
        s.radiance = l.radiance * s.pdf; // irradiance spread over the disc
        return true;
    case LightDome:
    {
        if (!domeImportance(l))
        {
            const float z = 1.0f - 2.0f * u1;
            const float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
            const float phi = 2.0f * kPi * u2;
            s.wi = f3(r * cosf(phi), z, r * sinf(phi));
            s.pdf = 0.25f * kInvPi;
            s.radiance = domeRadiance(l, s.wi);
            return true;
        }
        float fy, fx;
        const uint32_t j = findInterval(params.domeRowCdf, params.domeHeight, u1, fy);
        const float* row = params.domeColCdf + size_t(j) * (params.domeWidth + 1);
        const uint32_t i = findInterval(row, params.domeWidth, u2, fx);
        const float u = (i + fx) / params.domeWidth, v = (j + fy) / params.domeHeight;
        const float sinTheta = sinf(kPi * v);
        if (sinTheta <= 1e-6f)
            return false;
        s.wi = domeDirection(l, u, v);
        const float pdfUv = (row[i + 1] - row[i]) * (params.domeRowCdf[j + 1] - params.domeRowCdf[j]) *
                            float(params.domeWidth) * float(params.domeHeight);
        s.pdf = pdfUv / (2.0f * kPi * kPi * sinTheta);
        s.radiance = domeRadiance(l, s.wi);
        return s.pdf > 0.0f;
    }
    }
    return false;
}

// --- a bounce ray finding a light ---------------------------------------------------------

// Lights with a surface (balls, rectangles, disks). True if the ray from o along d meets the
// light before tMax; returns its radiance and the light-sampling density of that direction.
__device__ inline bool hitAreaLight(const GpuLight& l, float3 o, float3 d, float tMax, float3& radiance, float& pdf)
{
    if (l.type == LightPoint)
    {
        if (l.radius <= 0.0f)
            return false;
        const float3 oc = o - l.position;
        const float b = dot(oc, d);
        const float c = dot(oc, oc) - l.radius * l.radius;
        if (c <= 0.0f)
            return false; // inside
        const float disc = b * b - c;
        if (disc < 0.0f)
            return false;
        const float t = -b - sqrtf(disc);
        if (t <= 0.0f || t >= tMax)
            return false;
        const float d2 = dot(oc, oc);
        pdf = conePdfFromSin2(l.radius * l.radius / d2);
        radiance = l.radiance * spotFactor(l, oc * (1.0f / sqrtf(d2)));
        return true;
    }
    if (l.type == LightCylinder)
    {
        const float3 lo = cylinderLocal(l, o - l.position), ld = cylinderLocal(l, d);
        const float A = ld.y * ld.y + ld.z * ld.z, B = lo.y * ld.y + lo.z * ld.z, C = lo.y * lo.y + lo.z * lo.z - 1.0f;
        if (C <= 0.0f || A <= 1e-20f)
            return false; // inside the tube (its inside doesn't shine), or along it
        const float disc = B * B - A * C;
        if (disc < 0.0f)
            return false;
        const float t = (-B - sqrtf(disc)) / A;
        if (t <= 1e-4f || t >= tMax || fabsf(lo.x + t * ld.x) > 1.0f)
            return false; // (past an open end: through the tube, or onto its dark inside)
        float step;
        const float3 n = cylinderNormal(l, lo.y + t * ld.y, lo.z + t * ld.z, step);
        const float cosL = -dot(d, n);
        if (cosL <= 1e-6f)
            return false;
        pdf = t * t / (cosL * 2.0f * kPi * step);
        radiance = l.radiance;
        return true;
    }
    if (l.type != LightRect && l.type != LightDisk)
        return false;
    float denom = dot(d, l.direction);
    if (denom >= 0.0f && !l.twoSided)
        return false; // the back of the light, which doesn't shine
    if (fabsf(denom) < 1e-12f)
        return false;
    const float t = dot(l.position - o, l.direction) / denom;
    if (t <= 1e-4f || t >= tMax)
        return false;
    const float3 p = o + d * t - l.position;
    const float a = dot(p, l.axisU) / dot(l.axisU, l.axisU);
    const float bb = dot(p, l.axisV) / dot(l.axisV, l.axisV);
    const bool inside = l.type == LightRect ? (fabsf(a) <= 1.0f && fabsf(bb) <= 1.0f) : (a * a + bb * bb <= 1.0f);
    if (!inside)
        return false;
    pdf = t * t / (fabsf(denom) * l.area);
    radiance = l.radiance * areaLightImage(l, a, bb);
    return true;
}

} // namespace bv
