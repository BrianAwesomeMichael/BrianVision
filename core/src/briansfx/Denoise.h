// Copied from the user's After Effects plug-in project: AfterEffects/DEV/Plugins/BriansEffects/shared/Denoise.h
// (unchanged; keep in step with that project).
#pragma once

// Denoisers working on 4ch float images laid out as  Y, Cb, Cr, Alpha  (straight, display values).
// No After Effects dependencies - parallelism comes in through a ForRows functor:
//     bool forRows(int count, Fn fn)   runs fn(int row) for row in [0, count), false = aborted.
//
// frames[0] is the frame being cleaned; any further frames are temporal neighbours (same size).
// Neighbour pixels are weighted by their alpha, so transparent / missing frames simply don't count.

#include "ImageMath.h"

#include <cmath>
#include <vector>

namespace dn
{

struct Params
{
    float sigmaY = 0; // expected noise level (std dev, 0..1 units) in luma
    float sigmaC = 0; // ... and in chroma
    int searchRadius = 5;
    int patchRadius = 1; // NLM only
};

// Filtering strength relative to sigma. NLM uses the IPOL recommendation for 3x3 patches
// (h = 0.4 sigma, with the expected 2 sigma^2 of pure noise subtracted from each distance).
constexpr float kNlmH = 0.4f;
constexpr float kBilateralRange = 2.0f;

inline void RgbToYcc(float r, float g, float b, float* ycc)
{
    const float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    ycc[0] = y;
    ycc[1] = (b - y) / 1.8556f;
    ycc[2] = (r - y) / 1.5748f;
}

inline void YccToRgb(const float* ycc, float* rgb)
{
    const float y = ycc[0];
    rgb[0] = y + 1.5748f * ycc[2];
    rgb[2] = y + 1.8556f * ycc[1];
    rgb[1] = (y - 0.2126f * rgb[0] - 0.0722f * rgb[2]) / 0.7152f;
}

inline float FastExpNeg(float x) { return x > 20.0f ? 0.0f : std::exp(-x); } // e^-x, x >= 0

// Accumulators shared by both methods: Y sum, Y weight, Cb sum, Cr sum, C weight, max Y w, max C w.
enum
{
    ACC_Y,
    ACC_WY,
    ACC_CB,
    ACC_CR,
    ACC_WC,
    ACC_MAXY,
    ACC_MAXC,
    ACC_COUNT
};

// Center pixel gets the largest weight any neighbour got (standard NLM trick, avoids over-trusting
// itself), or 1 if nothing matched.
template <typename ForRows> bool Resolve(const im::Image& f0, const im::Image& acc, im::Image& out, ForRows&& forRows)
{
    out.Alloc(f0.w, f0.h, 3);
    return forRows(f0.h, [&](int y) {
        const float* a = acc.Row(y);
        const float* s = f0.Row(y);
        float* d = out.Row(y);
        for (int x = 0; x < f0.w; ++x, a += ACC_COUNT, s += 4, d += 3)
        {
            const float selfY = a[ACC_MAXY] > 0.0f ? a[ACC_MAXY] : 1.0f;
            const float selfC = a[ACC_MAXC] > 0.0f ? a[ACC_MAXC] : 1.0f;
            d[0] = (a[ACC_Y] + selfY * s[0]) / (a[ACC_WY] + selfY);
            d[1] = (a[ACC_CB] + selfC * s[1]) / (a[ACC_WC] + selfC);
            d[2] = (a[ACC_CR] + selfC * s[2]) / (a[ACC_WC] + selfC);
        }
    });
}

// ---------------------------------------------------------------------------------------------
// Non-Local Means: every pixel is the weighted average of pixels in the search window whose
// surrounding patch looks alike. Done offset-by-offset so each patch distance is a box filter.

template <typename ForRows>
bool NonLocalMeans(const std::vector<const im::Image*>& frames, const Params& p, im::Image& out, ForRows&& forRows)
{
    const im::Image& f0 = *frames[0];
    const int W = f0.w, H = f0.h, R = p.searchRadius, P = p.patchRadius;
    const bool doY = p.sigmaY > 0.0f, doC = p.sigmaC > 0.0f;

    im::Image acc;
    acc.Alloc(W, H, ACC_COUNT);
    if (!doY && !doC)
        return Resolve(f0, acc, out, forRows);

    const float twoSigY2 = 2.0f * p.sigmaY * p.sigmaY, twoSigC2 = 2.0f * p.sigmaC * p.sigmaC;
    const float invHY2 = doY ? 1.0f / ((kNlmH * p.sigmaY) * (kNlmH * p.sigmaY)) : 0.0f;
    const float invHC2 = doC ? 1.0f / ((kNlmH * p.sigmaC) * (kNlmH * p.sigmaC)) : 0.0f;
    constexpr float kOutside = 1e6f; // distance for pixels whose partner is off the frame

    im::Image hbox; // horizontal box sums of (dY, dC) for the current offset
    hbox.Alloc(W, H, 2);

    for (size_t t = 0; t < frames.size(); ++t)
    {
        const im::Image& ft = *frames[t];
        for (int dy = -R; dy <= R; ++dy)
            for (int dx = -R; dx <= R; ++dx)
            {
                if (t == 0 && dx == 0 && dy == 0)
                    continue;

                // Pass 1: per-pixel squared differences, box-summed horizontally over the patch.
                bool ok = forRows(H, [&](int y) {
                    float* hb = hbox.Row(y);
                    const int ys = y + dy;
                    if (ys < 0 || ys >= H)
                    {
                        for (int x = 0; x < W; ++x)
                            hb[x * 2] = hb[x * 2 + 1] = kOutside;
                        return;
                    }
                    const float* a = f0.Row(y);
                    const float* b = ft.Row(ys);
                    auto diff = [&](int x, float& dY, float& dC) {
                        const int xs = x + dx;
                        if (x < 0 || x >= W || xs < 0 || xs >= W)
                        {
                            dY = dC = kOutside;
                            return;
                        }
                        const float* pa = a + x * 4;
                        const float* pb = b + xs * 4;
                        const float y0 = pa[0] - pb[0], c1 = pa[1] - pb[1], c2 = pa[2] - pb[2];
                        dY = y0 * y0;
                        dC = 0.5f * (c1 * c1 + c2 * c2);
                    };
                    // Running sum over [x-P, x+P]; out-of-image taps of the patch are skipped.
                    float sY = 0, sC = 0;
                    for (int x = -P; x <= P; ++x)
                        if (x >= 0 && x < W)
                        {
                            float dY, dC;
                            diff(x, dY, dC);
                            sY += dY;
                            sC += dC;
                        }
                    for (int x = 0; x < W; ++x)
                    {
                        hb[x * 2] = sY;
                        hb[x * 2 + 1] = sC;
                        float dY, dC;
                        if (x + P + 1 < W)
                        {
                            diff(x + P + 1, dY, dC);
                            sY += dY;
                            sC += dC;
                        }
                        if (x - P >= 0)
                        {
                            diff(x - P, dY, dC);
                            sY -= dY;
                            sC -= dC;
                        }
                    }
                });
                if (!ok)
                    return false;

                // Pass 2: vertical box -> mean patch distance -> weights -> accumulate.
                ok = forRows(H, [&](int y) {
                    const int ys = y + dy;
                    if (ys < 0 || ys >= H)
                        return;
                    const int y0 = std::max(0, y - P), y1 = std::min(H - 1, y + P);
                    const float* b = ft.Row(ys);
                    float* a = acc.Row(y);

                    for (int x = 0; x < W; ++x)
                    {
                        const int xs = x + dx;
                        if (xs < 0 || xs >= W)
                            continue;

                        float sY = 0, sC = 0;
                        for (int yy = y0; yy <= y1; ++yy)
                        {
                            const float* hb = hbox.Row(yy) + x * 2;
                            sY += hb[0];
                            sC += hb[1];
                        }
                        const int n = (y1 - y0 + 1) * (std::min(W - 1, x + P) - std::max(0, x - P) + 1);
                        const float* q = b + xs * 4;
                        float* ac = a + x * ACC_COUNT;

                        if (doY)
                        {
                            const float w = q[3] * FastExpNeg(std::max(sY / n - twoSigY2, 0.0f) * invHY2);
                            ac[ACC_Y] += w * q[0];
                            ac[ACC_WY] += w;
                            ac[ACC_MAXY] = std::max(ac[ACC_MAXY], w);
                        }
                        if (doC)
                        {
                            const float w = q[3] * FastExpNeg(std::max(sC / n - twoSigC2, 0.0f) * invHC2);
                            ac[ACC_CB] += w * q[1];
                            ac[ACC_CR] += w * q[2];
                            ac[ACC_WC] += w;
                            ac[ACC_MAXC] = std::max(ac[ACC_MAXC], w);
                        }
                    }
                });
                if (!ok)
                    return false;
            }
    }

    // Channels that weren't denoised fall back to the original via self weight = 1, sums = 0.
    return Resolve(f0, acc, out, forRows);
}

// ---------------------------------------------------------------------------------------------
// Bilateral: spatial gaussian x similarity of the pixel values themselves. Much faster, a bit
// blotchier on heavy noise.

template <typename ForRows>
bool Bilateral(const std::vector<const im::Image*>& frames, const Params& p, im::Image& out, ForRows&& forRows)
{
    const im::Image& f0 = *frames[0];
    const int W = f0.w, H = f0.h, R = p.searchRadius;
    const bool doY = p.sigmaY > 0.0f, doC = p.sigmaC > 0.0f;

    im::Image acc;
    acc.Alloc(W, H, ACC_COUNT);
    if (!doY && !doC)
        return Resolve(f0, acc, out, forRows);

    const float sigS = std::max(0.5f, R * 0.5f);
    const float invS = 1.0f / (2.0f * sigS * sigS);
    const float rY = kBilateralRange * p.sigmaY, rC = kBilateralRange * p.sigmaC;
    const float invRY = doY ? 1.0f / (2.0f * rY * rY) : 0.0f;
    const float invRC = doC ? 1.0f / (2.0f * rC * rC) : 0.0f;

    const bool ok = forRows(H, [&](int y) {
        const float* row0 = f0.Row(y);
        float* a = acc.Row(y);
        for (int x = 0; x < W; ++x)
        {
            const float* c = row0 + x * 4;
            float* ac = a + x * ACC_COUNT;
            for (size_t t = 0; t < frames.size(); ++t)
                for (int dy = -R; dy <= R; ++dy)
                {
                    const int ys = y + dy;
                    if (ys < 0 || ys >= H)
                        continue;
                    const float* row = frames[t]->Row(ys);
                    for (int dx = -R; dx <= R; ++dx)
                    {
                        const int xs = x + dx;
                        if (xs < 0 || xs >= W || (t == 0 && dx == 0 && dy == 0))
                            continue;
                        const float* q = row + xs * 4;
                        const float ws = q[3] * FastExpNeg((dx * dx + dy * dy) * invS);
                        if (doY)
                        {
                            const float d = c[0] - q[0];
                            const float w = ws * FastExpNeg(d * d * invRY);
                            ac[ACC_Y] += w * q[0];
                            ac[ACC_WY] += w;
                        }
                        if (doC)
                        {
                            const float d1 = c[1] - q[1], d2 = c[2] - q[2];
                            const float w = ws * FastExpNeg((d1 * d1 + d2 * d2) * invRC);
                            ac[ACC_CB] += w * q[1];
                            ac[ACC_CR] += w * q[2];
                            ac[ACC_WC] += w;
                        }
                    }
                }
            // The center pixel weighs exactly 1 here (spatial and range weights are both 1).
            ac[ACC_MAXY] = doY ? 1.0f : 0.0f;
            ac[ACC_MAXC] = doC ? 1.0f : 0.0f;
        }
    });
    if (!ok)
        return false;
    return Resolve(f0, acc, out, forRows);
}

} // namespace dn
