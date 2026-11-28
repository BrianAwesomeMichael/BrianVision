// The light of a blackbody (glowing hot matter: fire, embers): Planck's law integrated against the CIE 1931 colour
// matching functions (380-770 nm in 10 nm steps; the curves as Wyman, Sloan and Shirley's 2013 multi-lobe Gaussian
// fit), converted to linear Rec.709. One fixed, arbitrary unit for every temperature, so hotter is brighter (steeply:
// about T^4 overall, much steeper in the visible at low temperatures). Used by the GPU (volume glow) and the CPU
// (light-sampling weights, the brightness at the volume's reference temperature).
#pragma once

#include "bv_math.h"

#include <cmath>

namespace bv
{

// r, g, b: linear Rec.709; Y: luminance (same unit). All 0 below 100 K.
BV_HD inline void blackbodyRgb(float kelvin, float& r, float& g, float& b, float& Y)
{
    r = g = b = Y = 0.0f;
    if (!(kelvin > 100.0f))
        return;
    float X = 0.0f, Z = 0.0f;
    for (int i = 0; i < 40; ++i)
    {
        const float nm = 380.0f + 10.0f * float(i);
        const float um = nm * 1e-3f;
        const float e = expf(14387.769f / (um * kelvin)); // hc / (lambda k T), lambda in micrometres
        if (!(e < 1e30f))
            continue;
        const float B = 1.0f / (um * um * um * um * um * (e - 1.0f));
        auto lobe = [](float x, float mu, float s1, float s2) {
            const float t = (x - mu) / (x < mu ? s1 : s2);
            return expf(-0.5f * t * t);
        };
        X += B * (1.056f * lobe(nm, 599.8f, 37.9f, 31.0f) + 0.362f * lobe(nm, 442.0f, 16.0f, 26.7f) -
                  0.065f * lobe(nm, 501.1f, 20.4f, 26.2f));
        Y += B * (0.821f * lobe(nm, 568.8f, 46.9f, 40.5f) + 0.286f * lobe(nm, 530.9f, 16.3f, 31.1f));
        Z += B * (1.217f * lobe(nm, 437.0f, 11.8f, 36.0f) + 0.681f * lobe(nm, 459.0f, 26.0f, 13.8f));
    }
    r = fmaxf(3.2404542f * X - 1.5371385f * Y - 0.4985314f * Z, 0.0f);
    g = fmaxf(-0.9692660f * X + 1.8760108f * Y + 0.0415560f * Z, 0.0f);
    b = fmaxf(0.0556434f * X - 0.2040259f * Y + 1.0572252f * Z, 0.0f);
}

} // namespace bv
