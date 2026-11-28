#pragma once

// Image-only denoisers from the user's After Effects Denoiser effect (BriansEffects), for comparing
// with the render denoisers (OptiX / OIDN):
//   AI models (ONNX, trained on camera / phone noise): SCUNet Real, SCUNet Real GAN, NAFNet SIDD.
//     Run through ONNX Runtime with DirectML on the GPU. The runtime is our own copy (Microsoft's
//     ONNX Runtime 1.20 + DirectML, in <program folder>/onnxruntime/), else After Effects' (2024+);
//     BV_ONNXRUNTIME=<path> overrides. Maya's own copy (1.16, CPU only) is too old.
//     Models: <program folder>/models/*.onnx (the build copies them).
//   Non-local means (CPU): each pixel a weighted average of similar-looking patches nearby.
// Both work on display values, like the AE effect: the linear render is scaled so all but the
// brightest 0.5% fits 0..1, sRGB-encoded, denoised and decoded back (the brightest pixels are left).

#include <cstdint>
#include <string>

namespace bv
{

enum class ImageDenoiser
{
    ScunetReal,    // AI: SCUNet Real (best)
    ScunetRealGan, // AI: SCUNet Real GAN (sharper)
    Nafnet,        // AI: NAFNet SIDD (fastest)
    NonLocalMeans
};

struct NlmSettings
{
    float lumaStrength = 15.0f;   // as the AE effect: 10 = noise of 1% of full range
    float chromaStrength = 25.0f;
    int searchRadius = 5;
};

// rgba: width*height*4 linear floats, denoised in place (alpha kept). False with a message on failure.
bool imageDenoise(ImageDenoiser kind, float* rgba, uint32_t width, uint32_t height, const NlmSettings& nlm,
                  std::string& error, std::string* deviceName = nullptr);

} // namespace bv
