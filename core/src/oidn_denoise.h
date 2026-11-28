#pragma once

// Intel Open Image Denoise (OIDN 2.x), loaded at run time from an "oidn" folder next to the
// program or plug-in (the build copies it there). Runs on the NVIDIA GPU through CUDA when it can,
// else on the CPU. Adapted from the user's own After Effects Denoiser effect (BriansEffects,
// effects/Denoiser/RenderDenoise.cpp).

#include <cstdint>
#include <string>

namespace bv
{

// color / albedo / normal: width*height float4 each (only RGB read), linear; normal -1..1 (any
// space). out: width*height float4, RGB written, alpha left as it was. quality: 0 fast,
// 1 balanced, 2 high. Returns false with a message if OIDN isn't available or fails.
bool oidnDenoise(const float* color, const float* albedo, const float* normal, float* out, uint32_t width,
                 uint32_t height, int quality, std::string& error, std::string* deviceName = nullptr);

} // namespace bv
