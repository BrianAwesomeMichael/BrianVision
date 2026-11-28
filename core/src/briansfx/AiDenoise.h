// Copied from the user's After Effects plug-in project: AfterEffects/DEV/Plugins/BriansEffects/effects/Denoiser/AiDenoise.h
// (unchanged; keep in step with that project).
#pragma once

// AI denoising with ONNX models (no After Effects dependencies, so it can be tested offline).
// Runs through the shared ONNX Runtime wrapper (AiRuntime.h).
//
// Models take a fixed-size tile: input "image" [1,3,T,T] RGB 0..1 -> output [1,3,T,T].
// Frames are processed in overlapping tiles, so any frame size works.

#include "AiRuntime.h"
#include "ImageMath.h"

#include <functional>
#include <string>

namespace ai
{

// Denoises a 3ch RGB image (0..1, display values) with the model at modelPath into out (same size).
// abort() is polled between tiles. Returns false with a message in error on failure.
bool Denoise(const std::wstring& modelPath, const im::Image& rgb, im::Image& out, std::string& error,
    RunInfo* info = nullptr, const std::function<bool()>& abort = {});

} // namespace ai
