#pragma once

// Things the plugin's pieces share.

#include "bv/renderer.h"

#include <string>

// The renderer, created on first use (starting CUDA/OptiX takes a moment) and kept between
// renders. Throws if the GPU can't be used.
bv::Renderer& brianVisionRenderer();

// Folder holding BrianVision.mll (and pathtracer.optixir next to it).
const std::string& brianVisionPluginFolder();

// "BrianVision 0.1 build 2026-11-30 20:56": the version and when BrianVision.mll was built (its file date).
// Printed at the start of farm renders and written into every EXR, so mixed builds on the farm can be spotted.
const std::string& brianVisionVersion();
