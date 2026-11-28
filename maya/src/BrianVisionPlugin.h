#pragma once

// Things the plugin's pieces share.

#include "bv/renderer.h"

#include <string>

// The renderer, created on first use (starting CUDA/OptiX takes a moment) and kept between
// renders. Throws if the GPU can't be used.
bv::Renderer& brianVisionRenderer();

// Folder holding BrianVision.mll (and pathtracer.optixir next to it).
const std::string& brianVisionPluginFolder();
