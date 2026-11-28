// Copied from the user's After Effects plug-in project: AfterEffects/DEV/Plugins/BriansEffects/shared/AiRuntime.h
// (unchanged; keep in step with that project).
#pragma once

// Runs ONNX models (no After Effects dependencies, so it can be tested offline).
//
// The ONNX Runtime used is the one already inside After Effects (AE 2024+ ships onnxruntime.dll
// with DirectML), so nothing extra is redistributed. We only rely on the stable C API at version 17
// (ORT 1.17, what AE 2024 ships); newer runtimes stay compatible with it. Models run on the GPU
// with the most memory through DirectML, or on the CPU when that isn't available.
//
// Models are opened on first use and kept (the last few per plug-in). Calls are thread-safe; runs
// of the same model take turns (DirectML sessions must not run concurrently).
//
// Effects using this: add ae_use_ai(<target> MODELS ...) in their CMakeLists (cmake/AEEffect.cmake).

#include <cstdint>
#include <string>
#include <vector>

namespace ai
{

// Use this onnxruntime.dll instead of the host's (offline tests). Call before anything else.
void SetRuntimePath(const std::wstring& path);

// Skip DirectML and run on the CPU (tests / troubleshooting). Call before anything else.
void SetForceCpu(bool cpu);

// <plug-in folder>\models\<file>
std::wstring ModelPath(const wchar_t* file);

struct RunInfo
{
    bool gpu = false;   // ran on DirectML
    std::string device; // adapter name or "CPU"
};

struct Tensor
{
    std::vector<int64_t> shape;
    std::vector<float> data;

    void Alloc(std::vector<int64_t> s)
    {
        shape = std::move(s);
        size_t n = 1;
        for (int64_t d : shape)
            n *= static_cast<size_t>(d);
        data.assign(n, 0.0f);
    }
};

// Shape of the model's first input as declared (-1 = any size). Opens the model.
bool InputShape(const std::wstring& modelPath, std::vector<int64_t>& shape, std::string& error);

// Runs the model: inputs in the model's input order, outputs = all of its outputs in order.
bool Run(const std::wstring& modelPath, const std::vector<const Tensor*>& inputs, std::vector<Tensor>& outputs,
    std::string& error, RunInfo* info = nullptr);

} // namespace ai
