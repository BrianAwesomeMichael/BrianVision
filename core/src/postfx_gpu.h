#pragma once

// Post FX on the GPU (see bv/postfx.h for what each effect does). Reads the render's passes where
// they already are (the renderer's running sums on the GPU), so a slider change costs a few
// milliseconds: no copies of the passes to the CPU.

#include "bv/postfx.h"

#include <cuda_runtime.h>

#include <map>
#include <memory>
#include <string>

namespace bv
{

struct PostGpuInputs
{
    int width = 0, height = 0;
    const float4* beauty = nullptr; // device RGBA (the image as shown: raw or denoised)
    const float4* counts = nullptr; // device: the render's beauty sums (.w = samples per pixel)
    struct Pass
    {
        const float4* sums = nullptr; // device running sums (divide by counts)
        bool single = false;          // one value (in .x)
        bool ratio = false;           // .x / .y (the ray distance guides)
    };
    const float4* normals = nullptr; // device: summed first-hit normals (xyz) and depth (w), / counts
    const float4* cover = nullptr;   // device: the albedo sums; .w = camera samples that hit something
    const float* objectIds = nullptr; // device: object under each pixel (always there)
    const float4* objectCover = nullptr; // device: the two main objects per pixel + sample counts (AOV renders)
    float3 camRight = {1, 0, 0}, camUp = {0, 1, 0};
    std::map<std::string, Pass> passes;
    std::map<int, std::vector<float>> groupIds; // Post FX group -> the object IDs of its objects in this scene
    bool motionRaw = false;
    float motionMax = 8.0f;
};

class PostFxGpu
{
public:
    PostFxGpu();
    ~PostFxGpu();
    // out: device RGBA, width*height (alpha copied from the beauty).
    void run(const PostFxSettings& s, const PostGpuInputs& in, float4* out, cudaStream_t stream);

private:
    struct Impl;
    std::unique_ptr<Impl> m_;
};

} // namespace bv
