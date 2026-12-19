#pragma once
#include <mnode/program.h>
#include <cuda_runtime.h>

namespace bv
{
// A native upload is an array of views sharing numbers and pictures.
enum NetworkView : unsigned { Full, Surface, Diffuse, Bump, Cutout, Displace, ViewCount };
struct MNodeProgram
{
    mnode::Program vm;
    cudaTextureObject_t numbers;
    cudaTextureObject_t baked[mnode::Channels];
    unsigned callable = 1;
    bool diffuseDetail = false;
};
struct MNodeCall
{
    const MNodeProgram* program;
    mnode::Point point;
    mnode::Result result;
    unsigned requested = ~0u;
    float footprint = 0;
};
}
