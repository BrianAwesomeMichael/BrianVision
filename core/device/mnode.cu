#include "mnode_gpu.h"

// CUDA linear texture over program.bin floats. Keep all source precision, including
// 16-bit pictures. Hardware bilinear weights have only eight fractional bits.
__device__ inline mnode::Vec3 bvPicture(const mnode::Program& vm, mnode::Picture pic, float u, float v)
{
    const auto tex = reinterpret_cast<const bv::MNodeProgram*>(&vm)->numbers;
    const int n = int(pic.size);
    const float x = (u - floorf(u)) * n - .5f, y = (v - floorf(v)) * n - .5f;
    const int i = int(floorf(x)), j = int(floorf(y));
    const float a = x - i, b = y - j;
    auto mix = [&](int c) {
        auto read = [&](int r, int s) {
            return tex1Dfetch<float>(tex, pic.offset + (((s+n)%n)*n + (r+n)%n)*pic.components + c);
        };
        return (read(i,j)*(1-a) + read(i+1,j)*a)*(1-b) + (read(i,j+1)*(1-a) + read(i+1,j+1)*a)*b;
    };
    const float r = mix(0);
    return pic.components == 1 ? mnode::Vec3{r,r,r} : mnode::Vec3{r,mix(1),mix(2)};
}
#include "mnode_run.h"

extern "C" __device__ void __direct_callable__mnode(bv::MNodeCall* call)
{
    const auto& p = *call->program;
    const unsigned mask = call->requested;
    if (p.vm.stepCount)
    {
        const unsigned view = mask == ~0u ? bv::Full :
            mask == (1u << mnode::Height) ? bv::Bump :
            mask == (1u << mnode::Opacity) ? bv::Cutout :
            mask == (1u << mnode::Sculpt) ? bv::Displace :
            // (Mask or Sculpt wired to a material input: only the full program has them.)
            mask & ((1u << mnode::Mask) | (1u << mnode::Sculpt)) ? bv::Full :
            mask & (1u << mnode::Height) ? bv::Surface : bv::Diffuse;
        const auto& vm = call->program[view].vm;
        call->result = vm.stepCount ? mnode::run(vm, call->point) : mnode::Result{};
    }
    else
    {
        call->result = {};
        for (unsigned k = 0; k < mnode::Channels; ++k)
            if ((mask & (1u << k)) && p.baked[k])
            {
                const float4 c = tex2D<float4>(p.baked[k], call->point.u, 1 - call->point.v);
                call->result.value[k] = {c.x, c.y, c.z};
                call->result.present |= 1u << k;
            }
    }
}
