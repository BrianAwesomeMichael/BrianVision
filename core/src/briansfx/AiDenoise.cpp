// Copied from the user's After Effects plug-in project: AfterEffects/DEV/Plugins/BriansEffects/effects/Denoiser/AiDenoise.cpp
// (unchanged; keep in step with that project).
#include "AiDenoise.h"

#include <algorithm>
#include <cstdlib>

namespace ai
{
namespace
{

constexpr int kOverlap = 32; // context pixels on each side of a tile that are thrown away

// Mirrors an out-of-range index back into [0, n). Tiles are padded by mirroring, not by repeating
// the edge: the models use whole-tile statistics, and long smeared edges throw them off.
int Mirror(int i, int n)
{
    if (n == 1)
        return 0;
    const int period = 2 * (n - 1);
    i = std::abs(i) % period;
    return i < n ? i : period - i;
}

} // namespace

bool Denoise(const std::wstring& modelPath, const im::Image& rgb, im::Image& out, std::string& error,
    RunInfo* info, const std::function<bool()>& abort)
{
    std::vector<int64_t> shape;
    if (!InputShape(modelPath, shape, error))
        return false;
    if (shape.size() != 4 || shape[1] != 3 || shape[2] != shape[3] || shape[2] <= 2 * kOverlap)
    {
        error = "Unexpected model input shape";
        return false;
    }

    const int T = static_cast<int>(shape[2]), step = T - 2 * kOverlap;
    const int W = rgb.w, H = rgb.h;
    out.Alloc(W, H, 3);

    Tensor input;
    input.Alloc({1, 3, T, T});
    std::vector<Tensor> result;
    for (int ty = 0; ty < H; ty += step)
        for (int tx = 0; tx < W; tx += step)
        {
            if (abort && abort())
            {
                error = "aborted";
                return false;
            }

            // Tile covers [tx - overlap, tx - overlap + T); outside the frame is mirrored.
            const int x0 = tx - kOverlap, y0 = ty - kOverlap;
            for (int y = 0; y < T; ++y)
            {
                const float* src = rgb.Row(Mirror(y0 + y, H));
                for (int x = 0; x < T; ++x)
                {
                    const float* p = src + Mirror(x0 + x, W) * 3;
                    for (int c = 0; c < 3; ++c)
                        input.data[(static_cast<size_t>(c) * T + y) * T + x] = im::Clamp01(p[c]);
                }
            }

            if (!Run(modelPath, {&input}, result, error, info))
                return false;
            const float* o = result[0].data.data();

            // Keep only the tile's center (the overlap was context).
            for (int y = ty; y < std::min(ty + step, H); ++y)
            {
                float* dst = out.Row(y);
                const int ly = y - y0;
                for (int x = tx; x < std::min(tx + step, W); ++x)
                {
                    const int lx = x - x0;
                    for (int c = 0; c < 3; ++c)
                        dst[x * 3 + c] = o[(static_cast<size_t>(c) * T + ly) * T + lx];
                }
            }
        }
    return true;
}

} // namespace ai
