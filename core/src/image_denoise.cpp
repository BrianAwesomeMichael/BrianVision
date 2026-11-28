#include "image_denoise.h"

#ifdef BV_HAVE_ONNX

#include "briansfx/AiDenoise.h"
#include "briansfx/Denoise.h"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>

namespace bv
{
namespace
{

float srgbEncode(float v)
{
    v = std::clamp(v, 0.0f, 1.0f);
    return v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
}

float srgbDecode(float v)
{
    v = std::clamp(v, 0.0f, 1.0f);
    return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

// The folder of the module (exe or .mll) this code is linked into.
std::wstring moduleFolder()
{
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&moduleFolder), &self);
    wchar_t path[MAX_PATH] = {};
    GetModuleFileNameW(self, path, MAX_PATH);
    std::wstring p(path);
    return p.substr(0, p.find_last_of(L"\\/") + 1);
}

// onnxruntime.dll (with DirectML): BV_ONNXRUNTIME, else our own (the "onnxruntime" folder next to the
// program or plug-in), else the newest After Effects 2024+.
std::wstring findRuntime()
{
    if (const wchar_t* env = _wgetenv(L"BV_ONNXRUNTIME"); env && *env)
        return env;
    namespace fs = std::filesystem;
    {
        const fs::path own = moduleFolder() + L"onnxruntime\\onnxruntime.dll";
        std::error_code ec;
        if (fs::exists(own, ec))
            return own.wstring();
    }
    for (int year = 2030; year >= 2024; --year)
    {
        const fs::path p = L"C:\\Program Files\\Adobe\\Adobe After Effects " + std::to_wstring(year) +
                           L"\\Support Files\\onnxruntime.dll";
        std::error_code ec;
        if (fs::exists(p, ec))
            return p.wstring();
    }
    return L"";
}

// Runs fn(row) for every row on all CPU cores.
template <typename Fn> bool forRows(int count, Fn&& fn)
{
    const int threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            for (int r = t; r < count; r += threads)
                fn(r);
        });
    for (std::thread& th : pool)
        th.join();
    return true;
}

} // namespace

bool imageDenoise(ImageDenoiser kind, float* rgba, uint32_t w, uint32_t h, const NlmSettings& nlm, std::string& error,
                  std::string* deviceName)
{
    const size_t pixels = size_t(w) * h;
    if (!pixels)
        return true;

    // Display values: scale so all but the brightest 0.5% fit, then the sRGB curve.
    std::vector<float> peaks(pixels);
    for (size_t i = 0; i < pixels; ++i)
        peaks[i] = std::max({rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]});
    std::vector<float> sorted = peaks;
    const size_t at = std::min(pixels - 1, size_t(double(pixels) * 0.995));
    std::nth_element(sorted.begin(), sorted.begin() + at, sorted.end());
    const float scale = std::max(1.0f, std::isfinite(sorted[at]) ? sorted[at] : 1.0f);

    im::Image rgb;
    rgb.Alloc(int(w), int(h), 3);
    for (size_t i = 0; i < pixels; ++i)
        for (int c = 0; c < 3; ++c)
        {
            const float v = rgba[i * 4 + c];
            rgb.data[i * 3 + c] = srgbEncode(std::isfinite(v) ? v / scale : 0.0f);
        }

    im::Image clean;
    if (kind == ImageDenoiser::NonLocalMeans)
    {
        im::Image ycc;
        ycc.Alloc(int(w), int(h), 4);
        for (size_t i = 0; i < pixels; ++i)
        {
            dn::RgbToYcc(rgb.data[i * 3], rgb.data[i * 3 + 1], rgb.data[i * 3 + 2], &ycc.data[i * 4]);
            ycc.data[i * 4 + 3] = 1.0f;
        }
        dn::Params p;
        p.sigmaY = nlm.lumaStrength * 0.001f; // the AE effect's Strength -> sigma
        p.sigmaC = nlm.chromaStrength * 0.001f;
        p.searchRadius = std::clamp(nlm.searchRadius, 1, 15);
        im::Image den;
        std::vector<const im::Image*> frames{&ycc};
        if (!dn::NonLocalMeans(frames, p, den, [](int n, auto&& fn) { return forRows(n, fn); }))
        {
            error = "Non-local means failed";
            return false;
        }
        clean.Alloc(int(w), int(h), 3);
        for (size_t i = 0; i < pixels; ++i)
            dn::YccToRgb(&den.data[i * 3], &clean.data[i * 3]);
        if (deviceName)
            *deviceName = "Non-Local Means (CPU)";
    }
    else
    {
        static std::once_flag runtimeOnce;
        std::call_once(runtimeOnce, [] {
            const std::wstring path = findRuntime();
            if (!path.empty())
                ai::SetRuntimePath(path);
        });
        const wchar_t* file = kind == ImageDenoiser::ScunetReal      ? L"scunet_real_psnr.onnx"
                              : kind == ImageDenoiser::ScunetRealGan ? L"scunet_real_gan.onnx"
                                                                     : L"nafnet_sidd_w32.onnx";
        ai::RunInfo info;
        if (!ai::Denoise(ai::ModelPath(file), rgb, clean, error, &info))
        {
            error = "AI denoise: " + error;
            return false;
        }
        if (deviceName)
        {
            const char* name = kind == ImageDenoiser::ScunetReal      ? "AI SCUNet Real"
                               : kind == ImageDenoiser::ScunetRealGan ? "AI SCUNet Real GAN"
                                                                      : "AI NAFNet";
            *deviceName = std::string(name) + " (" + (info.gpu ? "GPU: " : "") + info.device + ")";
        }
    }

    // Back to linear; the brightest pixels (beyond the scale) keep their render values.
    for (size_t i = 0; i < pixels; ++i)
    {
        if (peaks[i] > scale)
            continue;
        for (int c = 0; c < 3; ++c)
            rgba[i * 4 + c] = srgbDecode(clean.data[i * 3 + c]) * scale;
    }
    return true;
}

} // namespace bv

#else

namespace bv
{
bool imageDenoise(ImageDenoiser, float*, uint32_t, uint32_t, const NlmSettings&, std::string& error, std::string*)
{
    error = "AI / non-local means denoising isn't in this build (ONNX Runtime headers not found when built)";
    return false;
}
} // namespace bv

#endif
