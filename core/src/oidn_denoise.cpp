// Adapted from the user's After Effects Denoiser effect (BriansEffects, effects/Denoiser/RenderDenoise.cpp):
// OIDN loaded at run time, GPU first, CPU as the fallback.
#include "oidn_denoise.h"

#ifdef BV_HAVE_OIDN

#include <windows.h>

#include <OpenImageDenoise/oidn.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <vector>

namespace bv
{
namespace
{

struct OidnApi
{
    HMODULE dll = nullptr;
#define OIDN_FN(name) decltype(&::name) name = nullptr
    OIDN_FN(oidnNewDevice);
    OIDN_FN(oidnCommitDevice);
    OIDN_FN(oidnGetDeviceError);
    OIDN_FN(oidnGetDeviceInt);
    OIDN_FN(oidnReleaseDevice);
    OIDN_FN(oidnGetNumPhysicalDevices);
    OIDN_FN(oidnGetPhysicalDeviceInt);
    OIDN_FN(oidnGetPhysicalDeviceString);
    OIDN_FN(oidnNewBuffer);
    OIDN_FN(oidnWriteBuffer);
    OIDN_FN(oidnReadBuffer);
    OIDN_FN(oidnReleaseBuffer);
    OIDN_FN(oidnNewFilter);
    OIDN_FN(oidnSetFilterImage);
    OIDN_FN(oidnSetFilterBool);
    OIDN_FN(oidnSetFilterInt);
    OIDN_FN(oidnCommitFilter);
    OIDN_FN(oidnExecuteFilter);
    OIDN_FN(oidnReleaseFilter);
#undef OIDN_FN
};

struct OidnState
{
    std::mutex mutex;
    bool tried = false;
    std::string initError;
    OidnApi api;
    OIDNDevice device = nullptr;
    std::string deviceName;
    OIDNFilter filter = nullptr;
    OIDNBuffer color = nullptr, albedo = nullptr, normal = nullptr, output = nullptr;
    uint32_t w = 0, h = 0;
    int quality = -1;

    void releaseFilter()
    {
        for (OIDNBuffer* b : {&color, &albedo, &normal, &output})
            if (*b)
            {
                api.oidnReleaseBuffer(*b);
                *b = nullptr;
            }
        if (filter)
            api.oidnReleaseFilter(filter);
        filter = nullptr;
        w = h = 0;
    }
};

OidnState g_oidn;

bool failed(OidnState& s, std::string& error)
{
    const char* message = nullptr;
    if (s.api.oidnGetDeviceError(s.device, &message) == OIDN_ERROR_NONE)
        return false;
    error = std::string("OIDN: ") + (message ? message : "unknown error");
    return true;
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

bool init(OidnState& s)
{
    if (s.tried)
        return s.device != nullptr;
    s.tried = true;
    const std::wstring path = moduleFolder() + L"oidn\\OpenImageDenoise.dll";
    s.api.dll = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!s.api.dll)
    {
        s.initError = "OIDN: the oidn folder (OpenImageDenoise.dll) is missing next to the plug-in";
        return false;
    }
    bool ok = true;
    auto load = [&](auto& fn, const char* name) {
        fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(GetProcAddress(s.api.dll, name));
        ok &= fn != nullptr;
    };
#define OIDN_LOAD(name) load(s.api.name, #name)
    OIDN_LOAD(oidnNewDevice);
    OIDN_LOAD(oidnCommitDevice);
    OIDN_LOAD(oidnGetDeviceError);
    OIDN_LOAD(oidnGetDeviceInt);
    OIDN_LOAD(oidnReleaseDevice);
    OIDN_LOAD(oidnGetNumPhysicalDevices);
    OIDN_LOAD(oidnGetPhysicalDeviceInt);
    OIDN_LOAD(oidnGetPhysicalDeviceString);
    OIDN_LOAD(oidnNewBuffer);
    OIDN_LOAD(oidnWriteBuffer);
    OIDN_LOAD(oidnReadBuffer);
    OIDN_LOAD(oidnReleaseBuffer);
    OIDN_LOAD(oidnNewFilter);
    OIDN_LOAD(oidnSetFilterImage);
    OIDN_LOAD(oidnSetFilterBool);
    OIDN_LOAD(oidnSetFilterInt);
    OIDN_LOAD(oidnCommitFilter);
    OIDN_LOAD(oidnExecuteFilter);
    OIDN_LOAD(oidnReleaseFilter);
#undef OIDN_LOAD
    if (!ok)
    {
        s.initError = "OIDN: OpenImageDenoise.dll is too old (needs 2.x)";
        return false;
    }
    for (OIDNDeviceType type : {OIDN_DEVICE_TYPE_DEFAULT, OIDN_DEVICE_TYPE_CPU})
    {
        s.device = s.api.oidnNewDevice(type);
        if (!s.device)
            continue;
        s.api.oidnCommitDevice(s.device);
        if (!failed(s, s.initError))
            break;
        s.api.oidnReleaseDevice(s.device);
        s.device = nullptr;
    }
    if (!s.device)
        return false;
    s.initError.clear();
    const int type = s.api.oidnGetDeviceInt(s.device, "type");
    s.deviceName = type == OIDN_DEVICE_TYPE_CPU ? "OIDN CPU" : "OIDN GPU";
    for (int id = 0; id < s.api.oidnGetNumPhysicalDevices(); ++id)
        if (s.api.oidnGetPhysicalDeviceInt(id, "type") == type)
        {
            const char* name = s.api.oidnGetPhysicalDeviceString(id, "name");
            s.deviceName += std::string(": ") + (name ? name : "");
            break;
        }
    return true;
}

// Renderers can write NaN / inf / negatives; the network wants none of them (and computes in fp16).
std::vector<float> sanitized(const float* src, size_t count, float lo, float hi)
{
    std::vector<float> v(src, src + count);
    for (float& f : v)
        f = std::isfinite(f) ? std::min(std::max(f, lo), hi) : 0.0f;
    return v;
}

} // namespace

bool oidnDenoise(const float* color, const float* albedo, const float* normal, float* out, uint32_t w, uint32_t h,
                 int quality, std::string& error, std::string* deviceName)
{
    OidnState& s = g_oidn;
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init(s))
    {
        error = s.initError;
        return false;
    }
    const size_t count = size_t(w) * h * 4;
    const size_t bytes = count * sizeof(float);
    const int q = quality <= 0 ? OIDN_QUALITY_FAST : quality == 1 ? OIDN_QUALITY_BALANCED : OIDN_QUALITY_HIGH;
    if (!s.filter || s.w != w || s.h != h || s.quality != q)
    {
        s.releaseFilter();
        s.filter = s.api.oidnNewFilter(s.device, "RT");
        auto image = [&](OIDNBuffer& buf, const char* name) {
            buf = s.api.oidnNewBuffer(s.device, bytes);
            // RGB out of RGBA pixels: 16 bytes apart.
            s.api.oidnSetFilterImage(s.filter, name, buf, OIDN_FORMAT_FLOAT3, w, h, 0, 4 * sizeof(float), 0);
        };
        image(s.color, "color");
        image(s.albedo, "albedo");
        image(s.normal, "normal");
        image(s.output, "output");
        s.api.oidnSetFilterBool(s.filter, "hdr", true);
        s.api.oidnSetFilterInt(s.filter, "quality", q);
        s.api.oidnCommitFilter(s.filter);
        if (failed(s, error))
        {
            s.releaseFilter();
            return false;
        }
        s.w = w;
        s.h = h;
        s.quality = q;
    }
    s.api.oidnWriteBuffer(s.color, 0, bytes, sanitized(color, count, 0.0f, 65504.0f).data());
    s.api.oidnWriteBuffer(s.albedo, 0, bytes, sanitized(albedo, count, 0.0f, 1.0f).data());
    s.api.oidnWriteBuffer(s.normal, 0, bytes, sanitized(normal, count, -1.0f, 1.0f).data());
    s.api.oidnExecuteFilter(s.filter);
    std::vector<float> result(count);
    s.api.oidnReadBuffer(s.output, 0, bytes, result.data());
    if (failed(s, error))
    {
        s.releaseFilter();
        return false;
    }
    for (size_t i = 0; i < size_t(w) * h; ++i)
        for (int k = 0; k < 3; ++k)
            out[i * 4 + k] = result[i * 4 + k];
    if (deviceName)
        *deviceName = s.deviceName;
    return true;
}

} // namespace bv

#else

namespace bv
{
bool oidnDenoise(const float*, const float*, const float*, float*, uint32_t, uint32_t, int, std::string& error,
                 std::string*)
{
    error = "OIDN: this build has no Open Image Denoise (OIDN_DIR not found when it was built)";
    return false;
}
} // namespace bv

#endif
