#include "textures.h"
#include "tiff.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#pragma comment(lib, "dxgi.lib")
#endif

#include <cuda_fp16.h>
#include <stb_image.h>
#include <tinyexr.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>

namespace fs = std::filesystem;

#define BV_TEX_CUDA(call)                                                                                \
    do                                                                                                   \
    {                                                                                                    \
        const cudaError_t e_ = (call);                                                                   \
        if (e_ != cudaSuccess)                                                                           \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e_) + " (" #call ")"); \
    } while (0)

namespace bv
{
namespace
{

struct Decoded
{
    uint32_t width = 0, height = 0;
    bool isFloat = false;
    std::vector<uint8_t> rgba8;  // 8-bit images
    std::vector<float> rgbaF;    // 16-bit and float images
};

std::string lower(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

// Reads up to `limit` bytes of a file in one go (0 = all of it). Image libraries read in small
// pieces, and on a network drive each piece is a round trip: an 8K JPEG took 8 s that way.
bool readFile(const std::string& file, std::vector<unsigned char>& bytes, size_t limit = 0)
{
    std::ifstream in(fs::path(file), std::ios::binary);
    if (!in)
        return false;
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size <= 0)
        return false;
    in.seekg(0, std::ios::beg);
    const size_t want = limit ? std::min<size_t>(limit, size_t(size)) : size_t(size);
    bytes.resize(want);
    in.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(want));
    return size_t(in.gcount()) == want;
}

// File date + size: a changed file is loaded again. Empty if it can't be found.
std::string fileStamp(const std::string& file)
{
    std::error_code ec;
    const auto size = fs::file_size(file, ec);
    if (ec)
        return {};
    const auto time = fs::last_write_time(file, ec);
    if (ec)
        return {};
    return std::to_string(size) + "@" + std::to_string(time.time_since_epoch().count());
}

// Local texture cache (like Redshift's): images on network drives are copied to a local folder the
// first time they're read and read from there afterwards while the original's date and size are
// unchanged. Folder: %LOCALAPPDATA%\BrianVision\TextureCache (BV_TEXTURE_CACHE_DIR to move it,
// BV_TEXTURE_CACHE=0 to turn it off), trimmed to BV_TEXTURE_CACHE_GB (default 20) oldest-first.
const fs::path& textureCacheDir()
{
    static const fs::path dir = []() -> fs::path {
        const char* off = std::getenv("BV_TEXTURE_CACHE");
        if (off && std::string(off) == "0")
            return {};
        if (const char* d = std::getenv("BV_TEXTURE_CACHE_DIR"); d && *d)
            return fs::path(d);
        if (const char* local = std::getenv("LOCALAPPDATA"); local && *local)
            return fs::path(local) / "BrianVision" / "TextureCache";
        return {};
    }();
    return dir;
}

bool onNetworkDrive(const std::string& file)
{
#ifdef _WIN32
    const fs::path p(file);
    const std::wstring root = p.root_name().wstring();
    if (root.size() >= 2 && (root[0] == L'\\' || root[0] == L'/') && (root[1] == L'\\' || root[1] == L'/'))
        return true; // \\server\share
    if (root.empty())
        return false;
    return GetDriveTypeW((root + L"\\").c_str()) == DRIVE_REMOTE;
#else
    (void)file;
    return false;
#endif
}

fs::path cacheFileFor(const std::string& file, const std::string& stamp)
{
    uint64_t h = 1469598103934665603ull; // FNV-1a of the path and its stamp
    for (const char c : lower(file) + "|" + stamp)
    {
        h ^= uint8_t(c);
        h *= 1099511628211ull;
    }
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(h));
    return textureCacheDir() / (std::string(hex) + "_" + fs::path(file).filename().string());
}

// Keeps the cache under its size limit (oldest files go first). Once per program run.
void trimTextureCache()
{
    static std::once_flag once;
    std::call_once(once, [] {
        const char* gb = std::getenv("BV_TEXTURE_CACHE_GB");
        const double limit = (gb && std::atof(gb) > 0.0 ? std::atof(gb) : 20.0) * 1024.0 * 1024.0 * 1024.0;
        std::error_code ec;
        std::vector<std::pair<fs::file_time_type, fs::path>> files;
        double total = 0.0;
        for (const auto& e : fs::directory_iterator(textureCacheDir(), ec))
            if (e.is_regular_file(ec))
            {
                total += double(e.file_size(ec));
                files.push_back({e.last_write_time(ec), e.path()});
            }
        if (total <= limit)
            return;
        std::sort(files.begin(), files.end());
        for (const auto& [time, path] : files)
        {
            if (total <= 0.8 * limit)
                break;
            const double size = double(fs::file_size(path, ec));
            if (fs::remove(path, ec))
                total -= size;
        }
    });
}

// Reads an image file's bytes (up to `limit`, 0 = all), through the local cache for network files.
bool readImageBytes(const std::string& file, std::string stamp, std::vector<unsigned char>& bytes, size_t limit = 0)
{
    if (textureCacheDir().empty() || !onNetworkDrive(file))
        return readFile(file, bytes, limit);
    if (stamp.empty())
        stamp = fileStamp(file);
    const fs::path cached = cacheFileFor(file, stamp);
    std::error_code ec;
    if (!stamp.empty() && fs::exists(cached, ec) && readFile(cached.string(), bytes, limit))
    {
        if (!limit)
            fs::last_write_time(cached, fs::file_time_type::clock::now(), ec); // recently used: kept longest
        return true;
    }
    if (!readFile(file, bytes, limit))
        return false;
    if (!limit && !stamp.empty())
    {
        // Keep a copy (written under a temporary name, then renamed, so a half-written file is never read).
        fs::create_directories(textureCacheDir(), ec);
        const fs::path temp = cached.string() + "." + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) + ".part";
        {
            std::ofstream out(temp, std::ios::binary);
            out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        }
        fs::rename(temp, cached, ec);
        if (ec)
            fs::remove(temp, ec);
        trimTextureCache();
    }
    return true;
}

bool decode(const std::string& file, const std::string& stamp, Decoded& out, std::string& error)
{
    std::vector<unsigned char> bytes;
    if (!readImageBytes(file, stamp, bytes))
    {
        error = "couldn't read the file";
        return false;
    }
    const std::string ext = lower(fs::path(file).extension().string());
    if (ext == ".exr")
    {
        float* rgba = nullptr;
        int w = 0, h = 0;
        const char* err = nullptr;
        if (LoadEXRFromMemory(&rgba, &w, &h, bytes.data(), bytes.size(), &err) != TINYEXR_SUCCESS)
        {
            error = err ? err : "unreadable EXR";
            if (err)
                FreeEXRErrorMessage(err);
            return false;
        }
        out.width = uint32_t(w);
        out.height = uint32_t(h);
        out.isFloat = true;
        out.rgbaF.assign(rgba, rgba + size_t(w) * h * 4);
        std::free(rgba);
        return true;
    }

    if (tiff::isTiff(bytes.data(), bytes.size()))
    {
        if (!tiff::decode(bytes.data(), bytes.size(), out.width, out.height, out.rgba8, out.rgbaF, error))
            return false;
        out.isFloat = !out.rgbaF.empty();
        return true;
    }

    const stbi_uc* mem = bytes.data();
    const int len = int(std::min<size_t>(bytes.size(), size_t(INT32_MAX)));
    int w = 0, h = 0, n = 0;
    if (stbi_is_hdr_from_memory(mem, len))
    {
        float* p = stbi_loadf_from_memory(mem, len, &w, &h, &n, 4);
        if (!p)
        {
            error = stbi_failure_reason() ? stbi_failure_reason() : "unreadable image";
            return false;
        }
        out.rgbaF.assign(p, p + size_t(w) * h * 4);
        stbi_image_free(p);
        out.isFloat = true;
    }
    else if (stbi_is_16_bit_from_memory(mem, len))
    {
        stbi_us* p = stbi_load_16_from_memory(mem, len, &w, &h, &n, 4);
        if (!p)
        {
            error = stbi_failure_reason() ? stbi_failure_reason() : "unreadable image";
            return false;
        }
        out.rgbaF.resize(size_t(w) * h * 4);
        for (size_t i = 0; i < out.rgbaF.size(); ++i)
            out.rgbaF[i] = p[i] / 65535.0f;
        stbi_image_free(p);
        out.isFloat = true;
    }
    else
    {
        stbi_uc* p = stbi_load_from_memory(mem, len, &w, &h, &n, 4);
        if (!p)
        {
            error = stbi_failure_reason() ? stbi_failure_reason() : "unreadable image";
            return false;
        }
        out.rgba8.assign(p, p + size_t(w) * h * 4);
        stbi_image_free(p);
    }
    out.width = uint32_t(w);
    out.height = uint32_t(h);
    return true;
}

float srgbToLinear(float c)
{
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

float linearToSrgb(float c)
{
    c = std::clamp(c, 0.0f, 1.0f);
    return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

// Runs fn(y0, y1) over strips of rows on several threads when the image is big enough to be worth it.
template <class F>
void parallelRows(uint32_t rows, size_t pixels, F&& fn)
{
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const uint32_t threads = pixels < (1u << 18) ? 1u : std::min<uint32_t>(std::min(hw, 16u), rows);
    if (threads <= 1)
    {
        fn(0u, rows);
        return;
    }
    std::vector<std::thread> workers;
    const uint32_t step = (rows + threads - 1) / threads;
    for (uint32_t t = 1; t < threads; ++t)
        if (t * step < rows)
            workers.emplace_back([&fn, t, step, rows]() { fn(t * step, std::min(rows, (t + 1) * step)); });
    fn(0u, std::min(rows, step));
    for (std::thread& t : workers)
        t.join();
}

// Linear 0..1 (in 65536 steps) to an sRGB byte: a table instead of a pow() per channel.
const uint8_t* linearToSrgbTable()
{
    static const std::vector<uint8_t> table = [] {
        std::vector<uint8_t> t(65536);
        for (uint32_t i = 0; i < t.size(); ++i)
            t[i] = uint8_t(linearToSrgb(i / 65535.0f) * 255.0f + 0.5f);
        return t;
    }();
    return table.data();
}

// One mip level from the one above: each pixel the average of (up to) 2x2 pixels.
std::vector<float> halve(const std::vector<float>& src, uint32_t w, uint32_t h, uint32_t& nw, uint32_t& nh)
{
    nw = std::max(1u, w / 2);
    nh = std::max(1u, h / 2);
    std::vector<float> dst(size_t(nw) * nh * 4);
    const uint32_t outW = nw;
    parallelRows(nh, size_t(w) * h, [&](uint32_t ya, uint32_t yb) {
        for (uint32_t y = ya; y < yb; ++y)
            for (uint32_t x = 0; x < outW; ++x)
            {
                const uint32_t x0 = std::min(x * 2, w - 1), x1 = std::min(x * 2 + 1, w - 1);
                const uint32_t y0 = std::min(y * 2, h - 1), y1 = std::min(y * 2 + 1, h - 1);
                for (int c = 0; c < 4; ++c)
                    dst[(size_t(y) * outW + x) * 4 + c] =
                        0.25f * (src[(size_t(y0) * w + x0) * 4 + c] + src[(size_t(y0) * w + x1) * 4 + c] +
                                 src[(size_t(y1) * w + x0) * 4 + c] + src[(size_t(y1) * w + x1) * 4 + c]);
            }
    });
    return dst;
}

bool mipmapsOff()
{
    const char* v = std::getenv("BV_NO_MIPMAPS");
    return v && *v && *v != '0';
}

std::string resolvePath(const std::string& path, const std::string& folder)
{
    fs::path p(path);
    if (p.is_relative() && !folder.empty())
        p = fs::path(folder) / p;
    return p.string();
}

bool wantsSrgb(const TextureRef& ref, bool isColor, bool isFloatFile)
{
    switch (ref.colorSpace)
    {
    case ColorSpace::SRGB:
        return true;
    case ColorSpace::Linear:
    case ColorSpace::Raw:
    case ColorSpace::ACEScg:
        return false;
    default:
        return isColor && !isFloatFile;
    }
}

bool isFloatFile(const std::string& path)
{
    const std::string ext = lower(fs::path(path).extension().string());
    if (ext == ".tif" || ext == ".tiff")
    {
        // Float TIFFs (displacement, HDR paintings) are linear like EXRs; 8/16-bit ones are sRGB like PNGs.
        tiff::Info info;
        std::string error;
        return tiff::readInfoFromFile(path, info, error) && info.isFloat();
    }
    return ext == ".exr" || ext == ".hdr";
}

// Width and height from the file's header only (the first 64 KB read in one go; the whole file
// if the header lies further in). The pixels are decoded later, in parallel.
bool probe(const std::string& file, const std::string& stamp, uint32_t& w, uint32_t& h, std::string& error)
{
    const std::string ext = lower(fs::path(file).extension().string());
    if (ext == ".tif" || ext == ".tiff")
    {
        // TIFFs often keep their header at the end of the file: read just the header, wherever it is,
        // instead of the whole (often 50-250 MB) file.
        tiff::Info info;
        if (tiff::readInfoFromFile(file, info, error))
        {
            w = info.width;
            h = info.height;
            return true;
        }
        // not a TIFF after all (a renamed PNG or JPEG?): fall through to the other readers
    }
    for (size_t limit : {size_t(64) << 10, size_t(0)})
    {
        std::vector<unsigned char> bytes;
        if (!readImageBytes(file, stamp, bytes, limit))
        {
            if (limit)
                continue; // smaller than the limit: read it whole
            error = "couldn't read the file";
            return false;
        }
        if (ext == ".exr")
        {
            EXRVersion version;
            if (ParseEXRVersionFromMemory(&version, bytes.data(), bytes.size()) != TINYEXR_SUCCESS)
            {
                error = "unreadable EXR";
                continue;
            }
            EXRHeader header;
            InitEXRHeader(&header);
            const char* err = nullptr;
            if (ParseEXRHeaderFromMemory(&header, &version, bytes.data(), bytes.size(), &err) != TINYEXR_SUCCESS)
            {
                error = err ? err : "unreadable EXR";
                if (err)
                    FreeEXRErrorMessage(err);
                continue;
            }
            w = uint32_t(header.data_window.max_x - header.data_window.min_x + 1);
            h = uint32_t(header.data_window.max_y - header.data_window.min_y + 1);
            FreeEXRHeader(&header);
            return true;
        }
        int iw = 0, ih = 0, n = 0;
        if (stbi_info_from_memory(bytes.data(), int(bytes.size()), &iw, &ih, &n))
        {
            w = uint32_t(iw);
            h = uint32_t(ih);
            return true;
        }
        error = stbi_failure_reason() ? stbi_failure_reason() : "unreadable image";
    }
    return false;
}

} // namespace

TextureManager::~TextureManager() { releaseAll(); }

void TextureManager::release(Pooled& p)
{
    if (p.object)
        cudaDestroyTextureObject(p.object);
    if (p.array)
        cudaFreeArray(p.array);
    if (p.mip)
        cudaFreeMipmappedArray(p.mip);
    p = Pooled{};
}

void TextureManager::clear()
{
    objects_.clear();
    textures_.clear();
    udimMap_.clear();
    cache_.clear();
    jobs_.clear();
    warnings.clear();
    uploadsThisScene_ = 0;
    filesLoaded = filesReused = 0;
    for (auto& [key, p] : pool_)
        p.used = false;
    cudaFree(dObjects_);
    cudaFree(dTextures_);
    cudaFree(dUdimMap_);
    dObjects_ = nullptr;
    dTextures_ = nullptr;
    dUdimMap_ = nullptr;
}

void TextureManager::releaseAll()
{
    clear();
    for (auto& [key, p] : pool_)
        release(p);
    pool_.clear();
    if (fallback_)
        cudaDestroyTextureObject(fallback_);
    if (fallbackArray_)
        cudaFreeArray(fallbackArray_);
    fallback_ = 0;
    fallbackArray_ = nullptr;
    gpuBytes = 0;
}

// Looks the file up (header only) and gives it a slot in objects_: filled now from the kept images
// when the file is unchanged, otherwise by upload() once the file is decoded.
int32_t TextureManager::createObject(const std::string& file, bool srgb, bool clampEdges, uint32_t& w, uint32_t& h)
{
    const std::string key = file + (srgb ? "|srgb" : "|linear") + (clampEdges ? "|clamp" : "|wrap");
    for (const Job& j : jobs_)
        if (j.key == key)
        {
            // Asked for twice before upload (e.g. as colour and as data): share the waiting slot.
            w = j.probeWidth;
            h = j.probeHeight;
            return j.object;
        }
    const std::string stamp = fileStamp(file);
    if (stamp.empty())
    {
        warnings.push_back("PROBLEM: texture not found: '" + file + "'");
        return -1;
    }
    const auto it = pool_.find(key);
    if (it != pool_.end() && (it->second.stamp == stamp || it->second.used))
    {
        // Unchanged since it was loaded (or already part of this scene: not swapped mid-scene).
        if (!it->second.used)
            ++filesReused;
        it->second.used = true;
        w = it->second.width;
        h = it->second.height;
        objects_.push_back(it->second.object);
        return int32_t(objects_.size() - 1);
    }
    Job job;
    std::string error;
    if (!probe(file, stamp, job.probeWidth, job.probeHeight, error))
    {
        warnings.push_back(file + ": " + error);
        return -1;
    }
    if (it != pool_.end())
    {
        release(it->second); // the file changed (and this scene doesn't use the old one): loaded again
        pool_.erase(it);
    }
    job.file = file;
    job.key = key;
    job.stamp = stamp;
    job.srgb = srgb;
    job.clampEdges = clampEdges;
    {
        // GPU size: 8-bit images 4 bytes a pixel, everything else (16-bit, float) 8; mip levels add a third.
        const std::string ext = lower(fs::path(file).extension().string());
        bool wide = ext == ".exr" || ext == ".hdr";
        if (ext == ".tif" || ext == ".tiff")
        {
            tiff::Info info;
            std::string ignored;
            wide = tiff::readInfoFromFile(file, info, ignored) && (info.bitsPerSample > 8 || info.isFloat());
        }
        job.estimate = size_t(job.probeWidth) * job.probeHeight * (wide ? 8u : 4u) * 4u / 3u;
    }
    objects_.push_back(0);
    job.object = int32_t(objects_.size() - 1);
    w = job.probeWidth;
    h = job.probeHeight;
    jobs_.push_back(std::move(job));
    return int32_t(objects_.size() - 1);
}

// Halves a decoded image `times` times (each pixel the average of 2x2; 8-bit sRGB averaged as linear light).
static void shrink(Decoded& img, uint32_t times, bool srgb)
{
    for (uint32_t t = 0; t < times && img.width > 1 && img.height > 1; ++t)
    {
        uint32_t nw = 0, nh = 0;
        if (img.isFloat)
        {
            img.rgbaF = halve(img.rgbaF, img.width, img.height, nw, nh);
        }
        else
        {
            const uint32_t w = img.width, h = img.height;
            nw = std::max(1u, w / 2);
            nh = std::max(1u, h / 2);
            float lut[256];
            for (int i = 0; i < 256; ++i)
                lut[i] = srgb ? srgbToLinear(i / 255.0f) : i / 255.0f;
            const uint8_t* toSrgb = linearToSrgbTable();
            std::vector<uint8_t> dst(size_t(nw) * nh * 4);
            const std::vector<uint8_t>& src = img.rgba8;
            parallelRows(nh, size_t(w) * h, [&](uint32_t ya, uint32_t yb) {
                for (uint32_t y = ya; y < yb; ++y)
                    for (uint32_t x = 0; x < nw; ++x)
                    {
                        const uint32_t x0 = std::min(x * 2, w - 1), x1 = std::min(x * 2 + 1, w - 1);
                        const uint32_t y0 = std::min(y * 2, h - 1), y1 = std::min(y * 2 + 1, h - 1);
                        for (int c = 0; c < 4; ++c)
                        {
                            const bool linear = !srgb || c == 3; // alpha is never sRGB
                            auto v = [&](uint32_t xx, uint32_t yy) {
                                const uint8_t b = src[(size_t(yy) * w + xx) * 4 + c];
                                return linear ? b / 255.0f : lut[b];
                            };
                            const float avg = 0.25f * (v(x0, y0) + v(x1, y0) + v(x0, y1) + v(x1, y1));
                            dst[(size_t(y) * nw + x) * 4 + c] =
                                linear ? uint8_t(std::clamp(avg, 0.0f, 1.0f) * 255.0f + 0.5f)
                                       : toSrgb[uint32_t(std::clamp(avg, 0.0f, 1.0f) * 65535.0f + 0.5f)];
                        }
                    }
            });
            img.rgba8.swap(dst);
        }
        img.width = nw;
        img.height = nh;
    }
}

// Decodes one file, builds its mip levels and makes the GPU texture (runs on a worker thread).
void TextureManager::build(Job& job)
{
    Decoded img;
    if (!decode(job.file, job.stamp, img, job.error))
        return;
    if (job.reduce)
        shrink(img, job.reduce, job.srgb);
    const uint32_t w = img.width, h = img.height;
    Pooled& out = job.result;
    out.width = w;
    out.height = h;
    out.stamp = job.stamp;
    const bool srgb = job.srgb;

    cudaTextureDesc td = {};
    td.addressMode[0] = td.addressMode[1] = job.clampEdges ? cudaAddressModeClamp : cudaAddressModeWrap;
    td.filterMode = cudaFilterModeLinear;
    td.normalizedCoords = 1;

    const uint32_t levels = mipmapsOff() ? 1u : 1u + uint32_t(std::floor(std::log2(double(std::max(w, h)))));
    if (levels > 1)
    {
        // Mip levels, built from linear values (8-bit sRGB decoded with a table, re-encoded with one).
        // Level 0 is the file as it is; level 1 is averaged straight from it (no full-size float
        // copy); every step splits the image into strips over several threads.
        const bool floats = img.isFloat;
        float lut[256];
        for (int i = 0; i < 256; ++i)
            lut[i] = (srgb && !floats) ? srgbToLinear(i / 255.0f) : i / 255.0f;
        const cudaChannelFormatDesc desc = floats ? cudaCreateChannelDescHalf4() : cudaCreateChannelDesc<uchar4>();
        BV_TEX_CUDA(cudaMallocMipmappedArray(&out.mip, &desc, make_cudaExtent(w, h, 0), levels));
        std::vector<float> level;
        uint32_t lw = w, lh = h;
        for (uint32_t l = 0; l < levels; ++l)
        {
            if (l == 1)
            {
                // Halve level 0 straight from the decoded pixels.
                const uint32_t nw = std::max(1u, w / 2), nh = std::max(1u, h / 2);
                level.assign(size_t(nw) * nh * 4, 0.0f);
                parallelRows(nh, size_t(w) * h, [&](uint32_t y0, uint32_t y1) {
                    for (uint32_t y = y0; y < y1; ++y)
                        for (uint32_t x = 0; x < nw; ++x)
                        {
                            const uint32_t xs[2] = {std::min(x * 2, w - 1), std::min(x * 2 + 1, w - 1)};
                            const uint32_t ys[2] = {std::min(y * 2, h - 1), std::min(y * 2 + 1, h - 1)};
                            for (int c = 0; c < 4; ++c)
                            {
                                float sum = 0.0f;
                                for (int j = 0; j < 2; ++j)
                                    for (int i = 0; i < 2; ++i)
                                    {
                                        const size_t k = (size_t(ys[j]) * w + xs[i]) * 4 + c;
                                        if (floats)
                                            sum += (srgb && c != 3) ? srgbToLinear(img.rgbaF[k]) : img.rgbaF[k];
                                        else
                                            sum += c == 3 ? img.rgba8[k] * (1.0f / 255.0f) : lut[img.rgba8[k]];
                                    }
                                level[(size_t(y) * nw + x) * 4 + c] = 0.25f * sum;
                            }
                        }
                });
                lw = nw;
                lh = nh;
            }
            else if (l > 1)
            {
                uint32_t nw, nh;
                level = halve(level, lw, lh, nw, nh);
                lw = nw;
                lh = nh;
            }
            cudaArray_t a = nullptr;
            BV_TEX_CUDA(cudaGetMipmappedArrayLevel(&a, out.mip, l));
            const size_t count = size_t(lw) * lh * 4;
            if (floats)
            {
                std::vector<__half> half(count);
                parallelRows(lh, count / 4, [&](uint32_t y0, uint32_t y1) {
                    for (size_t i = size_t(y0) * lw * 4; i < size_t(y1) * lw * 4; ++i)
                    {
                        float v = l > 0 ? level[i] : img.rgbaF[i];
                        if (l == 0 && srgb && (i % 4) != 3)
                            v = srgbToLinear(v);
                        half[i] = __float2half(v);
                    }
                });
                const size_t pitch = size_t(lw) * 4 * sizeof(__half);
                BV_TEX_CUDA(cudaMemcpy2DToArray(a, 0, 0, half.data(), pitch, pitch, lh, cudaMemcpyHostToDevice));
                out.bytes += pitch * lh;
            }
            else
            {
                const size_t pitch = size_t(lw) * 4;
                if (l == 0)
                    BV_TEX_CUDA(cudaMemcpy2DToArray(a, 0, 0, img.rgba8.data(), pitch, pitch, lh, cudaMemcpyHostToDevice));
                else
                {
                    std::vector<uint8_t> bytes(count);
                    const uint8_t* toSrgb = linearToSrgbTable();
                    parallelRows(lh, count / 4, [&](uint32_t y0, uint32_t y1) {
                        for (size_t i = size_t(y0) * lw * 4; i < size_t(y1) * lw * 4; ++i)
                        {
                            const float v = std::clamp(level[i], 0.0f, 1.0f);
                            bytes[i] = (srgb && (i % 4) != 3) ? toSrgb[uint32_t(v * 65535.0f + 0.5f)]
                                                              : uint8_t(v * 255.0f + 0.5f);
                        }
                    });
                    BV_TEX_CUDA(cudaMemcpy2DToArray(a, 0, 0, bytes.data(), pitch, pitch, lh, cudaMemcpyHostToDevice));
                }
                out.bytes += pitch * lh;
            }
        }
        td.readMode = floats ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
        td.sRGB = (!floats && srgb) ? 1 : 0;
        td.mipmapFilterMode = cudaFilterModeLinear;
        td.maxMipmapLevelClamp = float(levels - 1);
        td.minMipmapLevelClamp = 0.0f;
        td.maxAnisotropy = 1;
        cudaResourceDesc rd = {};
        rd.resType = cudaResourceTypeMipmappedArray;
        rd.res.mipmap.mipmap = out.mip;
        BV_TEX_CUDA(cudaCreateTextureObject(&out.object, &rd, &td, nullptr));
        return;
    }

    if (img.isFloat)
    {
        // Half floats: half the memory of floats, plenty for colour and data.
        std::vector<__half> half(img.rgbaF.size());
        for (size_t i = 0; i < half.size(); ++i)
        {
            float v = img.rgbaF[i];
            if (srgb && (i % 4) != 3)
                v = srgbToLinear(v);
            half[i] = __float2half(v);
        }
        const cudaChannelFormatDesc desc = cudaCreateChannelDescHalf4();
        BV_TEX_CUDA(cudaMallocArray(&out.array, &desc, w, h));
        const size_t pitch = size_t(w) * 4 * sizeof(__half);
        BV_TEX_CUDA(cudaMemcpy2DToArray(out.array, 0, 0, half.data(), pitch, pitch, h, cudaMemcpyHostToDevice));
        td.readMode = cudaReadModeElementType;
        out.bytes += pitch * h;
    }
    else
    {
        const cudaChannelFormatDesc desc = cudaCreateChannelDesc<uchar4>();
        BV_TEX_CUDA(cudaMallocArray(&out.array, &desc, w, h));
        const size_t pitch = size_t(w) * 4;
        BV_TEX_CUDA(cudaMemcpy2DToArray(out.array, 0, 0, img.rgba8.data(), pitch, pitch, h, cudaMemcpyHostToDevice));
        td.readMode = cudaReadModeNormalizedFloat;
        td.sRGB = srgb ? 1 : 0; // the texture hardware decodes sRGB on read
        out.bytes += pitch * h;
    }
    cudaResourceDesc rd = {};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = out.array;
    BV_TEX_CUDA(cudaCreateTextureObject(&out.object, &rd, &td, nullptr));
}

// Texture budget. Loading more textures than the GPU has room for doesn't fail on Windows: the driver
// pages GPU memory to system memory and the render runs 10-40x slower (measured: BV_Test.mb, 12.8 GB of
// textures on a 16 GB card, 22 min instead of ~1 min). So before decoding: if the waiting files won't
// fit in the free memory (less reserveBytes for the rest of the scene), the biggest ones are loaded a mip
// level down (half the width and height, a quarter of the memory) until they do, each with a warning.
// Textures that fit are untouched. BV_TEXTURE_BUDGET_MB=<n> sets the budget, BV_TEXTURE_BUDGET=0 turns it off.
// Windows' own allowance of GPU memory for this program on the CUDA device (what it may use before Windows
// starts moving its memory out), and how much of it the program uses now. The allowance is smaller than the
// card and shrinks as other programs use the GPU; CUDA's "free memory" doesn't know about it (measured on a
// 16 GB card: CUDA said 12.3 GB free, the render slowed 20x at 10.9 GB and ran at full speed at 8.6 GB).
static bool windowsGpuAllowance(size_t& allowance, size_t& used)
{
#ifdef _WIN32
    int device = 0;
    cudaDeviceProp prop;
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&prop, device) != cudaSuccess)
        return false;
    IDXGIFactory4* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))))
        return false;
    bool ok = false;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0; !ok && factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i)
    {
        DXGI_ADAPTER_DESC1 desc;
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && std::memcmp(&desc.AdapterLuid, prop.luid, sizeof(LUID)) == 0)
        {
            IDXGIAdapter3* adapter3 = nullptr;
            if (SUCCEEDED(adapter->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter3))))
            {
                DXGI_QUERY_VIDEO_MEMORY_INFO info;
                if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
                {
                    allowance = size_t(info.Budget);
                    used = size_t(info.CurrentUsage);
                    ok = true;
                }
                adapter3->Release();
            }
        }
        adapter->Release();
    }
    factory->Release();
    return ok;
#else
    (void)allowance;
    (void)used;
    return false;
#endif
}

// GPU memory in use by every program on the CUDA device, and the card's size, from NVIDIA's management
// library (nvml.dll, installed with the driver; loaded at run time, nothing to link).
static bool gpuMemoryInUse(size_t& usedByAll, size_t& cardTotal)
{
#ifdef _WIN32
    struct NvmlMemory
    {
        unsigned long long total, free, used;
    };
    using Init = int (*)();
    using ByPci = int (*)(const char*, void**);
    using MemoryInfo = int (*)(void*, NvmlMemory*);
    static HMODULE lib = LoadLibraryA("nvml.dll");
    if (!lib)
        return false;
    static const Init init = reinterpret_cast<Init>(GetProcAddress(lib, "nvmlInit_v2"));
    static const ByPci byPci = reinterpret_cast<ByPci>(GetProcAddress(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
    static const MemoryInfo memoryInfo = reinterpret_cast<MemoryInfo>(GetProcAddress(lib, "nvmlDeviceGetMemoryInfo"));
    if (!init || !byPci || !memoryInfo)
        return false;
    static const bool started = init() == 0;
    if (!started)
        return false;
    int device = 0;
    cudaDeviceProp prop;
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&prop, device) != cudaSuccess)
        return false;
    char pci[32];
    std::snprintf(pci, sizeof pci, "%08x:%02x:%02x.0", unsigned(prop.pciDomainID), unsigned(prop.pciBusID), unsigned(prop.pciDeviceID));
    void* handle = nullptr;
    NvmlMemory memory{};
    if (byPci(pci, &handle) != 0 || memoryInfo(handle, &memory) != 0)
        return false;
    usedByAll = size_t(memory.used);
    cardTotal = size_t(memory.total);
    return true;
#else
    (void)usedByAll;
    (void)cardTotal;
    return false;
#endif
}

void TextureManager::fitToMemory()
{
    if (const char* off = std::getenv("BV_TEXTURE_BUDGET"); off && std::string(off) == "0")
        return;
    size_t freeBytes = 0, totalBytes = 0;
    if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess)
        return;
    // What can be used without Windows paging GPU memory: the card, less what every program uses now, less
    // what Windows holds back. Measured (RTX 5080 16 GB, other programs using 4 GB): Windows settled this
    // program's allowance at 9.75 GB = 16.3 - 4.0 - 2.6, so the hold-back is taken as 16% of the card.
    // (Windows' allowance asked up front says 15.2 GB: it is only cut once the memory is taken.)
    size_t usedByAll = 0, cardTotal = 0, allowance = 0, usedByUs = 0;
    const bool haveAll = gpuMemoryInUse(usedByAll, cardTotal);
    const bool haveAllowance = windowsGpuAllowance(allowance, usedByUs);
    if (haveAll)
    {
        const size_t held = cardTotal / 100 * 16;
        freeBytes = std::min(freeBytes, cardTotal > usedByAll + held ? cardTotal - usedByAll - held : 0);
    }
    if (haveAllowance)
        freeBytes = std::min(freeBytes, allowance > usedByUs ? allowance - usedByUs : 0);
    // The reserve is for what the scene loads after its textures; later uploads in the same scene (the dome
    // light's image, after the geometry) only keep a little working room.
    const size_t reserve = uploadsThisScene_++ == 0 ? reserveBytes : size_t(256) << 20;
    if (std::getenv("BV_TIMING"))
        std::printf("BV_TIMING   GPU memory: card %.0f MB, in use by all programs %.0f MB, Windows allows this program %.0f MB "
                    "(using %.0f MB); room taken as %.0f MB, of which %.0f MB kept for the rest of the scene\n",
                    double(cardTotal) / 1048576.0, double(usedByAll) / 1048576.0, double(allowance) / 1048576.0,
                    double(usedByUs) / 1048576.0, double(freeBytes) / 1048576.0, double(reserve) / 1048576.0);
    size_t budget = freeBytes > reserve ? freeBytes - reserve : 0;
    if (const char* mb = std::getenv("BV_TEXTURE_BUDGET_MB"); mb && std::atof(mb) > 0.0)
        budget = size_t(std::atof(mb) * 1024.0 * 1024.0);
    auto bytesOf = [](const Job& j) { return j.estimate >> (2 * j.reduce); };
    size_t total = 0;
    for (const Job& j : jobs_)
        total += bytesOf(j);
    const size_t wanted = total;
    while (total > budget)
    {
        // The biggest texture that is still at least 1024 pixels on its long side after one more halving.
        Job* biggest = nullptr;
        for (Job& j : jobs_)
            if ((std::max(j.probeWidth, j.probeHeight) >> (j.reduce + 1)) >= 1024 && (!biggest || bytesOf(j) > bytesOf(*biggest)))
                biggest = &j;
        if (!biggest)
            break;
        total -= bytesOf(*biggest);
        ++biggest->reduce;
        total += bytesOf(*biggest);
    }
    if (total == wanted)
        return;
    const auto mb = [](size_t b) { return std::to_string(size_t(double(b) / (1024.0 * 1024.0) + 0.5)); };
    warnings.push_back("Textures need " + mb(wanted) + " MB but the GPU has room for " + mb(budget) +
                       " MB: the biggest are loaded smaller (now " + mb(total) + " MB)" +
                       (total > budget ? "; still too much, the render will be slow." : "."));
    for (const Job& j : jobs_)
        if (j.reduce)
            warnings.push_back(j.file + ": loaded at " + std::to_string(std::max(1u, j.probeWidth >> j.reduce)) + "x" +
                               std::to_string(std::max(1u, j.probeHeight >> j.reduce)) + " instead of " +
                               std::to_string(j.probeWidth) + "x" + std::to_string(j.probeHeight) + " to fit GPU memory.");
}

// Decodes the waiting files on several threads (file reading and decompression dominate; each
// thread uploads its own result, so only a few decoded images are in memory at once).
void TextureManager::runJobs()
{
    if (jobs_.empty())
        return;
    fitToMemory();
    int device = 0;
    cudaGetDevice(&device);
    const unsigned hw = std::max(2u, std::thread::hardware_concurrency());
    const size_t threads = std::min<size_t>(jobs_.size(), std::min(8u, std::max(2u, hw / 2)));
    std::atomic<size_t> next{0};
    auto work = [&]() {
        cudaSetDevice(device);
        for (size_t i = next++; i < jobs_.size(); i = next++)
        {
            try
            {
                const auto t0 = std::chrono::steady_clock::now();
                build(jobs_[i]);
                static const bool timing = std::getenv("BV_TIMING") != nullptr;
                if (timing)
                    std::printf("BV_TIMING   %s: %ux%u, %.2f s\n", jobs_[i].file.c_str(), jobs_[i].result.width,
                                jobs_[i].result.height,
                                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            catch (const std::exception& e)
            {
                jobs_[i].error = e.what();
            }
        }
    };
    std::vector<std::thread> workers;
    for (size_t t = 1; t < threads; ++t)
        workers.emplace_back(work);
    work();
    for (std::thread& t : workers)
        t.join();

    for (Job& job : jobs_)
    {
        if (job.error.empty() && job.result.object)
        {
            job.result.used = true;
            objects_[job.object] = job.result.object;
            pool_[job.key] = job.result;
            ++filesLoaded;
            continue;
        }
        release(job.result);
        warnings.push_back(job.file + ": " + (job.error.empty() ? std::string("couldn't be loaded") : job.error));
        if (!fallback_)
        {
            const cudaChannelFormatDesc desc = cudaCreateChannelDesc<uchar4>();
            const uchar4 grey = make_uchar4(128, 128, 128, 255);
            BV_TEX_CUDA(cudaMallocArray(&fallbackArray_, &desc, 1, 1));
            BV_TEX_CUDA(cudaMemcpy2DToArray(fallbackArray_, 0, 0, &grey, 4, 4, 1, cudaMemcpyHostToDevice));
            cudaTextureDesc td = {};
            td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
            td.filterMode = cudaFilterModeLinear;
            td.normalizedCoords = 1;
            td.readMode = cudaReadModeNormalizedFloat;
            cudaResourceDesc rd = {};
            rd.resType = cudaResourceTypeArray;
            rd.res.array.array = fallbackArray_;
            BV_TEX_CUDA(cudaCreateTextureObject(&fallback_, &rd, &td, nullptr));
        }
        objects_[job.object] = fallback_;
    }
    jobs_.clear();
}

int32_t TextureManager::load(const std::string& path, bool srgb, const float* matrix)
{
    std::string key = path + (srgb ? "|srgb" : "|linear");
    if (matrix)
    {
        char text[160];
        std::snprintf(text, sizeof(text), "|%.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f", matrix[0], matrix[1],
                      matrix[2], matrix[3], matrix[4], matrix[5], matrix[6], matrix[7], matrix[8]);
        key += text;
    }
    else
        key += "|asis";
    if (const auto it = cache_.find(key); it != cache_.end())
        return it->second;

    GpuTexture tex = {};
    const size_t token = path.find("<UDIM>");
    if (token == std::string::npos)
    {
        tex.udim = 0;
        tex.first = createObject(path, srgb, false, tex.width, tex.height);
        if (tex.first < 0)
            return cache_[key] = -1;
    }
    else
    {
        // Find every tile: the same name with a 4-digit tile number (1001..1100) in place of <UDIM>.
        const fs::path pattern(path);
        const std::string name = pattern.filename().string();
        const size_t t = name.find("<UDIM>");
        const std::string prefix = name.substr(0, t), suffix = name.substr(t + 6);
        const fs::path dir = pattern.has_parent_path() ? pattern.parent_path() : fs::path(".");

        tex.udim = 1;
        tex.first = int32_t(udimMap_.size());
        udimMap_.resize(udimMap_.size() + 100, -1);
        int found = 0;
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(dir, ec))
        {
            const std::string f = entry.path().filename().string();
            if (f.size() != prefix.size() + 4 + suffix.size() || f.compare(0, prefix.size(), prefix) != 0 ||
                f.compare(prefix.size() + 4, suffix.size(), suffix) != 0)
                continue;
            const std::string digits = f.substr(prefix.size(), 4);
            if (!std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; }))
                continue;
            const int tile = std::stoi(digits) - 1001;
            if (tile < 0 || tile >= 100)
                continue;
            uint32_t w = 0, h = 0;
            const int32_t obj = createObject(entry.path().string(), srgb, true, w, h);
            if (obj < 0)
                continue;
            udimMap_[tex.first + tile] = obj;
            if (found++ == 0)
            {
                tex.width = w;
                tex.height = h;
            }
        }
        if (found == 0)
        {
            warnings.push_back(path + ": no UDIM tiles found");
            udimMap_.resize(tex.first);
            return cache_[key] = -1;
        }
    }
    tex.toRendering = matrix ? 1u : 0u;
    for (int i = 0; i < 9; ++i)
        tex.m[i] = matrix ? matrix[i] : (i % 4 == 0 ? 1.0f : 0.0f);
    textures_.push_back(tex);
    return cache_[key] = int32_t(textures_.size() - 1);
}

GpuTexRef TextureManager::reference(const TextureRef& ref, bool isColor, const std::string& folder)
{
    GpuTexRef r = {};
    r.texture = -1;
    r.program = -1;
    r.scale = make_float2(ref.uvScale.x, ref.uvScale.y);
    r.offset = make_float2(ref.uvOffset.x, ref.uvOffset.y);
    switch (ref.channel)
    {
    case TextureChannel::R: r.channel = TexR; break;
    case TextureChannel::G: r.channel = TexG; break;
    case TextureChannel::B: r.channel = TexB; break;
    case TextureChannel::A: r.channel = TexA; break;
    default: r.channel = TexLuminance; break;
    }
    if (ref.path.empty())
        return r;
    const std::string path = resolvePath(ref.path, folder);
    // Colours in Rec.709 primaries (sRGB, linear sRGB, Auto colour) convert to the rendering
    // space when rendering in ACEScg; data (Raw, non-colour inputs) and ACEScg files don't.
    // A host that knows the file's colour space gives the matrix itself (TextureRef::matrix).
    static const float kRec709ToAcescg[9] = {0.6130974f, 0.3395231f, 0.0473795f, 0.0701937f, 0.9163539f,
                                             0.0134524f, 0.0206156f, 0.1095698f, 0.8698151f}; // Bradford D65 -> D60, as OCIO
    const float* matrix = nullptr;
    if (isColor && ref.colorSpace != ColorSpace::Raw)
    {
        if (ref.hasMatrix)
        {
            float off = 0.0f;
            for (int i = 0; i < 9; ++i)
                off = std::max(off, std::fabs(ref.matrix[i] - (i % 4 == 0 ? 1.0f : 0.0f)));
            if (off > 1e-5f)
                matrix = ref.matrix;
        }
        else if (renderInAcescg && ref.colorSpace != ColorSpace::ACEScg)
            matrix = kRec709ToAcescg;
    }
    r.texture = load(path, wantsSrgb(ref, isColor, isFloatFile(path)), matrix);
    return r;
}

bool TextureManager::loadLinear(const TextureRef& ref, const std::string& folder, ImageRGBA& out)
{
    const std::string path = resolvePath(ref.path, folder);
    Decoded img;
    std::string error;
    if (!decode(path, std::string(), img, error))
    {
        warnings.push_back(path + ": " + error);
        return false;
    }
    const bool srgb = wantsSrgb(ref, true, img.isFloat);
    out.width = img.width;
    out.height = img.height;
    out.pixels.resize(size_t(img.width) * img.height * 4);
    for (size_t i = 0; i < out.pixels.size(); ++i)
    {
        float v = img.isFloat ? img.rgbaF[i] : img.rgba8[i] / 255.0f;
        if (srgb && (i % 4) != 3)
            v = srgbToLinear(v);
        out.pixels[i] = v;
    }
    return true;
}

void TextureManager::keepForLater(const TextureRef& ref, const std::string& folder)
{
    if (ref.path.empty())
        return;
    const std::string prefix = resolvePath(ref.path, folder) + "|";
    std::string stamp;
    for (auto& [key, p] : pool_)
        if (!p.used && key.compare(0, prefix.size(), prefix) == 0)
        {
            if (stamp.empty())
                stamp = fileStamp(prefix.substr(0, prefix.size() - 1));
            if (!stamp.empty() && p.stamp == stamp)
            {
                p.used = true; // (a changed file is left to be freed and read again)
                ++filesReused;
            }
        }
}

void TextureManager::upload()
{
    runJobs();
    // Images the current scene no longer uses: freed.
    gpuBytes = 0;
    for (auto it = pool_.begin(); it != pool_.end();)
    {
        if (!it->second.used)
        {
            release(it->second);
            it = pool_.erase(it);
            continue;
        }
        gpuBytes += it->second.bytes;
        ++it;
    }
    if (std::getenv("BV_TIMING"))
    {
        // The biggest images, to see where texture memory goes.
        std::vector<std::pair<size_t, std::string>> sizes;
        for (const auto& [key, p] : pool_)
            sizes.push_back({p.bytes, key.substr(0, key.find('|')) + " " + std::to_string(p.width) + "x" + std::to_string(p.height)});
        std::sort(sizes.rbegin(), sizes.rend());
        for (size_t i = 0; i < sizes.size() && i < 12; ++i)
            std::printf("BV_TIMING   texture %6.0f MB  %s\n", double(sizes[i].first) / (1024.0 * 1024.0), sizes[i].second.c_str());
    }
    cudaFree(dObjects_);
    cudaFree(dTextures_);
    cudaFree(dUdimMap_);
    dObjects_ = nullptr;
    dTextures_ = nullptr;
    dUdimMap_ = nullptr;
    auto copy = [](auto*& dst, const auto& src) {
        if (src.empty())
            return;
        const size_t bytes = src.size() * sizeof(src[0]);
        BV_TEX_CUDA(cudaMalloc(reinterpret_cast<void**>(&dst), bytes));
        BV_TEX_CUDA(cudaMemcpy(dst, src.data(), bytes, cudaMemcpyHostToDevice));
    };
    // Textures loaded smaller than their files (to fit memory): the GPU records get the size on the GPU, which
    // picks mip levels and bump-map steps. (UDIM sets: the first tile's.)
    {
        std::map<cudaTextureObject_t, std::pair<uint32_t, uint32_t>> sizeOf;
        for (const auto& [key, p] : pool_)
            sizeOf[p.object] = {p.width, p.height};
        for (GpuTexture& t : textures_)
        {
            int32_t obj = -1;
            if (!t.udim)
                obj = t.first;
            else
                for (int k = 0; k < 100 && obj < 0; ++k)
                    obj = udimMap_[size_t(t.first) + size_t(k)];
            if (obj < 0 || size_t(obj) >= objects_.size())
                continue;
            const auto it = sizeOf.find(objects_[size_t(obj)]);
            if (it != sizeOf.end() && it->second.first && it->second.first < t.width)
            {
                t.width = it->second.first;
                t.height = it->second.second;
            }
        }
    }
    copy(dObjects_, objects_);
    copy(dTextures_, textures_);
    copy(dUdimMap_, udimMap_);
}

} // namespace bv
