#include "RenderSession.h"

#include "BrianVisionPlugin.h"
#include "bv/exr.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <chrono>
#include <cmath>

namespace
{

RenderSession* g_session = nullptr;

// Linear 0..1 -> 8-bit sRGB, 4096 steps.
const std::array<uint8_t, 4096>& srgbTable()
{
    static const std::array<uint8_t, 4096> table = [] {
        std::array<uint8_t, 4096> t{};
        for (size_t i = 0; i < t.size(); ++i)
        {
            const float v = float(i) / float(t.size() - 1);
            const float s = v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
            t[i] = uint8_t(std::lround(std::clamp(s, 0.0f, 1.0f) * 255.0f));
        }
        return t;
    }();
    return table;
}

bool hasRegion(const uint32_t r[4])
{
    return r[2] > r[0] && r[3] > r[1];
}

} // namespace

RenderSession& renderSession()
{
    if (!g_session)
        g_session = new RenderSession();
    return *g_session;
}

void releaseRenderSession()
{
    delete g_session; // the destructor stops and waits for the render thread
    g_session = nullptr;
}

RenderSession::~RenderSession()
{
    stop();
}

void RenderSession::stop()
{
    stopRequested_ = true;
    if (worker_.joinable())
        worker_.join();
    stopRequested_ = false;
}

void RenderSession::setRegion(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1)
{
    region_[0] = x0;
    region_[1] = y0;
    region_[2] = x1;
    region_[3] = y1;
}

std::vector<std::string> RenderSession::takeWarnings()
{
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> out;
    out.swap(warnings_);
    return out;
}

void RenderSession::start(TranslatedScene& scene, Upload upload)
{
    stop();
    bv::Renderer& renderer = brianVisionRenderer();
    switch (upload)
    {
    case Upload::Full:
        // Geometry, textures, tangents: seconds for a big scene. Done by the render thread (launch).
        pending_ = std::make_shared<bv::Scene>(std::move(scene.scene));
        break;
    case Upload::Shading:
        renderer.updateShading(scene.scene);
        break;
    case Upload::Camera:
        renderer.setCamera(scene.scene.camera);
        break;
    case Upload::Moved:
        renderer.updateTransforms(scene.transforms);
        if (!scene.scene.materials.empty())
            renderer.updateShading(scene.scene);
        else
            renderer.setCamera(scene.scene.camera);
        break;
    case Upload::None:
        break;
    }
    haveScene_ = true;
    settings_ = scene.settings;
    launch();
}

bool RenderSession::restart()
{
    if (!haveScene_)
        return false;
    stop();
    launch();
    return true;
}

void RenderSession::launch()
{
    bv::RenderSettings settings = settings_;
    settings.regionX0 = region_[0];
    settings.regionY0 = region_[1];
    settings.regionX1 = region_[2];
    settings.regionY1 = region_[3];
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const bool sameSize = width_ == settings.width && height_ == settings.height &&
                              image_.size() == size_t(width_) * height_ * 4;
        // A region render keeps the rest of the last image; anything else starts from black.
        if (!sameSize || !hasRegion(region_))
        {
            width_ = settings.width;
            height_ = settings.height;
            image_.assign(size_t(width_) * height_ * 4, 0.0f);
            denoised_.clear();
        }
        ++version_;
        seconds_ = 0;
        error_.clear();
    }
    samplesTotal_ = settings.samples;
    samplesDone_ = 0;
    running_ = true;
    bv::Renderer& renderer = brianVisionRenderer();
    std::shared_ptr<bv::Scene> pending;
    pending.swap(pending_);
    preparing_ = pending != nullptr;

    worker_ = std::thread([this, &renderer, settings, pending]() mutable {
        using clock = std::chrono::steady_clock;
        auto t0 = clock::now();
        auto lastShown = t0, lastDenoised = t0;
        std::vector<float> rgba;
        auto setSeconds = [&](double s) {
            std::lock_guard<std::mutex> lock(mutex_);
            seconds_ = s;
        };
        try
        {
            if (pending)
            {
                try
                {
                    renderer.setScene(*pending);
                }
                catch (...)
                {
                    preparing_ = false;
                    haveScene_ = false; // (nothing usable on the GPU: restart() must not render it)
                    throw;
                }
                pending.reset();
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    warnings_ = renderer.warnings();
                }
                preparing_ = false;
                t0 = lastShown = lastDenoised = clock::now();
            }
            const bv::RenderResult result = renderer.render(settings, [&](uint32_t done, uint32_t) {
                samplesDone_ = done;
                if (settings.bucket)
                {
                    std::vector<uint32_t> active = renderer.activeBuckets();
                    std::lock_guard<std::mutex> lock(mutex_);
                    buckets_.swap(active);
                }
                if (stopRequested_)
                    return false;
                // The window looks ~10 times a second; first image as soon as there is one.
                const auto now = clock::now();
                if (done <= settings.samplesPerLaunch || now - lastShown >= std::chrono::milliseconds(100))
                {
                    uint32_t w = 0, h = 0;
                    fetchShown(renderer, rgba, w, h);
                    setSeconds(std::chrono::duration<double>(now - t0).count());
                    publish(rgba, w, h, false);
                    lastShown = now;
                }
                // Denoising costs GPU time the render could use: twice a second is plenty.
                if (denoise_ && aov_ == kBeauty && now - lastDenoised >= std::chrono::milliseconds(500))
                {
                    uint32_t w = 0, h = 0;
                    renderer.denoisedImage(rgba, w, h);
                    publish(rgba, w, h, true);
                    lastDenoised = now;
                }
                return true;
            });

            {
                std::lock_guard<std::mutex> lock(mutex_);
                buckets_.clear();
            }
            uint32_t rw = 0, rh = 0;
            fetchShown(renderer, rgba, rw, rh);
            setSeconds(result.seconds);
            publish(rgba, rw, rh, false);
            if (denoise_ && aov_ == kBeauty)
            {
                uint32_t w = 0, h = 0;
                renderer.denoisedImage(rgba, w, h);
                publish(rgba, w, h, true);
            }
        }
        catch (const std::exception& e)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            error_ = e.what();
            buckets_.clear();
        }
        running_ = false;
    });
}

void RenderSession::setDenoise(bool on)
{
    denoise_ = on;
    if (!on || running_ || !haveScene_)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++version_; // the window shows the other image now
        return;
    }
    // The render has finished: denoise what's there now.
    denoiseInBackground(false);
}

void RenderSession::denoiseInBackground(bool whole)
{
    stop(); // (waits for a render or an earlier denoise to finish)
    denoising_ = true;
    worker_ = std::thread([this, whole] {
        std::vector<float> rgba;
        uint32_t w = 0, h = 0;
        try
        {
            brianVisionRenderer().denoisedImage(rgba, w, h);
        }
        catch (const std::exception& e)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            warnings_.push_back(std::string("Denoising failed: ") + e.what());
        }
        if (!rgba.empty())
            publish(rgba, w, h, true, whole);
        denoising_ = false;
        std::lock_guard<std::mutex> lock(mutex_);
        ++version_; // (the window's status shows it is done)
    });
}

// Guide passes as something to look at: normals as colours (0.5 = facing sideways), depth and
// the ray distances as grey from 0 to the 99th percentile of the picture (nothing there = black),
// the object ID as one flat colour per object.
static void guideForDisplay(uint32_t aov, std::vector<float>& rgba)
{
    const bv::AovInfo* info = nullptr;
    for (const bv::AovInfo& a : bv::aovList())
        if (a.id == aov)
            info = &a;
    if (!info)
        return;
    const std::string key = info->key;
    const size_t pixels = rgba.size() / 4;
    if (key == "normals" || key == "normals_smooth")
    {
        for (size_t i = 0; i < pixels; ++i)
        {
            float* p = &rgba[i * 4];
            if (p[0] == 0.0f && p[1] == 0.0f && p[2] == 0.0f)
                continue; // background
            for (int c = 0; c < 3; ++c)
                p[c] = std::pow(std::clamp(0.5f + 0.5f * p[c], 0.0f, 1.0f), 2.2f); // shown as plain numbers after the view's curve
        }
    }
    else if (key == "refl_strength")
    {
        // 0 (matte) .. 1 (mirror), shown as that grey.
        for (size_t i = 0; i < pixels; ++i)
        {
            float* p = &rgba[i * 4];
            const float v = std::isfinite(p[0]) ? std::clamp(p[0], 0.0f, 1.0f) : 0.0f;
            p[0] = p[1] = p[2] = std::pow(v, 2.2f);
        }
    }
    else if (key == "depth" || key == "refr_depth")
    {
        std::vector<float> values;
        values.reserve(pixels);
        for (size_t i = 0; i < pixels; ++i)
            if (rgba[i * 4] > 0.0f && std::isfinite(rgba[i * 4]))
                values.push_back(rgba[i * 4]);
        // Depth: 0 to the 99th percentile. Ray distances: a few rays go very far (out to the sky),
        // so they are drawn around the typical (median) distance: that is mid grey, twice as far
        // two thirds, far away white.
        // Refraction depth: 0 to the farthest thing seen through glass (99th percentile; rays that
        // left for the sky are set aside and come out white).
        const bool depth = true;
        if (key == "refr_depth")
            values.erase(std::remove_if(values.begin(), values.end(), [](float v) { return v > 5000.0f; }), values.end());
        float top = 1.0f;
        if (!values.empty())
        {
            const size_t k = std::min(values.size() - 1, size_t(double(values.size()) * (depth ? 0.99 : 0.5)));
            std::nth_element(values.begin(), values.begin() + k, values.end());
            top = std::max(values[k], 1e-6f);
        }
        for (size_t i = 0; i < pixels; ++i)
        {
            float* p = &rgba[i * 4];
            const float d = std::isfinite(p[0]) ? std::max(p[0], 0.0f) : 0.0f;
            const float v = depth ? std::clamp(d / top, 0.0f, 1.0f) : d / (d + top);
            p[0] = p[1] = p[2] = std::pow(v, 2.2f);
        }
    }
    else if (key == "refr_vector")
    {
        // Like a normal map: grey = straight through, red = seen from further right, green = from
        // further up; full colour at the strongest bend in the picture (99th percentile).
        std::vector<float> values;
        values.reserve(pixels);
        for (size_t i = 0; i < pixels; ++i)
        {
            const float m = std::hypot(rgba[i * 4], rgba[i * 4 + 1]);
            if (m > 0.0f && std::isfinite(m))
                values.push_back(m);
        }
        float top = 1.0f;
        if (!values.empty())
        {
            const size_t k = std::min(values.size() - 1, size_t(double(values.size()) * 0.99));
            std::nth_element(values.begin(), values.begin() + k, values.end());
            top = std::max(values[k], 1e-6f);
        }
        for (size_t i = 0; i < pixels; ++i)
        {
            float* p = &rgba[i * 4];
            if ((p[0] == 0.0f && p[1] == 0.0f) || !std::isfinite(p[0]) || !std::isfinite(p[1]))
            {
                p[0] = p[1] = p[2] = 0.0f; // no refraction here
                continue;
            }
            p[0] = std::pow(std::clamp(0.5f + 0.5f * p[0] / top, 0.0f, 1.0f), 2.2f);
            p[1] = std::pow(std::clamp(0.5f + 0.5f * p[1] / top, 0.0f, 1.0f), 2.2f);
            p[2] = std::pow(0.5f, 2.2f);
        }
    }
    else if (key == "object_id")
    {
        for (size_t i = 0; i < pixels; ++i)
        {
            float* p = &rgba[i * 4];
            const uint32_t id = uint32_t(p[0] + 0.5f);
            if (!id)
            {
                p[0] = p[1] = p[2] = 0.0f;
                continue;
            }
            uint32_t h = id * 2654435761u;
            h ^= h >> 15;
            h *= 2246822519u;
            h ^= h >> 13;
            p[0] = 0.15f + 0.8f * float(h & 255u) / 255.0f;
            p[1] = 0.15f + 0.8f * float((h >> 8) & 255u) / 255.0f;
            p[2] = 0.15f + 0.8f * float((h >> 16) & 255u) / 255.0f;
        }
    }
}

// Guides every render has, asked for or not (Renderer::currentAov makes them from what is always rendered).
static bool isFreeGuide(uint32_t aov)
{
    for (const bv::AovInfo& a : bv::aovList())
        if (a.id == aov)
        {
            const std::string key = a.key;
            return key == "normals" || key == "depth" || key == "object_id";
        }
    return false;
}

static bool isGuideAov(uint32_t aov)
{
    for (const bv::AovInfo& a : bv::aovList())
        if (a.id == aov)
        {
            const std::string key = a.key;
            return key == "normals" || key == "normals_smooth" || key == "depth" || key == "object_id" ||
                   key == "refl_strength" || key == "refr_depth" ||
                   key == "refr_vector";
        }
    return false;
}

void RenderSession::fetchShown(bv::Renderer& renderer, std::vector<float>& rgba, uint32_t& w, uint32_t& h) const
{
    const uint32_t aov = aov_;
    if (aov != kBeauty && aov >= kCryptoBase)
    {
        if (renderer.currentCrypto(aov - kCryptoBase, rgba, w, h))
            return;
    }
    else if (aov != kBeauty && renderer.currentAov(aov, rgba, w, h)) // (normals, depth, object ID: always there)
        return;
    renderer.currentImage(rgba, w, h);
    if (aov != kBeauty && aov < kCryptoBase)
    {
        // A pass this render doesn't have (the scene has nothing in it, or it wasn't asked for):
        // black, not the beauty - that read as "the pass has everything in it".
        for (size_t i = 0; i + 3 < rgba.size(); i += 4)
            rgba[i] = rgba[i + 1] = rgba[i + 2] = 0.0f;
    }
}

void RenderSession::setMarked(const std::vector<std::string>& names, bool alone)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (marked_ == names && markedAlone_ == alone)
        return;
    marked_ = names;
    markedAlone_ = alone;
    ++version_;
}

void RenderSession::drawMarked(std::vector<uint8_t>& bgra) const
{
    if (marked_.empty() || busy())
        return;
    bv::Renderer& renderer = brianVisionRenderer();
    std::vector<float> ids;
    if (!renderer.objectIdImage(ids) || ids.size() * 4 != bgra.size())
        return;
    std::vector<uint32_t> wanted = renderer.objectIdsNamed(marked_);
    std::sort(wanted.begin(), wanted.end());
    for (size_t i = 0; i < ids.size(); ++i)
    {
        const bool in = std::binary_search(wanted.begin(), wanted.end(), uint32_t(ids[i] + 0.5f));
        uint8_t* d = &bgra[i * 4];
        if (markedAlone_)
        {
            if (!in)
                d[0] = d[1] = d[2] = 0;
        }
        else if (in)
        {
            // a light warm tint over the object
            d[0] = uint8_t((d[0] * 82 + 90 * 18) / 100);
            d[1] = uint8_t((d[1] * 82 + 205 * 18) / 100);
            d[2] = uint8_t((d[2] * 82 + 255 * 18) / 100);
        }
    }
}

void RenderSession::setReliefView(bool on)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (reliefView_ == on)
        return;
    reliefView_ = on;
    ++version_;
}

void RenderSession::setAov(uint32_t aov)
{
    if (aov_ == aov)
        return;
    aov_ = aov;
    if (running_ || !haveScene_)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++version_;
        return; // the render thread shows it from its next update
    }
    // The render has finished: show the other image now (the whole of it, region or not).
    std::vector<float> rgba;
    uint32_t w = 0, h = 0;
    fetchShown(brianVisionRenderer(), rgba, w, h);
    if (!rgba.empty())
        publish(rgba, w, h, false, true);
    if (denoise_ && aov == kBeauty)
    {
        brianVisionRenderer().denoisedImage(rgba, w, h);
        if (!rgba.empty())
            publish(rgba, w, h, true, true);
    }
}

void RenderSession::publish(std::vector<float>& rgba, uint32_t w, uint32_t h, bool denoised, bool whole)
{
    const std::string used = denoised ? brianVisionRenderer().denoiserUsed() : std::string();
    std::lock_guard<std::mutex> lock(mutex_);
    if (denoised)
        denoiser_ = used;
    std::vector<float>& dst = denoised ? denoised_ : image_;
    // First denoise of a region render: start from the raw image, so outside the region
    // shows the last image rather than black.
    if (denoised && hasRegion(region_) && dst.size() != size_t(w) * h * 4 && image_.size() == size_t(w) * h * 4)
        dst = image_;
    const bool sameSize = w == width_ && h == height_ && dst.size() == size_t(w) * h * 4;
    if (hasRegion(region_) && sameSize && !whole)
    {
        const uint32_t x0 = std::min(region_[0], w), x1 = std::min(region_[2], w);
        const uint32_t y0 = std::min(region_[1], h), y1 = std::min(region_[3], h);
        for (uint32_t y = y0; y < y1; ++y)
            std::copy(rgba.begin() + (size_t(y) * w + x0) * 4, rgba.begin() + (size_t(y) * w + x1) * 4,
                      dst.begin() + (size_t(y) * w + x0) * 4);
    }
    else
        dst.swap(rgba);
    width_ = w;
    height_ = h;
    ++version_;
}

const std::vector<float>& RenderSession::shown() const
{
    const bool useDenoised = denoise_ && aov_ == kBeauty && denoised_.size() == image_.size();
    return useDenoised ? denoised_ : image_;
}

RenderSession::Status RenderSession::status() const
{
    Status s;
    s.running = running_;
    s.samplesDone = samplesDone_;
    s.samplesTotal = samplesTotal_;
    s.denoise = denoise_;
    std::copy(region_, region_ + 4, s.region);
    std::lock_guard<std::mutex> lock(mutex_);
    s.seconds = seconds_;
    s.version = version_;
    s.width = width_;
    s.height = height_;
    s.denoised = denoise_ && aov_ == kBeauty && denoised_.size() == image_.size() && !image_.empty();
    s.error = error_;
    return s;
}

namespace
{
std::shared_ptr<const RenderSession::ViewLut> readViewLut(const std::string& file)
{
    if (file.empty())
        return nullptr;
    FILE* f = std::fopen(file.c_str(), "rb");
    if (!f)
        return nullptr;
    auto lut = std::make_shared<RenderSession::ViewLut>();
    char magic[8] = {};
    int32_t size = 0;
    float numbers[2] = {};
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "BVLUT2", 6) == 0 && std::fread(&size, 4, 1, f) == 1 &&
              std::fread(numbers, 4, 2, f) == 2 && size >= 2 && size <= 129 && numbers[0] > 0.0f && numbers[1] > 0.0f;
    if (ok)
    {
        lut->size = size;
        lut->offset = numbers[0];
        lut->max = numbers[1];
        lut->data.resize(size_t(size) * size * size * 3);
        ok = std::fread(lut->data.data(), sizeof(float), lut->data.size(), f) == lut->data.size();
    }
    std::fclose(f);
    lut->file = file;
    return ok ? lut : nullptr;
}

// Runs fn(first, last) over 0..count on several threads.
template <typename F>
void parallelRanges(size_t count, F fn)
{
    const size_t threads = std::min<size_t>(std::max(1u, std::thread::hardware_concurrency()), std::max<size_t>(1, count / 65536));
    if (threads <= 1)
    {
        fn(size_t(0), count);
        return;
    }
    std::vector<std::thread> pool;
    for (size_t t = 0; t < threads; ++t)
        pool.emplace_back([=] { fn(count * t / threads, count * (t + 1) / threads); });
    for (std::thread& t : pool)
        t.join();
}
} // namespace

void RenderSession::setViewTransform(const std::string& name, const std::string& lutFile)
{
    std::shared_ptr<const ViewLut> lut;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        lut = lut_;
    }
    if (!lut || lut->file != lutFile)
        lut = readViewLut(lutFile);
    std::lock_guard<std::mutex> lock(mutex_);
    lut_ = lut;
    viewName_ = name;
    if (name.find("ACES") != std::string::npos && name.find("SDR") != std::string::npos)
        view_ = 1;
    else if (name.find("Un-tone-mapped") != std::string::npos)
        view_ = 2;
    else if (name == "Raw" || name.find("Raw") == 0)
        view_ = 3;
    else
        view_ = 0;
    ++version_;
}

namespace
{
// ACES 1.0 SDR-video (sRGB) output transform, Stephen Hill's fit of the RRT + ODT (close to,
// not exactly, Maya's OCIO). Input linear ACEScg, output display-linear sRGB 0..1.
void acesSdr(const float in[3], float out[3])
{
    // RRT saturation (in AP1)
    const float a[3] = {0.970889f * in[0] + 0.026963f * in[1] + 0.002148f * in[2],
                        0.010889f * in[0] + 0.986963f * in[1] + 0.002148f * in[2],
                        0.010889f * in[0] + 0.026963f * in[1] + 0.962148f * in[2]};
    float b[3];
    for (int k = 0; k < 3; ++k)
    {
        const float v = std::max(a[k], 0.0f);
        b[k] = (v * (v + 0.0245786f) - 0.000090537f) / (v * (0.983729f * v + 0.4329510f) + 0.238081f);
    }
    // ODT saturation, AP1 -> XYZ -> D60 to D65 -> sRGB primaries
    out[0] = 1.60475f * b[0] - 0.53108f * b[1] - 0.07367f * b[2];
    out[1] = -0.10208f * b[0] + 1.10813f * b[1] - 0.00605f * b[2];
    out[2] = -0.00327f * b[0] - 0.07276f * b[1] + 1.07602f * b[2];
}

// ACEScg -> linear sRGB primaries (no tone curve).
void acescgToRec709(const float in[3], float out[3])
{
    out[0] = 1.70505f * in[0] - 0.62179f * in[1] - 0.08326f * in[2];
    out[1] = -0.13026f * in[0] + 1.14080f * in[1] - 0.01055f * in[2];
    out[2] = -0.02400f * in[0] - 0.12897f * in[1] + 1.15297f * in[2];
}
} // namespace

bool RenderSession::display(const std::string& channel, float exposure, bool srgb, std::vector<uint8_t>& bgra,
                            uint32_t& width, uint32_t& height, uint64_t& version) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    const std::vector<float>& image = displayed();
    if (image.empty() || !width_ || !height_)
        return false;
    width = width_;
    height = height_;
    version = version_;
    // Guide passes (normals, depth, object ID, ray distances): drawn as readable pictures, without
    // exposure or a tone curve. The stored image keeps the real numbers for the pixel readout.
    const uint32_t aov = aov_;
    if (reliefFx_)
    {
        std::vector<float> grey = image;
        for (size_t i = 0; i < grey.size(); i += 4)
            for (int c = 0; c < 3; ++c)
                grey[i + c] = std::pow(std::clamp(grey[i + c], 0.0f, 1.0f), 2.2f); // plain numbers after the curve
        toDisplay(grey, size_t(width_) * height_, channel, 0.0f, true, 0, bgra, nullptr);
        drawMarked(bgra);
        return true;
    }
    if (!soloFx_ && aov != kBeauty && aov < kCryptoBase && isGuideAov(aov) &&
        ((settings_.aovMask & (1u << aov)) || isFreeGuide(aov)))
    {
        std::vector<float> guide = image;
        guideForDisplay(aov, guide);
        toDisplay(guide, size_t(width_) * height_, channel, 0.0f, true, 0, bgra, nullptr);
        drawMarked(bgra);
        return true;
    }
    toDisplay(image, size_t(width_) * height_, channel, exposure, srgb, view_, bgra, lut_.get());
    drawMarked(bgra);
    return true;
}

void RenderSession::displayImage(const std::vector<float>& rgba, uint32_t width, uint32_t height,
                                 const std::string& channel, float exposure, bool srgb,
                                 std::vector<uint8_t>& bgra) const
{
    int view = 0;
    std::shared_ptr<const ViewLut> lut;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        view = view_;
        lut = lut_;
    }
    toDisplay(rgba, size_t(width) * height, channel, exposure, srgb, view, bgra, lut.get());
}

void RenderSession::setPostFx(const std::string& text)
{
    std::lock_guard<std::mutex> lock(mutex_);
    post_ = bv::parsePostFx(text);
    ++postVersion_;
    ++version_;
}

bool RenderSession::postEnabled() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return post_.enabled;
}

std::vector<std::string> RenderSession::postMissing() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> missing;
    if (!post_.enabled)
        return missing;
    for (const std::string& k : bv::postFxNeededPasses(post_))
    {
        const bv::AovInfo* a = bv::findAov(k);
        if (!a || !(settings_.aovMask & (1u << a->id)))
            missing.push_back(k);
    }
    return missing;
}

void RenderSession::setDenoiseEngine(int engine, int oidnQuality, float nlmLuma, float nlmChroma, int nlmRadius)
{
    using DE = bv::RenderSettings::DenoiseEngine;
    settings_.denoiseEngine = engine == 4 ? DE::Oidn : engine == 10 ? DE::AiScunetReal : engine == 11 ? DE::AiScunetRealGan
                            : engine == 12 ? DE::AiNafnet : engine == 13 ? DE::NonLocalMeans : DE::Optix;
    settings_.oidnQuality = oidnQuality;
    settings_.nlmLumaStrength = nlmLuma;
    settings_.nlmChromaStrength = nlmChroma;
    settings_.nlmSearchRadius = nlmRadius;
    if (!haveScene_)
        return;
    if (denoising_)
        stop(); // (an earlier denoise still running: let it finish before changing the denoiser)
    // Also while rendering: the render's next denoise uses it.
    bv::Renderer& r = brianVisionRenderer();
    r.setDenoiser(settings_.denoiseEngine, settings_.oidnQuality, settings_.nlmLumaStrength,
                  settings_.nlmChromaStrength, settings_.nlmSearchRadius);
    if (running_)
        return;
    if (denoise_ && aov_ == kBeauty)
        denoiseInBackground(true);
}

const std::vector<float>& RenderSession::displayed() const
{
    const std::vector<float>& image = shown();
    soloFx_ = false;
    reliefFx_ = false;
    if (image.empty() || preparing_)
        return image;
    const bv::AovInfo* smoothInfo = bv::findAov("normals_smooth");
    const bool relief = reliefView_ && smoothInfo && aov_ == smoothInfo->id && (settings_.aovMask & (1u << aov_));
    if (!post_.enabled && !relief)
        return image;
    // A pass shown alone (the Post FX panel's eye): drawn by Post FX with that pass's own settings, so its
    // blur / tint / amount can be dialled while looking at it. Passes the panel has no row for: as rendered.
    std::string solo;
    if (relief)
        solo = "bump_relief";
    else if (aov_ != kBeauty)
    {
        if (aov_ >= kCryptoBase)
            return image;
        for (const bv::AovInfo& a : bv::aovList())
            if (a.id == aov_)
                solo = a.key;
        const bool row = bv::isLightPass(solo) || solo == "diffuse_filter" || solo == "ao" || solo == "depth";
        const bool have = solo == "depth" || (settings_.aovMask & (1u << aov_)) != 0;
        if (!row || !have)
            return image;
    }
    const uint64_t shownKey = aov_ | (relief ? 0x100000000ull : 0ull);
    if (postFor_[0] == version_ && postFor_[1] == postVersion_ && postFor_[2] == shownKey && postImage_.size() == image.size())
    {
        soloFx_ = !solo.empty();
        reliefFx_ = relief;
        return postImage_;
    }
    if (denoising_)
        return image; // (the renderer is busy denoising; Post FX again when that's done)
    // On the GPU, from the passes where the render keeps them (milliseconds).
    bv::PostFxSettings settings = post_;
    settings.solo = solo;
    if (!brianVisionRenderer().postFx(settings, image.data(), width_, height_, postImage_, settings_.motionRaw,
                                      settings_.motionMax))
        return image;
    postFor_[0] = version_;
    postFor_[1] = postVersion_;
    postFor_[2] = shownKey;
    soloFx_ = !solo.empty();
    reliefFx_ = relief;
    return postImage_;
}

std::string RenderSession::denoiserName() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return denoiser_;
}

std::vector<uint32_t> RenderSession::buckets() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return buckets_;
}

void RenderSession::toDisplay(const std::vector<float>& image, size_t pixels, const std::string& channel,
                              float exposure, bool srgb, int view_, std::vector<uint8_t>& bgra, const ViewLut* lut)
{
    bgra.resize(pixels * 4);

    // The scene's real view transform (OpenColorIO's, baked to a table): colour image only.
    if (lut && srgb && channel != "a" && channel != "r" && channel != "g" && channel != "b")
    {
        const float scale = std::exp2(exposure);
        const int n = lut->size;
        const float lo = std::log2(lut->offset), span = std::log2(lut->max + lut->offset) - lo;
        const float toIndex = float(n - 1) / span;
        const float* table = lut->data.data();
        const auto& curve = srgbTable();
        parallelRanges(pixels, [&](size_t first, size_t last) {
            for (size_t i = first; i < last; ++i)
            {
                const float* p = &image[i * 4];
                int cell[3];
                float frac[3];
                for (int k = 0; k < 3; ++k)
                {
                    float v = p[k] * scale;
                    v = v > 0.0f ? (v < lut->max ? v : lut->max) : 0.0f; // (also turns NaN into 0)
                    const float x = (std::log2(v + lut->offset) - lo) * toIndex;
                    cell[k] = std::min(int(x), n - 2);
                    frac[k] = x - float(cell[k]);
                }
                float o[3] = {0, 0, 0};
                for (int corner = 0; corner < 8; ++corner)
                {
                    const int r = corner & 1, g = (corner >> 1) & 1, b = corner >> 2;
                    const float w = (r ? frac[0] : 1.0f - frac[0]) * (g ? frac[1] : 1.0f - frac[1]) * (b ? frac[2] : 1.0f - frac[2]);
                    const float* t = table + ((size_t(cell[2] + b) * n + (cell[1] + g)) * n + (cell[0] + r)) * 3;
                    o[0] += w * t[0];
                    o[1] += w * t[1];
                    o[2] += w * t[2];
                }
                // The table is display-linear (brianvision/ocio.py): clip, then the sRGB curve.
                uint8_t* d = &bgra[i * 4];
                d[0] = curve[size_t(std::clamp(o[2], 0.0f, 1.0f) * float(curve.size() - 1) + 0.5f)];
                d[1] = curve[size_t(std::clamp(o[1], 0.0f, 1.0f) * float(curve.size() - 1) + 0.5f)];
                d[2] = curve[size_t(std::clamp(o[0], 0.0f, 1.0f) * float(curve.size() - 1) + 0.5f)];
                d[3] = 255;
            }
        });
        return;
    }

    const auto& table = srgbTable();
    const float scale = std::exp2(exposure);
    auto toByte = [&](float v, bool curve) -> uint8_t {
        v = std::clamp(v, 0.0f, 1.0f);
        if (curve)
            return table[size_t(v * float(table.size() - 1) + 0.5f)];
        return uint8_t(v * 255.0f + 0.5f);
    };

    // Which input channel feeds each of the three display channels.
    int src[3] = {0, 1, 2};
    if (channel == "r")
        src[0] = src[1] = src[2] = 0;
    else if (channel == "g")
        src[0] = src[1] = src[2] = 1;
    else if (channel == "b")
        src[0] = src[1] = src[2] = 2;
    const bool isAlpha = channel == "a";

    // View transform: only for the colour image (not single channels or alpha).
    const int view = (!srgb || isAlpha || channel == "r" || channel == "g" || channel == "b") ? -1 : view_;
    for (size_t i = 0; i < pixels; ++i)
    {
        const float* p = &image[i * 4];
        uint8_t c[3];
        if (view == 1 || view == 2)
        {
            const float in[3] = {p[0] * scale, p[1] * scale, p[2] * scale};
            float o[3];
            if (view == 1)
                acesSdr(in, o);
            else
                acescgToRec709(in, o);
            for (int k = 0; k < 3; ++k)
                c[k] = toByte(o[k], true);
        }
        else
            for (int k = 0; k < 3; ++k)
                c[k] = isAlpha ? toByte(p[3], false) : toByte(p[src[k]] * scale, srgb && view != 3);
        uint8_t* d = &bgra[i * 4];
        d[0] = c[2];
        d[1] = c[1];
        d[2] = c[0];
        d[3] = 255;
    }
}

bool RenderSession::pixel(uint32_t x, uint32_t y, float rgba[4]) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    const std::vector<float>& image = shown();
    if (x >= width_ || y >= height_ || image.size() < size_t(width_) * height_ * 4)
        return false;
    const float* p = &image[(size_t(y) * width_ + x) * 4];
    for (int k = 0; k < 4; ++k)
        rgba[k] = p[k];
    return true;
}

void RenderSession::saveExr(const std::string& path) const
{
    std::vector<float> copy;
    uint32_t w, h;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        copy = displayed(); // as shown: denoised and with Post FX when on
        w = width_;
        h = height_;
    }
    if (copy.empty())
        throw std::runtime_error("There is no render to save yet.");
    bv::writeExrRgba(path, w, h, copy);
}
