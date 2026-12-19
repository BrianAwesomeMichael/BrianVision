#pragma once

// The GPU renderer. One object per GPU.

#include "bv/exr.h"
#include "bv/scene.h"

#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace bv
{

struct PostFxSettings;

// The AOVs (render passes) BrianVision can make. id = bit number in RenderSettings::aovMask.
struct AovInfo
{
    uint32_t id;
    const char* key;      // attribute / command name, e.g. "diffuse_lighting"
    const char* label;    // shown to artists, e.g. "Diffuse Lighting"
    const char* exrLayer; // layer name in EXR files, e.g. "DiffuseLighting"
    int channels;         // 3 = RGB/XYZ, 1 = single value (written as .Z / Z)
    bool light;           // light pass: the light passes add up to the beauty
};
const std::vector<AovInfo>& aovList();
const AovInfo* findAov(const std::string& key); // nullptr if unknown
// Custom passes (Store ... To AOV): how many a scene can have, and the AOV id of custom pass i (0 ..).
constexpr uint32_t kMaxCustomAovs = 8;
uint32_t customAovId(uint32_t i);

// Cryptomatte types. id = bit number in RenderSettings::cryptoMask.
struct CryptoInfo
{
    uint32_t id;
    const char* key;   // "crypto_object"
    const char* label; // "Cryptomatte Object"
    const char* layer; // EXR layer name: "CryptoObject"
};
const std::vector<CryptoInfo>& cryptoList();
const CryptoInfo* findCrypto(const std::string& key);

// One Cryptomatte type, ready for an EXR (Cryptomatte 1.2 spec).
struct CryptoImage
{
    const CryptoInfo* info = nullptr;
    uint32_t depth = 6;          // ID/coverage pairs per pixel, best first
    std::vector<float> ranks;    // per pixel: depth pairs (id, coverage) -> layers <layer>00, 01, ... (RGBA each)
    std::vector<float> preview;  // RGB per pixel: colour per ID, mixed by coverage (the <layer> layer)
    std::string manifest;        // JSON {"name": "id as 8 hex digits", ...}
    // EXR header attributes: cryptomatte/<key>/name, hash, conversion, manifest.
    std::vector<std::pair<std::string, std::string>> attributes() const;
    // EXR layers: the preview (<layer>, RGB) and the ranks (<layer>00, 01, 02: RGBA, 32-bit).
    // storage keeps the per-layer pixels alive while the layers are written.
    std::vector<ExrLayer> exrLayers(std::vector<std::vector<float>>& storage) const;
};

// One AOV image: `channels` floats per pixel, top row first.
struct AovImage
{
    const AovInfo* info = nullptr;
    std::vector<float> pixels;
    std::string name; // custom passes: the scene's name for it (else empty: info's)
    const char* layer() const { return name.empty() ? info->exrLayer : name.c_str(); }
};

// Linear float RGB images straight from the renderer (no tonemapping).
struct RenderResult
{
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<float> beauty; // RGB
    std::vector<float> alpha;  // 1 value per pixel: share of camera rays that hit an object
    std::vector<float> albedo; // RGB, first-hit surface colour
    std::vector<float> normal; // XYZ, first-hit world normal, -1..1
    std::vector<AovImage> aovs; // the AOVs asked for in RenderSettings::aovMask, in aovList order
    std::vector<CryptoImage> crypto; // the Cryptomatte types asked for, in cryptoList order
    double seconds = 0;        // GPU render time, measured
    double sceneBuildSeconds = 0;
    double averageSamples = 0; // samples a pixel actually got, averaged over the image (adaptive sampling stops early)
    // GPU memory the scene upload took (MB): kept for rendering, and at its peak while acceleration structures were
    // built. Measured as the drop in the device's free memory (other programs on the GPU at the same time count too).
    double sceneMemoryMb = 0, sceneMemoryPeakMb = 0;
    // GPU memory BrianVision held at its peak while this frame was uploaded and rendered (MB; textures kept from
    // earlier frames, the frame's buffers and the CUDA work space included; the CUDA context itself not).
    double gpuPeakMb = 0;
};

struct GpuInfo
{
    std::string name;
    int computeMajor = 0;
    int computeMinor = 0;
    size_t memoryBytes = 0;
};

class Renderer
{
public:
    // programDir: the folder holding pathtracer.optixir and mnode.optixir (normally next to the program).
    Renderer(const std::string& programDir, int cudaDevice = 0);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    GpuInfo gpuInfo() const;
    // GPU memory BrianVision has held at its peak since the last scene upload began (MB), measured as the drop in
    // the card's free memory since this renderer was made. Also after a failure (e.g. out of GPU memory).
    double gpuMemoryPeakMb() const;

    void setScene(const Scene& scene);

    // Quick updates for interactive rendering (IPR); the next render() uses them.
    // setCamera: only the camera changes. Nothing is re-uploaded.
    void setCamera(const Camera& camera);
    // updateShading: re-reads the materials and lights of `scene` without rebuilding geometry;
    // textures already loaded are reused. Needs the same number of materials, in the same
    // order, as the last setScene (geometry refers to materials by number); throws otherwise.
    void updateShading(const Scene& scene);

    // updateTransforms: the objects moved, nothing else. One transform per instance of the last
    // setScene, in the same order; only the top-level acceleration structure is rebuilt
    // (milliseconds). Throws if the count differs or the scene has real motion blur.
    void updateTransforms(const std::vector<Transform>& transforms);

    // Problems found by the last setScene (missing textures, extra dome lights...).
    const std::vector<std::string>& warnings() const;

    // progress(samplesDone, samplesTotal); return false to stop early.
    RenderResult render(const RenderSettings& settings,
                        const std::function<bool(uint32_t, uint32_t)>& progress = {});

    // Bucket rendering: the buckets being worked on right now, as x0, y0, x1, y1 (image pixels,
    // top-left origin, x1/y1 not included), four values per bucket. Call from inside the progress
    // callback. Empty when not bucket rendering.
    std::vector<uint32_t> activeBuckets() const;

    // The beauty image so far (linear RGB, top row first). Call from inside the progress
    // callback to show a render filling in.
    void currentBeauty(std::vector<float>& rgb) const;

    // The image so far as RGBA (alpha: share of camera rays that hit an object). Same rules
    // as currentBeauty. width/height receive the image size.
    void currentImage(std::vector<float>& rgba, uint32_t& width, uint32_t& height) const;

    // The image so far run through the OptiX AI denoiser (guided by the albedo and normal
    // images), RGBA with alpha copied. For previews. Same rules as currentImage; also fine
    // after render() returns. Empty if nothing has been rendered.
    // RenderSettings::denoiseEngine picks OptiX or OIDN (OIDN falls back to OptiX if missing).
    void denoisedImage(std::vector<float>& rgba, uint32_t& width, uint32_t& height);
    // Picks the denoiser for the next denoisedImage() (render() sets it from its settings too).
    void setDenoiser(RenderSettings::DenoiseEngine engine, int oidnQuality, float nlmLuma, float nlmChroma,
                     int nlmRadius);
    // Post FX on the GPU (bv/postfx.h): `beauty` is the image as shown (RGBA, linear: raw or
    // denoised), the passes are read where the render keeps them. Safe to call while a render
    // runs (another GPU stream; between launches the passes are partly updated). False if the
    // size doesn't match the last render.
    bool postFx(const PostFxSettings& settings, const float* beauty, uint32_t width, uint32_t height,
                std::vector<float>& out, bool motionRaw, float motionMax);
    // The object ID under every pixel of the last render (0 = none), and the IDs objects of these
    // names have in the scene.
    bool objectIdImage(std::vector<float>& ids) const;
    std::vector<uint32_t> objectIdsNamed(const std::vector<std::string>& names) const;
    // The object under a pixel of the last render (its name; "" = none).
    std::string objectAt(uint32_t x, uint32_t y) const;
    // One pixel of an AOV (averaged), e.g. the depth under the cursor. False if not rendered.
    bool aovPixel(uint32_t id, uint32_t x, uint32_t y, float rgba[4]) const;
    // What the last denoisedImage() ran on, e.g. "OIDN GPU: NVIDIA GeForce RTX 4080" or "OptiX".
    std::string denoiserUsed() const;

    // One AOV of the render so far as RGBA (single-value AOVs repeated in RGB; alpha = coverage).
    // False if that AOV isn't being rendered. Same rules as currentImage.
    bool currentAov(uint32_t id, std::vector<float>& rgba, uint32_t& width, uint32_t& height) const;

    // A Cryptomatte type's preview (a colour per ID) so far, RGBA. False if it isn't being rendered.
    bool currentCrypto(uint32_t type, std::vector<float>& rgba, uint32_t& width, uint32_t& height) const;
    // The names under one pixel for a Cryptomatte type, with coverage, most first. Empty if none.
    std::vector<std::pair<std::string, float>> cryptoNamesAt(uint32_t type, uint32_t x, uint32_t y) const;

private:
    RenderResult finishRender(std::chrono::steady_clock::time_point start, uint32_t width, uint32_t height);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace bv
