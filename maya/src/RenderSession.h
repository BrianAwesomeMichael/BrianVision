#pragma once

// The render behind the BrianVision Render View window. The scene is read from Maya on the main
// thread (Maya requires that), then the GPU renders on a background thread so Maya stays usable,
// and the window picks up the latest image a few times a second.
//
// Also: render region (only part of the image re-renders; the rest keeps the last image),
// denoised preview (OptiX), and quick restarts for IPR (camera / materials and lights only).

#include "SceneTranslator.h"
#include "bv/renderer.h"

#include "bv/postfx.h"

#include <atomic>
#include <map>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class RenderSession
{
public:
    // What to send to the GPU before rendering.
    enum class Upload
    {
        Full,    // everything (geometry too)
        Shading, // materials, lights and camera (geometry kept)
        Camera,  // the camera only
        Moved,   // objects moved (scene.transforms) + materials, lights and camera; meshes kept
        None     // nothing: same scene, new settings (samples, region...)
    };

    // Stops any render in progress, uploads what's asked and starts rendering.
    // A Full upload takes the scene (scene.scene is left empty) and sends it to the GPU on the render
    // thread, so Maya stays usable meanwhile (preparing() is true until it is done; its warnings come
    // from takeWarnings()). The quick uploads run here, on the main thread, and throw on GPU errors
    // (and if a quick upload isn't possible: then do a Full one).
    void start(TranslatedScene& scene, Upload upload = Upload::Full);
    // True while a Full upload is being sent to the GPU: the renderer must be left alone.
    bool preparing() const { return preparing_; }
    // True while a finished render is being denoised (on the render thread, so Maya stays usable).
    bool denoising() const { return denoising_; }
    // Either: the renderer is busy on the render thread and must be left alone by the main thread.
    bool busy() const { return preparing_ || denoising_; }
    // The renderer's warnings from the last Full upload, once (main thread shows them).
    std::vector<std::string> takeWarnings();

    // Renders again with the last settings (e.g. after the region changed). False if there's
    // nothing to render yet.
    bool restart();

    // Asks the render to stop and waits for it (a few milliseconds: one GPU launch).
    void stop();

    // Render region in image pixels (top-left origin, x1/y1 not included); all 0 = whole image.
    // Used from the next start/restart.
    void setRegion(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1);

    // Show the denoised image. Turning it on after a render has finished denoises right away.
    void setDenoise(bool on);

    // Which image to show: kBeauty or an AOV (bv::AovId). An AOV that isn't being rendered shows
    // the beauty. Takes effect right away.
    static constexpr uint32_t kBeauty = 0xffffffffu;
    static constexpr uint32_t kCryptoBase = 1000u; // + bv::CryptoType: a Cryptomatte preview
    void setAov(uint32_t aov);
    // "Bump Only" view (temporary): with the Normals (No Bump) pass shown, draw what Follow Bumps reads instead.
    void setReliefView(bool on);
    // Objects (by name) drawn tinted in the view (picking), or shown alone with the rest black.
    void setMarked(const std::vector<std::string>& names, bool alone);
    uint32_t aov() const { return aov_; }
    uint32_t aovsRendered() const { return settings_.aovMask; } // bit per AovId
    uint32_t cryptoRendered() const { return settings_.cryptoMask; } // bit per CryptoType

    struct Status
    {
        bool running = false;
        uint32_t samplesDone = 0;
        uint32_t samplesTotal = 0;
        double seconds = 0;      // GPU time so far
        uint64_t version = 0;    // goes up each time a newer image is available
        uint32_t width = 0;
        uint32_t height = 0;
        bool denoise = false;    // denoised image requested
        bool denoised = false;   // ...and what's shown is denoised
        uint32_t region[4] = {0, 0, 0, 0};
        std::string error;       // set if the render thread failed
    };
    Status status() const;

    // The image as shown (denoised when on): 8-bit BGRA (Qt's RGB32 layout), top row first.
    // channel: "rgb", "r", "g", "b" or "a". exposure: stops. srgb: apply the sRGB display curve.
    // Returns false if there is no image yet.
    // The view transform (Maya's colour management) the Render View shows with.
    // lutFile: the view as a table baked by OpenColorIO (brianvision/ocio.py view_lut); empty or
    // unreadable = the built-in approximation chosen by name.
    void setViewTransform(const std::string& name, const std::string& lutFile = std::string());
    // The baked view: size^3 x 3 display values, looked up by log-spaced scene values.
    struct ViewLut
    {
        int size = 0;
        float offset = 0, max = 1;
        std::vector<float> data;
        std::string file;
    };
    const std::string& viewTransform() const { return viewName_; }

    bool display(const std::string& channel, float exposure, bool srgb, std::vector<uint8_t>& bgra,
                 uint32_t& width, uint32_t& height, uint64_t& version) const;

    // Another image (linear RGBA, e.g. an EXR dropped on the window) converted exactly as the
    // render is shown: same view transform, exposure and channel.
    void displayImage(const std::vector<float>& rgba, uint32_t width, uint32_t height, const std::string& channel,
                      float exposure, bool srgb, std::vector<uint8_t>& bgra) const;

    // Bucket rendering: the buckets being worked on (x0, y0, x1, y1 each); empty otherwise.
    std::vector<uint32_t> buckets() const;
    std::string denoiserName() const;

    // Post FX (text as postfx.h). Applies to the beauty as shown, live. Missing passes (not rendered
    // in this render) are listed by postMissing().
    void setPostFx(const std::string& text);
    bool postEnabled() const;
    std::vector<std::string> postMissing() const;
    // Switches the denoiser (Redshift's denoiseEngine numbers + ours) and denoises again if done.
    void setDenoiseEngine(int engine, int oidnQuality, float nlmLuma, float nlmChroma, int nlmRadius);
    bool bucketMode() const { return settings_.bucket; }

    // Linear RGBA of one pixel as shown (x from the left, y from the top). False if outside.
    bool pixel(uint32_t x, uint32_t y, float rgba[4]) const;

    // Writes the image as shown (linear RGBA, float EXR). Throws on failure.
    void saveExr(const std::string& path) const;

    ~RenderSession();

private:
    void launch(); // starts the render thread with settings_
    static void toDisplay(const std::vector<float>& image, size_t pixels, const std::string& channel, float exposure,
                          bool srgb, int view, std::vector<uint8_t>& bgra, const ViewLut* lut = nullptr);
    // Stores a new image; with a region, only the region replaces what was there (unless whole).
    void publish(std::vector<float>& rgba, uint32_t w, uint32_t h, bool denoised, bool whole = false);
    // Denoises the finished render on the render thread (an AI denoiser takes seconds; Maya stays usable).
    void denoiseInBackground(bool whole);
    // The current image of the chosen AOV (or the beauty) from the renderer.
    void fetchShown(bv::Renderer& renderer, std::vector<float>& rgba, uint32_t& w, uint32_t& h) const;
    const std::vector<float>& shown() const; // needs mutex_ held

    std::thread worker_;
    std::atomic<bool> stopRequested_{false};
    std::atomic<bool> running_{false};
    std::atomic<bool> preparing_{false};
    std::atomic<bool> denoising_{false};
    std::shared_ptr<bv::Scene> pending_; // a Full upload waiting for the render thread
    std::atomic<bool> denoise_{false};
    std::atomic<uint32_t> aov_{kBeauty};
    std::atomic<uint32_t> samplesDone_{0};
    uint32_t samplesTotal_ = 0;
    std::atomic<bool> haveScene_{false};
    bv::RenderSettings settings_;
    uint32_t region_[4] = {0, 0, 0, 0};

    mutable std::mutex mutex_; // guards everything below
    std::vector<std::string> warnings_;
    std::vector<float> image_;    // linear RGBA, top row first
    std::vector<float> denoised_; // same, denoised (empty if not made)
    uint32_t width_ = 0, height_ = 0;
    uint64_t version_ = 0;
    double seconds_ = 0;
    std::string error_;
    std::vector<uint32_t> buckets_; // active buckets (bucket rendering)
    std::string denoiser_;          // what the last denoised image was made with
    std::vector<std::string> marked_; // objects tinted in the view, or shown alone
    bool markedAlone_ = false;
    void drawMarked(std::vector<uint8_t>& bgra) const;
    // Post FX: settings, the passes it reads (copied at each image update) and the last result.
    bv::PostFxSettings post_;
    uint64_t postVersion_ = 0;
    mutable std::vector<float> postImage_;
    mutable uint64_t postFor_[3] = {~0ull, ~0ull, ~0ull};
    bool reliefView_ = false;
    mutable bool reliefFx_ = false; // the shown image is the Bump Only view
    mutable bool soloFx_ = false; // the shown pass is drawn by Post FX (alone, with its own settings)
    const std::vector<float>& displayed() const; // shown() with Post FX applied (needs mutex_)

    int view_ = 0; // 0 sRGB curve, 1 ACES 1.0 SDR (sRGB), 2 un-tone-mapped ACEScg -> sRGB, 3 raw
    std::string viewName_ = "sRGB gamma";
    std::shared_ptr<const ViewLut> lut_; // exact view from OpenColorIO, when there is one
};

// The one session (made on first use).
RenderSession& renderSession();

// Stops the render and frees the session (Maya exiting, plugin unloading).
void releaseRenderSession();
