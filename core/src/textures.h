#pragma once

// Loads images from disk and turns them into GPU textures (internal to the core library).
//
// 8-bit images stay 8-bit on the GPU (sRGB decoding done by the texture hardware);
// 16-bit and float images (EXR, HDR, 16-bit PNG) become half floats. Every texture is
// stored as RGBA. A path with "<UDIM>" loads all matching tiles as one texture.
// Mip levels: each texture also keeps halved copies down to 1x1 (+33% memory), so a surface far
// away (or seen through a blurry bounce) reads a pre-averaged level instead of single texels that
// shimmer from frame to frame. Colours are averaged in linear light.
//
// Speed: while the scene is read only each file's header is looked at; the files themselves are
// decoded (and their mip levels built) together on several CPU threads in upload(). Loaded
// textures stay on the GPU between scenes and are reused while the file's date and size are
// unchanged (the next frame of a sequence loads nothing); ones a new scene doesn't use are freed.

#include "bv/scene.h"
#include "launch_params.h"

#include <cuda_runtime.h>

#include <map>
#include <string>
#include <vector>

namespace bv
{

// An image in CPU memory as linear RGBA floats (used to build the dome's light distribution).
struct ImageRGBA
{
    uint32_t width = 0, height = 0;
    std::vector<float> pixels; // width * height * 4, top row first
};

class TextureManager
{
public:
    TextureManager() = default;
    ~TextureManager();
    TextureManager(const TextureManager&) = delete;
    TextureManager& operator=(const TextureManager&) = delete;

    // Starts a new scene: empties the tables. Loaded images are kept for reuse until upload()
    // finds the new scene doesn't use them.
    void clear();
    // Frees everything (GPU memory too).
    void releaseAll();

    // Returns a GpuTexRef for a material input; texture = -1 if not connected or not found.
    // isColor: whether the input is a colour (decides what "Auto" colour space means).
    GpuTexRef reference(const TextureRef& ref, bool isColor, const std::string& folder);

    // Loads an image into CPU memory as linear floats (for the dome light). False if it fails.
    bool loadLinear(const TextureRef& ref, const std::string& folder, ImageRGBA& out);

    // A file the scene will ask for after its first upload() (light images: the dome's HDRI, back plates,
    // softboxes are referenced once the geometry is built). Keeps its loaded image through that first upload,
    // which otherwise frees it as unused: it was then read again on every render, and made smaller when the
    // GPU was nearly full.
    void keepForLater(const TextureRef& ref, const std::string& folder);

    // Loads the files waiting to be read (in parallel), frees images no longer used and copies the
    // tables to the GPU; the pointers are valid until clear().
    void upload();
    const cudaTextureObject_t* deviceObjects() const { return dObjects_; }
    const GpuTexture* deviceTextures() const { return dTextures_; }
    const int32_t* deviceUdimMap() const { return dUdimMap_; }

    // Colour textures without a matrix of their own (TextureRef::hasMatrix) are taken as Rec.709
    // and converted to ACEScg when this is on (Scene::renderInAcescg). Set before reference().
    bool renderInAcescg = false;

    std::vector<std::string> warnings; // files that couldn't be loaded, and why
    size_t gpuBytes = 0;               // texture memory in use
    // GPU memory to leave free for the rest of the scene (geometry, acceleration structures, the dome,
    // the frame buffers) when deciding whether the new textures fit. Set before upload().
    size_t reserveBytes = size_t(1) << 30;
    uint32_t filesLoaded = 0, filesReused = 0; // in the last scene (for timing printouts)

private:
    int32_t load(const std::string& path, bool srgb, const float* matrix);
    int32_t createObject(const std::string& file, bool srgb, bool clampEdges, uint32_t& w, uint32_t& h);

    // One image on the GPU (kept across scenes while its file is unchanged).
    struct Pooled
    {
        cudaTextureObject_t object = 0;
        cudaArray_t array = nullptr;              // without mip levels (BV_NO_MIPMAPS=1)
        cudaMipmappedArray_t mip = nullptr;       // with mip levels
        uint32_t width = 0, height = 0; // as on the GPU (smaller than the file's when reduced to fit)
        size_t bytes = 0;
        std::string stamp; // file date + size when loaded
        bool used = false; // by the current scene
    };
    // A file waiting to be decoded and uploaded (done in parallel by upload()).
    struct Job
    {
        std::string file, key, stamp;
        bool srgb = false, clampEdges = false;
        int32_t object = -1; // slot in objects_ to fill
        uint32_t probeWidth = 0, probeHeight = 0; // from the file's header
        size_t estimate = 0;  // GPU bytes it will take at full size (with mip levels)
        uint32_t reduce = 0;  // halvings to apply after decoding (to fit GPU memory)
        Pooled result;
        std::string error;
    };
    static void build(Job& job);
    static void release(Pooled& p);
    void fitToMemory();
    void runJobs();

    std::map<std::string, int32_t> cache_; // "path|srgb" -> index into textures_
    std::vector<GpuTexture> textures_;
    std::vector<int32_t> udimMap_;
    std::vector<cudaTextureObject_t> objects_;
    std::map<std::string, Pooled> pool_; // "file|srgb|clamp" -> image on the GPU
    std::vector<Job> jobs_;
    uint32_t uploadsThisScene_ = 0; // texture uploads since clear() (the first keeps reserveBytes free)
    cudaTextureObject_t fallback_ = 0; // 1x1 mid grey for a file that failed to decode after its header read fine
    cudaArray_t fallbackArray_ = nullptr;

    cudaTextureObject_t* dObjects_ = nullptr;
    GpuTexture* dTextures_ = nullptr;
    int32_t* dUdimMap_ = nullptr;
};

} // namespace bv
