#pragma once

// Minimal OpenEXR writer: uncompressed scanlines, 32-bit float channels.
// Enough for test renders; compression and multi-layer files come with OpenImageIO later.

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace bv
{

// rgb: width*height*3 floats, top row first. Writes R, G, B (and A = 1 if withAlpha).
// Throws std::runtime_error if the file can't be written.
void writeExrRgb(const std::string& path, uint32_t width, uint32_t height, const std::vector<float>& rgb,
                 bool withAlpha = true);

// rgba: width*height*4 floats, top row first. Writes R, G, B, A.
void writeExrRgba(const std::string& path, uint32_t width, uint32_t height, const std::vector<float>& rgba);

// One layer of a multi-layer EXR. name "" = the main image (R, G, B, A); otherwise channels are
// "<name>.R/G/B" (3 channels) or just "<name>" (1 channel, e.g. "Z"). data: width*height*channels
// floats, top row first; channels 1, 3 or 4.
struct ExrLayer
{
    std::string name;
    int channels = 4;
    const float* data = nullptr;
    bool fullFloat = false; // always 32-bit (Cryptomatte IDs need every bit)
};

// Writes several layers into one EXR (what Nuke and After Effects read as layers).
// halfFloat: 16-bit channels (half the size, plenty for colour). zip: lossless ZIP compression.
// attributes: extra string attributes for the header (name, value), e.g. Cryptomatte's.
void writeExrLayers(const std::string& path, uint32_t width, uint32_t height, const std::vector<ExrLayer>& layers,
                    bool halfFloat = true, bool zip = true,
                    const std::vector<std::pair<std::string, std::string>>& attributes = {});

// Reads an EXR's main image as RGBA floats (top row first). Any compression; a file with only
// layered channels gives its first layer. Missing alpha = 1. Throws std::runtime_error on failure.
void readExrRgba(const std::string& path, uint32_t& width, uint32_t& height, std::vector<float>& rgba);

} // namespace bv
