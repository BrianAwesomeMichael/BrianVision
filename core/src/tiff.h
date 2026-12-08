#pragma once
// TIFF image reader (own code). Reads the first image in a TIFF / BigTIFF file:
//   compression   none, LZW, Deflate (Adobe and old-style), PackBits
//   samples       8 / 16 / 32-bit unsigned or signed integers; 16 / 32 / 64-bit floats
//   colour        grey (black- or white-is-zero), grey + alpha, RGB, RGBA (extra samples ignored), 8-bit palette
//   layout        strips or tiles, interleaved (chunky) or one plane per channel
//   predictors    horizontal differencing (2) and floating point (3)
// Not read: JPEG / old-JPEG compression, CCITT fax, YCbCr, CMYK, Lab, 1/2/4-bit samples (a clear error says so).

#include <cstdint>
#include <string>
#include <vector>

namespace bv::tiff
{

struct Info
{
    uint32_t width = 0, height = 0;
    uint16_t bitsPerSample = 0, samplesPerPixel = 0;
    uint16_t sampleFormat = 1; // 1 unsigned int, 2 signed int, 3 float
    uint16_t compression = 1;
    bool isFloat() const { return sampleFormat == 3; }
};

// True when the bytes start with a TIFF or BigTIFF signature.
bool isTiff(const uint8_t* data, size_t size);

// Reads the header of the file's first image. Opens the file and reads only the header and the image
// directory (a few small reads), wherever the directory lies in the file.
bool readInfoFromFile(const std::string& file, Info& info, std::string& error);

// Decodes the first image to RGBA. 8-bit integer images fill rgba8 (0..255); everything else fills rgbaF
// (integers scaled to 0..1, floats as they are). Grey goes to R, G and B; alpha is 1 when the file has none.
bool decode(const uint8_t* data, size_t size, uint32_t& width, uint32_t& height, std::vector<uint8_t>& rgba8,
            std::vector<float>& rgbaF, std::string& error);

} // namespace bv::tiff
