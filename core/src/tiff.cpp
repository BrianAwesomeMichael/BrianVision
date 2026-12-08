// BrianVision's TIFF reader (see tiff.h). Written from the TIFF 6.0 specification, Adobe's TIFF technical notes
// (Deflate, floating point predictor) and the BigTIFF layout; no libtiff code is copied. zlib streams are unpacked
// by stb_image's zlib (already linked for tinyexr and the VDB reader).
#include "tiff.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>

extern "C" int stbi_zlib_decode_buffer(char* obuffer, int olen, const char* ibuffer, int ilen);

namespace bv::tiff
{
namespace
{

using Fail = std::runtime_error;

// --- reading numbers in the file's byte order ------------------------------------------------------------------

uint16_t rd16(const uint8_t* p, bool be) { return be ? uint16_t(p[0] << 8 | p[1]) : uint16_t(p[1] << 8 | p[0]); }
uint32_t rd32(const uint8_t* p, bool be)
{
    return be ? (uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3])
              : (uint32_t(p[3]) << 24 | uint32_t(p[2]) << 16 | uint32_t(p[1]) << 8 | p[0]);
}
uint64_t rd64(const uint8_t* p, bool be)
{
    return be ? (uint64_t(rd32(p, true)) << 32 | rd32(p + 4, true)) : (uint64_t(rd32(p + 4, false)) << 32 | rd32(p, false));
}

// Where the bytes come from: the whole file in memory, or the file on disk read piece by piece (header only).
struct Source
{
    virtual ~Source() = default;
    virtual void read(uint64_t offset, size_t length, uint8_t* out) = 0;
};

struct MemorySource : Source
{
    const uint8_t* data;
    size_t size;
    MemorySource(const uint8_t* d, size_t n) : data(d), size(n) {}
    void read(uint64_t offset, size_t length, uint8_t* out) override
    {
        if (offset > size || length > size - offset)
            throw Fail("the file is cut short");
        std::memcpy(out, data + offset, length);
    }
};

struct FileSource : Source
{
    std::ifstream in;
    explicit FileSource(const std::string& file) : in(std::filesystem::path(file), std::ios::binary)
    {
        if (!in)
            throw Fail("couldn't read the file");
    }
    void read(uint64_t offset, size_t length, uint8_t* out) override
    {
        in.seekg(std::streamoff(offset));
        in.read(reinterpret_cast<char*>(out), std::streamsize(length));
        if (size_t(in.gcount()) != length)
            throw Fail("the file is cut short");
    }
};

// --- the image directory ---------------------------------------------------------------------------------------

struct Directory
{
    uint32_t width = 0, height = 0;
    uint16_t bits = 1, samples = 1, format = 1, compression = 1, photometric = 1, planar = 1, predictor = 1;
    uint16_t orientation = 1;
    uint32_t rowsPerStrip = 0xFFFFFFFFu;
    bool tiled = false;
    uint32_t tileWidth = 0, tileHeight = 0;
    std::vector<uint64_t> offsets, counts;
    std::vector<uint16_t> colormap;
};

size_t typeSize(uint16_t type)
{
    switch (type)
    {
    case 1: case 2: case 6: case 7: return 1;
    case 3: case 8: return 2;
    case 4: case 9: case 11: case 13: return 4;
    case 5: case 10: case 12: case 16: case 17: case 18: return 8;
    default: return 0;
    }
}

Directory readDirectory(Source& src, bool& bigEndian, bool wantArrays)
{
    uint8_t head[16];
    src.read(0, 8, head);
    if (head[0] == 'I' && head[1] == 'I')
        bigEndian = false;
    else if (head[0] == 'M' && head[1] == 'M')
        bigEndian = true;
    else
        throw Fail("not a TIFF file");
    const bool be = bigEndian;
    const uint16_t magic = rd16(head + 2, be);
    const bool big = magic == 43;
    if (magic != 42 && !big)
        throw Fail("not a TIFF file");
    uint64_t ifd;
    if (big)
    {
        src.read(8, 8, head + 8);
        ifd = rd64(head + 8, be);
    }
    else
        ifd = rd32(head + 4, be);

    uint8_t countBytes[8];
    src.read(ifd, big ? 8 : 2, countBytes);
    const uint64_t entries = big ? rd64(countBytes, be) : rd16(countBytes, be);
    if (entries == 0 || entries > 4096)
        throw Fail("damaged TIFF directory");
    const size_t entrySize = big ? 20 : 12;
    std::vector<uint8_t> table(size_t(entries) * entrySize);
    src.read(ifd + (big ? 8 : 2), table.size(), table.data());

    Directory d;
    for (size_t e = 0; e < entries; ++e)
    {
        const uint8_t* p = table.data() + e * entrySize;
        const uint16_t tag = rd16(p, be), type = rd16(p + 2, be);
        const uint64_t count = big ? rd64(p + 4, be) : rd32(p + 4, be);
        const uint8_t* inlineValue = p + (big ? 12 : 8);
        const size_t size = typeSize(type);
        if (!size || count == 0 || count > (uint64_t(1) << 28))
            continue;
        const bool arrayTag = tag == 273 || tag == 279 || tag == 324 || tag == 325 || tag == 320;
        if (arrayTag && !wantArrays)
            continue;

        // Values: inside the entry when they fit, else at the offset it holds.
        std::vector<uint8_t> bytes(size_t(count) * size);
        if (bytes.size() <= (big ? 8u : 4u))
            std::memcpy(bytes.data(), inlineValue, bytes.size());
        else
            src.read(big ? rd64(inlineValue, be) : rd32(inlineValue, be), bytes.size(), bytes.data());
        auto value = [&](size_t i) -> uint64_t {
            const uint8_t* v = bytes.data() + i * size;
            switch (type)
            {
            case 1: case 6: case 7: return v[0];
            case 3: case 8: return rd16(v, be);
            case 4: case 9: case 13: return rd32(v, be);
            case 16: case 17: case 18: return rd64(v, be);
            default: return 0;
            }
        };
        auto values = [&]() {
            std::vector<uint64_t> out(static_cast<size_t>(count));
            for (size_t i = 0; i < out.size(); ++i)
                out[i] = value(i);
            return out;
        };
        switch (tag)
        {
        case 256: d.width = uint32_t(value(0)); break;
        case 257: d.height = uint32_t(value(0)); break;
        case 258: d.bits = uint16_t(value(0)); break; // one value per sample; they must all be the same
        case 259: d.compression = uint16_t(value(0)); break;
        case 262: d.photometric = uint16_t(value(0)); break;
        case 274: d.orientation = uint16_t(value(0)); break;
        case 277: d.samples = uint16_t(value(0)); break;
        case 278: d.rowsPerStrip = uint32_t(std::min<uint64_t>(value(0), 0xFFFFFFFFu)); break;
        case 284: d.planar = uint16_t(value(0)); break;
        case 317: d.predictor = uint16_t(value(0)); break;
        case 339: d.format = uint16_t(value(0)); break;
        case 322: d.tileWidth = uint32_t(value(0)); d.tiled = true; break;
        case 323: d.tileHeight = uint32_t(value(0)); d.tiled = true; break;
        case 273: case 324: d.offsets = values(); break;
        case 279: case 325: d.counts = values(); break;
        case 320:
            d.colormap.resize(size_t(count));
            for (size_t i = 0; i < d.colormap.size(); ++i)
                d.colormap[i] = uint16_t(value(i));
            break;
        default: break;
        }
    }
    if (!d.width || !d.height)
        throw Fail("the TIFF has no image size");
    if (d.planar != 2)
        d.planar = 1;
    return d;
}

// What can't be read, in words; empty if it can.
std::string unsupported(const Directory& d)
{
    switch (d.compression)
    {
    case 1: case 5: case 8: case 32946: case 32773: break;
    case 6: case 7: return "JPEG-compressed TIFFs aren't read yet (save it with LZW, ZIP or no compression)";
    case 2: case 3: case 4: return "fax-compressed (CCITT) TIFFs aren't read";
    case 34925: return "LZMA-compressed TIFFs aren't read (save it with LZW, ZIP or no compression)";
    case 50000: return "ZSTD-compressed TIFFs aren't read (save it with LZW, ZIP or no compression)";
    default: return "TIFF compression " + std::to_string(d.compression) + " isn't read";
    }
    if (d.photometric > 3)
        return d.photometric == 5   ? "CMYK TIFFs aren't read (save it as RGB)"
               : d.photometric == 6 ? "YCbCr TIFFs aren't read (save it as RGB)"
                                    : "TIFF colour type " + std::to_string(d.photometric) + " isn't read";
    if (d.photometric == 2 && d.samples < 3)
        return "RGB TIFF with fewer than 3 channels";
    if (d.bits % 8 != 0)
        return std::to_string(d.bits) + "-bit TIFFs aren't read (save it as 8 or 16-bit)";
    if (d.format == 3 ? (d.bits != 16 && d.bits != 32 && d.bits != 64)
                      : (d.format > 3 || d.bits > 32 || d.bits == 24))
        return "unusual TIFF sample type (" + std::to_string(d.bits) + "-bit, format " + std::to_string(d.format) + ")";
    if (d.photometric == 3 && (d.bits != 8 || d.colormap.size() < 3 * 256))
        return "palette TIFF without an 8-bit colour map";
    if (d.predictor == 3 && d.format != 3)
        return "floating point predictor on a whole-number TIFF";
    if (d.tiled && (!d.tileWidth || !d.tileHeight))
        return "tiled TIFF without a tile size";
    return {};
}

// --- decompressors ---------------------------------------------------------------------------------------------

// TIFF LZW: codes are written most significant bit first, 9 to 12 bits wide, widening one code early.
bool unLzw(const uint8_t* src, size_t n, uint8_t* dst, size_t want)
{
    static thread_local std::vector<uint16_t> prefix(4096), length(4096);
    static thread_local std::vector<uint8_t> suffix(4096), first(4096);
    for (int i = 0; i < 256; ++i)
    {
        prefix[i] = 0xFFFF;
        length[i] = 1;
        suffix[i] = first[i] = uint8_t(i);
    }
    size_t out = 0, pos = 0;
    uint32_t bitBuffer = 0;
    int bitCount = 0, width = 9, next = 258, old = -1;

    auto emit = [&](int code) {
        const size_t len = length[code];
        size_t end = out + len;
        for (int c = code; c != 0xFFFF; c = prefix[c])
        {
            --end;
            if (end < want)
                dst[end] = suffix[c];
        }
        out += len;
    };
    while (out < want)
    {
        while (bitCount < width)
        {
            if (pos >= n)
                return out > 0; // ran out of data without an end code: keep what was decoded
            bitBuffer = (bitBuffer << 8) | src[pos++];
            bitCount += 8;
        }
        const int code = int((bitBuffer >> (bitCount - width)) & ((1u << width) - 1));
        bitCount -= width;
        if (code == 257)
            break;
        if (code == 256)
        {
            width = 9;
            next = 258;
            old = -1;
            continue;
        }
        if (old < 0)
        {
            if (code > 255)
                return false;
            emit(code);
            old = code;
            continue;
        }
        if (code < next)
        {
            emit(code);
            if (next < 4096)
            {
                prefix[next] = uint16_t(old);
                suffix[next] = first[code];
                first[next] = first[old];
                length[next] = uint16_t(length[old] + 1);
                ++next;
            }
        }
        else if (code == next && next < 4096)
        {
            prefix[next] = uint16_t(old);
            suffix[next] = first[old];
            first[next] = first[old];
            length[next] = uint16_t(length[old] + 1);
            ++next;
            emit(code);
        }
        else
            return false;
        old = code;
        if (next > (1 << width) - 2 && width < 12)
            ++width;
    }
    return true;
}

bool unPackBits(const uint8_t* src, size_t n, uint8_t* dst, size_t want)
{
    size_t pos = 0, out = 0;
    while (pos < n && out < want)
    {
        const int8_t c = int8_t(src[pos++]);
        if (c >= 0)
        {
            const size_t len = std::min<size_t>(size_t(c) + 1, std::min(n - pos, want - out));
            std::memcpy(dst + out, src + pos, len);
            pos += size_t(c) + 1;
            out += len;
        }
        else if (c != -128)
        {
            if (pos >= n)
                break;
            const size_t len = std::min<size_t>(size_t(1 - c), want - out);
            std::memset(dst + out, src[pos++], len);
            out += len;
        }
    }
    return out > 0;
}

float halfToFloat(uint16_t h)
{
    const uint32_t sign = uint32_t(h >> 15) << 31, exponent = (h >> 10) & 31, mantissa = h & 1023;
    uint32_t bits;
    if (exponent == 0)
    {
        if (mantissa == 0)
            bits = sign;
        else
        {
            float f = std::ldexp(float(mantissa), -24);
            return sign ? -f : f;
        }
    }
    else if (exponent == 31)
        bits = sign | 0x7F800000u | (mantissa << 13);
    else
        bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Runs fn(a, b) over [0, count) split across threads (or on this thread when `threads` is 1).
template <class F>
void split(uint32_t count, uint32_t threads, F&& fn)
{
    threads = std::max(1u, std::min(threads, count));
    if (threads == 1)
    {
        fn(0u, count);
        return;
    }
    std::vector<std::thread> workers;
    const uint32_t step = (count + threads - 1) / threads;
    for (uint32_t t = 1; t < threads; ++t)
        if (t * step < count)
            workers.emplace_back([&fn, t, step, count] { fn(t * step, std::min(count, (t + 1) * step)); });
    fn(0u, std::min(count, step));
    for (std::thread& w : workers)
        w.join();
}

// --- decoding --------------------------------------------------------------------------------------------------

struct Decoder
{
    const Directory& d;
    const uint8_t* data;
    size_t size;
    bool be;
    uint32_t width, height;
    std::vector<uint8_t>& rgba8;
    std::vector<float>& rgbaF;
    bool bytesOut; // 8-bit unsigned (and 8-bit palette): straight to rgba8

    uint32_t bytesPerSample() const { return d.bits / 8u; }

    // Where one sample of the file goes in the RGBA pixel (-1 = nowhere; 4 = R, G and B, for grey).
    int channelOf(uint32_t sample) const
    {
        if (d.photometric == 2)
            return sample < 4 ? int(sample) : -1;
        return sample == 0 ? 4 : sample == 1 ? 3 : -1; // grey, grey + alpha, palette
    }

    // Converts row `row` of a decoded chunk (host byte order) into the output image.
    void storeRow(const uint8_t* src, uint32_t x0, uint32_t y, uint32_t chunkWidth, uint32_t chunkSamples,
                  uint32_t firstSample) const
    {
        const uint32_t outY = d.orientation == 4 ? height - 1 - y : y;
        const uint32_t columns = std::min(chunkWidth, width - x0);
        const uint32_t bps = bytesPerSample();
        for (uint32_t s = 0; s < chunkSamples; ++s)
        {
            const int channel = channelOf(firstSample + s);
            if (channel < 0)
                continue;
            const size_t stride = size_t(chunkSamples) * bps;
            const uint8_t* p = src + size_t(s) * bps;
            const size_t base = (size_t(outY) * width + x0) * 4;
            if (d.photometric == 3) // palette: the colour map holds 16-bit R, then G, then B
            {
                for (uint32_t x = 0; x < columns; ++x, p += stride)
                {
                    const uint8_t i = *p;
                    uint8_t* o = &rgba8[base + size_t(x) * 4];
                    o[0] = uint8_t(d.colormap[i] >> 8);
                    o[1] = uint8_t(d.colormap[256 + i] >> 8);
                    o[2] = uint8_t(d.colormap[512 + i] >> 8);
                }
                continue;
            }
            const bool invert = d.photometric == 0 && channel == 4;
            if (bytesOut)
            {
                for (uint32_t x = 0; x < columns; ++x, p += stride)
                {
                    const uint8_t v = invert ? uint8_t(255 - *p) : *p;
                    uint8_t* o = &rgba8[base + size_t(x) * 4];
                    if (channel == 4)
                        o[0] = o[1] = o[2] = v;
                    else
                        o[channel] = v;
                }
                continue;
            }
            for (uint32_t x = 0; x < columns; ++x, p += stride)
            {
                float v;
                if (d.format == 3)
                {
                    if (bps == 2)
                    {
                        uint16_t h;
                        std::memcpy(&h, p, 2);
                        v = halfToFloat(h);
                    }
                    else if (bps == 4)
                        std::memcpy(&v, p, 4);
                    else
                    {
                        double dv;
                        std::memcpy(&dv, p, 8);
                        v = float(dv);
                    }
                }
                else if (d.format == 2)
                {
                    if (bps == 1)
                        v = std::max(-1.0f, int8_t(*p) / 127.0f);
                    else if (bps == 2)
                    {
                        int16_t i;
                        std::memcpy(&i, p, 2);
                        v = std::max(-1.0f, i / 32767.0f);
                    }
                    else
                    {
                        int32_t i;
                        std::memcpy(&i, p, 4);
                        v = std::max(-1.0f, float(double(i) / 2147483647.0));
                    }
                }
                else
                {
                    if (bps == 1)
                        v = *p / 255.0f;
                    else if (bps == 2)
                    {
                        uint16_t i;
                        std::memcpy(&i, p, 2);
                        v = i / 65535.0f;
                    }
                    else
                    {
                        uint32_t i;
                        std::memcpy(&i, p, 4);
                        v = float(double(i) / 4294967295.0);
                    }
                }
                if (invert)
                    v = 1.0f - v;
                float* o = &rgbaF[base + size_t(x) * 4];
                if (channel == 4)
                    o[0] = o[1] = o[2] = v;
                else
                    o[channel] = v;
            }
        }
    }

    // Byte order and predictor for one row of a chunk, in place.
    void fixRow(uint8_t* row, uint32_t chunkWidth, uint32_t chunkSamples, std::vector<uint8_t>& scratch) const
    {
        const uint32_t bps = bytesPerSample();
        const size_t count = size_t(chunkWidth) * chunkSamples; // samples in the row
        if (d.predictor == 3)
        {
            // Floating point predictor: bytes differenced across the row, then stored as byte planes, most
            // significant first. Undo both, which leaves the samples in this computer's (little-endian) order.
            const size_t bytes = count * bps;
            for (size_t i = chunkSamples; i < bytes; ++i)
                row[i] = uint8_t(row[i] + row[i - chunkSamples]);
            scratch.assign(row, row + bytes);
            for (size_t i = 0; i < count; ++i)
                for (uint32_t b = 0; b < bps; ++b)
                    row[i * bps + b] = scratch[(bps - b - 1) * count + i];
            return;
        }
        if (be && bps > 1)
            for (size_t i = 0; i < count; ++i)
                std::reverse(row + i * bps, row + (i + 1) * bps);
        if (d.predictor == 2)
        {
            if (bps == 1)
                for (size_t i = chunkSamples; i < count; ++i)
                    row[i] = uint8_t(row[i] + row[i - chunkSamples]);
            else if (bps == 2)
            {
                uint16_t* s = reinterpret_cast<uint16_t*>(row);
                for (size_t i = chunkSamples; i < count; ++i)
                    s[i] = uint16_t(s[i] + s[i - chunkSamples]);
            }
            else if (bps == 4)
            {
                uint32_t* s = reinterpret_cast<uint32_t*>(row);
                for (size_t i = chunkSamples; i < count; ++i)
                    s[i] = s[i] + s[i - chunkSamples];
            }
        }
    }

    // Decodes chunk (strip or tile) `c`, its rows split over `rowThreads` threads.
    void chunk(uint32_t c, uint32_t rowThreads) const
    {
        const uint32_t chunkSamples = d.planar == 2 ? 1u : d.samples;
        uint32_t plane, x0, y0, cw, ch;
        if (d.tiled)
        {
            const uint32_t across = (width + d.tileWidth - 1) / d.tileWidth;
            const uint32_t down = (height + d.tileHeight - 1) / d.tileHeight;
            plane = c / (across * down);
            const uint32_t t = c % (across * down);
            x0 = (t % across) * d.tileWidth;
            y0 = (t / across) * d.tileHeight;
            cw = d.tileWidth;
            ch = d.tileHeight;
        }
        else
        {
            const uint32_t rows = std::min(d.rowsPerStrip, height);
            const uint32_t perPlane = (height + rows - 1) / rows;
            plane = c / perPlane;
            x0 = 0;
            y0 = (c % perPlane) * rows;
            cw = width;
            ch = std::min(rows, height - y0);
        }
        if (plane >= (d.planar == 2 ? d.samples : 1u) || x0 >= width || y0 >= height)
            return;
        const size_t rowBytes = size_t(cw) * chunkSamples * bytesPerSample();
        const size_t want = rowBytes * ch;

        const uint64_t offset = d.offsets[c];
        uint64_t count = c < d.counts.size() ? d.counts[c] : want;
        if (offset >= size)
            throw Fail("the file is cut short");
        count = std::min<uint64_t>(count, size - offset);
        const uint8_t* src = data + offset;

        // Uncompressed data that needs no fixing is read where it lies; everything else goes through a buffer.
        const bool needsFix = d.predictor > 1 || (be && d.bits > 8);
        std::vector<uint8_t> buffer;
        const uint8_t* rows = src;
        if (d.compression != 1 || needsFix || count < want)
        {
            buffer.assign(want, 0);
            bool ok = true;
            switch (d.compression)
            {
            case 1: std::memcpy(buffer.data(), src, size_t(std::min<uint64_t>(count, want))); break;
            case 5: ok = unLzw(src, size_t(count), buffer.data(), want); break;
            case 32773: ok = unPackBits(src, size_t(count), buffer.data(), want); break;
            default: // 8, 32946: zlib
                ok = stbi_zlib_decode_buffer(reinterpret_cast<char*>(buffer.data()), int(want),
                                             reinterpret_cast<const char*>(src), int(count)) > 0;
                break;
            }
            if (!ok)
                throw Fail("damaged compressed TIFF data");
            rows = buffer.data();
        }
        uint8_t* mutableRows = buffer.empty() ? nullptr : buffer.data();
        split(ch, rowThreads, [&](uint32_t a, uint32_t b) {
            std::vector<uint8_t> scratch;
            for (uint32_t r = a; r < b && y0 + r < height; ++r)
            {
                if (needsFix)
                    fixRow(mutableRows + r * rowBytes, cw, chunkSamples, scratch);
                storeRow(rows + r * rowBytes, x0, y0 + r, cw, chunkSamples, d.planar == 2 ? plane : 0u);
            }
        });
    }
};

} // namespace

bool isTiff(const uint8_t* data, size_t size)
{
    return size >= 4 && ((data[0] == 'I' && data[1] == 'I' && (data[2] == 42 || data[2] == 43) && data[3] == 0) ||
                         (data[0] == 'M' && data[1] == 'M' && data[2] == 0 && (data[3] == 42 || data[3] == 43)));
}

bool readInfoFromFile(const std::string& file, Info& info, std::string& error)
{
    try
    {
        FileSource src(file);
        bool be = false;
        const Directory d = readDirectory(src, be, false);
        info.width = d.width;
        info.height = d.height;
        info.bitsPerSample = d.bits;
        info.samplesPerPixel = d.samples;
        info.sampleFormat = d.format;
        info.compression = d.compression;
        return true;
    }
    catch (const std::exception& e)
    {
        error = e.what();
        return false;
    }
}

bool decode(const uint8_t* data, size_t size, uint32_t& width, uint32_t& height, std::vector<uint8_t>& rgba8,
            std::vector<float>& rgbaF, std::string& error)
{
    try
    {
        MemorySource src(data, size);
        bool be = false;
        Directory d = readDirectory(src, be, true);
        if (const std::string why = unsupported(d); !why.empty())
            throw Fail(why);
        if (d.offsets.empty())
            throw Fail("the TIFF has no image data");
        if (d.compression == 1 && d.counts.empty() && d.offsets.size() == 1)
            d.counts.push_back(size - std::min<uint64_t>(d.offsets[0], size));
        width = d.width;
        height = d.height;
        const bool bytesOut = (d.bits == 8 && d.format == 1) || d.photometric == 3;
        const size_t pixels = size_t(width) * height;
        rgba8.clear();
        rgbaF.clear();
        if (bytesOut)
        {
            rgba8.assign(pixels * 4, 0);
            for (size_t i = 0; i < pixels; ++i)
                rgba8[i * 4 + 3] = 255;
        }
        else
        {
            rgbaF.assign(pixels * 4, 0.0f);
            for (size_t i = 0; i < pixels; ++i)
                rgbaF[i * 4 + 3] = 1.0f;
        }

        Decoder dec{d, data, size, be, width, height, rgba8, rgbaF, bytesOut};
        const uint32_t chunks = uint32_t(d.offsets.size());
        const uint32_t threads = pixels < (size_t(1) << 18) ? 1u : std::min(16u, std::max(1u, std::thread::hardware_concurrency()));

        // Many chunks (strips of a few rows, tiles): one chunk per thread at a time. Few big chunks (one strip
        // for the whole image, as Photoshop and Mari save uncompressed files): split each chunk's rows instead.
        std::string firstError;
        std::mutex errorLock;
        if (chunks >= threads * 2)
        {
            std::atomic<uint32_t> nextChunk{0};
            split(threads, threads, [&](uint32_t, uint32_t) {
                for (uint32_t c; (c = nextChunk++) < chunks;)
                {
                    try
                    {
                        dec.chunk(c, 1);
                    }
                    catch (const std::exception& e)
                    {
                        std::lock_guard<std::mutex> lock(errorLock);
                        if (firstError.empty())
                            firstError = e.what();
                        nextChunk = chunks;
                    }
                }
            });
        }
        else
            for (uint32_t c = 0; c < chunks; ++c)
                dec.chunk(c, threads);
        if (!firstError.empty())
            throw Fail(firstError);
        return true;
    }
    catch (const std::exception& e)
    {
        error = e.what();
        rgba8.clear();
        rgbaF.clear();
        return false;
    }
}

} // namespace bv::tiff
