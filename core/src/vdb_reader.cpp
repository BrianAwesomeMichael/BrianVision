// BrianVision's OpenVDB file reader (see bv/vdb.h). Written from OpenVDB's on-disk format as its library writes
// it (io/File, io/Archive, io/Compression, tree/RootNode, InternalNode, LeafNode); no OpenVDB code is copied.
// Blosc frames are unpacked here; LZ4 (lz4.c, BSD-2) and zlib (stb_image's) do the decompressing.
#include "bv/vdb.h"

#include <lz4.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>

extern "C" int stbi_zlib_decode_buffer(char* obuffer, int olen, const char* ibuffer, int ilen);

namespace bv
{
namespace
{

// File format versions (OpenVDB's numbering).
constexpr uint32_t kRootNodeMap = 213;
constexpr uint32_t kInternalNodeCompression = 214;
constexpr uint32_t kGridInstancing = 216;
constexpr uint32_t kBoostUuid = 218;
constexpr uint32_t kSelectiveCompression = 220;
constexpr uint32_t kNodeMaskCompression = 222;

// Compression flags.
constexpr uint32_t kZip = 0x1, kActiveMask = 0x2, kBlosc = 0x4;

// What readCompressedValues finds before the values (per node, from version 222).
enum : int8_t
{
    NoMaskOrInactiveVals = 0,
    NoMaskAndMinusBg = 1,
    NoMaskAndOneInactiveVal = 2,
    MaskAndNoInactiveVals = 3,
    MaskAndOneInactiveVal = 4,
    MaskAndTwoInactiveVals = 5,
    NoMaskAndAllVals = 6
};

struct Fail : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

class Stream
{
public:
    explicit Stream(const std::string& path)
    {
        // (UTF-8 names: through a wide path on Windows.)
        f_.open(std_wide(path), std::ios::binary);
        if (!f_)
            throw Fail("can't open the file");
    }
    void read(void* dst, size_t n)
    {
        f_.read(static_cast<char*>(dst), std::streamsize(n));
        if (size_t(f_.gcount()) != n)
            throw Fail("the file ends early (cut short or still being written?)");
    }
    template <typename T> T get()
    {
        T v;
        read(&v, sizeof(T));
        return v;
    }
    std::string str()
    {
        const uint32_t n = get<uint32_t>();
        if (n > (1u << 26))
            throw Fail("bad string length (not an OpenVDB file?)");
        std::string s(n, '\0');
        if (n)
            read(s.data(), n);
        return s;
    }
    void skip(int64_t n) { f_.seekg(n, std::ios::cur); }
    void seek(int64_t pos)
    {
        f_.clear();
        f_.seekg(pos, std::ios::beg);
        if (!f_)
            throw Fail("bad position in the file");
    }

private:
    static std::wstring std_wide(const std::string& s);
    std::ifstream f_;
};

std::wstring Stream::std_wide(const std::string& s)
{
    std::wstring w;
    // Minimal UTF-8 -> UTF-16 (BMP + surrogates).
    for (size_t i = 0; i < s.size();)
    {
        uint32_t c = uint8_t(s[i]);
        int extra = c < 0x80 ? 0 : c < 0xE0 ? 1 : c < 0xF0 ? 2 : 3;
        c = extra == 0 ? c : extra == 1 ? (c & 0x1F) : extra == 2 ? (c & 0x0F) : (c & 0x07);
        for (int k = 1; k <= extra && i + k < s.size(); ++k)
            c = (c << 6) | (uint8_t(s[i + k]) & 0x3F);
        i += size_t(extra) + 1;
        if (c >= 0x10000)
        {
            c -= 0x10000;
            w += wchar_t(0xD800 + (c >> 10));
            w += wchar_t(0xDC00 + (c & 0x3FF));
        }
        else
            w += wchar_t(c);
    }
    return w;
}

float halfToFloat(uint16_t h)
{
    const uint32_t s = uint32_t(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1F, m = h & 0x3FF;
    uint32_t bits;
    if (e == 0)
    {
        if (m == 0)
            bits = s;
        else
        {
            e = 127 - 15 + 1;
            while (!(m & 0x400))
            {
                m <<= 1;
                --e;
            }
            m &= 0x3FF;
            bits = s | (e << 23) | (m << 13);
        }
    }
    else if (e == 31)
        bits = s | 0x7F800000u | (m << 13);
    else
        bits = s | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// --- Blosc frames (c-blosc 1.x layout) ----------------------------------------------------------

void codecDecompress(int codec, const uint8_t* src, int srcSize, uint8_t* dst, int dstSize)
{
    int got = -1;
    if (codec == 1) // LZ4 / LZ4HC
        got = LZ4_decompress_safe(reinterpret_cast<const char*>(src), reinterpret_cast<char*>(dst), srcSize, dstSize);
    else if (codec == 3) // zlib
        got = stbi_zlib_decode_buffer(reinterpret_cast<char*>(dst), dstSize, reinterpret_cast<const char*>(src), srcSize);
    else
    {
        static const char* names[] = {"BloscLZ", "LZ4", "Snappy", "zlib", "Zstd", "?", "?", "?"};
        throw Fail(std::string("Blosc with the ") + names[codec & 7] + " codec isn't supported yet");
    }
    if (got != dstSize)
        throw Fail("Blosc data didn't unpack (damaged file?)");
}

void bloscDecompress(const uint8_t* src, size_t srcSize, uint8_t* dst, size_t dstSize)
{
    if (srcSize < 16)
        throw Fail("Blosc frame too short");
    const uint8_t flags = src[2];
    const uint32_t typesize = src[3];
    uint32_t nbytes, blocksize, cbytes;
    std::memcpy(&nbytes, src + 4, 4);
    std::memcpy(&blocksize, src + 8, 4);
    std::memcpy(&cbytes, src + 12, 4);
    if (nbytes != dstSize || cbytes > srcSize)
        throw Fail("Blosc frame of the wrong size");
    if (flags & 0x02) // stored as is
    {
        std::memcpy(dst, src + 16, nbytes);
        return;
    }
    if (flags & 0x04)
        throw Fail("Blosc bit-shuffle isn't supported yet");
    if (blocksize == 0)
        throw Fail("Blosc frame without blocks");
    const int codec = (flags >> 5) & 7;
    const bool shuffle = (flags & 0x01) && typesize > 1;
    const bool dontSplit = (flags & 0x10) != 0;
    const uint32_t leftover = nbytes % blocksize;
    const uint32_t nblocks = nbytes / blocksize + (leftover ? 1 : 0);
    const uint8_t* bstarts = src + 16;
    std::vector<uint8_t> tmp(shuffle ? blocksize : 0);
    for (uint32_t j = 0; j < nblocks; ++j)
    {
        const bool last = leftover && j == nblocks - 1;
        const uint32_t bsize = last ? leftover : blocksize;
        int32_t start;
        std::memcpy(&start, bstarts + 4 * j, 4);
        if (start < 0 || uint32_t(start) >= cbytes)
            throw Fail("Blosc block outside the frame");
        uint8_t* out = shuffle ? tmp.data() : dst + size_t(j) * blocksize;
        // Blocks are split into one stream per byte of the type when that pays (older Blosc always did, newer
        // ones mark "not split" with flag 0x10).
        auto unpack = [&](uint32_t nsplits) {
            const uint8_t* p = src + start;
            const uint32_t neblock = bsize / nsplits;
            for (uint32_t k = 0; k < nsplits; ++k)
            {
                if (p + 4 > src + cbytes)
                    return false;
                int32_t cs;
                std::memcpy(&cs, p, 4);
                p += 4;
                if (cs < 0 || p + cs > src + cbytes)
                    return false;
                if (uint32_t(cs) == neblock)
                    std::memcpy(out + size_t(k) * neblock, p, neblock);
                else
                    codecDecompress(codec, p, cs, out + size_t(k) * neblock, int(neblock));
                p += cs;
            }
            return true;
        };
        const bool canSplit = typesize <= 16 && blocksize / typesize >= 128 && !last;
        const uint32_t splits = (!dontSplit && canSplit) ? typesize : 1;
        bool ok = false;
        try
        {
            ok = unpack(splits);
        }
        catch (const Fail&)
        {
            ok = false;
        }
        if (!ok && splits != 1)
            ok = unpack(1); // (the other way round, if this Blosc decided differently)
        else if (!ok && canSplit)
            ok = unpack(typesize);
        if (!ok)
            throw Fail("Blosc block didn't unpack");
        if (shuffle)
        {
            uint8_t* d = dst + size_t(j) * blocksize;
            const uint32_t n = bsize / typesize;
            for (uint32_t e = 0; e < n; ++e)
                for (uint32_t b = 0; b < typesize; ++b)
                    d[e * typesize + b] = tmp[size_t(b) * n + e];
            std::memcpy(d + n * typesize, tmp.data() + n * typesize, bsize - n * typesize);
        }
    }
}

// --- reading -------------------------------------------------------------------------------------

struct Context
{
    uint32_t version = 0;
    uint32_t compression = 0;
    bool half = false;
    int comps = 1;              // floats per voxel: 1 (float grid) or 3 (vec3s grid)
    float background[3] = {0, 0, 0};
};

// count values of `bytesEach` bytes, compressed as the grid says.
void readData(Stream& s, const Context& c, uint8_t* dst, size_t bytes)
{
    if (c.compression & (kBlosc | kZip))
    {
        const int64_t n = s.get<int64_t>();
        if (n <= 0)
        {
            if (size_t(-n) != bytes)
                throw Fail("stored block of the wrong size");
            if (bytes)
                s.read(dst, bytes);
            return;
        }
        std::vector<uint8_t> packed(static_cast<size_t>(n));
        s.read(packed.data(), packed.size());
        if (c.compression & kBlosc)
            bloscDecompress(packed.data(), packed.size(), dst, bytes);
        else if (stbi_zlib_decode_buffer(reinterpret_cast<char*>(dst), int(bytes), reinterpret_cast<const char*>(packed.data()),
                                         int(packed.size())) != int(bytes))
            throw Fail("ZIP data didn't unpack");
        return;
    }
    if (bytes)
        s.read(dst, bytes);
}

// A node's values (count voxels of c.comps floats each, interleaved; mask = the node's value mask, words of 64
// bits). As OpenVDB's readCompressedValues.
void readValues(Stream& s, const Context& c, float* out, uint32_t count, const std::vector<uint64_t>& mask)
{
    const int k = c.comps;
    int8_t meta = NoMaskAndAllVals;
    if (c.version >= kNodeMaskCompression)
        meta = s.get<int8_t>();
    float inactive1[3], inactive0[3];
    for (int j = 0; j < k; ++j)
    {
        inactive1[j] = c.background[j];
        inactive0[j] = meta == NoMaskOrInactiveVals ? c.background[j] : -c.background[j];
    }
    if (meta == NoMaskAndOneInactiveVal || meta == MaskAndOneInactiveVal || meta == MaskAndTwoInactiveVals)
    {
        s.read(inactive0, size_t(k) * 4); // (stored at full precision)
        if (meta == MaskAndTwoInactiveVals)
            s.read(inactive1, size_t(k) * 4);
    }
    std::vector<uint64_t> selection;
    if (meta == MaskAndNoInactiveVals || meta == MaskAndOneInactiveVal || meta == MaskAndTwoInactiveVals)
    {
        selection.resize(mask.size());
        s.read(selection.data(), selection.size() * 8);
    }
    auto on = [](const std::vector<uint64_t>& m, uint32_t i) { return (m[i >> 6] >> (i & 63)) & 1; };
    uint32_t stored = count;
    const bool maskCompressed = (c.compression & kActiveMask) && meta != NoMaskAndAllVals && c.version >= kNodeMaskCompression;
    if (maskCompressed)
    {
        stored = 0;
        for (uint32_t i = 0; i < count; ++i)
            stored += uint32_t(on(mask, i));
    }
    std::vector<float> values(size_t(stored) * k);
    if (c.half)
    {
        std::vector<uint16_t> h(values.size());
        readData(s, c, reinterpret_cast<uint8_t*>(h.data()), h.size() * 2);
        for (size_t i = 0; i < h.size(); ++i)
            values[i] = halfToFloat(h[i]);
    }
    else
        readData(s, c, reinterpret_cast<uint8_t*>(values.data()), values.size() * 4);
    if (stored == count)
    {
        std::copy(values.begin(), values.end(), out);
        return;
    }
    for (uint32_t i = 0, m = 0; i < count; ++i)
    {
        const float* src = on(mask, i) ? &values[size_t(m++) * k] : (!selection.empty() && on(selection, i) ? inactive1 : inactive0);
        for (int j = 0; j < k; ++j)
            out[size_t(i) * k + j] = src[j];
    }
}

std::vector<uint64_t> readMask(Stream& s, uint32_t bits)
{
    std::vector<uint64_t> m(bits / 64);
    s.read(m.data(), m.size() * 8);
    return m;
}

bool bit(const std::vector<uint64_t>& m, uint32_t i) { return (m[i >> 6] >> (i & 63)) & 1; }

// Reads a tree into c.comps grids (one per component of a vector grid).
struct TreeReader
{
    Stream& s;
    Context& c;
    std::vector<VdbGrid>& gs;
    std::vector<std::vector<uint64_t>> leafMasks; // (topology order, for the buffers pass)

    void tile(int32_t x, int32_t y, int32_t z, int32_t size, const float* value)
    {
        for (int j = 0; j < c.comps; ++j)
            if (value[j] != c.background[j])
                gs[size_t(j)].tiles.push_back({{x, y, z}, size, value[j]});
    }

    // An internal node: log2Dim 5 (32^3 children of 128^3) or 4 (16^3 children = leaves of 8^3).
    void internal(int32_t ox, int32_t oy, int32_t oz, int log2Dim)
    {
        const int k = c.comps;
        const uint32_t n = 1u << (3 * log2Dim);
        const int childTotal = log2Dim == 5 ? 7 : 3;
        std::vector<uint64_t> childMask = readMask(s, n), valueMask = readMask(s, n);
        std::vector<float> values(size_t(n) * k);
        for (uint32_t i = 0; i < n; ++i)
            for (int j = 0; j < k; ++j)
                values[size_t(i) * k + j] = c.background[j];
        if (c.version < kInternalNodeCompression)
            throw Fail("this OpenVDB file is too old (format version " + std::to_string(c.version) + ")");
        if (c.version < kNodeMaskCompression)
        {
            uint32_t off = 0;
            for (uint32_t i = 0; i < n; ++i)
                off += uint32_t(!bit(childMask, i));
            std::vector<float> packed(size_t(off) * k);
            readValues(s, c, packed.data(), off, valueMask);
            for (uint32_t i = 0, m = 0; i < n; ++i)
                if (!bit(childMask, i))
                {
                    for (int j = 0; j < k; ++j)
                        values[size_t(i) * k + j] = packed[size_t(m) * k + j];
                    ++m;
                }
        }
        else
            readValues(s, c, values.data(), n, valueMask);
        auto childOrigin = [&](uint32_t i, int32_t& x, int32_t& y, int32_t& z) {
            const uint32_t m = (1u << log2Dim) - 1;
            x = ox + int32_t((i >> (2 * log2Dim)) << childTotal);
            y = oy + int32_t(((i >> log2Dim) & m) << childTotal);
            z = oz + int32_t((i & m) << childTotal);
        };
        for (uint32_t i = 0; i < n; ++i)
            if (!bit(childMask, i) && bit(valueMask, i))
            {
                int32_t x, y, z;
                childOrigin(i, x, y, z);
                tile(x, y, z, 1 << childTotal, &values[size_t(i) * k]);
            }
        for (uint32_t i = 0; i < n; ++i)
            if (bit(childMask, i))
            {
                int32_t x, y, z;
                childOrigin(i, x, y, z);
                if (log2Dim == 5)
                    internal(x, y, z, 4);
                else
                {
                    leafMasks.push_back(readMask(s, 512));
                    for (VdbGrid& g : gs)
                        g.leafOrigins.push_back({x, y, z});
                }
            }
    }

    void topology()
    {
        const int32_t buffers = s.get<int32_t>();
        if (buffers != 1)
            throw Fail("unexpected tree layout (" + std::to_string(buffers) + " buffers)");
        if (c.version < kRootNodeMap)
            throw Fail("this OpenVDB file is too old (format version " + std::to_string(c.version) + ")");
        s.read(c.background, size_t(c.comps) * 4);
        for (int j = 0; j < c.comps; ++j)
            gs[size_t(j)].background = c.background[j];
        const uint32_t tiles = s.get<uint32_t>(), children = s.get<uint32_t>();
        for (uint32_t i = 0; i < tiles; ++i)
        {
            int32_t v[3];
            s.read(v, 12);
            float value[3];
            s.read(value, size_t(c.comps) * 4);
            const bool active = s.get<uint8_t>() != 0;
            if (active)
                tile(v[0], v[1], v[2], 4096, value);
        }
        for (uint32_t i = 0; i < children; ++i)
        {
            int32_t v[3];
            s.read(v, 12);
            internal(v[0], v[1], v[2], 5);
        }
    }

    void buffers()
    {
        const int k = c.comps;
        const size_t leaves = gs[0].leafOrigins.size();
        for (VdbGrid& g : gs)
            g.leafValues.resize(leaves * 512);
        std::vector<float> tmp(size_t(512) * k);
        for (size_t i = 0; i < leaves; ++i)
        {
            std::vector<uint64_t> mask = readMask(s, 512);
            if (c.version < kNodeMaskCompression)
            {
                s.skip(12); // origin
                s.skip(1);  // number of buffers
            }
            readValues(s, c, tmp.data(), 512, mask);
            for (int j = 0; j < k; ++j)
            {
                float* dst = gs[size_t(j)].leafValues.data() + i * 512;
                for (int v = 0; v < 512; ++v)
                    dst[v] = tmp[size_t(v) * k + j];
            }
        }
    }
};
void readMetaMap(Stream& s, VdbGrid* g, VdbGridInfo* info = nullptr)
{
    const uint32_t n = s.get<uint32_t>();
    for (uint32_t i = 0; i < n; ++i)
    {
        const std::string name = s.str(), type = s.str();
        const uint32_t size = s.get<uint32_t>();
        if (info && type == "vec3i" && size == 12 && (name == "file_bbox_min" || name == "file_bbox_max"))
        {
            int32_t v[3];
            s.read(v, 12);
            auto& dst = name == "file_bbox_min" ? info->bboxMin : info->bboxMax;
            dst = {v[0], v[1], v[2]};
            info->hasBounds = true;
        }
        else if (g && name == "class" && type == "string")
        {
            std::string v(size, '\0');
            if (size)
                s.read(v.data(), size);
            g->gridClass = v;
        }
        else
            s.skip(size);
    }
}

void readTransform(Stream& s, VdbGrid& g)
{
    const std::string map = s.str();
    double d[18];
    auto set = [&](double sx, double sy, double sz, double tx, double ty, double tz) {
        g.indexToWorld = {sx, 0, 0, tx, 0, sy, 0, ty, 0, 0, sz, tz};
    };
    if (map == "UniformScaleMap" || map == "ScaleMap")
    {
        s.read(d, 15 * 8);
        set(d[0], d[1], d[2], 0, 0, 0);
    }
    else if (map == "UniformScaleTranslateMap" || map == "ScaleTranslateMap")
    {
        s.read(d, 18 * 8);
        set(d[3], d[4], d[5], d[0], d[1], d[2]);
    }
    else if (map == "TranslationMap")
    {
        s.read(d, 3 * 8);
        set(1, 1, 1, d[0], d[1], d[2]);
    }
    else if (map == "AffineMap" || map == "UnitaryMap")
    {
        double m[16];
        s.read(m, 16 * 8);
        // OpenVDB: row vectors, world = (i, j, k, 1) * M.
        g.indexToWorld = {m[0], m[4], m[8], m[12], m[1], m[5], m[9], m[13], m[2], m[6], m[10], m[14]};
    }
    else
        throw Fail("grid '" + g.name + "' uses a '" + map + "' transform, which isn't supported yet");
}

struct Descriptor
{
    std::string name, type;
    bool half = false, instance = false;
    int64_t gridPos = 0, blockPos = 0, endPos = 0;
};

// The header and grid descriptors.
std::vector<Descriptor> readHeader(Stream& s, Context& file)
{
    if (s.get<int64_t>() != 0x56444220)
        throw Fail("not an OpenVDB file");
    file.version = s.get<uint32_t>();
    if (file.version < kSelectiveCompression - 10)
        throw Fail("this OpenVDB file is too old (format version " + std::to_string(file.version) + ")");
    if (file.version >= 211)
        s.skip(8); // library version
    uint8_t offsets = 1;
    if (file.version >= 212)
        offsets = s.get<uint8_t>();
    if (file.version >= kSelectiveCompression && file.version < kNodeMaskCompression)
        file.compression = s.get<uint8_t>() ? kZip : 0;
    if (file.version >= kBoostUuid)
        s.skip(36);
    else
        s.skip(16);
    readMetaMap(s, nullptr);
    if (!offsets)
        throw Fail("this OpenVDB file was written without grid offsets (streamed): not supported yet");
    const int32_t count = s.get<int32_t>();
    std::vector<Descriptor> out;
    for (int32_t i = 0; i < count; ++i)
    {
        Descriptor d;
        d.name = s.str();
        const size_t sep = d.name.find('\x1e');
        if (sep != std::string::npos)
            d.name.resize(sep);
        d.type = s.str();
        const std::string halfTag = "_HalfFloat";
        if (d.type.size() > halfTag.size() && d.type.compare(d.type.size() - halfTag.size(), halfTag.size(), halfTag) == 0)
        {
            d.half = true;
            d.type.resize(d.type.size() - halfTag.size());
        }
        if (file.version >= kGridInstancing)
            d.instance = !s.str().empty();
        d.gridPos = s.get<int64_t>();
        d.blockPos = s.get<int64_t>();
        d.endPos = s.get<int64_t>();
        out.push_back(d);
        s.seek(d.endPos);
    }
    return out;
}

} // namespace

bool listVdbGrids(const std::string& path, std::vector<VdbGridInfo>& grids, std::string& error)
{
    try
    {
        Stream s(path);
        Context file;
        for (const Descriptor& d : readHeader(s, file))
        {
            VdbGridInfo info;
            info.name = d.name;
            info.type = d.type;
            // Bounds and transform (cheap: metadata and transform sit at the start of the grid).
            try
            {
                s.seek(d.gridPos);
                if (file.version >= kNodeMaskCompression)
                    s.get<uint32_t>();
                readMetaMap(s, nullptr, &info);
                if (file.version >= kGridInstancing)
                {
                    VdbGrid t;
                    readTransform(s, t);
                    info.indexToWorld = t.indexToWorld;
                }
            }
            catch (const std::exception&)
            {
                info.hasBounds = false;
            }
            grids.push_back(info);
        }
        return true;
    }
    catch (const std::exception& e)
    {
        error = e.what();
        return false;
    }
}

bool readVdb(const std::string& path, const std::vector<std::string>& wanted, std::vector<VdbGrid>& grids, std::string& error,
             std::vector<std::string>* skipped)
{
    try
    {
        Stream s(path);
        Context file;
        const std::vector<Descriptor> list = readHeader(s, file);
        for (const Descriptor& d : list)
        {
            // Vector grids (vec3s: velocity, colour) come out as three float grids, <name>.x / .y / .z; asking for the
            // grid's own name or any component reads all three.
            const bool vec = d.type == "Tree_vec3s_5_4_3";
            auto wants = [&](const std::string& n) { return std::find(wanted.begin(), wanted.end(), n) != wanted.end(); };
            if (!wanted.empty() && !wants(d.name) && !(vec && (wants(d.name + ".x") || wants(d.name + ".y") || wants(d.name + ".z"))))
                continue;
            if ((d.type != "Tree_float_5_4_3" && !vec) || d.instance)
            {
                if (skipped)
                    skipped->push_back(d.name + " (" + d.type + (d.instance ? ", instance" : "") + ")");
                continue;
            }
            Context c = file;
            c.half = d.half;
            c.comps = vec ? 3 : 1;
            std::vector<VdbGrid> gs(size_t(c.comps));
            s.seek(d.gridPos);
            if (file.version >= kNodeMaskCompression)
                c.compression = s.get<uint32_t>();
            readMetaMap(s, &gs[0]);
            TreeReader tree{s, c, gs, {}};
            if (file.version >= kGridInstancing)
            {
                readTransform(s, gs[0]);
                tree.topology();
            }
            else
            {
                tree.topology();
                readTransform(s, gs[0]);
            }
            s.seek(d.blockPos);
            tree.buffers();
            static const char* suffix[3] = {".x", ".y", ".z"};
            const std::string gridClass = gs[0].gridClass; // (component 0 is moved out first)
            const auto indexToWorld = gs[0].indexToWorld;
            for (int j = 0; j < c.comps; ++j)
            {
                VdbGrid& g = gs[size_t(j)];
                g.name = vec ? d.name + suffix[j] : d.name;
                g.gridClass = gridClass;
                g.indexToWorld = indexToWorld;
                // Bounds.
                int32_t lo[3] = {INT32_MAX, INT32_MAX, INT32_MAX}, hi[3] = {INT32_MIN, INT32_MIN, INT32_MIN};
                for (const auto& o : g.leafOrigins)
                    for (int k = 0; k < 3; ++k)
                    {
                        lo[k] = std::min(lo[k], o[k]);
                        hi[k] = std::max(hi[k], o[k] + 8);
                    }
                for (const auto& t : g.tiles)
                    for (int k = 0; k < 3; ++k)
                    {
                        lo[k] = std::min(lo[k], t.origin[k]);
                        hi[k] = std::max(hi[k], t.origin[k] + t.size);
                    }
                if (lo[0] <= hi[0])
                    for (int k = 0; k < 3; ++k)
                    {
                        g.indexMin[k] = lo[k];
                        g.indexMax[k] = hi[k];
                    }
                grids.push_back(std::move(g));
            }
        }        return true;
    }
    catch (const std::exception& e)
    {
        error = e.what();
        return false;
    }
}

} // namespace bv
