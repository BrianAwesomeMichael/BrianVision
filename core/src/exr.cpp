#include "bv/exr.h"

#include <tinyexr.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <thread>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace bv
{
namespace
{

void putBytes(std::vector<char>& out, const void* data, size_t n)
{
    const char* p = static_cast<const char*>(data);
    out.insert(out.end(), p, p + n);
}
template <typename T> void put(std::vector<char>& out, T v) { putBytes(out, &v, sizeof(T)); }
void putString(std::vector<char>& out, const char* s) { putBytes(out, s, std::strlen(s) + 1); }

void attribute(std::vector<char>& out, const char* name, const char* type, const std::vector<char>& value)
{
    putString(out, name);
    putString(out, type);
    put<int32_t>(out, int32_t(value.size()));
    out.insert(out.end(), value.begin(), value.end());
}

} // namespace

namespace
{
// in: width*height*inChannels floats (3 = RGB, 4 = RGBA). Alpha is 1 when the input has none.
void writeExr(const std::string& path, uint32_t width, uint32_t height, const std::vector<float>& rgb,
              int inChannels, bool withAlpha)
{
    if (rgb.size() != size_t(width) * height * inChannels)
        throw std::runtime_error("writeExr: image size doesn't match " + path);

    // EXR wants channels in alphabetical order.
    const std::vector<char> names = withAlpha ? std::vector<char>{'A', 'B', 'G', 'R'} : std::vector<char>{'B', 'G', 'R'};
    const int channelCount = int(names.size());

    std::vector<char> file;
    put<uint32_t>(file, 20000630u); // magic number
    put<uint32_t>(file, 2u);        // version 2, single-part scanline

    {
        std::vector<char> v;
        for (char c : names)
        {
            const char name[2] = {c, 0};
            putBytes(v, name, 2);
            put<int32_t>(v, 2); // FLOAT
            put<uint8_t>(v, 0); // pLinear
            put<uint8_t>(v, 0);
            put<uint8_t>(v, 0);
            put<uint8_t>(v, 0);
            put<int32_t>(v, 1); // x sampling
            put<int32_t>(v, 1); // y sampling
        }
        put<uint8_t>(v, 0);
        attribute(file, "channels", "chlist", v);
    }
    attribute(file, "compression", "compression", {0}); // none
    {
        std::vector<char> box;
        put<int32_t>(box, 0);
        put<int32_t>(box, 0);
        put<int32_t>(box, int32_t(width) - 1);
        put<int32_t>(box, int32_t(height) - 1);
        attribute(file, "dataWindow", "box2i", box);
        attribute(file, "displayWindow", "box2i", box);
    }
    attribute(file, "lineOrder", "lineOrder", {0}); // increasing y
    {
        std::vector<char> v;
        put<float>(v, 1.0f);
        attribute(file, "pixelAspectRatio", "float", v);
        attribute(file, "screenWindowWidth", "float", v);
    }
    {
        std::vector<char> v;
        put<float>(v, 0.0f);
        put<float>(v, 0.0f);
        attribute(file, "screenWindowCenter", "v2f", v);
    }
    put<uint8_t>(file, 0); // end of header

    // Offset table: one entry per scanline.
    const size_t lineBytes = size_t(width) * channelCount * sizeof(float);
    const size_t blockBytes = 8 + lineBytes;
    const size_t tableStart = file.size();
    const size_t firstBlock = tableStart + size_t(height) * 8;
    for (uint32_t y = 0; y < height; ++y)
        put<uint64_t>(file, uint64_t(firstBlock + y * blockBytes));

    file.reserve(firstBlock + size_t(height) * blockBytes);
    std::vector<float> line(size_t(width) * channelCount);
    for (uint32_t y = 0; y < height; ++y)
    {
        put<int32_t>(file, int32_t(y));
        put<int32_t>(file, int32_t(lineBytes));
        for (int c = 0; c < channelCount; ++c)
        {
            float* dst = line.data() + size_t(c) * width;
            const char name = names[c];
            for (uint32_t x = 0; x < width; ++x)
            {
                const float* px = &rgb[(size_t(y) * width + x) * inChannels];
                dst[x] = name == 'A' ? (inChannels == 4 ? px[3] : 1.0f) : name == 'R' ? px[0] : name == 'G' ? px[1] : px[2];
            }
        }
        putBytes(file, line.data(), lineBytes);
    }

    std::ofstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("Can't write " + path);
    f.write(file.data(), std::streamsize(file.size()));
    if (!f)
        throw std::runtime_error("Failed while writing " + path);
}
} // namespace

void writeExrRgb(const std::string& path, uint32_t width, uint32_t height, const std::vector<float>& rgb,
                 bool withAlpha)
{
    writeExr(path, width, height, rgb, 3, withAlpha);
}

void writeExrRgba(const std::string& path, uint32_t width, uint32_t height, const std::vector<float>& rgba)
{
    writeExr(path, width, height, rgba, 4, true);
}

void writeExrLayers(const std::string& path, uint32_t width, uint32_t height, const std::vector<ExrLayer>& layers,
                    bool halfFloat, bool zip, const std::vector<std::pair<std::string, std::string>>& attributes)
{
    const size_t pixels = size_t(width) * height;
    struct Channel
    {
        std::string name;
        std::vector<float> plane;
        bool fullFloat = false;
    };
    std::vector<Channel> channels;
    for (const ExrLayer& layer : layers)
    {
        if (!layer.data || (layer.channels != 1 && layer.channels != 3 && layer.channels != 4))
            throw std::runtime_error("writeExrLayers: bad layer " + layer.name);
        static const char* rgba[] = {"R", "G", "B", "A"};
        for (int c = 0; c < layer.channels; ++c)
        {
            Channel ch;
            if (layer.channels == 1)
                ch.name = layer.name.empty() ? "Y" : layer.name;
            else
                ch.name = layer.name.empty() ? rgba[c] : layer.name + "." + rgba[c];
            ch.fullFloat = layer.fullFloat;
            ch.plane.resize(pixels);
            for (size_t i = 0; i < pixels; ++i)
                ch.plane[i] = layer.data[i * layer.channels + c];
            channels.push_back(std::move(ch));
        }
    }
    // EXR lists channels in alphabetical order.
    std::sort(channels.begin(), channels.end(), [](const Channel& a, const Channel& b) { return a.name < b.name; });

    std::vector<EXRChannelInfo> infos(channels.size());
    std::vector<int> inTypes(channels.size(), TINYEXR_PIXELTYPE_FLOAT);
    std::vector<int> outTypes(channels.size(), halfFloat ? TINYEXR_PIXELTYPE_HALF : TINYEXR_PIXELTYPE_FLOAT);
    std::vector<unsigned char*> planes(channels.size());
    for (size_t i = 0; i < channels.size(); ++i)
    {
        if (channels[i].fullFloat)
            outTypes[i] = TINYEXR_PIXELTYPE_FLOAT;
        std::memset(&infos[i], 0, sizeof(EXRChannelInfo));
        std::memcpy(infos[i].name, channels[i].name.c_str(), std::min<size_t>(channels[i].name.size(), 255));
        planes[i] = reinterpret_cast<unsigned char*>(channels[i].plane.data());
    }

    EXRHeader header;
    InitEXRHeader(&header);
    header.num_channels = int(channels.size());
    header.channels = infos.data();
    header.pixel_types = inTypes.data();
    header.requested_pixel_types = outTypes.data();
    header.compression_type = zip ? TINYEXR_COMPRESSIONTYPE_ZIP : TINYEXR_COMPRESSIONTYPE_NONE;
    // Extra string attributes (OpenEXR strings: the characters, no terminating zero).
    std::vector<EXRAttribute> extra(attributes.size());
    for (size_t i = 0; i < attributes.size(); ++i)
    {
        std::memset(&extra[i], 0, sizeof(EXRAttribute));
        std::memcpy(extra[i].name, attributes[i].first.c_str(), std::min<size_t>(attributes[i].first.size(), 255));
        std::memcpy(extra[i].type, "string", 6);
        extra[i].value = reinterpret_cast<unsigned char*>(const_cast<char*>(attributes[i].second.data()));
        extra[i].size = int(attributes[i].second.size());
    }
    header.num_custom_attributes = int(extra.size());
    header.custom_attributes = extra.empty() ? nullptr : extra.data();

    EXRImage image;
    InitEXRImage(&image);
    image.num_channels = int(channels.size());
    image.images = planes.data();
    image.width = int(width);
    image.height = int(height);

    // Written to a temporary file next to it, then swapped in: readers never see half a file, and
    // a file another program still holds (Dropbox syncing, a viewer) is retried for a moment.
    const std::string temp = path + ".writing";
    const char* err = nullptr;
    if (SaveEXRImageToFile(&image, &header, temp.c_str(), &err) != TINYEXR_SUCCESS)
    {
        const std::string message = err ? err : "unknown error";
        if (err)
            FreeEXRErrorMessage(err);
        throw std::runtime_error("Can't write " + temp + ": " + message);
    }
    std::error_code ec;
    for (int attempt = 0; attempt < 40; ++attempt)
    {
        std::filesystem::rename(temp, path, ec);
        if (!ec)
            return;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    std::filesystem::remove(temp, ec);
    throw std::runtime_error("Can't replace " + path + " (in use by another program?)");
}

void readExrRgba(const std::string& path, uint32_t& width, uint32_t& height, std::vector<float>& rgba)
{
    float* data = nullptr;
    int w = 0, h = 0;
    const char* err = nullptr;
    int ok = LoadEXR(&data, &w, &h, path.c_str(), &err);
    if (ok != TINYEXR_SUCCESS)
    {
        // No plain R/G/B: try the first layer (e.g. a file with only "Beauty.R" style channels).
        if (err)
            FreeEXRErrorMessage(err);
        err = nullptr;
        const char** names = nullptr;
        int count = 0;
        if (EXRLayers(path.c_str(), &names, &count, &err) == TINYEXR_SUCCESS && count > 0)
        {
            const std::string first = names[0];
            for (int i = 0; i < count; ++i)
                std::free(const_cast<char*>(names[i]));
            std::free(names);
            ok = LoadEXRWithLayer(&data, &w, &h, path.c_str(), first.c_str(), &err);
        }
    }
    if (ok != TINYEXR_SUCCESS || !data)
    {
        const std::string msg = err ? err : "unknown error";
        if (err)
            FreeEXRErrorMessage(err);
        throw std::runtime_error("Couldn't read " + path + ": " + msg);
    }
    width = uint32_t(w);
    height = uint32_t(h);
    rgba.assign(data, data + size_t(w) * h * 4);
    std::free(data);
}

} // namespace bv
