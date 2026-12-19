#include "mnode_load.h"

#define MINIZ_NO_TIME
#include <miniz.h>
#include <stb_image.h>
#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace bv
{
namespace
{
void check(cudaError_t e)
{
    if (e != cudaSuccess) throw std::runtime_error(std::string("MNode CUDA: ") + cudaGetErrorString(e));
}

struct Setting
{
    std::string label;
    unsigned link;
    float low, high;
    bool rebuild;
    std::vector<unsigned> offsets;
    std::vector<float> defaults;
};

// v1 has only forward branches. Walk both successors backwards, keeping
// a definition if either path can read it. Places contain position and
// normal together. A grey input still reads its underlying RGB register.
std::vector<mnode::Step> slice(const mnode::Package& p, unsigned mask, std::vector<unsigned>* users = nullptr)
{
    using Live = std::bitset<mnode::registers + mnode::places>;
    const size_t n = p.steps.size();
    std::vector<Live> live(n + 1);
    std::vector<unsigned> count(n + 1);
    std::vector<mnode::Step> result;
    for (size_t i = n; i-- > 0;)
    {
        auto s = p.steps[i];
        const unsigned op = unsigned(s.op), dst = unsigned(s.dst);
        const unsigned a = unsigned(s.a) & 63, b = unsigned(s.b) & 63, c = unsigned(s.c);
        const unsigned place = mnode::registers + unsigned(s.context);
        Live& used = live[i];
        used = live[i + 1];
        const bool branch = op == 100 || op == 109 || op == 110 || op == 113;
        if (branch)
        {
            used |= live.at(unsigned(s.jump));
            s.jump = float(count.at(unsigned(s.jump)));
        }
        bool keep = true;
        if (op == 115)
        {
            keep = (mask & (1u << unsigned(p.parts.at(c).channel))) != 0;
            if (keep) used.set(a);
        }
        else
        {
            const bool writesPlace = (op >= 102 && op <= 110 && op != 107) || op == 113 || op == 119 || op == 120;
            const unsigned dest = writesPlace ? mnode::registers + dst : dst;
            keep = branch || used.test(dest);
            if (keep)
            {
                if (op != 111 && op != 114 && !(op == 107 && c)) used.reset(dest);
                if (op == 110 || op == 113) used.reset(b);
                if (writesPlace || op < 100 || op == 118) used.set(place);
                if (op < 100 || op == 118 || op == 101 || op == 111 || op == 114) used.set(a).set(b);
                if (op == 100 || op == 104 || op == 105 || op == 107 || op == 108 || op == 116 || op == 117)
                    used.set(a);
                if ((op == 100 || op == 101) && c != 127) used.set(c & 63);
            }
        }
        if (keep)
        {
            result.push_back(s);
            if (users) (*users)[i] |= mask;
        }
        count[i] = unsigned(result.size());
    }
    std::reverse(result.begin(), result.end());
    for (auto& s : result)
        if (s.op == 100 || s.op == 109 || s.op == 110 || s.op == 113)
            s.jump = float(result.size() - unsigned(s.jump));
    return result;
}

// package.h validates the canonical manifest. The v1 writer emits settings in this order.
std::vector<Setting> controls(const std::string& json)
{
    std::istringstream in(json);
    in.imbue(std::locale::classic());
    auto require = [](bool ok) { if (!ok) throw std::runtime_error("Invalid MNode setting"); };
    auto take = [&](const char* s) { while (*s) require(in.get() == *s++); };
    auto array = [&](auto& values) {
        take("[");
        while (in.peek() != ']')
        {
            if (!values.empty()) take(",");
            require(bool(in >> values.emplace_back()));
        }
        take("]");
    };
    std::vector<Setting> result;
    take("[");
    while (in.peek() != ']')
    {
        if (!result.empty()) take(",");
        Setting& s = result.emplace_back();
        std::string group;
        float step;
        take(R"({"label":)"); in >> std::quoted(s.label);
        take(R"(,"group":)"); in >> std::quoted(group);
        take(R"(,"link":)"); in >> s.link;
        take(R"(,"min":)"); in >> s.low;
        take(R"(,"max":)"); in >> s.high;
        take(R"(,"step":)"); in >> step;
        take(R"(,"requiresRebuild":)"); in >> std::boolalpha >> s.rebuild;
        take(R"(,"offsets":)"); array(s.offsets);
        take(R"(,"default":)"); array(s.defaults);
        take("}");
        require(s.defaults.size() == 1 || s.defaults.size() == 3);
    }
    return result;
}
}

struct MNodeInstance::Storage
{
    std::string path;
    std::filesystem::file_time_type stamp;
    mnode::Package source;
    std::vector<Setting> settings;
    std::vector<float> active;
    std::vector<unsigned> users;
    bool filter = false;
    MNodeProgram gpu{};
    MNodeProgram* ptr = nullptr;
    uint32_t mask = 0;
    std::vector<void*> buffers;
    cudaArray_t arrays[mnode::Channels]{};

    ~Storage()
    {
        if (gpu.numbers) cudaDestroyTextureObject(gpu.numbers);
        for (unsigned i = 0; i < mnode::Channels; ++i)
        {
            if (gpu.baked[i]) cudaDestroyTextureObject(gpu.baked[i]);
            if (arrays[i]) cudaFreeArray(arrays[i]);
        }
        for (void* p : buffers) cudaFree(p);
    }

    template<class T> T* upload(const T* src, size_t n)
    {
        if (!n) return nullptr;
        void*& p = buffers.emplace_back(nullptr);
        check(cudaMalloc(&p, n * sizeof(T)));
        check(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
        return static_cast<T*>(p);
    }

    // Only an unsupported VM version may bypass v1 validation. Never extract arbitrary paths.
    void fallback()
    {
        mz_zip_archive zip{};
        if (!mz_zip_reader_init_file(&zip, path.c_str(), 0)) throw std::runtime_error("Cannot read MNode fallback");
        struct Close { mz_zip_archive& z; ~Close() { mz_zip_reader_end(&z); } } close{zip};
        size_t remaining = 512ull << 20;
        const auto programIndex = mz_zip_reader_locate_file(&zip, "program.bin", nullptr, 0);
        mz_zip_archive_file_stat info{};
        if (programIndex < 0 || !mz_zip_reader_file_stat(&zip, programIndex, &info) ||
            info.m_uncomp_size < 8 || info.m_uncomp_size > remaining)
            throw std::runtime_error("Invalid MNode program header");
        std::vector<unsigned char> program(size_t(info.m_uncomp_size));
        if (!mz_zip_reader_extract_to_mem(&zip, programIndex, program.data(), program.size(), 0) ||
            std::memcmp(program.data(), "MNOD", 4))
            throw std::runtime_error("Invalid MNode program signature");
        for (unsigned i = 0; i < mnode::Channels; ++i)
        {
            const std::string name = std::string("baked/") + mnode::names[i] + ".1001.png";
            int index = mz_zip_reader_locate_file(&zip, name.c_str(), nullptr, 0);
            if (index < 0) continue;
            mz_zip_archive_file_stat stat{};
            if (!mz_zip_reader_file_stat(&zip, index, &stat) || stat.m_uncomp_size > remaining)
                throw std::runtime_error("Invalid baked MNode entry");
            remaining -= size_t(stat.m_uncomp_size);
            std::vector<unsigned char> bytes(size_t(stat.m_uncomp_size));
            int w, h, c;
            if (!mz_zip_reader_extract_to_mem(&zip, index, bytes.data(), bytes.size(), 0) ||
                !stbi_info_from_memory(bytes.data(), int(bytes.size()), &w, &h, &c) || w < 1 || w > 4096 || w != h)
                throw std::runtime_error("Invalid baked MNode map");
            std::unique_ptr<stbi_us, decltype(&stbi_image_free)> pixels(
                stbi_load_16_from_memory(bytes.data(), int(bytes.size()), &w, &h, &c, 4), stbi_image_free);
            if (!pixels) throw std::runtime_error("Cannot decode baked MNode map");
            auto desc = cudaCreateChannelDesc<ushort4>();
            check(cudaMallocArray(&arrays[i], &desc, w, h));
            check(cudaMemcpy2DToArray(arrays[i], 0, 0, pixels.get(), w*8, w*8, h, cudaMemcpyHostToDevice));
            cudaResourceDesc resource{};
            resource.resType = cudaResourceTypeArray;
            resource.res.array.array = arrays[i];
            cudaTextureDesc tex{};
            tex.normalizedCoords = 1;
            tex.readMode = cudaReadModeNormalizedFloat;
            tex.filterMode = cudaFilterModeLinear;
            check(cudaCreateTextureObject(&gpu.baked[i], &resource, &tex, nullptr));
            mask |= 1u << i;
        }
        if (!mask) throw std::runtime_error("Unsupported MNode program and no baked maps");
        std::fprintf(stderr, "MNode %s: unsupported program version, using baked maps\n", path.c_str());
    }
};

MNodeInstance::MNodeInstance(const std::string& file) : data(std::make_unique<Storage>())
{
    auto& d = *data;
    d.path = file;
    d.stamp = std::filesystem::last_write_time(file);
    auto& p = d.source;
    try { p = mnode::load(file); }
    catch (const std::exception& e)
    {
        if (std::string(e.what()) != "Unsupported MNode program") throw;
        d.fallback();
        d.ptr = d.upload(&d.gpu, 1);
        return;
    }
    d.settings = controls(p.settings);
    for (const auto& s : d.settings)
        for (size_t offset : s.offsets)
            if (offset + s.defaults.size() > p.numbers.size())
                throw std::runtime_error("MNode setting outside numbers block: " + s.label);
    d.active = p.numbers;
    for (auto part : p.parts) d.mask |= 1u << unsigned(part.channel);
    d.users.resize(p.steps.size());
    for (unsigned k = 0; k < mnode::Channels; ++k)
        if (d.mask & (1u << k)) slice(p, 1u << k, &d.users);
    auto& vm = d.gpu.vm;
    vm = p.view();
    vm.steps = d.upload(p.steps.data(), p.steps.size());
    vm.parts = d.upload(p.parts.data(), p.parts.size());
    d.filter = std::getenv("BV_MNODE_FILTER") != nullptr && !std::getenv("BV_MNODE_VM");
    // Level zero keeps the original offsets. Each following row of picture
    // descriptors is one mip level. Smaller pictures repeat their 1x1 entry.
    auto pictures = p.pictures;
    if (d.filter && vm.pictureCount)
    {
        size_t start = 0;
        while (std::any_of(pictures.begin() + start, pictures.end(), [](auto pic) { return pic.size > 1; }))
        {
            for (unsigned k = 0; k < vm.pictureCount; ++k)
            {
                auto pic = pictures[start + k];
                if (pic.size > 1)
                {
                    const unsigned n = pic.size, m = n / 2, nc = pic.components;
                    const unsigned offset = unsigned(d.active.size());
                    for (unsigned y = 0; y < m; ++y)
                        for (unsigned x = 0; x < m; ++x)
                            for (unsigned c = 0; c < nc; ++c)
                            {
                                float sum = 0;
                                unsigned samples = 0;
                                for (unsigned j = y*n/m; j < (y+1)*n/m; ++j)
                                    for (unsigned i = x*n/m; i < (x+1)*n/m; ++i)
                                    {
                                        sum += d.active[pic.offset + (j*n+i)*nc+c];
                                        ++samples;
                                    }
                                d.active.push_back(sum / samples);
                            }
                    pic = {offset, m, nc};
                }
                pictures.push_back(pic);
            }
            start += vm.pictureCount;
        }
    }
    vm.pictures = d.upload(pictures.data(), pictures.size());
    vm.numbers = d.upload(d.active.data(), d.active.size());
    if (vm.pictureCount)
    {
        cudaResourceDesc resource{};
        resource.resType = cudaResourceTypeLinear;
        resource.res.linear.devPtr = const_cast<float*>(vm.numbers);
        resource.res.linear.desc = cudaCreateChannelDesc<float>();
        resource.res.linear.sizeInBytes = p.numbers.size() * sizeof(float);
        cudaTextureDesc tex{};
        check(cudaCreateTextureObject(&d.gpu.numbers, &resource, &tex, nullptr));
    }
    constexpr unsigned surface = ~((1u << mnode::Mask) | (1u << mnode::Sculpt));
    constexpr unsigned masks[ViewCount] = {~0u, surface, surface & ~(1u << mnode::Height),
        1u << mnode::Height, 1u << mnode::Opacity, 1u << mnode::Sculpt};
    MNodeProgram views[ViewCount];
    for (unsigned i = 0; i < ViewCount; ++i)
    {
        views[i] = d.gpu;
        if ((d.mask & masks[i]) == d.mask) continue;
        const auto steps = slice(p, masks[i]);
        views[i].vm.steps = d.upload(steps.data(), steps.size());
        views[i].vm.stepCount = unsigned(steps.size());
    }
    d.ptr = d.upload(views, ViewCount);
    std::fprintf(stderr, "MNode %s: %u GPU steps, %u pictures, span %g, fields %u (neutral bend=0, openness=1, near=0)\n",
                 file.c_str(), vm.stepCount, vm.pictureCount, vm.span, vm.fields);
}

MNodeInstance::~MNodeInstance() = default;
bool MNodeInstance::current(const std::string& file) const
{
    return file == data->path && data->stamp == std::filesystem::last_write_time(file);
}
const MNodeProgram* MNodeInstance::device() const { return data->ptr; }
uint32_t MNodeInstance::parts() const { return data->mask; }
size_t MNodeInstance::numberCount() const { return data->source.numbers.size(); }
bool MNodeInstance::filtered() const { return data->filter; }
unsigned MNodeInstance::users(unsigned step) const { return data->users.at(step); }
void MNodeInstance::setCallable(unsigned index)
{
    auto& d = *data;
    d.gpu.callable = index;
    d.gpu.diffuseDetail = std::getenv("BV_MNODE_FULL_DETAIL") != nullptr;
    check(cudaMemcpy(d.ptr, &d.gpu, sizeof(d.gpu), cudaMemcpyHostToDevice));
}
mnode::Program MNodeInstance::reference() const
{
    auto vm = data->source.view();
    vm.numbers = data->active.data();
    return vm;
}

void MNodeInstance::apply(const std::vector<std::string>& settings)
{
    auto& d = *data;
    std::map<size_t, float> edits;
    for (const auto& v : settings)
    {
        const auto eq = v.rfind('=');
        const auto label = v.substr(0, eq);
        auto it = std::find_if(d.settings.begin(), d.settings.end(), [&](const Setting& s){ return s.label == label; });
        if (eq == std::string::npos || it == d.settings.end()) throw std::runtime_error("Unknown MNode setting: " + v);
        for (const auto& s : d.settings)
        {
            if (&s != &*it && !(s.link && s.link == it->link)) continue;
            if (s.rebuild || s.offsets.empty()) throw std::runtime_error("Re-export required for " + s.label);
            std::istringstream in(v.substr(eq + 1));
            in.imbue(std::locale::classic());
            for (size_t k = 0; k < s.defaults.size(); ++k)
            {
                float value;
                if ((k && in.get() != ',') || !(in >> value) || !std::isfinite(value) || value < s.low || value > s.high)
                    throw std::runtime_error("Invalid MNode value: " + v);
                for (size_t offset : s.offsets) edits[offset + k] = value;
            }
            if (in.peek() != EOF) throw std::runtime_error("Unexpected MNode components: " + v);
        }
    }
    for (const auto& s : d.settings)
        for (size_t off : s.offsets)
            for (size_t k = off; k < off + s.defaults.size(); ++k)
            {
                const float value = edits.count(k) ? edits.at(k) : d.source.numbers.at(k);
                if (value == d.active.at(k)) continue;
                check(cudaMemcpy(const_cast<float*>(d.gpu.vm.numbers) + k, &value, sizeof(float), cudaMemcpyHostToDevice));
                d.active[k] = value;
            }
}
}
