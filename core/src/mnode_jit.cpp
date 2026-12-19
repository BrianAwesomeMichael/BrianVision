#include "mnode_load.h"
#include <nvrtc.h>
#include <windows.h>

#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace bv
{
namespace
{
// Extract the body of one instruction from the same header used by the VM.
// Keep forward branches (including skip-empty triplanar projections) intact.
// Only numeric operands from validated packages enter the generated source.
struct Evaluator
{
    std::string prefix, step;
    explicit Evaluator(bool filter)
    {
        static const char* chunks[] = {
#include "mnode_source.inc"
        };
        std::string text;
        for (auto chunk : chunks) text += chunk;
        auto find = [&](const char* marker) {
            const auto pos = text.find(marker);
            if (pos == std::string::npos) throw std::runtime_error("MNode evaluator layout changed");
            return pos;
        };
        const auto begin = find("        const Vec3 p = gP[ctx]");
        prefix = text.substr(0, find("MN_FN Result run("));
        prefix += "template<unsigned wanted> __device__ __forceinline__ Result evaluate("
                  "const Program &prog, Point point, unsigned requested, float footprint) {\n";
        const auto init = text.find("using namespace detail;", find("MN_FN Result run("));
        prefix += text.substr(init, find("    while (pc < prog.stepCount)") - init);
        step = text.substr(begin, find("    return out;") - begin);
        auto replace = [&](std::string from, std::string to) {
            auto i = step.find(from);
            if (i == std::string::npos) throw std::runtime_error("MNode instruction layout changed");
            step.replace(i, from.size(), to);
        };
        replace("if (op < 100", "if constexpr (op < 100");
        replace("plain(op, q, f, gNodeData + b, prog", "plain<op,noise,fractal>(q, f, params, prog");
        replace("uint lay = op == 3 ? 0 : uint(pr(b, 28));", "");
        replace("if (lay == 1)", "if constexpr (lay == 1)");
        replace("uint(part.channel)", "channel");
        replace("uint(part.channel)", "channel");
        for (int i = 0; i < 3; ++i) replace("pc = jump;", "SKIP;");
        replace("op == 115u", "op == 115u && (wanted & (1u << channel))");
        auto edit = [&](std::string from, std::string to) {
            auto i = prefix.find(from);
            if (i == std::string::npos) throw std::runtime_error("MNode function layout changed");
            prefix.replace(i, from.size(), to);
        };
        // Swirl overwrites the previous winner even on a soft rim. Evaluate
        // its three noise octaves once, preserving the original tie order.
        edit("float best = -1.0f, value = 0.5f;", "float best = -1.0f, r=0, x=0, y=0, ph=0, rim=0;");
        edit("value = 0.5f + (ringsAt(d * size, atan2f(ddy, ddx), phase) - 0.5f) * edge;",
             "r=d*size; x=ddx; y=ddy; ph=phase; rim=edge;");
        edit("return {value, value, value};\n    }\n    case 45:", R"(
        const float value = best < 0 ? .5f : .5f + (ringsAt(r, atan2f(y,x), ph) - .5f)*rim;
        return {value,value,value};
    }
    case 45:)");
        // Select the two axes and their signs without a divergent 12-way switch.
        const auto gradient = find("    switch (h % 12u)");
        prefix.replace(gradient, find("MN_FN float valueNoise") - gradient, R"(
    const unsigned g = h % 12u;
    const float a = g < 8 ? x : y, b = g < 4 ? y : z;
    return ((g & 1) ? -a : a) + ((g & 2) ? -b : b);
}
)");
        // For a positive 24-bit integer u, u/(2^24-1) rounds to the
        // successor of u/2^24. The increment is strictly over half an ULP
        // and at most one ULP. Zero stays zero. Avoid the precise division
        // at each gradient, cell, scratch and swirl hash.
        const char* unit = "unsigned bits24=h & 0xFFFFFFu; "
                           "return __uint_as_float(__float_as_uint(float(bits24)*0x1p-24f)+(bits24!=0));";
        edit("return float(h & 0xFFFFFFu) / 16777215.0f;", unit);
        const char* fraction = "return float(h & 0xFFFFFFu) / float(0xFFFFFF);";
        while (prefix.find(fraction) != std::string::npos) edit(fraction, unit);
        edit("if (o >= branches) break;", "if (o >= branches || allowed == 0.f) break;");
        // Vessels measures three slopes in the same noise field. Inside
        // one lattice cell the four evaluations share all 24 gradient
        // hashes. Keep the original subtraction order and handle crossings
        // separately, including offsets that round to the next integer.
        edit("MN_KIND float shNoise3(float x, float y, float z, int salt) {\n"
             "    int i = shFloor(x); int j = shFloor(y); int k = shFloor(z);",
             "__device__ __forceinline__ float cellNoise(float x,float y,float z,int salt,int i,int j,int k) {");
        edit("MN_KIND float3 shCells3(", R"(
MN_KIND float shNoise3(float x, float y, float z, int salt) {
    return cellNoise(x,y,z,salt,shFloor(x),shFloor(y),shFloor(z));
}
static __device__ __noinline__ float4 vesselNoise(float x,float y,float z,int salt) {
    const int i=shFloor(x), j=shFloor(y), k=shFloor(z);
    const float u=x+.02f, v=y+.02f, w=z+.02f;
    float4 n;
    n.x=cellNoise(x,y,z,salt,i,j,k);
    n.y=cellNoise(u,y,z,salt,i,j,k);
    n.z=cellNoise(x,v,z,salt,i,j,k);
    n.w=cellNoise(x,y,w,salt,i,j,k);
    if(shFloor(u)!=i) n.y=shNoise3(u,y,z,salt);
    if(shFloor(v)!=j) n.z=shNoise3(x,v,z,salt);
    if(shFloor(w)!=k) n.w=shNoise3(x,y,w,salt);
    return n;
}
MN_KIND float3 shCells3()");
        edit("float n0 = shNoise3(ax, ay, az, salt);",
             "float4 taps=vesselNoise(ax,ay,az,salt); float n0=taps.x;");
        edit("shNoise3(ax + 0.02f, ay, az, salt)", "taps.y");
        edit("shNoise3(ax, ay + 0.02f, az, salt)", "taps.z");
        edit("shNoise3(ax, ay, az + 0.02f, salt)", "taps.w");

        // Capture sibling outputs before projection. Applying the smoothstep
        // to a projected average would change the vessel mask.
        auto capture = [&](const char* name, std::string from, std::string to) {
            auto start = prefix.find(name);
            auto end = prefix.find("\n}", start);
            auto i = prefix.find(from, start);
            if (i == std::string::npos || i >= end) throw std::runtime_error("MNode sibling output changed");
            prefix.replace(i, from.size(), to);
        };
        for (auto name : {"float muscleAt(", "float vesselsAt(", "float boneAt("})
            capture(name, ") {", ", float* sibling = nullptr) {");
        capture("float muscleAt(", "if (gives == 3) return lines;",
                "if(sibling){sibling[1]=c.z; sibling[2]=between; sibling[3]=lines;} if(gives==3) return lines;");
        capture("float vesselsAt(", "if (gives == 1) return v",
                "if(sibling){sibling[1]=v>.05f?size_:0.f; sibling[2]=v;} if(gives==1) return v");
        capture("float boneAt(", "return gives == 1 ?",
                "if(sibling) sibling[1]=1.f-shSmooth(.2f,.35f,h); return gives == 1 ?");
        auto boneMask = [&](std::string value) {
            capture("float boneAt(", "if (gives == 1) return " + value + ";",
                    "if(sibling) sibling[1]=" + value + "; if(gives==1) return " + value + ";");
        };
        for (int i = 0; i < 3; ++i) boneMask("shSmooth(0.05f, 0.3f, pit)");
        boneMask("wear");
        boneMask("hole");
        prefix.insert(prefix.find("template<unsigned wanted>"), R"(
struct Siblings { float v[4]; };
template<int op, int kind, int lay>
__device__ __noinline__ Siblings siblings(Vec3 p, Vec3 n, const float* t) {
    using namespace detail;
    Siblings sum{};
    Vec3 weights = layWeights(n.x,n.y,n.z);
    #pragma unroll 1
    for(int axis=0; axis<(lay==1 ? 3 : 1); ++axis) {
        float w = lay!=1 ? 1.f : axis==0 ? weights.x : axis==1 ? weights.y : weights.z;
        if(!(w>0)) continue;
        Vec3 q = lay==2 ? Vec3{p.x,p.y,0} : lay!=1 ? p :
                 axis==0 ? Vec3{p.z,p.y,p.x*.2f} : axis==1 ? Vec3{p.x,p.z,p.y*.2f} : Vec3{p.x,p.y,p.z*.2f};
        Siblings s{};
        if constexpr(op==54)
            s.v[0]=muscleAt(q.x,q.y,q.z,t[0],t[1],t[2],t[3],t[4],0,t[6],t[7],t[19],s.v);
        if constexpr(op==59)
            s.v[0]=vesselsAt(q.x,q.y,q.z,t[0],t[1],t[2],t[3],t[4],0,t[6],t[7],t[16],t[19],t[22],s.v);
        if constexpr(op==61)
            s.v[0]=boneAt(q.x,q.y,q.z,float(kind),t[1],t[2],t[3],0,t[5],t[6],t[7],s.v);
        for(int k=0;k<4;k++) sum.v[k]+=s.v[k]*w;
    }
    return sum;
}
)");
        if (!filter) return;

        // Michaelangelo's gPixel rule for Noise. Only the explicit Noise
        // node receives a footprint. Internal noise in other nodes stays sharp.
        edit("noiseAt(const NoiseSettings &s, const Vec3f &p) {", R"(
noiseAt(const NoiseSettings &s, const Vec3f &p, float cells = 0) {
    auto fade = [](float width) {
        float t = clamp((width - .2f) / .4f, 0.f, 1.f);
        return 1.f - t*t*(3.f - 2.f*t);
    };
    const float mean = s.fractal == 2 ? -.5f : s.fractal == 3 ? .5f : s.fractal == 4 ? .25f : 0.f;
)");
        edit("value = base(s, p, s.seed);", "value = cells >= .6f ? 0.f : base(s,p,s.seed)*fade(cells);");
        edit("const float n = base(s, q, s.seed + o * 131);", R"(
            float keep = fade(cells);
            cells *= max(1.f,s.lacunarity);
            const float n = keep > 0 ? base(s, q, s.seed + o * 131) : 0.f;)");
        edit("sum += v * weight;", "sum += (keep < 1.f ? mean + (v-mean)*keep : v) * weight;");
        edit("noiseAt(ns, p * (1.f / max(ns.scale, 1e-4f)))",
             "noiseAt(ns, p * (1.f / max(ns.scale, 1e-4f)), pixel / max(ns.scale, 1e-4f))");
        edit("Vec3 plain(", "Vec3 plain(float pixel, ");
        replace("plain<op,noise,fractal>(", "plain<op,noise,fractal>(footprint * prog.span * (uv ? (output ? max(.01f,output[5]) : prog.tiling) : 1.f),");
        edit("return sample(prog.numbers + pic.offset, int(pic.size), int(pic.components), u, v);", R"(
        float frequency = op == 118 ? (param[31] < 0 ? max(1.f,floorf(param[0]+.5f)) : param[31]) / max(span,1e-4f)
                                    : 1.f / max(param[22],1e-4f);
        float lod = log2f(max(1.f, pixel * frequency * pic.size));
        const Picture* level = prog.pictures + uint(param[26]);
        while (lod >= 1 && level->size > 1) { level += prog.pictureCount; lod -= 1; }
        auto tap = [&](Picture l) { return sample(prog.numbers+l.offset, int(l.size), int(l.components), u, v); };
        Vec3 a = tap(*level);
        return level->size <= 1 || lod <= 0 ? a : a + (tap(level[prog.pictureCount])-a)*lod;)");
    }
};
}

// This string is also the pipeline key. An edit to any embedded constant
// invalidates the key. Curves, pictures, transforms and gains stay live.
std::string MNodeInstance::instructions() const
{
    const auto p = reference();
    if (!p.stepCount || p.stepCount > 160 || std::getenv("BV_MNODE_VM")) return {};
    std::ostringstream code;
    code.imbue(std::locale::classic());
    if (filtered()) code << "// filtered\n";
    // Only merge nodes reading the immutable root place. Equality of the
    // operands (except Gives) is part of the pipeline key, so an independent
    // edit to a sibling automatically breaks sharing. Memo lifetime is one
    // evaluate() call, never across distinct spatial samples.
    struct Group { unsigned op, block, count; };
    std::vector<Group> groups;
    std::vector<int> group(p.stepCount, -1);
    bool rootStable = true;
    for (unsigned i = 0; i < p.stepCount; ++i)
    {
        const auto& s = p.steps[i];
        const unsigned op = unsigned(s.op), b = unsigned(s.block);
        if (!s.dst && ((op >= 102 && op <= 110 && op != 107) || op == 113 || op == 119 || op == 120))
            rootStable = false;
        if (s.context || (op != 54 && op != 59 && op != 61)) continue;
        if (size_t(b) + mnode::blockSize > numberCount()) return {};
        const unsigned mode = op == 61 ? 4 : 5;
        const float gives = p.numbers[b+mode];
        if (!(gives >= 0 && gives <= (op == 54 ? 3 : op == 59 ? 2 : 1))) continue;
        if (op == 61 && !(p.numbers[b] >= 0 && p.numbers[b] <= 5)) continue;
        size_t j = 0;
        for (; j < groups.size(); ++j)
        {
            const auto& g = groups[j];
            const auto a = p.numbers + g.block, t = p.numbers + b;
            if (op == g.op && !std::memcmp(a,t,mode*sizeof(float)) &&
                !std::memcmp(a+mode+1,t+mode+1,(mnode::blockSize-mode-1)*sizeof(float))) break;
        }
        if (j == groups.size()) groups.push_back({op,b,0});
        ++groups[j].count;
        group[i] = int(j);
    }
    for (size_t j=0; j<groups.size(); ++j)
        if (rootStable && groups[j].count > 1)
            code << "Siblings memo" << j << "{}; bool ready" << j << "=false;\n";
    for (unsigned i = 0; i < p.stepCount; ++i)
    {
        const auto& s = p.steps[i];
        unsigned op = unsigned(s.op), b = unsigned(s.block);
        unsigned channel = op == 115 ? unsigned(p.parts[unsigned(s.c)].channel) : 0;
        // Scalar calls can drop entire branches at compile time. For the
        // shared surface entry, guard only work exclusive to optional parts.
        constexpr unsigned optional = (1u << mnode::Height) | (1u << mnode::Sculpt) | (1u << mnode::Mask);
        code << "L" << i << ": if constexpr (wanted & " << users(i) << "u) ";
        if (!(users(i) & ~optional)) code << "if (wanted != ~0u || (requested & " << users(i) << "u)) ";
        // A disabled blend is common in materials with several selectable
        // styles. Make the forward edge unconditional so dead nodes vanish.
        if (op == 100 && size_t(b)+1 < numberCount() && p.numbers[b+1] <= 0)
        {
            code << "{ gV[" << unsigned(s.dst) << "]=rd(" << unsigned(s.a) << "); goto L"
                 << unsigned(s.jump) << "; }\n";
            continue;
        }
        const int j = group[i];
        if (rootStable && j >= 0 && groups[j].count > 1)
        {
            const int kind = op == 61 ? int(p.numbers[b]+.5f) : 0;
            const int mode = int(p.numbers[b+(op == 61 ? 4 : 5)]+.5f);
            code << "{ if(!ready" << j << "){ memo" << j << "=siblings<" << op << "," << kind << ","
                 << unsigned(p.numbers[b+28]) << ">(gP[0],gN[0],gNodeData+" << groups[j].block
                 << "); ready" << j << "=true; } float v=memo" << j << ".v[" << mode << "]; gV["
                 << unsigned(s.dst) << "]={v,v,v}; }\n";
            continue;
        }
        code << "{ constexpr unsigned op=" << op << ",dst=" << unsigned(s.dst)
             << ",b=" << b << ",ctx=" << unsigned(s.context) << ",ia=" << unsigned(s.a)
             << ",ib=" << unsigned(s.b) << ",ic=" << unsigned(s.c) << ",jump=" << unsigned(s.jump)
             << ",channel=" << channel << ";\n";
        if (op < 100 || op == 118)
        {
            if (size_t(b) + mnode::blockSize > numberCount()) return {};
            code << "constexpr unsigned lay=" << (op == 3 ? 0u : unsigned(p.numbers[b+28]))
                 << "; const float* params=gNodeData+b;\n";
        }
        else code << "constexpr unsigned lay=0; const float* params=gNodeData;\n";
        code << "constexpr int noise=" << (op == 0 ? int(p.numbers[b+8]) : 0)
             << ",fractal=" << (op == 0 ? int(p.numbers[b+9]) : 0) << ";\n";
        const bool branch = op == 100 || op == 109 || op == 110 || op == 113;
        code << "#define SKIP goto L" << (branch ? unsigned(s.jump) : i+1) << "\n@step@\n#undef SKIP\n";
    }
    code << "L" << p.stepCount << ": ;\n";
    for (unsigned k : {mnode::Height, mnode::Opacity, mnode::Sculpt})
        if (parts() & (1u << k)) code << "// part " << k << "\n";
    return code.str();
}

std::string mnodeSource(const std::string& instructions)
{
    const bool filter = instructions.starts_with("// filtered");
    static const Evaluator sharp(false);
    static const auto filtered = []() -> const Evaluator& {
        static const Evaluator code(true);
        return code;
    };
    const auto& evaluator = filter ? filtered() : sharp;
    const std::string args = "(c->program->vm,c->point,c->requested,c->footprint)";
    std::string src = evaluator.prefix;
    size_t start = 0;
    for (;;)
    {
        auto next = instructions.find("@step@", start);
        src.append(instructions, start, next - start);
        if (next == std::string::npos) break;
        src += evaluator.step;
        start = next + 6;
    }
    src += "return out; } }\nextern \"C\" __device__ void __direct_callable__special(bv::MNodeCall* c) {\n";
    for (unsigned k : {mnode::Height, mnode::Opacity, mnode::Sculpt})
        if (instructions.find("// part " + std::to_string(k) + "\n") != std::string::npos)
        {
            auto mask = std::to_string(1u << k);
            src += "if(c->requested==" + mask + ") c->result=mnode::evaluate<" + mask + ">" + args + "; else ";
        }
    return src + "c->result=mnode::evaluate<~0u>" + args + "; }\n";
}

std::string compileMNode(const std::string& instructions)
{
    // From the "nvrtc" folder next to this program / plug-in first (Maya doesn't look next to a plug-in), then the
    // usual places. Loaded once; the delay-loaded calls then find it by name.
    static HMODULE compiler = [] {
        HMODULE self = nullptr;
        wchar_t path[MAX_PATH] = {};
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&compileMNode), &self);
        GetModuleFileNameW(self, path, MAX_PATH);
        std::wstring own = path;
        own = own.substr(0, own.find_last_of(L"\\/") + 1) + L"nvrtc\\nvrtc64_130_0.dll";
        HMODULE h = LoadLibraryExW(own.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        return h ? h : LoadLibraryW(L"nvrtc64_130_0.dll");
    }();
    if (!compiler) throw std::runtime_error("CUDA 13.0 NVRTC unavailable");
    auto src = mnodeSource(instructions);
    nvrtcProgram program = nullptr;
    auto check = [](nvrtcResult r) {
        if (r != NVRTC_SUCCESS) throw std::runtime_error(nvrtcGetErrorString(r));
    };
    check(nvrtcCreateProgram(&program, src.c_str(), "material.cu", 0, nullptr, nullptr));
    struct Cleanup { nvrtcProgram& p; ~Cleanup() { nvrtcDestroyProgram(&p); } } cleanup{program};
    const char* options[] = {"--std=c++20", "--gpu-architecture=compute_75", "--fmad=false", "-rdc=true", "-w"};
    auto result = nvrtcCompileProgram(program, int(std::size(options)), options);
    size_t size;
    if (result != NVRTC_SUCCESS)
    {
        check(nvrtcGetProgramLogSize(program, &size));
        std::string log(size, 0);
        check(nvrtcGetProgramLog(program, log.data()));
        throw std::runtime_error(log);
    }
    check(nvrtcGetPTXSize(program, &size));
    std::string ptx(size, 0);
    check(nvrtcGetPTX(program, ptx.data()));
    return ptx;
}
}
