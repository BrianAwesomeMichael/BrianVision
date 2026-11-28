// XGen hair: see XGenReader.h. The calls follow Maya's XGen devkit examples (xgenSplineArnoldExtension,
// xgenArnoldProcedural, xgenMtoaExtension in plug-ins/xgen/devkit); no code is copied from them.
#include "XGenReader.h"

#include <maya/MAnimControl.h>
#include <maya/MDistance.h>
#include <maya/MFnDagNode.h>
#include <maya/MFnDependencyNode.h>
#include <maya/MFnPluginData.h>
#include <maya/MGlobal.h>
#include <maya/MPlug.h>
#include <maya/MPxData.h>
#include <maya/MTime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <mutex>
#include <sstream>

#ifdef BV_HAS_XGEN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <xgen/src/xgrenderer/XgRenderAPI.h>
#include <xgen/src/xgsculptcore/api/XgSplineAPI.h>
#endif

namespace bvmaya
{
namespace
{

struct P3
{
    double x, y, z;
};
P3 operator+(P3 a, P3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
P3 operator-(P3 a, P3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
P3 operator*(P3 a, double k) { return {a.x * k, a.y * k, a.z * k}; }

// One strand from B-spline control points WITH a phantom point at each end (n + 2 points, n widths =
// diameters): the curve's points at the n knots, (P[j] + 4 P[j+1] + P[j+2]) / 6, so the first is the root.
void addStrand(bv::CurveSet& set, const std::vector<P3>& cp, const float* widths, float constantWidth,
               const MMatrix* toWorld, double widthScale)
{
    const size_t n = cp.size() >= 2 ? cp.size() - 2 : 0;
    if (n < 2)
        return;
    set.strandStarts.push_back(uint32_t(set.points.size()));
    for (size_t j = 0; j < n; ++j)
    {
        P3 p = (cp[j] + cp[j + 1] * 4.0 + cp[j + 2]) * (1.0 / 6.0);
        if (toWorld)
        {
            const MMatrix& m = *toWorld; // (Maya: row vectors)
            p = {p.x * m(0, 0) + p.y * m(1, 0) + p.z * m(2, 0) + m(3, 0), p.x * m(0, 1) + p.y * m(1, 1) + p.z * m(2, 1) + m(3, 1),
                 p.x * m(0, 2) + p.y * m(1, 2) + p.z * m(2, 2) + m(3, 2)};
        }
        const double w = widths ? widths[j] : constantWidth;
        set.points.push_back({float(p.x), float(p.y), float(p.z), float(std::max(w * 0.5 * widthScale, 1e-6))});
    }
}

double uniformScale(const MMatrix& m)
{
    const double det = m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1)) - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0)) +
                       m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));
    return std::cbrt(std::fabs(det));
}

double currentFrame() { return MAnimControl::currentTime().asUnits(MTime::uiUnit()); }

#ifdef BV_HAS_XGEN

std::string shortPath(const std::string& path)
{
    const int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring w(size_t(std::max(wn, 1)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), wn);
    wchar_t buf[1024];
    const DWORD len = GetShortPathNameW(w.c_str(), buf, 1024);
    if (len == 0 || len >= 1024)
        return path;
    const int n = WideCharToMultiByte(CP_UTF8, 0, buf, -1, nullptr, 0, nullptr, nullptr);
    std::string out(size_t(std::max(n, 1)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, buf, -1, out.data(), n, nullptr, nullptr);
    out.resize(out.size() - 1);
    std::replace(out.begin(), out.end(), '\\', '/');
    return out;
}

std::string tempFolder()
{
    wchar_t buf[MAX_PATH];
    const DWORD len = GetTempPathW(MAX_PATH, buf);
    std::wstring w = len ? std::wstring(buf, len) : L"C:/Temp/";
    w += L"BrianVision\\xgen\\" + std::to_wstring(GetCurrentProcessId());
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string out(size_t(std::max(n, 1)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, out.data(), n, nullptr, nullptr);
    out.resize(out.size() - 1);
    std::replace(out.begin(), out.end(), '\\', '/');
    return out;
}

std::string pyQuote(const std::string& s)
{
    std::string out = "'";
    for (char c : s)
    {
        if (c == '\\' || c == '\'')
            out += '\\';
        out += c;
    }
    return out + "'";
}

using namespace XGenRenderAPI;

// What XGen's render API asks a renderer while it grows a patch. Strands come back through flush().
class Callbacks : public ProceduralCallbacks
{
public:
    Callbacks(bv::CurveSet& set, const XgenCamera& cam) : set_(set)
    {
        char buf[1024];
        if (cam.valid)
        {
            std::snprintf(buf, sizeof(buf), "%s,%f,%f,%f", cam.orthographic ? "true" : "false", cam.position[0],
                          cam.position[1], cam.position[2]);
            renderCam_ = buf;
            std::snprintf(buf, sizeof(buf), "%f", cam.fovDegrees);
            fov_ = buf;
            std::string x;
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                {
                    std::snprintf(buf, sizeof(buf), "%s%.9g", x.empty() ? "" : ",", cam.worldInverse(r, c));
                    x += buf;
                }
            xform_ = x;
            std::snprintf(buf, sizeof(buf), "%f", cam.aspect);
            ratio_ = buf;
        }
    }

    void flush(const char*, PrimitiveCache* pc) override
    {
        if (!pc->get(PrimitiveCache::PrimIsSpline))
        {
            const char* type = pc->get(PrimitiveCache::PrimitiveType);
            std::lock_guard<std::mutex> lock(mutex_);
            skipped_ = type ? type : "?";
            return;
        }
        const unsigned curves = pc->getSize2(PrimitiveCache::NumVertices, 0);
        const int* counts = pc->get(PrimitiveCache::NumVertices, 0);
        const vec3* points = pc->get(PrimitiveCache::Points, 0);
        const unsigned pointCount = pc->getSize2(PrimitiveCache::Points, 0);
        const unsigned widthCount = pc->getSize(PrimitiveCache::Widths);
        const float* widths = widthCount ? pc->get(PrimitiveCache::Widths) : nullptr;
        const float constant = pc->get(PrimitiveCache::ConstantWidth);
        std::lock_guard<std::mutex> lock(mutex_);
        unsigned p = 0, w = 0;
        std::vector<P3> cp;
        for (unsigned c = 0; c < curves; ++c)
        {
            const unsigned n = unsigned(std::max(counts[c], 0));
            if (p + n > pointCount)
                break;
            cp.resize(n);
            for (unsigned k = 0; k < n; ++k)
                cp[k] = {points[p + k].x, points[p + k].y, points[p + k].z};
            const unsigned varying = n >= 2 ? n - 2 : 0;
            const float* wp = widths && w + varying <= widthCount ? widths + w : nullptr;
            const size_t before = set_.strandStarts.size();
            addStrand(set_, cp, wp, constant, nullptr, 1.0);
            strands_ += set_.strandStarts.size() - before;
            p += n;
            w += varying;
        }
    }

    void log(const char* text) override
    {
        if (!text)
            return;
        const std::string s = text;
        if (s.find("rror") != std::string::npos)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (errors_.size() < 5)
                errors_.push_back(s);
        }
    }

    bool get(EBoolAttribute) const override { return false; }
    float get(EFloatAttribute) const override { return 0.0f; }
    const char* get(EStringAttribute a) const override
    {
        switch (a)
        {
        case CacheDir: return "xgenCache/";
        case RenderCam: return renderCam_.c_str();
        case RenderCamFOV: return fov_.c_str();
        case RenderCamXform: return xform_.c_str();
        case RenderCamRatio: return ratio_.c_str();
        default: return "";
        }
    }
    const float* get(EFloatArrayAttribute a) const override { return a == Shutter ? &shutter_ : nullptr; }
    unsigned int getSize(EFloatArrayAttribute a) const override { return a == Shutter ? 1u : 0u; }
    const char* getOverride(const char*) const override { return ""; }
    void getTransform(float, mat44& m) const override
    {
        m = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    }
    bool getArchiveBoundingBox(const char*, bbox&) const override { return false; }

    size_t strands() const { return strands_; }
    const std::string& skipped() const { return skipped_; }
    const std::vector<std::string>& errors() const { return errors_; }

private:
    bv::CurveSet& set_;
    std::mutex mutex_;
    size_t strands_ = 0;
    std::string skipped_;
    std::vector<std::string> errors_;
    std::string renderCam_, fov_, xform_, ratio_;
    float shutter_ = 0.0f;
};

// Palettes already written for this scene read (name -> "xgen;abc" or "error: ...").
std::map<std::string, std::string> g_exported;
double g_exportedFrame = -1e30;

#endif // BV_HAS_XGEN

} // namespace

void xgenFinishRead()
{
#ifdef BV_HAS_XGEN
    for (const auto& [palette, files] : g_exported)
    {
        if (files.rfind("error", 0) == 0)
            continue;
        for (size_t a = 0; a <= files.size();)
        {
            const size_t b = std::min(files.find(';', a), files.size());
            if (b > a)
            {
                std::error_code ec;
                const std::string one = files.substr(a, b - a);
                std::filesystem::remove(std::filesystem::path(std::u8string(one.begin(), one.end())), ec);
            }
            a = b + 1;
        }
    }
    g_exported.clear();
    g_exportedFrame = -1e30;
#endif
}

bool xgenAvailable()
{
#ifdef BV_HAS_XGEN
    return GetModuleHandleW(L"AdskXGen.dll") != nullptr;
#else
    return false;
#endif
}

XgenResult readInteractiveGroom(const MDagPath& shape, bv::CurveSet& set)
{
    XgenResult r;
#ifndef BV_HAS_XGEN
    r.warnings.push_back("this BrianVision was built without the XGen SDK");
    (void)shape;
    (void)set;
#else
    if (!xgenAvailable())
    {
        r.warnings.push_back("Maya's XGen plugin isn't loaded");
        return r;
    }
    MFnDagNode fn(shape);
    // Render-time settings (density multiplier, render overrides) applied as XGen's own renderers do.
    MGlobal::executeCommand(MString("xgmSplineApplyRenderOverride ") + shape.fullPathName());
    MStatus st;
    const MPlug plug = fn.findPlug("outRenderData", true, &st);
    if (!st)
    {
        r.warnings.push_back("no outRenderData");
        return r;
    }
    MObject data = plug.asMObject();
    MFnPluginData pd(data, &st);
    MPxData* px = st ? pd.data() : nullptr;
    if (!px)
    {
        r.warnings.push_back("its spline data is empty");
        return r;
    }
    std::ostringstream out;
    px->writeBinary(out);
    const std::string blob = out.str();
    std::istringstream in(blob);
    XGenSplineAPI::XgFnSpline splines;
    splines.setFps(float(MTime(1.0, MTime::kSeconds).asUnits(MTime::uiUnit())));
    if (!splines.load(in, blob.size(), float(currentFrame())))
    {
        r.warnings.push_back("XGen couldn't read its spline data");
        return r;
    }
    splines.executeScript();
    const MMatrix toWorld = shape.inclusiveMatrix();
    const double scale = uniformScale(toWorld);
    std::vector<P3> cp;
    for (XGenSplineAPI::XgItSpline it = splines.iterator(); !it.isDone(); it.next())
    {
        const unsigned stride = it.primitiveInfoStride();
        const unsigned count = it.primitiveCount();
        const unsigned* info = it.primitiveInfos();
        const SgVec3f* pos = it.positions(0);
        const float* width = it.width();
        if (!info || !pos)
            continue;
        for (unsigned p = 0; p < count; ++p)
        {
            const unsigned offset = info[p * stride], length = info[p * stride + 1];
            if (length < 2)
                continue;
            cp.resize(length + 2);
            for (unsigned k = 0; k < length; ++k)
                cp[k + 1] = {pos[offset + k][0], pos[offset + k][1], pos[offset + k][2]};
            cp[0] = cp[1] * 2.0 - cp[2];
            cp[length + 1] = cp[length] * 2.0 - cp[length - 1];
            addStrand(set, cp, width ? width + offset : nullptr, 0.01f, &toWorld, scale);
            ++r.strands;
        }
    }
    r.ok = true;
#endif
    return r;
}

XgenResult readClassicXgen(const MDagPath& shape, const XgenCamera& camera, bv::CurveSet& set)
{
    XgenResult r;
#ifndef BV_HAS_XGEN
    r.warnings.push_back("this BrianVision was built without the XGen SDK");
    (void)shape;
    (void)camera;
    (void)set;
#else
    if (!xgenAvailable())
    {
        r.warnings.push_back("Maya's XGen plugin isn't loaded");
        return r;
    }
    // The description's transform sits under the palette (XGen's layout).
    MDagPath descPath = shape;
    descPath.pop();
    MDagPath palPath = descPath;
    palPath.pop();
    if (palPath.length() == 0)
    {
        r.warnings.push_back("it isn't under an XGen collection (palette)");
        return r;
    }
    const std::string desc = MFnDependencyNode(descPath.node()).name().asChar();
    const std::string palette = MFnDependencyNode(palPath.node()).name().asChar();
    const double frame = currentFrame();

    MGlobal::executePythonCommand("import brianvision.xgen_export");
    if (frame != g_exportedFrame)
    {
        g_exported.clear();
        g_exportedFrame = frame;
    }
    auto found = g_exported.find(palette);
    if (found == g_exported.end())
    {
        char f[64];
        std::snprintf(f, sizeof(f), "%.6g", frame);
        const MString res = MGlobal::executePythonCommandStringResult(
            MString("brianvision.xgen_export.export(") + pyQuote(palette).c_str() + ", " + pyQuote(tempFolder()).c_str() + ", " + f + ")");
        found = g_exported.emplace(palette, std::string(res.asChar())).first;
    }
    const std::string files = found->second;
    const size_t semi = files.find(';');
    if (files.rfind("error", 0) == 0 || semi == std::string::npos)
    {
        r.warnings.push_back(files.empty() ? "its files for XGen couldn't be written" : files);
        return r;
    }
    // XGen splits its arguments at spaces: the folder goes in its short (8.3) form, the file name as it is
    // (XGen goes by the ".abc" ending; a short name would end ".ABC" and be read as its old .caf format).
    auto argPath = [](const std::string& p) {
        const size_t slash = p.find_last_of("/\\");
        return slash == std::string::npos ? p : shortPath(p.substr(0, slash)) + "/" + p.substr(slash + 1);
    };
    const std::string xgenFile = argPath(files.substr(0, semi)), abcFile = argPath(files.substr(semi + 1));
    const std::string patchList = MGlobal::executePythonCommandStringResult(
                                      MString("brianvision.xgen_export.patches(") + pyQuote(desc).c_str() + ")")
                                      .asChar();
    std::vector<std::string> patches;
    for (size_t a = 0; a <= patchList.size();)
    {
        const size_t b = std::min(patchList.find(';', a), patchList.size());
        if (b > a)
            patches.push_back(patchList.substr(a, b - a));
        a = b + 1;
    }
    if (patches.empty())
    {
        r.warnings.push_back("it isn't bound to any geometry");
        return r;
    }
    // Maya's working unit -> cm (XGen's "world" scale), as the devkit's Arnold extension does.
    const double unit = MDistance(1.0, MDistance::uiUnit()).asCentimeters();
    char unitText[64];
    std::snprintf(unitText, sizeof(unitText), "%.9g", unit);
    const std::string u = unitText;
    const std::string world = " -world " + u + ";0;0;0;0;" + u + ";0;0;0;0;" + u + ";0;0;0;0;1";
    char frameText[64];
    std::snprintf(frameText, sizeof(frameText), "%.6g", frame);

    char fpsText[64];
    std::snprintf(fpsText, sizeof(fpsText), "%.6g", MTime(1.0, MTime::kSeconds).asUnits(MTime::uiUnit()));
    const char* extraEnv = std::getenv("BV_XGEN_EXTRA"); // (test aid: more arguments for XGen)
    const bool noGeom = std::getenv("BV_XGEN_NOGEOM") != nullptr;
    const char* dbg = std::getenv("BV_XGEN_DEBUG");

    Callbacks cb(set, camera);
    for (std::string patch : patches)
    {
        // descriptionPatches() names the patch node "<geometry>_<description>"; XGen wants the first part.
        const std::string suffix = "_" + desc;
        if (patch.size() > suffix.size() && patch.compare(patch.size() - suffix.size(), suffix.size(), suffix) == 0)
            patch.resize(patch.size() - suffix.size());
        std::string args = std::string(dbg ? "-debug 1 -warning 1 -stats 1" : "-debug 0 -warning 0 -stats 0") + " -frame " +
                           frameText + " -fps " + fpsText + " -shutter 0.0 -file " + xgenFile + " -palette " + palette +
                           (noGeom ? std::string() : " -geom " + abcFile) + " -patch " + patch + " -description " + desc + world;
        if (extraEnv)
            args += std::string(" ") + extraEnv;
        if (dbg)
            MGlobal::displayInfo(MString("BrianVision: XGen args: ") + args.c_str());
        PatchRenderer* pr = PatchRenderer::init(&cb, args.c_str());
        if (!pr)
        {
            r.warnings.push_back("XGen couldn't start growing patch '" + patch + "'");
            continue;
        }
        bbox box;
        unsigned int face = unsigned(-1);
        while (pr->nextFace(box, face))
        {
            if (box.xmin > box.xmax)
                continue; // (culled by the camera)
            FaceRenderer* fr = FaceRenderer::init(pr, face);
            if (fr)
            {
                fr->render();
                delete fr;
            }
        }
        delete pr;
    }
    PatchRenderer::deleteTempRenderPalettes();
    r.strands = cb.strands();
    if (!cb.skipped().empty())
        r.warnings.push_back("its " + cb.skipped() + "s aren't drawn (only spline hair is)");
    for (const std::string& e : cb.errors())
        r.warnings.push_back("XGen: " + e);
    r.ok = true;
#endif
    return r;
}

} // namespace bvmaya
