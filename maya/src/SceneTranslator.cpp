#include "FurNode.h"
#include "ClipGeometry.h"
#include <bv/distance_tree.h>
#include "SceneTranslator.h"
#include "VolumeNodes.h"
#include "XGenReader.h"

#include "bv/renderer.h"

#include <maya/MFnArrayAttrsData.h>
#include <maya/MTransformationMatrix.h>
#include <maya/MEulerRotation.h>
#include <maya/MAnimControl.h>
#include <maya/MColorArray.h>
#include <maya/MDGContext.h>
#include <maya/MDGContextGuard.h>
#include <maya/MDagPathArray.h>
#include <maya/MDistance.h>
#include <maya/MBoundingBox.h>
#include <maya/MFnMatrixData.h>
#include <maya/MFnSet.h>
#include <maya/MMeshSmoothOptions.h>
#include <maya/MSelectionList.h>
#include <maya/MFnMeshData.h>
#include <maya/MFloatArray.h>
#include <maya/MFloatPointArray.h>
#include <maya/MPointArray.h>
#include <chrono>
#include <cstdio>
#include <maya/MFloatVectorArray.h>
#include <maya/MFnAttribute.h>
#include <maya/MFnDoubleArrayData.h>
#include <maya/MFnTypedAttribute.h>
#include <maya/MFnVectorArrayData.h>
#include <maya/MGlobal.h>

#include "bv/postfx.h"
#include <maya/MFnCamera.h>
#include <maya/MFnDagNode.h>
#include <maya/MFnDependencyNode.h>
#include <maya/MFnMesh.h>
#include <maya/MFnRenderLayer.h>
#include <maya/MIntArray.h>
#include <maya/MItDag.h>
#include <maya/MDoubleArray.h>
#include <maya/MFnInstancer.h>
#include <maya/MFnParticleSystem.h>
#include <maya/MFnNurbsCurve.h>
#include <maya/MFnPfxGeometry.h>
#include <functional>
#include <maya/MFnFluid.h>
#include <memory>
#include <filesystem>
#include <sstream>
#include <maya/MFileObject.h>
#include <maya/MFileObject.h>
#include <maya/MRampAttribute.h>
#include <maya/MRenderLine.h>
#include <maya/MRenderLineArray.h>
#include <maya/MMatrixArray.h>
#include <maya/MVectorArray.h>
#include <maya/MUintArray.h>
#include <maya/MItDependencyNodes.h>
#include <maya/MMatrix.h>
#include <maya/MObjectArray.h>
#include <maya/MObjectHandle.h>
#include <maya/MPlug.h>
#include <maya/MPlugArray.h>
#include <maya/MPoint.h>
#include <maya/MVector.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <array>
#include <cctype>
#include <map>
#include <set>
#include <unordered_map>

using namespace bv;

namespace
{

// Maya point/spot/area light intensity means "what a surface 1 m away receives".
// The renderer's normalized lights are per cm: 1 m = 100 cm, so multiply by 100^2.
constexpr float kMayaLightScale = 10000.0f;

// Attribute name meaning "the mesh's current colour set" (a vertex-colour node with no set named).
const char* const kCurrentColorSet = "$currentColorSet";

MPlug plugNamed(const MFnDependencyNode& fn, const char* name)
{
    MStatus s;
    MPlug p = fn.findPlug(name, true, &s);
    return s ? p : MPlug();
}

// First of several attribute names the node has (our names, Redshift's, standardSurface's...).
MPlug firstPlug(const MFnDependencyNode& fn, std::initializer_list<const char*> names)
{
    for (const char* n : names)
    {
        MPlug p = plugNamed(fn, n);
        if (!p.isNull())
            return p;
    }
    return MPlug();
}

float plugFloat(const MPlug& p, float fallback)
{
    return p.isNull() ? fallback : p.asFloat();
}

Vec3 plugColor(const MPlug& p, Vec3 fallback)
{
    if (p.isNull() || !p.isCompound() || p.numChildren() < 3)
        return fallback;
    return {p.child(0).asFloat(), p.child(1).asFloat(), p.child(2).asFloat()};
}

// --- meshes kept between scene reads --------------------------------------------------------
// Reading a mesh from Maya (smoothing it above all) is most of the scene build: 7.5 of 8.5 s per
// frame on the first big artist scene. A mesh that hasn't changed since the last read (same points,
// faces, UVs, normals, smoothing level and settings, materials) is copied from here instead.
// One entry per mesh node; entries not used by the latest full read are dropped.
namespace
{
// BV_TIMING: where reading meshes from Maya spends its time (0 smoothing by Maya, 1 reading its arrays, 2 welding
// corners into our vertices), summed over a scene read.
double g_meshSeconds[3] = {0, 0, 0};
struct MeshTimer
{
    double& sum;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    explicit MeshTimer(double& s) : sum(s) {}
    ~MeshTimer() { sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); }
};

struct KeptMesh
{
    uint64_t key = 0;
    uint64_t stamp = 0;
    bool hasUvs = false;
    std::vector<std::pair<int, bv::Mesh>> buckets; // shading-group slot (-1: default material), geometry
    // For a mesh that only changes shape (deformers): the layout it was read with (faces, corners, uvs, materials),
    // and for every vertex of each bucket the Maya point and normal it came from. A read that finds the same layout
    // keeps the triangles and uvs and only fetches the new points and normals (no welding of corners again).
    // (How Maya cuts each face into triangles is NOT part of the layout: it changes as the shape moves. So the
    // triangles are listed again on every read, through cornerVertex: face corner -> vertex of its bucket.)
    uint64_t topoKey = 0;
    std::vector<std::vector<std::pair<int32_t, int32_t>>> sources;
    std::vector<uint32_t> cornerVertex;
};
std::unordered_map<unsigned long, KeptMesh> g_keptMeshes;
uint64_t g_keptStamp = 0;

uint64_t hashBytes(uint64_t h, const void* data, size_t size)
{
    const unsigned char* bytes = static_cast<const unsigned char*>(data);
    size_t i = 0;
    for (; i + 8 <= size; i += 8)
    {
        uint64_t v;
        std::memcpy(&v, bytes + i, 8);
        h = (h ^ v) * 1099511628211ull;
    }
    for (; i < size; ++i)
        h = (h ^ bytes[i]) * 1099511628211ull;
    return h;
}
uint64_t hashInts(uint64_t h, const MIntArray& a)
{
    const unsigned n = a.length();
    h = (h ^ n) * 1099511628211ull;
    for (unsigned i = 0; i < n; ++i)
        h = (h ^ uint64_t(uint32_t(a[i]))) * 1099511628211ull;
    return h;
}
uint64_t hashFloats(uint64_t h, const MFloatArray& a)
{
    const unsigned n = a.length();
    h = (h ^ n) * 1099511628211ull;
    for (unsigned i = 0; i < n; ++i)
    {
        uint32_t bits;
        const float v = a[i];
        std::memcpy(&bits, &v, 4);
        h = (h ^ bits) * 1099511628211ull;
    }
    return h;
}

// --- OpenVDB grids kept between scene reads ----------------------------------------------------
// Key: file + "\n" + grid name; reused while the file's date and size are unchanged (IPR updates, the same
// frame again). Grids no read used in the last two reads are let go. The renderer keeps the GPU copy as long
// as the same grid object comes back.
struct KeptGrid
{
    int64_t date = 0;
    uint64_t size = 0;
    uint64_t stamp = 0;
    std::shared_ptr<const bv::VdbGrid> grid; // null: the file has no such grid
};
std::map<std::string, KeptGrid> g_keptGrids;
uint64_t g_gridStamp = 0;

// A dense grid (nx x ny x nz, value(i, j, k)) as a VdbGrid: leaves of 8^3 wherever anything isn't 0.
std::shared_ptr<const bv::VdbGrid> denseGrid(const std::string& name, int nx, int ny, int nz,
                                             const std::function<float(int, int, int)>& value, const std::array<double, 12>& indexToWorld)
{
    auto g = std::make_shared<bv::VdbGrid>();
    g->name = name;
    g->gridClass = "fog volume";
    g->indexToWorld = indexToWorld;
    int lo[3] = {INT32_MAX, INT32_MAX, INT32_MAX}, hi[3] = {INT32_MIN, INT32_MIN, INT32_MIN};
    std::vector<float> leaf(512);
    for (int bx = 0; bx < nx; bx += 8)
        for (int by = 0; by < ny; by += 8)
            for (int bz = 0; bz < nz; bz += 8)
            {
                bool any = false;
                for (int x = 0; x < 8; ++x)
                    for (int y = 0; y < 8; ++y)
                        for (int z = 0; z < 8; ++z)
                        {
                            const int i = bx + x, j = by + y, k = bz + z;
                            const float v = (i < nx && j < ny && k < nz) ? value(i, j, k) : 0.0f;
                            leaf[size_t((x << 6) | (y << 3) | z)] = v;
                            any = any || v != 0.0f;
                        }
                if (!any)
                    continue;
                g->leafOrigins.push_back({bx, by, bz});
                g->leafValues.insert(g->leafValues.end(), leaf.begin(), leaf.end());
                const int o[3] = {bx, by, bz};
                for (int a = 0; a < 3; ++a)
                {
                    lo[a] = std::min(lo[a], o[a]);
                    hi[a] = std::max(hi[a], o[a] + 8);
                }
            }
    if (g->leafOrigins.empty())
        return nullptr;
    for (int a = 0; a < 3; ++a)
    {
        g->indexMin[a] = lo[a];
        g->indexMax[a] = hi[a];
    }
    return g;
}

// A Maya fluid's grids (evaluated now): density, temperature, fuel (when their method is a grid) and velocity.x/y/z
// (face-centred in Maya: averaged to the voxel centres). Index space: voxel (i, j, k) centred at
// -dimensions / 2 + (i + 0.5) x dimensions / resolution in the fluid's own space.
std::map<std::string, std::shared_ptr<const bv::VdbGrid>> mayaFluidGrids(const MDagPath& path)
{
    std::map<std::string, std::shared_ptr<const bv::VdbGrid>> out;
    MStatus st;
    MFnFluid fl(path, &st);
    if (!st)
        return out;
    {
        // (Reading the output makes Maya bring the fluid to the current frame.)
        MPlug p = fl.findPlug("outGrid", true, &st);
        if (st)
            p.asMObject();
    }
    unsigned nx = 0, ny = 0, nz = 0;
    double w = 0, h = 0, d = 0;
    fl.getResolution(nx, ny, nz);
    fl.getDimensions(w, h, d);
    if (!nx || !ny || !nz)
        return out;
    const double sx = w / nx, sy = h / ny, sz = d / nz;
    const std::array<double, 12> toLocal = {sx, 0, 0, -0.5 * w + 0.5 * sx, 0, sy, 0, -0.5 * h + 0.5 * sy, 0, 0, sz, -0.5 * d + 0.5 * sz};
    auto isGrid = [](MFnFluid::FluidMethod m) { return m == MFnFluid::kStaticGrid || m == MFnFluid::kDynamicGrid; };
    MFnFluid::FluidMethod method;
    MFnFluid::FluidGradient gradient;
    auto add = [&](const char* name, float* data) {
        if (!data)
            return;
        auto g = denseGrid(name, int(nx), int(ny), int(nz), [&](int i, int j, int k) { return data[fl.index(i, j, k)]; }, toLocal);
        if (g)
            out[name] = g;
    };
    if (fl.getDensityMode(method, gradient) && isGrid(method))
        add("density", fl.density());
    if (out.empty())
        return out; // (no density: nothing to draw)
    if (fl.getTemperatureMode(method, gradient) && isGrid(method))
        add("temperature", fl.temperature());
    if (fl.getFuelMode(method, gradient) && isGrid(method))
        add("fuel", fl.fuel());
    if (fl.getVelocityMode(method, gradient) && isGrid(method))
    {
        float *vx = nullptr, *vy = nullptr, *vz = nullptr;
        if (fl.getVelocity(vx, vy, vz) && vx && vy && vz)
        {
            // Faces: x has (nx + 1) x ny x nz values, x fastest; likewise y and z.
            auto fx = [&](int i, int j, int k) { return 0.5f * (vx[i + (nx + 1) * (j + ny * k)] + vx[i + 1 + (nx + 1) * (j + ny * k)]); };
            auto fy = [&](int i, int j, int k) { return 0.5f * (vy[i + nx * (j + (ny + 1) * k)] + vy[i + nx * (j + 1 + (ny + 1) * k)]); };
            auto fz = [&](int i, int j, int k) { return 0.5f * (vz[i + nx * (j + ny * k)] + vz[i + nx * (j + ny * (k + 1))]); };
            std::shared_ptr<const bv::VdbGrid> c[3] = {denseGrid("velocity.x", int(nx), int(ny), int(nz), fx, toLocal),
                                                       denseGrid("velocity.y", int(nx), int(ny), int(nz), fy, toLocal),
                                                       denseGrid("velocity.z", int(nx), int(ny), int(nz), fz, toLocal)};
            for (int a = 0; a < 3; ++a)
            {
                // (an all-still component: an empty grid, still needed as the third of three)
                if (!c[a])
                {
                    auto e = std::make_shared<bv::VdbGrid>();
                    e->name = a == 0 ? "velocity.x" : a == 1 ? "velocity.y" : "velocity.z";
                    e->indexToWorld = toLocal;
                    c[a] = e;
                }
                out[c[a]->name] = c[a];
            }
        }
    }
    return out;
}

std::shared_ptr<const bv::VdbGrid> vdbGrid(const std::string& path, const std::string& name, std::string& error)
{
    std::error_code ec;
    const std::filesystem::path fp(std::u8string(path.begin(), path.end()));
    const auto size = std::filesystem::file_size(fp, ec);
    if (ec)
    {
        error = "can't find the file '" + path + "'";
        return nullptr;
    }
    const int64_t date = int64_t(std::filesystem::last_write_time(fp, ec).time_since_epoch().count());
    const std::string key = path + "\n" + name;
    auto it = g_keptGrids.find(key);
    if (it != g_keptGrids.end() && it->second.date == date && it->second.size == size)
    {
        it->second.stamp = g_gridStamp;
        return it->second.grid;
    }
    std::vector<bv::VdbGrid> grids;
    if (!bv::readVdb(path, {name}, grids, error))
        return nullptr;
    // (A vector grid comes back as its three components: keep each, so asking for the others doesn't read again.)
    std::shared_ptr<const bv::VdbGrid> found;
    for (bv::VdbGrid& g : grids)
    {
        KeptGrid k;
        k.date = date;
        k.size = size;
        k.stamp = g_gridStamp;
        k.grid = std::make_shared<const bv::VdbGrid>(std::move(g));
        if (k.grid->name == name)
            found = k.grid;
        g_keptGrids[path + "\n" + k.grid->name] = k;
    }
    if (!found)
    {
        KeptGrid none;
        none.date = date;
        none.size = size;
        none.stamp = g_gridStamp;
        g_keptGrids[key] = none;
    }
    return found;
}
} // namespace

Transform toTransform(const MMatrix& m)
{
    // Maya matrices act on row vectors (translation in the last row); ours are row-major 3x4
    // acting on column vectors, so transpose the top 3 columns.
    return {float(m[0][0]), float(m[1][0]), float(m[2][0]), float(m[3][0]),
            float(m[0][1]), float(m[1][1]), float(m[2][1]), float(m[3][1]),
            float(m[0][2]), float(m[1][2]), float(m[2][2]), float(m[3][2])};
}

// A projection's Placement Matrix (bvPlacement / place3dTexture worldInverseMatrix plugged in): world space ->
// the placement box's -1..1 space, as 12 floats in the node's table (OpSetUv / OpTriPlanar read it there and
// skip the node's own scale / offset / rotation). Nothing plugged in: the table stays empty.
void placementTable(const MFnDependencyNode& fn, bv::ShaderNode& n)
{
    MStatus s;
    const MPlug p = fn.findPlug("placementMatrix", true, &s);
    if (!s || !p.isDestination())
        return;
    MObject data = p.asMObject();
    MFnMatrixData md(data, &s);
    if (!s)
        return;
    const bv::Transform m = toTransform(md.matrix());
    n.table.assign(m.begin(), m.end());
}

// The node feeding a plug, or of any of its children (a colour connected per channel).
MPlug sourceOf(const MPlug& plug)
{
    if (plug.isNull())
        return MPlug();
    MPlug src = plug.source();
    if (!src.isNull())
        return src;
    if (plug.isCompound())
        for (unsigned i = 0; i < plug.numChildren(); ++i)
        {
            src = plug.child(i).source();
            if (!src.isNull())
                return src;
        }
    return MPlug();
}

using bvtree::DistanceTriangle;
using bvtree::packDistanceTree;

void distanceTargets(const MFnDependencyNode& node, bool native, int mode, std::vector<float>& table)
{
    const MPlug source = sourceOf(plugNamed(node, "traceset"));
    const bool useSet = native || mode == 3;
    std::vector<std::string> members;
    bool exclude = false;
    if (useSet)
    {
        if (source.isNull() || !source.node().hasFn(MFn::kSet))
            return;
        MFnSet set(source.node());
        MSelectionList selection;
        if (!set.getMembers(selection, true))
            return;
        const MPlug setMode = plugNamed(set, "mode");
        exclude = !native && !setMode.isNull() && setMode.asInt() == 0; // Exclusive RedshiftTraceSet
        for (unsigned j = 0; j < selection.length(); ++j)
        {
            MDagPath member;
            if (selection.getDagPath(j, member))
                members.emplace_back(member.fullPathName().asChar());
        }
    }

    MStatus layerStatus;
    MFnRenderLayer layer(MFnRenderLayer::currentLayer(), &layerStatus);
    const bool defaultLayer = !layerStatus || layer.name() == "defaultRenderLayer";
    std::set<std::string> seen;
    std::vector<DistanceTriangle> triangles;
    for (MItDag it(MItDag::kDepthFirst, MFn::kMesh); !it.isDone(); it.next())
    {
        MDagPathArray paths;
        if (!it.getAllPaths(paths))
            continue;
        for (unsigned j = 0; j < paths.length(); ++j)
        {
            const MDagPath& path = paths[j];
            const std::string fullName = path.fullPathName().asChar();
            if (!seen.insert(fullName).second)
                continue;
            MFnMesh mesh(path);
            if (mesh.isIntermediateObject())
                continue;
            if (useSet)
            {
                const bool member = std::any_of(members.begin(), members.end(), [&](const std::string& root) {
                    return fullName == root || (fullName.starts_with(root) && fullName[root.size()] == '|');
                });
                if (member == exclude)
                    continue;
            }
            if (!native && (!path.isVisible() || (!defaultLayer && !layer.inCurrentRenderLayer(path))))
                continue;
            MPointArray points;
            MIntArray counts, indices;
            if (!mesh.getPoints(points, MSpace::kWorld) || !mesh.getTriangles(counts, indices))
                continue;
            MDagPath transform = path;
            transform.pop();
            const uint32_t object = objectCryptoId(transform.partialPathName().asChar());
            for (unsigned k = 0; k + 2 < indices.length(); k += 3)
            {
                const MPoint& a = points[indices[k]];
                const MPoint& b = points[indices[k + 1]];
                const MPoint& c = points[indices[k + 2]];
                if (((b - a) ^ (c - a)).length() < 1e-12)
                    continue;
                triangles.push_back({{{{float(a.x), float(a.y), float(a.z)},
                                       {float(b.x), float(b.y), float(b.z)},
                                       {float(c.x), float(c.y), float(c.z)}}}, object});
            }
        }
    }
    if (!triangles.empty())
        packDistanceTree(triangles.begin(), triangles.end(), table, table.size());
}

// Linear Rec.709 -> ACEScg (as the GPU's rec709ToAcescg), for colours made here (light temperatures).
Vec3 rec709ToAcescg(Vec3 c)
{
    return {0.6130974f * c.x + 0.3395231f * c.y + 0.0473795f * c.z,
            0.0701937f * c.x + 0.9163539f * c.y + 0.0134524f * c.z,
            0.0206156f * c.x + 0.1095698f * c.y + 0.8698151f * c.z};
}

ColorSpace colorSpaceNamed(const std::string& cs)
{
    if (cs.find("ACEScg") != std::string::npos)
        return ColorSpace::ACEScg;
    if (cs == "sRGB" || cs.find("sRGB - Texture") != std::string::npos)
        return ColorSpace::SRGB;
    if (cs.find("Raw") != std::string::npos)
        return ColorSpace::Raw;
    if (cs.find("inear") != std::string::npos || cs.find("ACEScg") != std::string::npos)
        return ColorSpace::Linear;
    return ColorSpace::Auto;
}

// Colour of a black body at `kelvin`, scaled so 6500 K is white (Tanner Helland's fit).
Vec3 kelvinToRgb(float kelvin)
{
    auto raw = [](float k) {
        const float t = std::clamp(k, 1000.0f, 40000.0f) / 100.0f;
        float r, g, b;
        if (t <= 66.0f)
        {
            r = 255.0f;
            g = 99.4708025861f * std::log(t) - 161.1195681661f;
            b = t <= 19.0f ? 0.0f : 138.5177312231f * std::log(t - 10.0f) - 305.0447927307f;
        }
        else
        {
            r = 329.698727446f * std::pow(t - 60.0f, -0.1332047592f);
            g = 288.1221695283f * std::pow(t - 60.0f, -0.0755148492f);
            b = 255.0f;
        }
        auto lin = [](float v) {
            v = std::clamp(v / 255.0f, 0.0f, 1.0f);
            return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
        };
        return Vec3{lin(r), lin(g), lin(b)};
    };
    const Vec3 c = raw(kelvin), w = raw(6500.0f);
    return {c.x / std::max(w.x, 1e-4f), c.y / std::max(w.y, 1e-4f), c.z / std::max(w.z, 1e-4f)};
}

class Translator
{
public:
    explicit Translator(TranslatedScene& out) : out_(out) {}

    ClipGeometry clipGeometry;
    // Render-time Clip Geo: while finishClip reads a cutter as cut faces: which cutter, the receivers it caps,
    // the shading group to use (null: the cutter's own) and the Edge Radius.
    struct CutterPass
    {
        uint32_t index = 0, caps = 0;
        uint32_t others = 0; // the other cutters of those receivers: a cut face inside one of them isn't there
        MObject sg;
        float radius = 0.0f;
        bool open = false; // Cut Faces None: the cutter only takes away (no cut faces)
    };
    const CutterPass* cutterPass_ = nullptr;
    std::map<uint32_t, MObject> clipReceiverSg_;                 // receiver bit -> its (first) shading group
    std::map<uint32_t, uint32_t> clipReceiverCutBy_;             // receiver bit -> its cutters
    std::vector<std::vector<DistanceTriangle>> clipTriangles_; // per cutter: world triangles as rendered

    // --- colour management: Maya's OpenColorIO, asked through brianvision/ocio.py ---------------

    // Runs a function of brianvision.ocio that returns numbers; empty when it couldn't.
    static std::vector<double> ocioNumbers(const std::string& call)
    {
        MDoubleArray values;
        const MString cmd = ("__import__('brianvision.ocio', fromlist=['x'])." + call).c_str();
        std::vector<double> out;
        if (MGlobal::executePythonCommand(cmd, values) == MS::kSuccess)
            for (unsigned i = 0; i < values.length(); ++i)
                out.push_back(values[i]);
        return out;
    }

    // Linear Rec.709 -> the rendering space (from the scene's OCIO config; ACEScg by name without it).
    Vec3 toRenderingSpace(Vec3 c)
    {
        if (!askedRec709_)
        {
            askedRec709_ = true;
            const std::vector<double> m = ocioNumbers("rec709_matrix()");
            if (m.size() == 9)
            {
                hasRec709_ = true;
                for (int i = 0; i < 9; ++i)
                    rec709_[i] = float(m[i]);
            }
        }
        if (hasRec709_)
            return {rec709_[0] * c.x + rec709_[1] * c.y + rec709_[2] * c.z, rec709_[3] * c.x + rec709_[4] * c.y + rec709_[5] * c.z,
                    rec709_[6] * c.x + rec709_[7] * c.y + rec709_[8] * c.z};
        return out_.scene.renderInAcescg ? rec709ToAcescg(c) : c;
    }

    // A texture's colour space, by its name in Maya (file node Color Space, a light's tex0_colorSpace).
    // OpenColorIO says exactly what the space is; without it the name is read as before.
    void setColorSpace(TextureRef& ref, const std::string& cs)
    {
        ref.hasMatrix = false;
        if (cs.empty())
        {
            ref.colorSpace = ColorSpace::Auto;
            return;
        }
        auto it = inputSpaces_.find(cs);
        if (it == inputSpaces_.end())
        {
            std::string quoted;
            for (char ch : cs)
            {
                if (ch == 92 || ch == 39) // backslash, apostrophe
                    quoted += char(92);
                quoted += ch;
            }
            it = inputSpaces_.emplace(cs, ocioNumbers("input_transform('" + quoted + "')")).first;
        }
        const std::vector<double>& t = it->second;
        const int kind = t.size() >= 12 ? int(t[0]) : -1;
        if (kind == 0)
        {
            ref.colorSpace = ColorSpace::Raw;
            return;
        }
        if (kind >= 1 && kind <= 4)
        {
            ref.colorSpace = (kind == 2 || kind == 4) ? ColorSpace::SRGB : ColorSpace::Linear;
            ref.hasMatrix = true;
            for (int i = 0; i < 9; ++i)
                ref.matrix[i] = float(t[1 + i]);
            if (kind >= 3)
            {
                char text[64];
                std::snprintf(text, sizeof(text), "%.3f", t[10]);
                warn("Colour space '" + cs + "' has its own brightness curve; read with the nearest of sRGB / linear (off by up to " +
                     text + " on a 0..1 scale).");
            }
            return;
        }
        if (kind == 5)
            warn("Colour space '" + cs + "' can't be read exactly yet (it isn't a curve plus a matrix); guessed from its name.");
        ref.colorSpace = colorSpaceNamed(cs);
        if (cs.find("Raw") != std::string::npos)
            ref.colorSpace = ColorSpace::Raw;
    }

    // A colour temperature in the rendering space.
    Vec3 kelvin(float k)
    {
        return toRenderingSpace(kelvinToRgb(k));
    }

    void warn(const std::string& w)
    {
        for (const std::string& e : out_.warnings)
            if (e == w)
                return;
        out_.warnings.push_back(w);
    }

    // What's connected to a material input: a plain file texture (read directly, the fastest
    // way), or any other node network (as shader nodes). False if nothing usable is connected.
    // A file node's Out Alpha is the picture's brightness when Alpha Is Luminance is on, and also when the
    // image has no alpha channel. The second is Redshift's behaviour (Maya alone gives 1), measured 2026-11-30
    // with plain red / green / blue / grey RGB PNGs driving a Scatter Radius: the value is the Rec.709
    // luminance. Artists wire masks and roughness maps this way.
    static bool alphaIsBrightness(const MFnDependencyNode& file)
    {
        if (plugNamed(file, "alphaIsLuminance").asBool())
            return true;
        const MPlug has = plugNamed(file, "fileHasAlpha");
        return !has.isNull() && !has.asBool();
    }

    // A texture node's own output (its swatch): the node itself, not what feeds a plug.
    bool outputTexture(const MPlug& out, TextureRef& ref)
    {
        if (mnodeOutput(out, ref))
            return true;
        MFnDependencyNode file(out.node());
        if (file.typeName() == "file" && plainFile(file))
            return fileTexture(file, ref, out);
        const int node = graphNode(out);
        if (node < 0)
            return false;
        ref = TextureRef{};
        ref.node = node;
        ref.component = componentOf(out);
        return true;
    }

    bool texture(const MPlug& plug, TextureRef& ref)
    {
        // One bvMNode output wired into each of a colour's R, G, B (a single value into a colour input).
        if (plug.isCompound() && plug.numChildren() >= 3)
        {
            const MPlug first = sourceOf(plug.child(0));
            if (!first.isNull() && MFnDependencyNode(first.node()).typeName() == "bvMNode")
            {
                bool same = true;
                for (unsigned c = 1; c < 3; ++c)
                    same = same && sourceOf(plug.child(c)) == first;
                if (same)
                    return mnodeOutput(first, ref);
            }
        }
        if (const int split = perChannelNode(plug); split >= 0)
        {
            ref = TextureRef{};
            ref.node = split;
            return true;
        }
        const MPlug src = sourceOf(plug);
        if (src.isNull())
            return false;
        if (mnodeOutput(src, ref))
            return true;
        MFnDependencyNode file(src.node());
        if (file.typeName() == "bvMNode")
            return false; // (no usable file: already warned)
        if (file.typeName() == "file" && plainFile(file))
            return fileTexture(file, ref, src);
        const int node = graphNode(src);
        if (node < 0)
            return false;
        ref = TextureRef{};
        ref.node = node;
        ref.component = componentOf(src);
        return true;
    }

    // One output of a bvMNode (a Michelangelo .mnode network): that channel of the network, read on the GPU by the
    // network itself. Each node's file is listed once in Scene::mnodes. False for any other node.
    bool mnodeOutput(const MPlug& src, TextureRef& ref)
    {
        MFnDependencyNode fn(src.node());
        if (fn.typeName() != "bvMNode")
            return false;
        static const char* const outs[] = {"outColor", "outMetal", "outRoughness", "outAO", "outOpacity", "outEmission",
                                           "outHeight", "outSSS", "outSSSColor", "outMask", "outSculpt"};
        const MPlug out = src.isChild() ? src.parent() : src;
        const std::string leaf = out.partialName(false, false, false, false, false, true).asChar();
        int channel = -1;
        for (int k = 0; k < int(sizeof(outs) / sizeof(outs[0])); ++k)
            if (leaf == outs[k])
                channel = k;
        if (channel < 0)
            return false;
        const std::string key = std::to_string(MObjectHandle(src.node()).hashCode()) + "|" + fn.name().asChar();
        int index;
        if (const auto it = mnodeIndex_.find(key); it != mnodeIndex_.end())
            index = it->second;
        else
        {
            Scene::MNodeSource source;
            source.file = plugNamed(fn, "file").asString().asChar();
            if (!source.file.empty())
            {
                MFileObject fo; // (a path relative to the project)
                fo.setRawFullName(source.file.c_str());
                fo.setResolveMethod(MFileObject::kInputFile);
                if (fo.exists())
                    source.file = fo.resolvedFullName().asChar();
            }
            // Settings: "label=value" (colours r,g,b), one per line or separated by ';'.
            std::string text = plugNamed(fn, "settings").asString().asChar();
            std::replace(text.begin(), text.end(), ';', '\n');
            std::istringstream lines(text);
            for (std::string line; std::getline(lines, line);)
            {
                const size_t a = line.find_first_not_of(" \t\r"), b = line.find_last_not_of(" \t\r");
                if (a != std::string::npos)
                    source.settings.push_back(line.substr(a, b - a + 1));
            }
            index = -1;
            if (source.file.empty())
                warn("'" + std::string(fn.name().asChar()) + "' (bvMNode) has no .mnode file; its outputs are left out.");
            else if (!std::filesystem::exists(std::filesystem::u8path(source.file)))
                warn("PROBLEM: '" + std::string(fn.name().asChar()) + "' (bvMNode): file not found: '" + source.file + "'.");
            else
            {
                out_.scene.mnodes.push_back(std::move(source));
                index = int(out_.scene.mnodes.size() - 1);
            }
            mnodeIndex_[key] = index;
        }
        if (index < 0)
            return false;
        ref = TextureRef{};
        ref.mnode = index;
        ref.mnodeChannel = uint32_t(channel);
        return true;
    }

    // A file node with nothing a plain texture lookup can't do (colour gain, rotation...).
    bool plainFile(const MFnDependencyNode& file)
    {
        auto isValue = [&](const char* attr, float v) {
            const MPlug p = plugNamed(file, attr);
            if (p.isNull())
                return true;
            if (!sourceOf(p).isNull())
                return false;
            if (p.isCompound())
            {
                for (unsigned c = 0; c < p.numChildren(); ++c)
                    if (std::fabs(p.child(c).asFloat() - v) > 1e-6f)
                        return false;
                return true;
            }
            return std::fabs(p.asFloat() - v) <= 1e-6f;
        };
        if (!isValue("colorGain", 1.0f) || !isValue("colorOffset", 0.0f) || !isValue("alphaGain", 1.0f) ||
            !isValue("alphaOffset", 0.0f) || plugNamed(file, "invert").asBool())
            return false;
        const MPlug uvSrc = sourceOf(plugNamed(file, "uvCoord"));
        if (!uvSrc.isNull())
        {
            MFnDependencyNode place(uvSrc.node());
            if (place.typeName() != "place2dTexture" || std::fabs(plugNamed(place, "rotateUV").asDouble()) > 1e-6)
                return false;
        }
        return true;
    }

    // The image of a file node (path, UDIM, colour space; channel and tiling when `src` is given).
    bool fileTexture(const MFnDependencyNode& file, TextureRef& ref, const MPlug& src = MPlug())
    {
        std::string path = plugNamed(file, "fileTextureName").asString().asChar();
        if (plugNamed(file, "uvTilingMode").asInt() != 0)
        {
            const std::string pattern = plugNamed(file, "computedFileTextureNamePattern").asString().asChar();
            if (pattern.find("<UDIM>") != std::string::npos)
                path = pattern;
            else
                warn("'" + std::string(file.name().asChar()) + "': only the <UDIM> tiling mode is supported.");
        }
        if (path.empty())
            return false;
        ref.path = path;

        setColorSpace(ref, plugNamed(file, "colorSpace").asString().asChar());

        if (src.isNull())
            return true;
        const std::string attr = src.partialName(false, false, false, false, false, true).asChar();
        if (attr == "outAlpha")
            // "Alpha Is Luminance" (Maya's usual setting for bump and mask maps): brightness.
            ref.channel = alphaIsBrightness(file) ? TextureChannel::Luminance : TextureChannel::A;
        else if (attr == "outColorR")
            ref.channel = TextureChannel::R;
        else if (attr == "outColorG")
            ref.channel = TextureChannel::G;
        else if (attr == "outColorB")
            ref.channel = TextureChannel::B;
        else
            ref.channel = TextureChannel::Luminance;

        // Tiling from the place2dTexture feeding the file node.
        const MPlug uvSrc = sourceOf(plugNamed(file, "uvCoord"));
        if (!uvSrc.isNull())
        {
            MFnDependencyNode place(uvSrc.node());
            if (place.typeName() == "place2dTexture")
            {
                ref.uvScale = {plugNamed(place, "repeatU").asFloat(), plugNamed(place, "repeatV").asFloat()};
                ref.uvOffset = {plugNamed(place, "offsetU").asFloat(), plugNamed(place, "offsetV").asFloat()};
            }
        }
        return true;
    }

    // --- shader-node graphs ---------------------------------------------------------------------

    // A node input from a Maya attribute: the connected node's output, or the attribute's value.
    NodeInput nodeInput(const MFnDependencyNode& fn, const char* attr, std::array<float, 4> fallback = {0, 0, 0, 1})
    {
        NodeInput in;
        in.value = fallback;
        const MPlug p = plugNamed(fn, attr);
        if (p.isNull())
            return in;
        if (p.isCompound() && p.numChildren() >= 3)
            in.value = {p.child(0).asFloat(), p.child(1).asFloat(), p.child(2).asFloat(), 1.0f};
        else if (!p.isCompound() && !p.isArray())
        {
            const float v = p.asFloat();
            in.value = {v, v, v, v};
        }
        if (const int split = perChannelNode(p); split >= 0)
        {
            in.node = split;
            return in;
        }
        const MPlug src = sourceOf(p);
        if (!src.isNull())
        {
            in.node = graphNode(src);
            in.component = in.node >= 0 ? componentOf(src) : 0u;
        }
        return in;
    }

    // Which part of a node's RGBA result a connection reads (see TextureRef::component).
    uint32_t componentOf(const MPlug& src)
    {
        if (src.isChild())
        {
            const MPlug parent = src.parent();
            for (unsigned i = 0; i < parent.numChildren() && i < 3; ++i)
                if (parent.child(i) == src)
                    return i + 1;
            return 1;
        }
        if (src.isCompound())
            return 0;
        const std::string type = MFnDependencyNode(src.node()).typeName().asChar();
        if (type == "bvUserDataScalar" || type == "RedshiftUserDataScalar" || type == "RedshiftUserDataInteger")
            return 1;
        return 4; // outAlpha, outValue, outFloat...: kept in the alpha of our ops
    }

    // place2dTexture feeding a Maya texture: repeat, offset, rotation into f[at..at+4]
    // (repeat u, v, offset u, v, rotation in turns).
    void placement(const MFnDependencyNode& tex, ShaderNode& n, int at, bool rotation)
    {
        n.f[at] = n.f[at + 1] = 1.0f;
        const MPlug uvSrc = sourceOf(plugNamed(tex, "uvCoord"));
        if (uvSrc.isNull())
            return;
        MFnDependencyNode place(uvSrc.node());
        if (place.typeName() != "place2dTexture")
            return;
        n.f[at] = plugNamed(place, "repeatU").asFloat();
        n.f[at + 1] = plugNamed(place, "repeatV").asFloat();
        n.f[at + 2] = plugNamed(place, "offsetU").asFloat();
        n.f[at + 3] = plugNamed(place, "offsetV").asFloat();
        if (rotation)
            n.f[at + 4] = float(plugNamed(place, "rotateUV").asDouble() / 6.283185307179586); // radians -> turns
    }

    // Maya remap curves (value[i].value_Position ...) as (position, value(s)..., interp) sorted.
    void curveKeys(const MFnDependencyNode& fn, const char* array, const char* prefix, bool colour, std::vector<float>& table,
                   int& count)
    {
        const MPlug arr = plugNamed(fn, array);
        std::vector<std::vector<float>> keys;
        for (unsigned i = 0; !arr.isNull() && i < arr.numElements(); ++i)
        {
            const MPlug e = arr.elementByPhysicalIndex(i);
            const std::string p = prefix;
            std::vector<float> k;
            MPlug posPlug, valPlug, interpPlug;
            for (unsigned c = 0; c < e.numChildren(); ++c)
            {
                const std::string leaf = leafName(e.child(c));
                if (leaf == p + "_Position")
                    posPlug = e.child(c);
                else if (leaf == p + "_FloatValue" || leaf == p + "_Color")
                    valPlug = e.child(c);
                else if (leaf == p + "_Interp")
                    interpPlug = e.child(c);
            }
            if (posPlug.isNull() || valPlug.isNull())
                continue;
            if (!sourceOf(valPlug).isNull())
                warn("'" + std::string(fn.name().asChar()) + "': connections into ramp/curve keys aren't read (their colours are used).");
            k.push_back(posPlug.asFloat());
            if (colour)
                for (unsigned c = 0; c < 3; ++c)
                    k.push_back(valPlug.child(c).asFloat());
            else
                k.push_back(valPlug.asFloat());
            k.push_back(interpPlug.isNull() ? 1.0f : float(interpPlug.asInt()));
            keys.push_back(k);
        }
        std::sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) { return a[0] < b[0]; });
        count = int(keys.size());
        for (const auto& k : keys)
            table.insert(table.end(), k.begin(), k.end());
    }

    int addGraphNode(ShaderNode n)
    {
        out_.scene.shaderNodes.push_back(std::move(n));
        return int(out_.scene.shaderNodes.size() - 1);
    }

    // A colour attribute wired one channel at a time (e.g. samplerInfo.uCoord -> outColorR and vCoord ->
    // outColorG: a UV pass) gets a graph node that puts each channel's source in its own channel; channels
    // left unwired keep their value. -1 when the colour isn't wired that way (whole or not at all).
    int perChannelNode(const MPlug& p)
    {
        if (p.isNull() || !p.isCompound() || p.numChildren() < 3 || !p.source().isNull())
            return -1;
        bool any = false;
        for (unsigned c = 0; c < 3; ++c)
            any = any || !p.child(c).source().isNull();
        if (!any)
            return -1;
        const std::string key = "channels|" + std::string(p.name().asChar());
        if (const auto it = graphIndex_.find(key); it != graphIndex_.end())
            return it->second;
        ShaderNode sum;
        sum.name = std::string(p.name().asChar()) + " (per channel)";
        sum.op = OpMath;
        sum.i[0] = MathAdd;
        for (unsigned c = 0; c < 3; ++c)
        {
            NodeInput mask;
            mask.set(c == 0 ? 1.0f : 0.0f, c == 1 ? 1.0f : 0.0f, c == 2 ? 1.0f : 0.0f, 0.0f);
            const MPlug src = p.child(c).source();
            const int node = src.isNull() ? -1 : graphNode(src);
            if (node < 0)
            {
                const float v = p.child(c).asFloat();
                sum.in[c].set(mask.value[0] * v, mask.value[1] * v, mask.value[2] * v, 0.0f);
                continue;
            }
            ShaderNode one;
            one.name = sum.name + "." + std::to_string(c);
            one.op = OpMath;
            one.i[0] = MathMultiply;
            one.in[0].node = node;
            one.in[0].component = componentOf(src);
            if (one.in[0].component == 0)
                one.in[0].component = 1; // a whole colour into one channel: its red, as Maya would refuse anyway
            one.in[1] = mask;
            sum.in[c].node = addGraphNode(one);
        }
        sum.in[3].set(0.0f, 0.0f, 0.0f, 1.0f);
        const int index = addGraphNode(sum);
        graphIndex_[key] = index;
        return index;
    }

    // The bv::ShaderNode for the node a plug comes from (made once per node). -1 if the node
    // type isn't supported (with a warning).
    int graphNode(const MPlug& src)
    {
        const MObject obj = src.node();
        MFnDependencyNode fn(obj);
        const std::string type = fn.typeName().asChar();
        const std::string name = fn.name().asChar();
        const std::string leaf = src.partialName(false, false, false, false, false, true).asChar();
        // Nodes whose outputs are different calculations get one graph node per output.
        std::string key = std::to_string(MObjectHandle(obj).hashCode()) + "|" + name;
        if (type == "samplerInfo" || type == "plusMinusAverage" || type.find("State") != std::string::npos ||
            type.find("IORToMetalTints") != std::string::npos || type.find("AttributeLookup") != std::string::npos ||
            (type == "RedshiftDistance" && leafIs(src.isChild() ? src.parent() : src, "outDirection")) ||
            (type == "bvDistance" && leafIs(src, "outAlpha")) || type == "bvParticleInfo")
            key += "|" + std::string((src.isChild() ? src.parent() : src).partialName(false, false, false, false, false, true).asChar());
        if (const auto it = graphIndex_.find(key); it != graphIndex_.end())
            return it->second;
        if (type == "bvMNode")
        {
            graphIndex_[key] = -1;
            warn("'" + name + "' (bvMNode): its outputs work plugged straight into a material's inputs (Height through "
                 "a Bump or Displacement node), not into other nodes; left out there.");
            return -1;
        }
        if (++graphDepth_ > 64)
        {
            --graphDepth_;
            warn("Shader network through '" + name + "' loops or is too deep; cut there.");
            return -1;
        }
        graphIndex_[key] = -1; // a loop back here reads "not connected"
        const int index = makeGraphNode(fn, type, name, src);
        graphIndex_[key] = index;
        --graphDepth_;
        return index;
    }

    static std::string stripPrefix(const std::string& type)
    {
        if (type.rfind("Redshift", 0) == 0)
            return type.substr(8);
        if (type == "bvNoise") // BrianVision's noise has every Redshift Maxon Noise type and its settings
            return "MaxonNoise";
        if (type.rfind("bv", 0) == 0)
            return type.substr(2);
        return type;
    }

    // A coordinate step for the procedurals: the point in object / uv / world space, moved by pre, scaled, turned by
    // rotation (degrees) and moved by offset (OpCoord).
    int coordNode(const std::string& name, NoiseSpace space, Vec3 scale, Vec3 offset, Vec3 rotationDeg, Vec3 pre)
    {
        ShaderNode c;
        c.name = name + ".coordinates";
        c.op = OpCoord;
        c.i[0] = int32_t(space);
        c.f[0] = scale.x;
        c.f[1] = scale.y;
        c.f[2] = scale.z;
        c.f[3] = offset.x;
        c.f[4] = offset.y;
        c.f[5] = offset.z;
        c.f[6] = rotationDeg.x / 360.0f;
        c.f[7] = rotationDeg.y / 360.0f;
        c.f[8] = rotationDeg.z / 360.0f;
        c.f[9] = pre.x;
        c.f[10] = pre.y;
        c.f[11] = pre.z;
        return addGraphNode(c);
    }

    // bvNoiseLab, bvTissue, bvSurfacePattern: one OpPattern step after a coordinate step (shader_ops.h PatternKind).
    void patternNode(const MFnDependencyNode& fn, ShaderNode& n, const std::string& kind, const std::string& name)
    {
        auto f = [&](const char* attr, float fallback) { return plugFloat(plugNamed(fn, attr), fallback); };
        auto i = [&](const char* attr, int fallback) {
            const MPlug p = plugNamed(fn, attr);
            return p.isNull() ? fallback : p.asInt();
        };
        auto vec = [&](const char* attr, Vec3 fallback) {
            const MPlug p = plugNamed(fn, attr);
            if (p.isNull() || !p.isCompound() || p.numChildren() < 3)
                return fallback;
            return Vec3{p.child(0).asFloat(), p.child(1).asFloat(), p.child(2).asFloat()};
        };
        n.op = OpPattern;
        n.in[0] = nodeInput(fn, "color1", {0, 0, 0, 1});
        n.in[1] = nodeInput(fn, "color2", {1, 1, 1, 1});
        n.f[15] = plugNamed(fn, "invert").asBool() ? 1.0f : 0.0f;
        auto extraInput = [&](const char* attr) {
            const MPlug p = plugNamed(fn, attr);
            if (!p.isNull() && !sourceOf(p).isNull())
            {
                n.in[3] = nodeInput(fn, attr, {0, 0, 0, 1});
                n.i[1] = 1;
            }
        };
        bool fractal = false;
        Vec3 evolution{0, 0, 0};
        if (kind == "NoiseLab")
        {
            const int t = i("labType", 0);
            n.i[0] = t;
            if (t >= int(PatMandelbrot))
            {
                fractal = true;
                n.f[0] = float(i("iterations", 100));
                n.f[1] = f("zoom", 1.0f);
                n.f[2] = f("centerX", -0.5f);
                n.f[3] = f("centerY", 0.0f);
                n.f[4] = f("juliaX", -0.8f);
                n.f[5] = f("juliaY", 0.156f);
                n.f[6] = f("power", 3.0f);
                n.f[9] = f("insideValue", 0.0f);
                n.f[10] = f("growth", 1.0f);
            }
            else
            {
                n.i[2] = i("fractal", 2);
                n.i[3] = i("metric", 1) | (i("shape", 1) << 4);
                n.f[0] = f("octaves", 6.0f);
                n.f[1] = f("lacunarity", 2.0f);
                n.f[2] = f("gain", 0.5f);
                n.f[3] = f("octaveTurn", 0.0f) * 0.01745329f;
                n.f[4] = f("jitter", 1.0f);
                n.f[5] = f("warp", 0.0f);
                n.f[6] = f("warpScale", 1.0f);
                n.f[7] = f("contrast", 1.0f);
                n.f[8] = f("brightness", 0.0f);
                n.f[9] = f("bands", 4.0f);
                n.f[12] = float(i("seed", 0));
                const float e = f("evolution", 0.0f);
                evolution = {0.37f * e, 0.71f * e, 0.13f * e};
            }
        }
        else if (kind == "Tissue")
        {
            const float angle = f("angle", 0.0f), tilt = f("tilt", 0.0f), seed = float(i("seed", 1));
            const int t = i("tissueType", 0);
            n.i[0] = int32_t(PatMuscle) + t;
            const std::vector<float> v =
                t == 0 ? std::vector<float>{f("muscleBundle", 0.4f), f("muscleLong", 20.0f), f("muscleFibres", 0.7f), f("muscleGap", 0.04f),
                                            f("muscleTwist", 0.0f), float(i("muscleGives", 0)), angle, tilt, seed}
              : t == 1 ? std::vector<float>{f("endsMiddle", 0.0f), f("endsLength", 3.0f), f("endsRagged", 0.6f), f("endsFinger", 0.3f),
                                            f("endsSoft", 0.1f), float(i("endsWhich", 0)), angle, tilt, seed}
              : t == 2 ? std::vector<float>{f("tendonSize", 0.06f), f("tendonCrimp", 0.5f), f("tendonCrimpLength", 0.08f),
                                            f("tendonStreaks", 0.5f), float(i("tendonGives", 0)), angle, tilt, f("tendonRandom", 0.3f), seed}
              : t == 3 ? std::vector<float>{f("fatSize", 0.18f), f("fatCoverage", 0.5f), f("fatCluster", 1.5f), f("fatSoft", 0.45f),
                                            float(i("fatGives", 0)), f("fatRandomSize", 0.5f), f("fatSquash", 0.0f), seed}
              : t == 4 ? std::vector<float>{f("fasciaSize", 0.3f), f("fasciaLong", 6.0f), f("fasciaAmount", 0.5f),
                                            float(i("fasciaDetail", 3)), f("fasciaSharp", 0.5f), angle, tilt, seed}
              : t == 5 ? std::vector<float>{f("vesselSize", 1.5f), f("vesselThickness", 0.3f), float(i("vesselBranches", 3)),
                                            f("vesselWander", 0.6f), f("vesselAmount", 0.7f), float(i("vesselGives", 0)),
                                            f("vesselTaper", 0.5f), seed, f("vesselTrunkWidth", 1.0f), f("vesselBranchWidth", 1.0f),
                                            f("vesselBranchLength", 1.0f)}
              : t == 6 ? std::vector<float>{float(i("boneKind", 0)), f("boneSize", 0.25f), f("bonePorous", 0.6f), f("boneStretch", 1.0f),
                                            float(i("boneGives", 0)), angle, tilt, seed}
              : t == 7 ? std::vector<float>{f("sutureWidth", 0.04f), f("sutureWiggle", 1.6f), f("sutureSize", 0.3f),
                                            f("sutureDetail", 0.6f), float(i("sutureGives", 0)), angle, f("sutureOffset", 0.0f), seed}
                       : std::vector<float>{f("fibreThickness", 0.08f), f("fibreLength", 30.0f), angle, f("fibreWave", 0.4f), seed};
            for (size_t k = 0; k < v.size() && k < 15; ++k)
                n.f[k] = v[k];
            if (t == 1)
                extraInput("endsBundles");
        }
        else
        {
            const float turn = f("turn", 0.0f), seed = float(i("seed", 0));
            const int t = i("patternType", 0);
            n.i[0] = int32_t(PatWeave) + t;
            const std::vector<float> v =
                t == 0 ? std::vector<float>{float(i("weaveKind", 0)), f("weaveSize", 0.1f), f("weaveThread", 0.85f), f("weaveRound", 1.0f),
                                            f("weaveStrands", 0.3f), float(i("weaveGives", 0)), float(i("weaveBands", 4)), turn}
              : t == 1 ? std::vector<float>{float(i("knitStitch", 0)), f("knitSize", 0.2f), f("knitTall", 0.8f), f("knitYarn", 0.7f),
                                            float(i("knitRib", 2)), f("knitTwist", 0.5f), turn, f("knitIrregular", 0.3f)}
              : t == 2 ? std::vector<float>{float(i("scaleShape", 0)), f("scaleSize", 0.5f), f("scaleLong", 1.2f), f("scaleOverlap", 0.5f),
                                            f("scaleBevel", 0.4f), float(i("scaleGives", 0)), f("scaleRandom", 0.3f), turn}
              : t == 3 ? std::vector<float>{float(i("stripeShape", 0)), f("stripeSize", 0.3f), float(i("stripeCount", 12)),
                                            float(i("stripeProfile", 0)), f("stripeWidth", 1.0f), turn, f("stripeBend", 1.0f),
                                            f("stripeRandom", 0.0f)}
              : t == 4 ? std::vector<float>{float(i("tileShape", 2)), f("tileSize", 1.0f), f("tileFill", 0.85f), f("tileBevel", 0.3f), turn,
                                            f("tileRandom", 0.0f), f("tileShiftRows", 0.0f), seed}
              : t == 5 ? std::vector<float>{float(i("shapeKind", 0)), f("shapeSize", 1.0f), f("shapeStretch", 1.0f), f("shapeSoft", 0.1f),
                                            float(i("shapeSides", 5)), f("shapeInner", 0.4f), turn}
              : t == 6 ? std::vector<float>{f("scratchLength", 2.5f), f("scratchWidth", 0.012f), float(i("scratchCount", 3)), turn,
                                            f("scratchSpread", 20.0f), seed, plugNamed(fn, "scratchCrossed").asBool() ? 1.0f : 0.0f}
                       : std::vector<float>{f("swirlSize", 1.2f), f("swirlRings", 60.0f), f("swirlCover", 1.0f), seed,
                                            plugNamed(fn, "swirlOneSpin").asBool() ? 1.0f : 0.0f, f("swirlArcs", 0.4f)};
            for (size_t k = 0; k < v.size() && k < 15; ++k)
                n.f[k] = v[k];
            if (t == 3)
                extraInput("stripeAlong");
        }
        // Placement. Object / world: one unit = Size cm. UV: the tile's middle at 0, UV Repeat units across a tile;
        // fractals in UV: -1.5 .. 1.5 across the tile (Zoom and Centre do the rest).
        const int source = i("coordSource", kind == "SurfacePattern" ? 0 : 1);
        const NoiseSpace space = source == 0 ? NoiseUv : (source == 2 ? NoiseWorld : NoiseObject);
        if (fractal)
            n.f[11] = space == NoiseUv ? 0.0f : (space == NoiseWorld ? 2.0f : 1.0f); // lie across the facing axis
        const Vec3 sc = vec("coordScale", {1, 1, 1});
        // Fractals in object / world space: the whole set (-1.5 .. 1.5) spans Fractal Size cm.
        const float k = space == NoiseUv ? (fractal ? 3.0f : f("uvRepeat", 10.0f))
                        : fractal        ? 3.0f / std::max(f("fractalSize", 20.0f), 1e-4f)
                                         : 1.0f / std::max(f("size", 1.0f), 1e-4f);
        const Vec3 off = vec("coordOffset", {0, 0, 0});
        n.in[2].node = coordNode(name, space, {sc.x * k, sc.y * k, sc.z * k},
                                 {off.x + evolution.x, off.y + evolution.y, off.z + evolution.z}, vec("coordRotation", {0, 0, 0}),
                                 space == NoiseUv ? Vec3{-0.5f, -0.5f, 0.0f} : Vec3{0, 0, 0});
    }

    int makeGraphNode(const MFnDependencyNode& fn, const std::string& type, const std::string& name, const MPlug& src)
    {
        ShaderNode n;
        n.name = name;
        auto f = [&](const char* attr, float fallback) { return plugFloat(plugNamed(fn, attr), fallback); };
        auto i = [&](const char* attr, int fallback) {
            const MPlug p = plugNamed(fn, attr);
            return p.isNull() ? fallback : p.asInt();
        };
        auto str = [&](const char* attr) { return std::string(plugNamed(fn, attr).asString().asChar()); };
        auto vec = [&](const char* attr, Vec3 fallback) {
            const MPlug p = plugNamed(fn, attr);
            if (p.isNull() || !p.isCompound() || p.numChildren() < 3)
                return fallback;
            return Vec3{p.child(0).asFloat(), p.child(1).asFloat(), p.child(2).asFloat()};
        };
        auto math = [&](uint32_t mathOp) {
            n.op = OpMath;
            n.i[0] = int32_t(mathOp);
        };
        const bool ours = type.rfind("bv", 0) == 0;
        const bool redshift = type.rfind("Redshift", 0) == 0;
        const std::string kind = (ours || redshift) ? stripPrefix(type) : std::string();

        if (type == "file")
        {
            n.op = OpFile;
            TextureRef ref;
            fileTexture(fn, ref);
            n.file = ref;
            n.i[1] = alphaIsBrightness(fn) ? 1 : 0;
            placement(fn, n, 0, true);
            n.f[5] = plugNamed(fn, "invert").asBool() ? 1.0f : 0.0f;
            n.f[6] = f("alphaGain", 1.0f);
            n.f[7] = f("alphaOffset", 0.0f);
            n.in[0] = nodeInput(fn, "colorGain", {1, 1, 1, 1});
            n.in[1] = nodeInput(fn, "colorOffset", {0, 0, 0, 0});
            n.in[2] = nodeInput(fn, "defaultColor", {0.5f, 0.5f, 0.5f, 1});
        }
        else if (type == "checker")
        {
            n.op = OpChecker;
            n.in[0] = nodeInput(fn, "color1", {1, 1, 1, 1});
            n.in[1] = nodeInput(fn, "color2", {0, 0, 0, 1});
            n.f[0] = f("contrast", 1.0f);
            ShaderNode p;
            placement(fn, p, 0, true);
            for (int k = 0; k < 5; ++k)
                n.f[1 + k] = p.f[k];
        }
        else if (type == "grid")
        {
            n.op = OpGrid;
            n.in[0] = nodeInput(fn, "lineColor", {1, 1, 1, 1});
            n.in[1] = nodeInput(fn, "fillerColor", {0, 0, 0, 1});
            n.f[0] = f("contrast", 1.0f);
            ShaderNode p;
            placement(fn, p, 0, true);
            for (int k = 0; k < 4; ++k)
                n.f[1 + k] = p.f[k];
            n.f[5] = f("uWidth", 0.1f);
            n.f[6] = f("vWidth", 0.1f);
            n.f[7] = p.f[4]; // Rotate UV
        }
        else if (type == "ramp")
        {
            n.op = OpRamp;
            placement(fn, n, 0, false);
            n.i[0] = i("type", 0);
            n.i[1] = i("interpolation", 1);
            // Keys: colorEntryList[k].position / .color.
            const MPlug list = plugNamed(fn, "colorEntryList");
            std::vector<std::array<float, 4>> keys;
            for (unsigned k = 0; !list.isNull() && k < list.numElements(); ++k)
            {
                const MPlug e = list.elementByPhysicalIndex(k);
                MPlug pos, col;
                for (unsigned c = 0; c < e.numChildren(); ++c)
                {
                    const std::string l = leafName(e.child(c));
                    if (l == "position")
                        pos = e.child(c);
                    else if (l == "color")
                        col = e.child(c);
                }
                if (pos.isNull() || col.isNull())
                    continue;
                if (!sourceOf(col).isNull())
                    warn("Ramp '" + name + "': textures plugged into ramp colours aren't read yet (their colour values are used).");
                keys.push_back({pos.asFloat(), col.child(0).asFloat(), col.child(1).asFloat(), col.child(2).asFloat()});
            }
            std::sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) { return a[0] < b[0]; });
            for (const auto& k : keys)
                n.table.insert(n.table.end(), k.begin(), k.end());
            n.i[2] = 0;
            n.i[3] = int(keys.size());
            // A ramp driven by something else (e.g. facing ratio into vCoord): use that as u / v.
            const MPlug uvc = plugNamed(fn, "uvCoord");
            if (!uvc.isNull() && uvc.numChildren() >= 2)
            {
                for (int k = 0; k < 2; ++k)
                {
                    const MPlug child = uvc.child(unsigned(k));
                    const MPlug s = child.source();
                    if (s.isNull() || MFnDependencyNode(s.node()).typeName() == "place2dTexture")
                        continue;
                    n.in[k].node = graphNode(s);
                    n.in[k].component = componentOf(s);
                    n.f[4 + k] = n.in[k].node >= 0 ? 1.0f : 0.0f;
                }
            }
            if (i("noise", 0) != 0 || f("noise", 0.0f) > 0.0f || f("uWave", 0.0f) > 0.0f || f("vWave", 0.0f) > 0.0f)
                warn("Ramp '" + name + "': noise and waves aren't supported yet.");
        }
        else if (type == "remapValue")
        {
            n.op = OpRemapValue;
            n.in[0] = nodeInput(fn, "inputValue");
            n.f[0] = f("inputMin", 0);
            n.f[1] = f("inputMax", 1);
            n.f[2] = f("outputMin", 0);
            n.f[3] = f("outputMax", 1);
            int nv = 0, nc = 0;
            curveKeys(fn, "value", "value", false, n.table, nv);
            const int colourStart = int(n.table.size());
            curveKeys(fn, "color", "color", true, n.table, nc);
            n.i = {0, nv, colourStart, nc};
        }
        else if (type == "remapColor" || type == "remapHsv")
        {
            n.op = OpRemapColor;
            const bool hsv = type == "remapHsv";
            n.in[0] = nodeInput(fn, "color");
            n.f[0] = f("inputMin", 0);
            n.f[1] = f("inputMax", 1);
            n.f[2] = f("outputMin", 0);
            n.f[3] = f("outputMax", 1);
            int c0 = 0, c1 = 0, c2 = 0;
            curveKeys(fn, hsv ? "hue" : "red", hsv ? "hue" : "red", false, n.table, c0);
            curveKeys(fn, hsv ? "saturation" : "green", hsv ? "saturation" : "green", false, n.table, c1);
            curveKeys(fn, hsv ? "value" : "blue", hsv ? "value" : "blue", false, n.table, c2);
            n.i = {hsv ? 1 : 0, 0, c0 | (c1 << 10) | (c2 << 20), 0};
        }
        else if (type == "blendColors")
        {
            n.op = OpBlend;
            n.in[0] = nodeInput(fn, "color1", {1, 0, 0, 1});
            n.in[1] = nodeInput(fn, "color2", {0, 0, 1, 1});
            n.in[2] = nodeInput(fn, "blender", {0.5f, 0.5f, 0.5f, 0.5f});
        }
        else if (type == "layeredTexture")
        {
            // inputs[0] is the top layer: build from the bottom up.
            const MPlug inputs = plugNamed(fn, "inputs");
            int below = -1;
            static const uint32_t modes[] = {BlendReplace, BlendNormal, BlendNormal, BlendNormal, BlendAdd, BlendSubtract,
                                             BlendMultiply, BlendDifference, BlendLighten, BlendDarken, BlendSaturate,
                                             BlendDesaturate, BlendIlluminate};
            for (int k = int(inputs.numElements()) - 1; k >= 0; --k)
            {
                const MPlug e = inputs.elementByPhysicalIndex(unsigned(k));
                MPlug colour, alpha, mode, visible;
                for (unsigned c = 0; c < e.numChildren(); ++c)
                {
                    const std::string l = leafName(e.child(c));
                    if (l == "color")
                        colour = e.child(c);
                    else if (l == "alpha")
                        alpha = e.child(c);
                    else if (l == "blendMode")
                        mode = e.child(c);
                    else if (l == "isVisible")
                        visible = e.child(c);
                }
                if (colour.isNull() || (!visible.isNull() && !visible.asBool()))
                    continue;
                ShaderNode layer;
                layer.name = name + ".layer" + std::to_string(k);
                layer.op = OpLayer;
                if (below >= 0)
                    layer.in[0].node = below;
                else
                    layer.in[0].set(0, 0, 0, 0);
                layer.in[1] = plugInput(colour);
                layer.in[2] = alpha.isNull() ? NodeInput{} : plugInput(alpha);
                if (alpha.isNull())
                    layer.in[2].set(1.0f);
                const int m = mode.isNull() ? 1 : mode.asInt();
                layer.i[0] = int32_t(modes[std::clamp(m, 0, 12)]);
                below = addGraphNode(layer);
            }
            if (below < 0)
            {
                n.op = OpMath; // nothing visible: black
                n.i[0] = MathAdd;
            }
            else
                return below;
        }
        else if (type == "multiplyDivide")
        {
            const int opn = i("operation", 1);
            math(opn == 2 ? MathDivide : opn == 3 ? MathPower : MathMultiply);
            n.in[0] = nodeInput(fn, "input1");
            n.in[1] = nodeInput(fn, "input2", {1, 1, 1, 1});
            if (opn == 0)
            {
                n.i[0] = MathAdd;
                n.in[1] = NodeInput{};
            }
        }
        else if (type == "plusMinusAverage")
        {
            const int opn = i("operation", 1);
            const bool oneD = leafIs(src, "output1D");
            const MPlug arr = plugNamed(fn, oneD ? "input1D" : "input3D");
            std::vector<NodeInput> terms;
            for (unsigned k = 0; !arr.isNull() && k < arr.numElements(); ++k)
                terms.push_back(plugInput(arr.elementByPhysicalIndex(k)));
            if (terms.size() > 4)
                warn("plusMinusAverage '" + name + "': only the first 4 inputs are used.");
            terms.resize(std::min<size_t>(terms.size(), 4));
            math(opn == 2 ? MathSubtract : opn == 3 ? MathAverage : MathAdd);
            for (size_t k = 0; k < terms.size(); ++k)
                n.in[k] = terms[k];
            n.i[1] = int(std::max<size_t>(terms.size(), 1));
            if (opn == 0 && !terms.empty())
            {
                n.i[0] = MathAdd;
                for (size_t k = 1; k < 4; ++k)
                    n.in[k] = NodeInput{};
            }
        }
        else if (type == "reverse")
        {
            math(MathReverse);
            n.in[0] = nodeInput(fn, "input");
        }
        else if (type == "clamp")
        {
            math(MathClamp);
            n.in[0] = nodeInput(fn, "input");
            n.in[1] = nodeInput(fn, "min");
            n.in[2] = nodeInput(fn, "max");
        }
        else if (type == "setRange")
        {
            math(MathSetRange);
            n.in[0] = nodeInput(fn, "value");
            n.in[1] = nodeInput(fn, "min");
            n.in[2] = nodeInput(fn, "max");
            n.in[3] = nodeInput(fn, "oldMin");
            n.in[4] = nodeInput(fn, "oldMax");
        }
        else if (type == "condition")
        {
            math(MathCondition);
            n.in[0] = nodeInput(fn, "firstTerm");
            n.in[1] = nodeInput(fn, "secondTerm");
            n.in[2] = nodeInput(fn, "colorIfTrue");
            n.in[3] = nodeInput(fn, "colorIfFalse");
            n.f[0] = float(i("operation", 0));
        }
        else if (type == "luminance")
        {
            math(MathLuminance);
            n.in[0] = nodeInput(fn, "value");
        }
        else if (type == "gammaCorrect")
        {
            math(MathGamma);
            n.in[0] = nodeInput(fn, "value");
            n.in[1] = nodeInput(fn, "gamma", {1, 1, 1, 1});
        }
        else if (type == "contrast")
        {
            math(MathContrast);
            n.in[0] = nodeInput(fn, "value");
            n.in[1] = nodeInput(fn, "contrast", {2, 2, 2, 2});
            n.in[2] = nodeInput(fn, "bias", {0.5f, 0.5f, 0.5f, 0.5f});
        }
        else if (type == "rgbToHsv" || type == "hsvToRgb")
        {
            math(type == "rgbToHsv" ? MathRgbToHsv : MathHsvToRgb);
            n.in[0] = nodeInput(fn, type == "rgbToHsv" ? "inRgb" : "inHsv");
        }
        else if (type == "multDoubleLinear" || type == "addDoubleLinear")
        {
            math(type == "multDoubleLinear" ? MathMultiply : MathAdd);
            n.in[0] = nodeInput(fn, "input1");
            n.in[1] = nodeInput(fn, "input2");
        }
        else if (type == "samplerInfo" || kind == "State")
        {
            n.op = OpState;
            const std::string out = (src.isChild() ? src.parent() : src).partialName(false, false, false, false, false, true).asChar();
            if (out == "facingRatio")
                n.i[0] = StateFacingRatio;
            else if (out == "uvCoord" || out == "outUVCoord")
                n.i[0] = StateUv;
            else if (out == "pointWorld" || out == "outRayPosition")
                n.i[0] = StatePointWorld;
            else if (out == "pointObj")
                n.i[0] = StatePointObject;
            else if (out == "normalCamera" || out == "outNormal" || out == "outBumpNormal" || out == "outTriNormal")
                n.i[0] = StateNormalWorld;
            else if (out == "flippedNormal")
                n.i[0] = StateFlippedNormal;
            else if (out == "outRayDirection")
                n.i[0] = StateRayDirection;
            else if (out == "outRayLength")
                n.i[0] = StateRayLength;
            else if (out == "outFacingRatio")
                n.i[0] = StateFacingRatio;
            else
            {
                warn("'" + name + "." + out + "' isn't supported yet.");
                return -1;
            }
            if (out == "normalCamera")
                warn("'" + name + ".normalCamera' gives the world-space normal in BrianVision.");
        }
        else if (type == "noise" || type == "fractal")
        {
            // Maya's 2D noise / fractal: approximated by BrianVision's fractal noise in uv space.
            n.op = OpNoise;
            // Amplitude scales the pattern around mid grey (measured against Redshift's render of a Maya noise:
            // amplitude 1 -> 0.85 of our noise's contrast, 0.434 -> 0.39; the mean stays 0.5). It was ignored,
            // which made a bump map fed by a low-amplitude noise 2.5 times too strong.
            {
                const float k = 0.5f * 0.85f * std::clamp(f("amplitude", 1.0f), 0.0f, 1.0f);
                n.in[0].set(0.5f - k, 0.5f - k, 0.5f - k);
                n.in[1].set(0.5f + k, 0.5f + k, 0.5f + k);
            }
            const float freq = type == "noise" ? f("frequency", 8.0f) : 4.0f;
            ShaderNode p;
            placement(fn, p, 0, false);
            n.i = {NoiseFractal, std::max(1, i(type == "noise" ? "depthMax" : "levelMax", 3)), NoiseUv, 0};
            n.f[1] = 0.0f;
            n.f[2] = 1.0f;
            n.f[3] = 0.5f;
            n.f[4] = f("ratio", 0.707f);
            n.f[5] = f("frequencyRatio", 2.0f);
            n.f[9] = freq * p.f[0];
            n.f[10] = freq * p.f[1];
            n.f[11] = 1.0f;
            n.f[15] = std::max(0.0f, f("amplitude", 1.0f) - 1.0f);
            warn("'" + name + "' (Maya " + type + ") is drawn with BrianVision's own noise: similar, not identical.");
        }
        else if (kind == "Distance")
        {
            n.op = OpDistance;
            auto distance = [&](const char* attr) {
                const MPlug p = plugNamed(fn, attr);
                return std::max(0.0f, ours ? p.asFloat() : float(p.asMDistance().asCentimeters()));
            };
            n.f[0] = distance("distanceNear");
            n.f[1] = std::max(n.f[0], distance("distanceFar"));
            n.f[2] = plugNamed(fn, "normalizeToRange").asBool();
            n.f[3] = ours || plugNamed(fn, "includeBackside").asBool();
            n.f[4] = !ours && plugNamed(fn, "enableInterior").asBool();
            n.f[5] = float(i("solidInterior", 0));
            // What this graph node gives: 0 colour (+ distance in alpha), 1 direction, 2 alpha (Falloff + breakup).
            n.f[6] = leafIs(src.isChild() ? src.parent() : src, "outDirection") ? 1.0f
                     : ours && leafIs(src, "outAlpha")                         ? 2.0f
                                                                               : 0.0f;
            n.i[3] = ours ? 3 : i("includeMode", 0);
            n.in[0] = nodeInput(fn, "colorNear", {0, 0, 0, 1});
            n.in[1] = nodeInput(fn, "colorFar", {1, 1, 1, 1});
            if (n.f[4] != 0)
            {
                n.in[2] = nodeInput(fn, "colorInteriorNear", {0, 0, 0, 1});
                n.in[3] = nodeInput(fn, "colorInteriorFar", {1, 1, 1, 1});
            }
            if (ours && plugNamed(fn, "useGradient").asBool())
                curveKeys(fn, "gradient", "gradient", true, n.table, n.i[1]);
            if (ours)
            {
                int falloffKeys = 0;
                curveKeys(fn, "falloff", "falloff", false, n.table, falloffKeys);
                n.f[7] = float(falloffKeys); // 0 = a straight line, 1 at near to 0 at far
                n.f[8] = float(i("breakupMode", 0));
                n.f[9] = std::clamp(f("breakupAmount", 1.0f), 0.0f, 1.0f);
                n.f[10] = std::clamp(f("breakupSoftness", 0.1f), 0.001f, 1.0f);
                if (n.f[8] != 0.0f)
                    n.in[4] = nodeInput(fn, "breakupNoise", {0.5f, 0.5f, 0.5f, 1});
            }
            const size_t start = n.table.size();
            distanceTargets(fn, ours, n.i[3], n.table);
            n.i[2] = int(n.table.size() - start);
        }
        else if (kind == "ParticleInfo")
        {
            n.op = OpParticleInfo;
            const std::string out = (src.isChild() ? src.parent() : src).partialName(false, false, false, false, false, true).asChar();
            static const std::pair<const char*, uint32_t> outputs[] = {
                {"outIndex", ParticleIndex}, {"outRandom", ParticleRandom}, {"outAge", ParticleAge},
                {"outLifetime", ParticleLifetime}, {"outAgeNormalized", ParticleAgeNormalized}, {"outSize", ParticleSize},
                {"outVelocity", ParticleVelocity}, {"outSpeed", ParticleSpeed}, {"outColor", ParticleColor},
                {"outOpacity", ParticleOpacity}, {"outPosition", ParticlePosition}};
            n.i[1] = ParticleColor;
            for (const auto& [o, v] : outputs)
                if (out == o)
                    n.i[1] = int32_t(v);
            const uint32_t o = uint32_t(n.i[1]);
            n.attribute = o == ParticleVelocity || o == ParticleSpeed     ? BV_PARTICLE_INFO_V
                          : o == ParticleColor || o == ParticleOpacity    ? BV_PARTICLE_INFO_C
                          : o == ParticlePosition                         ? BV_PARTICLE_INFO_P
                                                                          : BV_PARTICLE_INFO_A;
            n.f[0] = std::max(0.0f, f("lifetimeFallback", 0.0f));
        }
        else if (kind == "AmbientOcclusion")
        {
            n.op = OpOcclusion;
            n.in[0] = nodeInput(fn, "bright", {1, 1, 1, 1});
            n.in[1] = nodeInput(fn, "dark", {0, 0, 0, 1});
            n.f[0] = f("spread", 0.8f);
            n.f[1] = f("fallOff", 1.0f);
            n.f[2] = float(plugNamed(fn, "maxDistance").asDouble());
            n.f[3] = plugNamed(fn, "invert").asBool() ? 1.0f : 0.0f;
            n.f[4] = plugNamed(fn, "occlusionInAlpha").asBool() ? 1.0f : 0.0f;
            n.i[0] = i("numSamples", 16);
            if (i("outputMode", 0) != 0)
                warn("AO '" + name + "': only the Occlusion output mode is supported.");
        }
        else if (kind == "Fresnel")
        {
            n.op = OpFresnel;
            n.in[0] = nodeInput(fn, "facing_color", {0, 0, 0, 1});
            n.in[1] = nodeInput(fn, "perp_color", {1, 1, 1, 1});
            n.f[0] = plugNamed(fn, "fresnel_useior").asBool() ? 1.0f : 0.0f;
            n.f[1] = f("user_curve", 5.0f);
            n.f[2] = f("ior", 1.4f);
            n.f[3] = f("extinction_coeff", 0.0f);
            n.f[4] = plugNamed(fn, "correct_intensity").asBool() ? 1.0f : 0.0f;
            n.i[0] = i("fresnel_type", 0);
        }
        else if (kind == "Noise")
        {
            // Redshift Noise. Frequency = scale / global scale per cm; gain = 1 / noise_gain per octave.
            n.op = OpNoise;
            n.in[0] = nodeInput(fn, "color1", {0, 0, 0, 1});
            n.in[1] = nodeInput(fn, "color2", {1, 1, 1, 1});
            n.f[0] = plugNamed(fn, "color_invert").asBool() ? 1.0f : 0.0f;
            n.f[1] = f("range_min", 0.0f);
            n.f[2] = f("range_max", 1.0f);
            n.f[3] = f("range_bias", 0.5f);
            const int t = i("noise_type", 2);
            n.i[0] = t == 0 ? NoiseCell : t == 3 ? NoiseTurbulence : NoiseFractal;
            n.i[1] = std::max(1, i("noise_complexity", 3));
            n.i[2] = i("coord_source", 0) == 1 ? NoiseUv : NoiseObject;
            n.f[4] = 1.0f / std::max(f("noise_gain", 2.0f), 1.0f);
            n.f[5] = 2.0f;
            n.f[6] = f("distort", 0.0f);
            n.f[7] = f("distort_scale", 0.0f);
            n.f[8] = i("time_source", 0) == 2 ? f("time", 0.0f) : (i("time_source", 0) == 1 ? f("time_constant", 1.0f) : 0.0f);
            const float global = std::max(f("coord_scale_global", 10.0f), 1e-4f);
            const Vec3 sc = vec("coord_scale", {4, 4, 4}), off = vec("coord_offset", {0, 0, 0});
            n.f[9] = sc.x / global;
            n.f[10] = sc.y / global;
            n.f[11] = sc.z / global;
            n.f[12] = off.x;
            n.f[13] = off.y;
            n.f[14] = off.z;
        }
        else if (kind == "MaxonNoise")
        {
            // Redshift Maxon Noise and its twin bvNoise: every noise type, drawn by BrianVision's lookalikes
            // (device/procedural.h). The point comes from a coordinate step (scale, rotation, offset).
            n.op = OpNoise;
            n.in[0] = nodeInput(fn, "color1", {0, 0, 0, 1});
            n.in[1] = nodeInput(fn, "color2", {1, 1, 1, 1});
            const int t = i("noise_type", 13);
            n.i[0] = int32_t(NoiseMaxon + uint32_t(std::max(t, 1)));
            n.i[1] = std::max(1, int(f("octaves", 5.0f) + 0.5f));
            n.i[2] = NoiseFromInput;
            n.i[3] = i("seed", 123);
            n.f[1] = f("low_clip", 0.0f);
            n.f[2] = f("high_clip", 1.0f);
            n.f[3] = 0.5f;
            n.f[4] = f("gain", 0.5f);
            n.f[5] = f("lacunarity", 2.1f);
            // Animation: the point drifts through the noise (Global = the scene's time, Custom = Animation Time).
            const double seconds = i("animation_source", 0) == 1 ? f("animation_time", 0.0f)
                                                                 : MAnimControl::currentTime().as(MTime::kSeconds);
            n.f[8] = float(seconds) * f("animation_speed", 0.0f);
            n.f[9] = plugNamed(fn, "absolute").asBool() ? 1.0f : 0.0f;
            n.f[10] = f("brightness", 0.0f);
            n.f[11] = f("cycles", 0.0f);
            n.f[15] = f("contrast", 0.0f);
            // Frequency per cm: about 8 / global scale (fitted by eye to a Redshift render: global 1 gave
            // bumps ~0.12 cm across, global 10 ~1.2 cm). Maxon's types differ in feature size: the
            // default type (13) came out finer than Redshift's on the artist test scene's sphere
            // (8: too fine, 4.7 and 6: too big, by the user's eye), so it gets 7.
            // Box Noise: its biggest blocks came out ~0.42 cm wide at global scale 2 in Redshift (same render).
            // In UV space (coord_source 0) the features are per UV tile, not per cm: 3.5 / global
            // fitted by eye against Redshift (BSC catheter shaft, global 0.5, 2026-11-24).
            const int source = i("coord_source", 2);
            const NoiseSpace space = source == 0 ? NoiseUv : (source == 3 ? NoiseWorld : NoiseObject);
            const float base = t == 1 ? 4.8f : t == 13 ? 7.0f : 8.0f;
            const float perCm = (space == NoiseUv ? 3.5f : base) / std::max(f("coord_scale_global", 1.0f), 1e-4f);
            const Vec3 sc = vec("coord_scale", {1, 1, 1}), off = vec("coord_offset", {0, 0, 0}),
                       rot = vec("coord_rotation", {0, 0, 0});
            n.in[2].node = coordNode(name, space, {sc.x * perCm, sc.y * perCm, sc.z * perCm}, off, rot, {0, 0, 0});
            if (redshift)
                warn("Maxon Noise '" + name + "' is drawn with BrianVision's own lookalike of its type: similar, not identical.");
        }
        else if (kind == "NoiseLab" || kind == "Tissue" || kind == "SurfacePattern")
            patternNode(fn, n, kind, name);
        else if (kind == "ColorCorrection")
        {
            n.op = OpColorCorrect;
            n.in[0] = nodeInput(fn, "input");
            n.f[0] = f("gamma", 1.0f);
            n.f[1] = f("contrast", 0.5f);
            n.f[2] = f("hue", 0.0f);
            n.f[3] = f("saturation", 1.0f);
            n.f[4] = f("level", 1.0f);
        }
        else if (kind == "ColorLayer")
        {
            // Base, then each enabled layer on top (Redshift's Color Layer: up to 7).
            ShaderNode base;
            base.name = name + ".base";
            base.op = OpMath;
            base.i[0] = MathAdd;
            base.in[0] = nodeInput(fn, "base_color");
            base.in[0].value[3] = f("base_alpha", 1.0f);
            int below = addGraphNode(base);
            for (int k = 1; k <= 7; ++k)
            {
                const std::string p = "layer" + std::to_string(k) + "_";
                if (!plugNamed(fn, (p + "enable").c_str()).asBool())
                    continue;
                ShaderNode layer;
                layer.name = name + "." + p;
                layer.op = OpLayer;
                layer.in[0].node = below;
                layer.in[1] = nodeInput(fn, (p + "color").c_str());
                // Alpha times mask: both may be connected; multiply them in a maths node then.
                const NodeInput a = nodeInput(fn, (p + "alpha").c_str(), {1, 1, 1, 1});
                const NodeInput m = nodeInput(fn, (p + "mask").c_str(), {1, 1, 1, 1});
                if (a.node < 0 && m.node < 0)
                    layer.in[2].set(a.value[0] * m.value[0]);
                else
                {
                    ShaderNode mul;
                    mul.name = layer.name + "mask";
                    mul.op = OpMath;
                    mul.i[0] = MathMultiply;
                    mul.in[0] = a;
                    mul.in[1] = m;
                    layer.in[2].node = addGraphNode(mul);
                }
                layer.i[0] = std::clamp(i((p + "blend_mode").c_str(), 0), 0, 15);
                below = addGraphNode(layer);
            }
            return below;
        }
        else if (kind == "UserDataColor" || kind == "UserDataScalar" || kind == "UserDataVector" || kind == "UserDataInteger")
        {
            n.op = OpAttribute;
            n.attribute = str("attributeName");
            n.in[0] = nodeInput(fn, "default");
            n.in[1].set(1, 1, 1, 1);
            n.f[0] = 1.0f;
        }
        else if (kind == "VertexColor")
        {
            n.op = OpAttribute;
            n.attribute = str("vertexSet");
            if (n.attribute.empty())
                n.attribute = kCurrentColorSet;
            n.in[0] = nodeInput(fn, "defaultColor", {0.5f, 0.5f, 0.5f, 1});
            n.in[1] = nodeInput(fn, "colorGain", {1, 1, 1, 1});
            n.in[2] = nodeInput(fn, "colorOffset", {0, 0, 0, 0});
            n.f[0] = f("alphaGain", 1.0f);
            n.f[1] = f("alphaOffset", 0.0f);
            n.i[1] = plugNamed(fn, "alphaIsLuminance").asBool() ? 1 : 0;
        }
        else if (kind == "Jitter")
        {
            n.op = OpJitter;
            n.in[0] = nodeInput(fn, "inColor");
            n.i[0] = i("inInputID", 2);
            n.i[1] = i("inHueSeed", 123) + 7 * i("inSaturationSeed", 123) + 13 * i("inValueSeed", 123);
            n.f[0] = f("inHueVarMin", 0.0f);
            n.f[1] = f("inHueVarMax", 1.0f);
            n.f[2] = f("inSaturationVarMin", 0.0f);
            n.f[3] = f("inSaturationVarMax", 1.0f);
            n.f[4] = f("inValueVarMin", 0.0f);
            n.f[5] = f("inValueVarMax", 1.0f);
            n.f[6] = f("inFloatMin", 0.0f);
            n.f[7] = f("inFloatMax", 0.0f);
        }
        else if (kind == "FauxVolume")
        {
            // BrianVision's own: a fake glowing volume inside the object (see OpFauxVolume).
            n.op = OpFauxVolume;
            n.in[0] = nodeInput(fn, "color", {0.2f, 0.8f, 1.0f, 1});
            n.in[1] = nodeInput(fn, "densityMask", {1, 1, 1, 1});
            n.f[0] = f("density", 0.2f);
            n.f[1] = f("noiseScale", 2.0f);
            n.f[2] = f("noiseAmount", 0.0f);
            n.f[3] = float(plugNamed(fn, "maxDistance").asDouble());
            n.f[4] = f("intensity", 1.0f);
            n.i[0] = plugNamed(fn, "sameObjectOnly").asBool() ? 1 : 0;
            n.i[1] = std::clamp(i("noiseOctaves", 3), 1, 8);
            n.i[2] = i("mode", 0);
            n.i[3] = i("noiseSeed", 0);
            n.f[6] = i("inside", 1) == 1 ? 1.0f : 0.0f;
            n.f[5] = std::clamp(f("blurInside", 0.0f), 0.0f, 1.0f);
        }
        else if (kind == "Curvature")
        {
            n.op = OpCurvature;
            n.i[0] = i("mode", 2);
            n.i[1] = i("numSamples", 16);
            n.f[0] = float(plugNamed(fn, "radius").asDouble());
            n.f[1] = f("inputMin", 0.0f);
            n.f[2] = f("inputMax", 1.0f);
            n.f[3] = f("contrastVal", 1.0f);
            n.f[4] = f("contrastPivot", 0.0f);
            n.f[5] = f("bias", 0.5f);
            n.f[6] = f("gain", 0.5f);
            n.f[7] = f("outputMin", 0.0f);
            n.f[8] = f("outputMax", 1.0f);
            n.f[9] = plugNamed(fn, "clampEnable").asBool() ? 1.0f : 0.0f;
            n.f[10] = f("clampMin", 0.0f);
            n.f[11] = f("clampMax", 1.0f);
        }
        else if (kind == "TriPlanar")
        {
            n.op = OpTriPlanar;
            n.in[0] = nodeInput(fn, "imageX", {1, 0, 0, 1});
            if (plugNamed(fn, "sameImageOnEachAxis").asBool())
                n.in[1] = n.in[2] = n.in[0];
            else
            {
                n.in[1] = nodeInput(fn, "imageY", {0, 1, 0, 1});
                n.in[2] = nodeInput(fn, "imageZ", {0, 0, 1, 1});
            }
            n.f[0] = f("blendAmount", 0.1f);
            n.f[1] = f("blendCurve", 2.0f);
            // Scale: how big one repeat of the image is, in cm (bigger = larger image).
            const Vec3 sc = vec("scale", {1, 1, 1}), off = vec("offset", {0, 0, 0}), rot = vec("rotation", {0, 0, 0});
            n.f[2] = 1.0f / std::max(std::fabs(sc.x), 1e-4f);
            n.f[3] = 1.0f / std::max(std::fabs(sc.y), 1e-4f);
            n.f[4] = 1.0f / std::max(std::fabs(sc.z), 1e-4f);
            n.f[5] = off.x;
            n.f[6] = off.y;
            n.f[7] = off.z;
            n.f[8] = rot.x / 360.0f;
            n.f[9] = rot.y / 360.0f;
            n.f[10] = rot.z / 360.0f;
            n.i[1] = i("projSpaceType", 1) == 0 ? 0 : 1;
            placementTable(fn, n);
        }
        else if (kind == "UVProjection")
        {
            // Redshift's UV Projection: Color is read with the projection's coordinates.
            n.op = OpUvProjection;
            n.in[0] = nodeInput(fn, "color", {0, 0, 0, 1});
            n.in[1] = nodeInput(fn, "alpha", {1, 1, 1, 1});
            n.i[0] = std::clamp(i("proj_type", 1), 1, 5);
            n.i[1] = i("coord_space", 0) == 0 ? 0 : 1;
            if (i("coord_space", 0) == 2)
                warn("UV Projection '" + name + "': Reference Object space isn't read (object space is used).");
            const Vec3 sc = vec("coord_scale", {1, 1, 1}), off = vec("coord_offset", {0, 0, 0}), rot = vec("coord_rotate", {0, 0, 0});
            n.f[0] = 1.0f / std::max(std::fabs(sc.x), 1e-4f);
            n.f[1] = 1.0f / std::max(std::fabs(sc.y), 1e-4f);
            n.f[2] = 1.0f / std::max(std::fabs(sc.z), 1e-4f);
            n.f[3] = off.x;
            n.f[4] = off.y;
            n.f[5] = off.z;
            n.f[6] = rot.x / 360.0f;
            n.f[7] = rot.y / 360.0f;
            n.f[8] = rot.z / 360.0f;
            n.f[9] = f("angle_u", 180.0f) * 3.14159265f / 180.0f;
            n.f[10] = f("angle_v", 90.0f) * 3.14159265f / 180.0f;
            auto two = [&](const char* a, float x, float y) {
                const MPlug p = plugNamed(fn, a);
                if (p.isNull() || p.numChildren() < 2)
                    return std::make_pair(x, y);
                return std::make_pair(p.child(0).asFloat(), p.child(1).asFloat());
            };
            const auto [su, sv] = two("uv_scale", 1.0f, 1.0f);
            const auto [ou, ov] = two("uv_offset", 0.0f, 0.0f);
            n.f[11] = su;
            n.f[12] = sv;
            n.f[13] = ou;
            n.f[14] = ov;
            n.f[15] = f("uv_rotate", 0.0f) / 360.0f;
            placementTable(fn, n);
        }
        else if (kind == "Flakes")
        {
            // Redshift's Flakes: a tangent-space normal map of small tilted flakes. (Its own size and pattern
            // settings aren't measured against Redshift: cells of 0.05 cm / In Scale, Voronoi and Dots drawn alike.)
            n.op = OpFlakes;
            n.i[0] = i("inSeed", 123);
            n.i[1] = 1;
            const int space = i("inCoordinateSpace", 1);
            n.i[2] = space == 0 ? 0 : space == 2 ? 2 : 1;
            n.f[0] = (space == 2 ? 0.002f : 0.05f) / std::max(f("inScale", 1.0f), 1e-4f);
            n.f[1] = std::clamp(f("inDensity", 0.8f), 0.0f, 1.0f);
            n.f[2] = std::clamp(f("inRandomize", 0.5f), 0.0f, 1.0f);
            n.f[3] = std::clamp(f("inFlakeSize", 0.5f), 0.01f, 1.0f) * 1.7320508f; // (1 = the cell's corners)
        }
        else if (kind == "AttributeLookup")
        {
            n.op = OpAttribute;
            n.attribute = str("attributeName");
            const Vec3 c = vec("defaultColor", {1, 0, 1});
            const float sc = f("defaultScalar", 0.0f);
            n.in[0].set(c.x, c.y, c.z, sc);
            if (leafIs(src, "outScalar"))
                n.in[0].set(sc);
            n.in[1].set(1, 1, 1, 1);
            n.f[0] = 1.0f;
        }
        else if (kind == "CameraMap")
        {
            n.op = OpCameraMap;
            n.file.path = str("tex0");
            setColorSpace(n.file, str("tex0_colorSpace"));
            n.in[0] = nodeInput(fn, "offscreen_color", {0, 0, 0, 1});
        }
        else if (kind == "RaySwitch")
        {
            n.op = OpRaySwitch;
            n.in[0] = nodeInput(fn, "cameraColor", {1, 1, 1, 1});
            n.in[1] = nodeInput(fn, "cameraColorBack", {0.5f, 0.5f, 0.5f, 1});
            n.in[2] = nodeInput(fn, "reflectionColor", {1, 0, 0, 1});
            n.in[3] = nodeInput(fn, "refractionColor", {0, 1, 0, 1});
            n.in[4] = nodeInput(fn, "giColor", {0, 0, 1, 1});
            n.f[0] = plugNamed(fn, "cameraSwitchFrontBack").asBool() ? 1.0f : 0.0f;
            n.f[1] = plugNamed(fn, "reflectionSwitch").asBool() ? 1.0f : 0.0f;
            n.f[2] = plugNamed(fn, "refractionSwitch").asBool() ? 1.0f : 0.0f;
            n.f[3] = plugNamed(fn, "giSwitch").asBool() ? 1.0f : 0.0f;
            if (plugNamed(fn, "reflectionSwitchFrontBack").asBool() || plugNamed(fn, "refractionSwitchFrontBack").asBool() ||
                plugNamed(fn, "giSwitchFrontBack").asBool())
                warn("Ray switch '" + name + "': front/back colours are used for camera rays only so far.");
        }
        else if (kind == "IORToMetalTints")
        {
            // Facing colour and edge tint of a metal from its complex IOR (n, k per channel), the
            // inverse of Gulbrandsen's fit. A constant: worked out here.
            const Vec3 nI = vec("ior", {1.5f, 1.5f, 1.5f}), kI = vec("k", {0, 0, 0});
            float facing[3], edge[3];
            const float ns[3] = {nI.x, nI.y, nI.z}, ks[3] = {kI.x, kI.y, kI.z};
            for (int c = 0; c < 3; ++c)
            {
                const float nn = std::max(ns[c], 1e-3f), k = std::max(ks[c], 0.0f);
                const float r = ((nn - 1) * (nn - 1) + k * k) / ((nn + 1) * (nn + 1) + k * k);
                facing[c] = r;
                const float rs = std::sqrt(std::clamp(r, 0.0f, 0.9999f));
                const float nMin = (1 - r) / (1 + r), nMax = (1 + rs) / (1 - rs);
                edge[c] = std::clamp((nMax - nn) / std::max(nMax - nMin, 1e-6f), 0.0f, 1.0f);
            }
            n.op = OpMath;
            n.i[0] = MathAdd;
            if (leafIs(src, "edgeTint"))
                n.in[0].set(edge[0], edge[1], edge[2]);
            else
                n.in[0].set(facing[0], facing[1], facing[2]);
        }
        else if (kind == "MatCap")
        {
            n.op = OpMatCap;
            n.in[0] = nodeInput(fn, "color", {0, 0, 0, 1});
            n.in[0].value[3] = f("alpha", 1.0f);
            const float sc = f("scaling", 1.0f);
            n.f[2] = sc * f("scalingU", 1.0f);
            n.f[3] = sc * f("scalingV", 1.0f);
            n.f[8] = f("rotation", 0.0f) / 360.0f;
            n.i[1] = i("space", 1) == 0 ? 0 : 1;
        }
        else
        {
            warn("UNSUPPORTED: " + name + " (" + type + "): connected to a material, but BrianVision doesn't read " +
                 type + " nodes yet; it's left out.");
            return -1;
        }
        return addGraphNode(n);
    }

    // A node input from a plug that isn't a named attribute (array elements, ramp keys...).
    NodeInput plugInput(const MPlug& p)
    {
        NodeInput in;
        if (p.isCompound() && p.numChildren() >= 3)
            in.value = {p.child(0).asFloat(), p.child(1).asFloat(), p.child(2).asFloat(), 1.0f};
        else
        {
            const float v = p.asFloat();
            in.value = {v, v, v, v};
        }
        if (const int split = perChannelNode(p); split >= 0)
        {
            in.node = split;
            return in;
        }
        const MPlug src = sourceOf(p);
        if (!src.isNull())
        {
            in.node = graphNode(src);
            in.component = in.node >= 0 ? componentOf(src) : 0u;
        }
        return in;
    }

    // An attribute's own long name (no array indices or parents), e.g. "color" for inputs[2].color.
    static std::string leafName(const MPlug& p)
    {
        return MFnAttribute(p.attribute()).name().asChar();
    }

    static bool leafIs(const MPlug& p, const char* name)
    {
        const MPlug q = p.isChild() ? p.parent() : p;
        return q.partialName(false, false, false, false, false, true) == name;
    }

    void readFloat(const MFnDependencyNode& fn, std::initializer_list<const char*> names, float& value,
                   TextureRef* tex = nullptr)
    {
        const MPlug p = firstPlug(fn, names);
        if (p.isNull())
            return;
        value = p.asFloat();
        if (tex)
            texture(p, *tex);
    }

    void readColor(const MFnDependencyNode& fn, std::initializer_list<const char*> names, Vec3& value,
                   TextureRef* tex = nullptr)
    {
        const MPlug p = firstPlug(fn, names);
        if (p.isNull())
            return;
        value = plugColor(p, value);
        if (tex)
            texture(p, *tex);
    }

    // Reads a material by attribute names: bvStandardMaterial (Redshift-style names), and,
    // as a convenience, Redshift Standard Material, Maya standardSurface and lambert/blinn/phong.
    Material material(const MObject& shader)
    {
        MFnDependencyNode fn(shader);
        Material m;
        m.name = fn.name().asChar();
        const std::string type = fn.typeName().asChar();
        const std::string kind = (type.rfind("bv", 0) == 0 || type.rfind("Redshift", 0) == 0) ? stripPrefix(type) : "";
        if (kind == "Incandescent" || kind == "MaterialBlender" || kind == "Sprite" || kind == "RaySwitch" ||
            type == "surfaceShader")
            return specialMaterial(fn, type, kind);
        if (kind == "StoreColorToAOV" || kind == "StoreScalarToAOV" || kind == "StoreIntegerToAOV")
            return storeToAov(fn, kind);
        if (kind == "ShaderSwitch")
            return shaderSwitch(fn);
        if (kind == "AddShader")
            return addShader(fn);
        // A texture or utility plugged straight into the shading group (noise, ramp, file, AO... into Surface Shader):
        // its colour glows as is, as a Surface Shader would show it. On purpose, so no warning.
        if (!isMaterialType(type))
        {
            MPlug out = plugNamed(fn, "outColor");
            if (out.isNull())
                out = firstPlug(fn, {"out", "outValue", "outAlpha", "outFloat", "outScalar"});
            const int node = out.isNull() ? -1 : graphNode(out);
            if (node >= 0)
            {
                m.baseColor = {0, 0, 0};
                m.baseWeight = 0.0f;
                m.specularWeight = 0.0f;
                m.emissionWeight = 1.0f;
                m.emissionColor = {1, 1, 1};
                m.emissionColorTexture.node = node;
                m.emissionColorTexture.component = componentOf(out);
                return m;
            }
        }
        if (type == "RedshiftMaterial")
            return redshiftClassicMaterial(fn);
        // (bv twins of Redshift's materials have the same attributes: read the same way.)
        if (kind == "SubSurfaceScatter")
            return redshiftSubSurfaceScatter(fn);
        if (kind == "Skin")
            return redshiftSkin(fn);
        if (kind == "Architectural")
            return redshiftArchitectural(fn);
        if (kind == "CarPaint")
            return redshiftCarPaint(fn);
        if (kind == "ToonMaterial")
            return redshiftToon(fn);
        if (kind == "MatteShadowCatcher")
            return redshiftShadowCatcher(fn);
        if (type == "bvHairMaterial" || type == "RedshiftPrincipledHair")
            return hairMaterial(fn);
        if (type == "RedshiftHair")
            return redshiftClassicHair(fn);
        if (type == "hairPhysicalShader")
            return mayaHairPhysical(fn);

        readColor(fn, {"base_color", "baseColor", "color"}, m.baseColor, &m.baseColorTexture);
        readFloat(fn, {"base_color_weight", "base"}, m.baseWeight);
        // (No Diffuse Model attribute: Maya's standardSurface / OpenPBR, whose diffuse roughness is EON.)
        m.diffuseRoughness = diffuseRoughness(fn, plugNamed(fn, "diffuse_model").isNull() ? 2 : plugNamed(fn, "diffuse_model").asInt());
        readFloat(fn, {"metalness"}, m.metalness, &m.metalnessTexture);

        readColor(fn, {"refl_color", "specularColor"}, m.specularColor, &m.specularColorTexture);
        readFloat(fn, {"refl_weight", "specular"}, m.specularWeight);
        readFloat(fn, {"refl_roughness", "specularRoughness"}, m.specularRoughness, &m.specularRoughnessTexture);
        readFloat(fn, {"refl_ior", "specularIOR"}, m.specularIor);
        readFloat(fn, {"refl_aniso", "specularAnisotropy"}, m.specularAnisotropy, &m.specularAnisotropyTexture);
        readFloat(fn, {"refl_aniso_rotation", "specularRotation"}, m.specularRotation);

        readFloat(fn, {"thinfilm_weight"}, m.thinFilmWeight);
        if (plugNamed(fn, "thinfilm_weight").isNull() && !plugNamed(fn, "thinfilm_thickness").isNull())
            m.thinFilmWeight = 1.0f; // Redshift (and ours): the film is on when its thickness is above 0
        readFloat(fn, {"thinfilm_thickness", "thinFilmThickness"}, m.thinFilmThickness, &m.thinFilmThicknessTexture);
        readFloat(fn, {"thinfilm_ior", "thinFilmIOR"}, m.thinFilmIor);
        if (type == "standardSurface" && m.thinFilmThickness > 0.0f)
            m.thinFilmWeight = 1.0f; // standardSurface turns the film on by thickness alone
        if (m.thinFilmThickness <= 0.0f && !m.thinFilmThicknessTexture.connected())
            m.thinFilmWeight = 0.0f;

        readColor(fn, {"refr_color", "transmissionColor"}, m.transmissionColor, &m.transmissionColorTexture);
        readFloat(fn, {"refr_weight", "transmission"}, m.transmissionWeight);
        readFloat(fn, {"ss_depth", "transmissionDepth"}, m.transmissionDepth); // Redshift: Transmission > Depth
        {
            // Redshift Standard Material: refraction's own roughness.
            const MPlug rr = plugNamed(fn, "refr_roughness");
            if (!rr.isNull() && m.transmissionWeight > 0.0f)
                m.transmissionRoughness = rr.asFloat();
        }

        readFloat(fn, {"ms_amount", "subsurface"}, m.subsurfaceWeight, &m.subsurfaceWeightTexture);
        readColor(fn, {"ms_color", "subsurfaceColor"}, m.subsurfaceColor, &m.subsurfaceColorTexture);
        readColor(fn, {"ms_radius", "subsurfaceRadius"}, m.subsurfaceRadius);
        readFloat(fn, {"ms_radius_scale", "subsurfaceScale"}, m.subsurfaceScale);
        {
            // Converted from Redshift's classic subsurface (brianvision/convert.py): rs_classic_sss 1 = the
            // classic Material's, 2 = the SubSurfaceScatter shader's (spreads twice as far), 3 = the Skin
            // shader's (radii per channel already mixed from its layers, kSkinWider); ms_mode 0 / 1 =
            // its Point-Based / Ray-Traced mode. Rendered as the originals are (Render Settings > Optimize >
            // Classic Redshift SSS).
            const MPlug classic = plugNamed(fn, "rs_classic_sss");
            if (!classic.isNull() && classic.asInt() > 0 && (m.subsurfaceWeight > 0.0f || m.subsurfaceWeightTexture.connected()))
            {
                const int mode = classicSssMode();
                if (mode == 0)
                {
                    m.subsurfaceWeight = 0.0f;
                    m.subsurfaceWeightTexture = TextureRef{};
                }
                else
                {
                    m.subsurfaceScale *= classicSssScale(mode, plugNamed(fn, "ms_mode").asInt(), classic.asInt() == 3 ? kSkinWider : classic.asInt() == 2 ? 2.0f : 1.0f);
                    m.subsurfaceSpread = mode == 1;
                }
            }
        }

        readColor(fn, {"sheen_color", "sheenColor"}, m.sheenColor, &m.sheenColorTexture);
        readFloat(fn, {"sheen_weight", "sheen"}, m.sheenWeight);
        readFloat(fn, {"sheen_roughness", "sheenRoughness"}, m.sheenRoughness);

        readColor(fn, {"coat_color", "coatColor"}, m.coatColor);
        readFloat(fn, {"coat_weight", "coat"}, m.coatWeight, &m.coatWeightTexture);
        readFloat(fn, {"coat_roughness", "coatRoughness"}, m.coatRoughness, &m.coatRoughnessTexture);
        readFloat(fn, {"coat_ior", "coatIOR"}, m.coatIor);

        readColor(fn, {"emission_color", "emissionColor"}, m.emissionColor, &m.emissionColorTexture);
        readFloat(fn, {"emission_weight", "emission"}, m.emissionWeight);
        if (type == "lambert" || type == "blinn" || type == "phong" || type == "phongE")
        {
            readColor(fn, {"incandescence"}, m.emissionColor);
            if (m.emissionColor.x + m.emissionColor.y + m.emissionColor.z > 0.0f)
                m.emissionWeight = 1.0f;
            if (type == "lambert")
                m.specularWeight = 0.0f;
            const MPlug d = plugNamed(fn, "diffuse");
            if (!d.isNull())
                m.baseWeight = d.asFloat();
        }

        readFloat(fn, {"opacity"}, m.opacity, &m.opacityTexture);
        {
            // Redshift's opacity is a colour; BrianVision's cutout uses its brightness.
            const MPlug oc = plugNamed(fn, "opacity_color");
            if (!oc.isNull() && plugNamed(fn, "opacity").isNull())
            {
                const Vec3 c = plugColor(oc, {1, 1, 1});
                m.opacity = (c.x + c.y + c.z) / 3.0f;
                texture(oc, m.opacityTexture);
            }
        }

        const MPlug nm = plugNamed(fn, "normal_map");
        if (!nm.isNull())
            texture(nm, m.normalMap);
        readFloat(fn, {"normal_map_strength"}, m.normalMapStrength);
        const MPlug flip = plugNamed(fn, "normal_map_flip_y");
        if (!flip.isNull())
            m.normalMapFlipY = flip.asBool();
        const MPlug bump = plugNamed(fn, "bump_map");
        if (!bump.isNull())
            texture(bump, m.bumpMap);
        readFloat(fn, {"bump_height"}, m.bumpHeight);
        bumpInput(fn, m);

        // Redshift's "Glossiness to Roughness" switches: the value given is glossiness.
        auto glossy = [&](const char* flag, float& roughness) {
            const MPlug p = plugNamed(fn, flag);
            if (!p.isNull() && p.asBool())
                roughness = 1.0f - roughness;
        };
        glossy("refl_isGlossiness", m.specularRoughness);
        glossy("sheen_isGlossiness", m.sheenRoughness);
        glossy("coat_isGlossiness", m.coatRoughness);

        const MPlug thin = firstPlug(fn, {"refr_thin_walled", "thinWalled"});
        if (!thin.isNull())
            m.thinWalled = thin.asBool();
        // Redshift match: on for Redshift's own materials; a checkbox on ours (off by default).
        if (type.rfind("Redshift", 0) == 0)
            m.rsTransmission = m.rsMetalness = true;
        else
        {
            const MPlug rt = plugNamed(fn, "rs_match_refraction"), rm = plugNamed(fn, "rs_match_metalness");
            m.rsTransmission = !rt.isNull() && rt.asBool();
            m.rsMetalness = !rm.isNull() && rm.asBool();
            // Converted from Redshift's classic Material (see brianvision/convert.py).
            readColor(fn, {"rs_coat_reflection_tint"}, m.coatTint);
            const MPlug beck = plugNamed(fn, "rs_beckmann");
            if (!beck.isNull() && beck.asBool())
                m.beckmann = m.coatBeckmann = true;
            const MPlug ash = plugNamed(fn, "rs_ashikhmin");
            if (!ash.isNull() && ash.asBool())
                m.ashikhmin = true;
        }

        if (type != "bvStandardMaterial" && type != "standardSurface" && type != "lambert" && type != "blinn" &&
            type != "phong" && type != "phongE" && type.rfind("Redshift", 0) != 0)
            warn("UNSUPPORTED: " + m.name + " (" + type + "): BrianVision doesn't know this material; only its basic colours are read.");
        return m;
    }

    // A bump node plugged into the material's bump input (ours and Redshift's: bump_input;
    // Maya's own materials: normalCamera). Maya bump2d and Redshift Bump Map are read.
    // What a bump input adds up to: height maps (each a connection and how many cm one unit of it
    // is) and tangent-space normal maps (any number: their tilts are added, see bumpFrom).
    struct HeightTerm
    {
        MPlug plug;              // the height (a connection)
        float cm = 0.0f;         // how many cm one unit of it is
        std::vector<MPlug> masks; // Bump Blender weights driven by a texture: multiplied in per pixel
    };
    struct NormalTerm
    {
        TextureRef map;           // the normal map (a plain file or a graph node), raw colours
        float strength = 1.0f;    // its strength x the Bump Blender weights above it
        bool flipY = false;
        bool world = false;       // Round Corners: a world-space normal from a shader node (only alone)
        std::vector<MPlug> masks; // Bump Blender weights driven by a texture
        std::string name;
    };
    struct BumpTerms
    {
        std::vector<HeightTerm> heights;
        std::vector<NormalTerm> normals;
    };

    // Collects the bump network feeding a bump input: bump2d, Redshift Bump Map, (Redshift's / our)
    // Normal Map, and Bump Blender (weighted sums of the others).
    void bumpTerms(const MPlug& src, float weight, BumpTerms& t, const std::vector<MPlug>& masks = {})
    {
        MFnDependencyNode b(src.node());
        const std::string type = b.typeName().asChar();
        const std::string name = b.name().asChar();
        const std::string kind = stripPrefix(type);
        auto normalMap = [&](const MPlug& texSrc, float strength, bool flipY) {
            if (!t.normals.empty() && t.normals[0].world)
            {
                warn("'" + name + "': Round Corners and a normal map on one material: only the first is used.");
                return;
            }
            TextureRef ref;
            if (texSrc.isNull() || !texture(texSrc, ref))
                return;
            ref.colorSpace = ColorSpace::Raw;
            t.normals.push_back({ref, strength, flipY, false, masks, name});
        };
        if (type == "bump2d" || kind == "BumpMap")
        {
            const bool maya = type == "bump2d";
            // Redshift's / our Bump Map: Enabled off = no bump from it.
            if (const MPlug inuse = plugNamed(b, "inuse"); !maya && !inuse.isNull() && !inuse.asBool())
                return;
            const int mode = plugNamed(b, maya ? "bumpInterp" : "inputType").asInt();
            float amount = plugNamed(b, maya ? "bumpDepth" : "scale").asFloat();
            if (!maya && mode == 0)
            {
                // Change Range (heights): old min..max becomes new min..max. A bump only sees slopes, so the
                // shift drops out and what is left is the stretch. (By the attribute names; not measured
                // against Redshift. The defaults 0..1 -> 0..1 change nothing.)
                const float oldSpan = plugNamed(b, "oldrange_max").asFloat() - plugNamed(b, "oldrange_min").asFloat();
                const float newSpan = plugNamed(b, "newrange_max").asFloat() - plugNamed(b, "newrange_min").asFloat();
                if (std::abs(oldSpan) > 1e-6f)
                    amount *= newSpan / oldSpan;
            }
            const MPlug in = plugNamed(b, maya ? "bumpValue" : "input");
            if (!maya && !sourceOf(in).isNull())
            {
                // A Redshift Bump Map fed by a Maxon Noise in UV space comes out far stronger in
                // Redshift than its height in cm would give: x20 fitted by eye against a Redshift
                // render (BSC catheter shaft, scale 0.01, 2026-11-24). To measure properly.
                // (That fit was made when a Redshift Bump Map's height was read 10x too small; x2 keeps its result.)
                MFnDependencyNode srcFn(sourceOf(in).node());
                if ((srcFn.typeName() == "RedshiftMaxonNoise" || srcFn.typeName() == "bvNoise") &&
                    plugNamed(srcFn, "coord_source").asInt() == 0)
                    amount *= 2.0f;
            }
            if (mode == 0)
            {
                // Height. Maya's bump2d: bump depth 1 = 0.1 cm of height for a 0..1 map (BrianVision's default).
                // Redshift Bump Map: height scale 1 = 1 cm. Measured 2026-11-29 (scratchpad calib/: a sawtooth
                // ramp climbing 1 per cm under a 45-degree light): Redshift's shading gives slopes of exactly
                // 0.100 and 0.500 at scales 0.1 and 0.5.
                if (!sourceOf(in).isNull())
                    t.heights.push_back({in, amount * (maya ? 0.1f : 1.0f) * weight, masks});
            }
            else if (mode == 1)
                normalMap(in, amount * weight, !maya && plugNamed(b, "flipY").asBool());
            else
                warn("'" + name + "': object-space normal maps aren't supported yet (use tangent space).");
        }
        else if (kind == "NormalMap")
        {
            if (!t.normals.empty() && t.normals[0].world)
            {
                warn("'" + name + "': Round Corners and a normal map on one material: only the first is used.");
                return;
            }
            TextureRef ref;
            ref.path = plugNamed(b, "tex0").asString().asChar();
            if (ref.path.empty())
                return;
            ref.colorSpace = ColorSpace::Raw;
            const MPlug rep = plugNamed(b, "repeats");
            if (!rep.isNull() && rep.numChildren() >= 2)
                ref.uvScale = {rep.child(0).asFloat(), rep.child(1).asFloat()};
            t.normals.push_back({ref, plugNamed(b, "scale").asFloat() * weight, plugNamed(b, "flipY").asBool(), false,
                                 masks, name});
        }
        else if (kind == "RoundCorners")
        {
            // Redshift's Round Corners: a world-space normal made by tracing (OpRoundCorners). Taken as
            // the material's one normal input; height bumps from a Bump Blender still go on top.
            if (!t.normals.empty())
            {
                warn("'" + name + "': Round Corners and a normal map on one material: only the first is used.");
                return;
            }
            ShaderNode n;
            n.name = name;
            n.op = OpRoundCorners;
            n.f[0] = float(plugNamed(b, "radius").asDouble());
            n.i[0] = std::clamp(plugNamed(b, "numSamples").asInt(), 1, 64);
            n.i[1] = plugNamed(b, "sameObjectOnly").asBool() ? 1 : 0;
            // Min Edge Angle (bvRoundCorners only; Redshift's node rounds every edge): degrees.
            if (const MPlug angle = plugNamed(b, "minEdgeAngle"); !angle.isNull())
                n.f[5] = std::clamp(angle.asFloat(), 0.0f, 179.0f);
            // The tilt's falloff is fixed in OpRoundCorners (measured against Redshift 2026-12-16). BV_ROUND_SCALE:
            // test knob.
            if (const char* e = std::getenv("BV_ROUND_SCALE"))
                n.f[0] *= float(std::atof(e));
            NormalTerm world;
            world.map.node = addGraphNode(n);
            world.map.component = 0;
            world.strength = std::clamp(weight, 0.0f, 1.0f);
            world.world = true;
            world.name = name;
            t.normals.push_back(world);
        }
        else if (kind == "BumpBlender")
        {
            if (plugNamed(b, "additive").asBool())
                warn("Bump blender '" + name + "': additive mode is drawn as a plain weighted sum.");
            const MPlug base = sourceOf(plugNamed(b, "baseInput"));
            if (!base.isNull())
                bumpTerms(base, weight, t, masks);
            for (int k = 0; k < 3; ++k)
            {
                const MPlug in = sourceOf(plugNamed(b, ("bumpInput" + std::to_string(k)).c_str()));
                if (in.isNull())
                    continue;
                const MPlug weightPlug = plugNamed(b, ("bumpWeight" + std::to_string(k)).c_str());
                const MPlug weightSource = sourceOf(weightPlug);
                if (!weightSource.isNull())
                {
                    // A texture-driven weight: the layer shows where the texture says (per pixel).
                    std::vector<MPlug> more = masks;
                    more.push_back(weightSource);
                    bumpTerms(in, weight, t, more);
                }
                else if (const float w = weightPlug.asFloat(); w != 0.0f)
                    bumpTerms(in, weight * w, t, masks);
            }
        }
        else
            warn("UNSUPPORTED: " + name + " (" + type + "): plugged into a bump input, which takes bump2d, a Bump Map, a "
                 "Normal Map, Round Corners or a Bump Blender; no bump.");
    }

    // A bump node plugged into the material's bump input (ours and Redshift's: bump_input;
    // Maya's own materials: normalCamera).
    void bumpInput(const MFnDependencyNode& fn, Material& m)
    {
        bumpFrom(sourceOf(firstPlug(fn, {"bump_input", "normalCamera"})), m);
    }

    // The bump (or normal map) a bump node's output gives, as the material's bump / normal map.
    void bumpFrom(const MPlug& src, Material& m)
    {
        if (src.isNull())
            return;
        BumpTerms t;
        bumpTerms(src, 1.0f, t);
        if (t.normals.size() == 1 && t.normals[0].masks.empty())
        {
            m.normalMap = t.normals[0].map;
            m.normalMapStrength = t.normals[0].strength;
            m.normalMapFlipY = t.normals[0].flipY;
            m.normalMapWorld = t.normals[0].world;
        }
        else if (!t.normals.empty())
            combineNormalMaps(t.normals, m);
        if (t.heights.empty())
            return;
        if (t.heights.size() == 1 && t.heights[0].masks.empty())
        {
            TextureRef ref;
            if (texture(t.heights[0].plug, ref))
            {
                m.bumpMap = ref;
                m.bumpHeight = t.heights[0].cm;
            }
            return;
        }
        // Several height maps, or masked ones: their weighted sum, as shader nodes (heights in cm).
        int sum = -1;
        for (const HeightTerm& h : t.heights)
        {
            const MPlug s = sourceOf(h.plug);
            ShaderNode mul;
            mul.name = std::string(MFnDependencyNode(s.node()).name().asChar()) + ".bumpHeight";
            mul.op = OpMath;
            mul.i[0] = MathMultiply;
            mul.in[0].node = graphNode(s);
            if (mul.in[0].node < 0)
                continue;
            mul.in[0].component = componentOf(s);
            mul.in[1].set(h.cm);
            int term = addGraphNode(mul);
            for (const MPlug& mask : h.masks)
            {
                ShaderNode masked;
                masked.name = mul.name + "*" + MFnDependencyNode(mask.node()).name().asChar();
                masked.op = OpMath;
                masked.i[0] = MathMultiply;
                masked.in[0].node = term;
                masked.in[1].node = graphNode(mask);
                if (masked.in[1].node < 0)
                    continue;
                masked.in[1].component = componentOf(mask);
                term = addGraphNode(masked);
            }
            if (sum >= 0)
            {
                ShaderNode add;
                add.name = mul.name + "+";
                add.op = OpMath;
                add.i[0] = MathAdd;
                add.in[0].node = sum;
                add.in[1].node = term;
                term = addGraphNode(add);
            }
            sum = term;
        }
        if (sum >= 0)
        {
            m.bumpMap = TextureRef{};
            m.bumpMap.node = sum;
            m.bumpMap.component = 1;
            m.bumpHeight = 1.0f;
        }
    }

    // A material's normal map as a graph input: its node, or (a plain file) a file node with raw colours and its tiling.
    NodeInput normalMapInput(const TextureRef& map, const std::string& name)
    {
        NodeInput in;
        if (map.node >= 0)
        {
            in.node = map.node;
            in.component = map.component;
            return in;
        }
        ShaderNode file;
        file.name = name + ".normalMap";
        file.op = OpFile;
        file.file.path = map.path;
        file.file.colorSpace = ColorSpace::Raw;
        file.f = {map.uvScale.x, map.uvScale.y, map.uvOffset.x, map.uvOffset.y, 0, 0, 1, 0};
        file.in[0].set(1, 1, 1, 1);
        file.in[2].set(1, 1, 1, 1);
        in.node = addGraphNode(file);
        in.component = 0;
        return in;
    }

    // Several tangent-space normal maps (a Bump Blender's layers), or one under a textured blender weight: one
    // normal-map graph. Each map's tilt (x / z, y / z of its normal) is scaled by its strength and weights and
    // added; the sum (sx, sy, 1) goes out encoded as a normal map (the shading normalises it).
    void combineNormalMaps(const std::vector<NormalTerm>& terms, Material& m)
    {
        auto math = [&](const std::string& name, uint32_t op, NodeInput a, NodeInput b) {
            ShaderNode n;
            n.name = name;
            n.op = OpMath;
            n.i[0] = int32_t(op);
            n.in[0] = a;
            n.in[1] = b;
            return addGraphNode(n);
        };
        auto node = [](int index, uint32_t component = 0) {
            NodeInput in;
            in.node = index;
            in.component = component;
            return in;
        };
        auto value = [](float r, float g, float b, float a) {
            NodeInput in;
            in.set(r, g, b, a);
            return in;
        };
        int sum = -1;
        for (const NormalTerm& term : terms)
        {
            if (term.world)
                continue; // (Round Corners is never combined: bumpTerms keeps it alone)
            int map = term.map.node;
            uint32_t component = term.map.component;
            if (map < 0)
            {
                // A plain file: as a file node in the graph (raw colours, its tiling).
                ShaderNode file;
                file.name = term.name + ".normalMap";
                file.op = OpFile;
                file.file.path = term.map.path;
                file.file.colorSpace = ColorSpace::Raw;
                file.f = {term.map.uvScale.x, term.map.uvScale.y, term.map.uvOffset.x, term.map.uvOffset.y, 0, 0, 1, 0};
                file.in[0].set(1, 1, 1, 1);
                file.in[2].set(1, 1, 1, 1);
                map = addGraphNode(file);
                component = 0;
            }
            const std::string base = term.name + ".tilt";
            // v = colour x 2 - 1 (y flipped if asked); tilt = v / v.z, x strength (z dropped).
            const int twice = math(base + ".x2", MathMultiply, node(map, component), value(2, 2, 2, 0));
            const int v = math(base + ".v", MathAdd, node(twice), value(-1, -1, -1, 0));
            int signedV = v;
            if (term.flipY)
                signedV = math(base + ".flipY", MathMultiply, node(v), value(1, -1, 1, 0));
            const int tilt = math(base + ".slope", MathDivide, node(signedV), node(signedV, 3));
            int scaled = math(base + ".strength", MathMultiply, node(tilt), value(term.strength, term.strength, 0, 0));
            for (const MPlug& mask : term.masks)
            {
                const int w = graphNode(mask);
                if (w >= 0)
                    scaled = math(base + ".mask", MathMultiply, node(scaled), node(w, componentOf(mask)));
            }
            sum = sum < 0 ? scaled : math(base + ".sum", MathAdd, node(sum), node(scaled));
        }
        if (sum < 0)
            return;
        // (sx, sy, 1) encoded: x 0.5 + 0.5.
        const int withZ = math("normalMaps.z", MathAdd, node(sum), value(0, 0, 1, 1));
        const int half = math("normalMaps.half", MathMultiply, node(withZ), value(0.5f, 0.5f, 0.5f, 1));
        const int encoded = math("normalMaps.encode", MathAdd, node(half), value(0.5f, 0.5f, 0.5f, 0));
        m.normalMap = TextureRef{};
        m.normalMap.node = encoded;
        m.normalMap.component = 0;
        m.normalMap.colorSpace = ColorSpace::Raw;
        m.normalMapStrength = 1.0f;
        m.normalMapFlipY = false;
        m.normalMapWorld = false;
    }

    // A metal given as a complex IOR (n, k) per channel -> our F82-tint metal: the colour straight on
    // (F0) and the edge tint that makes the reflection at 82 degrees match the real metal's.
    static void metalFromNk(const float n[3], const float k[3], Vec3& f0Out, Vec3& tintOut)
    {
        auto conductor = [](float nn, float kk, float c) {
            const float n2 = nn * nn, k2 = kk * kk, c2 = c * c, s2 = 1.0f - c2;
            const float t0 = n2 - k2 - s2;
            const float a2b2 = std::sqrt(std::max(t0 * t0 + 4.0f * n2 * k2, 0.0f));
            const float t1 = a2b2 + c2;
            const float a = std::sqrt(std::max(0.5f * (a2b2 + t0), 0.0f));
            const float t2 = 2.0f * c * a;
            const float rs = (t1 - t2) / std::max(t1 + t2, 1e-9f);
            const float t3 = c2 * a2b2 + s2 * s2;
            const float t4 = t2 * s2;
            const float rp = rs * (t3 - t4) / std::max(t3 + t4, 1e-9f);
            return 0.5f * (rp + rs);
        };
        float f0[3], tint[3];
        for (int c = 0; c < 3; ++c)
        {
            const float nn = std::max(n[c], 1e-3f), kk = std::max(k[c], 0.0f);
            f0[c] = ((nn - 1) * (nn - 1) + kk * kk) / ((nn + 1) * (nn + 1) + kk * kk);
            const float muBar = 1.0f / 7.0f;
            const float schlick = f0[c] + (1.0f - f0[c]) * std::pow(1.0f - muBar, 5.0f);
            tint[c] = std::clamp(conductor(nn, kk, muBar) / std::max(schlick, 1e-6f), 0.0f, 1.0f);
        }
        f0Out = {f0[0], f0[1], f0[2]};
        tintOut = {tint[0], tint[1], tint[2]};
    }

    // A file name with its frame number (the last run of digits in the name) replaced by `frame`,
    // zero-padded to the same width: plate.0001.exr + 12 -> plate.0012.exr.
    static std::string withFrameNumber(const std::string& path, int frame)
    {
        const size_t slash = path.find_last_of("/\\");
        const size_t start = slash == std::string::npos ? 0 : slash + 1;
        size_t end = path.size();
        while (end > start && !std::isdigit(static_cast<unsigned char>(path[end - 1])))
            --end;
        size_t begin = end;
        while (begin > start && std::isdigit(static_cast<unsigned char>(path[begin - 1])))
            --begin;
        if (begin == end)
            return path; // no number to replace
        std::string number = std::to_string(std::max(frame, 0));
        if (number.size() < end - begin)
            number.insert(0, end - begin - number.size(), '0');
        return path.substr(0, begin) + number + path.substr(end);
    }

    // Gulbrandsen 2014 ("Artist friendly metallic Fresnel"): reflectivity r and edge tint g -> n, k.
    static void gulbrandsenNk(float r, float g, float& n, float& k)
    {
        r = std::clamp(r, 0.0f, 0.99f);
        g = std::clamp(g, 0.0f, 1.0f);
        const float sr = std::sqrt(r);
        n = g * (1.0f - r) / (1.0f + r) + (1.0f - g) * (1.0f + sr) / (1.0f - sr);
        k = std::sqrt(std::max((r * (n + 1.0f) * (n + 1.0f) - (n - 1.0f) * (n - 1.0f)) / (1.0f - r), 0.0f));
    }

    // Render Settings > Optimize > Classic Redshift SSS, for Redshift's classic subsurface (classic
    // Material and the SubSurfaceScatter shader): 0 drawn as diffuse, 1 like Redshift (light spreads
    // along the surface), 2 random walk. BV_RS_SSS_DIFFUSE=1 / BV_RS_SSS_MODE=n override it (tests).
    static int classicSssMode()
    {
        const char* env = std::getenv("BV_RS_SSS_DIFFUSE");
        int mode = env && env[0] == '1' ? 0 : 1;
        MSelectionList globals;
        MPlug choice;
        if (mode && globals.add("bvRenderGlobals.rsClassicSubsurface") == MS::kSuccess && globals.getPlug(0, choice) == MS::kSuccess)
            mode = std::clamp(choice.asInt(), 0, 2);
        if (const char* test = std::getenv("BV_RS_SSS_MODE"))
            mode = std::clamp(std::atoi(test), 0, 2);
        return mode;
    }

    // Redshift's classic radius -> ours (see the measurements in redshiftClassicMaterial):
    // like-Redshift spread 0.17 (Redshift Point-Based, rsMode 0) / 0.21 (Ray-Traced), random walk 0.1.
    // wider: Redshift's SubSurfaceScatter shader spreads twice as far as the classic Material at the
    // same colour and radius (measured, see redshiftSubSurfaceScatter): 2 there.
    static float classicSssScale(int mode, int rsMode, float wider = 1.0f)
    {
        // kSssWider (2026-11-30): the spread mode now also probes along the surface (the renderer's sssSideProbes
        // bit 1), and its width is 2.3 x the slab fit: fitted to an artist's back-lit test scene rendered in
        // Redshift (rims and edges within ~10%); the slab shadow edge, seams and back-lit sheets still fit.
        // The renderer's sssSpreadRatio (1 / 2.3) goes with it.
        const float kSssWider = 2.3f;
        float scale = (mode == 1 ? (rsMode == 0 ? 0.17f : 0.21f) * kSssWider : 0.1f) * wider;
        if (const char* k = std::getenv("BV_RS_SSS_SCALE"))
            scale = float(std::atof(k));
        return scale;
    }

    // Redshift's SubSurfaceScatter shader (its older skin shader): Sub Surface Colour = the overall
    // colour, Scatter Colour x Scatter Radius x Scale = how far each channel travels (as the classic
    // Material's layer colour x radius), Diffuse Amount mixes in plain diffuse, one reflection layer
    // (Reflectivity, Gloss = 1 - roughness, Beckmann by default, Fresnel from the IOR or from the
    // 0-degree reflectivity).
    Material redshiftSubSurfaceScatter(const MFnDependencyNode& fn)
    {
        Material m;
        m.name = fn.name().asChar();
        auto colour = [&](const char* name, Vec3 fallback) { return plugColor(plugNamed(fn, name), fallback); };
        auto value = [&](const char* name, float fallback) { return plugFloat(plugNamed(fn, name), fallback); };
        auto on = [&](const char* name) { return plugNamed(fn, name).asBool(); };
        readColor(fn, {"sub_surface_color"}, m.baseColor, &m.baseColorTexture);
        m.baseWeight = 1.0f;

        // Reflection.
        readColor(fn, {"refl_color"}, m.specularColor, &m.specularColorTexture);
        readFloat(fn, {"reflectivity"}, m.specularWeight);
        m.specularRoughness = std::clamp(1.0f - value("refl_gloss", 1.0f), 0.0f, 1.0f);
        m.beckmann = plugNamed(fn, "refl_brdf").asInt() == 0;
        m.ashikhmin = plugNamed(fn, "refl_brdf").asInt() == 2;
        m.skipInsideReflections = on("skip_inside_refl");
        const float ior = std::max(value("ior", 1.3f), 1.0001f);
        if (!on("enableFresnel"))
        {
            m.specularIor = 40.0f; // (Fresnel off: about the same reflection at every angle)
            warn("Material '" + m.name + "': reflection without Fresnel is drawn as a very high IOR.");
        }
        else if (on("refl_fresnel_useior"))
            m.specularIor = ior;
        else
        {
            // 0-degree reflectivity -> the IOR with that reflection straight on (90 degrees / curve not read).
            const float f0 = std::clamp(value("refl_fresnel_0_degree_refl", 0.2f), 0.0f, 0.95f);
            const float s = std::sqrt(f0);
            m.specularIor = std::max((1.0f + s) / std::max(1.0f - s, 1e-3f), 1.0001f);
        }

        // Subsurface.
        const float diffuseAmount = std::clamp(value("diffuse_amount", 0.0f), 0.0f, 1.0f);
        const int mode = classicSssMode();
        if (mode == 0)
            warn("Material '" + m.name + "': Redshift subsurface drawn as diffuse (Render Settings > Optimize > Classic "
                 "Redshift SSS is off).");
        else if (diffuseAmount < 1.0f || !sourceOf(plugNamed(fn, "diffuse_amount")).isNull())
        {
            m.subsurfaceWeight = 1.0f - diffuseAmount;
            // A texture on Diffuse Amount (a mask of where the tissue is matte): subsurface weight = 1 - it.
            if (const MPlug src = sourceOf(plugNamed(fn, "diffuse_amount")); !src.isNull())
            {
                ShaderNode rev;
                rev.name = m.name + ".sssWeight";
                rev.op = OpMath;
                rev.i[0] = MathReverse;
                rev.in[0].node = graphNode(src);
                rev.in[0].component = componentOf(src);
                if (rev.in[0].node >= 0)
                {
                    m.subsurfaceWeightTexture.node = addGraphNode(rev);
                    m.subsurfaceWeight = 1.0f;
                }
                else
                    warn("Material '" + m.name + "': the texture on Diffuse Amount couldn't be read (its plain value is used).");
            }
            m.subsurfaceColor = m.baseColor;
            m.subsurfaceColorTexture = m.baseColorTexture;
            const Vec3 sc = colour("scatter_color", {0.5f, 0.5f, 0.5f});
            float radius = value("scatter_radius", 2.0f);
            if (!sourceOf(plugNamed(fn, "scatter_radius")).isNull())
            {
                // A texture on Scatter Radius: the radius per point (its value in cm x the scatter colour).
                if (texture(plugNamed(fn, "scatter_radius"), m.subsurfaceRadiusTexture))
                    radius = 1.0f;
                else
                {
                    radius = std::max(radius, 1.0f);
                    warn("Material '" + m.name + "': the texture on Scatter Radius couldn't be read (radius " +
                         std::to_string(radius) + " everywhere).");
                }
            }
            m.subsurfaceRadius = {std::max(sc.x * radius, 1e-4f), std::max(sc.y * radius, 1e-4f),
                                  std::max(sc.z * radius, 1e-4f)};
            if (!sourceOf(plugNamed(fn, "scatter_color")).isNull())
                warn("Material '" + m.name + "': a texture on Scatter Colour isn't read (its plain value is used).");
            // Measured 2026-11-26 (scratchpad sssnode: the slab-and-shadow-edge test, Redshift CPU, colour
            // (1, .5, .25), radius 1): at the same colour and radius this shader spreads twice as far as the
            // classic Material, in both modes. Ours at 2x the classic scale: within 0.03 of Redshift's
            // profile across the edge (Point-Based) and 0.02 (Ray-Traced) on R, G and B. Random walk: 2x by
            // analogy, not measured.
            m.subsurfaceScale = value("scale", 1.0f) * classicSssScale(mode, plugNamed(fn, "mode").asInt(), 2.0f);
            m.subsurfaceSpread = mode == 1;
        }
        if (on("singleScatter_on"))
            warn("Material '" + m.name + "': single scattering isn't read.");
        m.subsurfaceAllObjects = plugNamed(fn, "include_mode").asInt() == 0; // (Include Mode: All Objects)
        bumpInput(fn, m);
        return m;
    }

    // Redshift's Skin shader: three subsurface layers (shallow, mid, deep: colour, weight, one radius
    // each) and two reflection layers. Measured (scratchpad sssnode/skin.py, Redshift CPU): a layer's
    // colour is only its colour (lit level = colour / pi; all channels spread alike), so ours gets the
    // layers' weighted colour as its colour and, per channel, the radius of the layers that make that
    // channel's colour (the deep red layer's long radius makes red travel furthest).
    // Redshift's Principled Hair / bvHairMaterial (same names). Textures on Albedo, Melanin and Longitudinal
    // Roughness are read; glints, strays and per-strand variation aren't built (warned).
    Material hairMaterial(const MFnDependencyNode& fn)
    {
        Material m;
        m.name = fn.name().asChar();
        m.hair = true;
        m.metalness = 0.5f;
        m.specularRoughness = 0.3f;
        m.specularIor = 1.55f;
        m.baseColor = {0.9f, 0.5f, 0.2f};
        readColor(fn, {"albedo"}, m.baseColor, &m.baseColorTexture);
        readFloat(fn, {"melanin"}, m.metalness, &m.metalnessTexture);
        readFloat(fn, {"pheomelanin"}, m.hairPheomelanin);
        readFloat(fn, {"albedoMix"}, m.hairAlbedoMix);
        readFloat(fn, {"roughness_l"}, m.specularRoughness, &m.specularRoughnessTexture);
        readFloat(fn, {"roughness_a"}, m.hairRoughnessA);
        readFloat(fn, {"alpha"}, m.hairCuticle);
        readFloat(fn, {"ior"}, m.specularIor);
        readColor(fn, {"tint"}, m.hairTint);
        readFloat(fn, {"diffuse_amount"}, m.hairDiffuse);
        readColor(fn, {"diffuse_albedo"}, m.hairDiffuseColor);
        readColor(fn, {"bv_r_tint"}, m.hairTintR);
        readColor(fn, {"bv_tt_tint"}, m.hairTintTT);
        readColor(fn, {"bv_trt_tint"}, m.hairTintTRT);
        for (const char* a : {"tint", "roughness_a", "pheomelanin", "diffuse_albedo"})
            if (!sourceOf(plugNamed(fn, a)).isNull())
                warn("Hair material '" + m.name + "': a texture on " + a + " isn't read yet (its plain value is used).");
        readFloat(fn, {"melaninVar"}, m.hairMelaninVar);
        readFloat(fn, {"pheomelaninVar"}, m.hairPheomelaninVar);
        readFloat(fn, {"roughnessLVar"}, m.hairRoughnessVar);
        readFloat(fn, {"roughnessAVar"}, m.hairRoughnessAVar);
        readFloat(fn, {"varSeed"}, m.hairVarSeed);
        readFloat(fn, {"strayFraction"}, m.hairStrayFraction);
        readColor(fn, {"strayAlbedo"}, m.hairStrayColor);
        readFloat(fn, {"glintSize"}, m.hairGlintSize);
        readFloat(fn, {"glintStrength"}, m.hairGlintStrength);
        if (fn.typeName() == "RedshiftPrincipledHair")
        {
            // Redshift's pheomelanin has no effect on white fibres. Match the
            // stronger absorption of pigmented fibres in the calibration groom.
            const float melanin = std::clamp(m.metalness, 0.0f, 1.0f);
            if (!m.metalnessTexture.connected())
            {
                m.metalness = 1.0f - std::pow(1.0f - melanin, 4.0f);
                m.hairPheomelanin *= std::min(1.0f, 6.0f * melanin);
            }

            // The key and dome probes need a broader response than the physical
            // lobes alone give. Fit a broad component from the white groom and
            // attenuate it from the pigmented and dyed groom measurements.
            const float rough = std::clamp((m.specularRoughness - 0.3f) / 0.3f, 0.0f, 1.0f);
            const float surface = 0.018f + 0.137f * rough;
            const float transmission = 0.060f;
            float broad = 0.0f;
            if (!m.metalnessTexture.connected() && !m.baseColorTexture.connected() &&
                !m.specularRoughnessTexture.connected())
            {
                const float eu = -std::log(std::max(1.0f - melanin, 1e-4f));
                const float pheo = -std::log(std::max(1.0f - std::clamp(m.hairPheomelanin, 0.0f, 1.0f), 1e-4f));
                auto channel = [&](float albedo, float tint, float euAbsorption, float pheoAbsorption) {
                    const float pigment = std::exp(-eu * euAbsorption - pheo * pheoAbsorption);
                    return std::lerp(pigment, std::pow(std::max(albedo, 0.0f), 0.28f), m.hairAlbedoMix) * tint * tint;
                };
                const Vec3 colour = {
                    channel(m.baseColor.x, m.hairTint.x, 3.7f, 0.6f),
                    channel(m.baseColor.y, m.hairTint.y, 5.0f, 0.9f),
                    channel(m.baseColor.z, m.hairTint.z, 8.0f, 1.6f)};
                broad = 0.074f + 0.38f * rough;
                const float artistDiffuse = std::clamp(m.hairDiffuse, 0.0f, 1.0f);
                const float extra = (1.0f - artistDiffuse) * broad;
                const float diffuse = artistDiffuse + extra;
                m.hairDiffuseColor = {
                    (m.hairDiffuseColor.x * artistDiffuse + colour.x * extra) / diffuse,
                    (m.hairDiffuseColor.y * artistDiffuse + colour.y * extra) / diffuse,
                    (m.hairDiffuseColor.z * artistDiffuse + colour.z * extra) / diffuse};
                m.hairDiffuse = diffuse;
            }
            m.specularRoughness = std::max(0.02f, m.specularRoughness - 0.05f);
            m.hairRoughnessA = std::min(1.0f, m.hairRoughnessA + 0.15f);
            m.hairCuticle += 2.0f;
            const float normalization = 1.0f / (1.0f - broad);
            auto scale = [](Vec3 tint, float gain) { return Vec3{tint.x * gain, tint.y * gain, tint.z * gain}; };
            m.hairTintR = scale(m.hairTintR, surface * normalization);
            m.hairTintTT = scale(m.hairTintTT, transmission * normalization);
            m.hairTintTRT = scale(m.hairTintTRT, 0.02f * normalization);
        }
        return m;
    }

    // Classic Hair's internal reflection is much broader than our TRT response on the calibration groom.
    // Approximate its broad component with the matte lobe. Keep the narrow reflection and transmission separate.
    Material redshiftClassicHair(const MFnDependencyNode& fn)
    {
        Material m;
        m.name = fn.name().asChar();
        m.hair = true;
        m.metalness = 0.0f; // white fibre: the colours come from the tints
        auto colour = [&](const char* name, Vec3 fallback) { return plugColor(plugNamed(fn, name), fallback); };
        auto value = [&](const char* name, float fallback) { return plugFloat(plugNamed(fn, name), fallback); };
        m.specularIor = std::max(value("ior", 1.55f), 1.01f);
        const float f0 = std::pow((m.specularIor - 1.0f) / (m.specularIor + 1.0f), 2.0f);
        auto scaled = [](Vec3 c, float k) { return Vec3{c.x * k, c.y * k, c.z * k}; };
        const bool fresnel = plugNamed(fn, "applyFresnel").asBool();
        const float reflection = value("refl_weight", 0.1f) * (plugNamed(fn, "refl_norefl").asBool() ? 0.00004f : 0.003f);
        m.hairTintR = scaled(colour("refl_color", {1, 1, 1}), reflection / (fresnel ? 1.0f : f0));
        m.hairTintTT = scaled(colour("trans_color", {1, 0.5f, 0.2f}), 0.0002f * value("trans_weight", 0.5f));
        m.hairTintTRT = {0, 0, 0};
        m.specularRoughness = std::clamp(1.0f - value("refl_gloss", 0.85f), 0.02f, 1.0f);
        m.hairRoughnessA = std::clamp(1.0f - value("trans_wgloss", 0.5f), 0.02f, 1.0f);
        m.hairCuticle = -value("angularShift", -5.0f);
        const float diffuse = 0.55f * std::clamp(value("diffuse_weight", 0.0f), 0.0f, 1.0f);
        const float internal = 0.40f * std::clamp(value("irefl_weight", 0.5f), 0.0f, 1.0f);
        m.hairDiffuse = diffuse + (1.0f - diffuse) * internal;
        if (m.hairDiffuse > 0.0f)
        {
            const Vec3 d = scaled(colour("diffuse_color", {1, 0.5f, 0.2f}), diffuse);
            const Vec3 tint = colour("irefl_color", {1, 0.5f, 0.2f});
            auto deepen = [](float x) { return x * std::pow(std::clamp(x, 0.0f, 1.0f), 0.9f); };
            const Vec3 r = scaled({deepen(tint.x), deepen(tint.y), deepen(tint.z)}, (1.0f - diffuse) * internal);
            m.hairDiffuseColor = scaled({d.x + r.x, d.y + r.y, d.z + r.z}, 1.0f / m.hairDiffuse);
        }
        warn("Hair material '" + m.name + "': Redshift's classic Hair lobes are approximated.");
        return m;
    }

    // Maya's Hair Physical Shader (what XGen Interactive Groom assigns by default): drawn with the physical hair
    // model, fibre colour = the diffuse colour (root and tip averaged), highlight width from its reflection's
    // Longitudinal Width (degrees -> our roughness), cuticle tilt from its Longitudinal Shift. Its separate lobe
    // colours / intensities and glints aren't copied. An approximation, not matched to Maya's renders.
    Material mayaHairPhysical(const MFnDependencyNode& fn)
    {
        Material m;
        m.name = fn.name().asChar();
        m.hair = true;
        auto colour = [&](const char* name, Vec3 fallback) { return plugColor(plugNamed(fn, name), fallback); };
        auto value = [&](const char* name, float fallback) { return plugFloat(plugNamed(fn, name), fallback); };
        const Vec3 root = colour("rootColorD", {0.207f, 0.138f, 0.069f}), tip = colour("tipColorD", root);
        m.baseColor = {0.5f * (root.x + tip.x), 0.5f * (root.y + tip.y), 0.5f * (root.z + tip.z)};
        m.hairAlbedoMix = 1.0f;
        m.specularIor = 1.55f;
        // Our longitudinal width for roughness r is about 0.726 r + 0.812 r^2 radians (Chiang et al.).
        const float w = std::max(value("longitudinalWidthR", 3.5f), 0.1f) * 3.14159265f / 180.0f;
        m.specularRoughness = std::clamp((-0.726f + std::sqrt(0.726f * 0.726f + 4.0f * 0.812f * w)) / (2.0f * 0.812f), 0.02f, 1.0f);
        m.hairCuticle = value("longitudinalShiftR", 3.0f);
        warn("Hair material '" + m.name + "': Maya's Hair Physical Shader is approximated by BrianVision's physical hair.");
        return m;
    }

    Material redshiftSkin(const MFnDependencyNode& fn)
    {
        Material m;
        m.name = fn.name().asChar();
        auto colour = [&](const char* name, Vec3 fallback) { return plugColor(plugNamed(fn, name), fallback); };
        auto value = [&](const char* name, float fallback) { return plugFloat(plugNamed(fn, name), fallback); };
        auto on = [&](const char* name) { return plugNamed(fn, name).asBool(); };

        const char* layers[3] = {"shallow", "mid", "deep"};
        Vec3 c[3];
        float w[3], r[3], total = 0.0f;
        for (int i = 0; i < 3; ++i)
        {
            const std::string p = layers[i];
            c[i] = colour((p + "_color").c_str(), {1, 1, 1});
            w[i] = std::max(value((p + "_weight").c_str(), 0.0f), 0.0f);
            r[i] = std::max(value((p + "_radius").c_str(), 0.1f), 1e-5f);
            total += w[i];
            if (!sourceOf(plugNamed(fn, (p + "_color").c_str())).isNull())
                warn("Material '" + m.name + "': a texture on Skin " + p + " colour isn't read yet (its plain value is used).");
        }
        if (on("normalize_weights") && total > 0.0f)
            for (float& x : w)
                x /= total;
        float sum[3] = {0, 0, 0}, radius[3] = {0, 0, 0};
        for (int i = 0; i < 3; ++i)
        {
            const float ch[3] = {c[i].x, c[i].y, c[i].z};
            for (int k = 0; k < 3; ++k)
            {
                sum[k] += w[i] * ch[k];
                radius[k] += w[i] * ch[k] * r[i];
            }
        }
        float plainRadius = 0.0f;
        for (int i = 0; i < 3; ++i)
            plainRadius += (total > 0.0f ? w[i] : 1.0f / 3.0f) * r[i];
        for (int k = 0; k < 3; ++k)
            radius[k] = sum[k] > 1e-6f ? radius[k] / sum[k] : plainRadius;
        m.baseColor = {std::min(sum[0], 1.0f), std::min(sum[1], 1.0f), std::min(sum[2], 1.0f)};
        m.baseWeight = 1.0f;

        // Reflection layers: the first as the specular, the second as a coat (both white).
        auto rough = [&](int i) {
            const float g = value(("refl_gloss" + std::to_string(i)).c_str(), 0.5f);
            return std::clamp(plugNamed(fn, "refl_isGlossiness").isNull() || on("refl_isGlossiness") ? 1.0f - g : g, 0.0f, 1.0f);
        };
        m.specularColor = colour("refl_color0", {1, 1, 1});
        m.specularWeight = value("refl_weight0", 0.2f);
        m.specularRoughness = rough(0);
        m.specularIor = std::max(value("refl_ior0", 1.44f), 1.0001f);
        m.beckmann = plugNamed(fn, "refl_brdf0").asInt() == 0;
        m.ashikhmin = plugNamed(fn, "refl_brdf0").asInt() == 2;
        m.coatWeight = value("refl_weight1", 0.0f);
        m.coatTint = colour("refl_color1", {1, 1, 1});
        m.coatRoughness = rough(1);
        m.coatIor = std::max(value("refl_ior1", 1.44f), 1.0001f);
        m.coatBeckmann = plugNamed(fn, "refl_brdf1").asInt() == 0;
        m.coatAshikhmin = plugNamed(fn, "refl_brdf1").asInt() == 2;

        const float diffuseAmount = std::clamp(value("diffuse_amount", 0.0f), 0.0f, 1.0f);
        const int mode = classicSssMode();
        if (mode == 0)
            warn("Material '" + m.name + "': Redshift Skin subsurface drawn as diffuse (Render Settings > Optimize > Classic "
                 "Redshift SSS is off).");
        else if (diffuseAmount < 1.0f)
        {
            m.subsurfaceWeight = 1.0f - diffuseAmount;
            m.subsurfaceColor = m.baseColor;
            m.subsurfaceRadius = {radius[0], radius[1], radius[2]};
            // Mode: -1 Point-Based (legacy), 0 Point-Based, 1 Ray-Traced.
            const int rsMode = plugNamed(fn, "mode").asInt() >= 1 ? 1 : 0;
            m.subsurfaceScale = value("radius_scale", 1.0f) * value("overall_scale", 1.0f) *
                                classicSssScale(mode, rsMode, kSkinWider);
            m.subsurfaceSpread = mode == 1;
        }
        if (value("ss_amount", 0.0f) > 0.0f)
            warn("Material '" + m.name + "': Skin single scattering isn't read.");
        m.subsurfaceAllObjects = plugNamed(fn, "include_mode").asInt() == 0; // (Include Mode: All Objects)
        bumpInput(fn, m);
        return m;
    }
    // Skin radius against the classic Material's. Fitted 2026-11-26 (scratchpad sssnode/skinfit.py: one grey layer,
    // radius 1, slab + shadow edge, Redshift CPU): at 4.5x ours is within 0.04 of Redshift's edge profile (Point-Based)
    // and 0.03 (Ray-Traced). Redshift's skin profile has a sharper centre and a longer tail than ours.
    static constexpr float kSkinWider = 4.5f;

    // Redshift's classic Material (RedshiftMaterial), mapped onto the Standard Material. Fresnel
    // modes: IOR (a dielectric), Metalness, Color + Edge Tint (a metal: facing colour and edge
    // tint), IOR Advanced (complex IOR per channel, turned into a metal's colours).
    // Rough diffuse (Redshift's diffuse_roughness; standardSurface / OpenPBR diffuseRoughness), drawn with EON.
    // model: Redshift Standard's Diffuse Model (0 Oren-Nayar, 1 d'Eon Lambertian Spheres, 2 EON), -1 none.
    float diffuseRoughness(const MFnDependencyNode& fn, int model)
    {
        const MPlug p = firstPlug(fn, {"diffuse_roughness", "diffuseRoughness"});
        if (p.isNull())
            return 0.0f;
        if (!sourceOf(p).isNull())
            warn("Material '" + std::string(fn.name().asChar()) + "': a texture on Diffuse Roughness isn't read (its plain value is used).");
        const float r = std::clamp(p.asFloat(), 0.0f, 1.0f);
        // Measured against Redshift 2026 (2026-12-01): its Oren-Nayar (the Standard Material's default model; the
        // classic Material and Architectural use it too) is the classic, darkening Oren-Nayar; EON is OpenPBR's (ours
        // matches it exactly); d'Eon Lambertian Spheres ignores the roughness and stays within 3-4% of plain Lambert.
        if (model == 2)
            return r;
        if (model == 1)
            return 0.0f;
        return -r;
    }

    // Custom passes (Store ... To AOV) render whenever the scene has them and AOVs are on.
    void finishCustomAovs()
    {
        uint32_t bits = 0;
        for (size_t i = 0; i < out_.scene.customAovs.size(); ++i)
            bits |= 1u << bv::customAovId(uint32_t(i));
        if (!bits)
            return;
        out_.output.aovMask |= bits;
        if (out_.output.aovMode == 1)
            out_.settings.aovMask |= bits;
        else
            warn("Custom AOVs (Store ... To AOV) aren't rendered: AOVs are switched off in Render Settings.");
        if (integerAovs_)
            warn("Store Integer To AOV: the numbers are averaged over each pixel like any AOV (edges between two values "
                 "blend; use the pixel centre's value where exact numbers matter).");
    }

    // A custom pass's slot (Scene::customAovs), added if new; -1 when all 8 are taken.
    int customAovSlot(const std::string& name)
    {
        auto& list = out_.scene.customAovs;
        for (size_t i = 0; i < list.size(); ++i)
            if (list[i] == name)
                return int(i);
        if (list.size() >= bv::kMaxCustomAovs)
        {
            warn("Custom AOV '" + name + "': only 8 custom AOVs are possible; this one is left out.");
            return -1;
        }
        list.push_back(name);
        return int(list.size() - 1);
    }

    // Store Color / Scalar / Integer To AOV (Redshift's and ours): the material plugged into Beauty Input, plus values
    // written to custom passes by name at the camera's first hit. Redshift's list aov_input_list[i].input / .name; ours
    // aov_input0..7 / aov_name0..7.
    Material storeToAov(const MFnDependencyNode& fn, const std::string& kind)
    {
        Material m;
        const MPlug beauty = plugNamed(fn, "beauty_input");
        const MPlug src = sourceOf(beauty);
        if (!src.isNull() && !src.node().hasFn(MFn::kShadingEngine))
            m = material(src.node());
        else
        {
            // Nothing plugged in: the colour as is (Redshift: unlit).
            m.baseColor = {0, 0, 0};
            m.baseWeight = 0.0f;
            m.specularWeight = 0.0f;
            m.emissionWeight = 1.0f;
            m.emissionColor = plugColor(beauty, {0, 0, 0});
        }
        m.name = fn.name().asChar();
        auto add = [&](const std::string& name, const MPlug& input) {
            if (name.empty() || input.isNull())
                return;
            const int slot = customAovSlot(name);
            if (slot < 0)
                return;
            AovStore st;
            st.slot = uint32_t(slot);
            if (kind == "StoreColorToAOV")
                st.value = plugColor(input, {0, 0, 0});
            else
            {
                const float v = kind == "StoreIntegerToAOV" ? float(input.asInt()) : input.asFloat();
                st.value = {v, v, v};
            }
            texture(input, st.texture);
            if (m.aovStores.size() < bv::kMaxCustomAovs)
                m.aovStores.push_back(st);
        };
        const MPlug list = plugNamed(fn, "aov_input_list");
        if (!list.isNull() && list.isArray())
        {
            for (unsigned i = 0; i < list.numElements(); ++i)
            {
                const MPlug e = list.elementByPhysicalIndex(i);
                MPlug nameP, inputP;
                for (unsigned c = 0; c < e.numChildren(); ++c)
                {
                    const std::string leaf = leafName(e.child(c));
                    if (leaf == "name")
                        nameP = e.child(c);
                    else if (leaf == "input")
                        inputP = e.child(c);
                }
                if (!nameP.isNull())
                    add(nameP.asString().asChar(), inputP);
            }
        }
        else
            for (int i = 0; i < int(bv::kMaxCustomAovs); ++i)
                add(plugNamed(fn, ("aov_name" + std::to_string(i)).c_str()).asString().asChar(),
                    plugNamed(fn, ("aov_input" + std::to_string(i)).c_str()));
        if (kind == "StoreIntegerToAOV")
            integerAovs_ = true;
        return m;
    }

    // Shader Switch (Redshift's and ours): material number Selector + Selector Offset from shader0..9, else Default.
    // A selector driven by a node (per-object user data) isn't read yet: its plain value is used.
    Material shaderSwitch(const MFnDependencyNode& fn)
    {
        const MPlug sel = plugNamed(fn, "selector");
        if (!sourceOf(sel).isNull())
            warn("Shader Switch '" + std::string(fn.name().asChar()) +
                 "': a connected Selector (per-object user data) isn't read yet; its plain value is used.");
        const int index = sel.asInt() + plugNamed(fn, "selector_offset").asInt();
        MPlug pick = index >= 0 && index <= 9 ? plugNamed(fn, ("shader" + std::to_string(index)).c_str()) : MPlug();
        MPlug src = pick.isNull() ? MPlug() : sourceOf(pick);
        if (src.isNull())
            src = sourceOf(plugNamed(fn, "default_shader"));
        Material m;
        if (!src.isNull() && !src.node().hasFn(MFn::kShadingEngine))
            m = material(src.node());
        else
        {
            m.baseColor = plugColor(pick.isNull() ? plugNamed(fn, "default_shader") : pick, {1, 1, 1});
            m.specularWeight = 0.0f;
        }
        m.name = fn.name().asChar();
        return m;
    }

    // Redshift's Architectural material (after mental ray's Arch & Design): diffuse (with roughness),
    // a reflection with its own BRDF curve or IOR Fresnel, an optional base-layer reflection below it,
    // refraction with falloff, translucency, cutout and an additional (glow) colour.
    Material redshiftArchitectural(const MFnDependencyNode& fn)
    {
        Material m;
        m.name = fn.name().asChar();
        auto colour = [&](const char* name, Vec3 fallback) { return plugColor(plugNamed(fn, name), fallback); };
        auto value = [&](const char* name, float fallback) { return plugFloat(plugNamed(fn, name), fallback); };
        auto on = [&](const char* name) { return plugNamed(fn, name).asBool(); };
        auto notRead = [&](const char* what) { warn("Architectural '" + m.name + "': " + what + " isn't read."); };
        // (Measured 2026-12-01: this material's glass conserves energy, 1.000 in a white dome, unlike the
        // classic Material's; so no rsTransmission.)
        m.rsMetalness = true;
        m.skipInsideReflections = on("skip_inside_refl");

        // Diffuse.
        readColor(fn, {"diffuse"}, m.baseColor, &m.baseColorTexture);
        m.baseWeight = value("diffuse_weight", 1.0f);
        m.diffuseRoughness = diffuseRoughness(fn, -1);

        // Highlight shape: -1 Ashikhmin-Shirley (legacy), 0 Beckmann, 1 GGX, 2 Ashikhmin-Shirley.
        auto shape = [&](const char* attr, bool& beck, bool& as) {
            const int b = plugNamed(fn, attr).asInt();
            beck = b == 0;
            as = b == 2 || b == -1;
        };
        // An IOR from a reflectance straight on (r0 = ((n - 1) / (n + 1))^2).
        auto iorFromF0 = [](float r0) {
            const float s = std::sqrt(std::clamp(r0, 0.0f, 0.99f));
            return std::max((1.0f + s) / (1.0f - s), 1.0001f);
        };
        // A layer's Fresnel: IOR (locked to the refraction IOR or its own), conductor (n, k), or the
        // 0 / 90 degree curve (drawn with the IOR that gives the same reflection straight on).
        struct Layer
        {
            float ior = 1.5f;
            bool conductor = false;
            float k = 0.0f;
            float facing = 0.0f, edge = 1.0f, curve = 0.0f; // the BRDF curve (curve 0: the IOR's Fresnel)
        };
        auto layerFresnel = [&](const char* fresnel, const char* lock, const char* iorAttr, const char* type,
                                const char* ext, const char* r0, const char* r90, const char* curve) {
            Layer l;
            if (on(fresnel))
            {
                l.ior = on(lock) ? value("refr_ior", 1.4f) : value(iorAttr, 1.4f);
                if (plugNamed(fn, type).asInt() == 1)
                {
                    l.conductor = true;
                    l.k = value(ext, 0.0f);
                }
                l.ior = std::max(l.ior, l.conductor ? 0.01f : 1.0001f);
            }
            else
            {
                l.ior = iorFromF0(value(r0, 0.2f));
                l.facing = value(r0, 0.2f);
                l.edge = value(r90, 1.0f);
                l.curve = std::max(value(curve, 5.0f), 0.01f);
            }
            return l;
        };

        const Layer top = layerFresnel("brdf_fresnel", "brdf_fresnel_lockIOR", "brdf_fresnel_ior", "brdf_fresnel_type",
                                       "brdf_extinction_coeff", "brdf_0_degree_refl", "brdf_90_degree_refl", "brdf_curve");
        const float reflectivity = value("reflectivity", 0.6f);
        const float topRough = std::clamp(1.0f - value("refl_gloss", 1.0f), 0.0f, 1.0f);
        const float baseRefl = value("refl_base", 0.0f);
        if (!sourceOf(plugNamed(fn, "refl_gloss")).isNull())
            warn("Architectural '" + m.name + "': a texture on Reflection Glossiness isn't read (its plain value is used).");

        if (baseRefl > 0.0f)
        {
            // Two reflections: the top one as the coat, the base layer as the reflection below it.
            m.coatWeight = reflectivity;
            readFloat(fn, {"reflectivity"}, m.coatWeight, &m.coatWeightTexture);
            m.coatTint = colour("refl_color", {1, 1, 1});
            m.coatRoughness = topRough;
            m.coatIor = top.conductor ? 1.5f : top.ior;
            m.coatCurveFacing = top.facing;
            m.coatCurveEdge = top.edge;
            m.coatCurve = top.curve;
            shape("refl_brdf", m.coatBeckmann, m.coatAshikhmin);
            const Layer base = layerFresnel("brdf_base_fresnel", "brdf_base_fresnel_lockIOR", "brdf_base_fresnel_ior",
                                            "brdf_base_fresnel_type", "brdf_base_extinction_coeff", "brdf_base_0_degree_refl",
                                            "brdf_base_90_degree_refl", "brdf_base_curve");
            m.specularWeight = baseRefl;
            m.specularColor = colour("refl_base_color", {1.0f, 0.3f, 0.0f});
            texture(plugNamed(fn, "refl_base_color"), m.specularColorTexture);
            m.specularRoughness = std::clamp(1.0f - value("refl_base_gloss", 1.0f), 0.0f, 1.0f);
            m.specularIor = base.ior;
            m.specularCurveFacing = base.facing;
            m.specularCurveEdge = base.edge;
            m.specularCurve = base.curve;
            shape("refl_base_brdf", m.beckmann, m.ashikhmin);
            if (top.conductor || base.conductor)
                warn("Architectural '" + m.name + "': a conductor Fresnel with a base layer is drawn as a dielectric.");
        }
        else if (top.conductor)
        {
            // A metal of complex IOR (n, k), the diffuse under it.
            const float n[3] = {top.ior, top.ior, top.ior}, k[3] = {top.k, top.k, top.k};
            Vec3 f0, tint;
            metalFromNk(n, k, f0, tint);
            const Vec3 rc = colour("refl_color", {1, 1, 1});
            m.metalness = 1.0f;
            m.baseColor = {f0.x * rc.x, f0.y * rc.y, f0.z * rc.z};
            m.baseColorTexture = TextureRef{};
            m.specularColor = tint;
            m.specularWeight = reflectivity;
            m.rsMetalness = false; // (reflectivity scales the metal)
            const Vec3 d = colour("diffuse", {0.5f, 0.5f, 0.5f});
            const float dw = value("diffuse_weight", 1.0f);
            m.diffuseUnderMetal = {d.x * dw, d.y * dw, d.z * dw};
            m.specularRoughness = topRough;
            shape("refl_brdf", m.beckmann, m.ashikhmin);
        }
        else
        {
            m.specularWeight = reflectivity;
            readColor(fn, {"refl_color"}, m.specularColor, &m.specularColorTexture);
            m.specularRoughness = topRough;
            m.specularIor = top.ior;
            m.specularCurveFacing = top.facing;
            m.specularCurveEdge = top.edge;
            m.specularCurve = top.curve;
            shape("refl_brdf", m.beckmann, m.ashikhmin);
        }
        if (on("refl_is_metal") && !top.conductor)
        {
            // Metal (measured): only the reflection's colour changes, to the diffuse colour x reflection
            // colour; the diffuse stays under it as before (white dome: exactly the diffuse colour).
            const Vec3 d = colour("diffuse", {0.5f, 0.5f, 0.5f});
            const Vec3 rc = colour("refl_color", {1, 1, 1});
            if (baseRefl > 0.0f)
                m.coatTint = {d.x * rc.x, d.y * rc.y, d.z * rc.z};
            else
            {
                m.specularColor = {d.x * rc.x, d.y * rc.y, d.z * rc.z};
                m.specularColorTexture = m.baseColorTexture;
                if (m.baseColorTexture.connected() && (rc.x != 1.0f || rc.y != 1.0f || rc.z != 1.0f))
                    warn("Architectural '" + m.name + "': with a texture on Diffuse, a metal's Reflection Colour isn't read.");
            }
        }
        const float aniso = value("anisotropy", 0.0f);
        if (aniso != 0.0f)
        {
            m.specularAnisotropy = std::clamp(std::fabs(aniso), 0.0f, 1.0f);
            m.specularRotation = value("anisotropy_rotation", 0.0f) + (aniso < 0.0f ? 0.25f : 0.0f);
        }

        // Refraction.
        m.transmissionWeight = value("transparency", 0.0f);
        if (m.transmissionWeight > 0.0f)
        {
            if (!(baseRefl > 0.0f) && !top.conductor)
                m.specularIor = std::max(value("refr_ior", 1.4f), 1.0001f);
            readColor(fn, {"refr_color"}, m.transmissionColor, &m.transmissionColorTexture);
            m.transmissionRoughness = std::clamp(1.0f - value("refr_gloss", 1.0f), 0.0f, 1.0f);
            m.thinWalled = on("thin_walled");
            if (on("refr_falloff_on") && value("refr_falloff_dist", 0.0f) > 0.0f)
            {
                // Falloff: light inside fades to the falloff colour (black unless given) by that distance.
                const Vec3 fc = on("refr_falloff_color_on") ? colour("refr_falloff_color", {0, 0, 0}) : Vec3{0.02f, 0.02f, 0.02f};
                m.transmissionColor = {m.transmissionColor.x * std::max(fc.x, 0.02f), m.transmissionColor.y * std::max(fc.y, 0.02f),
                                       m.transmissionColor.z * std::max(fc.z, 0.02f)};
                m.transmissionDepth = value("refr_falloff_dist", 0.0f);
            }
            // Translucency (refr_translucency): Redshift renders it as plain glass (measured: a ball with
            // weight 0.5 reads 1.000 in a white dome, black under a single light). So ignored here too.
        }

        // Glow, cutout, bump.
        const Vec3 add = colour("additional_color", {0, 0, 0});
        m.emissionColor = add;
        texture(plugNamed(fn, "additional_color"), m.emissionColorTexture);
        m.emissionWeight = (add.x + add.y + add.z > 0.0f || m.emissionColorTexture.connected()) ? value("incandescent_scale", 1.0f) : 0.0f;
        readFloat(fn, {"cutout_opacity"}, m.opacity, &m.opacityTexture);
        bumpInput(fn, m);

        if (on("ao_on"))
            notRead("its built-in ambient occlusion (AO On)");
        if (std::fabs(value("hl_vs_refl_balance", 1.0f) - 1.0f) > 1e-3f)
            notRead("Highlights vs Reflections balance");
        if (on("refl_hl_only"))
            notRead("Highlights Only");
        if (on("no_diffuse_bump") || on("no_refl0_bump") || on("no_refl1_bump") || on("no_refr_bump"))
            notRead("a per-layer No Bump switch");
        return m;
    }

    // Car paint flakes: share of the surface they cover at density 1 (measured: 0.069 / 0.011 mean reflection at
    // density 1 / 0.4 = density squared; tuned so a flakes-only ball in a white dome reads as Redshift's).
    static constexpr float kFlakeCover = 0.19f;

    // Redshift's Car Paint, measured against Redshift renders (2026-12-01): its layers are stacked like ours (each
    // dims what is below by what it reflects), not added. Base: diffuse whose colour blends from Base Colour (facing)
    // to Edge Colour (edge-on) by (1 - cos)^Edge Colour Bias. Spec: a rough reflection. Clear coat: on top. Flakes:
    // small metallic patches tinted by the base colour, covering about 0.12 x density^2 of the surface whatever
    // their size, one per cube of Flake Scale cm in the object's space.
    Material redshiftCarPaint(const MFnDependencyNode& fn)
    {
        Material m;
        m.name = fn.name().asChar();
        auto colour = [&](const char* name, Vec3 fallback) { return plugColor(plugNamed(fn, name), fallback); };
        auto value = [&](const char* name, float fallback) { return plugFloat(plugNamed(fn, name), fallback); };
        auto on = [&](const char* name) { return plugNamed(fn, name).asBool(); };
        auto iorFromF0 = [](float r0) {
            const float s = std::sqrt(std::clamp(r0, 0.0f, 0.99f));
            return std::max((1.0f + s) / (1.0f - s), 1.0001f);
        };
        auto shape = [&](const char* attr, bool& beck, bool& as) {
            const int b = plugNamed(fn, attr).asInt();
            beck = b == 0;
            as = b == 2 || b == -1;
        };
        m.rsMetalness = true;

        // Base: colour flip by viewing angle (Redshift Fresnel node, user curve).
        {
            ShaderNode flip;
            flip.name = m.name + ".base_flip";
            flip.op = OpFresnel;
            flip.in[0] = plugInput(plugNamed(fn, "base_color"));
            flip.in[1] = plugInput(plugNamed(fn, "edge_color"));
            flip.f[0] = 0.0f;
            flip.f[1] = std::max(value("edge_color_bias", 0.9f), 0.0f);
            m.baseColor = {1, 1, 1};
            m.baseColorTexture = TextureRef{};
            m.baseColorTexture.node = addGraphNode(flip);
        }
        m.baseWeight = value("diffuse_weight", 0.5f);

        // Spec layer.
        m.specularWeight = value("spec_weight", 0.3f);
        readColor(fn, {"spec_color"}, m.specularColor, &m.specularColorTexture);
        m.specularRoughness = std::clamp(1.0f - value("spec_gloss", 0.2f), 0.0f, 1.0f);
        m.specularIor = iorFromF0(value("spec_facingweight", 0.1f));
        m.specularCurveFacing = value("spec_facingweight", 0.1f);
        m.specularCurveEdge = value("spec_perpweight", 1.0f);
        m.specularCurve = std::max(value("spec_curvefactor", 5.0f), 0.01f);
        shape("spec_brdf", m.beckmann, m.ashikhmin);

        // Clear coat.
        m.coatWeight = value("clearcoat_weight", 0.5f);
        m.coatTint = colour("clearcoat_color", {1, 1, 1});
        m.coatRoughness = std::clamp(1.0f - value("clearcoat_gloss", 1.0f), 0.0f, 1.0f);
        m.coatIor = iorFromF0(value("clearcoat_facingweight", 0.05f));
        m.coatCurveFacing = value("clearcoat_facingweight", 0.05f);
        m.coatCurveEdge = value("clearcoat_perpweight", 1.0f);
        m.coatCurve = std::max(value("clearcoat_curvefactor", 7.0f), 0.01f);
        shape("clearcoat_brdf", m.coatBeckmann, m.coatAshikhmin);

        // Flakes: metal patches (the metal reflection is the base colour; they share the spec roughness).
        const float flakeWeight = std::clamp(value("flake_weight", 1.0f), 0.0f, 1.0f);
        const float density = std::clamp(value("flake_density", 0.4f), 0.0f, 1.0f);
        // (Redshift's flakes add their light on top of the paint; ours replace the paint where they are, so the
        // coverage is set for the default paint. Flakes alone (diffuse weight 0) come out about twice as bright.)
        const float cover = std::min(kFlakeCover * density * density, 1.0f);
        if (flakeWeight > 0.0f && cover > 0.0f)
        {
            ShaderNode flakes;
            flakes.name = m.name + ".flakes";
            flakes.op = OpFlakes;
            flakes.f[0] = std::max(value("flake_scale", 0.005f), 1e-5f);
            flakes.f[1] = cover;
            flakes.i[0] = 7;
            const int f = addGraphNode(flakes);
            ShaderNode amount;
            amount.name = m.name + ".flake_amount";
            amount.op = OpMath;
            amount.i[0] = MathMultiply;
            amount.in[0].node = f;
            amount.in[0].component = 1;
            amount.in[1].value = {flakeWeight, flakeWeight, flakeWeight, flakeWeight};
            m.metalness = 1.0f;
            m.metalFullColour = true;
            m.metalnessTexture = TextureRef{};
            m.metalnessTexture.node = addGraphNode(amount);
            m.metalnessTexture.component = 1;
            const Vec3 fc = colour("flake_color", {1, 1, 1});
            if (fc.x != 1.0f || fc.y != 1.0f || fc.z != 1.0f)
                warn("Car Paint '" + m.name + "': Flake Colour isn't read (flakes take the base colour, as Redshift's do with white).");
        }
        bumpInput(fn, m);
        if (on("no_baselayer_bump") || on("no_clearcoat_bump"))
            warn("Car Paint '" + m.name + "': the No Bump switches aren't read (the bump applies to every layer).");
        return m;
    }

    // Redshift's Toon material without Tonemaps (measured against Redshift renders, 2026-12-01): smooth matte
    // shading of the base colour, a reflection highlight (GGX, Fresnel from the IOR or none), and the rim: an unlit
    // band of rim colour x weight where the surface turns away (facing ratio below the rim width), the same on the
    // lit and the dark side. Tonemaps (Redshift's Tonemap Pattern halftones; a Maya ramp there renders black in
    // Redshift) and light lists aren't read.
    Material redshiftToon(const MFnDependencyNode& fn)
    {
        Material m;
        m.name = fn.name().asChar();
        auto colour = [&](const char* name, Vec3 fallback) { return plugColor(plugNamed(fn, name), fallback); };
        auto value = [&](const char* name, float fallback) { return plugFloat(plugNamed(fn, name), fallback); };
        auto on = [&](const char* name) { return plugNamed(fn, name).asBool(); };
        readColor(fn, {"base_color"}, m.baseColor, &m.baseColorTexture);
        m.baseWeight = value("base_weight", 1.0f);
        readColor(fn, {"refl_color"}, m.specularColor, &m.specularColorTexture);
        m.specularWeight = value("refl_weight", 1.0f);
        m.specularRoughness = std::clamp(value("refl_roughness", 0.2f), 0.0f, 1.0f);
        m.specularIor = std::max(value("refl_ior", 1.5f), 1.0001f);
        if (!on("refl_use_fresnel"))
        {
            // No Fresnel: the same strength at every angle.
            m.specularCurveFacing = m.specularCurveEdge = 1.0f;
            m.specularCurve = 1.0f;
        }
        for (const char* tm : {"base_tone_map", "refl_tone_map", "rim_tone_map", "refl_mask_tone_map"})
            if (!sourceOf(plugNamed(fn, tm)).isNull())
                warn("Toon '" + m.name + "': a Tonemap (" + tm + ") isn't read; drawn as smooth shading.");
        if (plugNamed(fn, "refl_light_list").asString().length() > 0 || plugNamed(fn, "rim_light_list").asString().length() > 0)
            warn("Toon '" + m.name + "': light lists aren't read (every light counts).");

        // Glow: emission plus the rim band.
        const Vec3 em = colour("emission_color", {1, 1, 1});
        const float emW = value("emission_weight", 0.0f);
        float rimW = value("rim_weight", 0.0f);
        int glow = -1;
        if (emW > 0.0f)
        {
            ShaderNode e;
            e.name = m.name + ".emission";
            e.op = OpMath;
            e.i[0] = MathMultiply;
            e.in[0] = plugInput(plugNamed(fn, "emission_color"));
            e.in[1].value = {emW, emW, emW, 1.0f};
            glow = addGraphNode(e);
        }
        if (rimW > 0.0f)
        {
            // Facing ratio (1 facing, 0 edge-on) ramping 0 -> 1 from width + 0.13 softness down to width - 0.03 softness,
            // then x 0.52 x colour x weight. Fitted to Redshift at width 0.2, softness 1 (2026-12-01: 0 above facing
            // ratio 0.33, 0.52 below 0.17); other widths / softnesses follow the same rule but weren't measured.
            const float width = std::clamp(value("rim_width", 0.2f), 0.0f, 1.0f);
            const float softness = std::max(value("rim_softness", 1.0f), 0.01f);
            const float rimHi = width + 0.13f * softness, rimLo = width - 0.03f * softness;
            rimW *= 0.52f;
            ShaderNode facing;
            facing.name = m.name + ".rim_facing";
            facing.op = OpState;
            facing.i[0] = StateFacingRatio;
            const int f = addGraphNode(facing);
            ShaderNode band;
            band.name = m.name + ".rim_band";
            band.op = OpMath;
            band.i[0] = MathSetRange;
            band.in[0].node = f;
            band.in[1].value = {1, 1, 1, 1};
            band.in[2].value = {0, 0, 0, 0};
            band.in[3].value = {rimLo, rimLo, rimLo, rimLo};
            band.in[4].value = {rimHi, rimHi, rimHi, rimHi};
            int b = addGraphNode(band);
            ShaderNode clampBand;
            clampBand.name = m.name + ".rim_clamp";
            clampBand.op = OpMath;
            clampBand.i[0] = MathClamp;
            clampBand.in[0].node = b;
            clampBand.in[1].value = {0, 0, 0, 0};
            clampBand.in[2].value = {1, 1, 1, 1};
            b = addGraphNode(clampBand);
            ShaderNode rim;
            rim.name = m.name + ".rim";
            rim.op = OpMath;
            rim.i[0] = MathMultiply;
            rim.in[0].node = b;
            rim.in[1] = plugInput(plugNamed(fn, "rim_color"));
            rim.in[1].value = {rim.in[1].value[0] * rimW, rim.in[1].value[1] * rimW, rim.in[1].value[2] * rimW, 1.0f};
            const int r = addGraphNode(rim);
            if (glow >= 0)
            {
                ShaderNode add;
                add.name = m.name + ".glow";
                add.op = OpMath;
                add.i[0] = MathAdd;
                add.in[0].node = glow;
                add.in[1].node = r;
                glow = addGraphNode(add);
            }
            else
                glow = r;
            if (std::fabs(value("rim_spread", 1.0f) - 1.0f) > 1e-3f)
                warn("Toon '" + m.name + "': Rim Spread isn't read.");
        }
        if (glow >= 0)
        {
            m.emissionWeight = 1.0f;
            m.emissionColor = {1, 1, 1};
            m.emissionColorTexture = TextureRef{};
            m.emissionColorTexture.node = glow;
        }
        const Vec3 oc = colour("opacity_color", {1, 1, 1});
        m.opacity = (oc.x + oc.y + oc.z) / 3.0f;
        texture(plugNamed(fn, "opacity_color"), m.opacityTexture);
        bumpInput(fn, m);
        return m;
    }

    // Redshift's Matte Shadow Catcher (measured against Redshift renders, 2026-12-01): the camera sees the background
    // (Background colour + alpha, or the environment with alpha 0 when Background Is Environment is on) mixed towards
    // the Shadows colour / alpha by how much the lights (all of them: the dome's gives a soft contact shadow) are
    // blocked. Catch Diffuse, reflections, AO, ambient, emission and transparency aren't read yet.
    Material redshiftShadowCatcher(const MFnDependencyNode& fn)
    {
        Material m;
        m.name = fn.name().asChar();
        auto colour = [&](const char* name, Vec3 fallback) { return plugColor(plugNamed(fn, name), fallback); };
        auto value = [&](const char* name, float fallback) { return plugFloat(plugNamed(fn, name), fallback); };
        auto on = [&](const char* name) { return plugNamed(fn, name).asBool(); };
        m.shadowCatcher = true;
        m.catcherBackgroundIsEnvironment = on("backgroundIsEnv");
        m.catcherBackground = colour("background", {0, 0, 0});
        m.catcherBackgroundAlpha = value("background_alpha", 0.0f);
        if (on("catch_shadows"))
        {
            m.catcherShadow = colour("shadows", {0, 0, 0});
            m.catcherShadowAlpha = value("shadows_alpha", 1.0f);
        }
        else
        {
            m.catcherShadow = m.catcherBackground;
            m.catcherShadowAlpha = m.catcherBackgroundAlpha;
            if (m.catcherBackgroundIsEnvironment)
                warn("Shadow Catcher '" + m.name + "': Catch Shadows off with the environment as background shows black shadows.");
        }
        // Other rays (bounces, reflections) see a plain diffuse.
        m.baseColor = colour("diffuse", {0.5f, 0.5f, 0.5f});
        m.baseWeight = value("diffuse_weight", 1.0f);
        m.specularWeight = 0.0f;
        auto notRead = [&](const char* what) { warn("Shadow Catcher '" + m.name + "': " + what + " isn't read yet."); };
        if (on("catch_diffuse"))
            notRead("Catch Diffuse");
        if (on("refl_enabled"))
            notRead("Reflections");
        if (on("ao_on"))
            notRead("AO");
        if (value("transparency", 0.0f) > 0.0f)
            notRead("Transparency");
        const Vec3 amb = colour("ambient", {0, 0, 0}), em = colour("emissive_color", {0, 0, 0});
        if (amb.x + amb.y + amb.z > 0.0f)
            notRead("Ambient");
        if (em.x + em.y + em.z > 0.0f)
            notRead("Emissive");
        return m;
    }

    Material redshiftClassicMaterial(const MFnDependencyNode& fn)
    {
        Material m;
        m.name = fn.name().asChar();
        auto colour = [&](const char* name, Vec3 fallback) { return plugColor(plugNamed(fn, name), fallback); };
        auto value = [&](const char* name, float fallback) { return plugFloat(plugNamed(fn, name), fallback); };
        auto on = [&](const char* name) { return plugNamed(fn, name).asBool(); };
        readColor(fn, {"diffuse_color"}, m.baseColor, &m.baseColorTexture);
        m.baseWeight = value("diffuse_weight", 1.0f);
        readColor(fn, {"refl_color"}, m.specularColor, &m.specularColorTexture);
        m.specularWeight = value("refl_weight", 1.0f);
        readFloat(fn, {"refl_roughness"}, m.specularRoughness, &m.specularRoughnessTexture);
        if (on("refl_isGlossiness"))
            m.specularRoughness = 1.0f - m.specularRoughness;
        readFloat(fn, {"refl_aniso"}, m.specularAnisotropy, &m.specularAnisotropyTexture);
        m.specularRotation = value("refl_aniso_rotation", 0.0f);
        m.specularIor = value("refl_ior", 1.5f);
        // Highlight shape: 0 Beckmann (Redshift's default for this material), 1 GGX, 2 Ashikhmin-
        // Shirley. Inside glass, Skip Inside Reflections (on by default).
        m.beckmann = plugNamed(fn, "refl_brdf").asInt() == 0;
        m.coatBeckmann = plugNamed(fn, "coat_brdf").asInt() == 0;
        m.ashikhmin = plugNamed(fn, "refl_brdf").asInt() == 2;
        m.coatAshikhmin = plugNamed(fn, "coat_brdf").asInt() == 2;
        m.skipInsideReflections = on("skip_inside_refl");
        m.rsTransmission = m.rsMetalness = true; // Redshift's own glass and metalness behaviour
        m.diffuseRoughness = diffuseRoughness(fn, -1);
        // Metal modes (Colour + Edge Tint, IOR Advanced with k): Redshift keeps the diffuse under the
        // metal reflection; the base colour then holds the metal's colour, so the diffuse goes here.
        auto diffuseUnder = [&]() {
            const float w = value("diffuse_weight", 1.0f);
            const Vec3 d = colour("diffuse_color", {0.5f, 0.5f, 0.5f});
            if (w > 0.0f && !sourceOf(plugNamed(fn, "diffuse_color")).isNull())
                warn("Material '" + m.name + "': a texture on Diffuse Colour under a metal isn't read yet (its plain value is used).");
            return Vec3{d.x * w, d.y * w, d.z * w};
        };
        switch (plugNamed(fn, "refl_fresnel_mode").asInt())
        {
        case 2: // metalness: the diffuse colour is the metal's colour
            readFloat(fn, {"refl_metalness"}, m.metalness, &m.metalnessTexture);
            // Redshift's diffuse weight dims only the non-metal part (a mirror with diffuse weight 0
            // still reflects at full strength; measured 2026-11-24). Exact at metalness 0 and 1.
            m.baseWeight = m.baseWeight + (1.0f - m.baseWeight) * std::clamp(m.metalness, 0.0f, 1.0f);
            break;
        case 1: // colour + edge tint (Gulbrandsen's reflectivity and edge tint -> the metal it describes)
        {
            m.metalness = 1.0f;
            m.baseWeight = 1.0f; // (Redshift's diffuse weight doesn't dim its metal reflection; measured)
            m.diffuseUnderMetal = diffuseUnder();
            readColor(fn, {"refl_reflectivity"}, m.baseColor, &m.baseColorTexture);
            const Vec3 r = colour("refl_reflectivity", {1, 1, 1}), g = colour("refl_edge_tint", {0, 0, 0});
            float n[3], k[3];
            gulbrandsenNk(r.x, g.x, n[0], k[0]);
            gulbrandsenNk(r.y, g.y, n[1], k[1]);
            gulbrandsenNk(r.z, g.z, n[2], k[2]);
            Vec3 f0;
            metalFromNk(n, k, f0, m.specularColor);
            m.specularColorTexture = TextureRef{};
            if (!sourceOf(plugNamed(fn, "refl_edge_tint")).isNull())
                warn("Material '" + m.name + "': a texture on Edge Tint isn't read (its plain value is used).");
            break;
        }
        case 0: // IOR advanced: n and k per channel
        {
            const float n[3] = {value("refl_ior30", 1.5f), value("refl_ior31", 1.5f), value("refl_ior32", 1.5f)};
            const float k[3] = {value("refl_k30", 0.0f), value("refl_k31", 0.0f), value("refl_k32", 0.0f)};
            if (k[0] + k[1] + k[2] > 0.0f)
            {
                m.metalness = 1.0f;
                m.baseWeight = 1.0f;
                m.diffuseUnderMetal = diffuseUnder();
                metalFromNk(n, k, m.baseColor, m.specularColor);
                m.baseColorTexture = TextureRef{};
            }
            else
                m.specularIor = (n[0] + n[1] + n[2]) / 3.0f;
            break;
        }
        default: // IOR
            break;
        }

        // Refraction (Redshift's own roughness for it; the Standard Material shares one).
        m.transmissionWeight = value("refr_weight", 0.0f);
        if (m.transmissionWeight > 0.0f)
        {
            if (!on("refr_use_base_IOR"))
                m.specularIor = value("refr_ior", 1.5f);
            m.transmissionRoughness = value("refr_roughness", 0.0f);
            if (on("refr_isGlossiness"))
                m.transmissionRoughness = 1.0f - m.transmissionRoughness;
            readColor(fn, {"refr_color"}, m.transmissionColor, &m.transmissionColorTexture);
            const Vec3 tr = colour("refr_transmittance", {1, 1, 1});
            if (tr.x < 1.0f || tr.y < 1.0f || tr.z < 1.0f)
            {
                // Absorption: the transmittance colour is reached after absorption-scale cm.
                m.transmissionColor = {m.transmissionColor.x * tr.x, m.transmissionColor.y * tr.y,
                                       m.transmissionColor.z * tr.z};
                m.transmissionDepth = std::max(value("refr_absorption_scale", 1.0f), 1e-3f);
            }
            m.thinWalled = on("refr_thin_walled");
        }

        // Subsurface. Redshift's classic SSS (point-based or ray-traced) renders within a few percent
        // of plain diffuse on the parts measured (2026-11-24, BSC278 scene: thin plastic tubes and a
        // cap; radius x10 and ray-traced mode too), while a real random walk through 1-2 mm parts loses
        // light out the back and shifts the colour. So for Redshift's look it's drawn as diffuse.
        // (Its settings are kept by the converter; the Standard Material's SSS is the physical one.)
        // 2026-11-24 (user): the scatter is wanted as real subsurface (its own pass, SSS Scatter to dial it),
        // so it is on again: the diffuse colour stays the overall colour, layer 1's colour x radius is
        // how far each channel travels (as the converter maps it). Ours is always ray-traced (a random
        // walk); Redshift's Point-Based mode has no twin. BV_RS_SSS_DIFFUSE=1: the diffuse stand-in.
        m.subsurfaceWeight = 0.0f;
        if (value("ms_amount", 0.0f) > 0.0f && value("ms_weight0", 1.0f) > 0.0f)
        {
            const int mode = classicSssMode();
            if (mode == 0)
                warn("Material '" + m.name + "': Redshift classic subsurface drawn as diffuse (Render Settings > "
                     "Optimize > Classic Redshift SSS is off).");
            else
            {
                m.subsurfaceWeight = value("ms_amount", 0.0f) * std::min(value("ms_weight0", 1.0f), 1.0f);
                m.subsurfaceColor = m.baseColor;
                m.subsurfaceColorTexture = m.baseColorTexture;
                const Vec3 layer = colour("ms_color0", {1.0f, 0.9f, 0.7f});
                const float radius = value("ms_radius0", 1.0f);
                m.subsurfaceRadius = {std::max(layer.x * radius, 1e-4f), std::max(layer.y * radius, 1e-4f),
                                      std::max(layer.z * radius, 1e-4f)};
                // Redshift's radius against ours, measured across a hard shadow edge on a thick slab
                // (scratchpad ssscal; Redshift's point-based and ray-traced modes agree with each other):
                // (2026-11-25, with an orthographic camera in both renderers; the first try compared
                // Redshift's orthographic view with our perspective one and was 1.3x off.)
                // The surface spread matches Redshift's Point-Based mode at 0.17 of the radius and its
                // Ray-Traced mode, a little wider, at 0.21 (ms_mode 0 / 1): within 0.03 of the lit level
                // across the edge on all three channels. On parts thinner than the radius Redshift also
                // mixes in the far side (a tube a fifth of the radius under one hard light: Redshift
                // 0.200, ours 0.238, plain diffuse 0.256); ours can't reach round. The random walk: about
                // a tenth of the radius (it sends far more through thin parts than Redshift does).
                m.subsurfaceScale = value("ms_radius_scale", 1.0f) * classicSssScale(mode, plugNamed(fn, "ms_mode").asInt());
                m.subsurfaceSpread = mode == 1;
            }
        }
        if (value("transl_weight", 0.0f) > 0.0f)
            warn("Material '" + m.name + "': translucency isn't read yet.");

        // Classic: coat_color tints the coat's reflection; coat_transmittance tints what's below
        // (measured: a coat colour of (1, .5, .28) leaves Redshift's orange plastic orange).
        readColor(fn, {"coat_color"}, m.coatTint);
        readColor(fn, {"coat_transmittance"}, m.coatColor);
        readFloat(fn, {"coat_weight"}, m.coatWeight, &m.coatWeightTexture);
        readFloat(fn, {"coat_roughness"}, m.coatRoughness, &m.coatRoughnessTexture);
        if (on("coat_isGlossiness"))
            m.coatRoughness = 1.0f - m.coatRoughness;
        m.coatIor = value("coat_ior", 1.4f);
        readColor(fn, {"sheen_color"}, m.sheenColor, &m.sheenColorTexture);
        m.sheenWeight = value("sheen_weight", 0.0f);
        m.sheenRoughness = value("sheen_roughness", 0.3f);
        if (on("sheen_isGlossiness"))
            m.sheenRoughness = 1.0f - m.sheenRoughness;
        m.rsSheen = true; // the classic Material's own, weaker sheen (measured against Redshift: see sheenBrdf)
        readColor(fn, {"emission_color"}, m.emissionColor, &m.emissionColorTexture);
        m.emissionWeight = value("emission_weight", 0.0f);
        const Vec3 oc = colour("opacity_color", {1, 1, 1});
        m.opacity = (oc.x + oc.y + oc.z) / 3.0f;
        texture(plugNamed(fn, "opacity_color"), m.opacityTexture);
        bumpInput(fn, m);
        return m;
    }

    // Materials that aren't a Standard Material: Incandescent (glow only), Material Blender,
    // Sprite (a material cut out by an image), Ray Switch / Maya surfaceShader (a colour that glows).
    Material specialMaterial(const MFnDependencyNode& fn, const std::string& type, const std::string& kind)
    {
        Material m;
        m.name = fn.name().asChar();
        auto glowOnly = [&]() {
            m.baseColor = {0, 0, 0};
            m.baseWeight = 0.0f;
            m.specularWeight = 0.0f;
            m.emissionWeight = 1.0f;
        };
        if (kind == "Incandescent")
        {
            glowOnly();
            Vec3 c = plugColor(plugNamed(fn, "color"), {1, 1, 1});
            if (plugNamed(fn, "colorMode").asInt() == 1)
                c = kelvin(plugFloat(plugNamed(fn, "temperature"), 6500.0f));
            m.emissionColor = c;
            m.emissionWeight = plugFloat(plugNamed(fn, "intensity"), 1.0f);
            if (plugNamed(fn, "colorMode").asInt() == 0)
                texture(plugNamed(fn, "color"), m.emissionColorTexture);
            m.opacity = plugFloat(plugNamed(fn, "alpha"), 1.0f);
            texture(plugNamed(fn, "alpha"), m.opacityTexture);
            if (!plugNamed(fn, "doublesided").asBool())
                warn("Incandescent '" + m.name + "': single-sided glow isn't supported yet (both sides glow).");
            return m;
        }
        if (kind == "RaySwitch" || type == "surfaceShader")
        {
            // Its colour glows as is (a Ray Switch used as the material; Maya's Surface Shader).
            glowOnly();
            const MPlug out = plugNamed(fn, "outColor");
            if (kind == "RaySwitch")
            {
                m.emissionColor = {1, 1, 1};
                m.emissionColorTexture.node = graphNode(out);
            }
            else
            {
                m.emissionColor = plugColor(plugNamed(fn, "outColor"), {0, 0, 0});
                texture(plugNamed(fn, "outColor"), m.emissionColorTexture);
            }
            return m;
        }
        if (kind == "Sprite")
        {
            // The input material, cut out where the image is below the threshold.
            const MPlug in = sourceOf(plugNamed(fn, "input"));
            if (!in.isNull())
            {
                m = material(in.node());
                m.name = fn.name().asChar();
            }
            const std::string path = plugNamed(fn, "tex0").asString().asChar();
            if (path.empty())
                return m;
            ShaderNode file;
            file.name = m.name + ".tex0";
            file.op = OpFile;
            file.file.path = path;
            file.file.colorSpace = ColorSpace::Raw;
            file.f = {1, 1, 0, 0, 0, 0, 1, 0};
            const MPlug rep = plugNamed(fn, "repeats");
            if (!rep.isNull() && rep.numChildren() >= 2)
            {
                file.f[0] = rep.child(0).asFloat();
                file.f[1] = rep.child(1).asFloat();
            }
            file.in[0].set(1, 1, 1, 1);
            file.in[2].set(1, 1, 1, 1);
            const int image = addGraphNode(file);
            ShaderNode cut;
            cut.name = m.name + ".cutout";
            cut.op = OpMath;
            cut.i[0] = MathCondition;
            cut.f[0] = 2.0f; // >
            cut.in[0].node = image;
            if (plugNamed(fn, "mode").asInt() == 1)
                cut.in[0].component = 4; // alpha
            else
            {
                ShaderNode lum;
                lum.name = m.name + ".intensity";
                lum.op = OpMath;
                lum.i[0] = MathLuminance;
                lum.in[0].node = image;
                cut.in[0].node = addGraphNode(lum);
            }
            cut.in[1].set(plugFloat(plugNamed(fn, "threshold"), 0.5f));
            cut.in[2].set(1.0f);
            cut.in[3].set(0.0f);
            m.opacityTexture = TextureRef{};
            m.opacityTexture.node = addGraphNode(cut);
            m.opacityTexture.component = 1;
            return m;
        }
        // Material Blender: base material plus up to 6 layers, each shown through its mask.
        const MPlug base = sourceOf(plugNamed(fn, "baseColor"));
        if (base.isNull())
        {
            warn("Material blender '" + m.name + "' has no base material.");
            return m;
        }
        m.blendBase = int32_t(materialIndexFor(base.node()));
        for (int k = 1; k <= 6; ++k)
        {
            const std::string n = std::to_string(k);
            const MPlug layer = sourceOf(plugNamed(fn, ("layerColor" + n).c_str()));
            if (layer.isNull())
                continue;
            const MPlug maskPlug = plugNamed(fn, ("blendColor" + n).c_str());
            TextureRef mask;
            if (!texture(maskPlug, mask))
            {
                // A plain value: a constant node.
                const Vec3 c = plugColor(maskPlug, {0, 0, 0});
                ShaderNode constant;
                constant.name = m.name + ".blend" + n;
                constant.op = OpMath;
                constant.i[0] = MathAdd;
                constant.in[0].set((c.x + c.y + c.z) / 3.0f);
                mask.node = addGraphNode(constant);
                mask.component = 1;
            }
            const bool additive = plugNamed(fn, ("additiveMode" + n).c_str()).asBool();
            const uint32_t index = materialIndexFor(layer.node());
            if (out_.scene.materials[index].blendBase >= 0)
            {
                warn("Material blender '" + m.name + "': a blender inside a blender isn't supported; layer " + n +
                     " left out.");
                continue;
            }
            if (additive)
                m.blendAdditive |= 1u << m.blendLayers.size();
            m.blendLayers.push_back({index, mask});
        }
        out_.needsFullRead = true; // IPR can't re-read a blender on its own (its layers are other materials)
        return m;
    }

    // Add Shader (as Cycles'): Shader 1 + Shader 2 + See-Through x what is behind, added, not mixed. Glowing,
    // half see-through particles: Shader 1 = an emission-only material, See-Through 1. Drawn as an additive
    // material blender (one part picked per hit, weighted so the sum comes out on average). Shadows see the
    // parts' see-through amounts added up.
    Material addShader(const MFnDependencyNode& fn)
    {
        Material m;
        m.name = fn.name().asChar();
        std::vector<uint32_t> parts;
        for (const char* attr : {"shader1", "shader2"})
        {
            const MPlug src = sourceOf(plugNamed(fn, attr));
            if (src.isNull())
                continue;
            const uint32_t index = materialIndexFor(src.node());
            if (out_.scene.materials[index].blendBase >= 0)
            {
                warn("Add Shader '" + m.name + "': a blender or Add Shader inside it isn't supported; " + attr + " left out.");
                continue;
            }
            parts.push_back(index);
        }
        const float seeThrough = std::clamp(plugFloat(plugNamed(fn, "seeThrough"), 0.0f), 0.0f, 1.0f);
        if (seeThrough > 0.0f)
        {
            Material clear;
            clear.name = m.name + " (see-through)";
            clear.opacity = 0.0f;
            clear.baseWeight = 0.0f;
            clear.specularWeight = 0.0f;
            out_.scene.materials.push_back(clear);
            out_.materialNodes.push_back(MObjectHandle());
            parts.push_back(uint32_t(out_.scene.materials.size() - 1));
        }
        if (parts.empty())
        {
            warn("Add Shader '" + m.name + "': nothing plugged in (Shader 1, Shader 2) and See-Through 0; drawn black.");
            m.baseColor = {0, 0, 0};
            m.specularWeight = 0.0f;
            return m;
        }
        float shadowSeeThrough = 0.0f;
        for (size_t k = 0; k < parts.size(); ++k)
        {
            const Material& part = out_.scene.materials[parts[k]];
            const float weight = (k + 1 == parts.size() && seeThrough > 0.0f) ? seeThrough : 1.0f;
            shadowSeeThrough += weight * (part.opacityTexture.connected() ? 0.0f : 1.0f - part.opacity);
        }
        m.blendBase = int32_t(parts[0]);
        for (size_t k = 1; k < parts.size(); ++k)
        {
            const float weight = (k + 1 == parts.size() && seeThrough > 0.0f) ? seeThrough : 1.0f;
            ShaderNode constant;
            constant.name = m.name + ".weight" + std::to_string(k);
            constant.op = OpMath;
            constant.i[0] = MathAdd;
            constant.in[0].set(weight);
            TextureRef mask;
            mask.node = addGraphNode(constant);
            mask.component = 1;
            m.blendAdditive |= 1u << m.blendLayers.size();
            m.blendLayers.push_back({parts[k], mask});
        }
        m.blendShadowOpacity = std::max(0.0f, 1.0f - shadowSeeThrough);
        out_.needsFullRead = true; // IPR re-reads it whole (its parts are other materials), as a blender
        return m;
    }

    // A node type Maya files as a material (surface / volume shader); textures and utilities aren't.
    static bool isMaterialType(const std::string& type)
    {
        if (type == "surfaceShader" || type == "shadingEngine")
            return true;
        MStringArray classes;
        MFnDependencyNode::classification(MString(type.c_str())).split(':', classes);
        for (unsigned i = 0; i < classes.length(); ++i)
        {
            const std::string c = classes[i].asChar();
            if (c.find("shader/surface") != std::string::npos || c.find("shader/volume") != std::string::npos ||
                c.find("shader/displacement") != std::string::npos)
                return true;
        }
        return false;
    }

    // Index of a material node's bv::Material (made once; also for blender layers).
    uint32_t materialIndexFor(const MObject& shader)
    {
        const MObjectHandle h(shader);
        const auto it = materialIndex_.find(h.hashCode());
        if (it != materialIndex_.end())
            return it->second;
        Material made = material(shader);
        out_.scene.materials.push_back(made);
        out_.materialNodes.push_back(MObjectHandle(shader));
        const uint32_t index = uint32_t(out_.scene.materials.size() - 1);
        materialIndex_[h.hashCode()] = index;
        return index;
    }


    // --- per-object settings ---------------------------------------------------------------------

    struct ObjectSettings
    {
        bool subdivide = false, adaptive = true, smooth = true;
        float minEdgePixels = 4.0f;
        int maxLevel = 6;
        // Maya's smooth mesh preview (3 key) level: always applied first; the render settings'
        // subdivision (Redshift / Arnold / BrianVision) then adds to it.
        int previewLevel = 0;
        bool displacement = true;
        float displacementScale = 1.0f;
        bool autoBump = false;
        bool camera = true, secondary = true, shadowCaster = true, shadowReceiver = true, reflections = true,
             refractions = true, gi = true, ao = true;
        bool matte = false, matteSecondary = false, matteBackground = true;
        float matteAlpha = 1.0f;
        bool causticCaster = false; // photon caustics (Redshift's Caustic Caster: off unless asked)
        bool motionVectors = true;
    };

    // bvObjectSettings sets in the scene, by member (object or group) -> the sets it's in.
    void collectObjectSets()
    {
        setsByMember_.clear();
        rsSetsByMember_.clear();
        MItDependencyNodes it(MFn::kPluginObjectSet);
        for (; !it.isDone(); it.next())
        {
            MFnDependencyNode fn(it.thisNode());
            // Redshift's object property sets (Mesh Parameters, Visibility, Matte) use the same
            // attribute names as ours, so they're read the same way; ours win over them.
            const MString type = fn.typeName();
            const bool redshift = type == "RedshiftMeshParameters" || type == "RedshiftVisibility" ||
                                  type == "RedshiftMatteParameters";
            if (type == "RedshiftCurveSet")
            {
                // Hair: curves in a Redshift curve set render as strands (curve()).
                MSelectionList members;
                MFnSet(it.thisNode()).getMembers(members, false);
                for (unsigned i = 0; i < members.length(); ++i)
                {
                    MObject node;
                    if (members.getDependNode(i, node))
                        curveSetByMember_[MObjectHandle(node).hashCode()] = it.thisNode();
                }
                continue;
            }
            if (type != "bvObjectSettings" && !redshift)
                continue;
            if (redshift && !plugNamed(fn, "enable").isNull() && !plugNamed(fn, "enable").asBool())
                continue; // a switched-off Redshift Visibility set
            auto& byMember = redshift ? rsSetsByMember_ : setsByMember_;
            MSelectionList members;
            MFnSet(it.thisNode()).getMembers(members, false);
            for (unsigned i = 0; i < members.length(); ++i)
            {
                MObject node;
                if (!members.getDependNode(i, node))
                    continue;
                byMember[MObjectHandle(node).hashCode()].push_back(it.thisNode());
            }
        }
    }

    // The settings for one object, from (lowest first, each overriding the last): Maya's own
    // attributes, Arnold's, Redshift's, BrianVision attributes on the object, BrianVision sets.
    ObjectSettings objectSettings(const MDagPath& shapePath)
    {
        ObjectSettings s;
        MDagPath xf = shapePath;
        xf.pop();
        MFnDependencyNode shape(shapePath.node());
        auto b = [&](const MFnDependencyNode& n, const char* a, bool& v) {
            const MPlug p = plugNamed(n, a);
            if (!p.isNull())
                v = p.asBool();
            return !p.isNull();
        };
        auto f = [&](const MFnDependencyNode& n, const char* a, float& v) {
            const MPlug p = plugNamed(n, a);
            if (!p.isNull())
                v = float(p.asDouble());
            return !p.isNull();
        };
        auto i = [&](const MFnDependencyNode& n, const char* a, int& v) {
            const MPlug p = plugNamed(n, a);
            if (!p.isNull())
                v = p.asInt();
            return !p.isNull();
        };

        // Maya: render stats and the smooth mesh preview (the 3 key).
        b(shape, "primaryVisibility", s.camera);
        b(shape, "castsShadows", s.shadowCaster);
        b(shape, "receiveShadows", s.shadowReceiver);
        b(shape, "visibleInReflections", s.reflections);
        b(shape, "visibleInRefractions", s.refractions);
        bool holdOut = false;
        if (b(shape, "holdOut", holdOut) && holdOut)
        {
            s.matte = true;
            s.matteAlpha = 0.0f;
            s.matteBackground = false;
        }
        if (plugNamed(shape, "displaySmoothMesh").asInt() != 0)
            s.previewLevel = std::max(0, plugNamed(shape, plugNamed(shape, "useSmoothPreviewForRender").asBool()
                                                              ? "smoothLevel"
                                                              : "renderSmoothLevel")
                                             .asInt());

        // Arnold
        int subdivType = 0;
        if (i(shape, "aiSubdivType", subdivType) && subdivType > 0)
        {
            s.subdivide = true;
            s.adaptive = false;
            s.smooth = subdivType == 1;
            i(shape, "aiSubdivIterations", s.maxLevel);
        }
        f(shape, "aiDispHeight", s.displacementScale);
        b(shape, "aiDispAutobump", s.autoBump);
        // Arnold's switches sit on every mesh once mtoa is loaded, all on: they may hide an object
        // but never show one that Maya's Render Stats hide (a flower with Visible in Refractions
        // off showed through glass, unlike in Redshift).
        auto hideOnly = [&](const char* a, bool& v) {
            bool on = true;
            if (b(shape, a, on) && !on)
                v = false;
        };
        hideOnly("aiVisibleInSpecularReflection", s.reflections);
        hideOnly("aiVisibleInSpecularTransmission", s.refractions);
        hideOnly("aiVisibleInDiffuseReflection", s.gi);
        bool aiMatte = false;
        if (b(shape, "aiMatte", aiMatte) && aiMatte)
        {
            s.matte = true;
            s.matteAlpha = 0.0f;
            s.matteBackground = false;
        }

        // Redshift (its attributes sit on every mesh once Redshift is loaded; read where switched on,
        // and displacement always: Redshift doesn't displace unless asked)
        bool rsSubdiv = false;
        if (b(shape, "rsEnableSubdivision", rsSubdiv) && rsSubdiv)
        {
            s.subdivide = true;
            b(shape, "rsScreenSpaceAdaptive", s.adaptive);
            b(shape, "rsDoSmoothSubdivision", s.smooth);
            f(shape, "rsMinTessellationLength", s.minEdgePixels);
            i(shape, "rsMaxTessellationSubdivs", s.maxLevel);
        }
        if (b(shape, "rsEnableDisplacement", s.displacement))
        {
            f(shape, "rsDisplacementScale", s.displacementScale);
            b(shape, "rsAutoBumpMap", s.autoBump);
        }
        {
            // (Redshift's caustic switches, read whether or not its visibility overrides are on.)
            bool any = false, refl = false, refr = false;
            b(shape, "rsCausticCaster", any);
            b(shape, "rsReflectionCausticCaster", refl);
            b(shape, "rsRefractionCausticCaster", refr);
            s.causticCaster = any || refl || refr;
        }
        bool rsVis = false;
        if (b(shape, "rsEnableVisibilityOverrides", rsVis) && rsVis)
        {
            b(shape, "rsPrimaryRayVisible", s.camera);
            b(shape, "rsSecondaryRayVisible", s.secondary);
            b(shape, "rsShadowCaster", s.shadowCaster);
            b(shape, "rsShadowReceiver", s.shadowReceiver);
            b(shape, "rsReflectionCaster", s.reflections);
            b(shape, "rsRefractionCaster", s.refractions);
            b(shape, "rsGiCaster", s.gi);
            b(shape, "rsAOCaster", s.ao);
        }
        bool rsMatte = false;
        if (b(shape, "rsMatteEnable", rsMatte) && rsMatte)
        {
            s.matte = true;
            b(shape, "rsMatteApplyToSecondaryRays", s.matteSecondary);
            b(shape, "rsMatteShowBackground", s.matteBackground);
            f(shape, "rsMatteAlpha", s.matteAlpha);
        }

        // BrianVision: the set's names with "bv" in front, on the shape or its transform, then sets
        // (on the object, its transform or any group above; nearest last, so it wins).
        auto apply = [&](const MFnDependencyNode& n, bool prefixed) {
            auto name = [&](const char* a) {
                if (!prefixed)
                    return std::string(a);
                std::string r = std::string("bv") + a;
                r[2] = char(std::toupper(r[2]));
                return r;
            };
            bool on = !prefixed;
            if (!prefixed)
                b(n, "meshOverride", on);
            if (on || (prefixed && !plugNamed(n, name("enableSubdivision").c_str()).isNull()))
            {
                b(n, name("enableSubdivision").c_str(), s.subdivide);
                b(n, name("screenSpaceAdaptive").c_str(), s.adaptive);
                b(n, name("doSmoothSubdivision").c_str(), s.smooth);
                f(n, name("minTessellationLength").c_str(), s.minEdgePixels);
                i(n, name("maxTessellationSubdivs").c_str(), s.maxLevel);
                b(n, name("enableDisplacement").c_str(), s.displacement);
                f(n, name("displacementScale").c_str(), s.displacementScale);
                b(n, name("autoBumpMap").c_str(), s.autoBump);
            }
            on = !prefixed;
            if (!prefixed)
                b(n, "visibilityOverride", on);
            if (on || (prefixed && !plugNamed(n, name("primaryRayVisible").c_str()).isNull()))
            {
                b(n, name("primaryRayVisible").c_str(), s.camera);
                b(n, name("secondaryRayVisible").c_str(), s.secondary);
                b(n, name("shadowCaster").c_str(), s.shadowCaster);
                b(n, name("shadowReceiver").c_str(), s.shadowReceiver);
                b(n, name("reflectionCaster").c_str(), s.reflections);
                b(n, name("refractionCaster").c_str(), s.refractions);
                b(n, name("giCaster").c_str(), s.gi);
                b(n, name("aoCaster").c_str(), s.ao);
            }
            b(n, name("causticCaster").c_str(), s.causticCaster);
            bool matte = false;
            if (b(n, name("matteEnable").c_str(), matte))
            {
                s.matte = matte;
                b(n, name("matteApplyToSecondaryRays").c_str(), s.matteSecondary);
                b(n, name("matteShowBackground").c_str(), s.matteBackground);
                f(n, name("matteAlpha").c_str(), s.matteAlpha);
            }
            on = !prefixed;
            if (!prefixed)
                b(n, "motionOverride", on);
            if (on || (prefixed && !plugNamed(n, name("motionVectorsEnable").c_str()).isNull()))
                b(n, name("motionVectorsEnable").c_str(), s.motionVectors);
        };
        apply(MFnDependencyNode(xf.node()), true);
        apply(shape, true);
        std::vector<MObject> chain; // the shape, its transform, groups above: nearest first
        chain.push_back(shapePath.node());
        for (MDagPath p = xf; p.length() > 0; p.pop())
            chain.push_back(p.node());
        // Redshift's sets first (they override the shape's own Redshift attributes, as in Redshift),
        // then ours; within each, the set on the nearest group wins.
        for (const auto* byMember : {&rsSetsByMember_, &setsByMember_})
            for (auto it = chain.rbegin(); it != chain.rend(); ++it)
            {
                const auto found = byMember->find(MObjectHandle(*it).hashCode());
                if (found == byMember->end())
                    continue;
                for (const MObject& set : found->second)
                    apply(MFnDependencyNode(set), false);
            }
        return s;
    }

    // How long the cage's edges are on screen, in pixels: every edge measured at its own depth
    // along the view; edges outside the frame count a quarter (Redshift's out-of-frustum factor 4)
    // and edges behind the camera not at all. Returns the 90th percentile (one level per object,
    // so a few big edges close to the camera don't decide the whole mesh).
    double cageEdgePixels(const MFnMesh& mesh) const
    {
        const bv::Camera& c = out_.scene.camera;
        MVector f(c.target.x - c.position.x, c.target.y - c.position.y, c.target.z - c.position.z);
        f.normalize();
        MVector r = f ^ MVector(c.up.x, c.up.y, c.up.z);
        r.normalize();
        const MVector u = r ^ f;
        const MPoint eye(c.position.x, c.position.y, c.position.z);
        const double tanH = (c.horizontalFilmApertureMm * 0.5) / std::max(double(c.focalLengthMm), 1e-3);
        const double tanV = tanH * double(std::max(1u, out_.settings.height)) / double(std::max(1u, out_.settings.width));
        MPointArray pts;
        mesh.getPoints(pts, MSpace::kWorld);
        MIntArray counts, verts;
        mesh.getVertices(counts, verts);
        std::vector<float> px;
        px.reserve(verts.length());
        unsigned start = 0;
        for (unsigned face = 0; face < counts.length(); ++face)
        {
            const int n = counts[face];
            for (int k = 0; k < n; ++k)
            {
                const MPoint& a = pts[verts[start + k]];
                const MPoint& b = pts[verts[start + (k + 1) % n]];
                const MVector d = (a + MVector(b)) * 0.5 - eye;
                const double z = d * f;
                if (z <= 1e-3)
                    continue;
                double p = (b - a).length() * pixelsPerCmAt1cm_ / z;
                if (std::fabs(d * r) > z * tanH * 1.05 || std::fabs(d * u) > z * tanV * 1.05)
                    p *= 0.25;
                px.push_back(float(p));
            }
            start += unsigned(n);
        }
        if (px.empty())
            return 0.0;
        const size_t i = std::min(px.size() - 1, size_t(double(px.size()) * 0.9));
        std::nth_element(px.begin(), px.begin() + i, px.end());
        return px[i];
    }

    // Subdivision level for an object: fixed, or (screen-space adaptive, as Redshift) enough that its
    // edges come out about minEdgePixels long on screen. Capped so a mesh stays under ~4 million faces.
    int subdivisionLevel(const MDagPath& path, const MFnMesh& mesh, const ObjectSettings& s)
    {
        if (!s.subdivide || s.maxLevel <= 0)
            return std::min(s.previewLevel, 8); // the 3-key smoothing alone
        int level = s.maxLevel;
        if (s.adaptive && pixelsPerCmAt1cm_ > 0.0f)
        {
            const double edgePixels = cageEdgePixels(mesh);
            lastEdgePixels_ = edgePixels;
            level = int(std::ceil(std::log2(std::max(edgePixels / std::max(s.minEdgePixels, 0.1f), 1.0))));
            // Subdivision asked for means a smooth surface, however small on screen: at least two
            // levels (close to the true smooth shape). Level 0 left a coarse cage with smoothed
            // normals, which bends light through glass all wrong.
            level = std::clamp(std::max(level, 2), 0, s.maxLevel);
            // On top of the 3-key smoothing: only as much more as the screen needs.
            level = std::max(level, s.previewLevel);
        }
        else
            level += s.previewLevel; // a fixed number of levels on top of the 3-key smoothing
        level = std::min(level, 8);
        while (level > 0 && double(mesh.numPolygons()) * std::pow(4.0, level) > 4.0e6)
        {
            --level;
            warn("'" + std::string(path.partialPathName().asChar()) +
                 "': subdivision capped so the mesh stays under 4 million faces.");
        }
        return level;
    }

    // Material index for a shading group (cached). withDisplacement false: a mesh whose displacement is
    // off gets the plain material, as in Redshift: its displacement map is neither loaded nor drawn as
    // auto bump (it was both before, which cost this scene's GPU several GB of unused maps).
    uint32_t materialForShadingGroup(const MObject& sg, bool withDisplacement = true)
    {
        MFnDependencyNode fn(sg);
        const MPlug ss = sourceOf(plugNamed(fn, "surfaceShader"));
        if (ss.isNull())
            return defaultMaterial();
        // Redshift keeps its displacement on its own shading-group attribute; Maya / Arnold on displacementShader.
        MPlug ds = sourceOf(plugNamed(fn, "rsDisplacementShader"));
        if (ds.isNull())
            ds = sourceOf(plugNamed(fn, "displacementShader"));
        if (!withDisplacement)
            ds = MPlug();
        // Redshift's shading-group bump (Shading Group > Redshift > Bump Map): applies to the whole material.
        const MPlug sgBump = sourceOf(plugNamed(fn, "rsBumpmapShader"));
        if (ds.isNull() && sgBump.isNull())
            return materialIndexFor(ss.node());
        // With a displacement shader and / or a shading-group bump: its own material entry.
        const unsigned long key = (MObjectHandle(ss.node()).hashCode() * 31ul +
                                   (ds.isNull() ? 0ul : MObjectHandle(ds.node()).hashCode())) * 31ul +
                                  (sgBump.isNull() ? 0ul : MObjectHandle(sgBump.node()).hashCode());
        const auto it = displacedIndex_.find(key);
        if (it != displacedIndex_.end())
            return it->second;
        Material m = material(ss.node());
        if (!sgBump.isNull())
            shadingGroupBump(sgBump, m);
        if (!ds.isNull())
            readDisplacement(MFnDependencyNode(ds.node()), m);
        if (m.displacement.connected() && !m.bumpMap.connected() && !m.normalMap.connected())
        {
            // For auto bump: the displacement map as the material's bump, at the displacement's
            // height (objects that don't ask for auto bump get recomputed normals instead).
            m.bumpMap = m.displacement;
            const float span = m.displacementOldMax - m.displacementOldMin;
            m.bumpHeight = m.displacementScale * (span != 0.0f ? (m.displacementNewMax - m.displacementNewMin) / span : 1.0f);
        }
        out_.scene.materials.push_back(m);
        out_.materialNodes.push_back(MObjectHandle(ss.node()));
        const uint32_t index = uint32_t(out_.scene.materials.size() - 1);
        displacedIndex_[key] = index;
        return index;
    }

    // A shading group's bump on its material. A material's own bump / normal map wins (only filled where it
    // has none). A Material Blender: each of its materials gets its own copy with the bump, so every layer
    // shows it, as in Redshift.
    void shadingGroupBump(const MPlug& bump, Material& m)
    {
        auto withBump = [&](Material& target) {
            if (target.bumpMap.connected() || target.normalMap.connected())
                return false;
            bumpFrom(bump, target);
            return target.bumpMap.connected() || target.normalMap.connected();
        };
        if (m.blendBase < 0)
        {
            withBump(m);
            return;
        }
        auto copyWithBump = [&](uint32_t index) -> uint32_t {
            Material copy = out_.scene.materials[index];
            if (!withBump(copy))
                return index;
            out_.scene.materials.push_back(copy);
            out_.materialNodes.push_back(out_.materialNodes[index]);
            return uint32_t(out_.scene.materials.size() - 1);
        };
        m.blendBase = int32_t(copyWithBump(uint32_t(m.blendBase)));
        for (auto& layer : m.blendLayers)
            layer.first = copyWithBump(layer.first);
    }

    // Maya's displacementShader, Redshift Displacement, bvDisplacement: the height map.
    void readDisplacement(const MFnDependencyNode& d, Material& m)
    {
        const std::string type = d.typeName().asChar();
        if (type == "displacementShader")
        {
            texture(plugNamed(d, "displacement"), m.displacement);
            m.displacementScale = plugFloat(plugNamed(d, "scale"), 1.0f);
            if (!sourceOf(plugNamed(d, "vectorDisplacement")).isNull())
            {
                // Maya's Vector Displacement: Vector Space 0 world, 1 object, 2 tangent.
                TextureRef vector;
                texture(plugNamed(d, "vectorDisplacement"), vector);
                if (vector.connected())
                {
                    m.displacement = vector;
                    const int space = plugNamed(d, "vectorSpace").asInt();
                    m.displacementVector = space == 2 ? 2 : 1;
                    if (space == 0)
                        warn("'" + std::string(d.name().asChar()) + "': world-space vector displacement is read as object space.");
                }
            }
        }
        else if (stripPrefix(type) == "Displacement")
        {
            texture(plugNamed(d, "texMap"), m.displacement);
            m.displacementScale = plugFloat(plugNamed(d, "scale"), 1.0f);
            m.displacementOldMin = plugFloat(plugNamed(d, "oldrange_min"), 0.0f);
            m.displacementOldMax = plugFloat(plugNamed(d, "oldrange_max"), 1.0f);
            m.displacementNewMin = plugFloat(plugNamed(d, "newrange_min"), 0.0f);
            m.displacementNewMax = plugFloat(plugNamed(d, "newrange_max"), 1.0f);
            {
                // bvDisplacement's Center: that map value doesn't move the surface (the new range is shifted so the
                // remapped centre lands on 0).
                const float shift = displacementCenterShift(d, m.displacementOldMin, m.displacementOldMax,
                                                            m.displacementNewMin, m.displacementNewMax);
                m.displacementNewMin -= shift;
                m.displacementNewMax -= shift;
            }
            if (plugNamed(d, "map_encoding").asInt() != 2)
            {
                // Vector map: Space 0 world, 1 object, 2 tangent (Redshift's numbers).
                const int space = plugNamed(d, "space_type").isNull() ? 1 : plugNamed(d, "space_type").asInt();
                m.displacementVector = space == 2 ? 2 : 1;
                if (space == 0)
                    warn("'" + std::string(d.name().asChar()) + "': world-space vector displacement is read as object space.");
            }
        }
        else if (stripPrefix(type) == "DisplacementBlender")
        {
            // Redshift's Displacement Blender: the base, then each input by its weight: Additive on = added
            // on top, off = mixed over what is below (as layers). Heights only. The mixing rule is read from
            // the attribute names, not measured against Redshift.
            const std::string name = d.name().asChar();
            int acc = -1;
            const MPlug base = sourceOf(plugNamed(d, "baseInput"));
            if (!base.isNull())
                acc = displacementHeightNode(MFnDependencyNode(base.node()));
            const bool additive = plugNamed(d, "additive").asBool();
            for (int k = 0; k < 3; ++k)
            {
                const MPlug in = sourceOf(plugNamed(d, ("displaceInput" + std::to_string(k)).c_str()));
                const float w = plugFloat(plugNamed(d, ("displaceWeight" + std::to_string(k)).c_str()), 0.0f);
                if (in.isNull() || w == 0.0f)
                    continue;
                const int h = displacementHeightNode(MFnDependencyNode(in.node()));
                if (h < 0)
                    continue;
                ShaderNode n;
                n.name = name + ".layer" + std::to_string(k);
                n.op = OpMath;
                if (acc < 0 || additive)
                {
                    ShaderNode mul;
                    mul.name = n.name + ".weighted";
                    mul.op = OpMath;
                    mul.i[0] = MathMultiply;
                    mul.in[0].node = h;
                    mul.in[1].set(w);
                    const int weighted = addGraphNode(mul);
                    if (acc < 0)
                    {
                        acc = weighted;
                        continue;
                    }
                    n.i[0] = MathAdd;
                    n.in[0].node = acc;
                    n.in[1].node = weighted;
                }
                else
                {
                    n.i[0] = MathMix; // acc + (h - acc) * w
                    n.in[0].node = acc;
                    n.in[1].node = h;
                    n.in[2].set(w);
                }
                acc = addGraphNode(n);
            }
            if (acc >= 0)
            {
                m.displacement = TextureRef{};
                m.displacement.node = acc;
                m.displacement.component = 0;
                m.displacementScale = 1.0f; // (scales and ranges are inside the graph)
                m.displacementOldMin = m.displacementNewMin = 0.0f;
                m.displacementOldMax = m.displacementNewMax = 1.0f;
                m.displacementVector = 0;
            }
        }
        else
            warn("UNSUPPORTED: " + std::string(d.name().asChar()) + " (" + type + "): not supported as a displacement shader; no displacement.");
    }

    // What bvDisplacement's Center value remaps to (0 when Use Center is off or the node has none).
    float displacementCenterShift(const MFnDependencyNode& d, float oldMin, float oldMax, float newMin, float newMax)
    {
        const MPlug on = plugNamed(d, "bv_center_enable");
        if (on.isNull() || !on.asBool())
            return 0.0f;
        const float c = plugFloat(plugNamed(d, "bv_center"), 0.5f);
        const float t = oldMax - oldMin != 0.0f ? (c - oldMin) / (oldMax - oldMin) : 0.0f;
        return newMin + t * (newMax - newMin);
    }

    // One Redshift Displacement node (for the Displacement Blender) as a height graph in cm:
    // map x a + b, with its old / new range and scale folded into a and b. -1 if it can't be one.
    int displacementHeightNode(const MFnDependencyNode& d)
    {
        const std::string name = d.name().asChar();
        if (stripPrefix(d.typeName().asChar()) != "Displacement")
        {
            warn("'" + name + "' in a Displacement Blender: only Displacement nodes are read.");
            return -1;
        }
        if (plugNamed(d, "map_encoding").asInt() != 2)
        {
            warn("'" + name + "': vector displacement in a Displacement Blender isn't supported (left out).");
            return -1;
        }
        const MPlug tex = sourceOf(plugNamed(d, "texMap"));
        if (tex.isNull())
            return -1;
        const int t = graphNode(tex);
        if (t < 0)
            return -1;
        const float scale = plugFloat(plugNamed(d, "scale"), 1.0f);
        const float oldMin = plugFloat(plugNamed(d, "oldrange_min"), 0.0f), oldMax = plugFloat(plugNamed(d, "oldrange_max"), 1.0f);
        const float newMin = plugFloat(plugNamed(d, "newrange_min"), 0.0f), newMax = plugFloat(plugNamed(d, "newrange_max"), 1.0f);
        const float span = oldMax - oldMin != 0.0f ? (newMax - newMin) / (oldMax - oldMin) : 1.0f;
        ShaderNode mul;
        mul.name = name + ".height";
        mul.op = OpMath;
        mul.i[0] = MathMultiply;
        mul.in[0].node = t;
        mul.in[0].component = componentOf(tex);
        mul.in[1].set(scale * span);
        ShaderNode add;
        add.name = name + ".heightOffset";
        add.op = OpMath;
        add.i[0] = MathAdd;
        add.in[0].node = addGraphNode(mul);
        add.in[1].set(scale * (newMin - oldMin * span - displacementCenterShift(d, oldMin, oldMax, newMin, newMax)));
        return addGraphNode(add);
    }

    uint32_t defaultMaterial()
    {
        if (defaultMaterial_ < 0)
        {
            Material m;
            m.name = "(no material)";
            out_.scene.materials.push_back(m);
            out_.materialNodes.push_back(MObjectHandle());
            defaultMaterial_ = int(out_.scene.materials.size() - 1);
        }
        return uint32_t(defaultMaterial_);
    }

    // The material of a shape that takes one for the whole of it (particles).
    uint32_t materialOfShape(const MDagPath& path)
    {
        MFnDagNode fn(path);
        MObjectArray sets, components;
        fn.getConnectedSetsAndMembers(path.instanceNumber(), sets, components, true);
        for (unsigned i = 0; i < sets.length(); ++i)
            if (sets[i].hasFn(MFn::kShadingEngine))
                return materialForShadingGroup(sets[i]);
        return defaultMaterial();
    }

    struct PendingSpheres
    {
        bv::SphereSet set;
        Instance instance;
        MDagPath path;
    };
    std::vector<PendingSpheres> pendingSpheres_;
    std::vector<uint32_t> sphereInstances_;

    enum ParticleMode { Spheres, InstancedObjects, Points, Dot, Circle, CircleFilled, Square, Streak };

    static bv::Vec3 particleVector(const MVector& v)
    {
        return {float(v.x), float(v.y), float(v.z)};
    }

    static MObject particleArray(const MFnParticleSystem& fn, const char* name, MFnData::Type type)
    {
        // A name can also belong to an ordinary nParticle plug (such as color).
        const MPlug plug = plugNamed(MFnDependencyNode(fn.object()), name);
        if (plug.isNull() || !plug.attribute().hasFn(MFn::kTypedAttribute) ||
            MFnTypedAttribute(plug.attribute()).attrType() != type)
            return MObject{};
        return plug.asMObject();
    }

    static MVectorArray particleVectors(const MFnParticleSystem& fn, const char* name)
    {
        const MObject data = particleArray(fn, name, MFnData::kVectorArray);
        return data.isNull() ? MVectorArray{} : MFnVectorArrayData(data).array();
    }

    static MDoubleArray particleScalars(const MFnParticleSystem& fn, const char* name)
    {
        const MObject data = particleArray(fn, name, MFnData::kDoubleArray);
        return data.isNull() ? MDoubleArray{} : MFnDoubleArrayData(data).array();
    }

    static double particleScale(const MVector& v)
    {
        return (std::abs(v.x) + std::abs(v.y) + std::abs(v.z)) / 3.0;
    }

    // --- Particle Info: per-particle records the bvParticleInfo node reads (only when the scene has one) ------

    bool particleInfo_ = false; // a bvParticleInfo node is in the scene

    // What a particle source knows besides position and radius (arrays may be empty: not there).
    struct ParticleInfoData
    {
        MDoubleArray id, age, life, opacity;
        MVectorArray velocity, colour;
    };

    static MDoubleArray firstScalars(const std::function<MDoubleArray(const char*)>& get, std::initializer_list<const char*> names,
                                     unsigned count)
    {
        for (const char* n : names)
        {
            MDoubleArray a = get(n);
            if (a.length() == count && count)
                return a;
        }
        return {};
    }

    static MVectorArray firstVectors(const std::function<MVectorArray(const char*)>& get, std::initializer_list<const char*> names,
                                     unsigned count)
    {
        for (const char* n : names)
        {
            MVectorArray a = get(n);
            if (a.length() == count && count)
                return a;
        }
        return {};
    }

    // Maya particles / nParticles.
    static ParticleInfoData particleInfoOf(MFnParticleSystem& fn, unsigned count)
    {
        ParticleInfoData d;
        MIntArray ids;
        fn.particleIds(ids);
        if (ids.length() == count)
            for (unsigned i = 0; i < count; ++i)
                d.id.append(double(ids[i]));
        fn.age(d.age);
        if (d.age.length() != count)
            d.age.clear();
        auto scalars = [&](const char* n) { return particleScalars(fn, n); };
        auto vectors = [&](const char* n) { return particleVectors(fn, n); };
        d.life = firstScalars(scalars, {"lifespanPP", "finalLifespanPP"}, count);
        d.opacity = firstScalars(scalars, {"opacityPP"}, count);
        fn.velocity(d.velocity);
        if (d.velocity.length() != count)
            d.velocity.clear();
        d.colour = firstVectors(vectors, {"rgbPP", "Cd", "color"}, count);
        return d;
    }

    // Alembic points, instancer input (particles, MASH): arrays by name.
    static ParticleInfoData particleInfoOf(MFnArrayAttrsData& a, unsigned count)
    {
        ParticleInfoData d;
        auto scalars = [&](const char* n) { return pointScalars(a, n); };
        auto vectors = [&](const char* n) { return pointVectors(a, n); };
        d.id = firstScalars(scalars, {"id", "particleId", "ids", "particleIds"}, count);
        d.age = firstScalars(scalars, {"age"}, count);
        d.life = firstScalars(scalars, {"lifespanPP", "finalLifespanPP", "lifespan", "lifetime", "life"}, count);
        d.opacity = firstScalars(scalars, {"opacityPP", "opacity", "alpha", "Color_w"}, count);
        d.velocity = firstVectors(vectors, {"velocity", "v", "vel"}, count);
        d.colour = firstVectors(vectors, {"rgbPP", "Cd", "color", "colour"}, count);
        return d;
    }

    // The four records of particle i: (id, age, lifetime, size), (velocity, speed), (colour, opacity), (position, 1).
    // Velocity and position in world space (world = the points' own space to world).
    static std::array<std::array<float, 4>, 4> particleRecords(const ParticleInfoData& d, unsigned i, double size,
                                                               const MPoint& worldPos, const MMatrix& world)
    {
        std::array<std::array<float, 4>, 4> r{};
        r[0] = {float(i < d.id.length() ? d.id[i] : double(i)), float(i < d.age.length() ? d.age[i] : 0.0),
                float(i < d.life.length() ? d.life[i] : 0.0), float(size)};
        const MVector v = i < d.velocity.length() ? d.velocity[i] * world : MVector();
        r[1] = {float(v.x), float(v.y), float(v.z), float(v.length())};
        const MVector c = i < d.colour.length() ? d.colour[i] : MVector(1, 1, 1);
        r[2] = {float(c.x), float(c.y), float(c.z), float(i < d.opacity.length() ? d.opacity[i] : 1.0)};
        r[3] = {float(worldPos.x), float(worldPos.y), float(worldPos.z), 1.0f};
        return r;
    }

    static constexpr const char* kParticleRecordNames[4] = {BV_PARTICLE_INFO_A, BV_PARTICLE_INFO_V, BV_PARTICLE_INFO_C,
                                                           BV_PARTICLE_INFO_P};

    // Sphere sets: one attribute set per record; sphere k came from source particle kept[k] (all when empty).
    void addParticleInfo(bv::SphereSet& set, const ParticleInfoData& d, const std::vector<unsigned>& kept, const MMatrix& world)
    {
        if (!particleInfo_)
            return;
        const double worldScale = ((MVector::xAxis * world).length() + (MVector::yAxis * world).length() +
                                   (MVector::zAxis * world).length()) / 3.0;
        bv::AttributeSet sets[4];
        for (int k = 0; k < 4; ++k)
        {
            sets[k].name = kParticleRecordNames[k];
            sets[k].values.reserve(set.spheres.size());
        }
        for (size_t s = 0; s < set.spheres.size(); ++s)
        {
            const unsigned i = kept.empty() ? unsigned(s) : kept[s];
            const auto& sp = set.spheres[s];
            const auto r = particleRecords(d, i, sp[3] * worldScale, MPoint(sp[0], sp[1], sp[2]) * world, world);
            for (int k = 0; k < 4; ++k)
                sets[k].values.push_back(r[size_t(k)]);
        }
        for (auto& a : sets)
            set.attributes.push_back(std::move(a));
    }

    // Instancer copies: the records as the last copy's user data (size = the particle's scale, position = the
    // particle's, world space).
    void addParticleInfo(std::vector<std::vector<std::pair<std::string, std::array<float, 4>>>>& userData, size_t copies,
                         const ParticleInfoData& d, unsigned i, double size, const MPoint& worldPos, const MMatrix& pointsWorld)
    {
        if (!particleInfo_ || !copies)
            return;
        const auto r = particleRecords(d, i, size, worldPos, pointsWorld);
        userData.resize(copies);
        for (int k = 0; k < 4; ++k)
            userData.back().push_back({kParticleRecordNames[k], r[size_t(k)]});
    }

    static Instance particleInstance(const MDagPath& path, const ObjectSettings& settings)
    {
        MDagPath xf = path;
        xf.pop();
        Instance inst;
        inst.transform = toTransform(path.inclusiveMatrix());
        inst.name = xf.partialPathName().asChar();
        inst.visibleToCamera = settings.camera;
        inst.castsShadows = settings.shadowCaster;
        inst.receivesShadows = settings.shadowReceiver;
        inst.visibleInReflections = settings.reflections && settings.secondary;
        inst.visibleInRefractions = settings.refractions && settings.secondary;
        inst.visibleToGI = settings.gi && settings.secondary;
        inst.visibleToAO = settings.ao;
        inst.matte = settings.matte;
        inst.matteSecondary = settings.matteSecondary;
        inst.matteShowBackground = settings.matteBackground;
        inst.matteAlpha = settings.matteAlpha;
        inst.causticCaster = settings.causticCaster;
        return inst;
    }

    static void particleColours(bv::SphereSet& set, const char* name, const MVectorArray& values)
    {
        bv::AttributeSet colours;
        colours.name = name;
        colours.values.reserve(values.length());
        for (unsigned i = 0; i < values.length(); ++i)
            colours.values.push_back({float(values[i].x), float(values[i].y), float(values[i].z), 1.0f});
        set.attributes.push_back(std::move(colours));
    }

    static MDoubleArray particleSpin(MFnParticleSystem& fn, unsigned count)
    {
        for (const char* name : {"rotationPP", "spriteTwistPP", "rotation"})
        {
            MDoubleArray angles = particleScalars(fn, name);
            if (angles.length() == count)
                return angles;
            const MVectorArray euler = particleVectors(fn, name);
            if (euler.length() == count)
            {
                angles.clear();
                for (unsigned i = 0; i < count; ++i)
                    angles.append(euler[i].z);
                return angles;
            }
        }
        return {};
    }

    int particleAttribute(const std::string& name)
    {
        ShaderNode node;
        node.op = OpAttribute;
        node.attribute = name;
        node.in[0].set(1.0f);
        node.in[1].set(1.0f);
        node.f[0] = 1.0f;
        return addGraphNode(std::move(node));
    }

    void multiplyParticleAttribute(TextureRef& texture, const std::string& name, NodeInput value)
    {
        value.node = texture.node;
        value.component = texture.component;
        if (!texture.path.empty())
        {
            ShaderNode file;
            file.op = OpFile;
            file.file = texture;
            file.f = {texture.uvScale.x, texture.uvScale.y, texture.uvOffset.x, texture.uvOffset.y, 0, 0, 1};
            file.in[0].set(1.0f);
            file.in[2] = value;
            value.node = addGraphNode(std::move(file));
            value.component = uint32_t(texture.channel);
        }
        ShaderNode multiply;
        multiply.op = OpMath;
        multiply.i[0] = MathMultiply;
        multiply.in[0].node = particleAttribute(name);
        multiply.in[1] = value;
        texture = TextureRef{};
        texture.node = addGraphNode(std::move(multiply));
    }

    uint32_t particleMaterial(const MDagPath& path, const MObject& settings, const bv::SphereSet& data, bool sprite)
    {
        const bool hasSet = !settings.isNull();
        MFnDependencyNode s(settings);
        const int overrideMaterial = hasSet ? hairShaderOn(s, {"particleShader", "shader"}) : -1;
        const uint32_t sourceId = overrideMaterial >= 0 ? uint32_t(overrideMaterial) : materialOfShape(path);
        const bool glow = hasSet && plugNamed(s, "particleShading").asInt() == 1;
        const bool builtInGlow = glow && overrideMaterial < 0;
        const auto findAttribute = [&](const char* name) { // (ignoring case: C4D's points say "Color")
            return std::find_if(data.attributes.begin(), data.attributes.end(),
                                [&](const bv::AttributeSet& a) { return _stricmp(a.name.c_str(), name) == 0; });
        };
        std::string colour;
        for (const char* name : {"rgbPP", "Cd", "color", "colour"})
            if (const auto found = findAttribute(name); found != data.attributes.end())
            {
                colour = found->name;
                break;
            }
        const auto opacity = findAttribute("opacityPP");
        const bool hasOpacity = opacity != data.attributes.end();
        Material m = out_.scene.materials[sourceId];
        const bool tint = (sprite || glow) && !colour.empty() && !m.baseColorTexture.connected();
        if (!glow && !hasOpacity && !tint)
            return sourceId;

        if (glow)
        {
            const Material source = m;
            m = Material{};
            m.name = builtInGlow ? "(particle glow)" : source.name;
            m.baseWeight = m.specularWeight = 0.0f;
            m.emissionColor = builtInGlow ? bv::Vec3{1, 1, 1} : source.emissionColor;
            m.emissionColorTexture = builtInGlow ? TextureRef{} : source.emissionColorTexture;
            m.emissionWeight = plugFloat(plugNamed(s, "particleGlowIntensity"), 1.0f) *
                               (builtInGlow ? 1.0f : source.emissionWeight);
            m.opacity = source.opacity;
            m.opacityTexture = source.opacityTexture;
            if (!colour.empty())
            {
                NodeInput value;
                value.set(m.emissionColor.x, m.emissionColor.y, m.emissionColor.z);
                multiplyParticleAttribute(m.emissionColorTexture, colour, value);
            }
        }
        else if (tint)
            m.baseColorTexture.node = particleAttribute(colour);

        if (hasOpacity)
        {
            NodeInput value;
            value.set(m.opacity);
            multiplyParticleAttribute(m.opacityTexture, "opacityPP", value);
        }
        out_.particleMaterialOverrides = true;
        out_.scene.materials.push_back(std::move(m));
        out_.materialNodes.emplace_back();
        return uint32_t(out_.scene.materials.size() - 1);
    }

    void finishParticles(PendingSpheres& pending, const MObject& set, ParticleMode mode,
                         const MVectorArray& velocities, const MDoubleArray& spin)
    {
        const size_t count = pending.set.spheres.size();
        if (!count)
            return;
        const bool sprite = mode >= Dot && mode <= Streak;
        const auto settings = objectSettings(pending.path);
        pending.instance = particleInstance(pending.path, settings);
        pending.set.materialId = particleMaterial(pending.path, set, pending.set, sprite);
        const double seconds = (motionClose - motionOpen) / MTime(1.0, MTime::kSeconds).as(MTime::uiUnit());
        if (motionVectors && sampleDeformation && settings.motionVectors && velocities.length() == count)
        {
            bool moving = false;
            for (unsigned i = 0; i < count && !moving; ++i)
                moving = velocities[i].length() > 1e-6;
            if (moving)
                for (unsigned i = 0; i < count; ++i)
                    pending.set.motion.push_back(particleVector(velocities[i] * seconds));
        }

        out_.particleCount += uint32_t(count);
        if (sprite)
            particleSprites(pending, MFnDependencyNode(set), mode, velocities, spin, seconds);
        else
            pendingSpheres_.push_back(std::move(pending));
    }

    void particleSprites(PendingSpheres& pending, const MFnDependencyNode& settings, ParticleMode mode,
                         const MVectorArray& velocities, const MDoubleArray& spin, double seconds)
    {
        constexpr double pi = 3.14159265358979323846;
        const Camera& camera = out_.scene.camera;
        const MPoint eye(camera.position.x, camera.position.y, camera.position.z);
        const MVector forward = (MPoint(camera.target.x, camera.target.y, camera.target.z) - eye).normal();
        const MVector right = (forward ^ MVector(camera.up.x, camera.up.y, camera.up.z)).normal();
        const MVector up = right ^ forward;
        const MMatrix world = pending.path.inclusiveMatrix();
        const MMatrix inverse = world.inverse();
        const MVector normal = (-forward).transformAsNormal(inverse);
        const double worldScale = ((MVector::xAxis * world).length() + (MVector::yAxis * world).length() +
                                   (MVector::zAxis * world).length()) / 3.0;
        const double dotSize = std::max(0.01f, plugFloat(plugNamed(settings, "particleDotSize"), 4.0f));
        const double ring = std::clamp(double(plugFloat(plugNamed(settings, "particleRingThickness"), 0.2f)), 0.001, 1.0);
        const double streakLength = std::max(0.0f, plugFloat(plugNamed(settings, "particleStreakLength"), 1.0f));
        const bool roundEnds = plugNamed(settings, "particleStreakRoundEnds").asBool();

        Mesh mesh;
        mesh.materialId = pending.set.materialId;
        for (const auto& attribute : pending.set.attributes)
            mesh.attributes.push_back({attribute.name, {}});
        for (size_t i = 0; i < pending.set.spheres.size(); ++i)
        {
            const auto& p = pending.set.spheres[i];
            const MPoint centre(p[0], p[1], p[2]);
            const double depth = ((centre * world) - eye) * forward;
            if (camera.orthographicWidth <= 0.0f && depth <= 0.0)
                continue;
            // The sprite is parallel to the image plane, so its entire face projects at this scale.
            const double pixelsPerCm = camera.orthographicWidth > 0.0f
                ? double(out_.settings.width) / camera.orthographicWidth
                : pixelsPerCmAt1cm_ / std::max(depth, 1e-5);
            double radius = mode == Dot ? dotSize * 0.5 / pixelsPerCm : p[3] * worldScale;
            if (!std::isfinite(radius) || radius <= 0.0)
                continue;
            double stretch = 0.0;
            MVector x = right, y = up;
            if (mode == Square && i < spin.length() && std::isfinite(spin[unsigned(i)]))
            {
                const double angle = spin[unsigned(i)] * pi / 180.0;
                x = right * std::cos(angle) + up * std::sin(angle);
                y = x ^ forward;
            }
            if (mode == Streak)
            {
                radius *= 0.5; // full streak width equals the particle radius
                if (i < velocities.length())
                {
                    const MVector velocity = velocities[unsigned(i)] * world;
                    const MVector projected = velocity - forward * (velocity * forward);
                    const double speed = projected.length();
                    if (std::isfinite(speed) && speed > 1e-8)
                    {
                        stretch = 0.5 * speed * seconds * streakLength;
                        x = projected / speed;
                        y = x ^ forward;
                    }
                }
            }
            const MVector localX = x * inverse, localY = y * inverse;
            const auto vertex = [&](double u, double v) {
                const MPoint pos = centre + localX * u + localY * v;
                mesh.positions.push_back({float(pos.x), float(pos.y), float(pos.z)});
                mesh.normals.push_back(particleVector(normal));
                mesh.uvs.push_back({float(0.5 + u / (2.0 * (radius + stretch))), float(0.5 + v / (2.0 * radius))});
                if (!pending.set.motion.empty())
                    mesh.motion.push_back(pending.set.motion[i]);
                for (size_t a = 0; a < mesh.attributes.size(); ++a)
                    mesh.attributes[a].values.push_back(pending.set.attributes[a].values[i]);
            };

            const uint32_t first = uint32_t(mesh.positions.size());
            if (mode == Square || (mode == Streak && !roundEnds))
            {
                const double halfLength = radius + stretch;
                vertex(-halfLength, -radius);
                vertex(halfLength, -radius);
                vertex(halfLength, radius);
                vertex(-halfLength, radius);
                mesh.indices.insert(mesh.indices.end(), {first, first + 1, first + 2, first, first + 2, first + 3});
                continue;
            }

            // Limit the gap between each chord and the projected circle to a quarter pixel.
            const double pixelRadius = radius * pixelsPerCm;
            const double halfStep = std::acos(std::clamp(1.0 - 0.25 / pixelRadius, -1.0, 1.0));
            const uint32_t sides = uint32_t(std::ceil(std::clamp(pi / halfStep, 12.0, 256.0)));
            const bool ringMesh = mode == Circle && ring < 1.0;
            const bool capsule = mode == Streak && stretch > 0.0;
            if (!ringMesh)
                vertex(0, 0);
            const uint32_t rim = uint32_t(mesh.positions.size());
            const uint32_t arc = (sides + 1) / 2;
            const uint32_t segments = capsule ? 2 * (arc + 1) : sides;
            for (uint32_t k = 0; k < segments; ++k)
            {
                const double angle = capsule ? -pi * 0.5 + pi * (k % (arc + 1)) / arc + (k > arc ? pi : 0.0)
                                             : 2.0 * pi * k / sides;
                const double u = radius * std::cos(angle), v = radius * std::sin(angle);
                vertex(u + (capsule ? (k <= arc ? stretch : -stretch) : 0.0), v);
                if (ringMesh)
                    vertex(u * (1.0 - ring), v * (1.0 - ring));
            }
            for (uint32_t k = 0; k < segments; ++k)
            {
                const uint32_t next = (k + 1) % segments;
                if (ringMesh)
                {
                    const uint32_t a = rim + 2 * k, b = rim + 2 * next;
                    mesh.indices.insert(mesh.indices.end(), {a, b, a + 1, a + 1, b, b + 1});
                }
                else
                    mesh.indices.insert(mesh.indices.end(), {first, rim + k, rim + next});
            }
        }

        if (mesh.indices.empty())
            return;
        out_.cameraFacingParticles = true;
        out_.triangleCount += uint32_t(mesh.indices.size() / 3);
        pending.instance.geometry = uint32_t(out_.scene.meshes.size());
        out_.scene.meshes.push_back(std::move(mesh));
        out_.scene.instances.push_back(std::move(pending.instance));
        out_.instancePaths.push_back(pending.path);
    }

    void particles(const MDagPath& path)
    {
        MStatus status;
        MFnParticleSystem fn(path, &status);
        if (!status || fn.count() == 0)
            return;
        const MObject set = particleSetFor(path);
        MFnDependencyNode settings(set);
        const auto mode = set.isNull() ? Spheres : ParticleMode(plugNamed(settings, "particleInstanceMode").asInt());
        if (mode == InstancedObjects)
            return; // copies were collected before the meshes

        MVectorArray positions, velocity;
        fn.position(positions);
        fn.velocity(velocity);
        const unsigned count = positions.length();
        const MPlug shapeRadius = plugNamed(MFnDependencyNode(path.node()), "radius");
        const double fallback = set.isNull() ? 0.5 : plugFloat(plugNamed(settings, "particleRadius"), 0.1f);
        const double radius = mode == Points || shapeRadius.isNull() ? fallback : shapeRadius.asDouble();
        const double size = set.isNull() ? 1.0 : plugFloat(plugNamed(settings, "particleRadiusScale"), 1.0f);
        const MDoubleArray radiusPP = particleScalars(fn, "radiusPP");
        const MDoubleArray radiusArray = particleScalars(fn, "radius");
        const MVectorArray scale = particleVectors(fn, "scale");
        const MDoubleArray uniformScale = particleScalars(fn, "scale");
        PendingSpheres pending;
        pending.path = path;
        pending.set.spheres.reserve(count);
        for (unsigned i = 0; i < count; ++i)
        {
            double r = radius;
            if (mode != Points)
            {
                if (radiusPP.length() == count)
                    r = radiusPP[i];
                else if (radiusArray.length() == count)
                    r = radiusArray[i];
                else if (scale.length() == count)
                    r = particleScale(scale[i]);
                else if (uniformScale.length() == count)
                    r = uniformScale[i];
            }
            pending.set.spheres.push_back({float(positions[i].x), float(positions[i].y), float(positions[i].z),
                                           float(std::max(r * size, 1e-5))});
        }
        for (const char* name : {"rgbPP", "Cd", "color"})
        {
            const MVectorArray rgb = particleVectors(fn, name);
            if (count && rgb.length() == count)
                particleColours(pending.set, name, rgb);
        }
        const MDoubleArray opacity = particleScalars(fn, "opacityPP");
        if (count && opacity.length() == count)
        {
            bv::AttributeSet alpha;
            alpha.name = "opacityPP";
            alpha.values.reserve(count);
            for (unsigned i = 0; i < count; ++i)
            {
                const float value = float(std::clamp(opacity[i], 0.0, 1.0));
                alpha.values.push_back({value, value, value, value});
            }
            pending.set.attributes.push_back(std::move(alpha));
        }
        if (particleInfo_)
            addParticleInfo(pending.set, particleInfoOf(fn, count), {}, path.inclusiveMatrix());
        finishParticles(pending, set, mode, velocity, mode == Square ? particleSpin(fn, count) : MDoubleArray{});
    }


    // --- hair ----------------------------------------------------------------------------------------

    // Strands collected per (group, material) in world space: one curve set each.
    struct PendingCurves
    {
        bv::CurveSet set;
        Instance instance;
        MDagPath path;
        bool objectSpace = false; // strands in the shape's own space (fur): IPR moves can use the path
    };
    std::vector<PendingCurves> pendingCurves_;
    std::map<std::pair<std::string, uint32_t>, size_t> curveGroups_;
    std::unordered_map<unsigned long, MObject> curveSetByMember_; // Redshift curve sets, by member
    int defaultHair_ = -1;

    uint32_t defaultHairMaterial()
    {
        if (defaultHair_ < 0)
        {
            Material m;
            m.name = "(default hair)";
            m.hair = true;
            m.metalness = 0.5f;
            m.specularRoughness = 0.3f;
            m.specularIor = 1.55f;
            out_.scene.materials.push_back(m);
            out_.materialNodes.push_back(MObjectHandle());
            defaultHair_ = int(out_.scene.materials.size() - 1);
        }
        return uint32_t(defaultHair_);
    }

    PendingCurves& curveGroup(const std::string& name, uint32_t material, const MDagPath& from)
    {
        const auto key = std::make_pair(name, material);
        const auto it = curveGroups_.find(key);
        if (it != curveGroups_.end())
            return pendingCurves_[it->second];
        curveGroups_[key] = pendingCurves_.size();
        pendingCurves_.emplace_back();
        PendingCurves& p = pendingCurves_.back();
        p.set.materialId = material;
        const ObjectSettings settings = objectSettings(from);
        Instance& inst = p.instance;
        inst.transform = bv::identityTransform(); // (points are in world space)
        inst.name = name;
        inst.visibleToCamera = settings.camera;
        inst.castsShadows = settings.shadowCaster;
        inst.receivesShadows = settings.shadowReceiver;
        inst.visibleInReflections = settings.reflections && settings.secondary;
        inst.visibleInRefractions = settings.refractions && settings.secondary;
        inst.visibleToGI = settings.gi && settings.secondary;
        inst.visibleToAO = settings.ao;
        inst.matte = settings.matte;
        inst.matteSecondary = settings.matteSecondary;
        inst.matteShowBackground = settings.matteBackground;
        inst.matteAlpha = settings.matteAlpha;
        inst.causticCaster = settings.causticCaster;
        p.path = from;
        return p;
    }

    // The material of a hair source: a shader node, or a shading group, plugged into one of these.
    int hairShaderOn(const MFnDependencyNode& fn, std::initializer_list<const char*> names)
    {
        for (const char* n : names)
        {
            const MPlug src = sourceOf(plugNamed(fn, n));
            if (src.isNull())
                continue;
            const MObject node = src.node();
            if (node.hasFn(MFn::kShadingEngine))
                return int(materialForShadingGroup(node));
            return int(materialIndexFor(node));
        }
        return -1;
    }

    // A NURBS curve rendered: a member of a Redshift Curve Set (Mode Ribbon / Thick, Width, Sample Rate, its
    // Shader slot), of a bvObjectSettings set with Override Curve Rendering on (same names; nearest set wins), or
    // with BrianVision's bvRenderCurve attribute (bvCurveWidth, bvCurveSamples). Width = cm across. A hair material
    // (or none) makes hair strands (OptiX round curves); any other material a mesh made here: a round tube (Thick:
    // Sides around, caps on open ends) or a flat strip turned to the camera (Ribbon), so subsurface, glass etc.
    // work on it. Material: the curve's shading group, else the set's shader / bvHairShader / rsHairShader.
    void curve(const MDagPath& path)
    {
        MFnDependencyNode shape(path.node());
        MObject set;
        for (MDagPath p = path; p.length() > 0; p.pop())
        {
            const auto it = curveSetByMember_.find(MObjectHandle(p.node()).hashCode());
            if (it != curveSetByMember_.end())
            {
                set = it->second;
                break;
            }
        }
        double width = 0.01;
        int samples = 5;
        int mode = 1;      // 0 ribbon, 1 thick
        int sides = 8; // (a minimum: more where the tube is big on screen, see curveMesh)
        bool caps = true;
        bool render = false;
        std::string group;
        int material = -1;
        if (!set.isNull())
        {
            MFnDependencyNode s(set);
            render = true;
            // Redshift's Width is the RADIUS in world cm (measured 2026-12-02: a Thick ring of width 1 is 2 cm
            // thick, whatever the curve's own scale).
            width = 2.0 * plugFloat(plugNamed(s, "width"), 1.0f);
            samples = plugNamed(s, "sampleRate").isNull() ? 5 : plugNamed(s, "sampleRate").asInt();
            mode = plugNamed(s, "mode").isNull() ? 1 : plugNamed(s, "mode").asInt();
            group = s.name().asChar();
            material = hairShaderOn(s, {"shader", "bvHairShader", "rsHairShader"});
        }
        {
            // bvObjectSettings sets with Override Curve Rendering on: on the curve, its transform or a group above
            // (the nearest wins).
            std::vector<MObject> chain;
            for (MDagPath p = path; p.length() > 0; p.pop())
                chain.push_back(p.node());
            for (auto it = chain.rbegin(); it != chain.rend(); ++it)
            {
                const auto found = setsByMember_.find(MObjectHandle(*it).hashCode());
                if (found == setsByMember_.end())
                    continue;
                for (const MObject& so : found->second)
                {
                    MFnDependencyNode s(so);
                    if (plugNamed(s, "curveOverride").isNull() || !plugNamed(s, "curveOverride").asBool())
                        continue;
                    render = plugNamed(s, "curveRender").asBool();
                    width = 2.0 * plugFloat(plugNamed(s, "width"), 1.0f); // (radius, as Redshift's)
                    samples = plugNamed(s, "sampleRate").asInt();
                    mode = plugNamed(s, "mode").asInt();
                    sides = plugNamed(s, "curveSides").asInt();
                    caps = plugNamed(s, "curveCaps").asBool();
                    group = s.name().asChar();
                    const int m = hairShaderOn(s, {"shader"});
                    if (m >= 0)
                        material = m;
                }
            }
        }
        if (!set.isNull() || render)
        {
            if (!render)
                return; // a set switched it off
        }
        else
        {
            // BrianVision's own switch, on the shape or its transform.
            MDagPath xf = path;
            xf.pop();
            MObject ownerNode = path.node();
            MPlug on = plugNamed(shape, "bvRenderCurve");
            if (on.isNull())
            {
                ownerNode = xf.node();
                on = plugNamed(MFnDependencyNode(ownerNode), "bvRenderCurve");
            }
            if (on.isNull() || !on.asBool())
                return;
            const MFnDependencyNode owner(ownerNode);
            width = plugFloat(plugNamed(owner, "bvCurveWidth"), 0.01f);
            samples = plugNamed(owner, "bvCurveSamples").isNull() ? 5 : plugNamed(owner, "bvCurveSamples").asInt();
            group = "curves";
        }
        MFnDagNode dag(path);
        MObjectArray sets, components;
        dag.getConnectedSetsAndMembers(path.instanceNumber(), sets, components, true);
        for (unsigned i = 0; i < sets.length(); ++i)
            if (sets[i].hasFn(MFn::kShadingEngine))
            {
                material = int(materialForShadingGroup(sets[i]));
                break;
            }
        {
            // A hair material plugged into the curve itself (BrianVision > Hair > Assign Hair Material).
            MDagPath xf = path;
            xf.pop();
            const int own = hairShaderOn(shape, {"bvHairShader"});
            const int onXf = own >= 0 ? own : hairShaderOn(MFnDependencyNode(xf.node()), {"bvHairShader"});
            if (onXf >= 0)
                material = onXf;
        }
        if (material < 0)
            material = int(defaultHairMaterial());
        MStatus st;
        MFnNurbsCurve fn(path, &st);
        if (!st)
            return;
        if (!out_.scene.materials[size_t(material)].hair)
        {
            curveMesh(path, fn, std::max(width, 1e-4), std::max(samples, 1), mode, std::max(sides, 3), caps, material);
            return;
        }
        double t0 = 0.0, t1 = 1.0;
        fn.getKnotDomain(t0, t1);
        const int spans = std::max(fn.numSpans(), 1);
        const int n = std::max(2, spans * std::max(samples, 1) + 1);
        PendingCurves& pc = curveGroup(group, uint32_t(material), path);
        pc.set.strandStarts.push_back(uint32_t(pc.set.points.size()));
        const float radius = float(std::max(width, 1e-6) * 0.5);
        for (int i = 0; i < n; ++i)
        {
            MPoint pt;
            fn.getPointAtParam(t0 + (t1 - t0) * double(i) / double(n - 1), pt, MSpace::kWorld);
            pc.set.points.push_back({float(pt.x), float(pt.y), float(pt.z), radius});
        }
        ++out_.curveCount;
    }

    // A Maya hair system (nHair): its render strands as Maya's Paint Effects hair draws them (the pfxHair
    // node: hairs per clump, width, tapering). Material: the hair system's bvHairShader / rsHairShader
    // (Redshift's), else a hair coloured like the system's Hair Colour.
    void hairSystem(const MDagPath& path)
    {
        MFnDependencyNode hs(path.node());
        MObject pfxNode;
        MPlugArray dests;
        plugNamed(hs, "outputRenderHairs").connectedTo(dests, false, true);
        for (unsigned i = 0; i < dests.length() && pfxNode.isNull(); ++i)
            if (dests[i].node().hasFn(MFn::kPfxHair))
                pfxNode = dests[i].node();
        if (pfxNode.isNull())
        {
            warn("Hair system '" + std::string(hs.name().asChar()) +
                 "' has no Paint Effects hair node (pfxHair) to read its strands from: not rendered.");
            return;
        }
        int material = hairShaderOn(hs, {"bvHairShader", "rsHairShader"});
        if (material < 0)
        {
            Material m;
            m.name = std::string(hs.name().asChar()) + " (hair colour)";
            m.hair = true;
            m.specularRoughness = 0.3f;
            m.specularIor = 1.55f;
            m.hairAlbedoMix = 1.0f;
            m.baseColor = plugColor(plugNamed(hs, "hairColor"), {0.4f, 0.3f, 0.2f});
            out_.scene.materials.push_back(m);
            out_.materialNodes.push_back(MObjectHandle());
            material = int(out_.scene.materials.size() - 1);
        }
        MDagPath pfxPath;
        MDagPath::getAPathTo(pfxNode, pfxPath);
        MStatus st;
        MFnPfxGeometry pfx(pfxPath, &st);
        if (!st)
            return;
        MRenderLineArray mainLines, leafLines, flowerLines;
        st = pfx.getLineData(mainLines, leafLines, flowerLines, true, false, true, false, false, false, false, false, true);
        if (!st)
        {
            warn("Hair system '" + std::string(hs.name().asChar()) + "': couldn't read its strands.");
            return;
        }
        PendingCurves& pc = curveGroup(hs.name().asChar(), uint32_t(material), path);
        for (int i = 0; i < mainLines.length(); ++i)
        {
            MRenderLine line = mainLines.renderLine(i, &st);
            if (!st)
                continue;
            const MVectorArray pts = line.getLine();
            const MDoubleArray widths = line.getWidth();
            if (pts.length() < 2)
                continue;
            pc.set.strandStarts.push_back(uint32_t(pc.set.points.size()));
            for (unsigned k = 0; k < pts.length(); ++k)
            {
                const double w = k < widths.length() ? widths[k] : 0.01;
                pc.set.points.push_back({float(pts[k].x), float(pts[k].y), float(pts[k].z), float(std::max(w, 1e-6) * 0.5)});
            }
            ++out_.curveCount;
        }
        mainLines.deleteArray();
        leafLines.deleteArray();
        flowerLines.deleteArray();
    }

    // XGen hair (XGenReader.cpp): an Interactive Groom (xgmSplineDescription) or a classic description
    // (xgmDescription), grown by XGen itself. Material: the description's shading group (Maya's Hair Physical
    // Shader is read as hair), else a bvHairShader plugged into the description, else a default hair.
    MDagPath cameraPath_;
    double imageAspect_ = 1.0;

    // A curve as a mesh (see curve()): built in the curve's own space and placed by its world matrix (IPR moves stay
    // quick). Frames along the curve by parallel transport (no twisting); on a closed curve the twist left after a
    // full turn is spread along it. Width is in world cm (divided by the object's scale).
    void curveMesh(const MDagPath& path, MFnNurbsCurve& fn, double width, int samples, int mode, int sides, bool caps,
                   int material)
    {
        MDagPath xfPath = path;
        xfPath.pop();
        const std::string objectName = MFnDependencyNode(xfPath.node()).name().asChar();
        const ObjectSettings settings = objectSettings(path);
        const MMatrix world = path.inclusiveMatrix();
        const double scale = std::cbrt(std::max(std::fabs(world.det3x3()), 1e-12));
        const double radius = 0.5 * width / scale;
        double t0 = 0.0, t1 = 1.0;
        fn.getKnotDomain(t0, t1);
        const bool closed = fn.form() != MFnNurbsCurve::kOpen;
        const int spans = std::max(fn.numSpans(), 1);
        // How big the curve is on screen (at its point nearest the camera): edges about 3 pixels long, as Redshift's
        // 4-pixel tessellation (32 sides and 40 segments along a ring close to the camera looked faceted).
        double pxPerCm = 0.0; // image pixels per cm at the curve
        if (pixelsPerCmAt1cm_ > 0.0f)
        {
            const bv::Camera& c = out_.scene.camera;
            if (c.orthographicWidth > 0.0f)
                pxPerCm = double(out_.settings.width) / double(c.orthographicWidth);
            else
            {
                const MPoint eye(c.position.x, c.position.y, c.position.z);
                double nearest = 1e30;
                const int probes = std::max(16, spans * 4);
                for (int i = 0; i <= probes; ++i)
                {
                    MPoint q;
                    fn.getPointAtParam(t0 + (t1 - t0) * double(i) / double(probes), q, MSpace::kWorld);
                    nearest = std::min(nearest, (q - eye).length());
                }
                pxPerCm = double(pixelsPerCmAt1cm_) / std::max(nearest - 0.5 * width, 0.5);
            }
        }
        const double radiusPx = 0.5 * width * pxPerCm;
        sides = std::clamp(std::max(sides, int(std::ceil(2.0 * 3.14159265358979 * radiusPx / 3.0))), 3, 256);
        // Points along the curve: Samples per Span, at least one every half radius, and ~3 pixels apart on screen.
        const double length = fn.length(); // (object space, as the radius)
        const double lengthPx = length * scale * pxPerCm;
        const int segments = std::min(16384, std::max({spans * samples, int(std::ceil(length / std::max(0.5 * radius, 1e-6))),
                                                       int(std::ceil(lengthPx / 3.0))}));
        const int n = segments + (closed ? 0 : 1); // distinct points along the curve
        std::vector<MPoint> P(size_t(n) + 1);
        std::vector<MVector> T(size_t(n) + 1), N(size_t(n) + 1);
        for (int i = 0; i <= n; ++i)
        {
            const int k = closed && i == n ? 0 : std::min(i, n - 1);
            const double t = t0 + (t1 - t0) * double(k) / double(closed ? n : std::max(n - 1, 1));
            fn.getPointAtParam(t, P[size_t(i)], MSpace::kObject);
            MVector d = fn.tangent(t, MSpace::kObject);
            if (d.length() < 1e-12 && i > 0)
                d = T[size_t(i) - 1];
            T[size_t(i)] = d.normal();
        }
        {
            // First normal: perpendicular to the first tangent; then carried along.
            const MVector t = T[0];
            MVector a = std::fabs(t.x) < 0.9 ? MVector(1, 0, 0) : MVector(0, 1, 0);
            N[0] = (a - t * (a * t)).normal();
            for (int i = 1; i <= n; ++i)
            {
                MVector v = N[size_t(i) - 1] - T[size_t(i)] * (N[size_t(i) - 1] * T[size_t(i)]);
                N[size_t(i)] = v.length() > 1e-9 ? v.normal() : N[size_t(i) - 1];
            }
            if (closed)
            {
                // The carried normal comes back turned: undo that turn gradually.
                const MVector b0 = T[0] ^ N[0];
                const double twist = std::atan2(N[size_t(n)] * b0, N[size_t(n)] * N[0]);
                for (int i = 1; i <= n; ++i)
                {
                    const double a = -twist * double(i) / double(n);
                    const MVector b = T[size_t(i)] ^ N[size_t(i)];
                    N[size_t(i)] = (N[size_t(i)] * std::cos(a) + b * std::sin(a)).normal();
                }
                N[size_t(n)] = N[0];
            }
        }
        const int rings = closed ? n + 1 : n; // (closed: the first ring again at the end, for the uvs)
        Mesh m;
        m.materialId = uint32_t(material);
        auto add = [&](const MPoint& p, const MVector& nn, float u, float v) {
            m.positions.push_back({float(p.x), float(p.y), float(p.z)});
            m.normals.push_back({float(nn.x), float(nn.y), float(nn.z)});
            m.uvs.push_back({u, v});
        };
        if (mode == 0)
        {
            // Ribbon: a strip across the view at each point (camera position in the curve's space).
            const MMatrix inv = world.inverse();
            const bv::Camera& c = out_.scene.camera;
            const MPoint eye = MPoint(c.position.x, c.position.y, c.position.z) * inv;
            const MVector forward = MVector(c.target.x - c.position.x, c.target.y - c.position.y, c.target.z - c.position.z) * inv;
            for (int i = 0; i < rings; ++i)
            {
                const MPoint& p = P[size_t(i)];
                MVector view = out_.scene.camera.orthographicWidth > 0.0f ? -forward : eye - p;
                MVector side = T[size_t(i)] ^ view;
                if (side.length() < 1e-9)
                    side = N[size_t(i)];
                side.normalize();
                MVector nn = (side ^ T[size_t(i)]).normal();
                if (nn * view < 0.0)
                    nn = -nn;
                const float u = float(i) / float(std::max(rings - 1, 1));
                add(p - side * radius, nn, u, 0.0f);
                add(p + side * radius, nn, u, 1.0f);
            }
            for (int i = 0; i + 1 < rings; ++i)
            {
                const uint32_t a = uint32_t(2 * i);
                m.indices.insert(m.indices.end(), {a, a + 2, a + 1, a + 1, a + 2, a + 3});
            }
        }
        else
        {
            // Thick: a ring of Sides points around each point (sides + 1: the seam twice, for the uvs).
            for (int i = 0; i < rings; ++i)
            {
                const MVector b = T[size_t(i)] ^ N[size_t(i)];
                const float u = float(i) / float(std::max(rings - 1, 1));
                for (int k = 0; k <= sides; ++k)
                {
                    const double a = 2.0 * 3.14159265358979 * double(k) / double(sides);
                    const MVector d = N[size_t(i)] * std::cos(a) + b * std::sin(a);
                    add(P[size_t(i)] + d * radius, d, u, float(k) / float(sides));
                }
            }
            const uint32_t ring = uint32_t(sides + 1);
            for (int i = 0; i + 1 < rings; ++i)
                for (int k = 0; k < sides; ++k)
                {
                    const uint32_t a = uint32_t(i) * ring + uint32_t(k), b = a + ring;
                    m.indices.insert(m.indices.end(), {a, a + 1, b, b, a + 1, b + 1});
                }
            if (!closed && caps)
            {
                // Flat caps on the open ends (their own vertices, so the edge stays sharp).
                for (int end = 0; end < 2; ++end)
                {
                    const int i = end == 0 ? 0 : rings - 1;
                    const MVector out = end == 0 ? -T[size_t(i)] : T[size_t(i)];
                    const MVector b = T[size_t(i)] ^ N[size_t(i)];
                    const uint32_t centre = uint32_t(m.positions.size());
                    add(P[size_t(i)], out, 0.5f, 0.5f);
                    for (int k = 0; k < sides; ++k)
                    {
                        const double a = 2.0 * 3.14159265358979 * double(k) / double(sides);
                        const MVector d = N[size_t(i)] * std::cos(a) + b * std::sin(a);
                        add(P[size_t(i)] + d * radius, out, float(0.5 + 0.5 * std::cos(a)), float(0.5 + 0.5 * std::sin(a)));
                    }
                    for (int k = 0; k < sides; ++k)
                    {
                        const uint32_t p0 = centre + 1 + uint32_t(k), p1 = centre + 1 + uint32_t((k + 1) % sides);
                        if (end == 0)
                            m.indices.insert(m.indices.end(), {centre, p1, p0});
                        else
                            m.indices.insert(m.indices.end(), {centre, p0, p1});
                    }
                }
            }
        }
        out_.triangleCount += uint32_t(m.indices.size() / 3);
        out_.scene.meshes.push_back(std::move(m));
        Instance inst{uint32_t(out_.scene.meshes.size() - 1), toTransform(world), objectName, objectName};
        inst.visibleToCamera = settings.camera;
        inst.castsShadows = settings.shadowCaster;
        inst.receivesShadows = settings.shadowReceiver;
        inst.visibleInReflections = settings.reflections && settings.secondary;
        inst.visibleInRefractions = settings.refractions && settings.secondary;
        inst.visibleToGI = settings.gi && settings.secondary;
        inst.visibleToAO = settings.ao;
        inst.matte = settings.matte;
        inst.matteSecondary = settings.matteSecondary;
        inst.matteShowBackground = settings.matteBackground;
        inst.matteAlpha = settings.matteAlpha;
        inst.causticCaster = settings.causticCaster;
        out_.scene.instances.push_back(inst);
        out_.instancePaths.push_back(path);
        ++out_.curveCount;
    }

    void xgen(const MDagPath& path, bool interactive)
    {
        MDagPath xf = path;
        xf.pop();
        const std::string name = MFnDependencyNode(xf.node()).name().asChar();
        int material = -1;
        {
            MFnDagNode dag(path);
            MObjectArray sets, components;
            dag.getConnectedSetsAndMembers(path.instanceNumber(), sets, components, true);
            for (unsigned i = 0; i < sets.length(); ++i)
                if (sets[i].hasFn(MFn::kShadingEngine))
                {
                    material = int(materialForShadingGroup(sets[i]));
                    break;
                }
        }
        {
            const int own = hairShaderOn(MFnDependencyNode(path.node()), {"bvHairShader", "rsHairShader"});
            const int onXf = own >= 0 ? own : hairShaderOn(MFnDependencyNode(xf.node()), {"bvHairShader", "rsHairShader"});
            if (onXf >= 0)
                material = onXf;
        }
        if (material < 0)
            material = int(defaultHairMaterial());
        bvmaya::XgenCamera cam;
        if (cameraPath_.isValid())
        {
            MFnCamera fc(cameraPath_);
            cam.valid = true;
            cam.orthographic = fc.isOrtho();
            cam.worldInverse = cameraPath_.inclusiveMatrixInverse();
            const MPoint eye = fc.eyePoint(MSpace::kWorld);
            cam.position[0] = eye.x;
            cam.position[1] = eye.y;
            cam.position[2] = eye.z;
            cam.fovDegrees = fc.horizontalFieldOfView() * 180.0 / 3.14159265358979;
            cam.aspect = imageAspect_;
        }
        PendingCurves& pc = curveGroup(name, uint32_t(material), path);
        const size_t firstStrand = pc.set.strandStarts.size();
        const auto t0 = std::chrono::steady_clock::now();
        const bvmaya::XgenResult r =
            interactive ? bvmaya::readInteractiveGroom(path, pc.set) : bvmaya::readClassicXgen(path, cam, pc.set);
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (const std::string& w : r.warnings)
            warn("XGen '" + name + "': " + w + (r.ok ? "" : " (not rendered)"));
        if (r.ok)
        {
            // Typical strand (length along its points, width at the root) to spot unit / width mix-ups.
            double length = 0.0, width = 0.0;
            const size_t n = pc.set.strandStarts.size() - firstStrand;
            for (size_t s = firstStrand; s < pc.set.strandStarts.size(); ++s)
            {
                const size_t a = pc.set.strandStarts[s];
                const size_t b = s + 1 < pc.set.strandStarts.size() ? pc.set.strandStarts[s + 1] : pc.set.points.size();
                width += 2.0 * pc.set.points[a][3];
                for (size_t k = a + 1; k < b; ++k)
                {
                    const auto& p = pc.set.points[k];
                    const auto& q = pc.set.points[k - 1];
                    length += std::sqrt(double(p[0] - q[0]) * (p[0] - q[0]) + double(p[1] - q[1]) * (p[1] - q[1]) +
                                        double(p[2] - q[2]) * (p[2] - q[2]));
                }
            }
            MGlobal::displayInfo(MString("BrianVision: XGen '") + name.c_str() + "': " + unsigned(n) + " strands, about " +
                                 (n ? length / double(n) : 0.0) + " cm long, " + (n ? width / double(n) : 0.0) +
                                 " cm wide at the root (" + took + " s)");
        }
        out_.curveCount += r.strands;
    }

    // --- volumes ---------------------------------------------------------------------------------

    // A volume shape (Redshift's or bvVolumeShape): its OpenVDB file ('#'s replaced by the frame number, padded to their
    // count; Use Image Sequence = Image Number, else the current frame; plus Frame Offset), placed by the shape's world
    // matrix (the file's units taken as Maya's), drawn with the volume shader plugged in / in its shading group.
    // fluid: a Maya fluid (fluidShape) instead: its grids from Maya (density, temperature, fuel, velocity.x/y/z), as
    // Redshift renders fluids with a Redshift Volume shader.
    void volumeShape(const MDagPath& path, bool fluid = false)
    {
        MFnDependencyNode fn(path.node());
        const std::string nodeName = MFnDependencyNode(path.transform()).name().asChar();
        std::string file;
        std::map<std::string, std::shared_ptr<const bv::VdbGrid>> fluidGrids;
        if (fluid)
        {
            fluidGrids = mayaFluidGrids(path);
            file = "(the fluid's own grids)";
            if (fluidGrids.empty())
            {
                warn("Fluid '" + nodeName + "' has no density grid (density method off or a gradient): not rendered.");
                return;
            }
        }
        else
        {
            file = volumeFileNow(fn);
            if (file.empty())
            {
                warn("PROBLEM: Volume '" + nodeName + "' has no file: not rendered.");
                return;
            }
        }
        std::string error;
        auto fetch = [&](const std::string& name) -> std::shared_ptr<const bv::VdbGrid> {
            if (!fluid)
                return vdbGrid(file, name, error);
            const auto it = fluidGrids.find(name);
            return it == fluidGrids.end() ? nullptr : it->second;
        };
        // The shader: bvVolumeShape's volumeShader input, else the shape's shading group's volume / surface shader.
        MObject shader;
        {
            const MPlug own = sourceOf(plugNamed(fn, "volumeShader"));
            if (!own.isNull())
                shader = own.node();
        }
        if (shader.isNull())
        {
            MFnDagNode dag(path);
            MObjectArray sets, components;
            dag.getConnectedSetsAndMembers(path.instanceNumber(), sets, components, true);
            for (unsigned i = 0; i < sets.length() && shader.isNull(); ++i)
                if (sets[i].hasFn(MFn::kShadingEngine))
                    for (const char* slot : {"volumeShader", "surfaceShader"})
                    {
                        const MPlug src = sourceOf(plugNamed(MFnDependencyNode(sets[i]), slot));
                        if (!src.isNull())
                        {
                            shader = src.node();
                            break;
                        }
                    }
        }
        bv::Volume v;
        v.name = nodeName;
        v.transform = toTransform(path.inclusiveMatrix());
        std::string densityName = "density", emissionName, colourNames[3]; // (scatter, absorption, emission colour)
        int blackbodyMode = 0;
        if (!shader.isNull())
        {
            MFnDependencyNode s(shader);
            const std::string type = s.typeName().asChar();
            if (type != "RedshiftVolume" && type != "bvVolume")
                warn(fluid ? "Fluid '" + nodeName + "': Maya's fluid shading isn't read: drawn as plain smoke (assign a bvVolume or " +
                                 "Redshift Volume to it for its look)."
                           : "Volume '" + nodeName + "': its material '" + std::string(s.name().asChar()) + "' (" + type +
                                 ") isn't a volume shader: drawn with the defaults.");
            else
            {
                auto value = [&](const char* name, float fallback) { return plugFloat(plugNamed(s, name), fallback); };
                auto colour = [&](const char* name) { return plugColor(plugNamed(s, name), {1, 1, 1}); };
                auto text = [&](const char* name) {
                    const MPlug p = plugNamed(s, name);
                    return p.isNull() ? std::string() : std::string(p.asString().asChar());
                };
                if (!text("density_name").empty())
                    densityName = text("density_name");
                emissionName = text("emission_name");
                v.scatterCoeff = value("scatter_coeff", 1.0f);
                v.scatterTint = colour("scatter_tint");
                v.anisotropy = value("anisotropy", 0.0f);
                v.absorptionCoeff = value("absorption_coeff", 1.0f);
                v.absorptionTint = colour("absorption_tint");
                v.densityOldMin = value("density_old_min", 0.0f);
                v.densityOldMax = value("density_old_max", 1.0f);
                v.densityNewMin = value("density_new_min", 0.0f);
                v.densityNewMax = value("density_new_max", 1.0f);
                v.emissionTint = colour("emission_tint");
                v.emissionOldMin = value("emission_old_min", 0.0f);
                v.emissionOldMax = value("emission_old_max", 1.0f);
                v.emissionNewMin = value("emission_new_min", 0.0f);
                v.emissionNewMax = value("emission_new_max", 1.0f);
                v.blackbodyKelvin = value("blackbody_temperature", 6500.0f);
                v.blackbodyIntensity = value("emission_scale", 1.0f);
                v.shadowDensityScale = value("shadow_density_scale", 1.0f);
                // Color Ramp mode: the emission ramp (64 even steps; an empty ramp = the plain value, like the default).
                {
                    MStatus rs;
                    MRampAttribute ramp(plugNamed(s, "emission_ramp"), &rs);
                    if (rs && ramp.getNumEntries() > 0)
                        for (int k = 0; k < 64; ++k)
                        {
                            MColor c;
                            ramp.getColorAtPosition(float(k) / 63.0f, c, &rs);
                            v.emissionRamp.push_back({c.r, c.g, c.b});
                        }
                }
                if (!plugNamed(s, "emission_mode").isNull() && plugNamed(s, "emission_mode").asInt() != 0)
                    warn("Volume '" + nodeName + "': emission Color Mode isn't read yet (drawn as Multiply with ramp).");
                blackbodyMode = plugNamed(s, "blackbody_mode").isNull() ? 0 : plugNamed(s, "blackbody_mode").asInt();
                colourNames[0] = text("scatter_color_name");
                colourNames[1] = text("absorption_color_name");
                colourNames[2] = text("emission_color_name");
            }
        }
        v.density = fetch(densityName);
        if (!v.density)
        {
            warn("Volume '" + nodeName + "': " + (error.empty() ? "no grid '" + densityName + "' in " + file : error) +
                 " (not rendered).");
            return;
        }
        if (!emissionName.empty())
        {
            v.emission = fetch(emissionName);
            if (!v.emission)
                warn("Volume '" + nodeName + "': no emission grid '" + emissionName + "' in the file.");
            else
            {
                // Blackbody: grid value x Blackbody Temperature = Kelvin; Color Ramp: drawn as the grid x tint.
                // Both approximations of Redshift's (not measured yet).
                v.emissionMode = blackbodyMode == 0 ? 2 : 1;
                if (v.emissionMode == 1)
                    v.emissionTint = {v.emissionTint.x * v.blackbodyIntensity, v.emissionTint.y * v.blackbodyIntensity,
                                      v.emissionTint.z * v.blackbodyIntensity};
                else
                    v.emissionRamp.clear(); // (blackbody: its own colour)
                warn("Volume '" + nodeName + "': emission is an approximation of Redshift's (not measured yet).");
            }
        }
        // Colour grids: each names a vector grid (its x / y / z = red / green / blue).
        {
            std::shared_ptr<const bv::VdbGrid>* dst[3] = {v.scatterColor, v.absorptionColor, v.emissionColor};
            static const char* what[3] = {"scatter", "absorption", "emission"};
            for (int c = 0; c < 3; ++c)
            {
                if (colourNames[c].empty())
                    continue;
                bool ok = true;
                for (int k = 0; k < 3 && ok; ++k)
                {
                    dst[c][k] = fetch(colourNames[c] + (k == 0 ? ".x" : k == 1 ? ".y" : ".z"));
                    ok = dst[c][k] != nullptr;
                }
                if (!ok)
                {
                    for (int k = 0; k < 3; ++k)
                        dst[c][k].reset();
                    warn("Volume '" + nodeName + "': no colour grid '" + colourNames[c] + "' (vector) in the file for its " +
                         what[c] + " colour.");
                }
            }
        }
        // Velocity motion blur (with Motion Blur and Deformation Blur on in Render Settings): Velocity Grid X / Y / Z
        // name three float grids, or X alone (or all three the same) a vector grid.
        if (out_.scene.motionBlur && out_.scene.deformationBlur)
        {
            auto text = [&](const char* name) {
                const MPlug p = plugNamed(fn, name);
                return p.isNull() ? std::string() : std::string(p.asString().asChar());
            };
            // (A fluid: its own velocity.)
            const std::string gx = fluid ? "velocity" : text("velocityGridX"), gy = fluid ? "" : text("velocityGridY"),
                              gz = fluid ? "" : text("velocityGridZ");
            std::string names[3] = {gx, gy, gz};
            if (!gx.empty() && (gy.empty() || gy == gx) && (gz.empty() || gz == gx))
                for (int k = 0; k < 3; ++k)
                    names[k] = gx + (k == 0 ? ".x" : k == 1 ? ".y" : ".z");
            if (!names[0].empty() && !names[1].empty() && !names[2].empty())
            {
                bool ok = true;
                for (int k = 0; k < 3 && ok; ++k)
                {
                    v.velocity[k] = fetch(names[k]);
                    ok = v.velocity[k] != nullptr;
                }
                if (!ok)
                {
                    for (auto& g : v.velocity)
                        g.reset();
                    warn("Volume '" + nodeName + "': no velocity grid '" + gx + "' in the file: not motion blurred.");
                }
                else
                {
                    const double fps = MTime(1.0, MTime::kSeconds).asUnits(MTime::uiUnit());
                    v.shutterOpen = float(motionOpen / fps);
                    v.shutterClose = float(motionClose / fps);
                    v.velocityScale = fluid ? 1.0f : plugFloat(plugNamed(fn, "velocityScale"), 1.0f);
                }
            }
        }
        const ObjectSettings settings = objectSettings(path);
        v.visibleToCamera = settings.camera;
        v.castsShadows = settings.shadowCaster;
        v.visibleInReflections = settings.reflections && settings.secondary;
        v.visibleInRefractions = settings.refractions && settings.secondary;
        v.visibleToGI = settings.gi && settings.secondary;
        MGlobal::displayInfo(MString("BrianVision: volume '") + nodeName.c_str() + "': " +
                             unsigned(v.density->leafOrigins.size()) + " blocks of 8^3 voxels from " + file.c_str());
        out_.scene.volumes.push_back(std::move(v));
    }

    // A bvFur shape: hair grown on the mesh plugged into its inMesh (core generator, bv/fur.h), in the fur shape's own
    // space (it sits under the mesh's transform). Roots come from the mesh at the Rest Frame; with deformation blur the
    // hair is grown on the mesh at shutter open and close from the same roots.
    void fur(const MDagPath& path)
    {
        MFnDependencyNode fn(path.node());
        const std::string nodeName = path.partialPathName().asChar();
        bvmaya::FurNodeSettings s = bvmaya::furSettings(fn);
        const MPlug inMesh = fn.findPlug("inMesh", true);
        bv::Mesh mesh;
        std::string error;
        const MTime now = MAnimControl::currentTime();
        const bool blur = out_.scene.motionBlur && out_.scene.deformationBlur && sampleDeformation;
        bv::Mesh closeMesh;
        bool deforming = false;
        if (blur)
        {
            // Shutter open (the generator's mesh) and close.
            const MTime open = now + MTime(motionOpen, MTime::uiUnit()), close = now + MTime(motionClose, MTime::uiUnit());
            std::string e2;
            if (!bvmaya::furSurface(inMesh, &open, s.uvSet, s.smoothLevels, mesh, error))
            {
                warn("Fur '" + nodeName + "': " + error + ".");
                return;
            }
            if (bvmaya::furSurface(inMesh, &close, s.uvSet, s.smoothLevels, closeMesh, e2) &&
                closeMesh.positions.size() == mesh.positions.size() && closeMesh.indices == mesh.indices)
                for (size_t i = 0; i < mesh.positions.size() && !deforming; ++i)
                    deforming = std::fabs(mesh.positions[i].x - closeMesh.positions[i].x) +
                                    std::fabs(mesh.positions[i].y - closeMesh.positions[i].y) +
                                    std::fabs(mesh.positions[i].z - closeMesh.positions[i].z) > 1e-6f;
        }
        if (!deforming && !bvmaya::furSurface(inMesh, nullptr, s.uvSet, s.smoothLevels, mesh, error))
        {
            warn("Fur '" + nodeName + "': " + error + ".");
            return;
        }
        if (!error.empty())
            warn("Fur '" + nodeName + "': " + error + ".");
        // Rest pose for the roots.
        bv::Mesh rest;
        const bool useRest = s.useRestFrame && std::fabs(now.asUnits(MTime::uiUnit()) - s.restFrame) > 1e-6;
        if (useRest)
        {
            const MTime at(s.restFrame, MTime::uiUnit());
            std::string e3;
            if (!bvmaya::furSurface(inMesh, &at, s.uvSet, s.smoothLevels, rest, e3))
                warn("Fur '" + nodeName + "': no mesh at the Rest Frame; roots placed on the current mesh.");
        }
        // World down and the camera in the fur's own space (gravity, auto LOD).
        const MMatrix world = path.inclusiveMatrix(), inverse = world.inverse();
        const MVector down = MVector(0, -1, 0) * inverse;
        s.params.gravityDirection = {float(down.x), float(down.y), float(down.z)};
        if (s.params.autoLod && pixelsPerCmAt1cm_ > 0.0f)
        {
            const bv::Vec3 c = out_.scene.camera.position;
            const MPoint cam = MPoint(c.x, c.y, c.z) * inverse;
            s.params.lodCamera = {float(cam.x), float(cam.y), float(cam.z)};
            // (A non-uniformly scaled fur shape: the average scale.)
            const double scale = std::cbrt(std::fabs(world.det3x3()));
            s.params.lodPixelAngle = float(1.0 / (pixelsPerCmAt1cm_ * std::max(scale, 1e-6)));
        }
        bv::FurMaps maps;
        std::vector<std::string> mapWarnings;
        bv::loadFurMaps(s.maps, maps, mapWarnings);
        for (const std::string& w : mapWarnings)
            warn("Fur '" + nodeName + "': " + w);

        PendingCurves pending;
        const auto t0 = std::chrono::steady_clock::now();
        const bv::FurStats st = bv::generateFur(mesh, s.params, maps, pending.set, rest.indices.empty() ? nullptr : &rest,
                                                deforming ? &closeMesh : nullptr);
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (const std::string& w : st.warnings)
            warn("Fur '" + nodeName + "': " + w);
        MGlobal::displayInfo(MString("BrianVision: fur '") + nodeName.c_str() + "': " + unsigned(st.hairs) + " hairs, " +
                             unsigned(st.points) + " points, " + unsigned(st.clumps) + " clumps, generated in " + took +
                             " s, ~" + int(double(st.estimatedBytes) / (1024.0 * 1024.0) + 0.5) + " MB on the GPU" +
                             (deforming ? " (deformation blur)" : ""));
        if (pending.set.strandStarts.empty())
            return;

        // Material: a shader plugged into Hair Shader, else the node's own hair settings.
        const MPlug shaderPlug = fn.findPlug("hairShader", true);
        const MPlug shaderSource = shaderPlug.isNull() ? MPlug() : shaderPlug.source();
        if (!shaderSource.isNull())
            pending.set.materialId = materialIndexFor(shaderSource.node());
        else
        {
            bv::Material m = bv::furMaterial(s.params, out_.scene.shaderNodes, nodeName);
            out_.scene.materials.push_back(std::move(m));
            out_.materialNodes.push_back(MObjectHandle(path.node())); // (IPR quick updates rebuild it: translateMaterial)
            pending.set.materialId = uint32_t(out_.scene.materials.size() - 1);
        }

        const ObjectSettings settings = objectSettings(path);
        MDagPath xfPath = path;
        xfPath.pop();
        Instance& inst = pending.instance;
        inst.transform = toTransform(world);
        if (motionVectors)
        {
            const MPlug wm = worldMatrixPlug(path);
            const MMatrix a = matrixAt(wm, now + MTime(motionOpen, MTime::uiUnit())), b = matrixAt(wm, now + MTime(motionClose, MTime::uiUnit()));
            if (!a.isEquivalent(b))
            {
                inst.motionStart = toTransform(a);
                inst.motionEnd = toTransform(b);
            }
        }
        inst.name = xfPath.partialPathName().asChar();
        inst.visibleToCamera = settings.camera;
        inst.castsShadows = settings.shadowCaster;
        inst.receivesShadows = settings.shadowReceiver;
        inst.visibleInReflections = settings.reflections && settings.secondary;
        inst.visibleInRefractions = settings.refractions && settings.secondary;
        inst.visibleToGI = settings.gi && settings.secondary;
        inst.visibleToAO = settings.ao;
        inst.matte = settings.matte;
        inst.matteSecondary = settings.matteSecondary;
        inst.matteShowBackground = settings.matteBackground;
        inst.matteAlpha = settings.matteAlpha;
        pending.path = path;
        pending.objectSpace = true;
        pendingCurves_.push_back(std::move(pending));
    }

    // A Redshift GeoFur shape: hair grown on the mesh linked to its mesh_object_con (Redshift's Link puts an instance
    // of that mesh under the fur's transform; the fur sits in that transform's space). Settings mapped by
    // bvmaya::geoFurSettings (measured against Redshift). Material: the shading group of the mesh's instance under the
    // fur transform (Redshift's rule: tested by giving the two instances different materials), else of any instance.
    void geoFur(const MDagPath& path)
    {
        MFnDependencyNode fn(path.node());
        MDagPath xfPath = path;
        xfPath.pop();
        const std::string nodeName = xfPath.partialPathName().asChar();
        const MPlug link = fn.findPlug("mesh_object_con", true);
        const MPlug source = link.isNull() ? MPlug() : link.source();
        if (source.isNull() || !source.node().hasFn(MFn::kMesh))
        {
            warn("GeoFur '" + nodeName + "': no mesh linked (Link a mesh in its Attribute Editor): no fur.");
            return;
        }
        const MObject meshNode = source.node();
        std::vector<std::string> notes;
        bvmaya::FurNodeSettings s = bvmaya::geoFurSettings(fn, notes);
        for (const std::string& n : notes)
            warn("GeoFur '" + nodeName + "': " + n + ".");
        bv::Mesh mesh;
        std::string error;
        if (!bvmaya::furSurface(MFnDependencyNode(meshNode).findPlug("outMesh", true), nullptr, "", 0, mesh, error))
        {
            warn("GeoFur '" + nodeName + "': " + error + ".");
            return;
        }
        const MMatrix world = path.inclusiveMatrix(), inverse = world.inverse();
        const MVector down = MVector(0, -1, 0) * inverse;
        s.params.gravityDirection = {float(down.x), float(down.y), float(down.z)};

        PendingCurves pending;
        bv::FurMaps maps;
        const auto t0 = std::chrono::steady_clock::now();
        const bv::FurStats st = bv::generateFur(mesh, s.params, maps, pending.set);
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (const std::string& w : st.warnings)
            warn("GeoFur '" + nodeName + "': " + w);
        MGlobal::displayInfo(MString("BrianVision: GeoFur '") + nodeName.c_str() + "': " + unsigned(st.hairs) + " hairs, " +
                             unsigned(st.points) + " points, generated in " + took + " s, ~" +
                             int(double(st.estimatedBytes) / (1024.0 * 1024.0) + 0.5) + " MB on the GPU");
        if (pending.set.strandStarts.empty())
            return;

        // Material: the mesh instance under the fur transform first, then any instance of the mesh.
        MDagPathArray all;
        MDagPath::getAllPathsTo(meshNode, all);
        MObject sg;
        for (int pass = 0; pass < 2 && sg.isNull(); ++pass)
            for (unsigned i = 0; i < all.length() && sg.isNull(); ++i)
            {
                MDagPath parent = all[i];
                parent.pop();
                if (pass == 0 && !(parent == xfPath))
                    continue;
                MObjectArray sgs;
                MIntArray faceSg;
                MFnMesh(all[i]).getConnectedShaders(all[i].instanceNumber(), sgs, faceSg);
                if (sgs.length())
                    sg = sgs[0];
            }
        pending.set.materialId = sg.isNull() ? defaultMaterial() : materialForShadingGroup(sg, false);

        const ObjectSettings settings = objectSettings(path);
        Instance& inst = pending.instance;
        inst.transform = toTransform(world);
        if (motionVectors)
        {
            const MTime now = MAnimControl::currentTime();
            const MPlug wm = worldMatrixPlug(path);
            const MMatrix a = matrixAt(wm, now + MTime(motionOpen, MTime::uiUnit())), b = matrixAt(wm, now + MTime(motionClose, MTime::uiUnit()));
            if (!a.isEquivalent(b))
            {
                inst.motionStart = toTransform(a);
                inst.motionEnd = toTransform(b);
            }
        }
        inst.name = nodeName;
        inst.visibleToCamera = settings.camera;
        inst.castsShadows = settings.shadowCaster;
        inst.receivesShadows = settings.shadowReceiver;
        inst.visibleInReflections = settings.reflections && settings.secondary;
        inst.visibleInRefractions = settings.refractions && settings.secondary;
        inst.visibleToGI = settings.gi && settings.secondary;
        inst.visibleToAO = settings.ao;
        inst.matte = settings.matte;
        inst.matteSecondary = settings.matteSecondary;
        inst.matteShowBackground = settings.matteBackground;
        inst.matteAlpha = settings.matteAlpha;
        pending.path = path;
        pending.objectSpace = true;
        pendingCurves_.push_back(std::move(pending));
    }

    // True for a mesh instance that Redshift's GeoFur Link put under a fur transform (Redshift doesn't render that
    // copy as a surface; the mesh renders where it was).
    static bool isGeoFurMeshInstance(const MDagPath& meshPath)
    {
        MDagPath parent = meshPath;
        if (parent.length() < 1 || !parent.pop())
            return false;
        MFnDagNode xf(parent);
        for (unsigned c = 0; c < xf.childCount(); ++c)
        {
            const MObject child = xf.child(c);
            if (MFnDependencyNode(child).typeName() != "RedshiftGeoFur")
                continue;
            const MPlug src = MFnDependencyNode(child).findPlug("mesh_object_con", true).source();
            if (!src.isNull() && src.node() == meshPath.node())
                return true;
        }
        return false;
    }

    // Curve sets come after the sphere sets in the renderer's numbering.
    void finishCurves()
    {
        for (PendingCurves& p : pendingCurves_)
        {
            if (p.set.strandStarts.empty())
                continue;
            p.instance.geometry = uint32_t(out_.scene.meshes.size() + out_.scene.sphereSets.size() + out_.scene.curveSets.size());
            out_.scene.curveSets.push_back(std::move(p.set));
            out_.scene.instances.push_back(p.instance);
            // World-space strands: IPR can't simply move them. Fur is in its shape's own space: it can.
            out_.instancePaths.push_back(p.objectSpace ? p.path : MDagPath());
        }
        pendingCurves_.clear();
        curveGroups_.clear();
    }

    // Sphere sets come after every mesh in the renderer's numbering: added once the meshes are known.
    void finishSpheres()
    {
        for (PendingSpheres& p : pendingSpheres_)
        {
            out_.scene.sphereSets.push_back(std::move(p.set));
            p.instance.geometry = 0; // fixed below
            sphereInstances_.push_back(uint32_t(out_.scene.instances.size()));
            out_.scene.instances.push_back(p.instance);
            out_.instancePaths.push_back(p.path);
        }
        for (size_t k = 0; k < sphereInstances_.size(); ++k)
            out_.scene.instances[sphereInstances_[k]].geometry = uint32_t(out_.scene.meshes.size() + k);
        pendingSpheres_.clear();
    }

    // Maya's particle instancer: every particle places copies of the instanced objects. Collected
    // before the meshes are read: per source shape, where its copies go (as matrices to apply after
    // the shape's own world matrix, which is how Maya hands them out) and the instancer's name.
    struct Copies
    {
        std::vector<MMatrix> matrices;
        std::string name;
        // Per copy (parallel to matrices; may be empty): user data the copy carries (a point's colour).
        std::vector<std::vector<std::pair<std::string, std::array<float, 4>>>> userData;
    };
    std::unordered_map<unsigned long, Copies> copies_;

    void instancer(const MDagPath& path)
    {
        MStatus status;
        MFnInstancer fn(path, &status);
        if (!status)
            return;
        MDagPathArray paths;
        MMatrixArray matrices;
        MIntArray starts, indices;
        if (!fn.allInstances(paths, matrices, starts, indices))
            return;
        const std::string name = path.partialPathName().asChar();
        // Particle Info: the points the instancer copies onto (its inputPoints: a particle shape's instance data,
        // MASH's points...). Read from the particle shape itself when that is the source (age, lifespan...).
        ParticleInfoData info;
        if (particleInfo_)
        {
            const unsigned count = starts.length() ? starts.length() - 1 : 0;
            const MPlug inputPoints = MFnDependencyNode(path.node()).findPlug("inputPoints", true);
            const MPlug from = inputPoints.isNull() ? MPlug() : sourceOf(inputPoints);
            MDagPath particlePath;
            if (!from.isNull() && from.node().hasFn(MFn::kParticle) && MDagPath::getAPathTo(from.node(), particlePath))
            {
                MFnParticleSystem ps(particlePath);
                if (ps.count() == count)
                    info = particleInfoOf(ps, count);
            }
            if (!info.id.length() && !inputPoints.isNull())
            {
                MObject keep = inputPoints.asMObject();
                MFnArrayAttrsData a;
                if (!keep.isNull() && a.setObject(keep))
                    info = particleInfoOf(a, count);
            }
        }
        for (unsigned p = 0; p + 1 < starts.length() && p < matrices.length(); ++p)
            for (int k = starts[p]; k < starts[p + 1] && k < int(indices.length()); ++k)
            {
                const MDagPath& shape = paths[unsigned(indices[unsigned(k)])];
                if (!shape.hasFn(MFn::kMesh))
                    continue;
                Copies& c = copies_[MObjectHandle(shape.node()).hashCode()];
                c.name = name;
                c.matrices.push_back(matrices[p]);
                if (particleInfo_)
                {
                    const MMatrix& m = matrices[p];
                    const double size = ((MVector::xAxis * m).length() + (MVector::yAxis * m).length() +
                                         (MVector::zAxis * m).length()) / 3.0;
                    addParticleInfo(c.userData, c.matrices.size(), info, p, size, MPoint() * m, MMatrix::identity);
                }
            }
    }

    bool isInstancerSource(const MObject& shape) const { return copies_.count(MObjectHandle(shape).hashCode()) != 0; }

    // The nearest bvObjectSettings set with Override Particle Instancing on that holds this point cloud (or a group
    // above it); null when none.
    MObject particleSetFor(const MDagPath& path) const
    {
        std::vector<MObject> chain;
        for (MDagPath p = path; p.length() > 0; p.pop())
            chain.push_back(p.node());
        for (const MObject& node : chain) // nearest first
        {
            const auto found = setsByMember_.find(MObjectHandle(node).hashCode());
            if (found == setsByMember_.end())
                continue;
            for (const MObject& so : found->second)
            {
                const MPlug on = plugNamed(MFnDependencyNode(so), "instanceOverride");
                if (!on.isNull() && on.asBool())
                    return so;
            }
        }
        return MObject();
    }

    // A point cloud's arrays: Alembic points (abcPointsShape.outInstanceData: position, rotation in degrees, scale,
    // objectIndex, visibility, velocity and every other point attribute passed through).
    static bool pointArrays(const MDagPath& path, MFnArrayAttrsData& out, MObject& keep)
    {
        MFnDependencyNode node(path.node());
        const MPlug p = node.findPlug("outInstanceData", true);
        if (p.isNull())
            return false;
        keep = p.asMObject();
        if (keep.isNull())
            return false;
        return bool(out.setObject(keep));
    }

    // A point array by name, ignoring case when there's no exact match (Cinema 4D's Alembic points say "Color",
    // "Age", "Lifetime"; Houdini's "Cd", "age").
    static MString pointArrayName(MFnArrayAttrsData& data, const char* name, MFnArrayAttrsData::Type want)
    {
        MFnArrayAttrsData::Type type;
        if (data.checkArrayExist(name, type))
            return type == want ? MString(name) : MString();
        const MStringArray names = data.list();
        for (unsigned i = 0; i < names.length(); ++i)
            if (_stricmp(names[i].asChar(), name) == 0 && data.checkArrayExist(names[i], type) && type == want)
                return names[i];
        return MString();
    }

    static MVectorArray pointVectors(MFnArrayAttrsData& data, const char* name)
    {
        const MString n = pointArrayName(data, name, MFnArrayAttrsData::kVectorArray);
        return n.length() ? data.vectorArray(n) : MVectorArray{};
    }

    static MDoubleArray pointScalars(MFnArrayAttrsData& data, const char* name)
    {
        const MString n = pointArrayName(data, name, MFnArrayAttrsData::kDoubleArray);
        return n.length() ? data.doubleArray(n) : MDoubleArray{};
    }

    // Particle Instancing "Instanced Objects": copies of the set's Instance Objects at the points (before the meshes
    // are read, like Maya's instancer: see Copies). A group keeps its children where they are relative to it.
    void pointInstances(const MDagPath& path)
    {
        const MObject set = particleSetFor(path);
        if (set.isNull())
            return;
        MFnDependencyNode s(set);
        if (plugNamed(s, "particleInstanceMode").asInt() != InstancedObjects)
            return;
        MVectorArray pos, rot, scl, colour;
        MDoubleArray index, visible;
        std::string colourName;
        ParticleInfoData info;
        MStatus status;
        MFnParticleSystem fn(path, &status);
        if (status)
        {
            fn.position(pos);
            rot = particleVectors(fn, "rotationPP");
            if (rot.length() != pos.length())
                rot = particleVectors(fn, "rotation");
            if (rot.length() != pos.length())
            {
                const MDoubleArray spin = particleSpin(fn, pos.length());
                rot.clear();
                for (unsigned i = 0; i < spin.length(); ++i)
                    rot.append(MVector(0, 0, spin[i]));
            }
            scl = particleVectors(fn, "scale");
            if (particleInfo_)
                info = particleInfoOf(fn, pos.length());
            index = particleScalars(fn, "objectIndex");
            visible = particleScalars(fn, "visibility");
            for (const char* name : {"rgbPP", "Cd", "color"})
            {
                colour = particleVectors(fn, name);
                if (colour.length() == pos.length())
                {
                    colourName = name;
                    break;
                }
            }
        }
        else
        {
            MFnArrayAttrsData a;
            MObject keep;
            if (!pointArrays(path, a, keep))
                return;
            pos = pointVectors(a, "position");
            rot = pointVectors(a, "rotation");
            scl = pointVectors(a, "scale");
            if (particleInfo_)
                info = particleInfoOf(a, pos.length());
            index = pointScalars(a, "objectIndex");
            visible = pointScalars(a, "visibility");
            for (const char* name : {"Cd", "color", "rgbPP", "colour"})
            {
                colour = pointVectors(a, name);
                if (colour.length() == pos.length())
                {
                    colourName = name;
                    break;
                }
            }
        }
        if (!pos.length())
            return;
        // The objects: each with the meshes under it.
        struct Source
        {
            MMatrix rootInverse;
            std::vector<MDagPath> meshes;
        };
        std::vector<Source> sources;
        const MPlug list = plugNamed(s, "instanceObjects");
        for (unsigned i = 0; !list.isNull() && i < list.numElements(); ++i)
        {
            const MPlug src = sourceOf(list.elementByPhysicalIndex(i));
            Source so;
            if (!src.isNull() && src.node().hasFn(MFn::kDagNode))
            {
                MDagPath root;
                MDagPath::getAPathTo(src.node(), root);
                so.rootInverse = root.inclusiveMatrixInverse();
                MItDag it(MItDag::kDepthFirst, MFn::kMesh);
                it.reset(root, MItDag::kDepthFirst, MFn::kMesh);
                for (; !it.isDone(); it.next())
                {
                    MDagPath mp;
                    it.getPath(mp);
                    if (!MFnDagNode(mp).isIntermediateObject())
                        so.meshes.push_back(mp);
                }
            }
            sources.push_back(so);
        }
        if (sources.empty())
        {
            warn("Particle Instancing on '" + std::string(path.partialPathName().asChar()) +
                 "': no Instance Objects connected to " + std::string(s.name().asChar()) + ".");
            return;
        }
        const MMatrix pointsWorld = path.inclusiveMatrix();
        const std::string name = path.partialPathName().asChar();
        const double degToRad = 3.14159265358979 / 180.0;
        for (unsigned i = 0; i < pos.length(); ++i)
        {
            if (i < visible.length() && visible[i] <= 0.0)
                continue;
            const int k = i < index.length() ? int(index[i]) : 0;
            if (k < 0 || k >= int(sources.size()) || sources[size_t(k)].meshes.empty())
                continue;
            MTransformationMatrix tm;
            if (i < scl.length())
            {
                const double sc[3] = {scl[i].x, scl[i].y, scl[i].z};
                tm.setScale(sc, MSpace::kTransform);
            }
            if (i < rot.length())
                tm.rotateTo(MEulerRotation(rot[i].x * degToRad, rot[i].y * degToRad, rot[i].z * degToRad));
            tm.setTranslation(pos[i], MSpace::kTransform);
            const MMatrix m = sources[size_t(k)].rootInverse * tm.asMatrix() * pointsWorld;
            for (const MDagPath& mesh : sources[size_t(k)].meshes)
            {
                Copies& c = copies_[MObjectHandle(mesh.node()).hashCode()];
                c.name = name;
                if (!colourName.empty())
                    c.userData.resize(c.matrices.size());
                c.matrices.push_back(m);
                if (!colourName.empty() && i < colour.length())
                    c.userData.push_back({{colourName, {float(colour[i].x), float(colour[i].y), float(colour[i].z), 1.0f}}});
                else if (!c.userData.empty())
                    c.userData.emplace_back();
                if (particleInfo_)
                    addParticleInfo(c.userData, c.matrices.size(), info, i,
                                    i < scl.length() ? particleScale(scl[i]) : 1.0, MPoint(pos[i]) * pointsWorld, pointsWorld);
            }
        }
    }

    // Particle Instancing "Spheres" / "Points": the cloud as a sphere set. Radius: the points' scale x Radius Scale
    // (Spheres), else Radius x Radius Scale; Points: always Radius x Radius Scale. Every point attribute becomes
    // readable by attribute / user-data nodes; velocity gives motion vectors and blur.
    void pointSpheres(const MDagPath& path)
    {
        const MObject set = particleSetFor(path);
        if (set.isNull())
            return;
        MFnDependencyNode s(set);
        const auto mode = ParticleMode(plugNamed(s, "particleInstanceMode").asInt());
        if (mode == InstancedObjects)
            return;
        MFnArrayAttrsData a;
        MObject keep;
        if (!pointArrays(path, a, keep))
            return;
        const MVectorArray pos = pointVectors(a, "position");
        const unsigned count = pos.length();
        if (!count)
            return;
        const MVectorArray scale = pointVectors(a, "scale");
        const MDoubleArray uniformScale = pointScalars(a, "scale");
        const MVectorArray vel = pointVectors(a, "velocity");
        const MDoubleArray visible = pointScalars(a, "visibility");
        const MDoubleArray radiusPP = pointScalars(a, "radiusPP");
        const MDoubleArray radiusArray = pointScalars(a, "radius");
        const double radius = std::max(plugFloat(plugNamed(s, "particleRadius"), 0.1f), 1e-5f);
        const double radiusScale = plugFloat(plugNamed(s, "particleRadiusScale"), 1.0f);
        PendingSpheres pending;
        pending.path = path;
        MVectorArray velocities;
        MDoubleArray spin;
        if (mode == Square)
            for (const char* name : {"rotationPP", "spriteTwistPP", "rotation"})
            {
                spin = pointScalars(a, name);
                if (spin.length() == count)
                    break;
                const MVectorArray euler = pointVectors(a, name);
                if (euler.length() == count)
                {
                    spin.clear();
                    for (unsigned i = 0; i < count; ++i)
                        spin.append(euler[i].z);
                    break;
                }
            }
        MDoubleArray keptSpin;
        std::vector<unsigned> kept;
        kept.reserve(count);
        for (unsigned i = 0; i < count; ++i)
        {
            if (i < visible.length() && visible[i] <= 0.0)
                continue;
            double r = radius;
            if (mode != Points)
            {
                if (radiusPP.length() == count)
                    r = radiusPP[i];
                else if (radiusArray.length() == count)
                    r = radiusArray[i];
                else if (i < scale.length())
                    r = particleScale(scale[i]);
                else if (uniformScale.length() == count)
                    r = uniformScale[i];
            }
            pending.set.spheres.push_back({float(pos[i].x), float(pos[i].y), float(pos[i].z),
                                           float(std::max(r * radiusScale, 1e-5))});
            kept.push_back(i);
            if (vel.length() == count)
                velocities.append(vel[i]);
            if (spin.length() == count)
                keptSpin.append(spin[i]);
        }
        // Point attributes for attribute / user-data nodes (vectors as colours, numbers as greys).
        const MStringArray names = a.list();
        MFnArrayAttrsData::Type t;
        for (unsigned n = 0; n < names.length() && pending.set.attributes.size() < 16; ++n)
        {
            const std::string an = names[n].asChar();
            if (an == "position" || an == "abcAttrInfo")
                continue;
            if (!a.checkArrayExist(names[n], t))
                continue;
            bv::AttributeSet attribute;
            attribute.name = an;
            if (t == MFnArrayAttrsData::kVectorArray)
            {
                const MVectorArray v = a.vectorArray(names[n]);
                if (v.length() != count)
                    continue;
                for (unsigned i : kept)
                    attribute.values.push_back({float(v[i].x), float(v[i].y), float(v[i].z), 1.0f});
            }
            else if (t == MFnArrayAttrsData::kDoubleArray)
            {
                const MDoubleArray v = a.doubleArray(names[n]);
                if (v.length() != count)
                    continue;
                for (unsigned i : kept)
                    attribute.values.push_back({float(v[i]), float(v[i]), float(v[i]), 1.0f});
            }
            else
                continue;
            pending.set.attributes.push_back(std::move(attribute));
        }
        if (particleInfo_)
            addParticleInfo(pending.set, particleInfoOf(a, count), kept, path.inclusiveMatrix());
        finishParticles(pending, set, mode, velocities, keptSpin);
    }

    // own: the mesh itself is in the picture (visible, in the layer); false = only its instancer copies.
    void mesh(const MDagPath& path, bool own = true)
    {
        if (clipGeometry.isCutter(path) && !cutterPass_)
            return; // (render-time cutters are read last, by finishClip)
        MStatus status;
        MFnMesh fn(path, &status);
        if (!status || fn.numPolygons() == 0)
            return;
        ObjectSettings settings = objectSettings(path);
        if (cutterPass_)
            settings.displacement = false; // (cut faces must stay where the cutter's shape says)
        const MPlug inMeshPlug = fn.findPlug("inMesh", true), outMeshPlug = fn.findPlug("outMesh", true);
        out_.meshHashes.push_back({MObjectHandle(path.node()), meshShapeHash(path.node())});

        MObjectArray sgs;
        MIntArray faceSg;
        fn.getConnectedShaders(path.instanceNumber(), sgs, faceSg);
        // Render-time Clip Geo: this object's bit and its cutters (the renderer leaves out what they cut).
        ClipGeometry::RenderReceiver rclip;
        if (own && !cutterPass_)
            rclip = clipGeometry.renderReceiver(path, out_.warnings);
        if (rclip.bit)
            clipReceiverCutBy_[rclip.bit] = rclip.cutBy;
        if (rclip.bit && sgs.length())
            clipReceiverSg_[rclip.bit] = sgs[faceSg.length() && faceSg[0] >= 0 ? unsigned(faceSg[0]) : 0u];
        if (cutterPass_ && !cutterPass_->sg.isNull())
        {
            // Cut faces in the receiver's material.
            sgs.clear();
            sgs.append(cutterPass_->sg);
            faceSg = MIntArray(unsigned(fn.numPolygons()), 0);
        }
        const auto clipped = own && !cutterPass_ ? clipGeometry.cut(path, sgs, faceSg, out_.warnings) : ClipGeometry::Result{};
        if (clipped.fullyCut)
            return;
        const bool hasClip = !clipped.mesh.isNull();
        if (hasClip)
        {
            if (!fn.setObject(clipped.mesh) || fn.numPolygons() == 0)
                return;
        }

        // Subdivision with Maya's own smoothing (what the smooth mesh preview shows). Each base face
        // turns into a run of faces in order: 4^level for a quad, n * 4^(level-1) for an n-sided face.
        lastEdgePixels_ = -1.0;
        const int level = hasClip ? 0 : subdivisionLevel(path, fn, settings);
        MMeshSmoothOptions smoothOptions;
        smoothOptions.setDivisions(level);
        smoothOptions.setSmoothUVs(true);
        {
            // The shape's own smoothing settings, as its smooth mesh preview draws them. Maya's API
            // defaults to the legacy Maya Catmull-Clark, which cuts open ends and thin bevels square
            // where OpenSubdiv (Maya's default preview, and what matches Redshift) rounds them.
            MFnDependencyNode shapeFn(path.node());
            auto shapeInt = [&](const char* a, int fallback) {
                const MPlug p = plugNamed(shapeFn, a);
                return p.isNull() ? fallback : p.asInt();
            };
            if (shapeInt("smoothDrawType", 2) == 0)
            {
                smoothOptions.setSubdivisionType(MMeshSmoothOptions::kCatmullClark);
                smoothOptions.setBoundaryRule(MMeshSmoothOptions::BoundaryRule(std::clamp(shapeInt("boundaryRule", 1), 0, 2)));
                smoothOptions.setKeepBorderEdge(shapeInt("keepBorder", 0) != 0);
                smoothOptions.setKeepHardEdge(shapeInt("keepHardEdge", 0) != 0);
                smoothOptions.setPropEdgeHardness(shapeInt("propagateEdgeHardness", 0) != 0);
                smoothOptions.setSmoothness(float(std::clamp(shapeInt("continuity", 1), 0, 1)));
            }
            else
            {
                smoothOptions.setSubdivisionType(MMeshSmoothOptions::kOpenSubdivCatmullClarkUniform);
                // 1 sharp edges and corners, 2 sharp edges (0 "none" crashed Maya in a test: not used).
                smoothOptions.setOpenSubdivVertexBoundary(
                    MMeshSmoothOptions::OpenSubdivVertexBoundary(std::clamp(shapeInt("osdVertBoundary", 1), 1, 2)));
                smoothOptions.setOpenSubdivFaceVaryingBoundary(
                    MMeshSmoothOptions::OpenSubdivVertexBoundary(std::clamp(shapeInt("osdFvarBoundary", 3), 0, 3)));
                smoothOptions.setOpenSubdivSmoothTriangles(shapeInt("osdSmoothTriangles", 0) != 0);
                smoothOptions.setOpenSubdivCreaseMethod(
                    MMeshSmoothOptions::OpenSubdivCreaseMethod(std::clamp(shapeInt("osdCreaseMethod", 0), 0, 1)));
            }
        }
        // One output mesh per material on this object. Corners are welded when position,
        // normal and UV all match.
        struct Builder
        {
            Mesh mesh;
            std::unordered_map<uint64_t, uint32_t> weld;
            std::vector<std::pair<int32_t, int32_t>> src; // per vertex: Maya point index, normal index
        };
        std::map<uint32_t, Builder> byMaterial;
        std::map<uint32_t, int> slotOfMaterial; // which shading-group slot a bucket came from (-1: default)
        std::set<uint32_t> capMats;            // Clip Geo's cut faces' material copies
        bool hasUvs = false;

        // Kept from the last read? (See g_keptMeshes.) Not for meshes whose colour sets are read
        // or whose deformation over the frame is sampled: those are read every time.
        const bool samplesDeformation = !hasClip && motionVectors && sampleDeformation && settings.motionVectors &&
                                        !inMeshPlug.source().isNull();
        const bool keepable = !hasClip && !cutterPass_ && attributeNames_.empty() && !samplesDeformation && !std::getenv("BV_NO_MESH_CACHE");
        uint64_t keepKey = 0;
        KeptMesh* kept = nullptr;
        if (keepable)
        {
            uint64_t h = meshShapeHash(path.node()) ^ (uint64_t(level) << 56);
            MFnDependencyNode shapeFn(path.node());
            for (const char* a : {"smoothDrawType", "boundaryRule", "keepBorder", "keepHardEdge", "propagateEdgeHardness",
                                  "continuity", "osdVertBoundary", "osdFvarBoundary", "osdSmoothTriangles", "osdCreaseMethod"})
            {
                const MPlug plug = plugNamed(shapeFn, a);
                h = (h ^ uint64_t(plug.isNull() ? 77 : plug.asInt() + 1)) * 1099511628211ull;
            }
            h = (h ^ uint64_t(settings.smooth ? 3 : 5)) * 1099511628211ull;
            h = hashInts(h, faceSg);
            // Which slots share a material (faces are grouped by material), not which materials they are: a new
            // material or shading group dropped on the object (IPR) reuses the geometry instead of smoothing again.
            {
                std::vector<uint32_t> slotMats(sgs.length());
                for (unsigned i = 0; i < sgs.length(); ++i)
                    slotMats[i] = materialForShadingGroup(sgs[i], settings.displacement);
                for (unsigned i = 0; i < sgs.length(); ++i)
                {
                    unsigned first = i;
                    for (unsigned j = 0; j < i; ++j)
                        if (slotMats[j] == slotMats[i])
                        {
                            first = j;
                            break;
                        }
                    h = (h ^ uint64_t(first + 1 + (slotMats[i] == defaultMaterial() ? 1000000u : 0u))) * 1099511628211ull;
                }
            }
            // UVs (values and which corner uses which), normals (hard / soft edges), creases
            MString uvSet;
            fn.getCurrentUVSetName(uvSet);
            h = hashBytes(h, uvSet.asChar(), uvSet.length());
            if (fn.numUVs() > 0)
            {
                MFloatArray cageU, cageV;
                fn.getUVs(cageU, cageV);
                h = hashFloats(hashFloats(h, cageU), cageV);
                MIntArray uvCountsCage, uvIdsCage;
                fn.getAssignedUVs(uvCountsCage, uvIdsCage);
                h = hashInts(hashInts(h, uvCountsCage), uvIdsCage);
            }
            {
                MStatus st;
                const float* rawNormals = fn.getRawNormals(&st);
                if (st && rawNormals)
                    h = hashBytes(h, rawNormals, size_t(fn.numNormals()) * 3 * sizeof(float));
                MIntArray nCounts, nIds;
                fn.getNormalIds(nCounts, nIds);
                h = hashInts(h, nIds);
                MUintArray creaseEdges, creaseVerts;
                MDoubleArray creaseEdgeValues, creaseVertValues;
                if (fn.getCreaseEdges(creaseEdges, creaseEdgeValues))
                    for (unsigned i = 0; i < creaseEdges.length(); ++i)
                        h = (h ^ (uint64_t(creaseEdges[i]) * 31 + uint64_t(creaseEdgeValues[i] * 1000.0))) * 1099511628211ull;
                if (fn.getCreaseVertices(creaseVerts, creaseVertValues))
                    for (unsigned i = 0; i < creaseVerts.length(); ++i)
                        h = (h ^ (uint64_t(creaseVerts[i]) * 37 + uint64_t(creaseVertValues[i] * 1000.0))) * 1099511628211ull;
            }
            keepKey = h ? h : 1;
            const auto found = g_keptMeshes.find(MObjectHandle(path.node()).hashCode());
            if (found != g_keptMeshes.end() && found->second.key == keepKey)
                kept = &found->second;
        }
        if (kept)
        {
            kept->stamp = g_keptStamp;
            hasUvs = kept->hasUvs;
            for (const auto& [slot, geometry] : kept->buckets)
            {
                const uint32_t mat = slot >= 0 && unsigned(slot) < sgs.length()
                                         ? materialForShadingGroup(sgs[unsigned(slot)], settings.displacement)
                                         : defaultMaterial();
                byMaterial[mat].mesh = geometry;
            }
            ++out_.meshesReused;
        }
        else
        {
        MObject smooth; // the subdivided mesh's data: must live as long as fn uses it
        if (level > 0)
        {
            if (!settings.smooth)
                warn("'" + std::string(path.partialPathName().asChar()) + "': linear subdivision isn't supported; smoothed.");
            MFnMeshData data;
            smooth = data.create();
            {
                MeshTimer timer(g_meshSeconds[0]);
                fn.generateSmoothMesh(smooth, &smoothOptions, &status);
            }
            if (status)
                MGlobal::displayInfo(MString("BrianVision: '") + path.partialPathName() + "' subdivided " + level +
                                     (level == 1 ? " level (" : " levels (") + fn.numPolygons() + " faces -> " +
                                     MFnMesh(smooth).numPolygons() +
                                     (lastEdgePixels_ >= 0.0 ? MString(", cage edges ~") + int(lastEdgePixels_ + 0.5) + " px)" : MString(")")));
            if (status)
            {
                MIntArray counts, verts;
                fn.getVertices(counts, verts);
                MIntArray sub;
                for (unsigned f = 0; f < counts.length(); ++f)
                {
                    const int n = counts[f];
                    const int children = n == 4 ? (1 << (2 * level)) : n * (1 << (2 * (level - 1)));
                    const int sg = f < faceSg.length() ? faceSg[f] : -1;
                    for (int k = 0; k < children; ++k)
                        sub.append(sg);
                }
                fn.setObject(smooth);
                if (int(sub.length()) == fn.numPolygons())
                    faceSg = sub;
                else
                {
                    warn("'" + std::string(path.partialPathName().asChar()) +
                         "': per-face materials couldn't be matched after subdivision; the first material is used.");
                    faceSg = MIntArray(unsigned(fn.numPolygons()), faceSg.length() ? faceSg[0] : -1);
                }
            }
        }
        if (cutterPass_ && cutterPass_->index < clipTriangles_.size())
        {
            // The cutter's shape as rendered (smoothed too): what the renderer tests "inside" against.
            auto& tris = clipTriangles_[cutterPass_->index];
            tris.clear();
            MPointArray cp;
            MIntArray triCounts, triVerts;
            const MMatrix world = path.inclusiveMatrix();
            if (fn.getPoints(cp, MSpace::kObject) && fn.getTriangles(triCounts, triVerts))
                for (unsigned k = 0; k + 2 < triVerts.length(); k += 3)
                {
                    DistanceTriangle t{};
                    for (int c = 0; c < 3; ++c)
                    {
                        const MPoint q = cp[triVerts[k + c]] * world;
                        t.points[c] = {float(q.x), float(q.y), float(q.z)};
                    }
                    t.object = cutterPass_->index;
                    tris.push_back(t);
                }
        }
        std::vector<uint32_t> sgMaterial(sgs.length());
        for (unsigned i = 0; i < sgs.length(); ++i)
            sgMaterial[i] = materialForShadingGroup(sgs[i], settings.displacement);
        // Clip Geo's cut faces: copies of their materials, so they are pieces of their own (Edge Radius
        // rounds only where a cut face meets the original surface).
        if (clipped.capSlotStart >= 0)
        {
            std::map<uint32_t, uint32_t> capCopy;
            for (unsigned i = unsigned(clipped.capSlotStart); i < sgs.length(); ++i)
            {
                const uint32_t from = sgMaterial[i];
                auto found = capCopy.find(from);
                if (found == capCopy.end())
                {
                    Material copy = out_.scene.materials[from];
                    found = capCopy.emplace(from, uint32_t(out_.scene.materials.size())).first;
                    out_.scene.materials.push_back(std::move(copy));
                    out_.materialNodes.push_back(out_.materialNodes[from]);
                }
                sgMaterial[i] = found->second;
                capMats.insert(found->second);
            }
        }

        std::unique_ptr<MeshTimer> readTimer = std::make_unique<MeshTimer>(g_meshSeconds[1]);
        MFloatPointArray points;
        fn.getPoints(points, MSpace::kObject);
        MFloatVectorArray normals;
        // Subdivided meshes: smooth normals per vertex (the subdivided data's own normals come out
        // per face, which made glass look frosted).
        const bool vertexNormals = level > 0;
        if (vertexNormals)
            fn.getVertexNormals(false, normals, MSpace::kObject);
        else
            fn.getNormals(normals, MSpace::kObject);
        MFloatArray us, vs;
        hasUvs = fn.numUVs() > 0;
        if (hasUvs)
            fn.getUVs(us, vs);

        // Colour sets the scene's shader nodes read, per face-vertex.
        std::vector<std::pair<std::string, MColorArray>> colourSets;
        if (!attributeNames_.empty())
        {
            MStringArray sets;
            fn.getColorSetNames(sets);
            MString current = fn.currentColorSetName();
            for (const std::string& name : attributeNames_)
            {
                MString set = name == kCurrentColorSet ? current : MString(name.c_str());
                bool found = false;
                for (unsigned k = 0; k < sets.length(); ++k)
                    found = found || sets[k] == set;
                if (!found || set.length() == 0)
                    continue;
                MColorArray c;
                const MColor black(0, 0, 0, 1);
                fn.getFaceVertexColors(c, &set, &black);
                colourSets.push_back({name, c});
            }
        }
        // Deformation over the frame (Motion Vectors): the points half a frame either side.
        MFloatPointArray pointsStart, pointsEnd;
        if (motionVectors && sampleDeformation && settings.motionVectors && !inMeshPlug.source().isNull())
        {
            const MTime now = MAnimControl::currentTime();
            const MPlug& outMesh = outMeshPlug;
            for (int k = 0; k < 2; ++k)
            {
                MDGContext ctx(now + MTime(k == 0 ? motionOpen : motionClose, MTime::uiUnit()));
                MDGContextGuard guard(ctx);
                MObject data;
                outMesh.getValue(data);
                MFnMesh other(data);
                MFnMeshData smoothData;
                MObject smoothOther = level > 0 ? smoothData.create() : MObject();
                if (level > 0)
                {
                    other.generateSmoothMesh(smoothOther, &smoothOptions);
                    other.setObject(smoothOther);
                }
                (k == 0 ? pointsStart : pointsEnd).clear();
                other.getPoints(k == 0 ? pointsStart : pointsEnd, MSpace::kObject);
            }
            if (pointsStart.length() != points.length() || pointsEnd.length() != points.length())
            {
                pointsStart.clear();
                pointsEnd.clear();
            }
        }

        MIntArray triCounts, triOffsets, vertCounts, vertList, normalCounts, normalIds, uvCounts, uvIds;
        fn.getTriangleOffsets(triCounts, triOffsets);
        fn.getVertices(vertCounts, vertList);
        fn.getNormalIds(normalCounts, normalIds);
        if (hasUvs)
            fn.getAssignedUVs(uvCounts, uvIds);
        readTimer.reset();
        MeshTimer weldTimer(g_meshSeconds[2]);

        // The same layout as at the last read (a mesh that only deforms)? Then its vertices and uvs stand: each
        // vertex takes its new point and normal, and the triangles are listed again from Maya's (see
        // KeptMesh::topoKey). BV_NO_TOPO_CACHE=1: off.
        uint64_t topoKey = 0;
        bool sameLayout = false;
        std::vector<uint32_t> cornerVertex; // face corner (index into vertList) -> vertex of its bucket
        if (keepable && !std::getenv("BV_NO_TOPO_CACHE"))
        {
            uint64_t h = 1469598103934665603ull ^ uint64_t(level) ^ (vertexNormals ? 256u : 0u);
            h = hashInts(hashInts(h, vertCounts), vertList);
            if (!vertexNormals)
                h = hashInts(h, normalIds);
            if (hasUvs)
                h = hashFloats(hashFloats(hashInts(hashInts(h, uvCounts), uvIds), us), vs);
            h = hashInts(h, faceSg);
            for (size_t i = 0; i < sgMaterial.size(); ++i)
            {
                // (which shading groups share a material: they share a bucket)
                size_t first = i;
                for (size_t j = 0; j < i; ++j)
                    if (sgMaterial[j] == sgMaterial[i])
                    {
                        first = j;
                        break;
                    }
                h = (h ^ uint64_t(first + 1)) * 1099511628211ull;
            }
            topoKey = h ? h : 1;
            const auto found = g_keptMeshes.find(MObjectHandle(path.node()).hashCode());
            if (found != g_keptMeshes.end() && found->second.topoKey == topoKey &&
                found->second.sources.size() == found->second.buckets.size() && !found->second.buckets.empty() &&
                found->second.cornerVertex.size() == vertList.length())
            {
                const KeptMesh& old = found->second;
                sameLayout = true;
                for (size_t bi = 0; bi < old.buckets.size() && sameLayout; ++bi)
                    for (const auto& sv : old.sources[bi])
                        if (sv.first < 0 || unsigned(sv.first) >= points.length() || sv.second < 0 ||
                            unsigned(sv.second) >= normals.length())
                        {
                            sameLayout = false;
                            break;
                        }
                for (size_t bi = 0; bi < old.buckets.size() && sameLayout; ++bi)
                {
                    const int slot = old.buckets[bi].first;
                    const uint32_t mat = slot >= 0 && unsigned(slot) < sgMaterial.size() ? sgMaterial[unsigned(slot)] : defaultMaterial();
                    Builder& b = byMaterial[mat];
                    slotOfMaterial.try_emplace(mat, slot);
                    const Mesh& from = old.buckets[bi].second;
                    b.mesh.indices.reserve(from.indices.size());
                    b.mesh.uvs = from.uvs;
                    b.src = old.sources[bi];
                    b.mesh.positions.resize(b.src.size());
                    b.mesh.normals.resize(b.src.size());
                    for (size_t v = 0; v < b.src.size(); ++v)
                    {
                        const MFloatPoint& pt = points[unsigned(b.src[v].first)];
                        b.mesh.positions[v] = {pt.x, pt.y, pt.z};
                        const MFloatVector& nv = normals[unsigned(b.src[v].second)];
                        b.mesh.normals[v] = {nv.x, nv.y, nv.z};
                    }
                }
                if (sameLayout)
                {
                    ++out_.meshesSameLayout;
                    cornerVertex = old.cornerVertex;
                }
            }
        }
        if (!sameLayout)
            cornerVertex.assign(vertList.length(), ~0u);

        unsigned faceVertexBase = 0, uvBase = 0, triIndex = 0;
        for (unsigned f = 0; f < vertCounts.length(); ++f)
        {
            const int sgIndex = f < faceSg.length() ? faceSg[f] : -1;
            if (sgIndex == kClipOpenFace)
            {
                // Clip Geo open hole: this cut face isn't there.
                triIndex += unsigned(triCounts[f]);
                faceVertexBase += unsigned(vertCounts[f]);
                if (hasUvs)
                    uvBase += unsigned(uvCounts[f]);
                continue;
            }
            const uint32_t mat = sgIndex >= 0 && unsigned(sgIndex) < sgMaterial.size() ? sgMaterial[sgIndex] : defaultMaterial();
            Builder& b = byMaterial[mat];
            slotOfMaterial.try_emplace(mat, sgIndex >= 0 && unsigned(sgIndex) < sgMaterial.size() ? sgIndex : -1);
            const bool faceHasUvs = hasUvs && uvCounts[f] > 0;
            for (int t = 0; t < triCounts[f]; ++t, ++triIndex)
            {
                // getTriangleOffsets gives offsets into the whole mesh's face-vertex list (the
                // same list getVertices returns), not offsets within the face. Never read past
                // the arrays: skip a triangle whose offsets don't fit this face.
                bool valid = true;
                for (int k = 0; k < 3; ++k)
                {
                    const unsigned fv = unsigned(triOffsets[triIndex * 3 + k]);
                    if (fv >= vertList.length() || fv - faceVertexBase >= unsigned(vertCounts[f]))
                        valid = false;
                }
                if (!valid)
                    continue;
                if (sameLayout)
                {
                    // (vertices kept: only the triangle list is new)
                    const uint32_t a = cornerVertex[unsigned(triOffsets[triIndex * 3])],
                                   bb = cornerVertex[unsigned(triOffsets[triIndex * 3 + 1])],
                                   c = cornerVertex[unsigned(triOffsets[triIndex * 3 + 2])];
                    if (a != ~0u && bb != ~0u && c != ~0u)
                    {
                        b.mesh.indices.push_back(a);
                        b.mesh.indices.push_back(bb);
                        b.mesh.indices.push_back(c);
                    }
                    continue;
                }
                for (int k = 0; k < 3; ++k)
                {
                    const unsigned fv = unsigned(triOffsets[triIndex * 3 + k]);
                    const unsigned local = fv - faceVertexBase;
                    const int vid = vertList[fv];
                    const int nid = vertexNormals ? vid : normalIds[fv];
                    const int uvid = faceHasUvs ? uvIds[uvBase + local] : -1;
                    const uint64_t key = (uint64_t(uint32_t(vid)) * 2654435761ull) ^ (uint64_t(uint32_t(nid)) << 21) ^
                                         (uint64_t(uint32_t(uvid + 1)) << 42);
                    auto [it, inserted] = b.weld.try_emplace(key, uint32_t(b.mesh.positions.size()));
                    if (inserted)
                    {
                        const MFloatPoint& p = points[vid];
                        b.src.push_back({int32_t(vid), int32_t(nid)});
                        b.mesh.positions.push_back({p.x, p.y, p.z});
                        const MFloatVector& n = normals[nid];
                        b.mesh.normals.push_back({n.x, n.y, n.z});
                        b.mesh.uvs.push_back(uvid >= 0 ? Vec2{us[uvid], vs[uvid]} : Vec2{0, 0});
                        if (b.mesh.attributes.size() != colourSets.size())
                        {
                            b.mesh.attributes.resize(colourSets.size());
                            for (size_t cs = 0; cs < colourSets.size(); ++cs)
                                b.mesh.attributes[cs].name = colourSets[cs].first;
                        }
                        for (size_t cs = 0; cs < colourSets.size(); ++cs)
                        {
                            const MColor& c = colourSets[cs].second[fv];
                            b.mesh.attributes[cs].values.push_back({c.r, c.g, c.b, c.a});
                        }
                        if (pointsStart.length())
                        {
                            const MFloatPoint &a = pointsStart[vid], &e = pointsEnd[vid];
                            b.mesh.motion.push_back({e.x - a.x, e.y - a.y, e.z - a.z});
                        }
                    }
                    b.mesh.indices.push_back(it->second);
                    cornerVertex[fv] = it->second;
                }
            }
            faceVertexBase += unsigned(vertCounts[f]);
            if (hasUvs)
                uvBase += unsigned(uvCounts[f]);
        }
        if (keepable)
        {
            KeptMesh& keep = g_keptMeshes[MObjectHandle(path.node()).hashCode()];
            keep.key = keepKey;
            keep.stamp = g_keptStamp;
            keep.hasUvs = hasUvs;
            keep.buckets.clear();
            keep.sources.clear();
            keep.topoKey = topoKey;
            keep.cornerVertex = std::move(cornerVertex);
            for (const auto& [mat, b] : byMaterial)
            {
                keep.buckets.push_back({slotOfMaterial.count(mat) ? slotOfMaterial[mat] : -1, b.mesh});
                keep.sources.push_back(b.src);
            }
        }
        } // (not kept from the last read)

        const Transform xf = toTransform(path.inclusiveMatrix());
        // Cryptomatte names: the object (its transform's shortest unique name) and the asset (the
        // top-level group it's under; itself when it isn't in a group).
        MDagPath xfPath = path;
        xfPath.pop();
        const std::string objectName = xfPath.partialPathName().asChar();
        std::string assetName = xfPath.fullPathName().asChar();
        if (!assetName.empty() && assetName[0] == '|')
            assetName.erase(0, 1);
        assetName = assetName.substr(0, assetName.find('|'));
        // Per-object user data: numeric / colour attributes of that name on the shape or transform.
        std::vector<std::pair<std::string, std::array<float, 4>>> userData;
        for (const std::string& name : attributeNames_)
        {
            if (name == kCurrentColorSet)
                continue;
            for (const MObject& node : {path.node(), xfPath.node()})
            {
                MFnDependencyNode dn(node);
                const MPlug p = plugNamed(dn, name.c_str());
                if (p.isNull())
                    continue;
                std::array<float, 4> v{0, 0, 0, 1};
                if (p.isCompound() && p.numChildren() >= 3)
                    v = {p.child(0).asFloat(), p.child(1).asFloat(), p.child(2).asFloat(), 1.0f};
                else if (!p.isCompound() && !p.isArray())
                {
                    const float x = p.asFloat();
                    v = {x, x, x, 1.0f};
                }
                else
                    continue;
                userData.push_back({name, v});
                break;
            }
        }
        // Motion Vectors: where the object is half a frame either side.
        Transform motionStart{}, motionEnd{};
        if (motionVectors && settings.motionVectors)
        {
            const MTime now = MAnimControl::currentTime();
            const MPlug wm = worldMatrixPlug(path);
            motionStart = toTransform(matrixAt(wm, now + MTime(motionOpen, MTime::uiUnit())));
            motionEnd = toTransform(matrixAt(wm, now + MTime(motionClose, MTime::uiUnit())));
        }
        // Clip Geo Edge Radius: a Round Corners normal. The pieces of this object get one instance each, in
        // byMaterial's order, the cut faces' pieces last (their material copies are the newest): then only
        // the cut edge is rounded (where a cut-face piece meets an original-surface piece). Otherwise (no
        // separate cut faces, instancer copies in between) the whole object's edges, as before.
        int clipNormal = -1;
        // (Render-time Clip Geo: receivers and their cut faces round where they meet; see OpRoundCorners i1 = 3.)
        const bool renderClipRound = cutterPass_ || rclip.bit;
        const float clipRadius = cutterPass_ ? cutterPass_->radius : rclip.bit ? rclip.radius : clipped.radius;
        float roundFirst = 0.0f, roundCaps = 0.0f, roundEnd = 0.0f;
        bool cutEdgeOnly = false;
        if (clipped.radius > 0.0f && own && !capMats.empty() && !copies_.count(MObjectHandle(path.node()).hashCode()))
        {
            uint32_t index = uint32_t(out_.scene.instances.size());
            int64_t firstCap = -1;
            bool together = true;
            for (const auto& [mat, b] : byMaterial)
            {
                if (b.mesh.indices.empty())
                    continue;
                const bool cap = capMats.count(mat) != 0;
                if (cap && firstCap < 0)
                    firstCap = index;
                together = together && (cap || firstCap < 0);
                ++index;
            }
            cutEdgeOnly = together && firstCap > int64_t(out_.scene.instances.size());
            roundFirst = float(out_.scene.instances.size());
            roundCaps = float(firstCap);
            roundEnd = float(index);
        }
        for (auto& [mat, b] : byMaterial)
        {
            if (b.mesh.indices.empty())
                continue;
            if (!hasUvs)
                b.mesh.uvs.clear();
            b.mesh.materialId = mat;
            const Material& base = out_.scene.materials[mat];
            if (clipRadius > 0.0f && !(base.normalMap.connected() && base.normalMapWorld))
            {
                if (clipNormal < 0)
                {
                    ShaderNode round;
                    round.name = "Clip Geo Edge Radius";
                    round.op = OpRoundCorners;
                    round.i[0] = 16;
                    round.i[1] = renderClipRound ? 3 : cutEdgeOnly ? 2 : 1; // 1: keep the rounding on this receiver
                    round.f[0] = clipRadius;
                    round.f[1] = 0.28f;
                    round.f[2] = roundFirst;
                    round.f[3] = roundCaps;
                    round.f[4] = roundEnd;
                    round.f[5] = clipGeometry.minEdgeAngle();
                    clipNormal = addGraphNode(std::move(round));
                }
                int normal = clipNormal;
                if (base.normalMap.connected())
                {
                    // The material's own (tangent-space) normal map, laid over the rounded normal.
                    ShaderNode tilt;
                    tilt.name = "Clip Geo Edge Radius + normal map";
                    tilt.op = OpNormalTilt;
                    tilt.in[0].node = clipNormal;
                    tilt.in[1] = normalMapInput(base.normalMap, tilt.name);
                    tilt.f[0] = base.normalMapStrength;
                    tilt.i[0] = base.normalMapFlipY ? 1 : 0;
                    if (tilt.in[1].node >= 0)
                        normal = addGraphNode(std::move(tilt));
                }
                Material variant = base;
                variant.normalMap = TextureRef{};
                variant.normalMap.node = normal;
                variant.normalMap.colorSpace = ColorSpace::Raw;
                variant.normalMapWorld = true;
                variant.normalMapStrength = 1.0f;
                variant.normalMapFlipY = false;
                b.mesh.materialId = uint32_t(out_.scene.materials.size());
                out_.scene.materials.push_back(std::move(variant));
                out_.materialNodes.emplace_back();
            }
            b.mesh.displace = settings.displacement && out_.scene.materials[mat].displacement.connected();
            b.mesh.displacementScale = settings.displacementScale;
            b.mesh.autoBump = b.mesh.displace && settings.autoBump && out_.scene.materials[mat].bumpMap.connected();
            if (b.mesh.displace && level == 0)
                warn("'" + objectName + "' is displaced without subdivision: only its own vertices move (turn on "
                     "subdivision / smooth mesh preview for detail).");
            out_.triangleCount += uint32_t(b.mesh.indices.size() / 3);
            out_.scene.meshes.push_back(std::move(b.mesh));
            Instance inst{uint32_t(out_.scene.meshes.size() - 1), xf, objectName, assetName};
            inst.userData = userData;
            inst.motionStart = motionStart;
            inst.motionEnd = motionEnd;
            inst.visibleToCamera = settings.camera;
            inst.castsShadows = settings.shadowCaster;
            inst.receivesShadows = settings.shadowReceiver;
            inst.visibleInReflections = settings.reflections && settings.secondary;
            inst.visibleInRefractions = settings.refractions && settings.secondary;
            inst.visibleToGI = settings.gi && settings.secondary;
            inst.visibleToAO = settings.ao;
            inst.matte = settings.matte;
            inst.matteSecondary = settings.matteSecondary;
            inst.matteShowBackground = settings.matteBackground;
            inst.matteAlpha = settings.matteAlpha;
            inst.causticCaster = settings.causticCaster;
            inst.clipReceiver = rclip.bit;
            inst.clipCutBy = rclip.cutBy;
            if (cutterPass_)
            {
                inst.clipCutter = cutterPass_->index + 1;
                inst.clipCaps = cutterPass_->open ? 0u : cutterPass_->caps; // (0: never kept by any ray)
                inst.clipCutBy = cutterPass_->others; // (clipped like a receiver by the other cutters)
            }
            if (own)
            {
                out_.scene.instances.push_back(inst);
                out_.instancePaths.push_back(path);
            }
            // Copies made by a particle instancer: the same geometry, placed once per particle.
            const auto copies = copies_.find(MObjectHandle(path.node()).hashCode());
            if (copies != copies_.end())
            {
                Instance copy = inst;
                copy.clipReceiver = copy.clipCutBy = copy.clipCutter = copy.clipCaps = 0; // (copies aren't cut)
                copy.name = copies->second.name;
                copy.asset = copies->second.name;
                copy.motionStart = copy.motionEnd = Transform{};
                const MMatrix world = path.inclusiveMatrix();
                const auto& perCopy = copies->second.userData;
                for (size_t ci = 0; ci < copies->second.matrices.size(); ++ci)
                {
                    const MMatrix& m = copies->second.matrices[ci];
                    copy.transform = toTransform(world * m);
                    if (ci < perCopy.size() && !perCopy[ci].empty())
                    {
                        copy.userData = inst.userData;
                        copy.userData.insert(copy.userData.end(), perCopy[ci].begin(), perCopy[ci].end());
                    }
                    else
                        copy.userData = inst.userData;
                    out_.scene.instances.push_back(copy);
                    out_.instancePaths.push_back(MDagPath()); // (not an object IPR can simply move)
                }
                out_.instancedCopies += uint32_t(copies->second.matrices.size());
            }
        }
        ++out_.meshCount;
    }

    // Render-time Clip Geo: the cutters, read last (once every receiver has its bit) as cut faces, and their
    // triangle trees for the renderer's "inside a cutter?" test.
    void finishClip()
    {
        const auto& cutters = clipGeometry.renderCutters();
        if (cutters.empty())
            return;
        clipTriangles_.assign(cutters.size(), {});
        bool any = false;
        for (size_t i = 0; i < cutters.size(); ++i)
        {
            const auto& c = cutters[i];
            if (!c.caps)
                continue;
            any = true;
            auto readAs = [&](uint32_t caps, const MObject& sg) {
                uint32_t others = 0;
                for (uint32_t bits = caps; bits; bits &= bits - 1)
                {
                    const auto cut = clipReceiverCutBy_.find(bits & (~bits + 1));
                    if (cut != clipReceiverCutBy_.end())
                        others |= cut->second;
                }
                others &= ~(1u << i);
                CutterPass pass{uint32_t(i), caps, others, sg, c.radius, c.open};
                cutterPass_ = &pass;
                mesh(c.path);
                cutterPass_ = nullptr;
            };
            if (c.cutterMaterial)
                readAs(c.caps, MObject::kNullObj);
            else
                for (uint32_t bits = c.caps; bits; bits &= bits - 1)
                {
                    const uint32_t bit = bits & (~bits + 1);
                    const auto sg = clipReceiverSg_.find(bit);
                    readAs(bit, sg != clipReceiverSg_.end() ? sg->second : MObject::kNullObj);
                }
        }
        if (!any)
            return;
        for (auto& tris : clipTriangles_)
        {
            const size_t start = out_.scene.clipTable.size();
            if (!tris.empty())
                packDistanceTree(tris.begin(), tris.end(), out_.scene.clipTable, start);
            out_.scene.clipTrees.push_back({uint32_t(start), uint32_t(out_.scene.clipTable.size() - start)});
        }
    }

    void light(const MDagPath& path, const std::string& type)
    {
        MFnDependencyNode fn(path.node());
        Light l;
        l.name = fn.name().asChar();
        l.transform = toTransform(path.inclusiveMatrix());
        l.color = plugColor(plugNamed(fn, "color"), {1, 1, 1});
        l.intensity = plugFloat(plugNamed(fn, "intensity"), 1.0f);
        if (type == "pointLight" || type == "spotLight")
        {
            l.type = type == "pointLight" ? LightType::Point : LightType::Spot;
            l.intensity *= kMayaLightScale;
            l.radius = plugFloat(plugNamed(fn, "lightRadius"), 0.0f);
            if (l.type == LightType::Spot)
            {
                const float rad2deg = 57.2957795f;
                l.coneAngle = plugFloat(plugNamed(fn, "coneAngle"), 0.698f) * rad2deg;
                l.penumbraAngle = std::fabs(plugFloat(plugNamed(fn, "penumbraAngle"), 0.0f)) * rad2deg;
            }
        }
        else if (type == "areaLight")
        {
            l.type = LightType::Rect;
            l.intensity *= kMayaLightScale;
            const MPlug normalize = plugNamed(fn, "normalize");
            l.normalize = normalize.isNull() ? true : normalize.asBool();
        }
        else if (type == "directionalLight")
        {
            l.type = LightType::Directional;
            l.angularDiameter = plugFloat(plugNamed(fn, "lightAngle"), 0.0f);
        }
        else if (type == "bvDomeLight" || type == "RedshiftDomeLight")
        {
            // Redshift Dome Light settings. Turned by its transform (rotate Y), like Redshift's.
            if (!plugNamed(fn, "on").asBool())
                return;
            l.type = LightType::Dome;
            l.intensity = plugFloat(plugNamed(fn, "multiplier"), 1.0f);
            l.exposure = plugFloat(plugNamed(fn, "exposure0"), 0.0f);
            l.texture.path = plugNamed(fn, "tex0").asString().asChar();
            setColorSpace(l.texture, plugNamed(fn, "tex0_colorSpace").asString().asChar());
            // Where the image centre (-Z) points after the transform, as an angle around Y.
            const MMatrix m = path.inclusiveMatrix();
            // Redshift's lat-long starts a quarter turn further round than ours (measured: an HDRI of
            // coloured slices rendered in both, cameras looking along +-X and +-Z).
            l.rotation = float(std::atan2(-m[2][0], m[2][2]) * 57.29577951308232) + 90.0f;
            l.visibleToCamera = plugNamed(fn, "background_enable").asBool() &&
                                plugFloat(plugNamed(fn, "cameraRayContributionScale"), 1.0f) > 0.0f;
            // Redshift: a dome without an image shows the camera its colour x multiplier, without the
            // exposure (it lights with the exposure; measured 2026-11-23).
            if (l.texture.path.empty())
                l.cameraScale = std::exp2(-l.exposure);
            // Back Plate: the camera sees the back plate image (tex1) instead of the dome; without an
            // image, black (measured: Redshift renders it black, alpha 0).
            if (plugNamed(fn, "backPlateEnabled").asBool())
            {
                l.visibleToCamera = false;
                std::string plate = plugNamed(fn, "tex1").asString().asChar();
                if (!plate.empty())
                {
                    // Image sequence: the number in the file name is replaced by Image Number + Frame Offset.
                    if (plugNamed(fn, "useFrameExtension1").asBool())
                        plate = withFrameNumber(plate, int(std::lround(plugFloat(plugNamed(fn, "frameExtension1"), 1.0f) +
                                                                       plugFloat(plugNamed(fn, "frameOffset1"), 0.0f))));
                    l.backPlate.path = plate;
                    setColorSpace(l.backPlate, plugNamed(fn, "tex1_colorSpace").asString().asChar());
                    l.backPlateScale = std::exp2(plugFloat(plugNamed(fn, "exposure1"), 0.0f));
                    // Redshift: saturation in percent (100 = as is), hue in degrees.
                    l.backPlateSaturation = plugFloat(plugNamed(fn, "saturation1"), 100.0f) / 100.0f;
                    l.backPlateHue = plugFloat(plugNamed(fn, "hue1"), 0.0f);
                    l.backPlateCameraExposure = plugNamed(fn, "applyExposureCompensation").asBool();
                    if (plugFloat(plugNamed(fn, "tex1_gamma"), 1.0f) != 1.0f)
                        warn("Dome light '" + l.name + "': the back plate's Gamma isn't applied yet.");
                }
            }
            if (plugNamed(fn, "envType").asInt() != 0)
                warn("Dome light '" + l.name + "': only the Spherical (latitude-longitude) texture type is supported so far.");
        }
        else if (type == "bvPhysicalLight" || type == "RedshiftPhysicalLight")
        {
            if (!physicalLight(path, fn, l))
                return;
        }
        else
        {
            warn("UNSUPPORTED: " + l.name + " (" + type + "): BrianVision doesn't support this light yet; it gives no light.");
            return;
        }
        // Redshift's ray contribution scales and shadow switch (our lights carry Redshift's names).
        l.diffuseScale = plugFloat(plugNamed(fn, "diffuseRayContributionScale"), 1.0f);
        l.reflectionScale = plugFloat(plugNamed(fn, "reflectionRayContributionScale"), 1.0f) *
                            plugFloat(plugNamed(fn, "glossyRayContributionScale"), 1.0f);
        l.transmissionScale = plugFloat(plugNamed(fn, "transmissionRayContributionScale"), 1.0f);
        if (type == "bvPhysicalLight" || type == "bvDomeLight" || type == "RedshiftPhysicalLight" ||
            type == "RedshiftDomeLight")
            l.castShadows = plugNamed(fn, "shadow").isNull() || plugNamed(fn, "shadow").asBool();
        {
            // Photon caustics: Redshift's Caustic Photons (physical lights) / rsEmitCausticPhotons (Maya lights).
            // (bvDomeLight: BrianVision's own switch, same names; Redshift's dome has none.)
            const bool physical = type == "bvPhysicalLight" || type == "RedshiftPhysicalLight" || type == "bvDomeLight";
            const MPlug emit = plugNamed(fn, physical ? "emitCausticPhotons" : "rsEmitCausticPhotons");
            if (!emit.isNull() && emit.asBool())
            {
                const MPlug count = plugNamed(fn, physical ? "numCausticPhotons" : "rsCausticPhotons");
                const float mult = plugFloat(plugNamed(fn, physical ? "numCausticPhotonsMultiplier" : "rsNumCausticPhotonsMultiplier"), 1.0f);
                const double photons = (count.isNull() ? 100000.0 : count.asDouble()) * std::max(mult, 0.0f);
                l.causticPhotons = uint32_t(std::clamp(photons, 0.0, 16.0e6));
                l.causticIntensity = plugFloat(plugNamed(fn, physical ? "photonIntensityMultiplierCaustics" : "rsPhotonCausticsMultiplier"), 1.0f);
                const MPlug over = plugNamed(fn, physical ? "causticsOverrideAffectedByRefraction" : "rsCausticsOverrideAffectedByRefraction");
                l.causticShadowOverride = over.isNull() || over.asBool();
            }
        }
        // An image file plugged into an area light's colour (a softbox): read across the light.
        if (l.type == LightType::Rect || l.type == LightType::Disk)
        {
            const MPlug colour = plugNamed(fn, "color");
            const MPlug src = sourceOf(colour);
            if (!src.isNull())
            {
                MFnDependencyNode file(src.node());
                TextureRef ref;
                if (file.typeName() == "file" && fileTexture(file, ref))
                {
                    l.texture = ref;
                    l.color = plugColor(plugNamed(file, "colorGain"), {1, 1, 1});
                }
                else
                    warn("Light '" + l.name + "': only a file texture can be plugged into an area light's colour.");
            }
        }
        out_.scene.lights.push_back(l);
        if (l.type == LightType::Mesh)
        {
            MDagPath lightTransform = path;
            if (lightTransform.node().hasFn(MFn::kShape) || !lightTransform.node().hasFn(MFn::kTransform))
                lightTransform.pop();
            pendingMeshLights_.push_back({out_.scene.lights.size() - 1, MObjectHandle(meshLightObject_), lightTransform});
        }
    }

    // Mesh lights. Redshift's link puts a copy (a Maya instance) of the mesh under the light's
    // transform: that copy is the light, placed by the light; the mesh where it was stays an
    // ordinary object. So: the instance of the plugged-in mesh that sits under the light's
    // transform; if there is none (plugged in by hand), the mesh itself, wherever it is.
    // The light's surface gets a mesh and a material of its own (the renderer makes them the light).
    // Called before the sphere sets are numbered (it can add a mesh).
    void finishMeshLights(bool meshesRead)
    {
        for (const PendingMeshLight& pending : pendingMeshLights_)
        {
            Light& l = out_.scene.lights[pending.light];
            if (!meshesRead)
            {
                out_.needsFullRead = true; // (IPR: a mesh light's surface comes with the meshes)
                continue;
            }
            const MObject wanted = pending.mesh.object();
            std::vector<size_t> under, anywhere;
            for (size_t i = 0; i < out_.instancePaths.size() && i < out_.scene.instances.size(); ++i)
            {
                const MDagPath& p = out_.instancePaths[i];
                if (!p.isValid() || out_.scene.instances[i].geometry >= out_.scene.meshes.size())
                    continue;
                MDagPath parent = p;
                if (p.length() > 1)
                    parent.pop();
                if (!(p.node() == wanted) && !(parent.node() == wanted))
                    continue;
                anywhere.push_back(i);
                if (parent == pending.lightTransform)
                    under.push_back(i);
            }
            const std::vector<size_t>& chosen = under.empty() ? anywhere : under;
            if (chosen.empty())
            {
                warn("Mesh light '" + l.name + "': its mesh isn't in the render (hidden, or not in this render layer): no light.");
                continue;
            }
            bv::Material black;
            black.name = l.name + " (mesh light)";
            out_.scene.materials.push_back(black);
            out_.materialNodes.push_back(MObjectHandle());
            const uint32_t material = uint32_t(out_.scene.materials.size() - 1);
            for (size_t i : chosen)
            {
                bv::Instance& inst = out_.scene.instances[i];
                // Its own copy of the mesh when other objects share it (the copy where the mesh was).
                size_t users = 0;
                for (const bv::Instance& other : out_.scene.instances)
                    users += other.geometry == inst.geometry ? 1 : 0;
                if (users > 1)
                {
                    bv::Mesh copy = out_.scene.meshes[inst.geometry];
                    out_.scene.meshes.push_back(std::move(copy));
                    inst.geometry = uint32_t(out_.scene.meshes.size() - 1);
                }
                out_.scene.meshes[inst.geometry].materialId = material;
                l.meshInstances.push_back(uint32_t(i));
            }
        }
        pendingMeshLights_.clear();
    }
    struct PendingMeshLight
    {
        size_t light;
        MObjectHandle mesh;
        MDagPath lightTransform;
    };
    std::vector<PendingMeshLight> pendingMeshLights_;
    MObject meshLightObject_;

    // bvPhysicalLight / RedshiftPhysicalLight, "Image" units, measured against Redshift 2026
    // renders (a matte plane lit by each light type, 2026-11-23):
    //   point/spot, and area with Normalize on: a surface d cm away, facing it, receives
    //     intensity / d^2 (intensity 100 at 100 cm = 0.01)
    //   area (Normalize off): the light's surface is `intensity` bright (radiance)
    //   directional: everything it reaches receives `intensity`
    bool physicalLight(const MDagPath& path, const MFnDependencyNode& fn, Light& l)
    {
        if (!plugNamed(fn, "on").asBool())
            return false;
        const float intensity = plugFloat(plugNamed(fn, "intensity"), 100.0f);
        l.exposure = plugFloat(plugNamed(fn, "exposure"), 0.0f);
        const int colorMode = plugNamed(fn, "colorMode").asInt(); // Color, Temperature, Temperature And Color
        const Vec3 tint = kelvin(plugFloat(plugNamed(fn, "temperature"), 6500.0f));
        if (colorMode == 1)
            l.color = tint;
        else if (colorMode == 2)
            l.color = {l.color.x * tint.x, l.color.y * tint.y, l.color.z * tint.z};
        if (plugNamed(fn, "unitsType").asInt() != 0)
            warn("Light '" + l.name + "': only Image units are supported so far.");
        // Decay Type: Inverse-square, None, Linear (the last two for point and spot lights; area lights
        // keep real fall-off, warned further down).
        l.decay = std::clamp(plugNamed(fn, "decayType").asInt(), 0, 2);
        l.falloffStart = plugFloat(plugNamed(fn, "falloffStart"), 0.0f);
        l.falloffStop = plugFloat(plugNamed(fn, "falloffStop"), 100.0f);
        if (l.decay != 0 && plugNamed(fn, "lightType").asInt() == 0)
        {
            warn("Light '" + l.name + "': an area light's decay is always inverse-square here (None / Linear are read for point and spot lights).");
            l.decay = 0;
        }

        const MMatrix m = path.inclusiveMatrix();
        const float scale = float(MVector(m[0][0], m[0][1], m[0][2]).length());
        const float softness = plugFloat(plugNamed(fn, "SAMPLINGOVERRIDES_shadowSamplesScale"), 0.0f);
        const float locatorScale = plugFloat(plugNamed(fn, "locatorScale"), 1.0f);
        switch (plugNamed(fn, "lightType").asInt())
        {
        case 0: // area
        {
            l.normalize = plugNamed(fn, "normalize").asBool();
            l.visibleToCamera = plugNamed(fn, "areaVisibleInRender").asBool();
            l.twoSided = plugNamed(fn, "areaBidirectional").asBool();
            l.intensity = intensity;
            const int shape = plugNamed(fn, "areaShape").asInt(); // Rectangle, Disc, Sphere, Cylinder, Mesh
            if (shape == 1)
                l.type = LightType::Disk;
            else if (shape == 2)
            {
                // A glowing ball: the renderer's point light with a radius.
                l.type = LightType::Point;
                l.radius = scale;
                l.intensity = intensity;
            }
            else if (shape == 3)
                l.type = LightType::Cylinder;
            else if (shape == 4)
            {
                // The mesh plugged into Mesh (areaShapeObject) is the light; found once every
                // mesh has been read (finishMeshLights).
                l.type = LightType::Mesh;
                meshLightObject_ = sourceOf(plugNamed(fn, "areaShapeObject")).node();
                if (meshLightObject_.isNull())
                {
                    warn("PROBLEM: Mesh light '" + l.name + "' has no mesh plugged in: it gives no light.");
                    return false;
                }
            }
            else
                l.type = LightType::Rect;
            break;
        }
        case 1: // point
        case 2: // spot
            l.type = plugNamed(fn, "lightType").asInt() == 1 ? LightType::Point : LightType::Spot;
            l.intensity = intensity;
            l.normalize = true;
            l.radius = softness * 5.0f * scale * locatorScale; // Softness 1 = a ball 5 cm across... per unit scale
            l.coneAngle = plugFloat(plugNamed(fn, "spotConeAngle"), 40.0f);
            l.penumbraAngle = plugFloat(plugNamed(fn, "spotConeFalloffAngle"), 5.0f);
            break;
        default: // directional
            l.type = LightType::Directional;
            l.intensity = intensity;
            l.angularDiameter = softness * 10.0f; // Softness 1 = 10 degrees across
            break;
        }
        return true;
    }

    void camera(const MDagPath& path, uint32_t width, uint32_t height)
    {
        MFnCamera cam(path);
        cameraPath_ = path;
        imageAspect_ = height ? double(width) / double(height) : 1.0;
        Camera& c = out_.scene.camera;
        const MPoint eye = cam.eyePoint(MSpace::kWorld);
        const MVector dir = cam.viewDirection(MSpace::kWorld);
        const MVector up = cam.upDirection(MSpace::kWorld);
        const double coi = cam.centerOfInterest();
        c.position = {float(eye.x), float(eye.y), float(eye.z)};
        const MPoint target = eye + dir * (coi > 0 ? coi : 100.0);
        c.target = {float(target.x), float(target.y), float(target.z)};
        c.up = {float(up.x), float(up.y), float(up.z)};
        c.focalLengthMm = float(cam.focalLength());
        c.orthographicWidth = cam.isOrtho() ? float(cam.orthoWidth()) : 0.0f;

        // Film fit: how Maya maps the film back onto the image.
        const float hAp = float(cam.horizontalFilmAperture()) * 25.4f; // inches -> mm
        const float vAp = float(cam.verticalFilmAperture()) * 25.4f;
        const float imageAspect = float(width) / float(height);
        const float filmAspect = hAp / vAp;
        switch (cam.filmFit())
        {
        case MFnCamera::kVerticalFilmFit:
            c.horizontalFilmApertureMm = vAp * imageAspect;
            break;
        case MFnCamera::kFillFilmFit:
            c.horizontalFilmApertureMm = imageAspect >= filmAspect ? hAp : vAp * imageAspect;
            break;
        case MFnCamera::kOverscanFilmFit:
            c.horizontalFilmApertureMm = imageAspect >= filmAspect ? vAp * imageAspect : hAp;
            break;
        default:
            c.horizontalFilmApertureMm = hAp;
            break;
        }
        if (cam.isDepthOfField())
        {
            c.fStop = float(cam.fStop());
            c.focusDistance = float(cam.focusDistance());
        }
        c.exposure = out_.output.cameraExposure;
        c.vignetting = out_.output.vignetting;
        c.bladeCount = out_.output.bladeCount;
        c.bladeAngle = out_.output.bladeAngle;
        // The camera's own lens / exposure settings (bvAddCameraAttributes) win over Render Settings.
        {
            auto has = [&](const char* name) { return !plugNamed(cam, name).isNull(); };
            auto f = [&](const char* name, float fallback) {
                const MPlug p = plugNamed(cam, name);
                return p.isNull() ? fallback : p.asFloat();
            };
            if (has("bvExposureEnable"))
            {
                const float fstop = (has("bvExposureUseLensFstop") && plugNamed(cam, "bvExposureUseLensFstop").asBool())
                                        ? float(cam.fStop())
                                        : f("bvExposureFstop", 8.0f);
                c.exposure = plugNamed(cam, "bvExposureEnable").asBool()
                                 ? bv::exposureFromCamera(f("bvFilmSpeed", 100.0f), f("bvShutterRatio", 100.0f), fstop)
                                 : 1.0f;
            }
            if (has("bvVignetting"))
                c.vignetting = f("bvVignetting", 0.0f);
            if (has("bvBladeCount"))
                c.bladeCount = uint32_t(std::max(0, plugNamed(cam, "bvBladeCount").asInt()));
            if (has("bvBladeAngle"))
                c.bladeAngle = f("bvBladeAngle", 0.0f);
        }
        // Redshift's per-camera switch (camera motion blur off: the camera holds still).
        const MPlug camBlur = plugNamed(cam, "rsCameraMotionBlur");
        const bool cameraMoves = camBlur.isNull() || camBlur.asBool() || !out_.output.motionBlur;
        if (motionVectors && cameraMoves)
        {
            // The camera at the motion keys (position and orientation; lens as now).
            const MTime now = MAnimControl::currentTime();
            const MPlug wm = worldMatrixPlug(path);
            for (int k = 0; k < 2; ++k)
            {
                const MMatrix m = matrixAt(wm, now + MTime(k == 0 ? motionOpen : motionClose, MTime::uiUnit()));
                Camera moved = c;
                const MPoint e = MPoint(0, 0, 0) * m;
                const MVector d = MVector(0, 0, -1) * m, u = MVector(0, 1, 0) * m;
                moved.position = {float(e.x), float(e.y), float(e.z)};
                const double dist = coi > 0 ? coi : 100.0;
                const MPoint t = e + d.normal() * dist;
                moved.target = {float(t.x), float(t.y), float(t.z)};
                moved.up = {float(u.x), float(u.y), float(u.z)};
                (k == 0 ? out_.scene.cameraStart : out_.scene.cameraEnd) = moved;
            }
            out_.scene.cameraMotion = true;
        }
    }

    void settings()
    {
        RenderSettings& s = out_.settings;
        s.subsurfaceInGi = false; // (Maya's default, also for a scene with no bvRenderGlobals node yet)
        // Colour management (Maya's preferences, as Redshift follows them). Read even when the scene
        // has no bvRenderGlobals node yet (it used to fall back to plain sRGB then).
        {
            int cmOn = 0;
            MGlobal::executeCommand("colorManagementPrefs -q -cmEnabled", cmOn);
            MString renderingSpace, view;
            if (cmOn)
            {
                MGlobal::executeCommand("colorManagementPrefs -q -renderingSpaceName", renderingSpace);
                MGlobal::executeCommand("colorManagementPrefs -q -viewTransformName", view);
            }
            out_.scene.renderInAcescg = cmOn && std::string(renderingSpace.asChar()).find("ACEScg") != std::string::npos;
            out_.output.viewTransform = cmOn ? view.asChar() : "sRGB gamma";
            out_.output.viewLut.clear();
            if (cmOn)
            {
                MString lut;
                if (MGlobal::executePythonCommand("__import__('brianvision.ocio', fromlist=['x']).view_lut()", lut) == MS::kSuccess)
                    out_.output.viewLut = lut.asChar();
            }
        }
        MItDependencyNodes it(MFn::kPluginDependNode);
        for (; !it.isDone(); it.next())
        {
            MFnDependencyNode fn(it.thisNode());
            if (fn.typeName() != "bvRenderGlobals")
                continue;
            // Names as Redshift's render options (see RenderGlobalsNode.cpp).
            auto getInt = [&](const char* name, int fallback) {
                const MPlug p = plugNamed(fn, name);
                return p.isNull() ? fallback : p.asInt();
            };
            auto getFloat = [&](const char* name, float fallback) {
                const MPlug p = plugNamed(fn, name);
                return p.isNull() ? fallback : p.asFloat();
            };
            s.samples = uint32_t(std::max(1, getInt("progressiveRenderingNumPasses", 512)));
            // Randomize Pattern (Redshift's, on by default): the frame number picks the noise pattern.
            s.seed = getInt("unifiedRandomizePattern", 1)
                         ? uint32_t(std::llround(MAnimControl::currentTime().as(MTime::uiUnit()) * 1000.0)) * 2654435761u + 1u
                         : 0u;
            {
                TranslatedScene::Output& o = out_.output;
                o.cameraExposure = getInt("tonemapEnable", 0)
                                       ? bv::exposureFromCamera(float(getInt("tonemapFilmSpeed", 100)),
                                                                getFloat("tonemapShutterRatio", 100.0f),
                                                                getFloat("tonemapFstop", 8.0f))
                                       : 1.0f;
                o.vignetting = getFloat("tonemapVignetting", 0.0f);
            o.motionBlur = getInt("motionBlurEnable", 0) != 0;
            o.deformationBlur = getInt("motionBlurDeformationEnable", 1) != 0;
            {
                const double duration = std::max(0.01f, getFloat("motionBlurFrameDuration", 1.0f));
                const double a = getFloat("motionBlurShutterStart", 0.25f), b = getFloat("motionBlurShutterEnd", 0.75f);
                o.shutterOpen = -0.5 * duration + std::min(a, b) * duration;
                o.shutterClose = -0.5 * duration + std::max(a, b) * duration;
                if (o.shutterClose - o.shutterOpen < 1e-4)
                    o.motionBlur = false; // a closed shutter: nothing to blur
            }
                o.bladeCount = uint32_t(std::max(0, getInt("dofBladeCount", 0)));
                o.bladeAngle = getFloat("dofBladeAngle", 0.0f);
            }
            {
                TranslatedScene::Output& o = out_.output;
                o.progressiveSamples = s.samples;
                o.bucketFinal = getInt("finalRenderingMode", 2) == 2;
                o.bucketInteractive = getInt("interactiveRenderingMode", 0) == 2;
                o.minSamples = uint32_t(std::max(1, getInt("unifiedMinSamples", 16)));
                o.maxSamples = uint32_t(std::max(1, getInt("unifiedMaxSamples", 1024)));
                o.adaptiveThreshold = getFloat("unifiedAdaptiveErrorThreshold", 0.01f);
                o.bucketSize = uint32_t(std::max(16, getInt("bucketSize", 128)));
                o.bucketOrder = uint32_t(std::clamp(getInt("bucketOrder", 1), 0, 2));
            }
            s.maxDiffuse = getInt("GIEnabled", 1) ? uint32_t(std::max(0, getInt("numGIBounces", 4))) : 0u;
            s.maxReflection = uint32_t(std::max(0, getInt("reflectionMaxTraceDepth", 4)));
            s.maxRefraction = uint32_t(std::max(0, getInt("refractionMaxTraceDepth", 6)));
            s.maxCombined = uint32_t(std::max(0, getInt("combinedMaxTraceDepth", 6)));
            s.maxTransparency = uint32_t(std::max(0, getInt("transparencyMaxTraceDepth", 16)));
            s.maxTotal = s.maxDiffuse + s.maxCombined + 2; // every limit above can be reached
            s.maxSubsurfaceSteps = uint32_t(std::max(1, getInt("sssMaxSteps", 1024)));
            s.subsurfaceInGi = getInt("sssInBouncedLight", 0) != 0;
            s.subsurfaceFast = getInt("sssFast", 0) != 0;
            s.subsurfaceThinAmount = getFloat("sssThinScatter", 1.0f);
            s.subsurfaceThinDepth = getFloat("sssThinScatterDepth", 1.0f);
            s.clampIndirect = std::max(0.0f, getFloat("glossyRayMaxOverbright", 4.0f));
            s.caustics = getInt("causticsEnable", 0) != 0;
            s.nestedGlass = getInt("nestedGlass", 1) != 0;
            s.photonCaustics = getInt("photonCausticsEnable", 1) != 0;
            s.photonGather = uint32_t(std::max(getInt("photonCausticsMaxNumToGather", 200), 1));
            s.photonRadius = std::max(getFloat("photonCausticsSearchRadius", 0.1f), 1e-4f);
            s.photonFastIrradiance = getInt("photonUsePerPhotonIrradiance", 1) != 0;
            s.photonMaxReflection = uint32_t(std::max(getInt("photonMaxTracingDepthReflection", 10), 0));
            s.photonMaxRefraction = uint32_t(std::max(getInt("photonMaxTracingDepthRefraction", 10), 0));
            s.photonMaxCombined = uint32_t(std::max(getInt("photonMaxTracingDepthCombined", 10), 0));
            s.nestedGlassGap = std::max(getFloat("nestedGlassGap", 0.1f), 0.0f);
            s.textureSampling = uint32_t(std::clamp(getInt("textureSamplingTechnique", 0), 0, 2)); // 0 aniso, 1 trilinear, 2 bilinear
            s.filterType = uint32_t(std::clamp(getInt("unifiedFilterType", 2), 0, 2));
            s.filterSize = std::max(0.5f, getFloat("unifiedFilterSize", 2.5f));

            TranslatedScene::Output& o = out_.output;
            o.aovMode = getInt("aovGlobalEnableMode", 1);
            o.aovAutoSkip = getInt("aovAutoSkip", 1) != 0;
            o.writeGuides = getInt("writeDenoiseGuides", 0) != 0;
            o.aovMask = 0;
            for (const bv::AovInfo& a : bv::aovList())
                if (getInt((std::string("aov_") + a.key).c_str(), 0))
                    o.aovMask |= 1u << a.id;
            o.cryptoMask = 0;
            for (const bv::CryptoInfo& c : bv::cryptoList())
                if (getInt((std::string("aov_") + c.key).c_str(), 0))
                    o.cryptoMask |= 1u << c.id;
            auto getColor = [&](const char* name, Vec3 fallback) { return plugColor(plugNamed(fn, name), fallback); };
            s.aoBright = getColor("aoBright", {1, 1, 1});
            s.aoDark = getColor("aoDark", {0, 0, 0});
            s.aoSpread = getFloat("aoSpread", 0.8f);
            s.aoFalloff = getFloat("aoFallOff", 1.0f);
            s.aoMaxDistance = getFloat("aoMaxDistance", 0.0f);
            s.motionRaw = getInt("motionOutputRawVectors", 0) != 0;
            s.motionMax = float(std::max(1, getInt("motionMaxMotionInPixels", 8)));
            o.denoise = getInt("denoisingEnabled", 0) != 0;
            {
                using DE = bv::RenderSettings::DenoiseEngine;
                const int e = getInt("denoiseEngine", 4);
                s.denoiseEngine = e == 4 ? DE::Oidn : e == 10 ? DE::AiScunetReal : e == 11 ? DE::AiScunetRealGan
                                        : e == 12 ? DE::AiNafnet : e == 13 ? DE::NonLocalMeans : DE::Optix;
                s.nlmLumaStrength = getFloat("denoiseNlmLuma", 15.0f);
                s.nlmChromaStrength = getFloat("denoiseNlmChroma", 25.0f);
                s.nlmSearchRadius = getInt("denoiseNlmRadius", 5);
            }
            s.oidnQuality = std::clamp(getInt("denoiseOIDNQuality", 2), 0, 2);
            o.multilayer = getInt("exrForceMultilayer", 0) != 0;
            o.halfFloat = getInt("exrBits", 16) == 16;
            o.zip = getInt("exrCompression", 0) == 0;
            o.previewSeconds = getFloat("previewUpdateSeconds", 0.5f);
            // Post FX: every light pass (to dial each in the Render View) plus what its fakes need.
            {
                const MPlug pf = plugNamed(fn, "postFx");
                o.postFx = pf.isNull() ? std::string() : pf.asString().asChar();
                // Never set up (the panel not touched in this scene): on in the Render View with
                // every light pass, so passes can be soloed; batch / farm renders leave it off.
                if (renderView_ && o.postFx.find_first_not_of(" \t\r\n") == std::string::npos)
                    o.postFx = "post 1\nrender all 1\n";
                o.postFxInFile = getInt("postFxInFile", 1) != 0;
                o.depthMode = std::clamp(getInt("depthMode", 0), 0, 2);
                o.depthCameraRange = getInt("depthUseCameraNearFar", 1) != 0;
                o.depthMin = getFloat("depthMinDepth", 0.0f);
                o.depthMax = getFloat("depthMaxDepth", 10000.0f);
                o.depthEnvBlack = getInt("depthSetEnvironmentRaysToBlack", 0) != 0;
                o.aovClamp = getInt("aovMaxOverbrightEnable", 0) ? std::max(getFloat("aovMaxOverbright", 4.0f), 1e-6f) : 0.0f;
                o.postMask = 0;
                const bv::PostFxSettings post = bv::parsePostFx(o.postFx);
                if (post.enabled)
                {
                    // Every light pass (to dial any of them live), or just the adjusted ones (faster).
                    if (post.renderAllPasses)
                        for (const bv::AovInfo& a : bv::aovList())
                            if (bv::isLightPass(a.key))
                                o.postMask |= 1u << a.id;
                    for (const std::string& key : bv::postFxNeededPasses(post))
                        if (const bv::AovInfo* a = bv::findAov(key))
                            o.postMask |= 1u << a->id;
                }
            }
            // The Render View's eye buttons: passes rendered only to be looked at (not saved with the scene,
            // not in batch renders): the keys in the optionVar bvViewAovs.
            uint32_t viewCrypto = 0;
            if (renderView_)
            {
                bool exists = false;
                const MString list = MGlobal::optionVarStringValue("bvViewAovs", &exists);
                MStringArray keys;
                if (exists)
                    list.split(' ', keys);
                for (unsigned i = 0; i < keys.length(); ++i)
                {
                    if (const bv::AovInfo* a = bv::findAov(keys[i].asChar()))
                        o.postMask |= 1u << a->id;
                    for (const bv::CryptoInfo& c : bv::cryptoList())
                        if (keys[i] == c.key)
                            viewCrypto |= 1u << c.id;
                }
            }
            // AOVs while looking (Render View); batch renders also take "Batch Only".
            s.aovMask = (o.aovMode == 1 ? o.aovMask : 0u) | o.postMask;
            s.cryptoMask = (o.aovMode == 1 ? o.cryptoMask : 0u) | viewCrypto;
            break;
        }
    }

public:
    // Attribute names shader nodes in the scene read (vertex colour sets, user data): only those
    // are exported with the meshes and objects.
    void collectAttributeNames()
    {
        attributeNames_.clear();
        particleInfo_ = false;
        MItDependencyNodes it;
        for (; !it.isDone(); it.next())
        {
            MFnDependencyNode fn(it.thisNode());
            const std::string kind = stripPrefix(fn.typeName().asChar());
            const std::string type = fn.typeName().asChar();
            if (type.rfind("bv", 0) != 0 && type.rfind("Redshift", 0) != 0)
                continue;
            if (type == "bvParticleInfo")
                particleInfo_ = true;
            if (kind == "VertexColor")
            {
                const std::string set = plugNamed(fn, "vertexSet").asString().asChar();
                attributeNames_.insert(set.empty() ? kCurrentColorSet : set);
            }
            else if (kind.rfind("UserData", 0) == 0)
            {
                const std::string a = plugNamed(fn, "attributeName").asString().asChar();
                if (!a.empty())
                    attributeNames_.insert(a);
            }
        }
    }

    bool motionVectors = false; // export motion (Motion Vectors AOV and / or motion blur)
    bool sampleDeformation = false; // deforming meshes' points at the motion keys too
    // The motion keys in frames from now: half a frame either side for the Motion Vectors AOV
    // alone; the shutter's open and close with motion blur.
    double motionOpen = -0.5, motionClose = 0.5;

private:
    TranslatedScene& out_;
    bool askedRec709_ = false, hasRec709_ = false;
    float rec709_[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    std::map<std::string, std::vector<double>> inputSpaces_; // colour space name -> brianvision.ocio.input_transform
public:
    bool renderView_ = false; // reading for the Render View (not a batch / farm render)
private:
    std::unordered_map<unsigned long, uint32_t> materialIndex_;
    int defaultMaterial_ = -1;
    std::map<std::string, int> graphIndex_; // Maya node (and output) -> shader node
    std::map<std::string, int> mnodeIndex_; // bvMNode node -> Scene::mnodes (-1: no usable file)
    int graphDepth_ = 0;
    std::set<std::string> attributeNames_;
    std::unordered_map<unsigned long, uint32_t> displacedIndex_; // (shader, displacement) -> material
    std::unordered_map<unsigned long, std::vector<MObject>> setsByMember_;
    std::unordered_map<unsigned long, std::vector<MObject>> rsSetsByMember_; // Redshift object property sets

public:
    float pixelsPerCmAt1cm_ = 0.0f; // image pixels per cm of something 1 cm from the camera (adaptive subdivision)
    bool integerAovs_ = false;       // a Store Integer To AOV was read (its passes are averaged over the pixel: a warning)
    double lastEdgePixels_ = -1.0;  // the last adaptive object's cage edge size on screen (for the info line)

private:

    // The matrix of a world-matrix plug at another time.
    static MMatrix matrixAt(const MPlug& worldMatrix, const MTime& t)
    {
        MDGContext ctx(t);
        MDGContextGuard guard(ctx);
        MObject o;
        worldMatrix.getValue(o);
        return MFnMatrixData(o).matrix();
    }

    static MPlug worldMatrixPlug(const MDagPath& path)
    {
        MFnDagNode dag(path.transform());
        return dag.findPlug("worldMatrix", true).elementByLogicalIndex(path.instanceNumber());
    }
};

} // namespace

void applyRenderMode(TranslatedScene& scene, bool bucket)
{
    const TranslatedScene::Output& o = scene.output;
    bv::RenderSettings& s = scene.settings;
    s.bucket = bucket;
    s.adaptive = bucket;
    s.samples = bucket ? std::max(o.maxSamples, o.minSamples) : o.progressiveSamples;
    s.minSamples = o.minSamples;
    s.adaptiveThreshold = o.adaptiveThreshold;
    s.bucketSize = o.bucketSize;
    s.bucketOrder = bv::RenderSettings::BucketOrder(o.bucketOrder);
}

uint64_t meshShapeHash(const MObject& mesh)
{
    MStatus status;
    MFnMesh fn(mesh, &status);
    if (!status)
        return 0;
    const float* points = fn.getRawPoints(&status);
    const unsigned count = unsigned(fn.numVertices());
    if (!status || !points)
        return 0;
    uint64_t h = 1469598103934665603ull ^ (uint64_t(count) << 32) ^ uint64_t(fn.numPolygons());
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(points);
    const size_t size = size_t(count) * 3 * sizeof(float);
    // FNV-1a, eight bytes at a time (a few milliseconds per million points)
    size_t i = 0;
    for (; i + 8 <= size; i += 8)
    {
        uint64_t v;
        std::memcpy(&v, bytes + i, 8);
        h = (h ^ v) * 1099511628211ull;
    }
    for (; i < size; ++i)
        h = (h ^ bytes[i]) * 1099511628211ull;
    return h ? h : 1;
}

bool instanceTransforms(const std::vector<MDagPath>& paths, std::vector<bv::Transform>& transforms)
{
    transforms.clear();
    for (const MDagPath& path : paths)
    {
        if (!path.isValid())
            return false;
        transforms.push_back(toTransform(path.inclusiveMatrix()));
    }
    return true;
}

bv::Material translateMaterial(const MObject& shader, TranslatedScene& into)
{
    Translator t(into);
    MFnDependencyNode fn(shader);
    const std::string type = fn.typeName().asChar();
    if (type == "bvFur") // fur's own shading (its material's source node is the fur node)
        return bv::furMaterial(bvmaya::furSettings(fn).params, into.scene.shaderNodes, fn.name().asChar());
    MStatus s;
    MPlug out;
    for (const char* name : {"outColor", "outValue", "out", "outAlpha", "outDistance"})
    {
        out = fn.findPlug(name, true, &s);
        if (s)
            break;
    }
    const bool texture = s && type != "bvStandardMaterial" && type.rfind("RedshiftStandard", 0) != 0 &&
                         MFnDependencyNode::classification(fn.typeName()).indexW("shader/surface") < 0;
    if (texture)
    {
        // A texture or utility node (its swatch): its colours glow on the ball as they are, like a texture
        // plugged straight into a shading group. (It used to read what feeds the output, i.e. nothing: grey.)
        bv::Material m;
        m.name = fn.name().asChar();
        m.baseWeight = 0.0f;
        m.specularWeight = 0.0f;
        m.emissionWeight = 1.0f;
        m.emissionColor = {1, 1, 1};
        if (!t.outputTexture(out, m.emissionColorTexture))
        {
            m.baseWeight = 1.0f;
            m.baseColor = {0.5f, 0.5f, 0.5f};
            m.specularWeight = 0.3f;
            m.emissionWeight = 0.0f;
        }
        return m;
    }
    return t.material(shader);
}

bool translateMayaScene(const MDagPath& cameraPath, uint32_t width, uint32_t height, TranslatedScene& out,
                        bool includeMeshes, bool renderView)
{
    out = TranslatedScene{};
    Translator t(out);
    t.renderView_ = renderView;
    t.settings();
    t.collectAttributeNames();
    t.collectObjectSets();
    if (includeMeshes)
    {
        t.clipGeometry.read();
        out.clipGeometry = t.clipGeometry.active();
    }
    {
        // Motion: the Motion Vectors AOV (keys half a frame either side) and / or motion blur
        // (keys at the shutter's open and close).
        const bv::AovInfo* mvAov = bv::findAov("motion_vectors");
        const bool vectors = mvAov && out.output.aovMode >= 1 && (out.output.aovMask & (1u << mvAov->id)) != 0;
        const bool blur = out.output.motionBlur;
        t.motionVectors = includeMeshes && (vectors || blur);
        t.sampleDeformation = vectors || (blur && out.output.deformationBlur);
        t.motionOpen = blur ? out.output.shutterOpen : -0.5;
        t.motionClose = blur ? out.output.shutterClose : 0.5;
        out.scene.motionBlur = includeMeshes && blur;
        out.scene.deformationBlur = out.output.deformationBlur;
        out.scene.motionKeySpan = float(t.motionClose - t.motionOpen);
    }
    t.camera(cameraPath, width, height); // first: adaptive subdivision needs it
    {
        // The Depth AOV's range from the camera's clip planes; and the Post FX Depth layer follows the Depth
        // AOV settings (mode Z: the layer keeps its automatic range).
        TranslatedScene::Output& o = out.output;
        if (o.depthCameraRange)
        {
            MStatus cs;
            MFnCamera cam(cameraPath, &cs);
            if (cs)
            {
                o.depthMin = float(cam.nearClippingPlane());
                o.depthMax = float(cam.farClippingPlane());
            }
        }
        bv::PostFxSettings post = bv::parsePostFx(o.postFx);
        bool changed = false;
        if (post.enabled)
            for (bv::PostPass& p : post.passes)
                if (p.key == "depth")
                {
                    p.depthNear = o.depthMode ? o.depthMin : 0.0f;
                    p.depthFar = o.depthMode ? o.depthMax : 0.0f;
                    p.invert = o.depthMode == 2;
                    p.envBlack = o.depthEnvBlack;
                    changed = true;
                }
        if (changed)
            o.postFx = bv::postFxText(post);
    }
    {
        // Post FX lens blur focusing on an object: its distance along the view, this frame.
        bv::PostFxSettings post = bv::parsePostFx(out.output.postFx);
        if (post.enabled && post.dof.on && !post.dof.focusObject.empty())
        {
            MSelectionList sel;
            MDagPath obj;
            if (sel.add(post.dof.focusObject.c_str()) && sel.getDagPath(0, obj))
            {
                const MMatrix m = obj.inclusiveMatrix();
                const bv::Camera& c = out.scene.camera;
                const double fx = c.target.x - c.position.x, fy = c.target.y - c.position.y, fz = c.target.z - c.position.z;
                const double len = std::max(1e-6, std::sqrt(fx * fx + fy * fy + fz * fz));
                const double d = ((m(3, 0) - c.position.x) * fx + (m(3, 1) - c.position.y) * fy + (m(3, 2) - c.position.z) * fz) / len;
                post.dof.focus = float(std::max(0.1, d));
                out.output.postFx = bv::postFxText(post);
            }
            else
                out.warnings.push_back("Post FX lens blur: no object called '" + post.dof.focusObject + "' to focus on.");
        }
    }
    {
        const bv::Camera& c = out.scene.camera;
        const float tanHalf = (c.horizontalFilmApertureMm * 0.5f) / std::max(c.focalLengthMm, 1e-3f);
        t.pixelsPerCmAt1cm_ = float(width) / (2.0f * tanHalf);
    }
    // (Motion is only evaluated when the Motion Vectors AOV or motion blur asks: set above.)
    out.settings.width = width;
    out.settings.height = height;

    // Render layers: only what the current layer holds renders (as Redshift / Maya's renderers).
    MFnRenderLayer layer(MFnRenderLayer::currentLayer());
    const bool defaultLayer = MFnRenderLayer::currentLayer() == MFnRenderLayer::defaultRenderLayer();
    auto inLayer = [&](const MDagPath& p) { return defaultLayer || layer.inCurrentRenderLayer(p); };

    if (includeMeshes)
        ++g_keptStamp;
    // Particle instancers first: which meshes they copy, and where to.
    if (includeMeshes)
        for (MItDag inst(MItDag::kDepthFirst, MFn::kInstancer); !inst.isDone(); inst.next())
        {
            MDagPath path;
            if (inst.getPath(path) && path.isVisible() && inLayer(path))
                t.instancer(path);
        }
    // Point clouds in a particle-instancing set (Alembic points) that copy objects: likewise first.
    if (includeMeshes)
        for (MItDag pts(MItDag::kDepthFirst); !pts.isDone(); pts.next())
        {
            MDagPath path;
            if (!pts.getPath(path) || path.node().hasFn(MFn::kTransform) || !path.isVisible() || !inLayer(path))
                continue;
            MFnDagNode node(path);
            if (!node.isIntermediateObject() && (path.node().hasFn(MFn::kParticle) ||
                node.typeName() == "nParticle" || node.typeName() == "abcPointsShape"))
                t.pointInstances(path);
        }

    MItDag it(MItDag::kDepthFirst);
    for (; !it.isDone(); it.next())
    {
        MDagPath path;
        if (!it.getPath(path))
            continue;
        // Shapes only: a path to a transform also answers "yes" to hasFn(kMesh/kLight) for the
        // shape below it, which would bring every object in twice.
        if (path.node().hasFn(MFn::kTransform) && !path.node().hasFn(MFn::kInstancer))
            continue;
        MFnDagNode dag(path);
        if (dag.isIntermediateObject())
            continue;
        // (A hidden mesh still renders as the copies a particle instancer makes of it.)
        const bool source = includeMeshes && path.hasFn(MFn::kMesh) && t.isInstancerSource(path.node());
        // (A mesh with several places in the scene, Maya instances, is judged place by place
        // below: the first may be hidden while another, e.g. the copy under a mesh light, shows.)
        if (!path.isVisible() && !source && !path.hasFn(MFn::kMesh))
            continue;
        const std::string type = dag.typeName().asChar();
        if (path.hasFn(MFn::kMesh))
        {
            if (!includeMeshes)
                continue;
            // Instanced meshes: visit every instance path.
            MDagPathArray all;
            MDagPath::getAllPathsTo(path.node(), all);
            if (all.length() > 1 && !(all[0] == path))
                continue; // handled when the first path was visited
            if (all.length() == 1 && !path.isVisible() && !source)
                continue;
            if (source && !(path.isVisible() && inLayer(path)) && all.length() == 1)
            {
                t.mesh(path, false);
                continue;
            }
            for (unsigned i = 0; i < all.length(); ++i)
                if (all[i].isVisible() && inLayer(all[i]) && !(all.length() > 1 && Translator::isGeoFurMeshInstance(all[i])))
                {
                    const auto m0 = std::chrono::steady_clock::now();
                    t.mesh(all[i]);
                    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - m0).count();
                    if (took > 1.0)
                        MGlobal::displayInfo(MString("BrianVision: '") + all[i].partialPathName() + "' took " + took + " s to read");
                }
        }
        else if (type == "pointLight" || type == "spotLight" || type == "areaLight" || type == "directionalLight" ||
                 type == "bvDomeLight" || type == "bvPhysicalLight" || type == "RedshiftDomeLight" ||
                 type == "RedshiftPhysicalLight")
        {
            if (inLayer(path))
                t.light(path, type);
        }
        else if (path.hasFn(MFn::kLight) && inLayer(path))
            t.light(path, type);
        else if (includeMeshes && (path.node().hasFn(MFn::kParticle) || type == "nParticle") && inLayer(path))
            t.particles(path);
        else if (includeMeshes && path.node().hasFn(MFn::kNurbsCurve) && inLayer(path))
            t.curve(path);
        else if (includeMeshes && type == "hairSystem" && inLayer(path))
            t.hairSystem(path);
        else if (includeMeshes && (type == "xgmSplineDescription" || type == "xgmDescription") && inLayer(path))
            t.xgen(path, type == "xgmSplineDescription");
        else if (includeMeshes && (type == "RedshiftVolumeShape" || type == "bvVolumeShape") && inLayer(path))
            t.volumeShape(path);
        else if (includeMeshes && type == "fluidShape" && inLayer(path))
            t.volumeShape(path, true);
        else if (includeMeshes && type == "bvFur" && inLayer(path))
            t.fur(path);
        else if (includeMeshes && type == "RedshiftGeoFur" && inLayer(path))
            t.geoFur(path);
        else if (includeMeshes && type == "abcPointsShape" && inLayer(path))
            t.pointSpheres(path); // (only in a bvObjectSettings set with Particle Instancing on)
    }
    if (includeMeshes)
        t.finishClip();
    t.finishMeshLights(includeMeshes);
    t.finishSpheres();
    t.finishCurves();
    t.finishCustomAovs();
    bvmaya::xgenFinishRead();
    if (includeMeshes)
    {
        // OpenVDB grids no volume used in the last two reads: let go.
        for (auto it = g_keptGrids.begin(); it != g_keptGrids.end();)
            it = it->second.stamp + 1 < g_gridStamp ? g_keptGrids.erase(it) : std::next(it);
        ++g_gridStamp;
    }
    if (includeMeshes)
    {
        // Meshes kept from before that this read didn't use (deleted, hidden, changed): let go.
        for (auto it = g_keptMeshes.begin(); it != g_keptMeshes.end();)
            it = it->second.stamp != g_keptStamp ? g_keptMeshes.erase(it) : std::next(it);
        if (out.meshesReused)
            MGlobal::displayInfo(MString("BrianVision: ") + out.meshesReused + " of " + out.meshCount +
                                 " meshes unchanged since the last read (not read again)");
        if (out.meshesSameLayout)
            MGlobal::displayInfo(MString("BrianVision: ") + out.meshesSameLayout +
                                 " meshes only changed shape (their triangles and uvs kept)");
        if (std::getenv("BV_TIMING"))
        {
            std::printf("BV_TIMING Maya meshes: smoothing by Maya %.2f s, reading arrays %.2f s, welding %.2f s\n",
                        g_meshSeconds[0], g_meshSeconds[1], g_meshSeconds[2]);
            std::fflush(stdout);
        }
        g_meshSeconds[0] = g_meshSeconds[1] = g_meshSeconds[2] = 0.0;
    }

    t.camera(cameraPath, width, height);
    if (!includeMeshes)
        return true;
    if (out.scene.lights.empty())
    {
        // Only a problem when something in view needs light (a layer of glowing Surface Shaders, e.g. a UV or AO
        // pass, renders the same without any).
        bool needsLight = false;
        for (const Instance& inst : out.scene.instances)
        {
            if (inst.geometry >= out.scene.meshes.size() || out.scene.meshes[inst.geometry].materialId >= out.scene.materials.size())
                continue;
            const Material& mat = out.scene.materials[out.scene.meshes[inst.geometry].materialId];
            if (mat.baseWeight > 0.0f || mat.specularWeight > 0.0f || mat.transmissionWeight > 0.0f ||
                mat.coatWeight > 0.0f || mat.sheenWeight > 0.0f || mat.subsurfaceWeight > 0.0f || mat.hair ||
                mat.blendBase >= 0)
            {
                needsLight = true;
                break;
            }
        }
        if (needsLight || !out.scene.sphereSets.empty() || !out.scene.curveSets.empty() || !out.scene.volumes.empty())
            out.warnings.push_back("PROBLEM: No lights in the scene: the render will be black. Add a light (BrianVision > Create Light).");
    }
    {
        // Light passes this scene can't have (they'd be black and cost render time): Post FX's own are
        // always skipped; ticked AOVs too with Skip AOVs the Scene Can't Have (else they are rendered
        // and written black).
        bool sss = false, refr = false, emit = false, background = false;
        for (const bv::Material& m : out.scene.materials)
        {
            sss = sss || m.subsurfaceWeight > 0.0f;
            refr = refr || m.transmissionWeight > 0.0f;
            emit = emit || m.emissionWeight > 0.0f;
        }
        emit = emit || !out.scene.volumes.empty(); // (glowing volumes)
        for (const bv::Light& l : out.scene.lights)
        {
            emit = emit || (l.visibleToCamera && l.type != bv::LightType::Dome);
            background = background || l.type == bv::LightType::Dome;
        }
        uint32_t unused = 0;
        auto drop = [&](const char* key, bool has) {
            if (const bv::AovInfo* a = bv::findAov(key))
                if (!has)
                    unused |= 1u << a->id;
        };
        drop("sss", sss);
        drop("sss_scatter", sss);
        drop("refractions", refr);
        drop("emission", emit);
        drop("background", background);
        drop("volume", !out.scene.volumes.empty());
        drop("gi", out.settings.maxDiffuse > 0);
        out.output.emptyAovs = unused;
        if (out.output.aovAutoSkip)
        {
            std::string skipped;
            for (const bv::AovInfo& a : bv::aovList())
                if (unused & out.output.aovMask & (1u << a.id))
                    skipped += (skipped.empty() ? "" : ", ") + std::string(a.label);
            if (!skipped.empty() && out.output.aovMode >= 1)
                MGlobal::displayInfo(MString("BrianVision: AOVs skipped, nothing in the scene makes them: ") + skipped.c_str() +
                                     " (Render Settings > AOV > Skip AOVs the Scene Can't Have)");
            out.output.aovMask &= ~unused;
        }
        unused &= ~out.output.aovMask;
        out.output.postMask &= ~unused;
        out.settings.aovMask &= ~unused;
    }
    if (out.particleCount || out.instancedCopies)
        MGlobal::displayInfo(MString("BrianVision: ") + out.particleCount + " particles, " + out.instancedCopies +
                             " instancer copies");
    if (out.curveCount)
        MGlobal::displayInfo(MString("BrianVision: ") + out.curveCount + " hair strands in " +
                             unsigned(out.scene.curveSets.size()) + " hair object(s)");
    return !out.scene.instances.empty() || !out.scene.volumes.empty();
}
