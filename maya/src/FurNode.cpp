// bvFur (see FurNode.h).
#include "FurNode.h"

#include "AttrTable.h"

#include <maya/MAnimControl.h>
#include <maya/MDataBlock.h>
#include <maya/MDataHandle.h>
#include <maya/MDGContext.h>
#include <maya/MDGContextGuard.h>
#include <maya/MFileObject.h>
#include <maya/MFloatArray.h>
#include <maya/MFloatPointArray.h>
#include <maya/MFloatVectorArray.h>
#include <maya/MFnDependencyNode.h>
#include <maya/MFnMesh.h>
#include <maya/MFnMeshData.h>
#include <maya/MFnNumericAttribute.h>
#include <maya/MFnTypedAttribute.h>
#include <maya/MHWGeometry.h>
#include <maya/MHWGeometryUtilities.h>
#include <maya/MIntArray.h>
#include <maya/MMeshSmoothOptions.h>
#include <maya/MObjectHandle.h>
#include <maya/MPlug.h>
#include <maya/MPointArray.h>
#include <maya/MTime.h>
#include <maya/MUIDrawManager.h>
#include <maya/MUserData.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

const MTypeId FurNode::id(0x00143502);
const MString FurNode::typeName("bvFur");
const MString FurNode::drawDbClassification("drawdb/geometry/bvFur");
const MString FurNode::classification("drawdb/geometry/bvFur");
const MString FurDrawOverride::registrantId("BrianVisionFur");
MObject FurNode::aInMesh, FurNode::aStamp;

namespace
{
using K = AttrKind;

// Names are the .fur.json keys (docs/fur/GROOM_SPEC.md), so presets map one to one.
const AttrDef kFurAttrs[] = {
    // Maps
    {"groomMap", "Groom Map", K::Filename},
    {"styleMap", "Style Map", K::Filename},
    {"colorMap", "Color Map", K::Filename},
    {"tipColorMap", "Tip Color Map", K::Filename},
    {"uvSet", "UV Set", K::String},
    {"presetFile", "Preset (.fur.json)", K::Filename},
    // Generation
    {"density", "Density", K::Float, 100, 0, 0, 0, 1000},
    {"maxHairCount", "Max Hair Count", K::Int, 2000000, 0, 0, 0, 5000000},
    {"seed", "Seed", K::Int, 1, 0, 0, 0, 100},
    {"length", "Length", K::Float, 1, 0, 0, 0, 10},
    {"lengthVariance", "Length Variance", K::Float, 0.2f, 0, 0, 0, 1},
    {"thicknessRoot", "Thickness Root", K::Float, 0.006f, 0, 0, 0, 0.05f},
    {"thicknessTip", "Thickness Tip", K::Float, 0.002f, 0, 0, 0, 0.05f},
    {"segments", "Segments", K::Int, 8, 0, 0, 1, 32},
    {"autoLod", "Auto LOD", K::Bool, 0},
    {"lodPixelsPerSegment", "LOD Pixels per Segment", K::Float, 4, 0, 0, 1, 20},
    // Direction
    {"defaultDirection", "Default Direction", K::Float, 90, 0, 0, 0, 360},
    {"gravityWhenNoDirection", "Gravity When No Direction", K::Bool, 0},
    {"maxLean", "Max Lean", K::Float, 90, 0, 0, 0, 90},
    {"directionNoise", "Direction Noise", K::Float, 0, 0, 0, 0, 90},
    {"directionNoiseScale", "Direction Noise Scale", K::Float, 1, 0, 0, 0.1f, 10},
    {"gravity", "Gravity", K::Float, 0, 0, 0, 0, 2},
    // Curl
    {"curlRadius", "Curl Radius", K::Float, 0, 0, 0, 0, 1},
    {"curlFrequency", "Curl Frequency", K::Float, 2, 0, 0, 0, 10},
    {"curlRandomness", "Curl Randomness", K::Float, 0.3f, 0, 0, 0, 1},
    {"curlStart", "Curl Start", K::Float, 0, 0, 0, 0, 1},
    // Clump
    {"clumpCount", "Clump Count", K::Int, 0, 0, 0, 0, 10000},
    {"clumpAmount", "Clump Amount", K::Float, 0, 0, 0, 0, 1},
    {"clumpShape", "Clump Shape", K::Float, 1, 0, 0, 0, 5},
    // Frizz
    {"frizzRoot", "Frizz Root", K::Float, 0, 0, 0, 0, 0.5f},
    {"frizzTip", "Frizz Tip", K::Float, 0, 0, 0, 0, 0.5f},
    {"frizzFrequency", "Frizz Frequency", K::Float, 4, 0, 0, 0, 20},
    // Colour
    {"colorMode", "Color Mode", K::Enum, 0, 0, 0, 0, 0, "Color:Melanin"},
    {"defaultColor", "Default Color", K::Color, 0.35f, 0.22f, 0.12f},
    {"tipTint", "Tip Tint", K::Color, 1, 1, 1},
    {"rootTipBlend", "Root / Tip Blend", K::Float, 0.5f, 0, 0, 0, 1},
    {"hueVariation", "Hue Variation", K::Float, 0, 0, 0, 0, 30},
    {"valueVariation", "Value Variation", K::Float, 0, 0, 0, 0, 1},
    // Shading
    {"melanin", "Melanin", K::Float, 0.3f, 0, 0, 0, 1},
    {"pheomelanin", "Pheomelanin", K::Float, 0.2f, 0, 0, 0, 1},
    {"dyeColor", "Dye Color", K::Color, 1, 1, 1},
    {"specularStrength", "Specular Strength", K::Float, 1, 0, 0, 0, 2},
    {"specularTint", "Specular Tint", K::Color, 1, 1, 1},
    {"longitudinalRoughness", "Longitudinal Roughness", K::Float, 0.25f, 0, 0, 0, 1},
    {"azimuthalRoughness", "Azimuthal Roughness", K::Float, 0.4f, 0, 0, 0, 1},
    {"cuticleTilt", "Cuticle Tilt", K::Float, 3, 0, 0, -10, 10},
    {"ior", "IOR", K::Float, 1.55f, 0, 0, 1, 2},
    {"transmission", "Transmission", K::Float, 1, 0, 0, 0, 1},
    {"hairShader", "Hair Shader (override)", K::Message},
    // Viewport / performance
    {"displayPercent", "Display %", K::Float, 10, 0, 0, 0, 100},
    {"guidesOnly", "Guides Only", K::Bool, 0},
    {"memoryBudgetMb", "Memory Budget (MB)", K::Float, 4096, 0, 0, 0, 16384},
    {"ribbons", "Ribbons (not built)", K::Bool, 0},
    // Surface
    {"useRestFrame", "Use Rest Frame", K::Bool, 1},
    {"restFrame", "Rest Frame", K::Float, 1, 0, 0, 0, 100},
    {"smoothLevels", "Smooth Surface Levels", K::Int, 0, 0, 0, 0, 3},
};

std::string resolveMap(std::string file)
{
    if (file.empty())
        return file;
    // A UDIM set (<UDIM> / <udim>): resolve the folder through tile 1001, then put the token back.
    for (const char* token : {"<UDIM>", "<udim>"})
    {
        const size_t at = file.find(token);
        if (at == std::string::npos)
            continue;
        std::string tile = file;
        tile.replace(at, 6, "1001");
        MFileObject fo;
        fo.setRawFullName(tile.c_str());
        fo.setResolveMethod(MFileObject::kInputFile);
        if (fo.exists())
        {
            std::string resolved = fo.resolvedFullName().asChar();
            const std::string name = std::filesystem::path(file).filename().string();
            const size_t slash = resolved.find_last_of("/\\");
            resolved = (slash == std::string::npos ? std::string() : resolved.substr(0, slash + 1)) + name;
            return resolved;
        }
        return file;
    }
    MFileObject fo;
    fo.setRawFullName(file.c_str());
    fo.setResolveMethod(MFileObject::kInputFile);
    if (fo.exists())
        file = fo.resolvedFullName().asChar();
    return file;
}

float plugFloat(const MFnDependencyNode& fn, const char* name, float fallback)
{
    const MPlug p = fn.findPlug(name, true);
    return p.isNull() ? fallback : p.asFloat();
}
int plugInt(const MFnDependencyNode& fn, const char* name, int fallback)
{
    const MPlug p = fn.findPlug(name, true);
    return p.isNull() ? fallback : p.asInt();
}
bool plugBool(const MFnDependencyNode& fn, const char* name, bool fallback)
{
    const MPlug p = fn.findPlug(name, true);
    return p.isNull() ? fallback : p.asBool();
}
std::string plugText(const MFnDependencyNode& fn, const char* name)
{
    const MPlug p = fn.findPlug(name, true);
    return p.isNull() ? std::string() : std::string(p.asString().asChar());
}
bv::Vec3 plugColor(const MFnDependencyNode& fn, const char* name, bv::Vec3 fallback)
{
    const MPlug p = fn.findPlug(name, true);
    if (p.isNull() || p.numChildren() < 3)
        return fallback;
    return {p.child(0).asFloat(), p.child(1).asFloat(), p.child(2).asFloat()};
}

// Maps for the viewport preview, kept while the file's date and size are unchanged.
struct CachedMap
{
    int64_t stamp = -1;
    bv::FurImage image;
};
std::mutex g_mapMutex;
std::map<std::pair<std::string, bool>, CachedMap> g_maps;

int64_t fileStamp(const std::string& path)
{
    std::error_code ec;
    const auto t = std::filesystem::last_write_time(path, ec);
    if (ec)
        return -1;
    const auto size = std::filesystem::file_size(path, ec);
    return int64_t(t.time_since_epoch().count()) ^ (int64_t(ec ? 0 : size) << 40);
}

void loadMapsCached(const bv::FurMapPaths& paths, bv::FurMaps& maps)
{
    std::lock_guard<std::mutex> lock(g_mapMutex);
    auto one = [&](const std::string& path, bool colour, bv::FurImage& out) {
        out = bv::FurImage();
        if (path.empty())
            return;
        CachedMap& c = g_maps[{path, colour}];
        const int64_t stamp = fileStamp(path);
        if (c.stamp != stamp || stamp < 0)
        {
            std::string error;
            c.image = bv::FurImage();
            if (stamp >= 0)
                bv::loadFurImage(path, colour, c.image, error);
            c.stamp = stamp;
        }
        out = c.image;
    };
    one(paths.groom, false, maps.groom);
    one(paths.style, false, maps.style);
    one(paths.color, true, maps.color);
    one(paths.tipColor, true, maps.tipColor);
}

// The rest mesh for the viewport, kept per node (evaluating a rig at another frame every redraw would be slow).
struct RestCache
{
    double frame = -1e30;
    int smooth = -1;
    std::string uvSet;
    size_t points = 0, triangles = 0;
    bv::Mesh mesh;
};
std::unordered_map<unsigned long, RestCache> g_rest;

class FurPreviewData : public MUserData
{
public:
    int stamp = -1;
    MPointArray lines;
    MColor color;
    unsigned int depthPriority = 0;
};

} // namespace

namespace bvmaya
{

FurNodeSettings furSettings(const MFnDependencyNode& fn)
{
    FurNodeSettings s;
    bv::FurParams& p = s.params;
    p.density = plugFloat(fn, "density", p.density);
    p.maxHairs = uint32_t(std::max(0, plugInt(fn, "maxHairCount", int(p.maxHairs))));
    p.seed = uint32_t(std::max(0, plugInt(fn, "seed", int(p.seed))));
    p.length = plugFloat(fn, "length", p.length);
    p.lengthVariance = plugFloat(fn, "lengthVariance", p.lengthVariance);
    p.thicknessRoot = plugFloat(fn, "thicknessRoot", p.thicknessRoot);
    p.thicknessTip = plugFloat(fn, "thicknessTip", p.thicknessTip);
    p.segments = uint32_t(std::max(1, plugInt(fn, "segments", int(p.segments))));
    p.autoLod = plugBool(fn, "autoLod", p.autoLod);
    p.lodPixelsPerSegment = plugFloat(fn, "lodPixelsPerSegment", p.lodPixelsPerSegment);
    p.defaultDirection = plugFloat(fn, "defaultDirection", p.defaultDirection);
    p.gravityWhenNoDirection = plugBool(fn, "gravityWhenNoDirection", p.gravityWhenNoDirection);
    p.maxLean = plugFloat(fn, "maxLean", p.maxLean);
    p.directionNoise = plugFloat(fn, "directionNoise", p.directionNoise);
    p.directionNoiseScale = plugFloat(fn, "directionNoiseScale", p.directionNoiseScale);
    p.gravity = plugFloat(fn, "gravity", p.gravity);
    p.curlRadius = plugFloat(fn, "curlRadius", p.curlRadius);
    p.curlFrequency = plugFloat(fn, "curlFrequency", p.curlFrequency);
    p.curlRandomness = plugFloat(fn, "curlRandomness", p.curlRandomness);
    p.curlStart = plugFloat(fn, "curlStart", p.curlStart);
    p.clumpCount = uint32_t(std::max(0, plugInt(fn, "clumpCount", int(p.clumpCount))));
    p.clumpAmount = plugFloat(fn, "clumpAmount", p.clumpAmount);
    p.clumpShape = plugFloat(fn, "clumpShape", p.clumpShape);
    p.frizzRoot = plugFloat(fn, "frizzRoot", p.frizzRoot);
    p.frizzTip = plugFloat(fn, "frizzTip", p.frizzTip);
    p.frizzFrequency = plugFloat(fn, "frizzFrequency", p.frizzFrequency);
    p.colorMode = uint32_t(std::max(0, plugInt(fn, "colorMode", int(p.colorMode))));
    p.defaultColor = plugColor(fn, "defaultColor", p.defaultColor);
    p.tipTint = plugColor(fn, "tipTint", p.tipTint);
    p.rootTipBlend = plugFloat(fn, "rootTipBlend", p.rootTipBlend);
    p.hueVariation = plugFloat(fn, "hueVariation", p.hueVariation);
    p.valueVariation = plugFloat(fn, "valueVariation", p.valueVariation);
    p.melanin = plugFloat(fn, "melanin", p.melanin);
    p.pheomelanin = plugFloat(fn, "pheomelanin", p.pheomelanin);
    p.dyeColor = plugColor(fn, "dyeColor", p.dyeColor);
    p.specularStrength = plugFloat(fn, "specularStrength", p.specularStrength);
    p.specularTint = plugColor(fn, "specularTint", p.specularTint);
    p.longitudinalRoughness = plugFloat(fn, "longitudinalRoughness", p.longitudinalRoughness);
    p.azimuthalRoughness = plugFloat(fn, "azimuthalRoughness", p.azimuthalRoughness);
    p.cuticleTilt = plugFloat(fn, "cuticleTilt", p.cuticleTilt);
    p.ior = plugFloat(fn, "ior", p.ior);
    p.transmission = plugFloat(fn, "transmission", p.transmission);
    p.guidesOnly = false; // viewport only
    p.memoryBudgetMb = plugFloat(fn, "memoryBudgetMb", p.memoryBudgetMb);
    p.ribbons = plugBool(fn, "ribbons", p.ribbons);
    s.maps.groom = resolveMap(plugText(fn, "groomMap"));
    s.maps.style = resolveMap(plugText(fn, "styleMap"));
    s.maps.color = resolveMap(plugText(fn, "colorMap"));
    s.maps.tipColor = resolveMap(plugText(fn, "tipColorMap"));
    s.uvSet = plugText(fn, "uvSet");
    s.smoothLevels = std::clamp(plugInt(fn, "smoothLevels", 0), 0, 4);
    s.useRestFrame = plugBool(fn, "useRestFrame", true);
    s.restFrame = plugFloat(fn, "restFrame", 1.0f);
    s.displayPercent = plugFloat(fn, "displayPercent", 10.0f);
    return s;
}

// Redshift's GeoFur in our generator's terms. Measured against Redshift 2026 GPU renders on 2026-12-08 (scratch
// geofur/: emissive hair on black planes, a wall and a sphere, orthographic cameras):
//   direction   with no Comb Direction map the hair grows straight along the surface normal
//   density     hairs per cm^2 of the mesh's own (unscaled) surface; the fur scales with the transform
//   thickness   the RADIUS in cm (as Redshift's curve Width): diameter = 2 x thickness
//   taper       tip = root x (1 - taper), thinning mostly near the end (~ t^4)
//   gravity x bend   the droop depends on their product: our gravity = 0.069 (g b)^0.7 (2 cm hair, 4 points, <=12%)
//   length var  lengths spread both ways (0.5: 50-150%)
//   direction var    tilt off the normal ~ var x 90 deg x sqrt(random) (median 11.5 deg at 0.2)
//   curl        a helix whose radius grows with curl x length^2 (0.0128 curl L^2), ~0.3 turns per cm
// Not measured: Density Variation (+ scale), Thickness / Bend / Curl Variation, Surface Offset: read by their names.
FurNodeSettings geoFurSettings(const MFnDependencyNode& fn, std::vector<std::string>& warnings)
{
    FurNodeSettings s;
    bv::FurParams& p = s.params;
    p.density = std::max(0.0f, plugFloat(fn, "density", 25.0f));
    p.length = std::max(0.0f, plugFloat(fn, "length", 5.0f));
    p.lengthVariance = std::clamp(plugFloat(fn, "length_variation", 0.2f), 0.0f, 1.0f);
    p.lengthVarianceBothWays = true;
    const float radius = std::max(0.0f, plugFloat(fn, "thickness", 0.03f));
    const float taper = std::clamp(plugFloat(fn, "taper", 0.5f), 0.0f, 1.0f);
    p.thicknessRoot = 2.0f * radius;
    p.thicknessTip = 2.0f * radius * (1.0f - taper);
    p.taperPower = 4.0f;
    p.thicknessVariance = std::clamp(plugFloat(fn, "radius_variation", 0.2f), 0.0f, 1.0f);
    p.maxLean = 0.0f; // along the normal
    p.tiltVariation = 90.0f * std::clamp(plugFloat(fn, "direction_variation", 0.2f), 0.0f, 2.0f);
    const float g = std::max(0.0f, plugFloat(fn, "gravity", 9.8f)), bend = std::max(0.0f, plugFloat(fn, "bend", 0.2f));
    p.gravity = g * bend > 0.0f ? 0.069f * std::pow(g * bend, 0.7f) : 0.0f;
    p.gravityVariance = std::clamp(plugFloat(fn, "gravity_variation", 0.2f), 0.0f, 1.0f);
    const float curl = std::max(0.0f, plugFloat(fn, "curl", 0.0f));
    p.curlRadius = 0.0128f * curl * p.length * p.length;
    p.curlFrequency = 0.3f;
    p.curlRandomness = std::clamp(plugFloat(fn, "curl_variation", 0.0f), 0.0f, 1.0f);
    p.curlStart = 0.0f;
    p.densityNoise = std::clamp(plugFloat(fn, "density_variation", 0.0f), 0.0f, 1.0f);
    p.densityNoiseScale = std::max(1e-3f, plugFloat(fn, "density_variation_scale", 0.01f));
    p.rootOffset = plugFloat(fn, "surface_offset", 0.0f);
    p.segments = plugBool(fn, "auto_segments", true) ? 8u : uint32_t(std::clamp(plugInt(fn, "curve_segments", 6), 1, 64));
    p.seed = 1;
    for (const char* map : {"map_surface_offset", "map_density", "map_length", "map_thickness", "initial_direction",
                            "map_bend", "bend_direction", "map_curl", "map_gravity"})
    {
        const MPlug plug = fn.findPlug(map, true);
        if (!plug.isNull() && !plug.source().isNull())
            warnings.push_back(std::string("its '") + map + "' map isn't read yet (the plain value is used)");
    }
    if (plugBool(fn, "lod_enabled", false))
        warnings.push_back("Level of Detail isn't read (every hair is grown)");
    s.useRestFrame = false;
    return s;
}

bool furSurface(const MPlug& inMesh, const MTime* at, const std::string& uvSetName, int smoothLevels, bv::Mesh& out,
                std::string& error)
{
    out = bv::Mesh();
    MObject data;
    if (at)
    {
        MDGContext ctx(*at);
        MDGContextGuard guard(ctx);
        inMesh.getValue(data);
    }
    else
        inMesh.getValue(data);
    MStatus status;
    MFnMesh fn(data, &status);
    if (!status || data.isNull() || fn.numPolygons() == 0)
    {
        error = "no mesh plugged into inMesh";
        return false;
    }
    MObject smooth; // must live while fn uses it
    if (smoothLevels > 0)
    {
        MMeshSmoothOptions o;
        o.setDivisions(smoothLevels);
        o.setSmoothUVs(true);
        o.setSubdivisionType(MMeshSmoothOptions::kOpenSubdivCatmullClarkUniform);
        MFnMeshData md;
        smooth = md.create();
        fn.generateSmoothMesh(smooth, &o, &status);
        if (status)
            fn.setObject(smooth);
    }
    MString uvSet(uvSetName.c_str());
    if (uvSetName.empty())
        fn.getCurrentUVSetName(uvSet);
    else
    {
        MStringArray sets;
        fn.getUVSetNames(sets);
        bool found = false;
        for (unsigned i = 0; i < sets.length(); ++i)
            found = found || sets[i] == uvSet;
        if (!found)
        {
            error = "no UV set '" + uvSetName + "' on the mesh: the current UV set is used";
            fn.getCurrentUVSetName(uvSet);
        }
    }

    MFloatPointArray points;
    fn.getPoints(points, MSpace::kObject);
    MFloatVectorArray normals;
    fn.getNormals(normals, MSpace::kObject);
    MFloatArray us, vs;
    const bool hasUvs = fn.numUVs(uvSet) > 0 && fn.getUVs(us, vs, &uvSet) == MS::kSuccess;
    MIntArray counts, verts, normalCounts, normalIds, uvCounts, uvIds;
    fn.getVertices(counts, verts);
    fn.getNormalIds(normalCounts, normalIds);
    if (hasUvs)
        fn.getAssignedUVs(uvCounts, uvIds, &uvSet);
    MIntArray triCounts, triVerts;
    fn.getTriangleOffsets(triCounts, triVerts); // per triangle corner: index into the face-vertex list

    // Weld face corners by (vertex, normal, uv): seams keep their two uvs / normals.
    std::unordered_map<uint64_t, uint32_t> weld;
    auto corner = [&](unsigned faceVertex) {
        const int v = verts[faceVertex], n = normalIds[faceVertex];
        const int u = hasUvs && faceVertex < uvIds.length() ? uvIds[faceVertex] : -1;
        const uint64_t key = (uint64_t(uint32_t(v)) << 40) ^ (uint64_t(uint32_t(n)) << 20) ^ uint64_t(uint32_t(u + 1));
        const auto [it, added] = weld.emplace(key, uint32_t(out.positions.size()));
        if (added)
        {
            const MFloatPoint p = points[unsigned(v)];
            const MFloatVector nn = normals[unsigned(n)];
            out.positions.push_back({p.x, p.y, p.z});
            out.normals.push_back({nn.x, nn.y, nn.z});
            if (hasUvs)
                out.uvs.push_back(u >= 0 ? bv::Vec2{us[unsigned(u)], vs[unsigned(u)]} : bv::Vec2{0, 0});
        }
        return it->second;
    };
    // (getTriangleOffsets gives each triangle corner as an offset into the whole face-vertex list.)
    out.indices.reserve(triVerts.length());
    for (unsigned t = 0; t < triVerts.length(); ++t)
        out.indices.push_back(corner(unsigned(triVerts[t])));
    return !out.indices.empty();
}

} // namespace bvmaya

// --- node --------------------------------------------------------------------------------------

MStatus FurNode::initialize()
{
    std::vector<MObject> inputs;
    MStatus s = createAttributes(kFurAttrs, sizeof(kFurAttrs) / sizeof(kFurAttrs[0]), [](const MObject& a) { return addAttribute(a); },
                                 [&](const char*, const MObject& a) { inputs.push_back(a); });
    if (!s)
        return s;
    MFnTypedAttribute t;
    aInMesh = t.create("inMesh", "inMesh", MFnData::kMesh, MObject::kNullObj, &s);
    t.setStorable(false);
    t.setHidden(false);
    s = addAttribute(aInMesh);
    if (!s)
        return s;
    inputs.push_back(aInMesh);
    // Changes whenever an input changes: the viewport regenerates its preview when it does.
    MFnNumericAttribute n;
    aStamp = n.create("furStamp", "furStamp", MFnNumericData::kInt, 0, &s);
    n.setStorable(false);
    n.setWritable(false);
    n.setHidden(true);
    s = addAttribute(aStamp);
    if (!s)
        return s;
    for (const MObject& in : inputs)
        attributeAffects(in, aStamp);
    return MS::kSuccess;
}

MStatus FurNode::compute(const MPlug& plug, MDataBlock& data)
{
    if (plug != aStamp)
        return MS::kUnknownParameter;
    static int counter = 0;
    data.inputValue(aInMesh); // pull the mesh so its changes reach us
    MDataHandle h = data.outputValue(aStamp);
    h.setInt(++counter);
    h.setClean();
    return MS::kSuccess;
}

MBoundingBox FurNode::boundingBox() const
{
    if (hasPreviewBox)
        return previewBox;
    MPlug p(thisMObject(), aInMesh);
    MObject data;
    p.getValue(data);
    MStatus s;
    MFnMesh fn(data, &s);
    if (!s)
        return MBoundingBox(MPoint(-1, -1, -1), MPoint(1, 1, 1));
    // (MFnMesh::boundingBox is empty for mesh data that isn't a DAG shape: from the points.)
    MBoundingBox b;
    const float* raw = fn.getRawPoints(&s);
    const int count = fn.numVertices();
    if (!s || !raw || count == 0)
        return MBoundingBox(MPoint(-1, -1, -1), MPoint(1, 1, 1));
    b = MBoundingBox(MPoint(raw[0], raw[1], raw[2]), MPoint(raw[0], raw[1], raw[2]));
    for (int i = 1; i < count; ++i)
        b.expand(MPoint(raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]));
    const double grow = plugFloat(MFnDependencyNode(thisMObject()), "length", 1.0f);
    b.expand(b.min() - MVector(grow, grow, grow));
    b.expand(b.max() + MVector(grow, grow, grow));
    return b;
}

// --- viewport ------------------------------------------------------------------------------------

MBoundingBox FurDrawOverride::boundingBox(const MDagPath& objPath, const MDagPath&) const
{
    MFnDependencyNode fn(objPath.node());
    const FurNode* node = dynamic_cast<const FurNode*>(fn.userNode());
    return node ? node->boundingBox() : MBoundingBox();
}

MUserData* FurDrawOverride::prepareForDraw(const MDagPath& objPath, const MDagPath&, const MHWRender::MFrameContext&,
                                           MUserData* oldData)
{
    FurPreviewData* data = dynamic_cast<FurPreviewData*>(oldData);
    if (!data)
        data = new FurPreviewData();
    MFnDependencyNode fn(objPath.node());
    FurNode* node = dynamic_cast<FurNode*>(fn.userNode());
    const int stamp = MPlug(objPath.node(), FurNode::aStamp).asInt();
    if (stamp != data->stamp)
    {
        data->stamp = stamp;
        data->lines.clear();
        bvmaya::FurNodeSettings s = bvmaya::furSettings(fn);
        bv::Mesh mesh, rest;
        std::string error;
        const MPlug inMesh(objPath.node(), FurNode::aInMesh);
        if (bvmaya::furSurface(inMesh, nullptr, s.uvSet, s.smoothLevels, mesh, error))
        {
            bv::FurMaps maps;
            loadMapsCached(s.maps, maps);
            bv::FurParams p = s.params;
            p.keepFraction = std::clamp(s.displayPercent / 100.0f, 0.0f, 1.0f);
            p.guidesOnly = plugBool(fn, "guidesOnly", false);
            p.memoryBudgetMb = 0.0f; // the preview shows the hairs a render keeps only by Max Hair Count
            const bv::Mesh* restMesh = nullptr;
            const double now = MAnimControl::currentTime().asUnits(MTime::uiUnit());
            if (s.useRestFrame && std::fabs(now - s.restFrame) > 1e-6)
            {
                RestCache& c = g_rest[MObjectHandle(objPath.node()).hashCode()];
                if (c.frame != s.restFrame || c.smooth != s.smoothLevels || c.uvSet != s.uvSet ||
                    c.points != mesh.positions.size() || c.triangles != mesh.indices.size())
                {
                    const MTime at(s.restFrame, MTime::uiUnit());
                    std::string restError;
                    c.mesh = bv::Mesh();
                    bvmaya::furSurface(inMesh, &at, s.uvSet, s.smoothLevels, c.mesh, restError);
                    c.frame = s.restFrame, c.smooth = s.smoothLevels, c.uvSet = s.uvSet;
                    c.points = mesh.positions.size(), c.triangles = mesh.indices.size();
                }
                restMesh = &c.mesh;
            }
            bv::CurveSet hair;
            bv::generateFur(mesh, p, maps, hair, restMesh);
            // At most 200k strands drawn (every n-th beyond that).
            const size_t strands = hair.strandStarts.size();
            const size_t stride = std::max<size_t>(1, (strands + 199999) / 200000);
            MBoundingBox box;
            for (size_t h = 0; h < strands; h += stride)
            {
                const size_t a = hair.strandStarts[h], b = h + 1 < strands ? hair.strandStarts[h + 1] : hair.points.size();
                for (size_t k = a; k + 1 < b; ++k)
                {
                    const auto& q0 = hair.points[k];
                    const auto& q1 = hair.points[k + 1];
                    data->lines.append(MPoint(q0[0], q0[1], q0[2]));
                    data->lines.append(MPoint(q1[0], q1[1], q1[2]));
                    box.expand(MPoint(q1[0], q1[1], q1[2]));
                }
                if (b > a)
                    box.expand(MPoint(hair.points[a][0], hair.points[a][1], hair.points[a][2]));
            }
            if (node && strands)
            {
                node->previewBox = box;
                node->hasPreviewBox = true;
            }
        }
        else if (node)
            node->hasPreviewBox = false;
    }
    switch (MHWRender::MGeometryUtilities::displayStatus(objPath))
    {
    case MHWRender::kLead:
    case MHWRender::kActive:
    case MHWRender::kHilite:
    case MHWRender::kActiveComponent:
        data->color = MHWRender::MGeometryUtilities::wireframeColor(objPath);
        data->depthPriority = MHWRender::MRenderItem::sActiveWireDepthPriority;
        break;
    default:
    {
        const bvmaya::FurNodeSettings s = bvmaya::furSettings(fn);
        const bv::Vec3 c = s.params.colorMode == 0 ? s.params.defaultColor : bv::Vec3{0.45f, 0.32f, 0.22f};
        data->color = MColor(std::min(1.0f, c.x * 1.5f + 0.1f), std::min(1.0f, c.y * 1.5f + 0.1f), std::min(1.0f, c.z * 1.5f + 0.1f));
        data->depthPriority = MHWRender::MRenderItem::sDormantWireDepthPriority;
        break;
    }
    }
    return data;
}

void FurDrawOverride::addUIDrawables(const MDagPath&, MHWRender::MUIDrawManager& draw, const MHWRender::MFrameContext&,
                                     const MUserData* userData)
{
    const FurPreviewData* data = dynamic_cast<const FurPreviewData*>(userData);
    if (!data || data->lines.length() == 0)
        return;
    draw.beginDrawable();
    draw.setColor(data->color);
    draw.setDepthPriority(data->depthPriority);
    draw.mesh(MHWRender::MUIDrawManager::kLines, data->lines);
    draw.endDrawable();
}
