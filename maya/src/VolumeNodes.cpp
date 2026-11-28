// bvVolumeShape (see VolumeNodes.h).
#include "VolumeNodes.h"

#include "AttrTable.h"
#include "bv/vdb.h"

#include <maya/MAnimControl.h>
#include <maya/MBoundingBox.h>
#include <maya/MDataBlock.h>
#include <maya/MDataHandle.h>
#include <maya/MFileObject.h>
#include <maya/MFnDependencyNode.h>
#include <maya/MFnStringArrayData.h>
#include <maya/MFnTypedAttribute.h>
#include <maya/MHWGeometry.h>
#include <maya/MHWGeometryUtilities.h>
#include <maya/MPlug.h>
#include <maya/MPointArray.h>
#include <maya/MStringArray.h>
#include <maya/MTime.h>
#include <maya/MUIDrawManager.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <mutex>

const MTypeId VolumeShapeNode::id(0x00143500);
const MString VolumeShapeNode::typeName("bvVolumeShape");
const MString VolumeShapeNode::drawDbClassification("drawdb/geometry/bvVolumeShape");
const MString VolumeShapeNode::classification("drawdb/geometry/bvVolumeShape");
const MString VolumeDrawOverride::registrantId("BrianVisionVolume");
MObject VolumeShapeNode::aFileName, VolumeShapeNode::aUseFrameExtension, VolumeShapeNode::aFrameExtension,
    VolumeShapeNode::aFrameOffset, VolumeShapeNode::aGridNames;

namespace
{
using K = AttrKind;

const AttrDef kVolumeShapeAttrs[] = {
    {"fileName", "File", K::Filename},
    {"useFrameExtension", "Use Image Sequence", K::Bool, 0},
    {"frameExtension", "Image Number", K::Int, 1, 0, 0, 0, 1000},
    {"frameOffset", "Frame Offset", K::Int, 0, 0, 0, -1000, 1000},
    {"displayMode", "Display Mode", K::Enum, 0, 0, 0, 0, 0, "Bounding Box:Points:Bounding Box & Points"},
    {"keepPointsInMemory", "Keep Points In Memory", K::Bool, 0},
    {"maxPoints", "Max Points", K::Int, 20000, 0, 0, 0, 100000},
    {"pruneThreshold", "Prune Threshold", K::Float, 0, 0, 0, 0, 1},
    {"velocityGridX", "Velocity Grid X", K::String},
    {"velocityGridY", "Velocity Grid Y", K::String},
    {"velocityGridZ", "Velocity Grid Z", K::String},
    {"velocityScale", "Velocity Scale", K::Float, 1, 0, 0, 0, 2},
    {"volumeShader", "Shader", K::Message},
};

std::string resolveFile(std::string file, bool sequence, int imageNumber, int offset)
{
    const size_t hash = file.find('#');
    if (hash != std::string::npos)
    {
        size_t n = 0;
        while (hash + n < file.size() && file[hash + n] == '#')
            ++n;
        const int frame = (sequence ? imageNumber : int(std::lround(MAnimControl::currentTime().asUnits(MTime::uiUnit())))) + offset;
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%0*d", int(n), frame);
        file.replace(hash, n, buf);
    }
    if (!file.empty())
    {
        MFileObject fo;
        fo.setRawFullName(file.c_str());
        fo.setResolveMethod(MFileObject::kInputFile);
        if (fo.exists())
            file = fo.resolvedFullName().asChar();
    }
    return file;
}

// What the viewport needs from a file: its float grids' names and the box around them (file units).
struct FileInfo
{
    int64_t date = -1;
    uint64_t size = 0;
    MStringArray grids;
    MBoundingBox box;
    bool known = false;
};
std::mutex g_infoMutex;
std::map<std::string, FileInfo> g_info;

FileInfo fileInfo(const std::string& path)
{
    FileInfo out;
    if (path.empty())
        return out;
    std::error_code ec;
    const std::filesystem::path fp(std::u8string(path.begin(), path.end()));
    const auto size = std::filesystem::file_size(fp, ec);
    if (ec)
        return out;
    const int64_t date = int64_t(std::filesystem::last_write_time(fp, ec).time_since_epoch().count());
    std::lock_guard<std::mutex> lock(g_infoMutex);
    auto it = g_info.find(path);
    if (it != g_info.end() && it->second.date == date && it->second.size == size)
        return it->second;
    std::vector<bv::VdbGridInfo> list;
    std::string error;
    FileInfo info;
    info.date = date;
    info.size = size;
    if (bv::listVdbGrids(path, list, error))
        for (const auto& g : list)
        {
            info.grids.append(g.name.c_str());
            if (!g.hasBounds || g.type != "Tree_float_5_4_3")
                continue;
            for (int c = 0; c < 8; ++c)
            {
                const double p[3] = {double((c & 1) ? g.bboxMax[0] + 1 : g.bboxMin[0]), double((c & 2) ? g.bboxMax[1] + 1 : g.bboxMin[1]),
                                     double((c & 4) ? g.bboxMax[2] + 1 : g.bboxMin[2])};
                const auto& m = g.indexToWorld;
                info.box.expand(MPoint(m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3], m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
                                       m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11]));
            }
            info.known = true;
        }
    if (!info.known && info.grids.length() > 0)
    {
        // No bounds in the metadata (older writers): read the grids once to find them.
        std::vector<bv::VdbGrid> grids;
        if (bv::readVdb(path, {}, grids, error))
            for (const auto& g : grids)
            {
                if (g.leafOrigins.empty() && g.tiles.empty())
                    continue;
                for (int c = 0; c < 8; ++c)
                {
                    const double p[3] = {double((c & 1) ? g.indexMax[0] : g.indexMin[0]), double((c & 2) ? g.indexMax[1] : g.indexMin[1]),
                                         double((c & 4) ? g.indexMax[2] : g.indexMin[2])};
                    const auto& m = g.indexToWorld;
                    info.box.expand(MPoint(m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3], m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
                                           m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11]));
                }
                info.known = true;
            }
    }
    if (g_info.size() > 256)
        g_info.clear();
    g_info[path] = info;
    return info;
}

MBoundingBox shapeBox(const MObject& node)
{
    const FileInfo info = fileInfo(volumeFileNow(MFnDependencyNode(node)));
    if (info.known)
        return info.box;
    return MBoundingBox(MPoint(-1, -1, -1), MPoint(1, 1, 1)); // (no file yet: a small box to select)
}

// Points display: up to maxPoints voxels of the density grid (or the first float grid) above the threshold, an even
// random pick, in the file's units. Read in full once per file / setting (cached).
std::mutex g_pointsMutex;
std::map<std::string, MPointArray> g_points;

MPointArray volumePoints(const std::string& path, int maxPoints, float threshold)
{
    if (path.empty() || maxPoints <= 0)
        return {};
    const FileInfo info = fileInfo(path);
    if (!info.known)
        return {};
    const std::string key = path + "|" + std::to_string(info.date) + "|" + std::to_string(info.size) + "|" +
                            std::to_string(maxPoints) + "|" + std::to_string(threshold);
    std::lock_guard<std::mutex> lock(g_pointsMutex);
    const auto found = g_points.find(key);
    if (found != g_points.end())
        return found->second;
    std::vector<bv::VdbGrid> grids;
    std::string error;
    MPointArray pts;
    if (bv::readVdb(path, {}, grids, error) && !grids.empty())
    {
        const bv::VdbGrid* g = &grids[0];
        for (const auto& c : grids)
            if (c.name == "density")
                g = &c;
        size_t above = 0;
        for (float v : g->leafValues)
            above += v > threshold ? 1 : 0;
        const double keep = above > size_t(maxPoints) ? double(maxPoints) / double(above) : 1.0;
        uint32_t seed = 12345u;
        const auto& m = g->indexToWorld;
        for (size_t l = 0; l < g->leafOrigins.size(); ++l)
            for (int n = 0; n < 512; ++n)
            {
                if (!(g->leafValues[l * 512 + size_t(n)] > threshold))
                    continue;
                seed = seed * 1664525u + 1013904223u;
                if (double(seed >> 8) * (1.0 / 16777216.0) >= keep)
                    continue;
                const double p[3] = {double(g->leafOrigins[l][0] + (n >> 6)), double(g->leafOrigins[l][1] + ((n >> 3) & 7)),
                                     double(g->leafOrigins[l][2] + (n & 7))};
                pts.append(MPoint(m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3], m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
                                  m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11]));
            }
    }
    if (g_points.size() > 32)
        g_points.clear();
    g_points[key] = pts;
    return pts;
}

class VolumeData : public MUserData
{
public:
    MPointArray lines;
    MPointArray points;
    MColor color;
    unsigned int depthPriority = 0;
};

} // namespace

std::string volumeFileNow(const MFnDependencyNode& fn)
{
    auto plug = [&](const char* n) { return fn.findPlug(n, true); };
    const MPlug f = plug("fileName");
    if (f.isNull())
        return {};
    const MPlug seq = plug("useFrameExtension"), num = plug("frameExtension"), off = plug("frameOffset");
    return resolveFile(f.asString().asChar(), !seq.isNull() && seq.asBool(), num.isNull() ? 1 : num.asInt(),
                       off.isNull() ? 0 : off.asInt());
}

MStatus VolumeShapeNode::initialize()
{
    MStatus s = createAttributes(kVolumeShapeAttrs, sizeof(kVolumeShapeAttrs) / sizeof(kVolumeShapeAttrs[0]),
                                 [](const MObject& a) { return addAttribute(a); },
                                 [](const char* name, const MObject& a) {
                                     const std::string n = name;
                                     if (n == "fileName")
                                         aFileName = a;
                                     else if (n == "useFrameExtension")
                                         aUseFrameExtension = a;
                                     else if (n == "frameExtension")
                                         aFrameExtension = a;
                                     else if (n == "frameOffset")
                                         aFrameOffset = a;
                                 });
    if (!s)
        return s;
    // The grids in the file (for the Attribute Editor and the shader's channel menus).
    MFnTypedAttribute t;
    MFnStringArrayData empty;
    aGridNames = t.create("gridNames", "gridNames", MFnData::kStringArray, empty.create(), &s);
    t.setStorable(false);
    t.setWritable(false);
    t.setReadable(true);
    s = addAttribute(aGridNames);
    if (!s)
        return s;
    for (MObject* in : {&aFileName, &aUseFrameExtension, &aFrameExtension, &aFrameOffset})
        attributeAffects(*in, aGridNames);
    return MS::kSuccess;
}

MStatus VolumeShapeNode::compute(const MPlug& plug, MDataBlock& data)
{
    if (plug != aGridNames)
        return MS::kUnknownParameter;
    const std::string file = resolveFile(data.inputValue(aFileName).asString().asChar(), data.inputValue(aUseFrameExtension).asBool(),
                                         data.inputValue(aFrameExtension).asInt(), data.inputValue(aFrameOffset).asInt());
    MFnStringArrayData d;
    MObject o = d.create(fileInfo(file).grids);
    MDataHandle h = data.outputValue(aGridNames);
    h.set(o);
    h.setClean();
    return MS::kSuccess;
}

MBoundingBox VolumeShapeNode::boundingBox() const { return shapeBox(thisMObject()); }

MBoundingBox VolumeDrawOverride::boundingBox(const MDagPath& objPath, const MDagPath&) const { return shapeBox(objPath.node()); }

MUserData* VolumeDrawOverride::prepareForDraw(const MDagPath& objPath, const MDagPath&, const MHWRender::MFrameContext&,
                                              MUserData* oldData)
{
    VolumeData* data = dynamic_cast<VolumeData*>(oldData);
    if (!data)
        data = new VolumeData();
    const MBoundingBox b = shapeBox(objPath.node());
    const MPoint lo = b.min(), hi = b.max();
    auto corner = [&](int c) { return MPoint((c & 1) ? hi.x : lo.x, (c & 2) ? hi.y : lo.y, (c & 4) ? hi.z : lo.z); };
    const MFnDependencyNode fn(objPath.node());
    const MPlug modePlug = fn.findPlug("displayMode", true);
    const int mode = modePlug.isNull() ? 0 : modePlug.asInt(); // 0 box, 1 points, 2 both
    data->lines.clear();
    data->points.clear();
    if (mode != 1)
    {
        const int edges[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
        for (const auto& e : edges)
        {
            data->lines.append(corner(e[0]));
            data->lines.append(corner(e[1]));
        }
    }
    if (mode != 0)
    {
        const MPlug mp = fn.findPlug("maxPoints", true), tp = fn.findPlug("pruneThreshold", true);
        data->points = volumePoints(volumeFileNow(fn), mp.isNull() ? 20000 : mp.asInt(), tp.isNull() ? 0.0f : tp.asFloat());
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
        data->color = MColor(0.55f, 0.75f, 0.95f); // volumes: pale blue when not selected
        data->depthPriority = MHWRender::MRenderItem::sDormantWireDepthPriority;
        break;
    }
    return data;
}

void VolumeDrawOverride::addUIDrawables(const MDagPath&, MHWRender::MUIDrawManager& draw, const MHWRender::MFrameContext&,
                                        const MUserData* userData)
{
    const VolumeData* data = dynamic_cast<const VolumeData*>(userData);
    if (!data)
        return;
    draw.beginDrawable();
    draw.setColor(data->color);
    draw.setDepthPriority(data->depthPriority);
    if (data->lines.length())
        draw.mesh(MHWRender::MUIDrawManager::kLines, data->lines);
    if (data->points.length())
    {
        draw.setPointSize(2.0f);
        draw.points(data->points, false);
    }
    draw.endDrawable();
}
