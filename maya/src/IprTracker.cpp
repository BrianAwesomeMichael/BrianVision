#include <vector>
#include <unordered_set>
#include "IprTracker.h"

#include <string_view>

#include <maya/MCallbackIdArray.h>
#include <maya/MDGMessage.h>
#include <maya/MDagMessage.h>
#include <maya/MFnDagNode.h>
#include <maya/MFnDependencyNode.h>
#include <maya/MItDag.h>
#include <maya/MItDependencyGraph.h>
#include <maya/MItDependencyNodes.h>
#include <maya/MMessage.h>
#include <maya/MNodeMessage.h>
#include <maya/MObjectHandle.h>
#include <maya/MPlug.h>
#include <maya/MPlugArray.h>
#include <maya/MSelectionList.h>
#include <maya/MTime.h>

#include <string>
#include <unordered_map>

namespace ipr
{
namespace
{

bool g_active = false;
bool g_locked = false;
unsigned g_pending = None;
MDagPath g_camera;
MCallbackIdArray g_nodeCallbacks;   // one per watched node
MCallbackIdArray g_sceneCallbacks;  // nodes added/removed, connections, time
std::unordered_map<unsigned long, unsigned> g_watched; // node hash -> Change category
std::string g_geometryCause; // the node that last asked for a full update (shown to the user)
std::vector<MObjectHandle> g_dirtyMeshes; // meshes Maya marked as changed (maybe only moved)
bool g_otherGeometry = false;             // something else asked for a full update
bool g_fromMesh = false;                  // note() is being called for a mesh's own dirty plug

// Stable addresses to hand to Maya as callback data.
const unsigned kCategories[] = {Settings, Camera, Shading, Geometry};
void* categoryData(unsigned category)
{
    for (const unsigned& c : kCategories)
        if (c == category)
            return const_cast<unsigned*>(&c);
    return nullptr;
}

void note(unsigned change)
{
    if (g_locked && (change & (Geometry | Moved)))
    {
        change &= ~unsigned(Geometry | Moved);
        if (!change)
            return;
    }
    if ((change & Geometry) && !g_fromMesh)
        g_otherGeometry = true;
    g_pending |= change;
}

bool isLight(const MObject& node)
{
    if (node.hasFn(MFn::kLight))
        return true;
    const MString type = MFnDependencyNode(node).typeName();
    return type == "bvDomeLight" || type == "bvPhysicalLight" || type == "RedshiftDomeLight" ||
           type == "RedshiftPhysicalLight";
}

void onDirty(MObject& node, MPlug& plug, void* data)
{
    unsigned change = *static_cast<unsigned*>(data);
    // A shading group goes dirty when its material or displacement changes (Maya passes the dirt
    // down the connection): materials are a shading update; displacement reshapes the mesh.
    // Assignments themselves are caught by onConnection.
    if (node.hasFn(MFn::kShadingEngine))
    {
        const std::string attr = plug.partialName(false, false, false, false, false, true).asChar();
        if (attr.find("isplacement") == std::string::npos)
            change = Shading;
    }
    if (change == Geometry && (node.hasFn(MFn::kTransform) || node.hasFn(MFn::kMesh)))
    {
        // An object being moved dirties its transform's own attributes and, on everything below
        // it, the world-space outputs. None of that changes the mesh: the renderer only moves it.
        const std::string attr = plug.partialName(false, false, false, false, false, true).asChar();
        static const char* kMoves[] = {"translate", "rotate", "scale", "shear", "rotateAxis", "rotateOrder", "rotatePivot",
                                       "scalePivot", "rotatePivotTranslate", "scalePivotTranslate", "transMinusRotatePivot",
                                       "matrix", "inverseMatrix", "worldMatrix", "worldInverseMatrix", "parentMatrix",
                                       "parentInverseMatrix", "xformMatrix", "offsetParentMatrix", "dagLocalMatrix",
                                       "dagLocalInverseMatrix", "boundingBox", "center", "worldMesh", "rotateQuaternion",
                                       "jointOrient"};
        for (const char* k : kMoves)
        {
            const size_t n = std::char_traits<char>::length(k);
            if (attr.compare(0, n, k) == 0)
            {
                change = Moved;
                break;
            }
        }
    }
    if ((change & Geometry) && !g_locked)
        g_geometryCause = plug.name().asChar();
    if (change == Geometry && node.hasFn(MFn::kMesh) && !g_locked)
    {
        // Maybe only moved: the update compares the mesh's points before reading everything again.
        const MObjectHandle handle(node);
        bool known = false;
        for (const MObjectHandle& h : g_dirtyMeshes)
            known = known || h == handle;
        if (!known)
            g_dirtyMeshes.push_back(handle);
        g_fromMesh = true;
        note(change);
        g_fromMesh = false;
        return;
    }
    if (change == Geometry && !g_locked && MFnDependencyNode(node).typeName() == "bvFur")
    {
        // Fur: its inMesh (and the stamp it drives) go dirty with its mesh, which Maya also does when the mesh is only
        // moved. Judged by the mesh (above): its points unchanged = moved. Any other fur setting reads everything again.
        const std::string attr = plug.partialName(false, false, false, false, false, true).asChar();
        if (attr == "inMesh" || attr == "furStamp")
        {
            const MPlug source = MFnDependencyNode(node).findPlug("inMesh", true).source();
            if (!source.isNull() && source.node().hasFn(MFn::kMesh))
            {
                const MObjectHandle handle(source.node());
                bool known = false;
                for (const MObjectHandle& h : g_dirtyMeshes)
                    known = known || h == handle;
                if (!known)
                    g_dirtyMeshes.push_back(handle);
                g_fromMesh = true;
                note(change);
                g_fromMesh = false;
                return;
            }
        }
    }
    note(change);
    (void)node;
}

// A value being set (Attribute Editor, setAttr, a slider). Needed besides the dirty callback: Maya reports a plug
// going dirty only once until something reads the node's output again, and nothing reads a utility node's output
// while it only feeds a render, so the second and later edits of a node went unnoticed (found 2026-12-17: Round
// Corners' radius / Min Edge Angle changed live did nothing after the first change).
void onAttributeSet(MNodeMessage::AttributeMessage message, MPlug& plug, MPlug&, void* data)
{
    if (!(message & MNodeMessage::kAttributeSet))
        return;
    MObject node = plug.node();
    onDirty(node, plug, data);
}

void onNodeAdded(MObject& node, void*)
{
    const MString type = MFnDependencyNode(node).typeName();
    if (node.hasFn(MFn::kMesh) || type == "bvClipGeo" || type == "aiClipGeo")
        note(Geometry | Rewatch);
    else if (isLight(node))
        note(Shading | Rewatch);
}

void onNodeRemoved(MObject& node, void*)
{
    const MString type = MFnDependencyNode(node).typeName();
    if (node.hasFn(MFn::kMesh) || node.hasFn(MFn::kTransform) || type == "bvClipGeo" || type == "aiClipGeo")
        note(Geometry | Rewatch);
    else if (isLight(node))
        note(Shading | Rewatch);
}

void onConnection(MPlug& src, MPlug& dst, bool, void*)
{
    // Material assignments go through shading groups: the geometry is split by material.
    const MObject dstNode = dst.node();
    if (dstNode.hasFn(MFn::kShadingEngine))
    {
        note(Geometry | Rewatch);
        return;
    }
    const auto it = g_watched.find(MObjectHandle(dstNode).hashCode());
    if (it != g_watched.end())
        note(it->second | Rewatch); // e.g. a texture plugged into a material
    (void)src;
}

// Grouping, parenting, unparenting: objects sit under other transforms now (new paths, maybe new
// places), and a new group has to be watched. (Not noticed before 2026-11-25: a new group's moves
// were then ignored.)
void onDagChange(MDagMessage::DagMessage type, MDagPath&, MDagPath&, void*)
{
    if (type == MDagMessage::kParentAdded || type == MDagMessage::kParentRemoved || type == MDagMessage::kChildAdded ||
        type == MDagMessage::kChildRemoved || type == MDagMessage::kInstanceAdded || type == MDagMessage::kInstanceRemoved)
    {
        if (!g_locked)
            g_geometryCause = "the hierarchy (grouping / parenting)";
        note(Geometry | Rewatch);
    }
}

void onTimeChange(MTime&, void*)
{
    // Animation can move anything. With geometry locked, lights, materials and camera still follow.
    note(g_locked ? (Shading | Camera) : Geometry);
}

void classify(const MObject& node, unsigned category)
{
    unsigned& c = g_watched[MObjectHandle(node).hashCode()];
    c = std::max(c, category); // Geometry > Shading > Camera > Settings
}

// The shape and every transform above it.
void classifyPath(MDagPath path, unsigned category)
{
    classify(path.node(), category);
    while (path.length() > 0)
    {
        path.pop();
        if (path.length() > 0)
            classify(path.node(), category);
    }
}

void watchAll()
{
    MMessage::removeCallbacks(g_nodeCallbacks);
    g_nodeCallbacks.clear();
    g_watched.clear();

    // DAG: meshes, lights, the camera (with their transforms).
    for (MItDag it(MItDag::kDepthFirst); !it.isDone(); it.next())
    {
        MDagPath path;
        if (!it.getPath(path) || path.node().hasFn(MFn::kTransform))
            continue;
        const MObject node = path.node();
        const MString type = MFnDependencyNode(node).typeName();
        // (Hair: curves, hair systems and XGen, read again in full. Interactive Groom edits reach its
        // description through Maya's graph; classic XGen edits made in XGen's own editor don't tell Maya.)
        if (node.hasFn(MFn::kMesh) || node.hasFn(MFn::kNurbsCurve) || type == "hairSystem" || type == "pfxHair" ||
            type == "xgmSplineDescription" || type == "xgmDescription" || type == "RedshiftVolumeShape" || type == "bvVolumeShape" || type == "fluidShape" ||
            type == "bvFur" || type == "RedshiftGeoFur" || node.hasFn(MFn::kParticle) || type == "nParticle" ||
            type == "abcPointsShape")
            classifyPath(path, Geometry);
        if (type == "bvVolumeShape")
        {
            // Its shader plugs into volumeShader (no shading group): edits to it read the scene again.
            MPlugArray from;
            MFnDependencyNode(node).findPlug("volumeShader", true).connectedTo(from, true, false);
            if (from.length())
                classify(from[0].node(), Geometry);
        }
        else if (type == "bvFur")
        {
            // Fur: any edit grows the hair again (full read); a shader plugged into Hair Shader too.
            MPlugArray from;
            MFnDependencyNode(node).findPlug("hairShader", true).connectedTo(from, true, false);
            if (from.length())
                classify(from[0].node(), Geometry);
        }
        else if (isLight(node))
            classifyPath(path, Shading);
        else if (node.hasFn(MFn::kCamera) && g_camera.isValid() && path == g_camera)
            classifyPath(path, Camera);
    }

    // Shading groups (assignments) and everything feeding them that isn't geometry:
    // materials, textures, place2d, bump nodes...
    for (MItDependencyNodes sgs(MFn::kShadingEngine); !sgs.isDone(); sgs.next())
    {
        MObject sg = sgs.thisNode();
        classify(sg, Geometry);
        // Every node feeding it, through ANY connected input. (Not MItDependencyGraph: it only follows inputs
        // a node declares as affecting its outputs, and a material's bump input doesn't affect its outColor, so
        // Round Corners, bump maps, normal maps and bump blenders were never watched: their live edits were
        // only noticed by chance. Found 2026-12-17.)
        std::vector<MObject> stack{sg};
        std::unordered_set<unsigned> seen{MObjectHandle(sg).hashCode()};
        while (!stack.empty())
        {
            const MObject at = stack.back();
            stack.pop_back();
            MPlugArray plugs;
            MFnDependencyNode(at).getConnections(plugs);
            for (unsigned k = 0; k < plugs.length(); ++k)
            {
                const MPlug source = plugs[k].source();
                if (source.isNull())
                    continue;
                MObject n = source.node();
                if (n.hasFn(MFn::kDagNode) || n.hasFn(MFn::kTime) || !seen.insert(MObjectHandle(n).hashCode()).second)
                    continue;
                // (A volume shader's settings live with its grids on the GPU: read again in full.)
                const MString type = MFnDependencyNode(n).typeName();
                classify(n, (type == "RedshiftVolume" || type == "bvVolume") ? Geometry : Shading);
                stack.push_back(n);
            }
        }
    }

    // Materials plugged directly into hair systems, curves or settings sets.
    for (MItDependencyNodes it; !it.isDone(); it.next())
    {
        MFnDependencyNode fn(it.thisNode());
        const bool objectSettings = fn.typeName() == "bvObjectSettings";
        if (objectSettings)
            classify(it.thisNode(), Geometry);
        if (fn.typeName() == "bvClipGeo")
        {
            classify(it.thisNode(), Geometry);
            for (const char* attr : {"receivers", "cutters"})
            {
                MStatus status;
                const MPlug plug = fn.findPlug(attr, true, &status);
                const MPlug upstream = status ? plug.source() : MPlug();
                if (!upstream.isNull())
                    classify(upstream.node(), Geometry);
            }
        }
        for (const char* attr : {"bvHairShader", "rsHairShader", "particleShader", "shader"})
        {
            if (std::string_view(attr) == "shader" && !objectSettings)
                continue;
            MStatus s;
            const MPlug p = fn.findPlug(attr, true, &s);
            if (!s)
                continue;
            MPlugArray from;
            p.connectedTo(from, true, false);
            if (!from.length())
                continue;
            MObject shader = from[0].node();
            classify(shader, Shading);
            MItDependencyGraph up(shader, MFn::kInvalid, MItDependencyGraph::kUpstream, MItDependencyGraph::kDepthFirst,
                                  MItDependencyGraph::kNodeLevel, &s);
            if (!s)
                continue;
            for (up.next(); !up.isDone(); up.next())
            {
                MObject n = up.currentItem();
                if (n.hasFn(MFn::kDagNode) || n.hasFn(MFn::kTime))
                {
                    up.prune();
                    continue;
                }
                classify(n, Shading);
            }
        }
    }

    // Settings.
    for (const char* name : {"bvRenderGlobals", "defaultResolution"})
    {
        MSelectionList sel;
        MObject n;
        if (sel.add(name) && sel.getDependNode(0, n))
            classify(n, Settings);
    }

    for (MItDependencyNodes it; !it.isDone(); it.next())
    {
        MObject n = it.thisNode();
        const auto found = g_watched.find(MObjectHandle(n).hashCode());
        if (found == g_watched.end())
            continue;
        MStatus s;
        const MCallbackId id = MNodeMessage::addNodeDirtyPlugCallback(n, onDirty, categoryData(found->second), &s);
        if (s)
            g_nodeCallbacks.append(id);
        const MCallbackId setId = MNodeMessage::addAttributeChangedCallback(n, onAttributeSet, categoryData(found->second), &s);
        if (s)
            g_nodeCallbacks.append(setId);
    }
}

} // namespace

void start(const MDagPath& camera)
{
    stop();
    g_active = true;
    g_camera = camera;
    g_pending = None;
    MStatus s;
    MCallbackId id = MDGMessage::addNodeAddedCallback(onNodeAdded, "dependNode", nullptr, &s);
    if (s)
        g_sceneCallbacks.append(id);
    id = MDGMessage::addNodeRemovedCallback(onNodeRemoved, "dependNode", nullptr, &s);
    if (s)
        g_sceneCallbacks.append(id);
    id = MDGMessage::addConnectionCallback(onConnection, nullptr, &s);
    if (s)
        g_sceneCallbacks.append(id);
    id = MDagMessage::addAllDagChangesCallback(onDagChange, nullptr, &s);
    if (s)
        g_sceneCallbacks.append(id);
    id = MDGMessage::addTimeChangeCallback(onTimeChange, nullptr, &s);
    if (s)
        g_sceneCallbacks.append(id);
    watchAll();
}

void stop()
{
    MMessage::removeCallbacks(g_nodeCallbacks);
    g_nodeCallbacks.clear();
    MMessage::removeCallbacks(g_sceneCallbacks);
    g_sceneCallbacks.clear();
    g_watched.clear();
    g_active = false;
    g_pending = None;
}

bool active() { return g_active; }
const MDagPath& camera() { return g_camera; }
void setLockGeometry(bool locked) { g_locked = locked; }

std::string takeGeometryCause()
{
    std::string c;
    c.swap(g_geometryCause);
    return c;
}
bool lockGeometry() { return g_locked; }

void takeDirtyMeshes(std::vector<MObjectHandle>& meshes, bool& otherGeometry)
{
    meshes.swap(g_dirtyMeshes);
    g_dirtyMeshes.clear();
    otherGeometry = g_otherGeometry;
    g_otherGeometry = false;
}

unsigned takeChanges()
{
    const unsigned c = g_pending;
    g_pending = None;
    return c;
}

void rewatch()
{
    if (g_active)
        watchAll();
}

} // namespace ipr
