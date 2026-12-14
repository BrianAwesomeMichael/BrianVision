#include "ClipGeometry.h"

#include <maya/MBoundingBox.h>
#include <maya/MDagPathArray.h>
#include <maya/MFloatArray.h>
#include <maya/MFnDependencyNode.h>
#include <maya/MFnMesh.h>
#include <maya/MFnMeshData.h>
#include <maya/MFnSet.h>
#include <maya/MItDag.h>
#include <maya/MItDependencyNodes.h>
#include <maya/MItMeshEdge.h>
#include <maya/MMeshIntersector.h>
#include <maya/MObjectArray.h>
#include <maya/MPlug.h>
#include <maya/MPointArray.h>
#include <maya/MSelectionList.h>

#include <algorithm>
#include <cmath>
#include <set>
#include <sstream>

namespace
{

std::vector<std::string> members(const MFnDependencyNode& rule, const char* input)
{
    MStatus status;
    const MPlug plug = rule.findPlug(input, true, &status);
    const MPlug source = status ? plug.source() : MPlug();
    std::vector<std::string> result;
    if (source.isNull() || !source.node().hasFn(MFn::kSet))
        return result;
    MSelectionList selection;
    MFnSet(source.node()).getMembers(selection, true);
    for (unsigned i = 0; i < selection.length(); ++i)
    {
        MDagPath path;
        if (selection.getDagPath(i, path))
            result.emplace_back(path.fullPathName().asChar());
    }
    return result;
}

bool contains(const std::vector<std::string>& roots, const MDagPath& path)
{
    const std::string name = path.fullPathName().asChar();
    return std::any_of(roots.begin(), roots.end(), [&](const std::string& root) {
        return name == root || (name.starts_with(root) && name[root.size()] == '|');
    });
}

MObject arnoldClipShader(const MDagPath& path)
{
    MObjectArray groups;
    MIntArray assignments;
    MFnMesh(path).getConnectedShaders(path.instanceNumber(), groups, assignments);
    if (groups.length() != 1)
        return MObject::kNullObj;
    MFnDependencyNode group(groups[0]);
    for (const char* attr : {"aiSurfaceShader", "surfaceShader"})
    {
        MStatus status;
        const MPlug plug = group.findPlug(attr, true, &status);
        const MPlug source = status ? plug.source() : MPlug();
        if (!source.isNull())
            return MFnDependencyNode(source.node()).typeName() == "aiClipGeo" ? source.node() : MObject::kNullObj;
    }
    return MObject::kNullObj;
}

bool hasArnoldTraceTag(const MDagPath& path, const std::string& tag)
{
    MStatus status;
    const MPlug plug = MFnDependencyNode(path.node()).findPlug("aiTraceSets", true, &status);
    if (!status)
        return false;
    std::string tags = plug.asString().asChar();
    std::replace(tags.begin(), tags.end(), ',', ' ');
    std::istringstream stream(tags);
    for (std::string word; stream >> word;)
        if (word == tag)
            return true;
    return false;
}

bool closedMesh(const MDagPath& path)
{
    MStatus status;
    MItMeshEdge edges(path, MObject::kNullObj, &status);
    if (!status || edges.isDone())
        return false;
    for (; !edges.isDone(); edges.next())
    {
        int faces = 0;
        if (!edges.numConnectedFaces(faces) || faces != 2)
            return false;
    }
    return true;
}

// Maya's polygon difference can return the cutter shell when there are no
// intersection edges and the receiver lies wholly inside a convex cutter.
bool fullyInsideConvex(const MFnMesh& cutter, const MPointArray& points, const MBoundingBox& receiver)
{
    MIntArray counts, indices;
    if (!cutter.getTriangles(counts, indices))
        return false;
    const MPoint lo = receiver.min(), hi = receiver.max();
    const MPoint center = lo + (hi - lo) * 0.5;
    const double tolerance = std::max(1e-8, (hi - lo).length() * 1e-7);
    for (unsigned i = 0; i + 2 < indices.length(); i += 3)
    {
        const MPoint& a = points[indices[i]];
        MVector n = (points[indices[i + 1]] - a) ^ (points[indices[i + 2]] - a);
        if (n.length() < tolerance * tolerance)
            continue;
        n.normalize();
        if ((center - a) * n > 0.0)
            n = -n;
        // The farthest corner in the direction of the outward normal.
        const MPoint corner(n.x > 0.0 ? hi.x : lo.x, n.y > 0.0 ? hi.y : lo.y, n.z > 0.0 ? hi.z : lo.z);
        if ((corner - a) * n > -tolerance)
            return false;
        for (unsigned vertex = 0; vertex < points.length(); ++vertex)
            if ((points[vertex] - a) * n > tolerance)
                return false; // The cutter isn't convex.
    }
    return indices.length() != 0;
}

// Preserve the UVs carried by the mesh operation. Interior faces without UVs receive
// a planar projection. Every face uses the material of the nearest original exterior.
bool transferCutMaterials(const MFnMesh& receiver, MFnMesh& result, MIntArray& materials)
{
    MObject original = receiver.object();
    MMeshIntersector closest;
    if (!closest.create(original))
        return false;
    const MBoundingBox bounds = receiver.boundingBox();
    const MPoint lo = bounds.min();
    const MVector span = bounds.max() - lo;
    const double tolerance = std::max(1e-7, span.length() * 1e-6);

    MFloatArray u, v;
    MIntArray uvCounts, uvIds, resultCounts, resultIds;
    result.getUVs(u, v);
    result.getAssignedUVs(uvCounts, uvIds);
    MIntArray faceCounts, verts, triCounts, triangles;
    MPointArray points;
    if (!result.getVertices(faceCounts, verts) || !result.getTriangles(triCounts, triangles) || !result.getPoints(points))
        return false;

    MIntArray newMaterials(faceCounts.length(), materials.length() ? materials[0] : -1);
    unsigned triStart = 0, vertexStart = 0, uvStart = 0;
    for (unsigned face = 0; face < faceCounts.length(); ++face)
    {
        const unsigned oldUvCount = face < uvCounts.length() ? unsigned(uvCounts[face]) : 0;
        const unsigned corners = unsigned(faceCounts[face]);
        bool cap = false;
        MVector normal;
        if (triCounts[face])
        {
            const MPoint& a = points[triangles[triStart]];
            const MPoint& b = points[triangles[triStart + 1]];
            const MPoint& c = points[triangles[triStart + 2]];
            const MPoint center = a + ((b - a) + (c - a)) / 3.0;
            normal = (b - a) ^ (c - a);
            MPointOnMesh hit;
            if (closest.getClosestPoint(center, hit))
            {
                const int sourceFace = hit.faceIndex();
                if (sourceFace >= 0 && unsigned(sourceFace) < materials.length())
                    newMaterials[face] = materials[sourceFace];
                cap = center.distanceTo(MPoint(hit.getPoint())) > tolerance;
            }
        }
        if (cap && oldUvCount != corners)
        {
            int n = 0;
            for (int axis = 1; axis < 3; ++axis)
                if (std::abs(normal[axis]) > std::abs(normal[n]))
                    n = axis;
            const int x = (n + 1) % 3, y = (n + 2) % 3;
            resultCounts.append(int(corners));
            for (unsigned k = 0; k < corners; ++k)
            {
                const MPoint& point = points[verts[vertexStart + k]];
                resultIds.append(int(u.length()));
                u.append(float((point[x] - lo[x]) / std::max(span[x], tolerance)));
                v.append(float((point[y] - lo[y]) / std::max(span[y], tolerance)));
            }
        }
        else
        {
            resultCounts.append(int(oldUvCount));
            for (unsigned k = 0; k < oldUvCount; ++k)
                resultIds.append(uvIds[uvStart + k]);
        }
        triStart += unsigned(triCounts[face]) * 3;
        vertexStart += corners;
        uvStart += oldUvCount;
    }
    if (u.length() && (!result.setUVs(u, v) || !result.assignUVs(resultCounts, resultIds)))
        return false;
    materials = newMaterials;
    return true;
}

} // namespace

void ClipGeometry::read()
{
    bool hasArnold = false;
    for (MItDependencyNodes nodes; !nodes.isDone(); nodes.next())
    {
        MFnDependencyNode node(nodes.thisNode());
        hasArnold = hasArnold || node.typeName() == "aiClipGeo";
        if (node.typeName() != "bvClipGeo" || !node.findPlug("enabled", true).asBool())
            continue;
        Rule rule;
        rule.receivers = members(node, "receivers");
        const auto cutters = members(node, "cutters");
        if (rule.receivers.empty() || cutters.empty())
            continue;
        rule.radius = std::max(0.0f, node.findPlug("edgeRadius", true).asFloat());
        std::set<std::string> seen;
        for (MItDag meshes(MItDag::kDepthFirst, MFn::kMesh); !meshes.isDone(); meshes.next())
        {
            MDagPathArray paths;
            if (!meshes.getAllPaths(paths))
                continue;
            for (unsigned i = 0; i < paths.length(); ++i)
                if (contains(cutters, paths[i]) && !MFnMesh(paths[i]).isIntermediateObject() &&
                    seen.insert(paths[i].fullPathName().asChar()).second)
                    rule.cutters.push_back(paths[i]);
        }
        if (!rule.cutters.empty())
            rules_.push_back(std::move(rule));
    }
    if (!hasArnold)
        return;
    std::set<std::string> seen;
    for (MItDag meshes(MItDag::kDepthFirst, MFn::kMesh); !meshes.isDone(); meshes.next())
    {
        MDagPathArray paths;
        if (!meshes.getAllPaths(paths))
            continue;
        for (unsigned i = 0; i < paths.length(); ++i)
        {
            const auto& path = paths[i];
            if (!path.isVisible() || MFnMesh(path).isIntermediateObject() ||
                !seen.insert(path.fullPathName().asChar()).second)
                continue;
            const MObject shader = arnoldClipShader(path);
            if (shader.isNull())
                continue;
            MFnDependencyNode node(shader);
            Rule rule;
            rule.arnold = true;
            rule.traceSet = node.findPlug("traceSet", true).asString().asChar();
            rule.inclusive = node.findPlug("inclusive", true).asBool();
            rule.cutters.push_back(path);
            rules_.push_back(std::move(rule));
        }
    }
}

bool ClipGeometry::isCutter(const MDagPath& path) const
{
    for (const Rule& rule : rules_)
        if (std::find(rule.cutters.begin(), rule.cutters.end(), path) != rule.cutters.end())
            return true;
    return false;
}

ClipGeometry::Result ClipGeometry::cut(const MDagPath& path, MIntArray& faceMaterials, std::vector<std::string>& warnings) const
{
    Result result;
    std::set<std::string> seen;
    const MMatrix toReceiver = path.inclusiveMatrixInverse();
    MFnMesh receiver(path);
    const MBoundingBox bounds = receiver.boundingBox();
    for (const Rule& rule : rules_)
    {
        const bool receiverMatches = rule.arnold
                                         ? rule.traceSet.empty() || hasArnoldTraceTag(path, rule.traceSet) == rule.inclusive
                                         : contains(rule.receivers, path);
        if (!receiverMatches)
            continue;
        for (const MDagPath& cutter : rule.cutters)
        {
            if (cutter == path || !seen.insert(cutter.fullPathName().asChar()).second)
                continue;
            MFnMesh source(cutter);
            const MMatrix relative = cutter.inclusiveMatrix() * toReceiver;
            MBoundingBox box = source.boundingBox();
            box.transformUsing(relative);
            if (!bounds.intersects(box))
                continue;
            if (!closedMesh(path) || !closedMesh(cutter))
            {
                warnings.push_back("Clip Geo requires closed meshes: " + std::string(path.partialPathName().asChar()) +
                                   " and " + cutter.partialPathName().asChar() + ".");
                continue;
            }
            MFnMeshData holder;
            MObject cutterData = holder.create();
            MFnMesh fn;
            MStatus status;
            MObject cutterMesh = fn.copy(cutter.node(), cutterData, &status);
            if (!status)
                continue;
            MPointArray points;
            source.getPoints(points);
            for (unsigned i = 0; i < points.length(); ++i)
                points[i] *= relative;
            if (box.contains(bounds.min()) && box.contains(bounds.max()) && fullyInsideConvex(source, points, bounds))
            {
                result.fullyCut = true;
                return result;
            }
            MFnMesh cutterCopy(cutterMesh);
            if (!cutterCopy.setPoints(points))
                continue;

            if (result.mesh.isNull())
            {
                result.data = holder.create();
                result.mesh = fn.copy(path.node(), result.data, &status);
                if (!status)
                    return {};
            }
            MObject newData = holder.create();
            MObject newMesh = fn.copy(result.mesh, newData, &status);
            if (!status)
                return {};
            MObjectArray inputs;
            inputs.append(result.mesh);
            inputs.append(cutterMesh);
            MFnMesh output(newMesh);
            if (!output.booleanOps(MFnMesh::kDifference, inputs))
            {
                warnings.push_back("Clip Geo couldn't cut " + std::string(path.partialPathName().asChar()) +
                                   " with " + cutter.partialPathName().asChar() + ".");
                continue;
            }
            result.data = newData;
            result.mesh = newMesh;
            result.radius = std::max(result.radius, rule.radius);
            if (output.numPolygons() == 0)
            {
                result.fullyCut = true;
                return result;
            }
        }
    }
    if (!result.mesh.isNull())
    {
        MFnMesh output(result.mesh);
        if (!transferCutMaterials(receiver, output, faceMaterials))
        {
            warnings.push_back("Clip Geo couldn't transfer materials on " + std::string(path.partialPathName().asChar()) + ".");
            return {};
        }
    }
    return result;
}
