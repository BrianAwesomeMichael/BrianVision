#include "PlacementNode.h"

#include <maya/MDagPath.h>
#include <maya/MDataBlock.h>
#include <maya/MDataHandle.h>
#include <maya/MFnDagNode.h>
#include <maya/MFnDependencyNode.h>
#include <maya/MFnDistanceManip.h>
#include <maya/MFnEnumAttribute.h>
#include <maya/MFnMatrixAttribute.h>
#include <maya/MPlugArray.h>
#include <maya/MFnNumericAttribute.h>
#include <maya/MFnNumericData.h>
#include <maya/MGlobal.h>
#include <maya/MManipData.h>
#include <maya/MMatrix.h>
#include <maya/MPlug.h>
#include <maya/MPointArray.h>
#include <maya/MUserData.h>
#include <maya/MDrawContext.h>
#include <maya/MUIDrawManager.h>
#include <maya/MHWGeometry.h>
#include <maya/MHWGeometryUtilities.h>
#include <maya/MBoundingBox.h>

#include <algorithm>
#include <cmath>

const MTypeId PlacementNode::id(0x0014351B);
const MString PlacementNode::typeName("bvPlacement");
const MString PlacementNode::drawDbClassification("drawdb/geometry/bvPlacement");
const MString PlacementNode::classification("drawdb/geometry/bvPlacement");
const MString PlacementDrawOverride::registrantId("BrianVisionPlacement");
const MTypeId PlacementManip::id(0x0014351C);
const MString PlacementManip::typeName("bvPlacementManip");

MObject PlacementNode::aExtentNeg, PlacementNode::aExtentPos, PlacementNode::aParentWorld, PlacementNode::aPlacementMatrix,
    PlacementNode::aBoxMatrix, PlacementNode::aShowUv, PlacementNode::aShape;

namespace
{

MObject extent(const char* name, const char* nice, const char* axes[3], double value)
{
    MFnNumericAttribute n;
    MObject kids[3];
    for (int k = 0; k < 3; ++k)
    {
        const MString child = MString(name) + axes[k];
        kids[k] = n.create(child, child, MFnNumericData::kDouble, value);
        n.setMin(0.0);
        n.setSoftMax(100.0);
        n.setKeyable(true);
    }
    MObject a = n.create(name, name, kids[0], kids[1], kids[2]);
    n.setNiceNameOverride(nice);
    n.setKeyable(true);
    n.setStorable(true);
    return a;
}

// The box in the shape's own space: corners lo .. hi (lo = -Extent -X..-Z, hi = Extent +X..+Z).
void boxOf(const MObject& node, MPoint& lo, MPoint& hi)
{
    MFnDependencyNode fn(node);
    const MPlug neg = fn.findPlug(PlacementNode::aExtentNeg, true), pos = fn.findPlug(PlacementNode::aExtentPos, true);
    lo = MPoint(-neg.child(0).asDouble(), -neg.child(1).asDouble(), -neg.child(2).asDouble());
    hi = MPoint(pos.child(0).asDouble(), pos.child(1).asDouble(), pos.child(2).asDouble());
}

// Box -1..1 space -> the shape's own space (Maya's row-vector convention: p * M).
MMatrix boxToLocal(const MPoint& lo, const MPoint& hi)
{
    MMatrix m;
    for (int k = 0; k < 3; ++k)
    {
        m[k][k] = std::max((hi[k] - lo[k]) * 0.5, 1e-6);
        m[3][k] = (hi[k] + lo[k]) * 0.5;
    }
    return m;
}

enum Shape
{
    ShapeAuto = 0,
    ShapePlane = 1,
    ShapeSphere = 2,
    ShapeCylinder = 3,
    ShapeBall = 4,
    ShapeBox = 5,
};

struct PlacementData : public MUserData
{
    PlacementData() = default;
    MPoint lo, hi;
    int shape = ShapeBox;
    bool showUv = true;
    bool active = false;
    MColor wire;
    unsigned depthPriority = 0;
};

} // namespace

MStatus PlacementNode::initialize()
{
    const char* pos[3] = {"X", "Y", "Z"};
    aExtentNeg = extent("extentNeg", "Extent -X -Y -Z (cm)", pos, 5.0);
    aExtentPos = extent("extentPos", "Extent +X +Y +Z (cm)", pos, 5.0);
    MFnMatrixAttribute mx;
    aParentWorld = mx.create("parentWorldMatrix", "parentWorldMatrix", MFnMatrixAttribute::kDouble);
    mx.setHidden(true);
    mx.setStorable(false);
    aPlacementMatrix = mx.create("placementMatrix", "placementMatrix", MFnMatrixAttribute::kDouble);
    mx.setWritable(false);
    mx.setStorable(false);
    mx.setNiceNameOverride("Placement Matrix (world to box)");
    aBoxMatrix = mx.create("boxMatrix", "boxMatrix", MFnMatrixAttribute::kDouble);
    mx.setWritable(false);
    mx.setStorable(false);
    MFnNumericAttribute n;
    aShowUv = n.create("showUV", "showUV", MFnNumericData::kBoolean, 1);
    n.setNiceNameOverride("Show U / V Directions");
    MFnEnumAttribute e;
    aShape = e.create("shape", "shape", 0);
    e.addField("Auto (from the projection)", ShapeAuto);
    e.addField("Plane", ShapePlane);
    e.addField("Sphere", ShapeSphere);
    e.addField("Cylinder", ShapeCylinder);
    e.addField("Ball", ShapeBall);
    e.addField("Box", ShapeBox);
    e.setStorable(true);
    for (MObject* a : {&aExtentNeg, &aExtentPos, &aParentWorld, &aPlacementMatrix, &aBoxMatrix, &aShowUv, &aShape})
        addAttribute(*a);
    for (MObject* out : {&aPlacementMatrix, &aBoxMatrix})
        for (MObject* in : {&aExtentNeg, &aExtentPos, &aParentWorld})
            attributeAffects(*in, *out);
    MPxManipContainer::addToManipConnectTable(const_cast<MTypeId&>(id));
    return MS::kSuccess;
}

// The shape to draw: the Shape setting, or for Auto what the first projection fed by placementMatrix does.
int PlacementNode::shapeOf(const MObject& node)
{
    MFnDependencyNode fn(node);
    const MPlug choice = fn.findPlug(aShape, true);
    const int set = choice.isNull() ? 0 : choice.asInt();
    if (set != ShapeAuto)
        return set;
    MPlugArray users;
    fn.findPlug(aPlacementMatrix, true).connectedTo(users, false, true);
    for (unsigned k = 0; k < users.length(); ++k)
    {
        MFnDependencyNode user(users[k].node());
        const MString type = user.typeName();
        MPlug proj = user.findPlug("proj_type", true); // BrianVision / Redshift UV Projection: 1 Planar .. 5 Cubic
        if (!proj.isNull())
        {
            const int t = proj.asInt();
            return t >= 1 && t <= 4 ? t : ShapeBox;
        }
        proj = user.findPlug("projType", true); // Maya projection: 1 planar, 2 spherical, 3 cylindrical, 4 ball, ...
        if (!proj.isNull())
        {
            const int t = proj.asInt();
            return t >= 1 && t <= 4 ? t : ShapeBox;
        }
        if (type.indexW("TriPlanar") >= 0 || type.indexW("triPlanar") >= 0)
            return ShapeBox;
    }
    return ShapeBox;
}

MStatus PlacementNode::compute(const MPlug& plug, MDataBlock& data)
{
    if (plug != aPlacementMatrix && plug != aBoxMatrix)
        return MS::kUnknownParameter;
    const double3& neg = data.inputValue(aExtentNeg).asDouble3();
    const double3& pos = data.inputValue(aExtentPos).asDouble3();
    const MMatrix world = data.inputValue(aParentWorld).asMatrix();
    const MMatrix box = boxToLocal(MPoint(-neg[0], -neg[1], -neg[2]), MPoint(pos[0], pos[1], pos[2])) * world;
    data.outputValue(aBoxMatrix).setMMatrix(box);
    data.outputValue(aPlacementMatrix).setMMatrix(box.inverse());
    data.setClean(aBoxMatrix);
    data.setClean(aPlacementMatrix);
    return MS::kSuccess;
}

MBoundingBox PlacementNode::boundingBox() const
{
    MPoint lo, hi;
    boxOf(thisMObject(), lo, hi);
    return MBoundingBox(lo, hi);
}

MBoundingBox PlacementDrawOverride::boundingBox(const MDagPath& objPath, const MDagPath&) const
{
    MPoint lo, hi;
    boxOf(objPath.node(), lo, hi);
    return MBoundingBox(lo, hi);
}

MUserData* PlacementDrawOverride::prepareForDraw(const MDagPath& objPath, const MDagPath&, const MHWRender::MFrameContext&,
                                                 MUserData* oldData)
{
    PlacementData* data = dynamic_cast<PlacementData*>(oldData);
    if (!data)
        data = new PlacementData();
    boxOf(objPath.node(), data->lo, data->hi);
    const MPlug uv = MFnDependencyNode(objPath.node()).findPlug(PlacementNode::aShowUv, true);
    data->showUv = uv.isNull() || uv.asBool();
    data->shape = PlacementNode::shapeOf(objPath.node());
    switch (MHWRender::MGeometryUtilities::displayStatus(objPath))
    {
    case MHWRender::kLead:
    case MHWRender::kActive:
    case MHWRender::kHilite:
    case MHWRender::kActiveComponent:
        data->active = true;
        data->wire = MHWRender::MGeometryUtilities::wireframeColor(objPath);
        data->depthPriority = MHWRender::MRenderItem::sActiveWireDepthPriority;
        break;
    default:
        data->active = false;
        data->wire = MColor(0.95f, 0.72f, 0.25f); // placements: warm amber when not selected
        data->depthPriority = MHWRender::MRenderItem::sDormantWireDepthPriority;
        break;
    }
    return data;
}

namespace
{
// An elliptical arc as line pieces: centre + a cos t + b sin t, t from t0 to t1 (radians).
void arc(MPointArray& out, const MPoint& c, const MVector& a, const MVector& b, double t0, double t1, int pieces = 48)
{
    for (int k = 0; k < pieces; ++k)
    {
        const double s0 = t0 + (t1 - t0) * k / pieces, s1 = t0 + (t1 - t0) * (k + 1) / pieces;
        out.append(c + a * std::cos(s0) + b * std::sin(s0));
        out.append(c + a * std::cos(s1) + b * std::sin(s1));
    }
}

// A labelled direction: a line (or the arc's last piece) with a small arrow head at its end and the letter past it.
void arrow(MHWRender::MUIDrawManager& draw, const MPoint& from, const MPoint& to, const MVector& side, const char* label)
{
    MVector d = to - from;
    const double len = d.length();
    if (len < 1e-9)
        return;
    d /= len;
    const double h = len * 0.25;
    MVector s = side;
    s.normalize();
    draw.line(from, to);
    draw.line(to, to - d * h + s * h * 0.5);
    draw.line(to, to - d * h - s * h * 0.5);
    draw.text(to + d * h * 0.6, label, MHWRender::MUIDrawManager::kLeft);
}
} // namespace

void PlacementDrawOverride::addUIDrawables(const MDagPath&, MHWRender::MUIDrawManager& draw, const MHWRender::MFrameContext&,
                                           const MUserData* userData)
{
    const PlacementData* d = dynamic_cast<const PlacementData*>(userData);
    if (!d)
        return;
    const MPoint lo = d->lo, hi = d->hi;
    const MPoint mid = (lo + hi) * 0.5;
    const MVector half = (hi - lo) * 0.5;
    const MVector ax(half.x, 0, 0), ay(0, half.y, 0), az(0, 0, half.z);
    auto corner = [&](int c) { return MPoint((c & 1) ? hi.x : lo.x, (c & 2) ? hi.y : lo.y, (c & 4) ? hi.z : lo.z); };
    const double size = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, 1e-3});
    const int shape = d->shape;
    const double pi = 3.14159265358979;
    const MColor axisColour[3] = {MColor(0.95f, 0.3f, 0.3f), MColor(0.4f, 0.9f, 0.35f), MColor(0.35f, 0.6f, 1.0f)};
    MColor faint = d->wire;
    faint.a = 0.35f;
    const MColor seam(1.0f, 0.95f, 0.55f);

    draw.beginDrawable();
    draw.setDepthPriority(d->depthPriority);
    draw.setLineStyle(MHWRender::MUIDrawManager::kSolid);

    MPointArray solid, dashed, seamLines;
    if (shape == ShapePlane)
    {
        // The image's rectangle (across X and Y, in the middle of the box's depth), its centre lines dashed, and a
        // dashed line along Z through the middle: the way the picture is thrown.
        const MPoint c0(lo.x, lo.y, mid.z), c1(hi.x, lo.y, mid.z), c2(hi.x, hi.y, mid.z), c3(lo.x, hi.y, mid.z);
        for (const auto& e : {std::make_pair(c0, c1), std::make_pair(c1, c2), std::make_pair(c2, c3), std::make_pair(c3, c0)})
        {
            solid.append(e.first);
            solid.append(e.second);
        }
        dashed.append(MPoint(lo.x, mid.y, mid.z));
        dashed.append(MPoint(hi.x, mid.y, mid.z));
        dashed.append(MPoint(mid.x, lo.y, mid.z));
        dashed.append(MPoint(mid.x, hi.y, mid.z));
        const double depth = std::max(half.x, half.y) * 0.4;
        dashed.append(mid - MVector(0, 0, depth));
        dashed.append(mid + MVector(0, 0, depth));
    }
    else if (shape == ShapeSphere || shape == ShapeBall)
    {
        arc(solid, mid, az, ax, 0, 2 * pi);  // equator
        arc(dashed, mid, ax, ay, 0, 2 * pi); // the side outline (XY)
        arc(dashed, mid, az, ay, 0, 2 * pi); // the front / back outline (YZ)
        if (shape == ShapeSphere)
            arc(seamLines, mid, -az, ay, -pi / 2, pi / 2); // the seam: where U wraps round, at the back
    }
    else if (shape == ShapeCylinder)
    {
        const MPoint bottom(mid.x, lo.y, mid.z), top(mid.x, hi.y, mid.z);
        arc(solid, bottom, az, ax, 0, 2 * pi);
        arc(solid, top, az, ax, 0, 2 * pi);
        arc(dashed, mid, az, ax, 0, 2 * pi);
        for (const MVector& side : {ax, -ax, az})
        {
            solid.append(bottom + side);
            solid.append(top + side);
        }
        seamLines.append(bottom - az);
        seamLines.append(top - az);
    }
    else
    {
        // Box (Tri-Planar, Cubic, 3D textures): edges and dashed centre lines on each face.
        const int edges[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
        for (const auto& e : edges)
        {
            solid.append(corner(e[0]));
            solid.append(corner(e[1]));
        }
        for (int axis = 0; axis < 3; ++axis)
            for (int side = 0; side < 2; ++side)
            {
                const double at = side ? hi[axis] : lo[axis];
                const int a = (axis + 1) % 3, b = (axis + 2) % 3;
                MPoint p0 = mid, p1 = mid, q0 = mid, q1 = mid;
                p0[axis] = p1[axis] = q0[axis] = q1[axis] = at;
                p0[a] = lo[a];
                p1[a] = hi[a];
                q0[b] = lo[b];
                q1[b] = hi[b];
                dashed.append(p0);
                dashed.append(p1);
                dashed.append(q0);
                dashed.append(q1);
            }
    }

    draw.setColor(d->wire);
    draw.setLineWidth(d->active ? 2.0f : 1.0f);
    if (solid.length())
        draw.mesh(MHWRender::MUIDrawManager::kLines, solid);
    if (seamLines.length())
    {
        draw.setColor(seam);
        draw.setLineWidth(d->active ? 3.0f : 2.0f);
        draw.mesh(MHWRender::MUIDrawManager::kLines, seamLines);
    }
    if (dashed.length())
    {
        draw.setColor(faint);
        draw.setLineWidth(1.0f);
        draw.setLineStyle(MHWRender::MUIDrawManager::kDashed);
        draw.mesh(MHWRender::MUIDrawManager::kLines, dashed);
        draw.setLineStyle(MHWRender::MUIDrawManager::kSolid);
    }

    // A grab dot on each side the handles move, coloured by axis (X red, Y green, Z blue; the + side brighter).
    draw.setPointSize(d->active ? 10.0f : 7.0f);
    for (int axis = 0; axis < 3; ++axis)
    {
        if (shape == ShapePlane && axis == 2)
            continue; // a plane has no depth to drag
        for (int side = 0; side < 2; ++side)
        {
            MPoint c = mid;
            c[axis] = side ? hi[axis] : lo[axis];
            MColor col = axisColour[axis];
            if (!side)
                col = MColor(col.r * 0.6f, col.g * 0.6f, col.b * 0.6f);
            draw.setColor(col);
            draw.point(c);
        }
    }

    // The pivot: a small three-axis cross.
    MPointArray cross;
    const double arm = size * 0.06;
    for (int axis = 0; axis < 3; ++axis)
    {
        MPoint a(0, 0, 0), b(0, 0, 0);
        a[axis] = -arm;
        b[axis] = arm;
        cross.append(a);
        cross.append(b);
    }
    draw.setColor(MColor(0.9f, 0.9f, 0.9f));
    draw.setLineWidth(1.0f);
    draw.mesh(MHWRender::MUIDrawManager::kLines, cross);

    // Which way the image runs.
    if (d->showUv)
    {
        draw.setLineWidth(2.0f);
        if (shape == ShapeSphere || shape == ShapeCylinder)
        {
            // U runs round from the front (+Z) towards +X; V runs up. Image middle (u 0.5) at the front.
            const MPoint base = shape == ShapeCylinder ? MPoint(mid.x, lo.y, mid.z) : mid;
            MPointArray uArc, vArc;
            arc(uArc, base, az, ax, 0, 0.6, 12);
            draw.setColor(axisColour[0]);
            draw.mesh(MHWRender::MUIDrawManager::kLines, uArc);
            const MPoint uEnd = base + az * std::cos(0.6) + ax * std::sin(0.6);
            const MPoint uPrev = base + az * std::cos(0.5) + ax * std::sin(0.5);
            arrow(draw, uPrev, uEnd, MVector(0, 1, 0), "U");
            draw.setColor(axisColour[1]);
            if (shape == ShapeCylinder)
                arrow(draw, base + az, base + az + MVector(0, half.y * 0.7, 0), ax, "V");
            else
            {
                arc(vArc, mid, az, ay, 0, 0.6, 12);
                draw.mesh(MHWRender::MUIDrawManager::kLines, vArc);
                arrow(draw, mid + az * std::cos(0.5) + ay * std::sin(0.5), mid + az * std::cos(0.6) + ay * std::sin(0.6), ax, "V");
            }
            draw.setColor(seam);
            draw.text(shape == ShapeCylinder ? MPoint(mid.x, hi.y, mid.z) - az : mid - az + ay * 0.5, "seam",
                      MHWRender::MUIDrawManager::kLeft);
        }
        else if (shape == ShapeBall)
        {
            // The image's middle is the front (+Z); its edge gathers at the back point.
            const MPoint front = mid + az, back = mid - az;
            draw.setColor(axisColour[0]);
            arrow(draw, front, front + MVector(half.x * 0.35, 0, 0), MVector(0, 1, 0), "U");
            draw.setColor(axisColour[1]);
            arrow(draw, front, front + MVector(0, half.y * 0.35, 0), MVector(1, 0, 0), "V");
            draw.setColor(seam);
            draw.setPointSize(d->active ? 9.0f : 6.0f);
            draw.point(front);
            draw.point(back);
            draw.text(back, "image edge", MHWRender::MUIDrawManager::kLeft);
        }
        else
        {
            // Planar (and each face of a box): U along X, V along Y, from the image's lower-left corner.
            const MPoint origin(lo.x, lo.y, shape == ShapePlane ? mid.z : hi.z);
            const double u = (hi.x - lo.x) * 0.35, v = (hi.y - lo.y) * 0.35;
            draw.setColor(axisColour[0]);
            arrow(draw, origin, origin + MVector(u, 0, 0), MVector(0, 1, 0), "U");
            draw.setColor(axisColour[1]);
            arrow(draw, origin, origin + MVector(0, v, 0), MVector(1, 0, 0), "V");
        }
    }
    draw.endDrawable();
}

// --- manipulator ----------------------------------------------------------------------------------------------

MStatus PlacementManip::createChildren()
{
    for (int k = 0; k < 6; ++k)
    {
        side_[k] = addDistanceManip(MString("side") + k, MString("extent") + k);
        MFnDistanceManip fn(side_[k]);
        fn.setDrawStart(false);
        fn.setDrawLine(false);
    }
    return MS::kSuccess;
}

MStatus PlacementManip::connectToDependNode(const MObject& node)
{
    MFnDagNode dag(node);
    dag.getPath(shape_);
    MFnDependencyNode fn(node);
    const MPlug pos = fn.findPlug(PlacementNode::aExtentPos, true), neg = fn.findPlug(PlacementNode::aExtentNeg, true);
    conversions_.clear();
    for (int k = 0; k < 6; ++k)
    {
        const int axis = k / 2;
        MPlug p = (k % 2 == 0 ? pos : neg).child(unsigned(axis));
        MFnDistanceManip dm(side_[k]);
        dm.connectToDistancePlug(p);
        const unsigned start = dm.startPointIndex(), dir = dm.directionIndex();
        conversions_[start] = {k, true};
        conversions_[dir] = {k, false};
        addPlugToManipConversionCallback(start, (plugToManipConversionCallback)&PlacementManip::convert);
        addPlugToManipConversionCallback(dir, (plugToManipConversionCallback)&PlacementManip::convert);
    }
    // A plane has no depth: its Z handles are hidden.
    const bool plane = PlacementNode::shapeOf(node) == ShapePlane;
    for (int k = 4; k < 6; ++k)
        MFnDistanceManip(side_[k]).setVisible(!plane);
    updateScaling();
    finishAddingManips();
    return MPxManipContainer::connectToDependNode(node);
}

// The handles measure in world units; the extents are in the box's own units: scale by the axis's world length.
void PlacementManip::updateScaling()
{
    if (!shape_.isValid())
        return;
    const MMatrix m = shape_.inclusiveMatrix();
    for (int k = 0; k < 6; ++k)
    {
        const int axis = k / 2;
        const double len = MVector(m[axis][0], m[axis][1], m[axis][2]).length();
        MFnDistanceManip(side_[k]).setScalingFactor(len > 1e-9 ? len : 1.0);
    }
}

MManipData PlacementManip::convert(unsigned index)
{
    MFnNumericData data;
    MObject obj = data.create(MFnNumericData::k3Double);
    const auto found = conversions_.find(index);
    if (found == conversions_.end() || !shape_.isValid())
    {
        data.setData(0.0, 0.0, 0.0);
        return MManipData(obj);
    }
    const MMatrix m = shape_.inclusiveMatrix();
    const int k = found->second.first, axis = k / 2;
    if (found->second.second)
        data.setData(m[3][0], m[3][1], m[3][2]); // start: the pivot
    else
    {
        MVector dir(m[axis][0], m[axis][1], m[axis][2]);
        dir.normalize();
        if (k % 2)
            dir = -dir;
        data.setData(dir.x, dir.y, dir.z);
    }
    return MManipData(obj);
}

MStatus PlacementManip::doPress()
{
    updateScaling();
    return MS::kUnknownParameter; // (let the handle do its own press)
}

MStatus PlacementManip::doRelease()
{
    // The pivot goes back to the middle of the box: the transform moves by the box's off-centre amount and both
    // extents of each axis become the half size (the box stays where it is). One undo step.
    if (shape_.isValid())
    {
        MPoint lo, hi;
        boxOf(shape_.node(), lo, hi);
        const MVector offset = MVector((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, (lo.z + hi.z) * 0.5);
        if (offset.length() > 1e-9)
        {
            const MVector world = offset * shape_.inclusiveMatrix();
            MDagPath parent = shape_;
            parent.pop();
            const MString shape = shape_.fullPathName(), xform = parent.fullPathName();
            const MVector half((hi.x - lo.x) * 0.5, (hi.y - lo.y) * 0.5, (hi.z - lo.z) * 0.5);
            MString cmd = "undoInfo -openChunk; move -r -ws ";
            cmd += world.x;
            cmd += " ";
            cmd += world.y;
            cmd += " ";
            cmd += world.z;
            cmd += " \"" + xform + "\"; ";
            for (const char* attr : {".extentNeg", ".extentPos"})
            {
                cmd += "setAttr \"" + shape + attr + "\" -type double3 ";
                cmd += half.x;
                cmd += " ";
                cmd += half.y;
                cmd += " ";
                cmd += half.z;
                cmd += "; ";
            }
            cmd += "undoInfo -closeChunk;";
            MGlobal::executeCommandOnIdle(cmd, true);
        }
    }
    return MS::kUnknownParameter;
}
