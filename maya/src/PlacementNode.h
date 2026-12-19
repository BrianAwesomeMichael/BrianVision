#pragma once

// bvPlacement: a 3D placement box for projections (BrianVision's UV Projection and Tri-Planar, and anything that takes
// a place3dTexture's worldInverseMatrix: Maya's projection / 3D textures, Arnold's UV Projection). A locator under an
// ordinary transform: move / rotate the transform; each side of the box is its own distance from the pivot (Extent -X
// .. +Z), so a side can be dragged out without the other moving. Outputs:
//   placementMatrix: world -> the box's -1..1 space (what place3dTexture.worldInverseMatrix gives);
//   boxMatrix: the box's -1..1 space -> world.
// The transform's worldMatrix[0] plugs into parentWorldMatrix (made so by bvCreatePlacement).
//
// bvPlacementManip (Show Manipulator Tool, T): a handle on each side; dragging moves that side only. When the drag ends
// the pivot moves back to the middle of the box (one undo step).
//
// Shape (drawing only): Plane / Sphere / Cylinder / Ball / Box, or Auto = what the connected projection does (UV
// Projection's type, Maya projection's type; Tri-Planar and 3D textures: Box).

#include <maya/MPxDrawOverride.h>
#include <maya/MPxLocatorNode.h>
#include <maya/MPxManipContainer.h>
#include <maya/MTypeId.h>

#include <map>

class PlacementNode : public MPxLocatorNode
{
public:
    static void* creator() { return new PlacementNode(); }
    static MStatus initialize();
    MStatus compute(const MPlug& plug, MDataBlock& data) override;
    bool isBounded() const override { return true; }
    MBoundingBox boundingBox() const override;

    static const MTypeId id;       // 0x0014351B, see NODE_IDS.csv
    static const MString typeName; // "bvPlacement"
    static const MString classification;
    static const MString drawDbClassification;
    static MObject aExtentNeg, aExtentPos, aParentWorld, aPlacementMatrix, aBoxMatrix, aShowUv, aShape;

    // Shape: 0 Auto (from what the placement drives), 1 Plane, 2 Sphere, 3 Cylinder, 4 Ball, 5 Box (= UV Projection's
    // Planar..Ball numbers; Cubic and Tri-Planar draw as Box). Drawing and handles only: the matrix is the same.
    static int shapeOf(const MObject& node);
};

class PlacementDrawOverride : public MHWRender::MPxDrawOverride
{
public:
    static MHWRender::MPxDrawOverride* creator(const MObject& obj) { return new PlacementDrawOverride(obj); }
    explicit PlacementDrawOverride(const MObject& obj) : MHWRender::MPxDrawOverride(obj, nullptr, true) {}

    MHWRender::DrawAPI supportedDrawAPIs() const override { return MHWRender::kAllDevices; }
    bool isBounded(const MDagPath&, const MDagPath&) const override { return true; }
    MBoundingBox boundingBox(const MDagPath& objPath, const MDagPath& cameraPath) const override;
    MUserData* prepareForDraw(const MDagPath& objPath, const MDagPath& cameraPath,
                              const MHWRender::MFrameContext& frameContext, MUserData* oldData) override;
    bool hasUIDrawables() const override { return true; }
    void addUIDrawables(const MDagPath& objPath, MHWRender::MUIDrawManager& drawManager,
                        const MHWRender::MFrameContext& frameContext, const MUserData* data) override;

    static const MString registrantId;
};

class PlacementManip : public MPxManipContainer
{
public:
    static void* creator() { return new PlacementManip(); }
    static MStatus initialize() { return MPxManipContainer::initialize(); }
    MStatus createChildren() override;
    MStatus connectToDependNode(const MObject& node) override;
    MStatus doPress() override;
    MStatus doRelease() override;

    MManipData convert(unsigned index);

    static const MTypeId id;       // 0x0014351C, see NODE_IDS.csv
    static const MString typeName; // "bvPlacementManip" (Maya finds it by the locator's name + "Manip")

private:
    void updateScaling();
    MDagPath side_[6]; // +X, -X, +Y, -Y, +Z, -Z
    MDagPath shape_;
    std::map<unsigned, std::pair<int, bool>> conversions_; // manip value index -> (side, true = start point)
};
