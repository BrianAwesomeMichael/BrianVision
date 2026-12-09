#pragma once

// bvFur: procedural fur grown on a mesh (the core generator, bv/fur.h; docs/fur). A locator shape that sits under
// the mesh's transform, with the mesh's outMesh plugged into inMesh, so it moves and deforms with it. Every Fur
// node parameter is an attribute (names = the .fur.json keys, docs/fur/GROOM_SPEC.md). The viewport draws a share
// of the hairs as lines (Display %), or only the clump guides. Hair is generated when a render reads the scene.

#include "bv/fur.h"

#include <maya/MBoundingBox.h>
#include <maya/MPxDrawOverride.h>
#include <maya/MPxLocatorNode.h>
#include <maya/MTypeId.h>

#include <string>

class MFnDependencyNode;
class MPlug;
class MTime;

class FurNode : public MPxLocatorNode
{
public:
    static void* creator() { return new FurNode(); }
    static MStatus initialize();
    MStatus compute(const MPlug& plug, MDataBlock& data) override;
    bool isBounded() const override { return true; }
    MBoundingBox boundingBox() const override;

    static const MTypeId id;       // 0x00143502, see NODE_IDS.csv
    static const MString typeName; // "bvFur"
    static const MString classification;
    static const MString drawDbClassification;
    static MObject aInMesh, aStamp;

    MBoundingBox previewBox; // set by the viewport preview (the hairs' bounds)
    bool hasPreviewBox = false;
};

class FurDrawOverride : public MHWRender::MPxDrawOverride
{
public:
    static MHWRender::MPxDrawOverride* creator(const MObject& obj) { return new FurDrawOverride(obj); }
    explicit FurDrawOverride(const MObject& obj) : MHWRender::MPxDrawOverride(obj, nullptr, true) {}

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

namespace bvmaya
{
// The node's parameters and map files (maps resolved against the project). Also the non-generator settings.
struct FurNodeSettings
{
    bv::FurParams params;
    bv::FurMapPaths maps;
    std::string uvSet;     // empty = the mesh's current UV set
    int smoothLevels = 0;  // Maya smoothing of the surface before growing
    bool useRestFrame = true;
    double restFrame = 1.0;
    float displayPercent = 10.0f;
};
FurNodeSettings furSettings(const MFnDependencyNode& node);
// A Redshift GeoFur node read as our fur (measured mapping: see FurNode.cpp). Warnings for what isn't read.
FurNodeSettings geoFurSettings(const MFnDependencyNode& node, std::vector<std::string>& warnings);

// The mesh plugged into a bvFur's inMesh as a triangle mesh (object space; per-corner normals and the UV set,
// welded), optionally smoothed. at = null: now. False + error if there is no mesh.
bool furSurface(const MPlug& inMesh, const MTime* at, const std::string& uvSet, int smoothLevels, bv::Mesh& out,
                std::string& error);
} // namespace bvmaya
