#pragma once

// bvVolumeShape: an OpenVDB file in the scene, with Redshift Volume Shape's attribute names (fileName,
// useFrameExtension, frameExtension, frameOffset, velocityGridX/Y/Z, gridNames, displayMode). A locator (Maya
// can't put it in a shading group): its shader, a bvVolume, plugs into volumeShader. Drawn in the viewport as the
// box around its grids (read from the file's metadata, cached per file).

#include <maya/MPxDrawOverride.h>
#include <maya/MPxLocatorNode.h>
#include <maya/MTypeId.h>

#include <string>

class MFnDependencyNode;

class VolumeShapeNode : public MPxLocatorNode
{
public:
    static void* creator() { return new VolumeShapeNode(); }
    static MStatus initialize();
    MStatus compute(const MPlug& plug, MDataBlock& data) override;
    bool isBounded() const override { return true; }
    MBoundingBox boundingBox() const override;

    static const MTypeId id;       // 0x00143500, see NODE_IDS.csv
    static const MString typeName; // "bvVolumeShape"
    static const MString classification;
    static const MString drawDbClassification;
    static MObject aFileName, aUseFrameExtension, aFrameExtension, aFrameOffset, aGridNames;
};

class VolumeDrawOverride : public MHWRender::MPxDrawOverride
{
public:
    static MHWRender::MPxDrawOverride* creator(const MObject& obj) { return new VolumeDrawOverride(obj); }
    explicit VolumeDrawOverride(const MObject& obj) : MHWRender::MPxDrawOverride(obj, nullptr, true) {}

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

// The OpenVDB file a volume shape (ours or Redshift's: the same attribute names) reads now: '#'s replaced by the
// frame number (Image Number with Use Image Sequence, else the current frame; plus Frame Offset), padded to the
// number of '#'s, resolved against the project like Maya's file nodes.
std::string volumeFileNow(const MFnDependencyNode& shape);
