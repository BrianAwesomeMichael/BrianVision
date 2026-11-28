#pragma once

// BrianVision's light nodes, named and laid out like Redshift's:
//   bvPhysicalLight  area (rectangle, disc, sphere...), point, spot or directional: one node, a
//                    Light Type menu (Redshift Physical Light)
//   bvDomeLight      light from all around: a colour or an HDRI (Redshift Dome Light). Turn it
//                    with its transform (rotate Y), as in Redshift.
// Both draw in the viewport (LightDrawOverride) and show in the Hypershade's Lights.

#include <maya/MPxDrawOverride.h>
#include <maya/MPxLocatorNode.h>
#include <maya/MTypeId.h>

class DomeLightNode : public MPxLocatorNode
{
public:
    static void* creator() { return new DomeLightNode(); }
    static MStatus initialize();
    bool isBounded() const override { return true; }
    MBoundingBox boundingBox() const override;

    static const MTypeId id;       // 0x001434E3, see NODE_IDS.csv
    static const MString typeName; // "bvDomeLight"
    static const MString classification;
    static const MString drawDbClassification;
};

class PhysicalLightNode : public MPxLocatorNode
{
public:
    static void* creator() { return new PhysicalLightNode(); }
    static MStatus initialize();
    bool isBounded() const override { return true; }
    MBoundingBox boundingBox() const override;

    static const MTypeId id;       // 0x001434E5, see NODE_IDS.csv
    static const MString typeName; // "bvPhysicalLight"
    static const MString classification;
    static const MString drawDbClassification;
};

// Viewport 2.0 drawing for both: rectangle/disc/sphere/cylinder with a direction line, point
// star, spot cone, directional arrows, dome sphere. Wireframe in Maya's light colours.
class LightDrawOverride : public MHWRender::MPxDrawOverride
{
public:
    static MHWRender::MPxDrawOverride* creator(const MObject& obj) { return new LightDrawOverride(obj); }
    explicit LightDrawOverride(const MObject& obj) : MHWRender::MPxDrawOverride(obj, nullptr, true) {}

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
