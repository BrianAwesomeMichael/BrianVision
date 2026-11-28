#pragma once

// bvStandardMaterial: the BrianVision Standard Material as a Maya shading node.
// Attribute names follow Redshift's Standard Material (base_color, refl_roughness, ms_amount...),
// so the team sees familiar names and the translator can also read Redshift materials by name.

#include <maya/MPxNode.h>
#include <maya/MPxSurfaceShadingNodeOverride.h>
#include <maya/MTypeId.h>

class StandardMaterialNode : public MPxNode
{
public:
    static void* creator() { return new StandardMaterialNode(); }
    static MStatus initialize();
    MStatus compute(const MPlug& plug, MDataBlock& data) override;

    static const MTypeId id;          // 0x001434E2, see NODE_IDS.csv
    static const MString typeName;    // "bvStandardMaterial"
    static const MString classification;
    static const MString drawDbClassification;

    static MObject aBaseColor;
    static MObject aOutColor;
};

// Viewport 2.0: draws the material with Maya's own OpenPBR viewport shader (the one Maya 2026's
// openPBRSurface uses), fed from our attributes, so roughness, metal, coat, sheen and glass show.
// Falls back to Maya's Lambert (base colour only) if that shader is missing, or when the
// environment variable BV_VIEWPORT_LAMBERT=1 is set.
class StandardMaterialOverride : public MHWRender::MPxSurfaceShadingNodeOverride
{
public:
    static MHWRender::MPxSurfaceShadingNodeOverride* creator(const MObject& obj)
    {
        return new StandardMaterialOverride(obj);
    }
    explicit StandardMaterialOverride(const MObject& obj);

    MHWRender::DrawAPI supportedDrawAPIs() const override { return MHWRender::kAllDevices; }
    MString fragmentName() const override;
    void getCustomMappings(MHWRender::MAttributeParameterMappingList& mappings) override;
    MString primaryColorParameter() const override;

    static const MString registrantId;

private:
    bool openPbr_ = false;
};
