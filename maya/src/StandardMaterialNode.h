#pragma once

// bvStandardMaterial: the BrianVision Standard Material as a Maya shading node.
// Attribute names follow Redshift's Standard Material (base_color, refl_roughness, ms_amount...),
// so the team sees familiar names and the translator can also read Redshift materials by name.

#include <maya/MPxNode.h>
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

// Its Viewport 2.0 look: MaterialViewOverride (ViewportLook.h).
