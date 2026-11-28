#pragma once

// bvRenderGlobals: BrianVision's render settings (one per scene, shown in Render Settings).

#include <maya/MPxNode.h>
#include <maya/MTypeId.h>

class RenderGlobalsNode : public MPxNode
{
public:
    static void* creator() { return new RenderGlobalsNode(); }
    static MStatus initialize();

    static const MTypeId id;       // 0x001434E4, see NODE_IDS.csv
    static const MString typeName; // "bvRenderGlobals"
};
