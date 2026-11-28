#pragma once

// bvObjectSettings: a set whose members (objects or whole groups) get its per-object render
// settings: tessellation and displacement, visibility, matte, motion vectors, particle instancing.
// Attribute names are Redshift's (its Mesh Parameters, Visibility and Matte Parameters sets),
// with an override switch per section so one set can change just visibility, say.
//
// Where an object isn't in such a set, SceneTranslator reads, in this order: BrianVision
// attributes on the object (bv..., added by bvAddObjectAttributes), Redshift's (rs...), Arnold's
// (ai...), then Maya's own (Primary Visibility, Casts Shadows, smooth mesh preview...).

#include <maya/MPxObjectSet.h>
#include <maya/MTypeId.h>

class ObjectSettingsNode : public MPxObjectSet
{
public:
    static void* creator() { return new ObjectSettingsNode(); }
    static MStatus initialize();

    static const MTypeId id;       // 0x001434FC, see NODE_IDS.csv
    static const MString typeName; // "bvObjectSettings"
};
