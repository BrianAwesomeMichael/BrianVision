#pragma once

// Builds a node's attributes from a table: name (also used as the short name, so saved scenes
// stay readable and stable), label, type, default, slider range and enum choices.
// Names follow Redshift's nodes wherever Redshift has the same setting.

#include <maya/MFnAttribute.h>
#include <maya/MFnEnumAttribute.h>
#include <maya/MFnMatrixAttribute.h>
#include <maya/MFnMessageAttribute.h>
#include <maya/MFnNumericAttribute.h>
#include <maya/MFnStringData.h>
#include <maya/MFnTypedAttribute.h>
#include <maya/MRampAttribute.h>
#include <maya/MString.h>
#include <maya/MStringArray.h>

#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

enum class AttrKind
{
    Color,
    Float,
    Int,
    Bool,
    Enum,
    String,
    Filename,
    Vector, // a direction input: bump inputs take a bump node's outNormal
    Float2, // two floats (Redshift's repeats, uv ranges); children <name>0, <name>1
    Message,
    ColorRamp, // Maya colour ramp (<name>[i].<name>_Position / _Color / _Interp), black at 0 to white at 1 by default
    Float3,    // three floats with children <name>0, <name>1, <name>2 (Redshift's coord_scale etc.)
    Matrix,    // a 4x4 matrix input (a placement node's worldInverseMatrix plugs in)
    Curve      // Maya value curve (<name>[i].<name>_Position / _FloatValue / _Interp); new nodes get x at 0 -> y at 1
};

struct AttrDef
{
    const char* name;
    const char* label;
    AttrKind kind;
    float x = 0, y = 0, z = 0; // default (colour/vector), or x = default value
    float softMin = 0, softMax = 1;
    const char* enumFields = nullptr; // "Area:Point:Spot" (0, 1, 2) or "From Tangent Channel=1:None=2"
};

// add: the node class's addAttribute (protected in MPxNode, so passed in as a lambda).
// created: told about each attribute made (to keep the ones the node needs).
inline MStatus createAttributes(const AttrDef* defs, size_t count, const std::function<MStatus(const MObject&)>& add,
                                const std::function<void(const char*, const MObject&)>& created = {})
{
    MFnNumericAttribute n;
    MFnEnumAttribute e;
    MFnTypedAttribute t;
    MFnMessageAttribute m;
    for (size_t i = 0; i < count; ++i)
    {
        const AttrDef& d = defs[i];
        MStatus s;
        MObject a;
        switch (d.kind)
        {
        case AttrKind::Color:
            a = n.createColor(d.name, d.name, &s);
            n.setDefault(d.x, d.y, d.z);
            break;
        case AttrKind::Float:
            a = n.create(d.name, d.name, MFnNumericData::kFloat, d.x, &s);
            n.setSoftMin(d.softMin);
            n.setSoftMax(d.softMax);
            break;
        case AttrKind::Int:
            a = n.create(d.name, d.name, MFnNumericData::kInt, d.x, &s);
            n.setSoftMin(d.softMin);
            n.setSoftMax(d.softMax);
            break;
        case AttrKind::Bool:
            a = n.create(d.name, d.name, MFnNumericData::kBoolean, d.x, &s);
            break;
        case AttrKind::Vector:
            a = n.createPoint(d.name, d.name, &s);
            if (s)
                n.setDefault(d.x, d.y, d.z);
            break;
        case AttrKind::Float2:
        {
            const MString c0 = MString(d.name) + "0", c1 = MString(d.name) + "1";
            MObject x = n.create(c0, c0, MFnNumericData::kFloat, d.x, &s);
            MObject y = n.create(c1, c1, MFnNumericData::kFloat, d.y, &s);
            a = n.create(d.name, d.name, x, y, MObject::kNullObj, &s);
            break;
        }
        case AttrKind::Float3:
        {
            const MString c0 = MString(d.name) + "0", c1 = MString(d.name) + "1", c2 = MString(d.name) + "2";
            MObject x = n.create(c0, c0, MFnNumericData::kFloat, d.x, &s);
            MObject y = n.create(c1, c1, MFnNumericData::kFloat, d.y, &s);
            MObject z = n.create(c2, c2, MFnNumericData::kFloat, d.z, &s);
            a = n.create(d.name, d.name, x, y, z, &s);
            break;
        }
        case AttrKind::Enum:
        {
            a = e.create(d.name, d.name, short(d.x), &s);
            MStringArray fields;
            MString(d.enumFields).split(':', fields);
            short next = 0;
            for (unsigned k = 0; k < fields.length(); ++k)
            {
                MStringArray parts;
                fields[k].split('=', parts);
                const short index = parts.length() > 1 ? short(std::atoi(parts[1].asChar())) : next;
                e.addField(parts[0], index);
                next = short(index + 1);
            }
            break;
        }
        case AttrKind::String:
        case AttrKind::Filename:
        {
            MFnStringData empty;
            a = t.create(d.name, d.name, MFnData::kString, empty.create(""), &s);
            if (d.kind == AttrKind::Filename)
                t.setUsedAsFilename(true);
            break;
        }
        case AttrKind::Message:
            a = m.create(d.name, d.name, &s);
            break;
        case AttrKind::ColorRamp:
            a = MRampAttribute::createColorRamp(d.name, d.name, &s);
            break;
        case AttrKind::Curve:
            a = MRampAttribute::createCurveRamp(d.name, d.name, &s);
            break;
        case AttrKind::Matrix:
        {
            MFnMatrixAttribute mx;
            a = mx.create(d.name, d.name, MFnMatrixAttribute::kDouble, &s);
            break;
        }
        }
        if (!s)
            return s;
        MFnAttribute fn(a);
        fn.setNiceNameOverride(d.label);
        fn.setStorable(true);
        fn.setReadable(true);
        fn.setWritable(true);
        if (d.kind != AttrKind::String && d.kind != AttrKind::Filename && d.kind != AttrKind::Message && d.kind != AttrKind::ColorRamp &&
            d.kind != AttrKind::Curve && d.kind != AttrKind::Matrix)
            fn.setKeyable(true);
        s = add(a);
        if (!s)
            return s;
        if (created)
            created(d.name, a);
    }
    return MS::kSuccess;
}
