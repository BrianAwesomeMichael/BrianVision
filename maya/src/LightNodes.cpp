#include "LightNodes.h"

#include "AttrTable.h"

#include <maya/MColor.h>
#include <maya/MDrawContext.h>
#include <maya/MFnDependencyNode.h>
#include <maya/MHWGeometryUtilities.h>
#include <maya/MPlug.h>
#include <maya/MPointArray.h>
#include <maya/MUIDrawManager.h>
#include <maya/MUserData.h>

#include <algorithm>
#include <cmath>

const MTypeId DomeLightNode::id(0x001434E3);
const MString DomeLightNode::typeName("bvDomeLight");
const MString DomeLightNode::drawDbClassification("drawdb/geometry/light/bvDomeLight");
const MString DomeLightNode::classification(
    "drawdb/geometry/light/bvDomeLight:light:rendernode/brianvision/light");

const MTypeId PhysicalLightNode::id(0x001434E5);
const MString PhysicalLightNode::typeName("bvPhysicalLight");
const MString PhysicalLightNode::drawDbClassification("drawdb/geometry/light/bvPhysicalLight");
const MString PhysicalLightNode::classification(
    "drawdb/geometry/light/bvPhysicalLight:light:rendernode/brianvision/light");

const MString LightDrawOverride::registrantId("BrianVisionLights");

namespace
{

using K = AttrKind;
constexpr double kPi = 3.14159265358979323846;
constexpr float kDomeRadius = 50.0f; // drawn size (cm) at locator scale 1

// Settings every Redshift light has (Shadow, Light Group, Contribution, Caustics...).
// Names, defaults and ranges from Redshift 2026's nodes.
#define BV_COMMON_LIGHT_ATTRS(cameraDefault)                                                                         \
    {"shadow", "Cast Shadow", K::Bool, 1}, {"shadowTransparency", "Transparency", K::Float, 0, 0, 0, 0, 1},          \
        {"aovLightGroup", "AOV Light Group", K::String},                                                             \
        {"affectsDiffuse", "Affects Diffuse", K::Bool, 1}, {"affectsSpecular", "Affects Specular", K::Bool, 1},      \
        {"matteShadowIlluminator", "Matte Shadow Illuminator", K::Bool, 0},                                          \
        {"affectedByRefraction", "Affected by Refraction", K::Enum, 1, 0, 0, 0, 0, "Never:Auto:Always"},              \
        {"indirectMaxTraceDepth", "GI Max Trace Depth", K::Int, 255, 0, 0, 0, 255},                                   \
        {"cameraRayContributionScale", "Camera", K::Float, cameraDefault, 0, 0, 0, 1},                               \
        {"diffuseRayContributionScale", "Diffuse", K::Float, 1, 0, 0, 0, 1},                                         \
        {"reflectionRayContributionScale", "Reflection", K::Float, 1, 0, 0, 0, 1},                                   \
        {"glossyRayContributionScale", "Glossy", K::Float, 1, 0, 0, 0, 1},                                           \
        {"transmissionRayContributionScale", "Transmission", K::Float, 1, 0, 0, 0, 1},                               \
        {"singleScatteringRayContributionScale", "Single Scattering", K::Float, 1, 0, 0, 0, 1},                      \
        {"multipleScatteringRayContributionScale", "Multiple Scattering", K::Float, 1, 0, 0, 0, 1},                  \
        {"indirectRayContributionScale", "Global Illumination", K::Float, 1, 0, 0, 0, 1},                            \
        {"volumeRayContributionScale", "Volume", K::Float, 1, 0, 0, 0, 1},                                           \
        {"volumeNumSamples", "Volume Samples", K::Int, 16, 0, 0, 1, 512},                                            \
        {"causticsMode", "Caustics Casting", K::Enum, 1, 0, 0, 0, 0, "Off:Render Settings:On"},                       \
        {"causticsOverrideAffectedByRefraction", "Override Refraction Shadows", K::Bool, 1},                          \
        {"photonIntensityMultiplierCaustics", "Intensity", K::Float, 1, 0, 0, 0, 10},                                \
        {"numCausticPhotonsMultiplier", "Photons Multiplier", K::Float, 1, 0, 0, 0, 10},                             \
        {"locatorScale", "Locator Scale", K::Float, 1, 0, 0, 0, 10}

const AttrDef kPhysicalAttrs[] = {
    {"on", "On", K::Bool, 1},
    {"lightType", "Light Type", K::Enum, 0, 0, 0, 0, 0, "Area:Point:Spot:Directional"},
    // Intensity
    {"intensity", "Intensity", K::Float, 100, 0, 0, 0, 1000},
    {"exposure", "Exposure (EV)", K::Float, 0, 0, 0, -10, 10},
    {"unitsType", "Units", K::Enum, 0, 0, 0, 0, 0,
     "Image:Luminous Power (lm):Luminance (cd/m^2):Radiant Power (W):Radiance (W/sr/m^2)"},
    {"lumensperwatt", "Luminous Efficacy (lm/w)", K::Float, 17, 0, 0, 0, 20},
    {"decayType", "Decay", K::Enum, 0, 0, 0, 0, 0, "Inverse-square:None:Linear"},
    {"falloffStart", "Start", K::Float, 0, 0, 0, 0, 100},
    {"falloffStop", "Stop", K::Float, 100, 0, 0, 0, 100},
    // Color
    {"colorMode", "Mode", K::Enum, 0, 0, 0, 0, 0, "Color:Temperature:Temperature And Color"},
    {"color", "Color", K::Color, 1, 1, 1},
    {"temperature", "Temperature", K::Float, 6500, 0, 0, 1667, 10000},
    // Shape
    {"areaShape", "Area Shape", K::Enum, 0, 0, 0, 0, 0, "Rectangle:Disc:Sphere:Cylinder:Mesh"},
    {"areaShapeObject", "Mesh", K::Message},
    {"areaSpread", "Spread", K::Float, 1, 0, 0, 0, 1},
    {"areaBlocksRays", "Blocks Rays", K::Bool, 0},
    {"areaVisibleInRender", "Visible", K::Bool, 0},
    {"areaBidirectional", "Bi-Directional", K::Bool, 0},
    // Photon caustics (Redshift's Caustics section of a light)
    {"emitCausticPhotons", "Caustic Photons", K::Bool, 0},
    {"numCausticPhotons", "Photons", K::Int, 100000, 0, 0, 1000, 1000000},
    {"normalize", "Normalize Intensity", K::Bool, 0},
    {"areaSamples", "Samples", K::Int, 16, 0, 0, 1, 512},
    // Spot
    {"spotConeAngle", "Cone Angle", K::Float, 40, 0, 0, 0.1f, 179.9f},
    {"spotConeFalloffAngle", "Fall-off Angle", K::Float, 5, 0, 0, 0, 180},
    {"spotConeFalloffCurve", "Fall-off Curve", K::Float, 1, 0, 0, 0, 10},
    // Opacity, shadow softness
    {"opacity", "Opacity", K::Float, 1, 0, 0, 0, 1},
    {"SAMPLINGOVERRIDES_shadowSamplesScale", "Softness", K::Float, 0, 0, 0, 0, 2},
    {"SAMPLINGOVERRIDES_numShadowSamples", "Shadow Samples", K::Int, 8, 0, 0, 1, 256},
    {"softnessAffectsGobo", "Softness Affects Gobo", K::Bool, 0},
    BV_COMMON_LIGHT_ATTRS(0),
};

const AttrDef kDomeAttrs[] = {
    {"on", "On", K::Bool, 1},
    // General
    {"multiplier", "Intensity", K::Float, 1, 0, 0, 0, 2},
    {"exposure0", "Exposure (EV)", K::Float, 0, 0, 0, -8, 8},
    {"color", "Color", K::Color, 1, 1, 1},
    {"tex0_colorSpace", "Color Space", K::String},
    {"tex0", "Texture", K::Filename},
    {"envType", "Texture Type", K::Enum, 0, 0, 0, 0, 0, "Spherical:Hemispherical:Mirror Ball:Angular"},
    {"flipHorizontal", "Flip Horizontal", K::Bool, 0},
    {"useFrameExtension", "Use Image Sequence", K::Bool, 0},
    {"frameExtension", "Image Number", K::Int, 1, 0, 0, 0, 1000},
    {"frameOffset", "Frame Offset", K::Int, 0, 0, 0, -1000, 1000},
    {"hue0", "Hue", K::Float, 0, 0, 0, 0, 360},
    {"saturation0", "Saturation", K::Float, 100, 0, 0, 0, 100},
    {"tex0_gamma", "Gamma", K::Float, 1, 0, 0, 0, 2.4f},
    {"samples", "Samples", K::Int, 64, 0, 0, 1, 512},
    // Preview
    {"viewportVisibility", "Visibility", K::Enum, 10, 0, 0, 0, 0, "On:Off:Shaded Only=10"},
    {"viewportResolution", "Resolution", K::Enum, 1024, 0, 0, 0, 0, "512=512:1024=1024:2048=2048:4096=4096:8192=8192"},
    {"viewportExposure", "Exposure", K::Float, 0, 0, 0, -8, 8},
    // Environment
    {"background_enable", "Background", K::Bool, 1},
    {"alphaReplaceEnable", "Replace Alpha Channel", K::Bool, 0},
    {"alphaReplaceValue", "Alpha", K::Float, 0, 0, 0, 0, 1},
    // Photon caustics (BrianVision's own: Redshift's dome doesn't fire photons). A dome spreads its focused light
    // thinly: it needs many photons or a wider Blur Radius (Render Settings > Caustics).
    {"emitCausticPhotons", "Caustic Photons", K::Bool, 0},
    {"numCausticPhotons", "Photons", K::Int, 1000000, 0, 0, 1000, 16000000},
    // Back-plate
    {"backPlateEnabled", "Enabled", K::Bool, 0},
    {"tex1", "Map", K::Filename},
    {"tex1_colorSpace", "Color Space", K::String},
    {"tex1_gamma", "Gamma", K::Float, 1, 0, 0, 0, 2.4f},
    {"exposure1", "Exposure", K::Float, 0, 0, 0, -8, 8},
    {"hue1", "Hue", K::Float, 0, 0, 0, 0, 360},
    {"saturation1", "Saturation", K::Float, 100, 0, 0, 0, 100},
    {"backPlateAspect", "Aspect Ratio", K::Enum, 0, 0, 0, 0, 0, "Texture:Render"},
    {"applyExposureCompensation", "Camera Exposure Compensation", K::Bool, 0},
    {"useFrameExtension1", "Use Image Sequence", K::Bool, 0},
    {"frameExtension1", "Image Number", K::Int, 1, 0, 0, 0, 1000},
    {"frameOffset1", "Frame Offset", K::Int, 0, 0, 0, -1000, 1000},
    BV_COMMON_LIGHT_ATTRS(1),
};

float plugFloat(const MObject& node, const char* name, float fallback)
{
    MStatus s;
    const MPlug p = MFnDependencyNode(node).findPlug(name, true, &s);
    return s ? p.asFloat() : fallback;
}

int plugInt(const MObject& node, const char* name, int fallback)
{
    MStatus s;
    const MPlug p = MFnDependencyNode(node).findPlug(name, true, &s);
    return s ? p.asInt() : fallback;
}

// --- shapes, in the light's own space (Maya applies its transform) ---------------------------

void line(MPointArray& out, MPoint a, MPoint b)
{
    out.append(a);
    out.append(b);
}

// A circle of radius r around `centre`, in the plane spanned by axes u and v.
void circle(MPointArray& out, MPoint centre, MVector u, MVector v, double r, int segments = 48)
{
    for (int i = 0; i < segments; ++i)
    {
        const double a0 = 2 * kPi * i / segments, a1 = 2 * kPi * (i + 1) / segments;
        line(out, centre + (u * std::cos(a0) + v * std::sin(a0)) * r, centre + (u * std::cos(a1) + v * std::sin(a1)) * r);
    }
}

void arrow(MPointArray& out, MPoint from, MPoint to, double head)
{
    line(out, from, to);
    const MVector d = (to - from).normal();
    MVector side = (d ^ MVector(0, 1, 0));
    if (side.length() < 1e-3)
        side = d ^ MVector(1, 0, 0);
    side.normalize();
    line(out, to, to - d * head + side * head * 0.5);
    line(out, to, to - d * head - side * head * 0.5);
}

const MVector X(1, 0, 0), Y(0, 1, 0), Z(0, 0, 1);

struct Shape
{
    MPointArray lines;
    MBoundingBox box;
};

Shape physicalShape(const MObject& node)
{
    Shape s;
    const int type = plugInt(node, "lightType", 0);
    const double scale = std::max(0.01f, plugFloat(node, "locatorScale", 1.0f));
    switch (type)
    {
    case 0: // area
    {
        const int shape = plugInt(node, "areaShape", 0);
        if (shape == 1)
            circle(s.lines, MPoint(), X, Y, 1.0);
        else if (shape == 2)
        {
            circle(s.lines, MPoint(), X, Y, 1.0);
            circle(s.lines, MPoint(), X, Z, 1.0);
            circle(s.lines, MPoint(), Y, Z, 1.0);
        }
        else if (shape == 3)
        {
            circle(s.lines, MPoint(-1, 0, 0), Y, Z, 1.0, 32);
            circle(s.lines, MPoint(1, 0, 0), Y, Z, 1.0, 32);
            for (int k = 0; k < 4; ++k)
            {
                const double a = kPi * 0.5 * k;
                const MVector o = Y * std::cos(a) + Z * std::sin(a);
                line(s.lines, MPoint(-1, 0, 0) + o, MPoint(1, 0, 0) + o);
            }
        }
        else // rectangle (and mesh, drawn as its rectangle for now)
        {
            line(s.lines, MPoint(-1, -1, 0), MPoint(1, -1, 0));
            line(s.lines, MPoint(1, -1, 0), MPoint(1, 1, 0));
            line(s.lines, MPoint(1, 1, 0), MPoint(-1, 1, 0));
            line(s.lines, MPoint(-1, 1, 0), MPoint(-1, -1, 0));
            line(s.lines, MPoint(-1, -1, 0), MPoint(1, 1, 0));
            line(s.lines, MPoint(-1, 1, 0), MPoint(1, -1, 0));
        }
        if (shape != 2)
            arrow(s.lines, MPoint(), MPoint(0, 0, -1), 0.2);
        s.box = MBoundingBox(MPoint(-1.1, -1.1, -1.1), MPoint(1.1, 1.1, 1.1));
        break;
    }
    case 1: // point
    {
        const double r = 0.5 * scale;
        circle(s.lines, MPoint(), X, Y, r, 32);
        circle(s.lines, MPoint(), X, Z, r, 32);
        circle(s.lines, MPoint(), Y, Z, r, 32);
        for (const MVector& d : {X, Y, Z, (X + Y).normal(), (X - Y).normal(), (Y + Z).normal(), (Y - Z).normal()})
            line(s.lines, MPoint() - d * r * 1.6, MPoint() + d * r * 1.6);
        s.box = MBoundingBox(MPoint(-r * 1.7, -r * 1.7, -r * 1.7), MPoint(r * 1.7, r * 1.7, r * 1.7));
        break;
    }
    case 2: // spot: cone down -Z
    {
        const double length = 2.0 * scale;
        const double cone = std::clamp(double(plugFloat(node, "spotConeAngle", 40.0f)), 0.1, 179.0) * kPi / 360.0;
        const double outer =
            std::clamp(double(plugFloat(node, "spotConeAngle", 40.0f) + 2 * plugFloat(node, "spotConeFalloffAngle", 5.0f)), 0.1,
                       179.0) * kPi / 360.0;
        const double r = length * std::tan(cone), ro = length * std::tan(outer);
        const MPoint end(0, 0, -length);
        circle(s.lines, end, X, Y, r);
        circle(s.lines, end, X, Y, ro, 32);
        for (int k = 0; k < 4; ++k)
        {
            const double a = kPi * 0.5 * k;
            line(s.lines, MPoint(), end + (X * std::cos(a) + Y * std::sin(a)) * r);
        }
        arrow(s.lines, MPoint(), MPoint(0, 0, -length * 0.5), 0.15 * scale);
        const double rr = std::max(r, ro);
        s.box = MBoundingBox(MPoint(-rr, -rr, -length), MPoint(rr, rr, 0.1));
        break;
    }
    default: // directional: parallel arrows down -Z
    {
        const double l = 2.0 * scale, o = 0.5 * scale;
        for (const MPoint& p : {MPoint(-o, 0, 0), MPoint(0, 0, 0), MPoint(o, 0, 0), MPoint(0, o, 0), MPoint(0, -o, 0)})
            arrow(s.lines, p, p + MVector(0, 0, -l), 0.2 * scale);
        s.box = MBoundingBox(MPoint(-o * 1.2, -o * 1.2, -l), MPoint(o * 1.2, o * 1.2, 0.1));
        break;
    }
    }
    return s;
}

Shape domeShape(const MObject& node)
{
    Shape s;
    const double r = kDomeRadius * std::max(0.01f, plugFloat(node, "locatorScale", 1.0f));
    circle(s.lines, MPoint(), X, Z, r, 96);
    circle(s.lines, MPoint(), X, Y, r, 96);
    circle(s.lines, MPoint(), Y, Z, r, 96);
    for (double lat : {-0.5, 0.5})
        circle(s.lines, MPoint(0, r * std::sin(lat), 0), X, Z, r * std::cos(lat), 64);
    arrow(s.lines, MPoint(0, 0, -r * 0.6), MPoint(0, 0, -r * 0.95), r * 0.06); // image centre faces -Z
    s.box = MBoundingBox(MPoint(-r, -r, -r), MPoint(r, r, r));
    return s;
}

Shape shapeFor(const MObject& node)
{
    return MFnDependencyNode(node).typeId() == DomeLightNode::id ? domeShape(node) : physicalShape(node);
}

class LightData : public MUserData
{
public:
    MPointArray lines;
    MColor color;
    unsigned int depthPriority = 0;
};

} // namespace

MStatus DomeLightNode::initialize()
{
    return createAttributes(kDomeAttrs, sizeof(kDomeAttrs) / sizeof(kDomeAttrs[0]),
                            [](const MObject& a) { return addAttribute(a); });
}

MBoundingBox DomeLightNode::boundingBox() const
{
    return domeShape(thisMObject()).box;
}

MStatus PhysicalLightNode::initialize()
{
    return createAttributes(kPhysicalAttrs, sizeof(kPhysicalAttrs) / sizeof(kPhysicalAttrs[0]),
                            [](const MObject& a) { return addAttribute(a); });
}

MBoundingBox PhysicalLightNode::boundingBox() const
{
    return physicalShape(thisMObject()).box;
}

MBoundingBox LightDrawOverride::boundingBox(const MDagPath& objPath, const MDagPath&) const
{
    return shapeFor(objPath.node()).box;
}

MUserData* LightDrawOverride::prepareForDraw(const MDagPath& objPath, const MDagPath&,
                                             const MHWRender::MFrameContext&, MUserData* oldData)
{
    LightData* data = dynamic_cast<LightData*>(oldData);
    if (!data)
        data = new LightData();
    data->lines = shapeFor(objPath.node()).lines;
    switch (MHWRender::MGeometryUtilities::displayStatus(objPath))
    {
    case MHWRender::kLead:
    case MHWRender::kActive:
    case MHWRender::kHilite:
    case MHWRender::kActiveComponent:
        data->color = MHWRender::MGeometryUtilities::wireframeColor(objPath);
        data->depthPriority = MHWRender::MRenderItem::sActiveWireDepthPriority;
        break;
    default:
        data->color = MColor(0.95f, 0.85f, 0.35f); // lights: warm yellow when not selected
        data->depthPriority = MHWRender::MRenderItem::sDormantWireDepthPriority;
        break;
    }
    return data;
}

void LightDrawOverride::addUIDrawables(const MDagPath&, MHWRender::MUIDrawManager& draw, const MHWRender::MFrameContext&,
                                       const MUserData* userData)
{
    const LightData* data = dynamic_cast<const LightData*>(userData);
    if (!data)
        return;
    draw.beginDrawable();
    draw.setColor(data->color);
    draw.setDepthPriority(data->depthPriority);
    draw.mesh(MHWRender::MUIDrawManager::kLines, data->lines);
    draw.endDrawable();
}
