#include "ObjectSettingsNode.h"

#include "AttrTable.h"

#include <maya/MFnMessageAttribute.h>

const MTypeId ObjectSettingsNode::id(0x001434FC);
const MString ObjectSettingsNode::typeName("bvObjectSettings");

namespace
{
using K = AttrKind;

// The set's settings. Objects can carry the same ones as attributes named bv + the name with a
// capital first letter (bvEnableSubdivision...); see objectSettingNames() in SceneTranslator.cpp.
const AttrDef kAttrs[] = {
    // Tessellation and displacement (Redshift Mesh Parameters)
    {"meshOverride", "Override Tessellation & Displacement", K::Bool, 1},
    {"enableSubdivision", "Enable Subdivision", K::Bool, 1},
    {"screenSpaceAdaptive", "Screen Space Adaptive", K::Bool, 1},
    {"doSmoothSubdivision", "Smooth Subdivision", K::Bool, 1},
    {"minTessellationLength", "Minimum Edge Length (pixels)", K::Float, 4.0f, 0, 0, 0.5f, 32},
    {"maxTessellationSubdivs", "Maximum Subdivisions", K::Int, 6, 0, 0, 0, 8},
    {"subdivisionRule", "Subdivision Rule", K::Enum, 0, 0, 0, 0, 1, "Catmull-Clark + Loop:Catmull-Clark Only"},
    {"enableDisplacement", "Enable Displacement", K::Bool, 1},
    {"maxDisplacement", "Maximum Displacement", K::Float, 1.0f, 0, 0, 0, 10},
    {"displacementScale", "Displacement Scale", K::Float, 1.0f, 0, 0, 0, 10},
    {"autoBumpMap", "Auto Bump Mapping", K::Bool, 1},
    // Visibility (Redshift Visibility)
    {"visibilityOverride", "Override Visibility", K::Bool, 1},
    {"primaryRayVisible", "Primary Ray Visible", K::Bool, 1},
    {"secondaryRayVisible", "Secondary Ray Visible", K::Bool, 1},
    {"shadowCaster", "Casts Shadows", K::Bool, 1},
    {"shadowReceiver", "Receives Shadows", K::Bool, 1},
    {"selfShadows", "Self Shadows", K::Bool, 1},
    {"reflectionCaster", "Casts Reflections (visible in reflections)", K::Bool, 1},
    {"reflectionVisible", "Receives Reflections", K::Bool, 1},
    {"refractionCaster", "Casts Refractions (visible through glass)", K::Bool, 1},
    {"refractionVisible", "Receives Refractions", K::Bool, 1},
    {"giCaster", "Casts GI", K::Bool, 1},
    {"giVisible", "Receives GI", K::Bool, 1},
    {"aoCaster", "Casts AO", K::Bool, 1},
    {"causticCaster", "Casts Caustics (photons)", K::Bool, 0},
    // Matte (Redshift Matte Parameters)
    {"matteEnable", "Matte Enable", K::Bool, 0},
    {"matteApplyToSecondaryRays", "Apply To Secondary Rays", K::Bool, 0},
    {"matteShowBackground", "Show Background", K::Bool, 1},
    {"matteAlpha", "Alpha", K::Float, 1.0f, 0, 0, 0, 1},
    {"matteShadowEnable", "Shadow Catcher", K::Bool, 0},
    // Motion
    {"motionOverride", "Override Motion", K::Bool, 0},
    {"motionVectorsEnable", "Motion Vectors", K::Bool, 1},
    {"motionVectorScale", "Motion Vector Scale", K::Float, 1.0f, 0, 0, 0, 2},
    {"motionBlurDeformationEnable", "Deformation Blur", K::Bool, 0},
    // Particle instancing: Maya particles and Alembic points as spheres, sprites or copies of
    // the Instance Objects (by each point's objectIndex). Material: the Material slot (shader) below.
    {"instanceOverride", "Override Particle Instancing", K::Bool, 0},
    {"particleInstanceMode", "Particles As", K::Enum, 0, 0, 0, 0, 1, "Spheres:Instanced Objects:Points:Dot:Circle:Circle Filled:Square:Streak"},
    {"particleRadius", "Radius (cm, when points have no size)", K::Float, 0.1f, 0, 0, 0, 1},
    {"particleRadiusScale", "Radius Scale", K::Float, 1.0f, 0, 0, 0, 10},
    {"particleDotSize", "Dot Diameter (pixels)", K::Float, 4.0f, 0.01f, 0, 1, 64},
    {"particleRingThickness", "Ring Thickness (fraction of radius)", K::Float, 0.2f, 0.001f, 1, 0.01f, 1},
    {"particleStreakLength", "Streak Length Scale", K::Float, 1.0f, 0, 0, 0, 10},
    {"particleStreakRoundEnds", "Round Streak Ends", K::Bool, 1},
    {"particleShading", "Particle Shading", K::Enum, 0, 0, 0, 0, 1, "Lit:Glow"},
    {"particleGlowIntensity", "Glow Intensity", K::Float, 1.0f, 0, 0, 0, 10},
    {"particleShader", "Particle Material", K::Message, 0},
    // Curves (NURBS curves in the set rendered as geometry; Redshift Curve Set's names where it has them)
    {"curveOverride", "Override Curve Rendering", K::Bool, 0},
    {"curveRender", "Render Curves", K::Bool, 1},
    {"mode", "Mode", K::Enum, 1, 0, 0, 0, 1, "Ribbon:Thick"},
    {"width", "Width (radius, cm)", K::Float, 1.0f, 0, 0, 0, 10},
    {"sampleRate", "Samples per Span", K::Int, 5, 0, 0, 1, 32},
    {"curveSides", "Minimum Sides (Thick)", K::Int, 8, 0, 0, 3, 128},
    {"curveCaps", "Cap Open Ends (Thick)", K::Bool, 1},
    {"shader", "Material (curves, particles)", K::Message},
};
} // namespace

MStatus ObjectSettingsNode::initialize()
{
    MStatus s = createAttributes(kAttrs, sizeof(kAttrs) / sizeof(kAttrs[0]), [](const MObject& a) { return addAttribute(a); });
    if (!s)
        return s;
    // Instance Objects: the objects (or groups) copied onto the points, picked by each point's objectIndex.
    MFnMessageAttribute m;
    MObject list = m.create("instanceObjects", "instanceObjects", &s);
    if (!s)
        return s;
    m.setArray(true);
    m.setIndexMatters(false);
    m.setNiceNameOverride("Instance Objects");
    return addAttribute(list);
}
