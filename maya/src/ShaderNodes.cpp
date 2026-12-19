// MFnPlugin's plugin entry points are defined once, in plugin.cpp.
#define MNoPluginEntry
#define MNoVersionString
#include <maya/MFnPlugin.h>

#include "ShaderNodes.h"

#include "AttrTable.h"
#include "RedshiftTwinTables.h"

#include <maya/MDataBlock.h>
#include <maya/MDataHandle.h>
#include <maya/MFloatArray.h>
#include <maya/MFloatVector.h>
#include <maya/MFnDependencyNode.h>
#include <maya/MIntArray.h>
#include <maya/MFnNumericAttribute.h>
#include <maya/MPxNode.h>
#include <maya/MTypeId.h>

#include <string>
#include <vector>

namespace
{

using K = AttrKind;

const AttrDef kDistance[] = {
    {"traceset", "Target Set", K::Message},
    {"distanceNear", "Distance Near (cm)", K::Float, 0, 0, 0, 0, 100},
    {"distanceFar", "Distance Far (cm)", K::Float, 1, 0, 0, 0, 100},
    {"normalizeToRange", "Normalize Distance", K::Bool, 0},
    {"colorNear", "Near Color", K::Color, 0, 0, 0},
    {"colorFar", "Far Color", K::Color, 1, 1, 1},
    {"useGradient", "Use Gradient", K::Bool, 0},
    {"gradient", "Gradient", K::ColorRamp},
    // Falloff: how much there is (1 solid .. 0 empty) from Distance Near (left) to Distance Far (right).
    {"falloff", "Falloff", K::Curve, 1, 0},
    {"breakupMode", "Noise Breakup", K::Enum, 0, 0, 0, 0, 1, "None:Falloff Only:All"},
    {"breakupNoise", "Breakup Noise", K::Color, 0.5f, 0.5f, 0.5f},
    {"breakupAmount", "Breakup Amount", K::Float, 1, 0, 0, 0, 1},
    {"breakupSoftness", "Breakup Softness", K::Float, 0.1f, 0, 0, 0, 1},
};

const AttrDef kClipGeo[] = {
    {"enabled", "Enabled", K::Bool, 1},
    {"receivers", "Receivers", K::Message},
    {"cutters", "Cutters", K::Message},
    {"edgeRadius", "Edge Radius (cm)", K::Float, 0.1f, 0, 0, 0, 5},
    {"minEdgeAngle", "Min Edge Angle", K::Float, 0.0f, 0, 0, 0, 120},
    {"capMaterial", "Cut Faces", K::Enum, 0, 0, 0, 0, 2, "Cutter's Material:Receiver's Material:None (Open Hole)"},
    {"clipMode", "Clip Mode", K::Enum, 0, 0, 0, 0, 1, "Render Time:Cut the Mesh"},
};

// --- attribute tables (Redshift's names and defaults) ----------------------------------------

const AttrDef kAmbientOcclusion[] = {
    {"numSamples", "Num Samples", K::Int, 16, 0, 0, 1, 256},
    {"bright", "Bright", K::Color, 1, 1, 1},
    {"dark", "Dark", K::Color, 0, 0, 0},
    {"spread", "Spread", K::Float, 0.8f, 0, 0, 0, 1},
    {"fallOff", "Fall Off", K::Float, 1.0f, 0, 0, 0, 4},
    {"maxDistance", "Max Distance", K::Float, 0.0f, 0, 0, 0, 100},
    {"reflective", "Reflective", K::Bool, 0},
    {"invert", "Invert", K::Bool, 0},
    {"outputMode", "Output Mode", K::Enum, 0, 0, 0, 0, 1,
     "Occlusion:Sampled Environment:Return Bent Normals (World Space):Return Bent Normals (Object Space)"},
    {"occlusionInAlpha", "Occlusion In Alpha", K::Bool, 0},
    {"sameObjectOnly", "Same Object Only", K::Bool, 0},
};

const AttrDef kFresnel[] = {
    {"fresnel_useior", "Use IOR", K::Bool, 1},
    {"user_curve", "User Curve", K::Float, 5.0f, 0, 0, 0, 20},
    {"facing_color", "Facing Color", K::Color, 0, 0, 0},
    {"perp_color", "Perpendicular Color", K::Color, 1, 1, 1},
    {"ior", "IOR", K::Float, 1.4f, 0, 0, 1, 3},
    {"fresnel_type", "Fresnel Type", K::Enum, 0, 0, 0, 0, 1, "Dielectric:Conductor"},
    {"extinction_coeff", "Extinction Coefficient", K::Float, 0.0f, 0, 0, 0, 10},
    {"correct_intensity", "Correct Intensity", K::Bool, 1},
};

const AttrDef kColorCorrection[] = {
    {"input", "Input", K::Color, 0, 0, 0},
    {"gamma", "Gamma", K::Float, 1.0f, 0, 0, 0.1f, 5},
    {"contrast", "Contrast", K::Float, 0.5f, 0, 0, 0, 1},
    {"hue", "Hue", K::Float, 0.0f, 0, 0, -180, 180},
    {"saturation", "Saturation", K::Float, 1.0f, 0, 0, 0, 2},
    {"level", "Level", K::Float, 1.0f, 0, 0, 0, 2},
};

// Colour Layer: base + 7 layers (built from a list below).
std::vector<std::string> g_layerNames;
std::vector<AttrDef> colorLayerDefs()
{
    std::vector<AttrDef> d = {
        {"advanced_mode", "Advanced Mode", K::Bool, 0},
        {"base_color", "Base Color", K::Color, 0, 0, 0},
        {"base_alpha", "Base Alpha", K::Float, 1.0f, 0, 0, 0, 1},
        {"base_color_premult", "Base Color Premultiplied", K::Bool, 1},
    };
    g_layerNames.clear();
    g_layerNames.reserve(7 * 12);
    for (int i = 1; i <= 7; ++i)
    {
        const std::string p = "layer" + std::to_string(i) + "_", l = "Layer " + std::to_string(i) + " ";
        for (const char* suffix : {"enable", "color", "alpha", "mask", "blend_mode", "color_premult"})
        {
            g_layerNames.push_back(p + suffix);
            std::string label = l + suffix;
            g_layerNames.push_back(label);
        }
    }
    for (int i = 0; i < 7; ++i)
    {
        const std::string* n = &g_layerNames[size_t(i) * 12];
        d.push_back({n[0].c_str(), n[1].c_str(), K::Bool, i == 0 ? 1.0f : 0.0f});
        d.push_back({n[2].c_str(), n[3].c_str(), K::Color, 0, 0, 0});
        d.push_back({n[4].c_str(), n[5].c_str(), K::Float, 1.0f, 0, 0, 0, 1});
        d.push_back({n[6].c_str(), n[7].c_str(), K::Float, 1.0f, 0, 0, 0, 1});
        d.push_back({n[8].c_str(), n[9].c_str(), K::Enum, 0, 0, 0, 0, 1,
                     "Normal:Average:Add:Subtract:Multiply:Difference:Lighten:Darken:Screen:Hardlight:Softlight:Burn:"
                     "Dodge:Overlay:Exclusion:Divide"});
        d.push_back({n[10].c_str(), n[11].c_str(), K::Bool, 1});
    }
    return d;
}

const AttrDef kUserDataColor[] = {
    {"attributeName", "Attribute Name", K::String},
    {"default", "Default", K::Color, 0, 0, 0},
};

const AttrDef kUserDataScalar[] = {
    {"attributeName", "Attribute Name", K::String},
    {"default", "Default", K::Float, 0.0f, 0, 0, 0, 1},
};

const AttrDef kVertexColor[] = {
    {"vertexSet", "Vertex Set", K::String},
    {"defaultColor", "Default Color", K::Color, 0.5f, 0.5f, 0.5f},
    {"colorGain", "Color Gain", K::Color, 1, 1, 1},
    {"colorOffset", "Color Offset", K::Color, 0, 0, 0},
    {"alphaGain", "Alpha Gain", K::Float, 1.0f, 0, 0, 0, 1},
    {"alphaOffset", "Alpha Offset", K::Float, 0.0f, 0, 0, 0, 1},
    {"alphaIsLuminance", "Alpha Is Luminance", K::Bool, 0},
};

const AttrDef kJitter[] = {
    {"inInputID", "Input ID", K::Enum, 2, 0, 0, 0, 1, "Object ID:Name ID=2:UserData ID=4"},
    {"inUserData", "User Data", K::Int, 0, 0, 0, 0, 100},
    {"inColor", "Color", K::Color, 0, 0, 0},
    {"inHueVarMin", "Hue Variation Min", K::Float, 0.0f, 0, 0, 0, 1},
    {"inHueVarMax", "Hue Variation Max", K::Float, 1.0f, 0, 0, 0, 1},
    {"inHueSeed", "Hue Seed", K::Int, 123, 0, 0, 0, 1000},
    {"inSaturationVarMin", "Saturation Variation Min", K::Float, 0.0f, 0, 0, 0, 1},
    {"inSaturationVarMax", "Saturation Variation Max", K::Float, 1.0f, 0, 0, 0, 1},
    {"inSaturationSeed", "Saturation Seed", K::Int, 123, 0, 0, 0, 1000},
    {"inValueVarMin", "Value Variation Min", K::Float, 0.0f, 0, 0, 0, 1},
    {"inValueVarMax", "Value Variation Max", K::Float, 1.0f, 0, 0, 0, 1},
    {"inValueSeed", "Value Seed", K::Int, 123, 0, 0, 0, 1000},
    {"inFloatMin", "Float Min", K::Float, 0.0f, 0, 0, 0, 1},
    {"inFloatMax", "Float Max", K::Float, 0.0f, 0, 0, 0, 1},
    {"inFloatSeed", "Float Seed", K::Int, 123, 0, 0, 0, 1000},
};

const AttrDef kCurvature[] = {
    {"mode", "Mode", K::Enum, 2, 0, 0, 0, 1, "Convex (AL Curvature):Concave (AL Curvature):Convex:Concave"},
    {"radius", "Radius", K::Float, 0.5f, 0, 0, 0, 10},
    {"numSamples", "Num Samples", K::Int, 16, 0, 0, 1, 256},
    {"sameObjectOnly", "Same Object Only", K::Bool, 0},
    {"inputMin", "Input Min", K::Float, 0.0f, 0, 0, 0, 1},
    {"inputMax", "Input Max", K::Float, 1.0f, 0, 0, 0, 1},
    {"contrastVal", "Contrast", K::Float, 1.0f, 0, 0, 0, 5},
    {"contrastPivot", "Contrast Pivot", K::Float, 0.0f, 0, 0, 0, 1},
    {"bias", "Bias", K::Float, 0.5f, 0, 0, 0, 1},
    {"gain", "Gain", K::Float, 0.5f, 0, 0, 0, 1},
    {"outputMin", "Output Min", K::Float, 0.0f, 0, 0, 0, 1},
    {"outputMax", "Output Max", K::Float, 1.0f, 0, 0, 0, 1},
    {"clampEnable", "Clamp", K::Bool, 0},
    {"clampExpand", "Clamp Expand", K::Bool, 0},
    {"clampMin", "Clamp Min", K::Float, 0.0f, 0, 0, 0, 1},
    {"clampMax", "Clamp Max", K::Float, 1.0f, 0, 0, 0, 1},
};

const AttrDef kTriPlanar[] = {
    {"sameImageOnEachAxis", "Same Image On Each Axis", K::Bool, 1},
    {"imageX", "Image X", K::Color, 1, 0, 0},
    {"imageY", "Image Y", K::Color, 0, 1, 0},
    {"imageZ", "Image Z", K::Color, 0, 0, 1},
    {"blendAmount", "Blend Amount", K::Float, 0.1f, 0, 0, 0, 1},
    {"blendCurve", "Blend Curve", K::Float, 2.0f, 0, 0, 1, 10},
    {"scale", "Scale", K::Vector, 1, 1, 1},
    {"offset", "Offset", K::Vector, 0, 0, 0},
    {"rotation", "Rotation", K::Vector, 0, 0, 0},
    {"projSpaceType", "Projection Space", K::Enum, 1, 0, 0, 0, 1, "World:Object:Reference"},
    {"placementMatrix", "Placement Matrix", K::Matrix}, // a bvPlacement (or place3dTexture) worldInverseMatrix
};


// Redshift's Round Corners: plugged into a material's Bump Input (directly or as a Bump Blender's base).
const AttrDef kRoundCorners[] = {
    {"radius", "Radius", K::Float, 0.5f, 0, 0, 0, 5},
    {"numSamples", "Num Samples", K::Int, 6, 0, 0, 1, 64},
    {"sameObjectOnly", "Same Object Only", K::Bool, 0},
    {"minEdgeAngle", "Min Edge Angle", K::Float, 0.0f, 0, 0, 0, 120}, // (BrianVision's own; 0 = Redshift)
};

// BrianVision's own: a Michelangelo node network (.mnode file). Each output is one of its channels; plug them into a
// material's inputs (Height through a Bump or Displacement node). The network runs on the GPU as it is.
const AttrDef kMNode[] = {
    {"file", "MNode File", K::Filename},
    {"settings", "Settings", K::String},
};

// BrianVision's own: a fake glowing volume inside the object (plug into a material's emission colour).
const AttrDef kFauxVolume[] = {
    {"color", "Color", K::Color, 0.2f, 0.8f, 1.0f},
    {"intensity", "Intensity", K::Float, 1.0f, 0, 0, 0, 10},
    {"mode", "Mode", K::Enum, 0, 0, 0, 0, 1, "Thick Parts Glow:Thin Parts Glow"},
    {"density", "Density", K::Float, 0.2f, 0, 0, 0, 5},
    {"densityMask", "Density Mask", K::Color, 1, 1, 1},
    {"noiseAmount", "Noise Amount", K::Float, 0.0f, 0, 0, 0, 1},
    {"noiseScale", "Noise Size", K::Float, 2.0f, 0, 0, 0.01f, 50},
    {"noiseOctaves", "Noise Octaves", K::Int, 3, 0, 0, 1, 8},
    {"noiseSeed", "Noise Seed", K::Int, 0, 0, 0, 0, 1000},
    {"maxDistance", "Max Distance", K::Float, 100.0f, 0, 0, 0, 1000},
    {"sameObjectOnly", "Ignore Other Objects Inside", K::Bool, 1},
    {"inside", "Inside", K::Enum, 1, 0, 0, 0, 1, "Up to the First Way Out:Solid (Fill Hollows)"},
    {"blurInside", "Blur Inside", K::Float, 0.0f, 0, 0, 0, 1},
};

// BrianVision's own procedurals (core/device/procedural.h). Noise Lab: the user's After Effects NoiseLab kinds plus
// escape-time fractals.
const AttrDef kNoiseLab[] = {
    {"color1", "Color 1", K::Color, 0, 0, 0},
    {"color2", "Color 2", K::Color, 1, 1, 1},
    {"invert", "Invert", K::Bool, 0},
    {"labType", "Type", K::Enum, 0, 0, 0, 0, 24,
     "Perlin:Simplex:Value:Blocky:Cells (F1):Cells (F2):Crackle:Voronoi:Waves:Marble:Wood:Mandelbrot=20:Julia:Burning Ship:Tricorn:Multibrot"},
    {"fractal", "Fractal", K::Enum, 2, 0, 0, 1, 5, "Basic=1:FBM:Turbulence:Ridged:Hybrid"},
    {"octaves", "Octaves", K::Float, 6, 0, 0, 1, 12},
    {"lacunarity", "Lacunarity", K::Float, 2, 0, 0, 1, 4},
    {"gain", "Gain", K::Float, 0.5f, 0, 0, 0, 1},
    {"octaveTurn", "Octave Turn (deg)", K::Float, 0, 0, 0, 0, 90},
    {"jitter", "Cell Jitter", K::Float, 1, 0, 0, 0, 1},
    {"metric", "Cell Distance", K::Enum, 1, 0, 0, 1, 3, "Euclidean=1:Manhattan:Chebyshev"},
    {"warp", "Warp", K::Float, 0, 0, 0, 0, 2},
    {"warpScale", "Warp Size", K::Float, 1, 0, 0, 0.1f, 4},
    {"shape", "Shape", K::Enum, 1, 0, 0, 1, 4, "None=1:Bands:Sine:Steps"},
    {"bands", "Bands", K::Float, 4, 0, 0, 1, 20},
    {"contrast", "Contrast", K::Float, 1, 0, 0, 0, 4},
    {"brightness", "Brightness", K::Float, 0, 0, 0, -1, 1},
    {"seed", "Seed", K::Int, 0, 0, 0, 0, 1000},
    {"evolution", "Evolution", K::Float, 0, 0, 0, 0, 10},
    {"iterations", "Iterations", K::Int, 100, 0, 0, 10, 1000},
    {"zoom", "Zoom", K::Float, 1, 0, 0, 0.1f, 100},
    {"centerX", "Centre X", K::Float, -0.5f, 0, 0, -2, 2},
    {"centerY", "Centre Y", K::Float, 0, 0, 0, -2, 2},
    {"juliaX", "Julia X", K::Float, -0.8f, 0, 0, -2, 2},
    {"juliaY", "Julia Y", K::Float, 0.156f, 0, 0, -2, 2},
    {"power", "Power", K::Float, 3, 0, 0, 2, 8},
    {"insideValue", "Inside Value", K::Float, 0, 0, 0, 0, 1},
    {"growth", "Growth", K::Float, 1, 0, 0, 0, 1},
    {"fractalSize", "Fractal Size (cm)", K::Float, 20, 0, 0, 0.1f, 200},
    {"coordSource", "Coordinates", K::Enum, 1, 0, 0, 0, 2, "UV:Object:World"},
    {"size", "Size (cm)", K::Float, 1.0f, 0, 0, 0.01f, 20},
    {"uvRepeat", "UV Repeat", K::Float, 4.0f, 0, 0, 0.1f, 50},
    {"coordScale", "Scale", K::Float3, 1, 1, 1},
    {"coordOffset", "Offset", K::Float3, 0, 0, 0},
    {"coordRotation", "Rotation", K::Float3, 0, 0, 0},
};

// Michelangelo's anatomy patterns (its NodeKindsShared.h, imported by tools/import_michelangelo_kinds.py).
const AttrDef kTissue[] = {
    {"color1", "Color 1", K::Color, 0, 0, 0},
    {"color2", "Color 2", K::Color, 1, 1, 1},
    {"invert", "Invert", K::Bool, 0},
    {"tissueType", "Type", K::Enum, 0, 0, 0, 0, 8, "Muscle:Muscle Ends:Tendon:Fat:Fascia:Vessels:Bone:Suture:Fibres"},
    {"angle", "Angle (deg)", K::Float, 0, 0, 0, 0, 360},
    {"tilt", "Tilt (deg)", K::Float, 0, 0, 0, -90, 90},
    {"seed", "Seed", K::Int, 1, 0, 0, 0, 1000},
    {"muscleBundle", "Bundle Size", K::Float, 0.4f, 0, 0, 0.01f, 2},
    {"muscleLong", "Bundle Length", K::Float, 20, 0, 0, 1, 60},
    {"muscleFibres", "Fibres", K::Float, 0.7f, 0, 0, 0, 1},
    {"muscleGap", "Gap", K::Float, 0.04f, 0, 0, 0, 0.3f},
    {"muscleTwist", "Twist", K::Float, 0, 0, 0, -1, 1},
    {"muscleGives", "Gives", K::Enum, 0, 0, 0, 0, 4, "Height:Each Bundle:Between Bundles:Fibre Lines:Cut Ends"},
    {"endsBundles", "Bundles", K::Color, 0, 0, 0},
    {"endsMiddle", "Middle", K::Float, 0, 0, 0, -5, 5},
    {"endsLength", "Length", K::Float, 3, 0, 0, 0.1f, 10},
    {"endsRagged", "Ragged", K::Float, 0.6f, 0, 0, 0, 1},
    {"endsFinger", "Fingers", K::Float, 0.3f, 0, 0, 0, 1},
    {"endsSoft", "Softness", K::Float, 0.1f, 0, 0, 0, 1},
    {"endsWhich", "Which", K::Enum, 0, 0, 0, 0, 2, "Both Ends:Top End:Bottom End"},
    {"tendonSize", "Fibre Size", K::Float, 0.06f, 0, 0, 0.005f, 0.5f},
    {"tendonCrimp", "Crimp", K::Float, 0.5f, 0, 0, 0, 1},
    {"tendonCrimpLength", "Crimp Length", K::Float, 0.08f, 0, 0, 0.01f, 0.5f},
    {"tendonStreaks", "Streaks", K::Float, 0.5f, 0, 0, 0, 1},
    {"tendonRandom", "Random", K::Float, 0.3f, 0, 0, 0, 1},
    {"tendonGives", "Gives", K::Enum, 0, 0, 0, 0, 2, "Height:Streaks:Crimp Bands"},
    {"fatSize", "Lobule Size", K::Float, 0.18f, 0, 0, 0.01f, 1},
    {"fatCoverage", "Coverage", K::Float, 0.5f, 0, 0, 0, 1},
    {"fatCluster", "Cluster Size", K::Float, 1.5f, 0, 0, 0.1f, 5},
    {"fatSoft", "Softness", K::Float, 0.45f, 0, 0, 0, 1},
    {"fatRandomSize", "Random Size", K::Float, 0.5f, 0, 0, 0, 1},
    {"fatSquash", "Squash", K::Float, 0, 0, 0, -1, 1},
    {"fatGives", "Gives", K::Enum, 0, 0, 0, 0, 2, "Height:Where the Fat Is:Each Lobule"},
    {"fasciaSize", "Size", K::Float, 0.3f, 0, 0, 0.01f, 2},
    {"fasciaLong", "Stretch", K::Float, 6, 0, 0, 1, 20},
    {"fasciaAmount", "Amount", K::Float, 0.5f, 0, 0, 0, 1},
    {"fasciaDetail", "Detail", K::Int, 3, 0, 0, 1, 6},
    {"fasciaSharp", "Sharpness", K::Float, 0.5f, 0, 0, 0, 1},
    {"vesselSize", "Size", K::Float, 1.5f, 0, 0, 0.1f, 10},
    {"vesselThickness", "Thickness", K::Float, 0.3f, 0, 0, 0.01f, 1},
    {"vesselBranches", "Branch Levels", K::Int, 3, 0, 0, 1, 5},
    {"vesselWander", "Wander", K::Float, 0.6f, 0, 0, 0, 1},
    {"vesselAmount", "Amount", K::Float, 0.7f, 0, 0, 0, 1},
    {"vesselTaper", "Taper", K::Float, 0.5f, 0, 0, 0, 1},
    {"vesselTrunkWidth", "Trunk Width", K::Float, 1, 0, 0, 0.1f, 3},
    {"vesselBranchWidth", "Branch Width", K::Float, 1, 0, 0, 0.1f, 3},
    {"vesselBranchLength", "Branch Length", K::Float, 1, 0, 0, 0.1f, 3},
    {"vesselGives", "Gives", K::Enum, 0, 0, 0, 0, 2, "Vessels:Thickness:Height"},
    {"boneKind", "Kind", K::Enum, 0, 0, 0, 0, 5, "Spongy:Pores:Grain:Bumps:Joint Surface:Strands"},
    {"boneSize", "Size", K::Float, 0.25f, 0, 0, 0.01f, 2},
    {"bonePorous", "Porous", K::Float, 0.6f, 0, 0, 0, 1},
    {"boneStretch", "Stretch", K::Float, 1, 0, 0, 0.2f, 5},
    {"boneGives", "Gives", K::Enum, 0, 0, 0, 0, 1, "Height:Holes"},
    {"sutureWidth", "Width", K::Float, 0.04f, 0, 0, 0.005f, 0.3f},
    {"sutureWiggle", "Wiggle", K::Float, 1.6f, 0, 0, 0, 4},
    {"sutureSize", "Wiggle Size", K::Float, 0.3f, 0, 0, 0.01f, 2},
    {"sutureDetail", "Detail", K::Float, 0.6f, 0, 0, 0, 1},
    {"sutureOffset", "Offset", K::Float, 0, 0, 0, -5, 5},
    {"sutureGives", "Gives", K::Enum, 0, 0, 0, 0, 2, "Groove:Line:Side"},
    {"fibreThickness", "Thickness", K::Float, 0.08f, 0, 0, 0.005f, 0.5f},
    {"fibreLength", "Length", K::Float, 30, 0, 0, 1, 100},
    {"fibreWave", "Wave", K::Float, 0.4f, 0, 0, 0, 1},
    {"coordSource", "Coordinates", K::Enum, 1, 0, 0, 0, 2, "UV:Object:World"},
    {"size", "Size (cm)", K::Float, 1.0f, 0, 0, 0.01f, 20},
    {"uvRepeat", "UV Repeat", K::Float, 10.0f, 0, 0, 0.1f, 50},
    {"coordScale", "Scale", K::Float3, 1, 1, 1},
    {"coordOffset", "Offset", K::Float3, 0, 0, 0},
    {"coordRotation", "Rotation", K::Float3, 0, 0, 0},
};

// Michelangelo's surface patterns (fabric, scales, stripes, tiles...).
const AttrDef kSurfacePattern[] = {
    {"color1", "Color 1", K::Color, 0, 0, 0},
    {"color2", "Color 2", K::Color, 1, 1, 1},
    {"invert", "Invert", K::Bool, 0},
    {"patternType", "Type", K::Enum, 0, 0, 0, 0, 7, "Weave:Knit:Scales:Stripes:Tiles:Shape:Scratches:Swirl"},
    {"turn", "Turn (deg)", K::Float, 0, 0, 0, 0, 360},
    {"seed", "Seed", K::Int, 0, 0, 0, 0, 1000},
    {"weaveKind", "Weave", K::Enum, 0, 0, 0, 0, 4, "Plain:Twill:Herringbone:Basket:Satin"},
    {"weaveSize", "Thread Size", K::Float, 0.1f, 0, 0, 0.005f, 1},
    {"weaveThread", "Thread Width", K::Float, 0.85f, 0, 0, 0.1f, 1},
    {"weaveRound", "Roundness", K::Float, 1, 0, 0, 0, 1},
    {"weaveStrands", "Strands", K::Float, 0.3f, 0, 0, 0, 1},
    {"weaveBands", "Bands", K::Int, 4, 0, 0, 1, 16},
    {"weaveGives", "Gives", K::Enum, 0, 0, 0, 0, 3, "Height:Warp or Weft:Each Thread:Bands"},
    {"knitStitch", "Stitch", K::Enum, 0, 0, 0, 0, 2, "Stocking:Rib:Purl"},
    {"knitSize", "Stitch Size", K::Float, 0.2f, 0, 0, 0.01f, 2},
    {"knitTall", "Tall", K::Float, 0.8f, 0, 0, 0.2f, 2},
    {"knitYarn", "Yarn Width", K::Float, 0.7f, 0, 0, 0.1f, 1},
    {"knitRib", "Rib", K::Int, 2, 0, 0, 1, 8},
    {"knitTwist", "Twist", K::Float, 0.5f, 0, 0, 0, 1},
    {"knitIrregular", "Irregular", K::Float, 0.3f, 0, 0, 0, 1},
    {"scaleShape", "Scale Shape", K::Enum, 0, 0, 0, 0, 3, "Round:Pointed:Shield:Square"},
    {"scaleSize", "Size", K::Float, 0.5f, 0, 0, 0.01f, 5},
    {"scaleLong", "Length", K::Float, 1.2f, 0, 0, 0.3f, 3},
    {"scaleOverlap", "Overlap", K::Float, 0.5f, 0, 0, 0, 1},
    {"scaleBevel", "Bevel", K::Float, 0.4f, 0, 0, 0, 1},
    {"scaleRandom", "Random", K::Float, 0.3f, 0, 0, 0, 1},
    {"scaleGives", "Gives", K::Enum, 0, 0, 0, 0, 5, "Height:Each Scale:Root to Tip:Around the Fan:From the Edge:From the Base"},
    {"stripeShape", "Stripes", K::Enum, 0, 0, 0, 0, 5, "Lines:Rings:Rays:Spiral:Zigzag:Waves"},
    {"stripeSize", "Size", K::Float, 0.3f, 0, 0, 0.01f, 5},
    {"stripeCount", "Count", K::Int, 12, 0, 0, 1, 64},
    {"stripeProfile", "Profile", K::Enum, 0, 0, 0, 0, 3, "Soft:Round:Saw:Hard"},
    {"stripeWidth", "Width", K::Float, 1, 0, 0, 0, 2},
    {"stripeBend", "Bend", K::Float, 1, 0, 0, 0, 4},
    {"stripeRandom", "Random", K::Float, 0, 0, 0, 0, 1},
    {"stripeAlong", "Along", K::Color, 0, 0, 0},
    {"tileShape", "Tiles", K::Enum, 2, 0, 0, 0, 5, "Squares:Circles:Hexagons:Triangles:Bricks:Diamonds"},
    {"tileSize", "Size", K::Float, 1, 0, 0, 0.01f, 10},
    {"tileFill", "Fill", K::Float, 0.85f, 0, 0, 0, 1},
    {"tileBevel", "Bevel", K::Float, 0.3f, 0, 0, 0, 1},
    {"tileRandom", "Random", K::Float, 0, 0, 0, 0, 1},
    {"tileShiftRows", "Shift Rows", K::Float, 0, 0, 0, 0, 1},
    {"shapeKind", "Shape", K::Enum, 0, 0, 0, 0, 4, "Disc:Ring:Square:Polygon:Star"},
    {"shapeSize", "Size", K::Float, 1, 0, 0, 0.01f, 5},
    {"shapeStretch", "Stretch", K::Float, 1, 0, 0, 0.1f, 5},
    {"shapeSoft", "Softness", K::Float, 0.1f, 0, 0, 0, 1},
    {"shapeSides", "Sides", K::Int, 5, 0, 0, 3, 16},
    {"shapeInner", "Inner", K::Float, 0.4f, 0, 0, 0, 1},
    {"scratchLength", "Length", K::Float, 2.5f, 0, 0, 0.1f, 10},
    {"scratchWidth", "Width", K::Float, 0.012f, 0, 0, 0.001f, 0.1f},
    {"scratchCount", "Count", K::Int, 3, 0, 0, 1, 20},
    {"scratchSpread", "Spread (deg)", K::Float, 20, 0, 0, 0, 180},
    {"scratchCrossed", "Crossed", K::Bool, 0},
    {"swirlSize", "Size", K::Float, 1.2f, 0, 0, 0.1f, 10},
    {"swirlRings", "Rings", K::Float, 60, 0, 0, 1, 200},
    {"swirlCover", "Cover", K::Float, 1, 0, 0, 0, 1},
    {"swirlOneSpin", "One Direction", K::Bool, 0},
    {"swirlArcs", "Arcs", K::Float, 0.4f, 0, 0, 0, 1},
    {"coordSource", "Coordinates", K::Enum, 0, 0, 0, 0, 2, "UV:Object:World"},
    {"size", "Size (cm)", K::Float, 1.0f, 0, 0, 0.01f, 20},
    {"uvRepeat", "UV Repeat", K::Float, 10.0f, 0, 0, 0.1f, 50},
    {"coordScale", "Scale", K::Float3, 1, 1, 1},
    {"coordOffset", "Offset", K::Float3, 0, 0, 0},
    {"coordRotation", "Rotation", K::Float3, 0, 0, 0},
};

const AttrDef kNormalMap[] = {
    {"tex0", "Image", K::Filename},
    {"uvSet", "UV Set", K::String},
    {"flipY", "Flip Y", K::Bool, 0},
    {"scale", "Height Scale", K::Float, 1.0f, 0, 0, 0, 2},
    {"repeats", "Repeats", K::Float2, 1, 1},
    {"unbiasedNormalMap", "Unbiased Normal Map", K::Bool, 0},
    {"eccmax", "Eccmax", K::Float, 8.0f, 0, 0, 0, 20},
    {"alt_x", "Alt X", K::Bool, 0},
    {"alt_y", "Alt Y", K::Bool, 0},
    {"wrapU", "Wrap U", K::Bool, 1},
    {"wrapV", "Wrap V", K::Bool, 1},
    {"min_uv", "Min UV", K::Float2, 0, 0},
    {"max_uv", "Max UV", K::Float2, 1, 1},
};

// Redshift's Bump Map (same names and defaults, read from Redshift 2027.0.4): plugged into a material's Bump Input.
const AttrDef kBumpMap[] = {
    {"inuse", "Enabled", K::Bool, 1},
    {"inputType", "Input Map Type", K::Enum, 0, 0, 0, 0, 2, "Height Field:Tangent-Space Normal:Object-Space Normal"},
    {"input", "Input", K::Color, 0, 0, 0},
    {"scale", "Height Scale", K::Float, 0.01f, 0, 0, -2, 2},
    {"factorInObjScale", "Affected By Object Scale", K::Bool, 1},
    {"oldrange_min", "Old Range Min", K::Float, 0.0f, 0, 0, -2, 2},
    {"oldrange_max", "Old Range Max", K::Float, 1.0f, 0, 0, -2, 2},
    {"newrange_min", "New Range Min", K::Float, 0.0f, 0, 0, -2, 2},
    {"newrange_max", "New Range Max", K::Float, 1.0f, 0, 0, -2, 2},
    {"unbiasedNormalMap", "Unbiased Normals", K::Bool, 0},
    {"flipY", "Flip Normal Y", K::Bool, 0},
    {"legacyNormalMap", "Legacy Normal Map Technique", K::Bool, 0},
};

const AttrDef kBumpBlender[] = {
    {"baseInput", "Base Input", K::Vector, 0, 0, 0},
    {"bumpInput0", "Bump Input 0", K::Vector, 0, 0, 0},
    {"bumpWeight0", "Bump Weight 0", K::Float, 0.0f, 0, 0, 0, 1},
    {"bumpInput1", "Bump Input 1", K::Vector, 0, 0, 0},
    {"bumpWeight1", "Bump Weight 1", K::Float, 0.0f, 0, 0, 0, 1},
    {"bumpInput2", "Bump Input 2", K::Vector, 0, 0, 0},
    {"bumpWeight2", "Bump Weight 2", K::Float, 0.0f, 0, 0, 0, 1},
    {"additive", "Additive", K::Bool, 0},
};

const AttrDef kAttributeLookup[] = {
    {"attributeName", "Attribute Name", K::String},
    {"defaultColor", "Default Color", K::Color, 1, 0, 1},
    {"defaultScalar", "Default Scalar", K::Float, 0.0f, 0, 0, 0, 1},
};

const AttrDef kCameraMap[] = {
    {"tex0", "Image", K::Filename},
    {"tex0_colorSpace", "Color Space", K::String},
    {"exposure0", "Exposure", K::Float, 0.0f, 0, 0, -5, 5},
    {"hue0", "Hue", K::Float, 0.0f, 0, 0, -180, 180},
    {"saturation0", "Saturation", K::Float, 100.0f, 0, 0, 0, 200},
    {"gamma0", "Gamma", K::Float, 1.0f, 0, 0, 0.1f, 3},
    {"per_pixel_match", "Per Pixel Match", K::Bool, 0},
    {"offscreen_is_environment", "Offscreen Is Environment", K::Bool, 1},
    {"offscreen_color", "Offscreen Color", K::Color, 0, 0, 0},
    {"reflection_is_environment", "Reflection Is Environment", K::Bool, 0},
};

const AttrDef kRaySwitch[] = {
    {"cameraSwitchFrontBack", "Camera Front/Back", K::Bool, 0},
    {"cameraColor", "Camera Color", K::Color, 1, 1, 1},
    {"cameraColorBack", "Camera Color Back", K::Color, 0.5f, 0.5f, 0.5f},
    {"reflectionSwitch", "Reflection", K::Bool, 0},
    {"reflectionSwitchFrontBack", "Reflection Front/Back", K::Bool, 0},
    {"reflectionColor", "Reflection Color", K::Color, 1, 0, 0},
    {"reflectionColorBack", "Reflection Color Back", K::Color, 0.5f, 0, 0},
    {"refractionSwitch", "Refraction", K::Bool, 0},
    {"refractionSwitchFrontBack", "Refraction Front/Back", K::Bool, 0},
    {"refractionColor", "Refraction Color", K::Color, 0, 1, 0},
    {"refractionColorBack", "Refraction Color Back", K::Color, 0, 0.5f, 0},
    {"giSwitch", "GI", K::Bool, 0},
    {"giSwitchFrontBack", "GI Front/Back", K::Bool, 0},
    {"giColor", "GI Color", K::Color, 0, 0, 1},
    {"giColorBack", "GI Color Back", K::Color, 0, 0, 0.5f},
};

const AttrDef kIORToMetalTints[] = {
    {"ior", "IOR (R, G, B)", K::Vector, 1.5f, 1.5f, 1.5f},
    {"k", "Extinction k (R, G, B)", K::Vector, 0, 0, 0},
};

const AttrDef kMatCap[] = {
    {"color", "Matcap Image", K::Color, 0, 0, 0},
    {"alpha", "Alpha", K::Float, 1.0f, 0, 0, 0, 1},
    {"space", "Space", K::Enum, 1, 0, 0, 0, 1, "World:Camera:Normal"},
    {"scaling", "Scaling", K::Float, 1.0f, 0, 0, 0, 2},
    {"scalingU", "Scaling U", K::Float, 1.0f, 0, 0, 0, 2},
    {"scalingV", "Scaling V", K::Float, 1.0f, 0, 0, 0, 2},
    {"rotation", "Rotation", K::Float, 0.0f, 0, 0, -180, 180},
};

// Add Shader (Cycles'): two materials added, plus how much of what is behind shows through on top.
const AttrDef kAddShader[] = {
    {"shader1", "Shader 1", K::Color, 0, 0, 0},
    {"shader2", "Shader 2", K::Color, 0, 0, 0},
    {"seeThrough", "See-Through", K::Float, 1.0f, 0, 0, 0, 1},
};

// Particle Info: no settings; its outputs are read per particle at render time.
const AttrDef kParticleInfo[] = {
    {"lifetimeFallback", "Lifetime When Missing", K::Float, 0.0f, 0, 0, 0, 10},
};

const AttrDef kState[] = {
    {"uvSet", "UV Set", K::String},
    {"trans_space", "Space", K::Enum, 0, 0, 0, 0, 1, "World:Object:Camera:Reference Object"},
    {"showRayFacingNormals", "Ray-Facing Normals", K::Bool, 1},
    {"bounceLevelType", "Bounce Level Type", K::Enum, 0, 0, 0, 0, 1, "All:Refraction:Reflection:Diffuse:Scatter:Transparency"},
};

const AttrDef kIncandescent[] = {
    {"color", "Color", K::Color, 1, 1, 1},
    {"temperature", "Temperature", K::Float, 6500.0f, 0, 0, 1000, 20000},
    {"colorMode", "Color Mode", K::Enum, 0, 0, 0, 0, 1, "Color:Temperature"},
    {"intensity", "Intensity", K::Float, 1.0f, 0, 0, 0, 10},
    {"doublesided", "Double Sided", K::Bool, 1},
    {"alphaMode", "Alpha Mode", K::Enum, 1, 0, 0, 0, 1, "Replace:Ray-Traced Opacity"},
    {"alpha", "Alpha", K::Float, 1.0f, 0, 0, 0, 1},
    {"transparentShadows", "Transparent Shadows", K::Bool, 0},
    {"additive_blend", "Additive Blend", K::Bool, 0},
    {"reflectScale", "Reflect Scale", K::Float, 1.0f, 0, 0, 0, 1},
    {"refractScale", "Refract Scale", K::Float, 1.0f, 0, 0, 0, 1},
    {"GIScale", "GI Scale", K::Float, 1.0f, 0, 0, 0, 1},
    {"affectEmissionAOV", "Affect Emission AOV", K::Bool, 1},
};

const AttrDef kSprite[] = {
    {"input", "Input (material)", K::Color, 0, 0, 0},
    {"tex0", "Cutout Image", K::Filename},
    {"mode", "Mode", K::Enum, 0, 0, 0, 0, 1, "From Color Intensity:From Alpha"},
    {"threshold", "Threshold", K::Float, 0.5f, 0, 0, 0, 1},
    {"repeats", "Repeats", K::Float2, 1, 1},
    {"uvSet", "UV Set", K::String},
    {"tex0_colorSpace", "Color Space", K::String},
};

// Redshift's Volume shader (names, defaults, enums as RedshiftVolume, dumped from Redshift 2026) for bvVolumeShape.
// Coefficients are per cm of the scene at density 1. An empty channel name reads "density".
const AttrDef kVolume[] = {
    {"density_name", "Channel", K::String},
    {"density_old_min", "Old Min", K::Float, 0, 0, 0, 0, 1},
    {"density_old_max", "Old Max", K::Float, 1, 0, 0, 0, 1},
    {"density_new_min", "New Min", K::Float, 0, 0, 0, 0, 1},
    {"density_new_max", "New Max", K::Float, 1, 0, 0, 0, 1},
    {"scatter_coeff", "Scatter Coefficient", K::Float, 1, 0, 0, 0, 10},
    {"scatter_tint", "Scatter Tint", K::Color, 1, 1, 1},
    {"scatter_ramp", "Scatter Ramp", K::ColorRamp},
    {"scatter_color_name", "Scatter Colour Channel", K::String},
    {"anisotropy_mode", "Phase Function", K::Enum, 0, 0, 0, 0, 0, "Henyey-Greenstein:Jendersie d'Eon"},
    {"anisotropy", "Anisotropy", K::Float, 0, 0, 0, -1, 1},
    {"diameter", "Diameter", K::Float, 5, 0, 0, 0, 50},
    {"anisotropy_falloff", "Anisotropy Falloff", K::Float, 1, 0, 0, 0, 1},
    {"absorption_coeff", "Absorption Coefficient", K::Float, 1, 0, 0, 0, 10},
    {"absorption_tint", "Absorption Tint", K::Color, 1, 1, 1},
    {"absorption_ramp", "Absorption Ramp", K::ColorRamp},
    {"absorption_color_name", "Absorption Colour Channel", K::String},
    {"extinction_falloff", "Extinction Falloff", K::Float, 0.2f, 0, 0, 0, 1},
    {"emission_name", "Channel", K::String},
    {"emission_old_min", "Old Min", K::Float, 0, 0, 0, 0, 1},
    {"emission_old_max", "Old Max", K::Float, 1, 0, 0, 0, 1},
    {"emission_new_min", "New Min", K::Float, 0, 0, 0, 0, 1},
    {"emission_new_max", "New Max", K::Float, 1, 0, 0, 0, 1},
    {"emission_tint", "Emission Tint", K::Color, 1, 1, 1},
    {"emission_scale", "Scale", K::Float, 1, 0, 0, 0, 10},
    {"emission_ramp", "Emission Ramp", K::ColorRamp},
    {"blackbody_mode", "Mode", K::Enum, 0, 0, 0, 0, 0, "Blackbody:Color Ramp"},
    {"emission_mode", "Emission Mode", K::Enum, 0, 0, 0, 0, 0, "Multiply with ramp:Multiply with temperature:Replace"},
    {"emission_color_name", "Emission Colour Channel", K::String},
    {"blackbody_temperature", "Temperature (K)", K::Float, 6500, 0, 0, 1000, 12000},
    {"blackbody_offset", "Offset", K::Float, 1, 0, 0, 0, 2},
    {"shadow_density_scale", "Shadow Density Scale", K::Float, 1, 0, 0, 0, 2},
    {"start_depth", "Start Depth", K::Int, 1, 0, 0, 0, 16},
};
// Redshift's Principled Hair (names, defaults, order as RedshiftPrincipledHair, dumped from Redshift 2026),
// plus BrianVision's per-lobe tints (bv_*; the converter uses them for Redshift's classic Hair shader).
const AttrDef kHairMaterial[] = {
    {"tint", "Tint", K::Color, 1, 1, 1},
    {"roughness_l", "Longitudinal Roughness", K::Float, 0.3f, 0, 0, 0, 1},
    {"roughness_a", "Azimuthal Roughness", K::Float, 0.3f, 0, 0, 0, 1},
    {"alpha", "Cuticle Angle", K::Float, 3.0f, 0, 0, 0, 10},
    {"ior", "IOR", K::Float, 1.55f, 0, 0, 1, 2},
    {"samples", "Samples", K::Int, 128, 0, 0, 1, 1024},
    {"albedoMix", "Albedo Mix", K::Float, 0.0f, 0, 0, 0, 1},
    {"albedo", "Albedo", K::Color, 0.9f, 0.5f, 0.2f},
    {"melanin", "Melanin", K::Float, 0.5f, 0, 0, 0, 1},
    {"pheomelanin", "Pheomelanin", K::Float, 0.5f, 0, 0, 0, 1},
    {"varSeed", "Variation Seed", K::Float, 0.0f, 0, 0, 0, 100},
    {"glintSize", "Glint Size", K::Float, 1024.0f, 0, 0, 0, 4096},
    {"glintStrength", "Glint Strength", K::Float, 0.0f, 0, 0, 0, 1},
    {"strayAlbedo", "Stray Albedo", K::Color, 0.9f, 0.5f, 0.2f},
    {"strayFraction", "Stray Fraction", K::Float, 0.0f, 0, 0, 0, 1},
    {"melaninVar", "Melanin Variation", K::Float, 0.0f, 0, 0, 0, 1},
    {"pheomelaninVar", "Pheomelanin Variation", K::Float, 0.0f, 0, 0, 0, 1},
    {"roughnessLVar", "Longitudinal Roughness Variation", K::Float, 0.0f, 0, 0, 0, 1},
    {"roughnessAVar", "Azimuthal Roughness Variation", K::Float, 0.0f, 0, 0, 0, 1},
    {"diffuse_amount", "Diffuse Amount", K::Float, 0.0f, 0, 0, 0, 1},
    {"diffuse_albedo", "Diffuse Albedo", K::Color, 1, 1, 1},
    {"depth_override", "Depth Override", K::Bool, 0},
    {"refl_depth", "Reflection Depth", K::Int, 4, 0, 0, 0, 16},
    {"combined_depth", "Combined Depth", K::Int, 6, 0, 0, 0, 16},
    {"bv_r_tint", "Surface Reflection Tint", K::Color, 1, 1, 1},
    {"bv_tt_tint", "Transmission Tint", K::Color, 1, 1, 1},
    {"bv_trt_tint", "Inner Reflection Tint", K::Color, 1, 1, 1},
};

const AttrDef kDisplacement[] = {
    {"texMap", "Displacement Map", K::Color, 0, 0, 0},
    {"scale", "Scale", K::Float, 1.0f, 0, 0, 0, 10},
    {"map_encoding", "Map Encoding", K::Enum, 2, 0, 0, 0, 1, "Vector:Height Field=2"},
    {"space_type", "Space", K::Enum, 1, 0, 0, 0, 1, "Object=1:Tangent"},
    {"vertexSet", "Vertex Set", K::String},
    {"oldrange_min", "Old Range Min", K::Float, 0.0f, 0, 0, 0, 1},
    {"oldrange_max", "Old Range Max", K::Float, 1.0f, 0, 0, 0, 1},
    {"newrange_min", "New Range Min", K::Float, 0.0f, 0, 0, -1, 1},
    {"newrange_max", "New Range Max", K::Float, 1.0f, 0, 0, -1, 1},
    // BrianVision's own: the map value that doesn't move the surface (grey 0.5 = darker goes in, lighter comes out).
    {"bv_center_enable", "Use Center", K::Bool, 0.0f},
    {"bv_center", "Center (No Move)", K::Float, 0.5f, 0, 0, 0, 1},
};

// Store Color / Scalar / Integer To AOV: a material passed through (beauty_input) and up to 8 values written to
// passes by name. (Redshift's are lists, aov_input_list[i].input / .name, which the translator reads too; ours have
// fixed slots aov_input0..7 / aov_name0..7.)
std::vector<AttrDef> storeToAovDefs(AttrKind kind)
{
    static std::vector<std::string> names[3];
    const int which = kind == K::Color ? 0 : kind == K::Float ? 1 : 2;
    std::vector<std::string>& n = names[which];
    n.clear();
    for (int i = 0; i < 8; ++i)
    {
        n.push_back("aov_name" + std::to_string(i));
        n.push_back("AOV " + std::to_string(i) + " Name");
        n.push_back("aov_input" + std::to_string(i));
        n.push_back("AOV " + std::to_string(i));
    }
    std::vector<AttrDef> d = {{"beauty_input", "Beauty Input (material)", K::Color, 0, 0, 0}};
    for (int i = 0; i < 8; ++i)
    {
        d.push_back({n[size_t(i) * 4].c_str(), n[size_t(i) * 4 + 1].c_str(), K::String});
        AttrDef v{n[size_t(i) * 4 + 2].c_str(), n[size_t(i) * 4 + 3].c_str(), kind, 0, 0, 0};
        if (kind != K::Color)
        {
            v.softMin = 0.0f;
            v.softMax = kind == K::Int ? 100.0f : 1.0f;
        }
        d.push_back(v);
    }
    return d;
}
std::vector<AttrDef> g_storeColor, g_storeScalar, g_storeInteger;

std::vector<AttrDef> materialBlenderDefs()
{
    static std::vector<std::string> names;
    names.clear();
    names.reserve(64);
    std::vector<AttrDef> d = {{"baseColor", "Base (material)", K::Color, 0, 0, 0}};
    for (int i = 1; i <= 6; ++i)
    {
        names.push_back("layerColor" + std::to_string(i));
        names.push_back("Layer " + std::to_string(i) + " (material)");
        names.push_back("blendColor" + std::to_string(i));
        names.push_back("Blend " + std::to_string(i) + " (mask)");
        names.push_back("additiveMode" + std::to_string(i));
        names.push_back("Additive " + std::to_string(i));
    }
    for (int i = 0; i < 6; ++i)
    {
        const std::string* n = &names[size_t(i) * 6];
        d.push_back({n[0].c_str(), n[1].c_str(), K::Color, 0, 0, 0});
        d.push_back({n[2].c_str(), n[3].c_str(), K::Color, 0, 0, 0});
        d.push_back({n[4].c_str(), n[5].c_str(), K::Bool, 0});
    }
    return d;
}
std::vector<AttrDef> g_materialBlender;

// --- node types -----------------------------------------------------------------------------

struct Output
{
    const char* name;
    bool colour;
};

struct NodeType
{
    const char* name;
    unsigned id; // claimed in NODE_IDS.csv
    const char* classification;
    const AttrDef* attrs;
    size_t count;
    Output outputs[12];
    int outputCount;
};

#define BV_TEXTURE "rendernode/brianvision/texture:texture/other:swatch/bvSwatch"
#define BV_UTILITY "rendernode/brianvision/utility:utility/general:swatch/bvSwatch"
#define BV_VIEW ":drawdb/shader/texture/2d/bvTextureView"
#define BV_MATERIAL "rendernode/brianvision/shader/surface:shader/surface:drawdb/shader/surface/bvMaterialView:swatch/bvSwatch"
#define BV_N(a) a, sizeof(a) / sizeof(a[0])

std::vector<AttrDef> g_colorLayer;

NodeType g_types[] = {
    {"bvAmbientOcclusion", 0x001434E6, BV_TEXTURE BV_VIEW, BV_N(kAmbientOcclusion), {{"outColor", true}, {"outAlpha", false}}, 2},
    {"bvFresnel", 0x001434E7, BV_UTILITY BV_VIEW, BV_N(kFresnel), {{"outColor", true}, {"outAlpha", false}}, 2},
    {"bvColorCorrection", 0x001434E9, BV_UTILITY BV_VIEW, BV_N(kColorCorrection), {{"outColor", true}, {"outAlpha", false}}, 2},
    {"bvColorLayer", 0x001434EA, BV_TEXTURE BV_VIEW, nullptr, 0, {{"outColor", true}, {"outAlpha", false}}, 2},
    {"bvUserDataColor", 0x001434EB, BV_UTILITY, BV_N(kUserDataColor), {{"out", true}, {"", false}}, 1},
    {"bvUserDataScalar", 0x001434EC, BV_UTILITY, BV_N(kUserDataScalar), {{"out", false}, {"", false}}, 1},
    {"bvVertexColor", 0x001434ED, BV_UTILITY BV_VIEW, BV_N(kVertexColor), {{"outColor", true}, {"outAlpha", false}}, 2},
    {"bvJitter", 0x001434EE, BV_UTILITY BV_VIEW, BV_N(kJitter), {{"outColor", true}, {"outFloat", false}}, 2},
    {"bvCurvature", 0x001434EF, BV_TEXTURE, BV_N(kCurvature), {{"out", false}, {"", false}}, 1},
    {"bvTriPlanar", 0x001434F0, BV_TEXTURE BV_VIEW, BV_N(kTriPlanar), {{"outColor", true}, {"outAlpha", false}}, 2},
    {"bvNormalMap", 0x001434F1, BV_UTILITY, BV_N(kNormalMap), {{"outDisplacementVector", true}}, 1},
    {"bvBumpBlender", 0x001434F2, BV_UTILITY, BV_N(kBumpBlender), {{"outColor", true}}, 1},
    {"bvBumpMap", 0x0014351E, BV_UTILITY, BV_N(kBumpMap), {{"out", true}}, 1},
    {"bvAttributeLookup", 0x001434F3, BV_UTILITY BV_VIEW, BV_N(kAttributeLookup), {{"outColor", true}, {"outScalar", false}}, 2},
    {"bvCameraMap", 0x001434F4, BV_TEXTURE BV_VIEW, BV_N(kCameraMap), {{"outColor", true}}, 1},
    {"bvRaySwitch", 0x001434F5, BV_UTILITY BV_VIEW, BV_N(kRaySwitch), {{"outColor", true}}, 1},
    {"bvIORToMetalTints", 0x001434F6, BV_UTILITY, BV_N(kIORToMetalTints), {{"facing", true}, {"edgeTint", true}}, 2},
    {"bvMatCap", 0x001434F7, BV_UTILITY BV_VIEW, BV_N(kMatCap), {{"outColor", true}, {"outAlpha", false}}, 2},
    {"bvState", 0x001434F8, BV_UTILITY, BV_N(kState),
     {{"outNormal", true}, {"outUVCoord", true}, {"outRayPosition", true}, {"outRayDirection", true}, {"outRayLength", false},
      {"outFacingRatio", false}},
     6},
    {"bvIncandescent", 0x001434F9, BV_MATERIAL, BV_N(kIncandescent), {{"outColor", true}}, 1},
    {"bvSprite", 0x001434FA, BV_MATERIAL, BV_N(kSprite), {{"outColor", true}}, 1},
    {"bvMaterialBlender", 0x001434FB, BV_MATERIAL, nullptr, 0, {{"outColor", true}}, 1},
    {"bvDisplacement", 0x001434FD, BV_UTILITY ":shader/displacement", BV_N(kDisplacement), {{"out", true}}, 1},
    {"bvRoundCorners", 0x001434FE, BV_UTILITY, BV_N(kRoundCorners), {{"out", true}}, 1},
    {"bvHairMaterial", 0x001434FF, BV_MATERIAL, BV_N(kHairMaterial), {{"outColor", true}}, 1},
    {"bvFauxVolume", 0x00143505, BV_TEXTURE BV_VIEW, BV_N(kFauxVolume), {{"outColor", true}, {"outAlpha", false}}, 2},
    {"bvVolume", 0x00143501, "rendernode/brianvision/shader/volume:shader/volume", BV_N(kVolume), {{"outColor", true}}, 1},
    // Twins of Redshift nodes (attribute tables made from Redshift: tools/make_redshift_twin_tables.py)
    {"bvSkin", 0x00143507, BV_MATERIAL, BV_N(bvtwins::kSkin), {{"outColor", true}}, 1},
    {"bvCarPaint", 0x00143508, BV_MATERIAL, BV_N(bvtwins::kCarPaint), {{"outColor", true}}, 1},
    {"bvArchitectural", 0x00143509, BV_MATERIAL, BV_N(bvtwins::kArchitectural), {{"outColor", true}}, 1},
    {"bvToonMaterial", 0x0014350A, BV_MATERIAL, BV_N(bvtwins::kToonMaterial), {{"outColor", true}}, 1},
    {"bvMatteShadowCatcher", 0x0014350B, BV_MATERIAL, BV_N(bvtwins::kMatteShadowCatcher), {{"outColor", true}}, 1},
    {"bvSubSurfaceScatter", 0x0014350C, BV_MATERIAL, BV_N(bvtwins::kSubSurfaceScatter), {{"outColor", true}}, 1},
    {"bvStoreColorToAOV", 0x0014350D, BV_MATERIAL, nullptr, 0, {{"outColor", true}}, 1},
    {"bvStoreScalarToAOV", 0x0014350E, BV_MATERIAL, nullptr, 0, {{"outColor", true}}, 1},
    {"bvStoreIntegerToAOV", 0x0014350F, BV_MATERIAL, nullptr, 0, {{"outColor", true}}, 1},
    {"bvUVProjection", 0x00143510, BV_TEXTURE BV_VIEW, BV_N(bvtwins::kUVProjection), {{"outColor", true}, {"outAlpha", false}}, 2},
    {"bvFlakes", 0x00143511, BV_TEXTURE BV_VIEW, BV_N(bvtwins::kFlakes), {{"outColor", true}}, 1},
    {"bvShaderSwitch", 0x00143512, BV_MATERIAL, BV_N(bvtwins::kShaderSwitch), {{"outColor", true}}, 1},
    {"bvDistance", 0x00143513, BV_TEXTURE BV_VIEW, BV_N(kDistance), {{"outColor", true}, {"outDistance", false}, {"outAlpha", false}}, 3},
    {"bvClipGeo", 0x00143514, BV_UTILITY, BV_N(kClipGeo), {}, 0},
    {"bvAddShader", 0x00143515, BV_MATERIAL, BV_N(kAddShader), {{"outColor", true}}, 1},
    {"bvParticleInfo", 0x00143516, BV_UTILITY, BV_N(kParticleInfo),
     {{"outIndex", false}, {"outRandom", false}, {"outAge", false}, {"outLifetime", false}, {"outAgeNormalized", false},
      {"outSize", false}, {"outVelocity", true}, {"outSpeed", false}, {"outColor", true}, {"outOpacity", false},
      {"outPosition", true}},
     11},
    {"bvNoise", 0x00143517, BV_TEXTURE BV_VIEW, BV_N(bvtwins::kMaxonNoise), {{"outColor", true}, {"outAlpha", false}}, 2},
    {"bvNoiseLab", 0x00143518, BV_TEXTURE BV_VIEW, BV_N(kNoiseLab), {{"outColor", true}, {"outAlpha", false}}, 2},
    {"bvTissue", 0x00143519, BV_TEXTURE BV_VIEW, BV_N(kTissue), {{"outColor", true}, {"outAlpha", false}}, 2},
    {"bvSurfacePattern", 0x0014351A, BV_TEXTURE BV_VIEW, BV_N(kSurfacePattern), {{"outColor", true}, {"outAlpha", false}}, 2},
    {"bvMNode", 0x0014351D, BV_TEXTURE BV_VIEW, BV_N(kMNode),
     {{"outColor", true}, {"outMetal", false}, {"outRoughness", false}, {"outAO", false}, {"outOpacity", false},
      {"outEmission", true}, {"outHeight", false}, {"outSSS", false}, {"outSSSColor", true}, {"outMask", false},
      {"outSculpt", false}},
     11},
};
constexpr int kTypeCount = int(sizeof(g_types) / sizeof(g_types[0]));
MString g_classifications[kTypeCount];

// One class per node type (Maya keeps attributes per class). Index = position in g_types.
template <int I> class ShaderNode : public MPxNode
{
public:
    static void* creator() { return new ShaderNode<I>(); }

    static MStatus initialize()
    {
        const NodeType& t = g_types[I];
        std::vector<MObject>& ins = inputs();
        ins.clear();
        MStatus s = createAttributes(t.attrs, t.count, [](const MObject& a) { return addAttribute(a); },
                                     [&](const char*, const MObject& a) { ins.push_back(a); });
        if (!s)
            return s;
        MFnNumericAttribute n;
        for (int k = 0; k < t.outputCount; ++k)
        {
            const Output& o = t.outputs[k];
            MObject a = o.colour ? n.createColor(o.name, o.name, &s) : n.create(o.name, o.name, MFnNumericData::kFloat, 0.0, &s);
            if (!s)
                return s;
            n.setWritable(false);
            n.setStorable(false);
            n.setReadable(true);
            s = addAttribute(a);
            if (!s)
                return s;
            outs()[k] = a;
            outColour()[k] = o.colour;
            for (const MObject& in : ins)
                attributeAffects(in, a);
        }
        return MS::kSuccess;
    }

    // A new node's value curves start as a straight line from x (left) to y (right). (A curve with no
    // keys draws as nothing in the Attribute Editor.) Saved scenes overwrite these keys when they load.
    void postConstructor() override
    {
        const NodeType& t = g_types[I];
        for (size_t k = 0; k < t.count; ++k)
        {
            const AttrDef& d = t.attrs[k];
            if (d.kind != AttrKind::Curve)
                continue;
            MStatus s;
            const MObject attr = MFnDependencyNode(thisMObject()).attribute(d.name, &s);
            if (!s)
                continue;
            MRampAttribute ramp(thisMObject(), attr, &s);
            // (Maya gives a new curve one flat key at 0; anything more was set on purpose.)
            if (!s || ramp.getNumEntries() > 1)
                continue;
            MFloatArray positions, values;
            MIntArray interps;
            positions.append(0.0f);
            positions.append(1.0f);
            values.append(d.x);
            values.append(d.y);
            interps.append(MRampAttribute::kLinear);
            interps.append(MRampAttribute::kLinear);
            ramp.setRamp(values, positions, interps);
        }
    }

    // Maya's viewport and software renderer only: a flat colour (the node's first colour input,
    // or grey). BrianVision reads the settings and renders the real thing.
    MStatus compute(const MPlug& plug, MDataBlock& data) override
    {
        const NodeType& t = g_types[I];
        for (int k = 0; k < t.outputCount; ++k)
        {
            if (plug != outs()[k] && plug.parent() != outs()[k])
                continue;
            MDataHandle out = data.outputValue(outs()[k]);
            if (outColour()[k])
            {
                MFloatVector c(0.5f, 0.5f, 0.5f);
                for (const MObject& in : inputs())
                {
                    MStatus st;
                    MFnNumericAttribute na(in, &st);
                    if (st && na.isUsedAsColor())
                    {
                        c = data.inputValue(in).asFloatVector();
                        break;
                    }
                }
                out.asFloatVector() = c;
            }
            else
                out.asFloat() = 1.0f;
            out.setClean();
            return MS::kSuccess;
        }
        return MS::kUnknownParameter;
    }

private:
    static std::vector<MObject>& inputs()
    {
        static std::vector<MObject> v;
        return v;
    }
    static MObject* outs()
    {
        static MObject o[12];
        return o;
    }
    static bool* outColour()
    {
        static bool c[12] = {};
        return c;
    }
};

template <int I> MStatus registerOne(MFnPlugin& plugin)
{
    const NodeType& t = g_types[I];
    g_classifications[I] = t.classification;
    MStatus s = plugin.registerNode(t.name, MTypeId(t.id), ShaderNode<I>::creator, ShaderNode<I>::initialize,
                                    MPxNode::kDependNode, &g_classifications[I]);
    if (!s)
        return s;
    if constexpr (I + 1 < kTypeCount)
        return registerOne<I + 1>(plugin);
    else
        return MS::kSuccess;
}

} // namespace

MStatus registerShaderNodes(MFnPlugin& plugin)
{
    g_colorLayer = colorLayerDefs();
    g_materialBlender = materialBlenderDefs();
    g_storeColor = storeToAovDefs(K::Color);
    g_storeScalar = storeToAovDefs(K::Float);
    g_storeInteger = storeToAovDefs(K::Int);
    for (NodeType& t : g_types)
    {
        const std::string name = t.name;
        std::vector<AttrDef>* list = name == "bvStoreColorToAOV" ? &g_storeColor : name == "bvStoreScalarToAOV" ? &g_storeScalar
                                   : name == "bvStoreIntegerToAOV" ? &g_storeInteger : nullptr;
        if (list)
        {
            t.attrs = list->data();
            t.count = list->size();
        }
    }
    for (NodeType& t : g_types)
        if (std::string(t.name) == "bvColorLayer")
        {
            t.attrs = g_colorLayer.data();
            t.count = g_colorLayer.size();
        }
        else if (std::string(t.name) == "bvMaterialBlender")
        {
            t.attrs = g_materialBlender.data();
            t.count = g_materialBlender.size();
        }
    return registerOne<0>(plugin);
}

void deregisterShaderNodes(MFnPlugin& plugin)
{
    for (const NodeType& t : g_types)
        plugin.deregisterNode(MTypeId(t.id));
}
