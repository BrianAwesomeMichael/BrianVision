#include "RenderGlobalsNode.h"

#include "AttrTable.h"
#include "bv/renderer.h"

#include <string>
#include <vector>

const MTypeId RenderGlobalsNode::id(0x001434E4);
const MString RenderGlobalsNode::typeName("bvRenderGlobals");

namespace
{
using K = AttrKind;

// Redshift's render option names (RedshiftOptions node) wherever Redshift has the same setting,
// with Redshift's defaults, so settings can be copied across. Settings BrianVision doesn't use
// yet are here too, greyed out in Render Settings (see bvRenderSettings.mel).
const AttrDef kAttrs[] = {
    // Sampling
    {"interactiveRenderingMode", "Interactive Rendering", K::Enum, 0, 0, 0, 0, 1, "Progressive=0:Bucket=2"},
    {"finalRenderingMode", "Final Rendering", K::Enum, 2, 0, 0, 0, 1, "Progressive=0:Bucket=2"},
    {"progressiveRenderingNumPasses", "Progressive Passes", K::Int, 512, 0, 0, 1, 4096},
    {"enableAutomaticSampling", "Automatic Sampling", K::Bool, 1},
    {"unifiedAdaptiveErrorThreshold", "Threshold", K::Float, 0.01f, 0, 0, 0.001f, 0.1f},
    // Bucket mode's adaptive sampling. BrianVision's samples are whole light paths, so it needs
    // more than Redshift's numbers (which multiply up with per-effect sample counts).
    {"unifiedMinSamples", "Samples Min", K::Int, 16, 0, 0, 1, 256},
    {"unifiedMaxSamples", "Samples Max", K::Int, 1024, 0, 0, 1, 8192},
    {"unifiedDebugDrawSamples", "Show Samples", K::Bool, 0},
    {"unifiedRandomizePattern", "Randomize Pattern", K::Bool, 1},
    {"unifiedFilterType", "Filter", K::Enum, 2, 0, 0, 0, 1, "Box:Triangle:Gauss"},
    {"unifiedFilterSize", "Size", K::Float, 2.5f, 0, 0, 1.0f, 6.0f},
    {"unifiedMaxOverbright", "Max Subsample Intensity", K::Float, 4.0f, 0, 0, 0, 20},
    {"glossyRayMaxOverbright", "Max Secondary Ray", K::Float, 4.0f, 0, 0, 0, 20},
    {"denoisingEnabled", "Denoising", K::Bool, 0},
    // Redshift's numbers: 3 OptiX, 4 OIDN (Redshift's default too). Old scenes' 0 reads as OptiX.
    // 10+: BrianVision's own, the image filters of the user's AE Denoiser effect.
    {"denoiseEngine", "Engine", K::Enum, 4, 0, 0, 0, 1,
     "OptiX=3:OIDN=4:AI SCUNet Real=10:AI SCUNet Real GAN=11:AI NAFNet SIDD=12:Non-Local Means=13"},
    {"denoiseOIDNQuality", "OIDN Quality", K::Enum, 2, 0, 0, 0, 1, "Fast:Balanced:High"},
    {"denoiseNlmLuma", "Luma Strength", K::Float, 15, 0, 0, 0, 50},
    {"denoiseNlmChroma", "Chroma Strength", K::Float, 25, 0, 0, 0, 50},
    {"denoiseNlmRadius", "Search Radius", K::Int, 5, 0, 0, 1, 10},
    {"denoiseAovs", "Denoise AOVs", K::Bool, 1},
    {"textureSamplingTechnique", "Primary Rays", K::Enum, 0, 0, 0, 0, 1, "Anisotropic:Trilinear:Bilinear"},

    // Globals
    {"reflectionMaxTraceDepth", "Reflection", K::Int, 4, 0, 0, 0, 16},
    {"refractionMaxTraceDepth", "Refraction", K::Int, 6, 0, 0, 0, 16},
    {"volumeMaxTraceDepth", "Volume", K::Int, 1, 0, 0, 0, 16},
    {"combinedMaxTraceDepth", "Combined", K::Int, 6, 0, 0, 0, 32},
    {"transparencyMaxTraceDepth", "Transparency", K::Int, 16, 0, 0, 0, 64},
    // Nested glass (BrianVision's own): liquid in glass, ice in water; RenderSettings::nestedGlass.
    {"nestedGlass", "Nested Glass", K::Bool, 1},
    {"nestedGlassGap", "Touching Within (cm)", K::Float, 0.1f, 0, 0, 0, 1},
    {"freezeTessellation", "Freeze Tessellation", K::Bool, 0},
    {"renderInCameraSpace", "Camera Space Render", K::Bool, 0},
    {"quantizeTo8BitAndDither", "8-bit Dithering", K::Bool, 0},

    // Global Illumination
    {"GIEnabled", "Global Illumination", K::Bool, 1},
    {"primaryGIEngine", "Primary Engine", K::Enum, 4, 0, 0, 0, 1, "Brute Force=4"},
    {"secondaryGIEngine", "Secondary Engine", K::Enum, 4, 0, 0, 0, 1, "Brute Force=4"},
    {"numGIBounces", "Trace Depth", K::Int, 4, 0, 0, 0, 16},
    {"conserveGIReflectionEnergy", "Conserve Refl. Energy", K::Bool, 1},

    // Caustics
    {"causticsEnable", "Brute-Force Caustics", K::Bool, 0},
    {"causticsGIEngine", "Caustics Engine", K::Enum, 4, 0, 0, 0, 1, "Brute Force=4"},
    {"causticsOverridesReflectionCastingEnabled", "Reflection Caustics", K::Bool, 1},
    {"causticsOverridesRefractionCastingEnabled", "Refraction Caustics", K::Bool, 1},
    {"causticsOverridesLightCastingEnabled", "Lights Cast Caustics", K::Bool, 1},
    {"causticsOverridesNoIntensityClampsEnabled", "Disable Intensity Clamps", K::Bool, 1},
    // Photon caustics (Redshift 2026's Caustics tab)
    {"photonCausticsEnable", "Photon Caustics", K::Bool, 1},
    {"photonMode", "Mode", K::Enum, 2, 0, 0, 0, 0, "Rebuild:Load:Rebuild (don't save):Rebuild (prepass only)"},
    {"photonFilename", "File", K::String},
    {"photonCausticsMaxNumToGather", "Photons", K::Int, 200, 0, 0, 1, 1000},
    {"photonCausticsSearchRadius", "Blur Radius (cm)", K::Float, 0.1f, 0, 0, 0.001f, 5},
    {"photonUsePerPhotonIrradiance", "Fast Irradiance", K::Bool, 1},
    {"photonMaxTracingDepthReflection", "Reflection", K::Int, 10, 0, 0, 0, 32},
    {"photonMaxTracingDepthRefraction", "Refraction", K::Int, 10, 0, 0, 0, 32},
    {"photonMaxTracingDepthCombined", "Combined", K::Int, 10, 0, 0, 0, 32},

    // AOV
    {"aovGlobalEnableMode", "Mode", K::Enum, 1, 0, 0, 0, 1, "Disable:Enable:Batch Only"},
    {"aovAutoSkip", "Skip AOVs the Scene Can't Have", K::Bool, 1},
    {"writeDenoiseGuides", "Write Denoiser Guides", K::Bool, 0},
    {"exrForceMultilayer", "AOVs in One File", K::Bool, 0},
    {"exrBits", "EXR Bits", K::Enum, 16, 0, 0, 0, 1, "Half Float (16 bits)=16:Float (32 bits)=32"},
    {"exrCompression", "EXR Compression", K::Enum, 0, 0, 0, 0, 1, "Zip=0:None=1"},
    {"aovEnableDeepOutput", "Deep Output", K::Bool, 0},
    {"aovMaxOverbrightEnable", "Clamp Colour AOVs", K::Bool, 0},
    {"aovMaxOverbright", "Max Value", K::Float, 4.0f, 0, 0, 0, 20},
    // Depth AOV (Redshift's Depth AOV settings)
    {"depthFilterMode", "Filter", K::Enum, 0, 0, 0, 0, 1, "Full:Min Depth:Max Depth:Center Sample"},
    {"depthMode", "Depth Mode", K::Enum, 0, 0, 0, 0, 1, "Z:Z Normalized:Z Normalized Inverted"},
    {"depthUseCameraNearFar", "Use Camera Near/Far", K::Bool, 1},
    {"depthMinDepth", "Min Depth", K::Float, 0.0f, 0, 0, 0, 1000},
    {"depthMaxDepth", "Max Depth", K::Float, 10000.0f, 0, 0, 0, 10000},
    {"depthSetEnvironmentRaysToBlack", "Set Environment Rays to Black", K::Bool, 0},
    // Ambient Occlusion AOV (Redshift's AO AOV settings)
    {"aoBright", "AO Bright", K::Color, 1, 1, 1},
    {"aoDark", "AO Dark", K::Color, 0, 0, 0},
    {"aoSpread", "AO Spread", K::Float, 0.8f, 0, 0, 0, 1},
    {"aoFallOff", "AO Fall Off", K::Float, 1.0f, 0, 0, 0, 4},
    {"aoMaxDistance", "AO Max Distance", K::Float, 0.0f, 0, 0, 0, 100},
    // Motion Vectors AOV (Redshift's Motion Vectors AOV settings)
    {"motionOutputRawVectors", "Output Raw Vectors", K::Bool, 0},
    {"motionMaxMotionInPixels", "Max Motion In Pixels", K::Int, 8, 0, 0, 1, 64},

    // Optimizations
    {"sssMaxSteps", "Subsurface Max Steps", K::Int, 1024, 0, 0, 64, 4096},
    // Off (default): subsurface on surfaces reached only by bounced light is drawn as matte of the same colour.
    // Measured on the BSC284 heart shot: 17% less render time, regions differ by 0.4-3.6%.
    {"sssInBouncedLight", "Subsurface in Bounced Light", K::Bool, 0},
    {"sssFast", "Fast Subsurface (blur the SSS pass in Post FX)", K::Bool, 0},
    {"sssThinScatter", "Thin Scatter Amount", K::Float, 1.0f, 0, 0, 0, 20},
    {"sssThinScatterDepth", "Thin Scatter Depth", K::Float, 1.0f, 0, 0, 0.05f, 20},
    // Classic RedshiftMaterial subsurface: on = real (ray-traced) subsurface with its own SSS pass;
    // off = drawn as plain diffuse (what Redshift's own render of thin parts measured closest to).
    {"rsClassicSubsurface", "Classic Redshift SSS", K::Enum, 1, 0, 0, 0, 2, "Off (as diffuse):Point (as Redshift):Ray (random walk)"},
    {"russianRouletteImportanceThreshold", "Importance Threshold", K::Float, 0.001f, 0, 0, 0, 0.1f},
    {"russianRouletteFalloff", "Falloff", K::Float, 0.5f, 0, 0, 0, 1},
    {"diffuseRayCutOffThreshold", "Diffuse", K::Float, 0.001f, 0, 0, 0, 0.1f},
    {"reflectionRayCutOffThreshold", "Reflection", K::Float, 0.001f, 0, 0, 0, 0.1f},
    {"refractionRayCutOffThreshold", "Refraction", K::Float, 0.001f, 0, 0, 0, 0.1f},
    {"directLightingShadowCutOffThreshold", "Shadow", K::Float, 0.001f, 0, 0, 0, 0.1f},
    {"directLightingCutOffThreshold", "Direct Lighting", K::Float, 0.01f, 0, 0, 0, 0.1f},

    // System
    {"previewUpdateSeconds", "Render View Update (s)", K::Float, 0.5f, 0, 0, 0.1f, 5.0f},
    // Camera (Redshift's Post Effects photographic exposure and Bokeh names). Depth of field
    // itself comes from the Maya camera (Depth of Field, F Stop, Focus Distance).
    // Motion blur (Redshift's names). Shutter Start / End are fractions of Frame Duration frames
    // centred on the frame (0.25 / 0.75 of 1 frame = open half a frame, like a 180 degree shutter).
    {"motionBlurEnable", "Motion Blur", K::Bool, 0},
    {"motionBlurDeformationEnable", "Deformation Blur", K::Bool, 1},
    {"motionBlurFrameDuration", "Frame Duration", K::Float, 1, 0, 0, 0.01f, 4},
    {"motionBlurShutterStart", "Shutter Start", K::Float, 0.25f, 0, 0, 0, 1},
    {"motionBlurShutterEnd", "Shutter End", K::Float, 0.75f, 0, 0, 0, 1},
    // Post FX (the Render View's Post FX panel writes this; text, see core/include/bv/postfx.h).
    {"postFx", "Post FX", K::String},
    {"postFxInFile", "Post FX in Saved Images", K::Bool, 1},
    {"tonemapEnable", "Photographic Exposure", K::Bool, 0},
    {"tonemapFilmSpeed", "Film Speed (ISO)", K::Int, 100, 0, 0, 1, 6400},
    {"tonemapShutterRatio", "Shutter Ratio (1/x s)", K::Float, 100, 0, 0, 1, 4000},
    {"tonemapFstop", "F-Stop", K::Float, 8, 0, 0, 0.5f, 64},
    {"tonemapVignetting", "Vignetting", K::Float, 0, 0, 0, 0, 1},
    {"dofBladeCount", "Bokeh Blades", K::Int, 0, 0, 0, 0, 16},
    {"dofBladeAngle", "Blade Rotation", K::Float, 0, 0, 0, 0, 360},
    {"bucketSize", "Bucket Size", K::Enum, 128, 0, 0, 0, 1, "64=64:128=128:256=256:512=512"},
    {"bucketOrder", "Bucket Order", K::Enum, 1, 0, 0, 0, 1, "Horizontal:Spiral:Hilbert"},
    {"percentageOfGPUMemoryToUse", "GPU Memory %", K::Int, 90, 0, 0, 50, 100},
};

} // namespace

MStatus RenderGlobalsNode::initialize()
{
    MStatus s = createAttributes(kAttrs, sizeof(kAttrs) / sizeof(kAttrs[0]),
                                 [](const MObject& a) { return addAttribute(a); });
    if (!s)
        return s;

    // One on/off per AOV: aov_<key> (e.g. aov_diffuse_lighting).
    static std::vector<std::string> names, labels;
    names.clear();
    labels.clear();
    for (const bv::AovInfo& a : bv::aovList())
    {
        if (a.id >= bv::customAovId(0) && a.id < bv::customAovId(bv::kMaxCustomAovs))
            continue; // (custom passes: on when the scene has Store ... To AOV nodes)
        names.push_back(std::string("aov_") + a.key);
        labels.push_back(a.label);
    }
    for (const bv::CryptoInfo& c : bv::cryptoList())
    {
        names.push_back(std::string("aov_") + c.key);
        labels.push_back(c.label);
    }
    std::vector<AttrDef> aovs;
    for (size_t i = 0; i < names.size(); ++i)
        aovs.push_back({names[i].c_str(), labels[i].c_str(), K::Bool, 0});
    return createAttributes(aovs.data(), aovs.size(), [](const MObject& a) { return addAttribute(a); });
}
