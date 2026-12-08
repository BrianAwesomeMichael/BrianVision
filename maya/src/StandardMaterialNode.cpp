#include "StandardMaterialNode.h"

#include "AttrTable.h"

#include <maya/MDataBlock.h>
#include <maya/MDataHandle.h>
#include <maya/MFloatVector.h>
#include <maya/MFnNumericAttribute.h>
#include <maya/MFragmentManager.h>
#include <maya/MViewport2Renderer.h>

#include <cstdlib>

const MTypeId StandardMaterialNode::id(0x001434E2);
const MString StandardMaterialNode::typeName("bvStandardMaterial");
const MString StandardMaterialNode::drawDbClassification("drawdb/shader/surface/bvStandardMaterial");
const MString StandardMaterialNode::classification(
    "rendernode/brianvision/shader/surface:shader/surface:drawdb/shader/surface/bvStandardMaterial:swatch/bvSwatch");
const MString StandardMaterialOverride::registrantId("BrianVisionPlugin");

MObject StandardMaterialNode::aBaseColor;
MObject StandardMaterialNode::aOutColor;

namespace
{

using K = AttrKind;

// Every input, named, ordered and defaulted as on Redshift's Standard Material (read from
// Redshift 2026's node). Which ones the renderer uses so far: see bvStandardMaterialNotBuilt
// in scripts/AEbvStandardMaterialTemplate.mel (the Attribute Editor dims the others).
const AttrDef kAttrs[] = {
    // Base
    {"base_color", "Color", K::Color, 0.5f, 0.5f, 0.5f},
    {"base_color_weight", "Weight", K::Float, 1, 0, 0, 0, 1},
    {"diffuse_model", "Diffuse Model", K::Enum, 0, 0, 0, 0, 0, "Oren-Nayar:d'Eon Lambertian Spheres:EON"},
    {"diffuse_roughness", "Diffuse Roughness", K::Float, 0, 0, 0, 0, 1},
    {"metalness", "Metalness", K::Float, 0, 0, 0, 0, 1},
    // Reflection
    {"refl_color", "Color", K::Color, 1, 1, 1},
    {"refl_weight", "Weight", K::Float, 1, 0, 0, 0, 1},
    {"refl_roughness", "Roughness", K::Float, 0.2f, 0, 0, 0, 1},
    {"refl_ior", "IOR", K::Float, 1.5f, 0, 0, 0, 3},
    {"refl_aniso", "Anisotropy", K::Float, 0, 0, 0, 0, 1},
    {"refl_aniso_rotation", "Rotation", K::Float, 0, 0, 0, 0, 1},
    {"refl_samples", "Samples", K::Int, 16, 0, 0, 0, 512},
    // Transmission
    {"refr_color", "Color", K::Color, 1, 1, 1},
    {"refr_weight", "Weight", K::Float, 0, 0, 0, 0, 1},
    {"refr_roughness", "Extra Roughness", K::Float, 0, 0, 0, -1, 1},
    {"refr_samples", "Samples", K::Int, 8, 0, 0, 0, 512},
    {"ss_depth", "Depth", K::Float, 0, 0, 0, 0, 10},
    {"ss_scatter_color", "Scatter Color", K::Color, 0, 0, 0},
    {"ss_phase", "Scatter Anisotropy", K::Float, 0, 0, 0, -1, 1},
    {"ss_samples", "Samples", K::Int, 16, 0, 0, 1, 512},
    {"refr_abbe", "Dispersion (Abbe)", K::Float, 0, 0, 0, 0, 70},
    // Subsurface
    {"ms_color", "Color", K::Color, 1, 1, 1},
    {"ms_amount", "Weight", K::Float, 0, 0, 0, 0, 1},
    {"ms_radius", "Radius", K::Color, 1, 1, 1},
    {"ms_radius_scale", "Scale", K::Float, 1, 0, 0, 0, 2},
    {"ms_phase", "Anisotropy", K::Float, 0, 0, 0, -1, 1},
    {"ms_mode", "Mode", K::Enum, 2, 0, 0, 0, 0, "Point-Based Diffusion:Ray-Traced Diffusion:Random Walk"},
    {"ms_samples", "Samples", K::Int, 64, 0, 0, 1, 512},
    {"ms_include_mode", "Include Mode", K::Enum, 1, 0, 0, 0, 0, "All Objects:Only Self"},
    // Sheen
    {"sheen_color", "Color", K::Color, 1, 1, 1},
    {"sheen_weight", "Weight", K::Float, 0, 0, 0, 0, 1},
    {"sheen_roughness", "Roughness", K::Float, 0.3f, 0, 0, 0, 1},
    {"sheen_samples", "Samples", K::Int, 64, 0, 0, 0, 512},
    // Thin film (on when the thickness is above 0)
    {"thinfilm_ior", "IOR", K::Float, 1.5f, 0, 0, 0, 3},
    {"thinfilm_thickness", "Thickness (nm)", K::Float, 0, 0, 0, 0, 1000},
    // Coat
    {"coat_color", "Color", K::Color, 1, 1, 1},
    {"coat_weight", "Weight", K::Float, 0, 0, 0, 0, 1},
    {"coat_roughness", "Roughness", K::Float, 0, 0, 0, 0, 1},
    {"coat_ior", "IOR", K::Float, 1.5f, 0, 0, 0, 3},
    {"coat_aniso", "Anisotropy", K::Float, 0, 0, 0, 0, 1},
    {"coat_aniso_rotation", "Rotation", K::Float, 0, 0, 0, 0, 1},
    {"coat_samples", "Samples", K::Int, 16, 0, 0, 0, 512},
    {"coat_bump_input", "Coat Bump Map", K::Vector},
    // Emission
    {"emission_color", "Color", K::Color, 1, 1, 1},
    {"emission_weight", "Weight", K::Float, 0, 0, 0, 0, 2},
    // Geometry
    {"opacity_color", "Opacity", K::Color, 1, 1, 1},
    {"refr_thin_walled", "Thin Walled", K::Bool, 0},
    {"bump_input", "Bump Map", K::Vector},
    {"overall_color", "Overall Tint", K::Color, 1, 1, 1},
    {"overallAffectsEmission", "Affects Emission", K::Bool, 0},
    // Optimizations
    {"depth_override", "Trace Depth Overrides", K::Bool, 0},
    {"refl_depth", "Trace Depth", K::Int, 3, 0, 0, 0, 16},
    {"refl_enablecutoff", "Override Cut-off", K::Bool, 0},
    {"refl_cutoff", "Cut-off Threshold", K::Float, 0.01f, 0, 0, 0, 1},
    {"refr_depth", "Trace Depth", K::Int, 5, 0, 0, 0, 16},
    {"refr_enablecutoff", "Override Cut-off", K::Bool, 0},
    {"refr_cutoff", "Cut-off Threshold", K::Float, 0.01f, 0, 0, 0, 1},
    {"combined_depth", "Combined Trace Depth", K::Int, 6, 0, 0, 0, 16},
    // Advanced
    {"diffuse_direct", "Direct Scale", K::Float, 1, 0, 0, 0, 1},
    {"diffuse_indirect", "Indirect Scale", K::Float, 1, 0, 0, 0, 1},
    {"refl_direct", "Direct Scale", K::Float, 1, 0, 0, 0, 1},
    {"refl_indirect", "Indirect Scale", K::Float, 1, 0, 0, 0, 1},
    {"refl_isGlossiness", "Glossiness to Roughness", K::Bool, 0},
    {"refl_endmode", "End Color", K::Enum, 1, 0, 0, 0, 0, "Environment:Diffuse"},
    {"refr_direct", "Direct Scale", K::Float, 1, 0, 0, 0, 1},
    {"shadow_affected_by_fresnel_mode", "Fresnel Affects Shadow", K::Enum, 2, 0, 0, 0, 0,
     "Off:On:On (no internal reflection)"},
    {"shadow_opacity", "Shadow Opacity", K::Float, 0, 0, 0, -1, 1},
    {"refr_isGlossiness", "Glossiness to Roughness", K::Bool, 0},
    {"affects_alpha", "Opacity Affects Alpha Channel", K::Bool, 1},
    {"block_volumes", "Block Volumes In SSS Mediums", K::Bool, 1},
    {"sheen_direct", "Direct Scale", K::Float, 1, 0, 0, 0, 1},
    {"sheen_indirect", "Indirect Scale", K::Float, 1, 0, 0, 0, 1},
    {"sheen_isGlossiness", "Glossiness to Roughness", K::Bool, 0},
    {"coat_direct", "Direct Scale", K::Float, 1, 0, 0, 0, 1},
    {"coat_indirect", "Indirect Scale", K::Float, 1, 0, 0, 0, 1},
    {"coat_isGlossiness", "Glossiness to Roughness", K::Bool, 0},
    {"refl_enableMultiScatterComp", "Microfacet Multi-Scatter Compensation", K::Bool, 1},
    {"anisotropy_orientation", "Surface Orientation", K::Enum, 2, 0, 0, 0, 0, "From Tangent Channel=1:None=2"},
    {"uvSet", "UV Set", K::String},
    // BrianVision's own: match Redshift where it isn't physically based (on automatically for
    // Redshift's materials and in conversions).
    {"rs_match_refraction", "Redshift Glass Brightness", K::Bool, 0},
    {"rs_match_metalness", "Redshift Metalness", K::Bool, 0},
    // Redshift's classic Material, kept by the converter: its coat colour tints the coat's own
    // reflection, and its highlights default to Beckmann.
    {"rs_coat_reflection_tint", "Coat Reflection Tint", K::Color, 1, 1, 1},
    {"rs_beckmann", "Beckmann Highlights", K::Bool, 0},
    {"rs_ashikhmin", "Ashikhmin-Shirley Highlights", K::Bool, 0},
    // Subsurface converted from Redshift's classic Material / SubSurfaceScatter shader: rendered as those
    // are (their radius meaning, Render Settings > Optimize > Classic Redshift SSS). Off = our own SSS.
    {"rs_classic_sss", "Redshift Classic SSS", K::Enum, 0, 0, 0, 0, 1, "Off:Classic Material:SubSurfaceScatter Shader:Skin Shader"},
};

} // namespace

MStatus StandardMaterialNode::initialize()
{
    MStatus status = createAttributes(
        kAttrs, sizeof(kAttrs) / sizeof(kAttrs[0]), [](const MObject& a) { return addAttribute(a); },
        [](const char* name, const MObject& a) {
            if (MString(name) == "base_color")
                aBaseColor = a;
        });
    if (!status)
        return status;

    // Maya needs an outColor on surface shaders (for assignment and the viewport).
    MFnNumericAttribute n;
    aOutColor = n.createColor("outColor", "oc");
    n.setStorable(false);
    n.setWritable(false);
    n.setReadable(true);
    addAttribute(aOutColor);
    attributeAffects(aBaseColor, aOutColor);
    return MS::kSuccess;
}

MStatus StandardMaterialNode::compute(const MPlug& plug, MDataBlock& data)
{
    if (plug != aOutColor && plug.parent() != aOutColor)
        return MS::kUnknownParameter;
    const MFloatVector& c = data.inputValue(aBaseColor).asFloatVector();
    MDataHandle out = data.outputValue(aOutColor);
    out.asFloatVector() = c;
    out.setClean();
    return MS::kSuccess;
}

namespace
{
const char* kOpenPbrFragment = "mayaOpenPBRSurface";

bool openPbrAvailable()
{
#pragma warning(suppress : 4996) // getenv: read-only use, fine
    const char* forceLambert = std::getenv("BV_VIEWPORT_LAMBERT");
    if (forceLambert && forceLambert[0] == '1')
        return false;
    MHWRender::MRenderer* renderer = MHWRender::MRenderer::theRenderer();
    const MHWRender::MFragmentManager* fragments = renderer ? renderer->getFragmentManager() : nullptr;
    return fragments && fragments->hasFragment(kOpenPbrFragment);
}
} // namespace

StandardMaterialOverride::StandardMaterialOverride(const MObject& obj)
    : MPxSurfaceShadingNodeOverride(obj), openPbr_(openPbrAvailable())
{
}

MString StandardMaterialOverride::fragmentName() const
{
    return openPbr_ ? kOpenPbrFragment : "mayaLambertSurface";
}

MString StandardMaterialOverride::primaryColorParameter() const
{
    return openPbr_ ? "baseColor" : "color";
}

void StandardMaterialOverride::getCustomMappings(MHWRender::MAttributeParameterMappingList& mappings)
{
    auto map = [&](const char* parameter, const char* attribute) {
        mappings.append(MHWRender::MAttributeParameterMapping(parameter, attribute, true, true));
    };
    if (!openPbr_)
    {
        // The Lambert's "color" reads our base_color (and a connected texture).
        map("color", "base_color");
        return;
    }
    // OpenPBR viewport shader inputs <- our (Redshift-style) attributes. Left out: thin film
    // (the viewport wants micrometres, ours are nanometres), opacity (ours is a colour), bump.
    map("baseWeight", "base_color_weight");
    map("baseColor", "base_color");
    map("baseMetalness", "metalness");
    map("specularWeight", "refl_weight");
    map("specularColor", "refl_color");
    map("specularRoughness", "refl_roughness");
    map("specularIOR", "refl_ior");
    map("specularRoughnessAnisotropy", "refl_aniso");
    map("transmissionWeight", "refr_weight");
    map("transmissionColor", "refr_color");
    map("transmissionDepth", "ss_depth");
    map("subsurfaceWeight", "ms_amount");
    map("subsurfaceColor", "ms_color");
    map("subsurfaceRadius", "ms_radius_scale");
    map("subsurfaceRadiusScale", "ms_radius");
    map("fuzzWeight", "sheen_weight");
    map("fuzzColor", "sheen_color");
    map("fuzzRoughness", "sheen_roughness");
    map("coatWeight", "coat_weight");
    map("coatColor", "coat_color");
    map("coatRoughness", "coat_roughness");
    map("coatIOR", "coat_ior");
    map("emissionLuminance", "emission_weight");
    map("emissionColor", "emission_color");
    map("geometryThinWalled", "refr_thin_walled");
}
