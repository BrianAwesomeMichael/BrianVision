#include "ViewportLook.h"

#include <maya/MFnDependencyNode.h>
#include <maya/MFragmentManager.h>
#include <maya/MPlug.h>
#include <maya/MPlugArray.h>
#include <maya/MShaderManager.h>
#include <maya/MViewport2Renderer.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

const MString MaterialViewOverride::registrantId("BrianVisionPlugin");
const MString MaterialViewOverride::drawDbClassification("drawdb/shader/surface/bvMaterialView");

namespace
{
const char* kOpenPbrFragment = "mayaOpenPBRSurface";

enum Param
{
    BaseWeight, BaseColor, BaseDiffuseRoughness, BaseMetalness, SpecularWeight, SpecularColor, SpecularRoughness,
    SpecularIOR, SpecularAnisotropy, TransmissionWeight, TransmissionColor, TransmissionDepth, SubsurfaceWeight,
    SubsurfaceColor, SubsurfaceRadius, SubsurfaceRadiusScale, FuzzWeight, FuzzColor, FuzzRoughness, CoatWeight,
    CoatColor, CoatRoughness, CoatIOR, EmissionLuminance, EmissionColor, GeometryOpacity, GeometryThinWalled
};
struct ParamInfo
{
    const char* name;
    int size; // 1 float, 3 float3, 0 bool
};
const ParamInfo kParamInfo[MaterialViewOverride::kParams] = {
    {"baseWeight", 1}, {"baseColor", 3}, {"baseDiffuseRoughness", 1}, {"baseMetalness", 1}, {"specularWeight", 1},
    {"specularColor", 3}, {"specularRoughness", 1}, {"specularIOR", 1}, {"specularRoughnessAnisotropy", 1},
    {"transmissionWeight", 1}, {"transmissionColor", 3}, {"transmissionDepth", 1}, {"subsurfaceWeight", 1},
    {"subsurfaceColor", 3}, {"subsurfaceRadius", 1}, {"subsurfaceRadiusScale", 3}, {"fuzzWeight", 1},
    {"fuzzColor", 3}, {"fuzzRoughness", 1}, {"coatWeight", 1}, {"coatColor", 3}, {"coatRoughness", 1},
    {"coatIOR", 1}, {"emissionLuminance", 1}, {"emissionColor", 3}, {"geometryOpacity", 1},
    {"geometryThinWalled", 0}};

// Inputs that are the same thing as an OpenPBR input: kept as real connections (a Maya file texture shows).
struct Direct
{
    const char* type;
    Param param;
    const char* attr;
};
const Direct kDirect[] = {
    {"bvStandardMaterial", BaseWeight, "base_color_weight"},
    {"bvStandardMaterial", BaseColor, "base_color"},
    {"bvStandardMaterial", BaseDiffuseRoughness, "diffuse_roughness"},
    {"bvStandardMaterial", BaseMetalness, "metalness"},
    {"bvStandardMaterial", SpecularWeight, "refl_weight"},
    {"bvStandardMaterial", SpecularColor, "refl_color"},
    {"bvStandardMaterial", SpecularRoughness, "refl_roughness"},
    {"bvStandardMaterial", SpecularIOR, "refl_ior"},
    {"bvStandardMaterial", SpecularAnisotropy, "refl_aniso"},
    {"bvStandardMaterial", TransmissionWeight, "refr_weight"},
    {"bvStandardMaterial", TransmissionColor, "refr_color"},
    {"bvStandardMaterial", TransmissionDepth, "ss_depth"},
    {"bvStandardMaterial", SubsurfaceWeight, "ms_amount"},
    {"bvStandardMaterial", SubsurfaceColor, "ms_color"},
    {"bvStandardMaterial", SubsurfaceRadius, "ms_radius_scale"},
    {"bvStandardMaterial", SubsurfaceRadiusScale, "ms_radius"},
    {"bvStandardMaterial", FuzzWeight, "sheen_weight"},
    {"bvStandardMaterial", FuzzColor, "sheen_color"},
    {"bvStandardMaterial", FuzzRoughness, "sheen_roughness"},
    {"bvStandardMaterial", CoatWeight, "coat_weight"},
    {"bvStandardMaterial", CoatColor, "coat_color"},
    {"bvStandardMaterial", CoatRoughness, "coat_roughness"},
    {"bvStandardMaterial", CoatIOR, "coat_ior"},
    {"bvStandardMaterial", EmissionColor, "emission_color"},
    {"bvStandardMaterial", GeometryThinWalled, "refr_thin_walled"},
    {"bvArchitectural", BaseColor, "diffuse"},
    {"bvCarPaint", BaseColor, "base_color"},
    {"bvToonMaterial", BaseColor, "base_color"},
    {"bvSubSurfaceScatter", BaseColor, "sub_surface_color"},
    {"bvIncandescent", EmissionColor, "color"},
};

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

using Look = MaterialViewOverride::Look;

// ---- reading a node's values ----

MPlug plugOf(const MFnDependencyNode& fn, const char* attr)
{
    MStatus s;
    MPlug p = fn.findPlug(attr, true, &s);
    return s ? p : MPlug();
}
bool has(const MFnDependencyNode& fn, const char* attr)
{
    return !plugOf(fn, attr).isNull();
}
float num(const MFnDependencyNode& fn, const char* attr, float fallback)
{
    const MPlug p = plugOf(fn, attr);
    if (p.isNull())
        return fallback;
    if (p.isCompound())
    {
        float sum = 0.0f;
        for (unsigned c = 0; c < p.numChildren(); ++c)
            sum += p.child(c).asFloat();
        return p.numChildren() ? sum / float(p.numChildren()) : fallback;
    }
    return p.asFloat();
}
bool flag(const MFnDependencyNode& fn, const char* attr, bool fallback)
{
    const MPlug p = plugOf(fn, attr);
    return p.isNull() ? fallback : p.asBool();
}
struct C3
{
    float r, g, b;
};
C3 col(const MFnDependencyNode& fn, const char* attr, C3 fallback)
{
    const MPlug p = plugOf(fn, attr);
    if (p.isNull() || !p.isCompound() || p.numChildren() < 3)
        return fallback;
    return {p.child(0).asFloat(), p.child(1).asFloat(), p.child(2).asFloat()};
}
// The node plugged into attr (or a child of it), or null.
MObject source(const MFnDependencyNode& fn, const char* attr)
{
    MPlug p = plugOf(fn, attr);
    if (p.isNull())
        return MObject();
    MPlugArray from;
    if (p.connectedTo(from, true, false) && from.length())
        return from[0].node();
    if (p.isCompound())
        for (unsigned c = 0; c < p.numChildren(); ++c)
            if (p.child(c).connectedTo(from, true, false) && from.length())
                return from[0].node();
    return MObject();
}

void setF(Look& l, Param p, float v)
{
    l.v[p][0] = v;
}
void setC(Look& l, Param p, C3 c)
{
    l.v[p][0] = c.r;
    l.v[p][1] = c.g;
    l.v[p][2] = c.b;
}
float gloss(float g)
{
    return std::clamp(1.0f - g, 0.0f, 1.0f);
}

Look defaults()
{
    Look l;
    setF(l, BaseWeight, 1.0f);
    setC(l, BaseColor, {0.8f, 0.8f, 0.8f});
    setF(l, SpecularWeight, 1.0f);
    setC(l, SpecularColor, {1, 1, 1});
    setF(l, SpecularRoughness, 0.3f);
    setF(l, SpecularIOR, 1.5f);
    setC(l, TransmissionColor, {1, 1, 1});
    setC(l, SubsurfaceColor, {0.8f, 0.8f, 0.8f});
    setF(l, SubsurfaceRadius, 1.0f);
    setC(l, SubsurfaceRadiusScale, {1, 0.5f, 0.25f});
    setC(l, FuzzColor, {1, 1, 1});
    setF(l, FuzzRoughness, 0.5f);
    setC(l, CoatColor, {1, 1, 1});
    setF(l, CoatIOR, 1.5f);
    setC(l, EmissionColor, {1, 1, 1});
    setF(l, GeometryOpacity, 1.0f);
    return l;
}

std::string kindOf(const std::string& type)
{
    if (type.rfind("Redshift", 0) == 0)
        return type.substr(8);
    if (type.rfind("bv", 0) == 0)
        return type.substr(2);
    return type;
}

Look lookOf(const MObject& node, int depth);

// The look of the material plugged into attr; a plain grey if nothing is.
Look lookAt(const MFnDependencyNode& fn, const char* attr, int depth)
{
    const MObject src = source(fn, attr);
    if (src.isNull())
    {
        Look l = defaults();
        setC(l, BaseColor, col(fn, attr, {0.5f, 0.5f, 0.5f}));
        return l;
    }
    return lookOf(src, depth + 1);
}

void mix(Look& into, const Look& layer, float amount)
{
    amount = std::clamp(amount, 0.0f, 1.0f);
    for (int p = 0; p < MaterialViewOverride::kParams; ++p)
        for (int c = 0; c < 3; ++c)
            into.v[p][c] += (layer.v[p][c] - into.v[p][c]) * amount;
}

Look lookOf(const MObject& node, int depth)
{
    Look l = defaults();
    if (node.isNull() || depth > 6)
        return l;
    MFnDependencyNode fn(node);
    const std::string type = fn.typeName().asChar();
    const std::string kind = kindOf(type);

    if (kind == "StandardMaterial")
    {
        setF(l, BaseWeight, num(fn, "base_color_weight", 1));
        setC(l, BaseColor, col(fn, "base_color", {0.5f, 0.5f, 0.5f}));
        setF(l, BaseDiffuseRoughness, num(fn, "diffuse_roughness", 0));
        setF(l, BaseMetalness, num(fn, "metalness", 0));
        setF(l, SpecularWeight, num(fn, "refl_weight", 1));
        setC(l, SpecularColor, col(fn, "refl_color", {1, 1, 1}));
        setF(l, SpecularRoughness, num(fn, "refl_roughness", 0.2f));
        setF(l, SpecularIOR, num(fn, "refl_ior", 1.5f));
        setF(l, SpecularAnisotropy, std::fabs(num(fn, "refl_aniso", 0)));
        setF(l, TransmissionWeight, num(fn, "refr_weight", 0));
        setC(l, TransmissionColor, col(fn, "refr_color", {1, 1, 1}));
        setF(l, TransmissionDepth, num(fn, "ss_depth", 0));
        setF(l, SubsurfaceWeight, num(fn, "ms_amount", 0));
        setC(l, SubsurfaceColor, col(fn, "ms_color", {1, 1, 1}));
        setF(l, SubsurfaceRadius, num(fn, "ms_radius_scale", 1));
        setC(l, SubsurfaceRadiusScale, col(fn, "ms_radius", {1, 0.5f, 0.25f}));
        setF(l, FuzzWeight, num(fn, "sheen_weight", 0));
        setC(l, FuzzColor, col(fn, "sheen_color", {1, 1, 1}));
        setF(l, FuzzRoughness, num(fn, "sheen_roughness", 0.3f));
        setF(l, CoatWeight, num(fn, "coat_weight", 0));
        setC(l, CoatColor, col(fn, "coat_color", {1, 1, 1}));
        setF(l, CoatRoughness, num(fn, "coat_roughness", 0));
        setF(l, CoatIOR, num(fn, "coat_ior", 1.5f));
        setF(l, EmissionLuminance, num(fn, "emission_weight", 0) * 1000.0f);
        setC(l, EmissionColor, col(fn, "emission_color", {0, 0, 0}));
        setF(l, GeometryOpacity, num(fn, "opacity_color", 1));
        setF(l, GeometryThinWalled, flag(fn, "refr_thin_walled", false) ? 1.0f : 0.0f);
    }
    else if (kind == "Material") // classic Redshift Material (a blender's layer, say)
    {
        setF(l, BaseWeight, num(fn, "diffuse_weight", 1));
        setC(l, BaseColor, col(fn, "diffuse_color", {0.5f, 0.5f, 0.5f}));
        setF(l, BaseDiffuseRoughness, num(fn, "diffuse_roughness", 0));
        setF(l, SpecularWeight, num(fn, "refl_weight", 1));
        setC(l, SpecularColor, col(fn, "refl_color", {1, 1, 1}));
        setF(l, SpecularRoughness, num(fn, "refl_roughness", 0.2f));
        setF(l, SpecularIOR, num(fn, "refl_ior", 1.5f));
        if (int(num(fn, "refl_fresnel_mode", 0)) == 2)
            setF(l, BaseMetalness, num(fn, "refl_metalness", 0));
        setF(l, TransmissionWeight, num(fn, "refr_weight", 0));
        setC(l, TransmissionColor, col(fn, "refr_color", {1, 1, 1}));
        setF(l, SubsurfaceWeight, num(fn, "ms_amount", 0));
        setC(l, SubsurfaceColor, col(fn, "ms_color0", {1, 1, 1}));
        setF(l, FuzzWeight, num(fn, "sheen_weight", 0));
        setC(l, FuzzColor, col(fn, "sheen_color", {1, 1, 1}));
        setF(l, CoatWeight, num(fn, "coat_weight", 0));
        setC(l, CoatColor, col(fn, "coat_color", {1, 1, 1}));
        setF(l, CoatRoughness, num(fn, "coat_roughness", 0));
        setF(l, EmissionLuminance, num(fn, "emission_weight", 0) * 1000.0f);
        setC(l, EmissionColor, col(fn, "emission_color", {0, 0, 0}));
        setF(l, GeometryOpacity, num(fn, "opacity_color", 1));
    }
    else if (kind == "Architectural")
    {
        setC(l, BaseColor, col(fn, "diffuse", {0.5f, 0.5f, 0.5f}));
        setF(l, BaseWeight, num(fn, "diffuse_weight", 1));
        setF(l, BaseDiffuseRoughness, num(fn, "diffuse_roughness", 0));
        setC(l, SpecularColor, col(fn, "refl_color", {1, 1, 1}));
        setF(l, SpecularWeight, num(fn, "reflectivity", 1));
        setF(l, SpecularRoughness, gloss(num(fn, "refl_gloss", 1)));
        setF(l, SpecularIOR, flag(fn, "brdf_fresnel", true) ? num(fn, "brdf_fresnel_ior", 1.5f) : 1.5f);
        setF(l, SpecularAnisotropy, std::fabs(num(fn, "anisotropy", 0)));
        if (flag(fn, "refl_is_metal", false))
            setF(l, BaseMetalness, 1.0f);
        setF(l, TransmissionWeight, num(fn, "transparency", 0));
        setC(l, TransmissionColor, col(fn, "refr_color", {1, 1, 1}));
        setF(l, CoatWeight, num(fn, "refl_base", 0));
        setC(l, CoatColor, col(fn, "refl_base_color", {1, 1, 1}));
        setF(l, CoatRoughness, gloss(num(fn, "refl_base_gloss", 1)));
        setC(l, EmissionColor, col(fn, "additional_color", {0, 0, 0}));
        setF(l, EmissionLuminance, num(fn, "incandescent_scale", 1) * 1000.0f);
        setF(l, GeometryOpacity, num(fn, "cutout_opacity", 1));
        setF(l, GeometryThinWalled, flag(fn, "thin_walled", false) ? 1.0f : 0.0f);
    }
    else if (kind == "CarPaint")
    {
        setC(l, BaseColor, col(fn, "base_color", {0.5f, 0.1f, 0.1f}));
        setF(l, BaseWeight, num(fn, "diffuse_weight", 1));
        setC(l, SpecularColor, col(fn, "spec_color", {1, 1, 1}));
        setF(l, SpecularWeight, num(fn, "spec_weight", 1));
        setF(l, SpecularRoughness, gloss(num(fn, "spec_gloss", 0.5f)));
        setF(l, CoatWeight, num(fn, "clearcoat_weight", 1));
        setC(l, CoatColor, col(fn, "clearcoat_color", {1, 1, 1}));
        setF(l, CoatRoughness, gloss(num(fn, "clearcoat_gloss", 1)));
        // flakes: a little metal sparkle in the base
        setF(l, BaseMetalness, 0.3f * std::clamp(num(fn, "flake_weight", 0), 0.0f, 1.0f));
    }
    else if (kind == "Skin")
    {
        const float ws = num(fn, "shallow_weight", 1), wm = num(fn, "mid_weight", 1), wd = num(fn, "deep_weight", 1);
        const C3 s = col(fn, "shallow_color", {1, 0.9f, 0.7f}), m = col(fn, "mid_color", {0.9f, 0.5f, 0.4f}),
                 d = col(fn, "deep_color", {0.7f, 0.1f, 0.1f});
        const float sum = std::max(ws + wm + wd, 1e-4f);
        const C3 c{(s.r * ws + m.r * wm + d.r * wd) / sum, (s.g * ws + m.g * wm + d.g * wd) / sum,
                   (s.b * ws + m.b * wm + d.b * wd) / sum};
        setC(l, BaseColor, c);
        setC(l, SubsurfaceColor, c);
        setF(l, SubsurfaceWeight, std::clamp(1.0f - num(fn, "diffuse_amount", 0), 0.0f, 1.0f));
        setC(l, SubsurfaceRadiusScale, {1.0f, 0.45f, 0.25f});
        const bool isGloss = flag(fn, "refl_isGlossiness", true);
        auto rough = [&](const char* a) { const float v = num(fn, a, 0.6f); return isGloss ? gloss(v) : v; };
        setC(l, SpecularColor, col(fn, "refl_color0", {1, 1, 1}));
        setF(l, SpecularWeight, num(fn, "refl_weight0", 0.5f));
        setF(l, SpecularRoughness, rough("refl_gloss0"));
        setF(l, SpecularIOR, num(fn, "refl_ior0", 1.4f));
        setF(l, CoatWeight, num(fn, "refl_weight1", 0));
        setC(l, CoatColor, col(fn, "refl_color1", {1, 1, 1}));
        setF(l, CoatRoughness, rough("refl_gloss1"));
    }
    else if (kind == "SubSurfaceScatter")
    {
        const C3 c = col(fn, "sub_surface_color", {0.8f, 0.6f, 0.5f});
        setC(l, BaseColor, c);
        setC(l, SubsurfaceColor, c);
        setF(l, SubsurfaceWeight, std::clamp(1.0f - num(fn, "diffuse_amount", 0), 0.0f, 1.0f));
        setC(l, SubsurfaceRadiusScale, col(fn, "scatter_color", {1, 0.5f, 0.25f}));
        setF(l, SubsurfaceRadius, num(fn, "scatter_radius", 1) * num(fn, "scale", 1));
        setC(l, SpecularColor, col(fn, "refl_color", {1, 1, 1}));
        setF(l, SpecularWeight, num(fn, "reflectivity", 0.5f));
        setF(l, SpecularRoughness, gloss(num(fn, "refl_gloss", 0.6f)));
        setF(l, SpecularIOR, num(fn, "ior", 1.4f));
    }
    else if (kind == "ToonMaterial")
    {
        setC(l, BaseColor, col(fn, "base_color", {0.5f, 0.5f, 0.5f}));
        setF(l, BaseWeight, num(fn, "base_weight", 1));
        setC(l, SpecularColor, col(fn, "refl_color", {1, 1, 1}));
        setF(l, SpecularWeight, num(fn, "refl_weight", 0));
        setF(l, SpecularRoughness, num(fn, "refl_roughness", 0.2f));
        setF(l, SpecularIOR, num(fn, "refl_ior", 1.5f));
        setC(l, EmissionColor, col(fn, "emission_color", {0, 0, 0}));
        setF(l, EmissionLuminance, num(fn, "emission_weight", 0) * 1000.0f);
        setF(l, GeometryOpacity, num(fn, "opacity_color", 1));
    }
    else if (kind == "MatteShadowCatcher")
    {
        setC(l, BaseColor, flag(fn, "backgroundIsEnv", true) ? C3{0.5f, 0.5f, 0.5f}
                                                             : col(fn, "background", {0.5f, 0.5f, 0.5f}));
        setF(l, SpecularWeight, 0.0f);
        setF(l, GeometryOpacity, std::clamp(1.0f - 0.5f * num(fn, "transparency", 0), 0.0f, 1.0f));
    }
    else if (kind == "Incandescent")
    {
        setF(l, BaseWeight, 0.0f);
        setF(l, SpecularWeight, 0.0f);
        setC(l, EmissionColor, col(fn, "color", {1, 1, 1}));
        setF(l, EmissionLuminance, num(fn, "intensity", 1) * 1000.0f);
        setF(l, GeometryOpacity, int(num(fn, "alphaMode", 0)) == 0 ? 1.0f : num(fn, "alpha", 1));
    }
    else if (kind == "HairMaterial" || kind == "PrincipledHair")
    {
        // melanin from blond to near black, or the albedo colour, tinted
        const float mel = std::clamp(num(fn, "melanin", 0.3f), 0.0f, 1.0f);
        const float k = std::pow(1.0f - mel, 2.5f);
        C3 c{0.04f + 0.86f * k, 0.025f + 0.7f * k, 0.015f + 0.45f * k};
        const float mixA = std::clamp(num(fn, "albedoMix", 0), 0.0f, 1.0f);
        const C3 a = col(fn, "albedo", c);
        const C3 t = col(fn, "tint", {1, 1, 1});
        c = {(c.r + (a.r - c.r) * mixA) * t.r, (c.g + (a.g - c.g) * mixA) * t.g, (c.b + (a.b - c.b) * mixA) * t.b};
        setC(l, BaseColor, c);
        setF(l, SpecularRoughness, num(fn, "roughness_l", 0.3f));
        setF(l, SpecularIOR, num(fn, "ior", 1.55f));
        setF(l, SpecularAnisotropy, 0.8f);
    }
    else if (kind == "MaterialBlender")
    {
        l = lookAt(fn, "baseColor", depth);
        for (int i = 1; i <= 6; ++i)
        {
            const std::string layer = "layerColor" + std::to_string(i), mask = "blendColor" + std::to_string(i);
            if (source(fn, layer.c_str()).isNull())
                continue;
            // a mask driven by a texture: about half
            const float m = source(fn, mask.c_str()).isNull() ? num(fn, mask.c_str(), 0) : 0.5f;
            mix(l, lookAt(fn, layer.c_str(), depth), m);
        }
    }
    else if (kind == "ShaderSwitch")
    {
        const int pick = int(num(fn, "selector", 0)) + int(num(fn, "selector_offset", 0));
        const std::string slot = "shader" + std::to_string(pick);
        if (pick >= 0 && pick <= 9 && !source(fn, slot.c_str()).isNull())
            l = lookAt(fn, slot.c_str(), depth);
        else
            l = lookAt(fn, "default_shader", depth);
    }
    else if (kind == "StoreColorToAOV" || kind == "StoreScalarToAOV" || kind == "StoreIntegerToAOV")
        l = lookAt(fn, "beauty_input", depth);
    else if (kind == "Sprite")
        l = lookAt(fn, "input", depth);
    else if (kind == "AddShader")
    {
        l = lookAt(fn, "shader1", depth);
        if (!source(fn, "shader2").isNull())
        {
            const Look b = lookAt(fn, "shader2", depth);
            // glow adds up; the second shader's surface colour on top of the first
            for (int c = 0; c < 3; ++c)
            {
                l.v[EmissionColor][c] = l.v[EmissionColor][c] * l.v[EmissionLuminance][0] +
                                        b.v[EmissionColor][c] * b.v[EmissionLuminance][0];
                l.v[BaseColor][c] = std::min(1.0f, l.v[BaseColor][c] * l.v[BaseWeight][0] +
                                                       b.v[BaseColor][c] * b.v[BaseWeight][0]);
            }
            const float lum = std::max({l.v[EmissionColor][0], l.v[EmissionColor][1], l.v[EmissionColor][2]});
            for (int c = 0; c < 3; ++c)
                l.v[EmissionColor][c] = lum > 0 ? l.v[EmissionColor][c] / lum : 0.0f;
            l.v[EmissionLuminance][0] = lum;
            l.v[BaseWeight][0] = 1.0f;
        }
        const float see = std::clamp(num(fn, "seeThrough", 1), 0.0f, 1.0f);
        l.v[GeometryOpacity][0] *= 1.0f - 0.75f * see;
    }
    else if (kind == "Volume")
    {
        setF(l, BaseWeight, 0.0f);
        setF(l, SpecularWeight, 0.0f);
        setF(l, GeometryOpacity, 0.3f);
    }
    else
    {
        // anything else (a Maya or Redshift node): its colour if it has one
        for (const char* a : {"color", "base_color", "diffuse_color", "outColor"})
            if (has(fn, a))
            {
                setC(l, BaseColor, col(fn, a, {0.5f, 0.5f, 0.5f}));
                break;
            }
    }
    return l;
}
} // namespace

MaterialViewOverride::MaterialViewOverride(const MObject& obj)
    : MPxSurfaceShadingNodeOverride(obj), openPbr_(openPbrAvailable()), node_(obj)
{
}

MString MaterialViewOverride::fragmentName() const
{
    return openPbr_ ? kOpenPbrFragment : "mayaLambertSurface";
}

MString MaterialViewOverride::primaryColorParameter() const
{
    return openPbr_ ? "baseColor" : "color";
}

void MaterialViewOverride::getCustomMappings(MHWRender::MAttributeParameterMappingList& mappings)
{
    computed_.clear();
    if (!openPbr_)
    {
        mappings.append(MHWRender::MAttributeParameterMapping("color", "", false, true));
        mappings.append(MHWRender::MAttributeParameterMapping("transparency", "", false, true));
        return;
    }
    MFnDependencyNode fn(node_);
    const std::string type = fn.typeName().asChar();
    for (int p = 0; p < kParams; ++p)
    {
        const char* attr = nullptr;
        for (const Direct& d : kDirect)
            if (d.param == p && type == d.type && has(fn, d.attr))
                attr = d.attr;
        if (attr)
            mappings.append(MHWRender::MAttributeParameterMapping(kParamInfo[p].name, attr, true, true));
        else
        {
            mappings.append(MHWRender::MAttributeParameterMapping(kParamInfo[p].name, "", false, true));
            computed_.push_back(p);
        }
    }
}

// Lambert: its transparency colour; OpenPBR handles its own opacity and glass.
MString MaterialViewOverride::transparencyParameter() const
{
    return openPbr_ ? MString() : MString("transparency");
}

void MaterialViewOverride::updateDG()
{
    look_ = lookOf(node_, 0);
}

void MaterialViewOverride::updateShader(MHWRender::MShaderInstance& shader,
                                        const MHWRender::MAttributeParameterMappingList& mappings)
{
    auto resolved = [&](const char* name) -> MString {
        const MHWRender::MAttributeParameterMapping* m = mappings.findByParameterName(name);
        return m ? m->resolvedParameterName() : MString();
    };
    if (!openPbr_)
    {
        const float w = look_.v[BaseWeight][0], e = look_.v[EmissionLuminance][0] / 1000.0f;
        float c[3], t[3];
        for (int i = 0; i < 3; ++i)
        {
            c[i] = std::min(1.0f, look_.v[BaseColor][i] * w + look_.v[EmissionColor][i] * e);
            t[i] = 1.0f - look_.v[GeometryOpacity][0];
        }
        const MString cn = resolved("color"), tn = resolved("transparency");
        if (cn.length())
            shader.setParameter(cn, c);
        if (tn.length())
            shader.setParameter(tn, t);
        return;
    }
    for (int p : computed_)
    {
        const MString name = resolved(kParamInfo[p].name);
        if (!name.length())
            continue;
        if (kParamInfo[p].size == 1)
            shader.setParameter(name, look_.v[p][0]);
        else if (kParamInfo[p].size == 3)
            shader.setParameter(name, look_.v[p]);
        else
            shader.setParameter(name, look_.v[p][0] > 0.5f);
    }
}

// ---- textures / utilities ----

const MString TextureViewOverride::drawDbClassification("drawdb/shader/texture/2d/bvTextureView");

namespace
{
C3 textureColour(const MObject& node, int depth);

// A colour attribute's value, or, when a BrianVision texture is plugged into it, that texture's colour.
C3 colourOrUpstream(const MFnDependencyNode& fn, const char* attr, C3 fallback, int depth)
{
    const MObject src = source(fn, attr);
    if (!src.isNull() && depth < 4)
    {
        MFnDependencyNode up(src);
        if (std::strncmp(up.typeName().asChar(), "bv", 2) == 0)
            return textureColour(src, depth + 1);
    }
    return col(fn, attr, fallback);
}

C3 textureColour(const MObject& node, int depth)
{
    MFnDependencyNode fn(node);
    const C3 grey{0.5f, 0.5f, 0.5f};
    if (has(fn, "color1") && has(fn, "color2"))
    {
        const C3 a = colourOrUpstream(fn, "color1", grey, depth), b = colourOrUpstream(fn, "color2", grey, depth);
        return {0.5f * (a.r + b.r), 0.5f * (a.g + b.g), 0.5f * (a.b + b.b)};
    }
    if (fn.typeName() == "bvFauxVolume")
    {
        const C3 c = colourOrUpstream(fn, "color", grey, depth);
        return {0.6f * c.r, 0.6f * c.g, 0.6f * c.b};
    }
    for (const char* attr : {"color", "input", "base_color", "inColor", "input1", "tex0", "bright", "colour"})
        if (has(fn, attr))
        {
            const MPlug p = plugOf(fn, attr);
            if (p.isCompound() && p.numChildren() >= 3)
                return colourOrUpstream(fn, attr, grey, depth);
        }
    return grey;
}

bool loadConstantFragment()
{
    static const MString kGraph("colorConstant");
    MHWRender::MRenderer* renderer = MHWRender::MRenderer::theRenderer();
    MHWRender::MFragmentManager* fm = renderer ? renderer->getFragmentManager() : nullptr;
    if (!fm)
        return false;
    if (fm->hasFragment(kGraph))
        return true;
    // Maya's own constant-colour fragments (bin/ShadeFragment), the ones its colorConstant node uses.
#pragma warning(suppress : 4996) // getenv: read-only use, fine
    const char* location = std::getenv("MAYA_LOCATION");
    MString dir = MString(location ? location : "") + "/bin/ShadeFragment";
    fm->addFragmentPath(dir);
    for (const char* f : {"colorConstantBase", "floatConstant", "combineMayaTextureOutput"})
        if (!fm->hasFragment(f))
            fm->addShadeFragmentFromFile(MString(f) + ".xml", false);
    fm->addFragmentGraphFromFile(kGraph + ".xml");
    return fm->hasFragment(kGraph);
}
} // namespace

TextureViewOverride::TextureViewOverride(const MObject& obj) : MPxShadingNodeOverride(obj), node_(obj)
{
    if (loadConstantFragment())
        fragment_ = "colorConstant";
}

void TextureViewOverride::getCustomMappings(MHWRender::MAttributeParameterMappingList& mappings)
{
    mappings.append(MHWRender::MAttributeParameterMapping("inColor", "", false, true));
    mappings.append(MHWRender::MAttributeParameterMapping("inAlpha", "", false, true));
}

void TextureViewOverride::updateDG()
{
    const C3 c = textureColour(node_, 0);
    colour_[0] = c.r;
    colour_[1] = c.g;
    colour_[2] = c.b;
    alpha_ = 1.0f;
}

void TextureViewOverride::updateShader(MHWRender::MShaderInstance& shader,
                                       const MHWRender::MAttributeParameterMappingList& mappings)
{
    if (const MHWRender::MAttributeParameterMapping* m = mappings.findByParameterName("inColor"))
        shader.setParameter(m->resolvedParameterName(), colour_);
    if (const MHWRender::MAttributeParameterMapping* m = mappings.findByParameterName("inAlpha"))
        shader.setParameter(m->resolvedParameterName(), alpha_);
}
