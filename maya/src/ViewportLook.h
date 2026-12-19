#pragma once

// Viewport 2.0 / Hypershade Material Viewer (Hardware) look of every BrianVision material.
// Each material is drawn with Maya's own OpenPBR viewport shader (the one Maya 2026's openPBRSurface uses),
// its values read from the material's own settings: an approximation of the render that costs nothing
// at render time (nothing here runs while BrianVision renders). Blenders, switches, Store To AOV, Sprite and
// Add Shader show the materials plugged into them. A colour that maps one to one (base colour, diffuse...)
// stays a real connection, so a Maya file texture on it shows; BrianVision's own textures (noise...) have no
// viewport version and show their plain colour. Falls back to Maya's Lambert if the OpenPBR shader is
// missing, or when the environment variable BV_VIEWPORT_LAMBERT=1 is set.

#include <maya/MPxSurfaceShadingNodeOverride.h>
#include <maya/MString.h>

#include <vector>

class MaterialViewOverride : public MHWRender::MPxSurfaceShadingNodeOverride
{
public:
    static MHWRender::MPxSurfaceShadingNodeOverride* creator(const MObject& obj)
    {
        return new MaterialViewOverride(obj);
    }
    explicit MaterialViewOverride(const MObject& obj);

    MHWRender::DrawAPI supportedDrawAPIs() const override { return MHWRender::kAllDevices; }
    MString fragmentName() const override;
    void getCustomMappings(MHWRender::MAttributeParameterMappingList& mappings) override;
    MString primaryColorParameter() const override;
    MString transparencyParameter() const override;
    void updateDG() override;
    void updateShader(MHWRender::MShaderInstance& shader,
                      const MHWRender::MAttributeParameterMappingList& mappings) override;

    static const MString registrantId;
    // Classification every BrianVision material other than bvStandardMaterial carries.
    static const MString drawDbClassification;

    static constexpr int kParams = 27;
    struct Look
    {
        float v[kParams][3] = {};
    };

private:
    bool openPbr_ = false;
    MObject node_;
    Look look_;
    std::vector<int> computed_; // parameters set from look_ (the rest are plain attribute connections)
};

#include <maya/MPxShadingNodeOverride.h>

// Viewport look of BrianVision's textures and utilities (noises, patterns, faux volume...): one flat colour
// that stands for the pattern (the average of its two colours, or its main colour), drawn with Maya's own
// constant-colour texture fragment. Plugged straight into a shading group it shows that colour; plugged into
// a material's colour it tints the material. Cheap: values read only when the node changes.
class TextureViewOverride : public MHWRender::MPxShadingNodeOverride
{
public:
    static MHWRender::MPxShadingNodeOverride* creator(const MObject& obj) { return new TextureViewOverride(obj); }
    explicit TextureViewOverride(const MObject& obj);

    MHWRender::DrawAPI supportedDrawAPIs() const override { return MHWRender::kAllDevices; }
    MString fragmentName() const override { return fragment_; }
    void getCustomMappings(MHWRender::MAttributeParameterMappingList& mappings) override;
    void updateDG() override;
    void updateShader(MHWRender::MShaderInstance& shader,
                      const MHWRender::MAttributeParameterMappingList& mappings) override;

    static const MString drawDbClassification;

private:
    MObject node_;
    MString fragment_;
    float colour_[3] = {0.5f, 0.5f, 0.5f};
    float alpha_ = 1.0f;
};
