#pragma once

// Material previews ("swatches") for the Hypershade, the Attribute Editor and the Outliner,
// rendered by BrianVision itself: the material on a ball in front of a checker backdrop.
// Maya asks for one whenever a material changes. Nodes opt in with "swatch/bvSwatch" in their
// classification.

#include <maya/MSwatchRenderBase.h>

#include <vector>

class SwatchRender : public MSwatchRenderBase
{
public:
    static MSwatchRenderBase* creator(MObject swatchNode, MObject renderNode, int resolution)
    {
        return new SwatchRender(swatchNode, renderNode, resolution);
    }
    SwatchRender(MObject swatchNode, MObject renderNode, int resolution)
        : MSwatchRenderBase(swatchNode, renderNode, resolution)
    {
    }

    bool doIteration() override; // renders in one go; returns true when the image is ready

    static const char* name; // "bvSwatch"
};

// Renders a material's preview: linear RGB, res x res, top row first. Throws on GPU errors.
// (Used by the swatches, and by "bvRenderView -swatch" for testing without the GUI.)
void renderMaterialPreview(const MObject& material, int res, std::vector<float>& rgb);

// Frees the swatch renderer's GPU memory (Maya exiting, plugin unloading).
void releaseSwatchRenderer();
