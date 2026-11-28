#pragma once

// bvRender: renders the scene with BrianVision.
//   bvRender [-camera persp] [-width 1280] [-height 720] [-samples 256] [-output file.exr]
// Without -output it renders into the Render View (filling in as it goes; Esc stops).
// With -output it writes EXRs and doesn't touch the Render View: that's the batch/farm path.
// The beauty (denoised if Denoising is on), the AOVs (as layers, or one file each in a folder
// per AOV), and <name>.albedo.exr / <name>.normal.exr guides for denoising in compositing.

#include <maya/MPxCommand.h>
#include <maya/MSyntax.h>

class RenderCommand : public MPxCommand
{
public:
    static void* creator() { return new RenderCommand(); }
    static MSyntax newSyntax();
    MStatus doIt(const MArgList& args) override;
    bool isUndoable() const override { return false; }

    static const char* name; // "bvRender"
};

// bvRenderView: drives the BrianVision Render View window (scripts/brianvision/render_view.py).
//   bvRenderView -start [-camera c] [-width w] [-height h] [-samples n]   render in the background
//   bvRenderView -stop
//   bvRenderView -status                  -> JSON: running, samples, total, seconds, version, size, error
//   bvRenderView -frame [-channel rgb|r|g|b|a] [-exposure 0] [-srgb 1] [-since version]
//        -> JSON {address, width, height, version}: an 8-bit BGRA copy of the image for the window
//           to read straight from memory (empty when nothing newer than -since)
//   bvRenderView -pixel x y               -> linear R G B A under the cursor
//   bvRenderView -save file.exr           -> writes the image as shown (linear RGBA float EXR)
//   bvRenderView -ipr 1 [-camera c ...]   IPR on (renders, then re-renders as the scene changes); -ipr 0 off
//   bvRenderView -update                  IPR: apply pending changes -> "", "camera", "shading", "settings", "full"
//   bvRenderView -lockGeometry 1          IPR ignores geometry changes (faster)
//   bvRenderView -denoise 1               show the denoised image (OptiX); 0 = raw
//   bvRenderView -region x0 y0 x1 y1      render only that part (pixels, top-left origin); 0 0 0 0 = all
//   bvRenderView -aov diffuse_lighting    show an AOV (Render Settings > AOV); "beauty" = the image
//   bvRenderView -matteNames x y          Cryptomatte shown: names under the pixel ("name 80%", ...)
//   bvRenderView -swatch material -save f.exr [-width 128]   a material's swatch (testing)
class RenderViewCommand : public MPxCommand
{
public:
    static void* creator() { return new RenderViewCommand(); }
    static MSyntax newSyntax();
    MStatus doIt(const MArgList& args) override;
    bool isUndoable() const override { return false; }

    static const char* name; // "bvRenderView"
};
