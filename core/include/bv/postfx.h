#pragma once

// Post effects on a finished (or in-progress) render, live in the Render View and in batch renders
// (run on the GPU: Renderer::postFx, core/src/postfx_gpu.cu):
// the render passes recombined like a comp (each light pass with a blend mode, an amount that may
// go past 1, blur, chroma, tint), then global effects: exposure, fake depth of field and motion
// blur from the Depth and Motion Vectors passes, Holy Diffusion and Glow (after the user's After
// Effects effects of those names), chroma shift and vignette. CPU, multithreaded; linear light.
//
// Settings travel as plain text (saved on the Render Settings node, edited by the Render View's
// Post FX panel). One effect per line, then name/value pairs:
//     post 1
//     exposure 0.5
//     pass reflections blend add amount 1.5 blur 4 depthBlur 0 chroma 0 tint 1 1 1 on 1
//     diffusion on 1 mode 0 intensity 0.2 radius 3 falloff 2 threshold 1 source beauty
//     glow on 1 intensity 0.5 threshold 2 softness 0.5 radius 2 tint 1 0.9 0.8 source beauty
//     dof on 1 focus 100 strength 8 maxBlur 20
//     motion on 1 shutter 0.5 samples 16
//     chroma on 1 amount 4
//     vignette on 1 amount 0.4 softness 0.5
//     grade on 1 temperature 0 tint 0 contrast 1 saturation 1 highlights 0 shadows 0
//     levels inBlack 0 inWhite 1 gamma 1 outBlack 0 outWhite 1
//     curve 0 0 0.25 0.22 0.75 0.8 1 1        (points x y on display values, 0..1)
//     group 1 pSphere1 tube3                   (group 1 = these objects; then:)
//     pass reflections group 1 blur 8 ...      (this pass's settings on those objects only, instead of the
//                                               whole-image line for the same pass)
//     pass depth blend multiply depthNear 0 depthFar 400 invert 1 tint 0.6 0.7 1
//                                              (the Depth pass as a layer: black at Near, white at Far and
//                                               beyond, x tint; e.g. Screen = fog, Multiply + invert = darker
//                                               with distance. Blend "none" (its default) leaves the image alone)
//     Pass lines are applied top to bottom: their order is the layer order.
//     render all 1                             (all light passes, else only the adjusted ones)
//     guides 1                                 (guide passes rendered too, to look at)
// Radii in percent of the image width (so they look the same at any resolution), blur in pixels.

#include <map>
#include <string>
#include <vector>

namespace bv
{

enum class PostBlend
{
    Add,
    Screen,
    Multiply,
    SoftLight,
    Overlay,
    Normal, // replace (lerp by amount)
    None    // no effect on the image (the pass is only looked at or saved)
};

struct PostPass
{
    std::string key; // AOV key (diffuse_lighting, reflections, ..., sss_scatter, diffuse_filter, ao)
    int group = 0;   // 0 = the whole image; else only the objects of that group (PostFxSettings::groups)
    bool on = true;
    PostBlend blend = PostBlend::Add;
    float amount = 1.0f;    // opacity; past 1 boosts
    float blur = 0.0f;      // pixels
    float depthBlur = 0.0f; // extra blur (pixels) growing with distance (fake glossy blur)
    float chroma = 0.0f;    // pixels of red/blue split at the image edge
    float tint[3] = {1, 1, 1};
    // Guided by the render (normals and depth are always there; the object ID and ray distances
    // are small passes rendered when asked):
    bool edgeAware = true;     // blurs stop at edges: other objects, different normals (keeps bump), depth jumps
    float distanceBlur = 0.0f; // extra blur growing with how far the reflection / refraction ray went (glossy-like)
    float dispersion = 0.0f;   // red / blue split growing with how deep the light went into the object
    // Refractions: smear along the way the glass bends the picture (the Refraction Vector pass), as rough
    // glass does: 1 = a smear as long as the bend itself.
    float bendBlur = 0.0f;
    // Reflections: a blurred reflection keeps the surface's relief: brighter on the tops of bumps and
    // outward curves, darker in the hollows (from the normals; no AO pass needed).
    float bumpFollow = 0.0f;
    // A blur averages a highlight down; with this the bright parts count for more (the blur is done on
    // values raised to 1 + highlights, as a lens blurs light before the film clips it), so the middle of
    // a blurred highlight stays hot. 0 = plain blur.
    float highlights = 0.0f;
    // Reflections / specular: in the blur, pixels count by how strongly their surface reflects (the
    // Reflection Strength guide, raised to 2 x this), and the result is divided by the blurred
    // weights. A strong reflection then spreads over its weaker surroundings at full strength
    // instead of being averaged down by them. 0 = plain blur.
    float holdStrength = 0.0f;
    // Spread (px): bright light pushed outward at full strength (a soft "grow", the source stays crisp;
    // Blur feathers instead). With Follow Bumps the spread is kept off the hollows of the bumps.
    float spread = 0.0f;
    // The Depth pass as a layer: 0 at depthNear cm, 1 at depthFar cm and beyond (background too);
    // depthFar <= depthNear = automatic (twice the picture's typical depth). invert swaps black and white.
    float depthNear = 0.0f, depthFar = 0.0f;
    bool invert = false;
    bool envBlack = false; // the background black whichever way round (Redshift's Set Environment Rays to Black)
};

struct PostFxSettings
{
    bool enabled = false;
    // Not part of the text: show one pass alone WITH its own settings (blur, tint, amount, its object groups),
    // on black, without the whole-image effects (the Render View's eye buttons). Empty = the whole picture.
    std::string solo;
    float exposure = 0.0f; // stops
    std::vector<PostPass> passes;
    std::map<int, std::vector<std::string>> groups; // group number -> object names

    struct Diffusion
    {
        bool on = false;
        int mode = 0;          // 0 Camera Accurate (energy conserving), 1 Creative Bloom (additive)
        float intensity = 0.2f;
        float radius = 3.0f;   // % of width
        int falloff = 2;       // 0 Gaussian, 1 Soft Halo, 2 Inverse Square, 3 Long Tail, 4 Tight
        float threshold = 1.0f; // Creative Bloom: only light above this
        std::string source = "beauty";
    } diffusion;

    struct Glow
    {
        bool on = false;
        float intensity = 0.5f;
        float threshold = 2.0f;
        float softness = 0.5f;
        float radius = 2.0f; // % of width
        float tint[3] = {1, 1, 1};
        std::string source = "beauty";
    } glow;

    struct Dof
    {
        bool on = false;
        float focus = 100.0f; // cm along the view (Depth pass)
        float strength = 8.0f; // blur (px) of something twice as far as the focus
        float maxBlur = 24.0f;
        std::string focusObject; // a Maya transform: focus = its distance along the view (set by Maya)
        int blades = 0;         // bokeh shape: 0 round, else polygon
        float rotation = 0.0f;  // degrees
        float boost = 0.0f;     // bright spots bloom into visible bokeh (0 off)
        float boostThreshold = 1.0f;
    } dof;

    // Grading of the whole image (after the effects, before the vignette). Levels and the curve
    // work on display-like values (a 2.2 curve; values above 1 continue straight).
    struct Grade
    {
        bool on = false;
        float temperature = 0.0f, tint = 0.0f; // -100..100: warmer / cooler, magenta / green
        float contrast = 1.0f, saturation = 1.0f;
        float highlights = 0.0f, shadows = 0.0f; // -1..1 stops on the bright / dark parts
        float inBlack = 0.0f, inWhite = 1.0f, gamma = 1.0f, outBlack = 0.0f, outWhite = 1.0f;
        std::vector<float> curve; // x0 y0 x1 y1 ...; empty = straight
    } grade;

    bool renderAllPasses = true; // false: only the passes adjusted here are rendered (faster)
    // The guide passes rendered as well, to look at (the Post FX panel's Guides buttons): normals,
    // depth, object ID, reflection distance, refraction depth. Text: "guides 1".
    bool guides = false;

    struct Motion
    {
        bool on = false;
        float shutter = 0.5f; // fraction of a frame
        int samples = 16;
    } motion;

    struct Chroma
    {
        bool on = false;
        float amount = 3.0f; // pixels at the image edge
    } chroma;

    struct Vignette
    {
        bool on = false;
        float amount = 0.4f;
        float softness = 0.5f;
    } vignette;
};

// Parses / writes the text form above. Unknown lines and names are skipped.
PostFxSettings parsePostFx(const std::string& text);
std::string postFxText(const PostFxSettings& s);

// True if a pass's settings change the image (unchanged passes cancel out of the comp).
bool passAdjusted(const PostPass& p);

// The passes the settings need (light passes for the comp, depth / motion vectors for the fakes).
std::vector<std::string> postFxNeededPasses(const PostFxSettings& s);

// The light passes: added together they make the beauty.
bool isLightPass(const std::string& key);

} // namespace bv
