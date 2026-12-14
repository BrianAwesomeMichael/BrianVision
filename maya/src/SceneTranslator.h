#pragma once

// Turns the Maya scene into a bv::Scene: meshes (split by shading group), materials and their
// file textures, lights, the camera, and the BrianVision render settings.

#include "bv/scene.h"

#include <maya/MDagPath.h>
#include <maya/MObject.h>
#include <maya/MObjectHandle.h>

#include <string>
#include <vector>

// A number that changes when a mesh's shape does (its points and counts, in its own space): for
// telling "moved" from "reshaped". 0 if it can't be read.
uint64_t meshShapeHash(const MObject& mesh);

// Where each of these objects is now (IPR: objects were moved). False if one is gone.
bool instanceTransforms(const std::vector<MDagPath>& paths, std::vector<bv::Transform>& transforms);

struct TranslatedScene
{
    bv::Scene scene;
    bv::RenderSettings settings;
    std::vector<std::string> warnings;
    // The Maya node each material came from (same order as scene.materials; null for the
    // default material). Lets IPR re-read materials without walking the meshes again.
    std::vector<MObjectHandle> materialNodes;
    bool cameraFacingParticles = false;
    bool particleMaterialOverrides = false;
    bool clipGeometry = false;
    bool needsFullRead = false; // IPR: some material can't be re-read on its own (a material blender)
    // The object each instance came from (same order as scene.instances), so IPR can move objects
    // without reading the scene again; and their transforms now (filled by instanceTransforms).
    std::vector<MDagPath> instancePaths;
    std::vector<std::pair<MObjectHandle, uint64_t>> meshHashes; // each mesh read and its meshShapeHash
    std::vector<bv::Transform> transforms;
    uint32_t meshCount = 0;
    uint32_t meshesReused = 0;
    uint32_t meshesSameLayout = 0; // meshes that only changed shape: triangles and uvs kept from the last read    // meshes unchanged since the last read (copied from memory, not read from Maya)
    uint32_t particleCount = 0;   // Maya particles and Alembic points
    uint32_t curveCount = 0;      // hair strands (curve sets, hair systems)
    uint32_t instancedCopies = 0; // copies of meshes made by particle instancers
    uint32_t triangleCount = 0;

    // Output settings from Render Settings (bvRenderGlobals).
    struct Output
    {
        int aovMode = 1;         // 0 off, 1 on, 2 batch renders only
        uint32_t aovMask = 0;    // AOVs ticked (settings.aovMask has them only when they apply)
        uint32_t cryptoMask = 0; // Cryptomatte types ticked (same rule)
        bool denoise = false;    // write the denoised beauty
        bool multilayer = false; // AOVs as layers of the beauty file (else one file each)
        bool halfFloat = true;   // 16-bit EXR channels
        bool zip = true;         // ZIP-compressed EXR
        float previewSeconds = 0.5f;
        // Render modes (Redshift's): bucket + adaptive for final renders and/or the Render View.
        bool bucketFinal = true, bucketInteractive = false;
        uint32_t progressiveSamples = 512, minSamples = 16, maxSamples = 1024, bucketSize = 128;
        uint32_t bucketOrder = 1; // Horizontal, Spiral (from the centre), Hilbert
        float adaptiveThreshold = 0.01f;
        // Colour management (Maya's preferences): the view transform the Render View shows with.
        std::string viewTransform = "sRGB gamma";
        // The view baked into a table file by OpenColorIO (brianvision/ocio.py); empty = none,
        // the Render View then uses its built-in approximation of the named view.
        std::string viewLut;
        // Camera extras from the Render Settings (photographic exposure, vignetting, bokeh blades).
        float cameraExposure = 1.0f, vignetting = 0.0f, bladeAngle = 0.0f;
        // Motion blur (rendered): shutter open / close in frames from the current frame.
        bool motionBlur = false, deformationBlur = true;
        double shutterOpen = -0.25, shutterClose = 0.25;
        // Post FX: the settings text, whether batch files get it, and the AOVs it needs.
        std::string postFx;
        bool postFxInFile = true;
        // Depth AOV as Redshift's: 0 Z (cm), 1 normalized between Min and Max, 2 normalized inverted; the range
        // (the camera's clip planes with Use Camera Near/Far); background black whatever the mode.
        int depthMode = 0;
        bool depthCameraRange = true, depthEnvBlack = false;
        float depthMin = 0.0f, depthMax = 10000.0f;
        // AOVs nothing in this scene can make (no subsurface material: SSS...), bit per AovId.
        uint32_t emptyAovs = 0;
        // Clamp Colour AOVs (Redshift's aovMaxOverbright): light passes saved with no channel above this;
        // 0 = off. The beauty and data passes (depth, normals...) are never clamped.
        float aovClamp = 0.0f;
        // Skip AOVs the Scene Can't Have: ticked passes that would be black are taken out of aovMask.
        bool aovAutoSkip = true;
        // Denoiser guides (albedo + normal, float) for compositing-side denoisers: off = not written. On: written to
        // a "_guides" folder beside the frames (<frame>.albedo.exr / .normal.exr).
        bool writeGuides = false;
        uint32_t postMask = 0;
        uint32_t bladeCount = 0;
    } output;
};

// camera: the camera to render through. width/height: image size in pixels.
// includeMeshes = false reads only lights, camera and settings (quick; for IPR updates) and
// returns true.
bool translateMayaScene(const MDagPath& camera, uint32_t width, uint32_t height, TranslatedScene& out,
                        bool includeMeshes = true, bool renderView = false);

// Sets settings for progressive (samples = Progressive Passes) or bucket rendering (adaptive between
// Samples Min and Max, Threshold, Bucket Size), from the Render Settings read into out.output.
void applyRenderMode(TranslatedScene& scene, bool bucket);

// One material node on its own (swatches, IPR shading updates). Its shader nodes are added to
// into.scene.shaderNodes and its warnings to into.warnings. A texture or utility node gives a
// plain material showing it (for its swatch).
bv::Material translateMaterial(const MObject& shader, TranslatedScene& into);
