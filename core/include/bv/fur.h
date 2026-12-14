#pragma once

// Procedural fur: hair grown on a mesh from two maps and a set of parameters (the "Fur" node).
// Runs on the CPU when a scene is read; the result is an ordinary CurveSet plus a hair Material.
//
// Maps follow the Shared Groom Map Spec v2 (docs/fur/GROOM_SPEC.md, shared with Michelangelo):
//   Groom Map: R, G = direction along U / V (0.5 = none), B = length, A = density.
//   Style Map: R = flatness, G = curl, B = clump, A = frizz.
// Every value multiplies its parameter; a missing map is 1.0 everywhere (direction: none).
// Units: cm (the scene's), angles in degrees.

#include "bv/scene.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace bv
{

// Float RGBA, sampled bilinearly and clamped at each image's edges. Row 0 is the top of the image,
// so v = 0 is the bottom row (as the renderer's textures).
struct FurImage
{
    int width = 0, height = 0;
    std::vector<float> rgba; // width * height * 4
    std::string path;
    std::map<int, FurImage> tiles;
    bool valid() const { return !tiles.empty() || (width > 0 && height > 0 && rgba.size() == size_t(width) * size_t(height) * 4); }
    void sample(float u, float v, float out[4]) const;
    // tileUv selects the tile at a triangle edge. Returns false without writing out when the image is missing.
    bool trySample(Vec2 uv, Vec2 tileUv, float out[4]) const;
};

// Reads PNG (8 or 16 bit), JPG, TGA, BMP, HDR, EXR. colour = false: data, values as stored (0..1 for
// integer files). colour = true: 8- and 16-bit files are sRGB-decoded to linear. False + error on failure.
bool loadFurImage(const std::string& path, bool colour, FurImage& out, std::string& error);

struct FurMaps
{
    FurImage groom;    // MAP 1
    FurImage style;    // MAP 2
    FurImage color;    // root colour (linear)
    FurImage tipColor; // tip colour (linear)
};

// File names of the maps (what a .fur.json names, and what the Maya node holds).
struct FurMapPaths
{
    std::string groom, style, color, tipColor;
};

struct FurParams
{
    // --- generation ---
    float density = 100.0f;       // hairs per cm^2 where Groom A = 1
    uint32_t maxHairs = 2000000;  // safety cap: above it hairs are thinned (stable subset, thickened to keep the look)
    uint32_t seed = 1;
    float length = 1.0f;          // cm
    float lengthVariance = 0.2f;  // 0..1: each hair is 1 - variance x random of its length
    float thicknessRoot = 0.006f; // cm, diameter (60 micron)
    float thicknessTip = 0.002f;
    uint32_t segments = 8;        // per hair
    // Auto LOD: fewer segments for hairs small on screen (lodCamera / lodPixelAngle must be set).
    bool autoLod = false;
    float lodPixelsPerSegment = 4.0f;
    Vec3 lodCamera{0, 0, 0};      // camera position in the mesh's object space
    float lodPixelAngle = 0.0f;   // radians per pixel (0 = no LOD)

    // --- direction ---
    float defaultDirection = 90.0f; // degrees in UV when the Groom map gives none: 0 = +U, 90 = +V
    bool gravityWhenNoDirection = false; // no direction: lean downhill (world gravity on the surface) instead
    float maxLean = 90.0f;          // degrees: lean at flatness 1
    float directionNoise = 0.0f;    // degrees: the comb direction turns by up to this
    float directionNoiseScale = 1.0f; // cm: size of the noise's swirls

    // --- gravity ---
    float gravity = 0.0f;           // 0 none; 1 = the tip points ~45 degrees further down
    Vec3 gravityDirection{0, -1, 0}; // world down in the mesh's object space (the host transforms it)

    // --- curl ---
    float curlRadius = 0.0f;        // cm
    float curlFrequency = 2.0f;     // turns per cm of hair
    float curlRandomness = 0.3f;    // 0..1: per-hair spread of frequency and radius
    float curlStart = 0.0f;         // fraction along the hair where curl begins (it sets in over the next 10%)

    // --- clump ---
    uint32_t clumpCount = 0;        // clumps over the whole surface (0 = none)
    float clumpAmount = 0.0f;       // 0..1: how far hairs are pulled to their clump's centre hair
    float clumpShape = 1.0f;        // pull along the hair = t^shape (higher: only the tips clump)

    // --- frizz ---
    float frizzRoot = 0.0f, frizzTip = 0.0f; // cm of random displacement at root / tip
    float frizzFrequency = 4.0f;    // wiggles per cm of hair

    // --- colour ---
    Vec3 defaultColor{0.35f, 0.22f, 0.12f}; // root colour where there is no Color Map (linear)
    Vec3 tipTint{1, 1, 1};          // the tip colour (Tip Color Map, else the root colour) is multiplied by this
    float rootTipBlend = 0.5f;      // 0 = root colour all along; 1 = blends over the whole hair; 0.3 = the last 30%
    float hueVariation = 0.0f;      // degrees, +- per hair
    float valueVariation = 0.0f;    // 0..1, +- per hair (brightness)

    // --- shading (Chiang et al. 2016 hair: R, TT, TRT) ---
    uint32_t colorMode = 0;         // 0 = colour from maps / Default Color; 1 = melanin
    float melanin = 0.3f, pheomelanin = 0.2f;
    Vec3 dyeColor{1, 1, 1};         // tints the fibre (melanin mode)
    float specularStrength = 1.0f;  // surface reflection (R lobe)
    Vec3 specularTint{1, 1, 1};
    float longitudinalRoughness = 0.25f, azimuthalRoughness = 0.4f;
    float cuticleTilt = 3.0f;       // degrees
    float ior = 1.55f;
    float transmission = 1.0f;      // light through the fibre (TT lobe)

    // --- per-hair spread (Redshift GeoFur's Variation settings; all off = the Fur node as before) ---
    float tiltVariation = 0.0f;     // degrees: each hair tilts off its start direction by up to this (x sqrt(random)),
                                    // towards a random side; kept above the surface
    bool lengthVarianceBothWays = false; // lengthVariance spreads lengths 1 +- variance (GeoFur) instead of 1 - variance x random
    float thicknessVariance = 0.0f; // 0..1: each hair's thickness x (1 +- variance)
    float gravityVariance = 0.0f;   // 0..1: each hair's gravity x (1 +- variance)
    float taperPower = 1.0f;        // thickness goes root -> tip along t^power (1 = straight; GeoFur ~4: thins near the end)
    float rootOffset = 0.0f;        // cm: roots moved along the normal (GeoFur Surface Offset)
    float densityNoise = 0.0f;      // 0..1: hairs removed in a smooth noise pattern, up to this share (GeoFur Density Variation)
    float densityNoiseScale = 1.0f; // cm: size of that pattern

    // --- preview / performance ---
    float keepFraction = 1.0f;      // share of hairs generated (viewport % display); stable subset
    bool guidesOnly = false;        // only the clump guides (viewport)
    float memoryBudgetMb = 4096.0f; // estimated GPU memory for this fur; above it hairs are thinned
    bool ribbons = false;           // flat camera-facing ribbons: not built yet, round tubes are used
};

// Where one hair grows: a triangle and barycentrics (weights of its 2nd and 3rd corners), so the same
// hair can be grown again on a deformed copy of the mesh.
struct FurRoot
{
    uint32_t triangle = 0;
    float b1 = 0, b2 = 0;
    uint32_t id = 0;       // stable per hair (random numbers are drawn from it)
    float keep = 0;        // 0..1 stable random: kept when keep < the thinning fraction
};

struct FurStats
{
    size_t candidates = 0; // roots before the density map
    size_t hairs = 0;
    size_t points = 0;
    size_t clumps = 0;
    float thinning = 1.0f; // fraction kept by the cap / memory budget (1 = all)
    double scatterSeconds = 0, growSeconds = 0;
    size_t estimatedBytes = 0; // GPU memory estimate of the result
    std::vector<std::string> warnings;
};

// Roots for a mesh (the rest pose: counts and places depend only on it). Deterministic per seed.
std::vector<FurRoot> scatterFurRoots(const Mesh& rest, const FurParams& p, const FurMaps& maps, FurStats& stats);

// Grows the hair of `roots` on `mesh` (same triangles as the rest mesh) into `out` (object space of the mesh),
// adds per-strand attributes "furRootColor" and "furTipColor". out.materialId is left as it is.
// `rest` (may be the same mesh) places the clump centres so clumps don't jump on a deforming mesh.
// If `meshEnd` is given (same topology: the mesh at shutter close, `mesh` at open), also fills out.motion
// (end - start per point) and puts the points half way (as Mesh::motion).
void growFur(const Mesh& mesh, const Mesh& rest, const std::vector<FurRoot>& roots, const FurParams& p,
             const FurMaps& maps, CurveSet& out, FurStats& stats, const Mesh* meshEnd = nullptr);

// Both of the above.
FurStats generateFur(const Mesh& mesh, const FurParams& p, const FurMaps& maps, CurveSet& out,
                     const Mesh* rest = nullptr, const Mesh* meshEnd = nullptr);

// The hair material for these parameters. Colour mode 0 reads the per-strand root / tip colours through
// shader nodes appended to `nodes` (Scene::shaderNodes).
Material furMaterial(const FurParams& p, std::vector<ShaderNode>& nodes, const std::string& name = "fur");

// The clump guides' strands only (viewport "guides only"; also used by the tests).
void growFurGuides(const Mesh& mesh, const FurParams& p, const FurMaps& maps, CurveSet& out);

// .fur.json (docs/fur/GROOM_SPEC.md): parameters and map file names. Keys not present keep their values.
// Relative map paths are made relative to the preset's folder. False + error on a bad file.
bool loadFurPreset(const std::string& path, FurParams& p, FurMapPaths& maps, std::string& error);

// Loads every map that has a path. Warnings for files that fail (the map then counts as missing).
void loadFurMaps(const FurMapPaths& paths, FurMaps& maps, std::vector<std::string>& warnings);

} // namespace bv
