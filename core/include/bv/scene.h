#pragma once

// The scene as the renderer receives it from a host (the test scenes, later Maya).
// Plain CPU data; the renderer copies it to the GPU.
//
// Units: centimetres, Y up (as in Maya).

#include "bv/shader_ops.h"
#include "bv/vdb.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bv
{

uint32_t objectCryptoId(const std::string& name);

struct Vec2
{
    float x = 0, y = 0;
};

struct Vec3
{
    float x = 0, y = 0, z = 0;
};

// --- textures ---------------------------------------------------------------------------

enum class ColorSpace
{
    Auto,   // 8-bit files: sRGB for colours, raw for data (roughness, normals, bump); float files: linear
    SRGB,   // sRGB-encoded colours
    Linear, // linear colours (no conversion)
    Raw,    // data: never converted (same as Linear, but says what it is)
    ACEScg  // linear ACEScg colours (already in the ACES rendering space)
};

// Which part of the image a single-value input (roughness, metalness...) reads.
enum class TextureChannel
{
    Luminance, // colour images: brightness; single-channel images: the value
    R,
    G,
    B,
    A
};

// What's plugged into a material input: an image file, or a shader node (Scene::shaderNodes).
// Neither (empty path, node -1) means "not connected".
// "<UDIM>" in the path loads every matching tile (1001, 1002, ...).
struct TextureRef
{
    std::string path;
    ColorSpace colorSpace = ColorSpace::Auto;
    // Colours only: the file's colours -> the rendering space, as rows of a 3x3 matrix applied after
    // the sRGB / linear decode. Set by a host that knows the file's colour space exactly (Maya asks
    // OpenColorIO). Without it: Rec.709 -> ACEScg when Scene::renderInAcescg, else nothing.
    bool hasMatrix = false;
    float matrix[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    TextureChannel channel = TextureChannel::Luminance;
    Vec2 uvScale{1, 1};  // tiling
    Vec2 uvOffset{0, 0};

    int32_t node = -1;      // a shader node instead of a file (index into Scene::shaderNodes)
    uint32_t component = 0; // which of the node's outputs: 0 colour, 1..4 = r, g, b, alpha

    // A channel of a Michelangelo node network instead (index into Scene::mnodes; channel = mnode's
    // channel number: 0 Colour, 1 Metal, 2 Rough, 3 AO, 4 Opacity, 5 Emission, 6 Height, 7 SSS,
    // 8 SSSColour, 9 Mask, 10 Sculpt). A material takes its channels from one network.
    int32_t mnode = -1;
    uint32_t mnodeChannel = 0;

    bool connected() const { return !path.empty() || node >= 0 || mnode >= 0; }
};

// --- shader nodes -----------------------------------------------------------------------

// One input of a shader node: another node's output, or a plain value.
struct NodeInput
{
    int32_t node = -1;      // feeding node (index into Scene::shaderNodes), -1 = use `value`
    uint32_t component = 0; // 0 = the node's RGBA as is; 1..4 = its r, g, b or a (spread to all four)
    std::array<float, 4> value{0, 0, 0, 0};

    void set(float r, float g, float b, float a = 1.0f) { value = {r, g, b, a}; }
    void set(float v) { value = {v, v, v, v}; }
};

// A texture or utility node (noise, ramp, ambient occlusion, layers, maths...). What `op` does
// and what the inputs and settings mean: see shader_ops.h. Graphs must not loop.
struct ShaderNode
{
    std::string name; // for messages
    uint32_t op = OpFile;
    std::array<NodeInput, kNodeInputs> in{};
    std::array<float, kNodeFloats> f{};
    std::array<int32_t, kNodeInts> i{};
    std::vector<float> table; // ramp keys and curves (layout per op in shader_ops.h)
    TextureRef file;          // OpFile: the image (its uvScale/uvOffset are ignored; use f0..f3)
    std::string attribute;    // OpAttribute: vertex colour set / particle / user data name
};

// --- materials --------------------------------------------------------------------------

// A value a material writes to a custom pass (Store Color / Scalar / Integer To AOV) at the camera's first hit.
struct AovStore
{
    uint32_t slot = 0;      // index into Scene::customAovs
    Vec3 value{0, 0, 0};    // when nothing is connected (a scalar / integer: all three the same)
    TextureRef texture;     // or a texture / shader node
};

// The Standard Material. Parameter names follow OpenPBR; the Redshift Standard Material
// name is given where it differs, since the Maya side will show Redshift's names.
// The Redshift names are from memory and must be checked against a real Redshift
// install before the Maya plugin and the scene converter rely on them.
// Colours are linear. Defaults are OpenPBR's.
//
// A connected texture REPLACES the value next to it (as a connection does in Maya).
struct Material
{
    std::string name;

    // A whole Michelangelo surface on this material, its channels in fixed places (bvrender --mnode).
    // Maya's bvMNode node instead wires single channels to inputs (TextureRef::mnode).
    // Each override is "label=value" (RGB: r,g,b).
    std::string mnodeFile;
    std::vector<std::string> mnodeSettings;

    // Base
    float baseWeight = 1.0f;
    Vec3 baseColor{0.8f, 0.8f, 0.8f};
    TextureRef baseColorTexture;
    float metalness = 0.0f;
    TextureRef metalnessTexture;
    // Rough diffuse: 0 = plain Lambert. Above 0: EON (OpenPBR's energy-preserving Oren-Nayar), 1 = very rough
    // (dusty, chalky: flatter, a little brighter towards the light and the viewer). Below 0: the classic Oren-Nayar
    // (Redshift's "Oren-Nayar", its default diffuse model and the classic Material's), roughness = -value: much
    // darker under a light from the side, as Redshift's (sigma = pi x roughness, measured).
    float diffuseRoughness = 0.0f;

    // Reflection (Redshift: refl_weight, refl_color, refl_roughness, refl_ior, refl_aniso, refl_aniso_rotation)
    float specularWeight = 1.0f;
    Vec3 specularColor{1, 1, 1}; // also the edge tint of metals
    TextureRef specularColorTexture;
    float specularRoughness = 0.3f;
    TextureRef specularRoughnessTexture;
    float specularIor = 1.5f;
    float specularAnisotropy = 0.0f; // 0 = round highlights, 1 = fully stretched along the tangent
    TextureRef specularAnisotropyTexture;
    float specularRotation = 0.0f; // 0..1 = 0..360 degrees, turns the stretch direction

    // Thin film on the reflection (soap bubble, oil, beetle shells, some tissue sheens)
    float thinFilmWeight = 0.0f;
    float thinFilmThickness = 500.0f; // nanometres
    TextureRef thinFilmThicknessTexture; // 0..1 of the value above
    float thinFilmIor = 1.4f;

    // Refraction (Redshift: refr_weight, refr_color, and an absorption depth setting)
    float transmissionWeight = 0.0f;
    Vec3 transmissionColor{1, 1, 1};
    TextureRef transmissionColorTexture;
    float transmissionDepth = 0.0f; // cm. 0 = colour at the surface; >0 = colour builds up inside
    float transmissionRoughness = -1.0f; // refraction's own roughness (Redshift refr_roughness); < 0 = specular's

    // Subsurface (Redshift: ms_amount, ms_color, ms_radius, ms_radius_scale)
    float subsurfaceWeight = 0.0f;
    TextureRef subsurfaceWeightTexture;
    Vec3 subsurfaceColor{0.8f, 0.8f, 0.8f};
    TextureRef subsurfaceColorTexture;
    Vec3 subsurfaceRadius{1.0f, 0.5f, 0.25f}; // how far light travels inside, per channel
    float subsurfaceScale = 1.0f;             // cm; multiplies the radius
    // A texture that multiplies the radius per point (Redshift's Scatter Radius map; 0 = no spread there).
    // Not together with thin film on the same material (it rides in thin film's texture slot on the GPU).
    TextureRef subsurfaceRadiusTexture;

    // Sheen
    float sheenWeight = 0.0f;
    bool subsurfaceAllObjects = false; // light also spreads to / from other objects that have subsurface (Redshift: All Objects)
    bool rsSheen = false; // sheen drawn as the classic Redshift Material's (weaker, no rise at grazing angles)
    Vec3 sheenColor{1, 1, 1};
    TextureRef sheenColorTexture;
    float sheenRoughness = 0.3f;

    // Coat
    float coatWeight = 0.0f;
    TextureRef coatWeightTexture;
    Vec3 coatColor{1, 1, 1}; // tints what's under the coat (OpenPBR / Redshift Standard; classic: coat_transmittance)
    Vec3 coatTint{1, 1, 1};  // tints the coat's own reflection (Redshift's classic Material: coat_color)
    // Redshift's classic Material in a metal Fresnel mode keeps its diffuse under the metal's
    // reflection (diffuse colour x weight, lit by what the metal doesn't reflect). Black = none.
    Vec3 diffuseUnderMetal{0, 0, 0};
    float coatRoughness = 0.0f;
    TextureRef coatRoughnessTexture;
    float coatIor = 1.6f;

    // Emission (Redshift: emission_weight, emission_color)
    float emissionWeight = 0.0f;
    Vec3 emissionColor{1, 1, 1};
    TextureRef emissionColorTexture;

    // Opacity (Redshift: opacity_color): 1 = solid, 0 = not there at all. For cutouts;
    // see-through materials should use refraction instead.
    float opacity = 1.0f;
    TextureRef opacityTexture;

    // Normal map: tangent space, OpenGL style (green = up) unless flipped.
    TextureRef normalMap;
    float normalMapStrength = 1.0f;
    bool normalMapFlipY = false; // true for DirectX-style maps (green = down)
    bool normalMapWorld = false; // normalMap gives world-space normals (Round Corners), not tangent-space

    // Bump map: a height image. bumpHeight = how many cm white is above black.
    TextureRef bumpMap;
    float bumpHeight = 0.1f;

    // Thin-walled (Redshift: refr_thin_walled): no inside. Refraction doesn't bend, and
    // subsurface becomes light passing through, like a membrane or a leaf.
    bool thinWalled = false;

    // Redshift's classic Material: highlight shape (BRDF) Beckmann instead of GGX (sharper peak,
    // no long glow), for the reflection/refraction and for the coat; and Skip Inside Reflections
    // (inside glass, rays only refract: light that would reflect inside is dropped).
    bool beckmann = false;
    bool coatBeckmann = false;
    // Ashikhmin-Shirley highlight shape (Redshift's third choice) for the reflection / coat. Refraction
    // keeps Beckmann.
    bool ashikhmin = false;
    bool coatAshikhmin = false;
    // A reflection strength curve instead of the IOR's Fresnel (Redshift's Car Paint and Architectural "BRDF
    // curve"): facing + (edge - facing) x (1 - cos)^curve. Curve 0 = off (the IOR's Fresnel). For the base
    // reflection and its own for the coat.
    float specularCurveFacing = 0.0f, specularCurveEdge = 1.0f, specularCurve = 0.0f;
    float coatCurveFacing = 0.0f, coatCurveEdge = 1.0f, coatCurve = 0.0f;
    // The metal's colour is the base colour alone, not x base weight (Redshift Car Paint's flakes: the paint's
    // diffuse weight doesn't dim them). Full programs only.
    bool metalFullColour = false;
    // Values written to custom passes (Store ... To AOV wrapped around this material). At most 8.
    std::vector<AovStore> aovStores;

    // Shadow catcher (Redshift's Matte Shadow Catcher). The camera sees the background (this colour, or what is
    // behind: dome / back plate) darkened towards catcherShadow by how much the lights are blocked here, and the
    // alpha mixed the same way from catcherBackgroundAlpha to catcherShadowAlpha. Other rays see the material's
    // plain diffuse (baseColor).
    bool shadowCatcher = false;
    bool catcherBackgroundIsEnvironment = false;
    Vec3 catcherBackground{0, 0, 0};
    float catcherBackgroundAlpha = 0.0f;
    Vec3 catcherShadow{0, 0, 0};
    float catcherShadowAlpha = 1.0f;
    bool skipInsideReflections = false;
    // Subsurface that spreads light along the surface around where it came in (a diffusion
    // profile, as Redshift's point-based and ray-traced SSS do), instead of the random walk
    // through the inside. Light can't cross a thin part and leave on the far side, which is what
    // makes the walk lose colour on thin tubes compared with Redshift. subsurfaceRadius x
    // subsurfaceScale is then the profile's width (Burley's d) per channel.
    bool subsurfaceSpread = false;
    // Matching Redshift (measured against Redshift renders; on for Redshift materials):
    // rsTransmission: light through glass isn't reduced by what the surface reflects (Redshift's glass
    // is brighter than physics: ours lost ~14% more in a glass cube over a mirror).
    // rsMetalness: the reflection weight doesn't dim the metal (Redshift's Metalness mode keeps it).
    bool rsTransmission = false;
    bool rsMetalness = false;

    // Material blender (Redshift's Material Blender): when blendBase >= 0 this material is the base
    // material (index into Scene::materials) with up to 6 layers on top, each another material
    // shown where its mask (0..1, a texture or shader node) says. All the other settings above are
    // ignored. Layer materials can't be blenders themselves.
    int32_t blendBase = -1;
    std::vector<std::pair<uint32_t, TextureRef>> blendLayers;
    // Bit k set: blendLayers[k] is added on top of what's below (Redshift's Additive Mode) instead of
    // laid over it.
    uint32_t blendAdditive = 0;
    // What shadow rays see of the blend (they see the base material otherwise): the opacity an Add Shader
    // works out from its parts (1 - everything see-through in it, at least 0). Negative = the base's.
    float blendShadowOpacity = -1.0f;

    // Displacement (from the shading group's displacement shader): meshes that allow it are
    // moved along their normals by the map's value, remapped from oldRange to newRange, times
    // displacementScale (cm) and the object's own scale (Mesh::displacementScale).
    TextureRef displacement;
    float displacementScale = 1.0f;
    float displacementOldMin = 0.0f, displacementOldMax = 1.0f;
    float displacementNewMin = 0.0f, displacementNewMax = 1.0f;
    // Vector displacement: the map's red / green / blue move the surface in three directions
    // (overhangs, undercuts) instead of a height along the normal. 0 = height; 1 = the object's own
    // x / y / z; 2 = tangent space: red along the surface's u direction, green along the normal,
    // blue along the other surface direction (needs UVs).
    int displacementVector = 0;

    // Hair (Redshift's Principled Hair: Chiang et al. 2016). For hair strands (CurveSet) and hair cards
    // (meshes: the fibres then run along the surface's tangent / u direction). When on, the inputs above
    // that are used mean: baseColor (+ texture) = the hair colour used when hairAlbedoMix > 0, metalness
    // (+ texture) = melanin amount 0..1, specularRoughness (+ texture) = longitudinal roughness (how far
    // highlights spread along the hair), specularIor = the fibre's IOR. Everything else is ignored.
    bool hair = false;
    float hairPheomelanin = 0.5f;   // red-yellow pigment amount 0..1 (Redshift's pheomelanin; adds to melanin's darkness)
    float hairAlbedoMix = 0.0f;     // 0 = colour from melanin, 1 = from baseColor
    float hairRoughnessA = 0.3f;    // azimuthal roughness (around the fibre): softer, more diffuse look
    float hairCuticle = 3.0f;       // cuticle tilt, degrees (shifts the highlights along the hair)
    Vec3 hairTint{1, 1, 1};         // dye on top (1 = none)
    // Per-lobe colour (1 = physical): surface reflection, light through the fibre, inner bounces.
    Vec3 hairTintR{1, 1, 1}, hairTintTT{1, 1, 1}, hairTintTRT{1, 1, 1};
    float hairDiffuse = 0.0f;       // share of a plain matte lobe (Redshift's Diffuse Amount)
    Vec3 hairDiffuseColor{1, 1, 1};
    // Per-strand variety (Redshift's Variation, Strays and Glints). Each strand draws its own random numbers
    // (curves: per strand; hair cards: across u). Variation: melanin, pheomelanin and the two roughnesses
    // scaled by a random factor in 1 +- the amount. Strays: that share of the strands takes hairStrayColor
    // (as Albedo). Glints: the inner bounce (TRT) broken into sparkles along the strand, hairGlintSize
    // spots per strand length, mixed in by hairGlintStrength (brightness kept on average).
    float hairMelaninVar = 0.0f, hairPheomelaninVar = 0.0f, hairRoughnessVar = 0.0f, hairRoughnessAVar = 0.0f;
    float hairVarSeed = 0.0f;
    float hairStrayFraction = 0.0f;
    Vec3 hairStrayColor{0.9f, 0.5f, 0.2f};
    float hairGlintSize = 1024.0f, hairGlintStrength = 0.0f;
};

// --- geometry ---------------------------------------------------------------------------

// Named values per vertex (vertex colour sets) or per particle, read by attribute nodes.
struct AttributeSet
{
    std::string name;
    std::vector<std::array<float, 4>> values; // RGBA, one per vertex / sphere
};

// A triangle mesh in its own (object) space.
struct Mesh
{
    std::vector<Vec3> positions;
    std::vector<Vec3> normals; // per vertex; empty = faceted
    std::vector<Vec2> uvs;     // per vertex; empty = no texture coordinates
    std::vector<uint32_t> indices; // 3 per triangle
    uint32_t materialId = 0;
    std::vector<AttributeSet> attributes; // vertex colour sets
    // Motion vectors: how far each vertex moves over one frame (object space, cm), from half a
    // frame before to half a frame after. Empty = not deforming.
    std::vector<Vec3> motion;
    // Displacement: whether this mesh takes its material's displacement, and the object's scale
    // on it (Redshift's displacement scale, Arnold's height). Subdivide first for detail.
    bool displace = false;
    float displacementScale = 1.0f;
    // Auto bump (Redshift / Arnold): keep the smooth normals of the undisplaced surface; the
    // material then bumps them with its displacement map, so detail finer than the mesh shows.
    bool autoBump = false;
};

// Many spheres in one geometry: particles, cells, test balls. UVs are latitude/longitude.
struct SphereSet
{
    std::vector<std::array<float, 4>> spheres; // centre xyz, radius
    uint32_t materialId = 0;
    std::vector<AttributeSet> attributes; // per-particle values
    std::vector<Vec3> motion;             // per particle, as Mesh::motion
};

// Hair, fur, fibres: strands drawn as round tubes through their points (a smooth Catmull-Rom curve).
struct CurveSet
{
    std::vector<std::array<float, 4>> points; // xyz + radius (cm), every strand's points one after another
    std::vector<uint32_t> strandStarts;       // index of each strand's first point (it ends where the next starts)
    uint32_t materialId = 0;
    std::vector<AttributeSet> attributes;     // per strand (one value each)
    // Deformation blur: how far each point moves over the shutter (end - start, cm; the points are half way).
    // Empty = still.
    std::vector<Vec3> motion;
};

// Row-major 3x4 object-to-world matrix (the last row 0 0 0 1 is implied).
using Transform = std::array<float, 12>;
inline Transform identityTransform()
{
    return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
}

// One placed copy of a geometry. Geometry index counts meshes first, then sphere sets, then curve sets.
struct Instance
{
    uint32_t geometry = 0;
    Transform transform = identityTransform();
    std::string name;  // object name for Cryptomatte (empty: "object<index>")
    std::string asset; // asset / top-level group for Cryptomatte (empty: same as name)
    // Per-object user data read by attribute nodes (name, RGBA).
    std::vector<std::pair<std::string, std::array<float, 4>>> userData;
    // Motion vectors: the object-to-world transform half a frame before and after this one.
    // Unset (all zero) = not moving.
    Transform motionStart{}, motionEnd{};
    bool hasMotion() const { return motionEnd[0] != 0 || motionEnd[5] != 0 || motionEnd[10] != 0; }

    // Visibility per kind of ray (Redshift's casters; Maya's visible-in-reflections etc.).
    bool visibleToCamera = true, castsShadows = true, visibleInReflections = true, visibleInRefractions = true,
         visibleToGI = true, visibleToAO = true;
    bool receivesShadows = true;
    // Matte (holdout / blackout): seen by the camera as black, or the background, with this alpha.
    bool matte = false;
    bool matteSecondary = false;  // also in reflections, refraction and GI (black)
    bool matteShowBackground = true;
    float matteAlpha = 1.0f;      // 0 = cuts a hole in the alpha (holdout)
    // Photon caustics: this object bends or reflects photons on to matte surfaces (Redshift's Caustic
    // Caster: off unless asked, as in Redshift).
    bool causticCaster = false;
    // Render-time Clip Geo (Scene::clipTrees). A receiver: its own bit (one of 32) and the cutters that cut it
    // (bit per cutter index): its surface inside any of them is not there. A cutter: its index + 1 and the
    // receivers it caps (bits): it is seen only where it lies inside one of them (the cut faces).
    // A cutter's clipCutBy: the other cutters of those receivers (a cut face inside one of them isn't there).
    uint32_t clipReceiver = 0, clipCutBy = 0;
    uint32_t clipCutter = 0, clipCaps = 0;
};

// --- lights -----------------------------------------------------------------------------

// Light types and conventions follow Maya: lights shine down their local -Z axis, and an
// area light is the square -1..1 in local X and Y, sized by its transform.
enum class LightType
{
    Point,       // a ball of light (radius 0 = an infinitely small point)
    Spot,        // a point light limited to a cone along -Z
    Rect,        // area light: the square -1..1 in local XY, shining along -Z
    Disk,        // area light: the unit disk in local XY, shining along -Z
    Cylinder,    // area light: a tube along local X (-1..1) of radius 1 in local Y / Z, shining outwards;
                 // open ends (as Redshift's: measured 2026-11-25, its scale X = half length, Y / Z = radii)
    Mesh,        // area light: the surface of mesh objects (Light::meshInstances), shining from their
                 // front faces. Those objects render as the light and nothing else: their material
                 // is replaced (give them one of their own), they cast no shadows.
    Directional, // the sun: parallel light along -Z, with an angular size for soft shadows
    Dome         // light from all around: a colour or an HDRI (latitude-longitude)
};

struct Light
{
    std::string name;
    LightType type = LightType::Point;
    Transform transform = identityTransform();

    Vec3 color{1, 1, 1};
    float intensity = 1.0f;
    float exposure = 0.0f; // stops: brightness is intensity * 2^exposure

    // Normalize (Redshift's default): brightness doesn't change with the light's size.
    // Point/spot/area: intensity is what a point light of that intensity would give, so
    // at distance d (cm) a surface facing the light receives intensity / d^2.
    bool normalize = true;

    float radius = 0.0f;           // point and spot: size of the ball (cm). Bigger = softer shadows.
    // Point and spot: how the light fades with distance (Redshift's Decay Type). 0 inverse-square (real
    // light), 1 none (the same at any distance: what inverse-square gives at 1 cm), 2 linear (full up to
    // falloffStart cm, fading to nothing at falloffStop cm).
    int decay = 0;
    float falloffStart = 0.0f, falloffStop = 100.0f;
    float coneAngle = 40.0f;       // spot: full cone angle, degrees (Maya's cone angle)
    float penumbraAngle = 5.0f;    // spot: soft edge added outside the cone, degrees
    float angularDiameter = 0.53f; // directional: degrees (0.53 = the real sun)

    TextureRef texture;            // dome: an HDRI; rect/disk: an image across the light (softbox); empty = plain colour
    float rotation = 0.0f;         // dome: turn around Y, degrees

    bool visibleToCamera = false;  // area lights and dome: seen directly by the camera
    std::vector<uint32_t> meshInstances; // Mesh lights: which instances (of meshes) are the light
    // Dome only: Redshift's Back Plate. Camera rays that miss everything show this image across
    // the frame (stretched to it, as Redshift), alpha 1; the dome still lights the scene.
    TextureRef backPlate;
    float backPlateScale = 1.0f;          // 2^exposure
    float backPlateSaturation = 1.0f;
    float backPlateHue = 0.0f;            // degrees
    bool backPlateCameraExposure = false; // the camera's photographic exposure applies to it too
    float cameraScale = 1.0f;      // dome: what camera rays see is this times what it lights with

    // How much of the light each kind of surface response sees (Redshift's ray contribution
    // scales): matte (diffuse, sheen, translucency, subsurface), reflections, refraction.
    float diffuseScale = 1.0f, reflectionScale = 1.0f, transmissionScale = 1.0f;
    bool castShadows = true; // false: lights through everything
    // Rect / disk lights: shine from both faces, each with the full brightness (Redshift's Bi-Directional:
    // measured 2026-11-27, the front isn't dimmed, normalized or not).
    bool twoSided = false;
    // Photon caustics (Redshift's Caustic Photons): how many photons this light fires at the caustic-casting
    // objects each frame (0 = none), their brightness multiplier, and whether glass that casts caustics then
    // blocks this light's shadow rays (Redshift's Override Refraction Shadows: the caustic brings the light
    // through instead of a tinted shadow). Point, spot, rect, disk and directional lights.
    uint32_t causticPhotons = 0;
    float causticIntensity = 1.0f;
    bool causticShadowOverride = true;
};

// --- camera, scene, settings ------------------------------------------------------------

// Camera with Maya's settings.
struct Camera
{
    Vec3 position{0, 0, 10};
    Vec3 target{0, 0, 0};
    Vec3 up{0, 1, 0};
    float focalLengthMm = 35.0f;
    float horizontalFilmApertureMm = 36.0f; // Maya default is 1.417 in = 36 mm
    // Orthographic (Maya's top / front / side views, technical drawings): > 0 = the width of the
    // view in cm; rays leave parallel, nothing gets smaller with distance, no depth of field.
    float orthographicWidth = 0.0f;
    float fStop = 0.0f;                     // 0 = no depth of field
    float focusDistance = 0.0f;             // 0 = distance to target
    // Bokeh: aperture blades (0 = round) and their rotation in degrees (Redshift's Bokeh).
    uint32_t bladeCount = 0;
    float bladeAngle = 0.0f;
    // Photographic exposure (a multiplier on everything the camera sees, from ISO / shutter /
    // f-stop: see exposureFromCamera) and physical vignetting (cos^4 falloff, 0..1 amount).
    float exposure = 1.0f;
    float vignetting = 0.0f;
};

// Redshift's photographic exposure: film speed (ISO), shutter (1/x s) and f-stop to a brightness
// multiplier, 1 at ISO 100, 1/100 s, f/8.
inline float exposureFromCamera(float iso, float shutterRatio, float fStop)
{
    const float f = fStop > 0.0f ? fStop : 8.0f;
    return (iso / 100.0f) * (100.0f / (shutterRatio > 0.0f ? shutterRatio : 100.0f)) * (64.0f / (f * f));
}

// A volume: OpenVDB grids (bv/vdb.h) with Redshift Volume shader-style settings. Coefficients are per cm at
// density 1. The grids' own transform takes their voxels to the file's world space; `transform` then places that
// in the scene (cm). Grids are shared pointers: the same file read once can serve several volumes / renders.
struct Volume
{
    std::string name;
    Transform transform = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    std::shared_ptr<const VdbGrid> density;  // required
    std::shared_ptr<const VdbGrid> emission; // optional: emission or temperature grid
    float scatterCoeff = 1.0f;               // (scatter_coeff, scatter_tint)
    Vec3 scatterTint{1, 1, 1};
    float absorptionCoeff = 1.0f;            // (absorption_coeff, absorption_tint)
    Vec3 absorptionTint{1, 1, 1};
    float anisotropy = 0.0f;                 // Henyey-Greenstein g (-1 back .. 1 forward)
    // Density remap (density_old/new_min/max): old range -> new range, linear, below 0 = 0.
    float densityOldMin = 0.0f, densityOldMax = 1.0f, densityNewMin = 0.0f, densityNewMax = 1.0f;
    // Emission: 0 none; 1 the emission grid's value x tint; 2 blackbody: the grid's value x blackbodyKelvin is a
    // temperature, glowing in its colour x blackbodyIntensity (x tint).
    uint32_t emissionMode = 0;
    Vec3 emissionTint{1, 1, 1};
    float emissionOldMin = 0.0f, emissionOldMax = 1.0f, emissionNewMin = 0.0f, emissionNewMax = 1.0f;
    float blackbodyKelvin = 6500.0f;
    float blackbodyIntensity = 1.0f;
    // Emission colour ramp (mode 1): the emission value (0..1) looks up this colour (evenly spaced from 0 to 1) in place
    // of the plain value; empty: the plain value. Shadow density scale: density multiplier for shadow rays only.
    std::vector<Vec3> emissionRamp;
    float shadowDensityScale = 1.0f;
    // Velocity motion blur: a velocity grid (file units per second; three float grids, x / y / z) and the shutter in
    // seconds around the moment the file shows (open <= close; equal = no blur). At a moment t the volume shows what
    // was at x - velocity(x) x velocityScale x t (first order, as Redshift / Arnold blur volumes). Needs Scene::motionBlur.
    std::shared_ptr<const VdbGrid> velocity[3];
    // Colour grids (Redshift's scatter / absorption / emission colour channels): per voxel, a colour (x / y / z grids =
    // r / g / b) multiplying that tint. Scatter and absorption colours are clamped to 0..1 (the tints are their upper
    // limit when skipping empty space).
    std::shared_ptr<const VdbGrid> scatterColor[3], absorptionColor[3], emissionColor[3];
    float velocityScale = 1.0f;
    float shutterOpen = 0.0f, shutterClose = 0.0f;
    bool visibleToCamera = true, castsShadows = true, visibleInReflections = true, visibleInRefractions = true,
         visibleToGI = true;
};

struct Scene
{
    // Custom passes (Store ... To AOV): their names; Material::aovStores' slots index this. At most 8 (kCustomAovs).
    std::vector<std::string> customAovs;
    // Render-time Clip Geo: each cutter's world-space triangles as a tree (DistanceTree format, offsets from
    // the tree's start) in clipTable; clipTrees[cutter index] = (start, length). At most 32 cutters.
    std::vector<float> clipTable;
    std::vector<std::array<uint32_t, 2>> clipTrees;
    std::vector<Material> materials;
    std::vector<Volume> volumes;
    std::vector<ShaderNode> shaderNodes; // texture and utility nodes the materials' inputs point at
    // Michelangelo node networks (.mnode files) that material inputs take channels from (TextureRef::mnode).
    struct MNodeSource
    {
        std::string file;
        std::vector<std::string> settings; // "label=value" overrides of the file's settings
    };
    std::vector<MNodeSource> mnodes;
    std::vector<Mesh> meshes;
    std::vector<SphereSet> sphereSets;
    std::vector<CurveSet> curveSets;
    std::vector<Instance> instances;
    std::vector<Light> lights;
    Camera camera;
    // The camera half a frame before and after (motion vectors). Same as `camera` if not given.
    bool cameraMotion = false;
    // Motion blur (rendered): objects, the camera and (deformationBlur) deforming meshes and
    // particles move between their start and end (motionStart/End, Mesh::motion, cameraStart/End)
    // while the shutter is open. Then start / end are the shutter's open and close, motionKeySpan
    // frames apart (the Motion Vectors AOV divides by it to stay per frame).
    bool motionBlur = false;
    bool deformationBlur = true;
    float motionKeySpan = 1.0f;
    Camera cameraStart, cameraEnd;
    // Colour management: render in ACEScg (Maya's ACES rendering space). Colour textures and HDRIs
    // (sRGB / linear Rec.709 primaries) are then converted into it; colour values given directly
    // (material colours, light colours) are taken as already in the rendering space.
    bool renderInAcescg = false;
    // Folder relative texture paths are looked up in (empty = current folder).
    std::string textureFolder;
};

struct RenderSettings
{
    uint32_t width = 1280;
    uint32_t height = 720;
    uint32_t samples = 256;

    // Trace depth (Redshift: GI bounces, reflection, refraction, combined).
    uint32_t maxDiffuse = 3;
    uint32_t maxReflection = 4;
    uint32_t maxRefraction = 8;
    uint32_t maxTotal = 16;       // hard limit on all bounces together
    uint32_t maxCombined = 16;    // reflection + refraction bounces together (Redshift's "Combined")
    uint32_t maxTransparency = 64; // cutout surfaces a ray may pass straight through
    uint32_t maxSubsurfaceSteps = 1024;
    // Subsurface on surfaces seen only in bounced light (after a matte bounce): true = full subsurface,
    // false = drawn as matte of the same colour (no probe / walk there: faster, nearly the same picture).
    bool subsurfaceInGi = true;
    // Fast subsurface: no scatter rays at all. Subsurface light comes out where it went in (a matte surface of
    // the subsurface colour) but still lands in the SSS pass, so Post FX can blur that pass to spread it.
    bool subsurfaceFast = false;
    // Light through thin parts of subsurface objects (spread mode): strength and reach, as multiples of what was
    // measured in Redshift (1, 1). A look dial: more = scatter colour glowing through thin walls, rims and folds.
    float subsurfaceThinAmount = 1.0f, subsurfaceThinDepth = 1.0f;

    // Largest brightness one sample's indirect light may add. Removes fireflies; 0 = off.
    // (Redshift's "Max Secondary Ray Intensity".)
    float clampIndirect = 0.0f;

    // Brute-force caustics: light focused by glass and mirrors onto matte surfaces. Off (as
    // Redshift's default) uses shortcuts that keep such paths from making fireflies.
    bool caustics = false;

    // Texture filtering at what the camera sees directly (Redshift's Texture Sampling, Primary Rays):
    // 0 anisotropic (sharp on surfaces seen at a slant; Redshift's default), 1 trilinear (blurrier
    // at a slant), 2 bilinear (the sharpest level always: shimmers in animation). Later bounces
    // always as anisotropic. See setFootprint (core/device/shader_graph.h).
    uint32_t textureSampling = 0;

    // Nested glass (liquid in glass, ice in water, bubbles): where solid see-through objects overlap, the
    // path keeps track of what it is inside, so the boundary between two of them refracts by both IORs.
    // Overlapping objects: the one entered last decides. Surfaces closer than nestedGlassGap (cm),
    // touching or with a small gap, count as one boundary. Used only when such objects' bounds overlap.
    bool nestedGlass = true;
    float nestedGlassGap = 0.1f;
    // Photon caustics (Redshift's Caustics tab): lights with causticPhotons fire photons through the
    // caustic casters before each frame; matte surfaces seen by the camera (directly or through mirrors
    // and glass) gather the ones that landed near them. Up to photonGather photons count, within
    // photonRadius cm (where more are near, the circle shrinks to hold that many). Ignored when brute-force
    // caustics are on (they would count the same light twice).
    bool photonCaustics = true;
    uint32_t photonGather = 200;
    float photonRadius = 0.1f;
    uint32_t photonMaxReflection = 10, photonMaxRefraction = 10, photonMaxCombined = 10;
    // Fast Irradiance (Redshift's, on by default): the caustic's brightness is worked out once at every
    // stored photon; a surface then blends the values of the few photons nearest to it (much cheaper than
    // gathering hundreds of photons for every sample).
    bool photonFastIrradiance = true;
    // Volumes: scattering events a path may have inside volumes (light sampled at each).
    uint32_t maxVolume = 8;

    // Pixel filter: 0 box, 1 triangle, 2 gauss (PixelFilter); size = full width in pixels.
    uint32_t filterType = 0;
    float filterSize = 1.0f;

    // AOVs to render: a bit per AovId (see aovInfo in renderer.h). 0 = none (fastest).
    uint32_t aovMask = 0;
    // Cryptomatte types to render: a bit per CryptoType (see cryptoList in renderer.h).
    uint32_t cryptoMask = 0;

    // Ambient Occlusion AOV (Redshift's AO AOV settings).
    Vec3 aoBright{1, 1, 1}, aoDark{0, 0, 0};
    float aoSpread = 0.8f;      // 1 = the whole hemisphere, smaller = a narrower cone around the normal
    float aoFalloff = 1.0f;     // with a max distance: how fast blockers further away count less
    float aoMaxDistance = 0.0f; // cm, 0 = anything above the surface counts

    // Motion Vectors AOV: screen motion in pixels over one frame (x right, y up). Raw = the pixel
    // values themselves; otherwise mapped so 0.5 = still and 0 / 1 = maxMotion pixels.
    bool motionRaw = false;
    float motionMax = 8.0f;

    // Bucket rendering (Redshift's): the image is done tile by tile, each tile finished before the
    // next. With adaptive sampling each pixel stops once its noise is below adaptiveThreshold
    // (after at least minSamples; at most `samples`).
    bool bucket = false;
    uint32_t bucketSize = 128;
    // Order the buckets are done in (Redshift's Bucket Order): row by row from the top, a spiral
    // out from the centre, or a Hilbert curve (neighbouring buckets stay close together).
    enum class BucketOrder : uint32_t
    {
        Horizontal = 0,
        Spiral = 1,
        Hilbert = 2
    };
    BucketOrder bucketOrder = BucketOrder::Spiral;
    bool adaptive = false;
    uint32_t minSamples = 16;
    float adaptiveThreshold = 0.01f; // noise as the eye sees it on screen (0.01 = 1%)

    // Denoiser for denoisedImage(): OptiX (in the NVIDIA driver) or Intel Open Image Denoise
    // (OIDN, the one the user's After Effects Denoiser uses). oidnQuality: 0 fast, 1 balanced, 2 high.
    // The others are image-only filters from the user's After Effects Denoiser (no albedo/normal
    // guides; made for camera noise): AI SCUNet Real / Real GAN / NAFNet, and non-local means.
    enum class DenoiseEngine : uint32_t
    {
        Optix = 0,
        Oidn = 1,
        AiScunetReal = 2,
        AiScunetRealGan = 3,
        AiNafnet = 4,
        NonLocalMeans = 5
    };
    DenoiseEngine denoiseEngine = DenoiseEngine::Optix;
    int oidnQuality = 2;
    float nlmLumaStrength = 15.0f, nlmChromaStrength = 25.0f; // as the AE effect's sliders
    int nlmSearchRadius = 5;

    // Noise pattern: 0 = the same every render; anything else changes it (Redshift's Randomize
    // Pattern: the frame number, so noise differs frame to frame instead of sticking to the screen).
    uint32_t seed = 0;

    uint32_t samplesPerLaunch = 8; // keeps each GPU launch short so Windows doesn't time it out

    // Render region in pixels, top-left origin: x0,y0 included, x1,y1 not. All 0 = the whole
    // image. Pixels outside the region stay black in the result.
    uint32_t regionX0 = 0, regionY0 = 0, regionX1 = 0, regionY1 = 0;
};

} // namespace bv
