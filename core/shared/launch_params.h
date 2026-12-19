#pragma once

// Data the CPU hands to the GPU programs: the per-launch settings, materials, lights,
// textures and the per-object records in the shader binding table. Shared by both sides,
// so it must stay plain data (no constructors, no std:: types).

#include "bv_math.h"
#include "bv/shader_ops.h"
#include <optix_types.h>

namespace bv
{

// --- textures ---------------------------------------------------------------------------

enum GpuTexChannel : uint32_t
{
    TexLuminance = 0,
    TexR,
    TexG,
    TexB,
    TexA,
};

// A material input's texture. texture = -1 and program = -1: not connected.
struct GpuTexRef
{
    int32_t texture; // index into LaunchParams::textures
    uint32_t channel; // GpuTexChannel, for single-value inputs
    float2 scale;    // uv tiling
    float2 offset;
    int32_t program;        // shader-node graph instead: first op in LaunchParams::shaderOps, -1 = none
    uint32_t programLength; // ops in it (the last one's result is the input's value)
};

// One step of a shader-node graph (see bv/shader_ops.h for what each op reads).
struct GpuShaderOp
{
    uint32_t op;                 // ShaderOp
    uint8_t out;                 // register written
    uint8_t in[kNodeInputs];     // register read per input, 0xff = the value in c[]
    uint8_t comp[kNodeInputs];   // 0 = RGBA as is, 1..4 = that channel spread to all four
    float4 c[kNodeInputs];       // input values (used when not connected)
    float f[kNodeFloats];
    int32_t i[kNodeInts];
};

// One loaded image, or a set of UDIM tiles.
struct GpuTexture
{
    int32_t first;  // plain: index into textureObjects; UDIM: index of a 100-entry block in udimMap
    uint32_t udim;  // 1 = UDIM set
    uint32_t width; // pixels (of the first tile), for bump-map steps
    uint32_t height;
    uint32_t toRendering; // 1 = multiply colours by m on read (the file's colours -> the rendering space)
    float m[9];           // rows
};

// --- materials --------------------------------------------------------------------------

// The Standard Material's inputs, as set by the user (see scene.h for meanings).
// Textures are applied per hit, giving a ResolvedMaterial (standard_material.h).
// Custom passes (Store ... To AOV): how many a scene can have (AovCustom0 ...).
constexpr uint32_t kCustomAovs = 8;

struct MNodeProgram;
struct GpuMaterial
{
    // A Michelangelo network (mnode): networkParts = the channels used, networkInputs = the inputs (MaterialInput bits)
    // it feeds; networkSlots[channel] = the inputs that channel feeds; networkSurface = channels the closest hit
    // evaluates (slots + bump); the channel that makes the bump, the cut-out and the displacement (0xff = none).
    const MNodeProgram* network;
    uint32_t networkParts, networkInputs;
    uint16_t networkSlots[11];
    uint16_t networkSurface;
    uint8_t networkBump, networkOpacity, networkDisplace, networkPad;
    float3 baseColor;
    float baseWeight;
    float metalness;
    float diffuseRoughness; // EON rough diffuse, 0 = Lambert (full programs only)
    // Reflection strength curves (full programs only): (facing, edge, exponent); exponent 0 = the IOR's Fresnel.
    float3 specCurve, coatCurve;

    float3 specularColor;
    float specularWeight;
    float specularRoughness;
    float transmissionRoughness; // < 0: same as specularRoughness
    float specularIor;
    float specularAnisotropy;
    float specularRotation; // 0..1 = full turn

    float thinFilmWeight;
    float thinFilmThickness; // nm
    float thinFilmIor;

    float3 transmissionColor;
    float transmissionWeight;
    float transmissionDepth; // cm, 0 = tint at the surface

    float3 subsurfaceColor;
    float subsurfaceWeight;
    float3 subsurfaceRadius; // mean free path per channel in cm (radius * scale)

    float3 sheenColor;
    float sheenWeight;
    float sheenRoughness;

    float3 coatColor;
    float3 coatTint;
    float3 diffuseUnderMetal; // Redshift classic metal modes: diffuse under the metal
    float coatWeight;
    float coatRoughness;
    float coatIor;

    float3 emissionColor;
    float emissionWeight;

    float opacity;
    float normalMapStrength;
    uint32_t normalMapFlipY;
    float bumpHeight; // cm
    uint32_t thinWalled;
    uint32_t lobeFlags; // LobeFlag bits

    GpuTexRef baseColorTex, metalnessTex, specularColorTex, specularRoughnessTex, specularAnisotropyTex;
    GpuTexRef thinFilmThicknessTex, transmissionColorTex, subsurfaceWeightTex, subsurfaceColorTex;
    GpuTexRef sheenColorTex, coatWeightTex, coatRoughnessTex, emissionColorTex, opacityTex;
    GpuTexRef normalMapTex, bumpMapTex;
    uint32_t graphInputs; // bit per input above (baseColorTex = bit 0 ... opacityTex = bit 13) run by a node graph
    uint32_t occlusionInputs; // bit per input (all 16) whose graph holds an ambient-occlusion node

    // Material blender: blendCount > 0 = this material picks one of blendMaterial[0..count-1]
    // (base first) per hit, weighted by the layer masks, which sit in the first texture slots
    // (baseColorTex = layer 1's mask...). blendMaskGraphs: bit per mask run by a node graph.
    uint32_t blendCount;
    int32_t blendMaterial[7];
    uint32_t blendMaskGraphs;
    uint32_t blendAdditive; // bit per layer (layer 1 = bit 0): added on top instead of laid over
    float blendPick[7];     // per entry: how much light it is expected to return (the pick leans towards those)

    // Displacement map (run by __raygen__displace when the scene is built)
    GpuTexRef displacementTex;
    float displacementScale, displacementOldMin, displacementOldMax, displacementNewMin, displacementNewMax;
    uint32_t displacementVector; // 0 height, 1 vector in object space, 2 vector in tangent space

    // Hair (lobeFlags & LobeHair; Redshift's Principled Hair). Its other inputs live in the usual slots:
    // baseColor = the colour (albedo), metalness = melanin, specularRoughness = longitudinal roughness,
    // specularIor = the fibre's IOR.
    float hairPheomelanin; // red-yellow pigment amount 0..1
    float hairAlbedoMix;   // 0 = colour from melanin, 1 = from baseColor
    float hairRoughnessA;  // azimuthal (radial) roughness
    float hairCuticle;     // cuticle tilt, radians
    float3 hairTint;       // dye (1 = none)
    float3 hairTintR, hairTintTT, hairTintTRT; // per-lobe colour (1 = physical)
    float hairDiffuse;     // share of a plain matte lobe
    float3 hairDiffuseColor;
    float hairMelaninVar, hairPheomelaninVar, hairRoughnessVar, hairRoughnessAVar, hairVarSeed;
    float hairStrayFraction;
    float3 hairStrayColor;
    float hairGlintSize, hairGlintStrength;

    // Shadow catcher (lobeFlags & LobeShadowCatcher; full programs): background rgb + alpha (rgb < 0: the
    // environment behind, alpha 0), shadow rgb + alpha.
    float4 catcherBackground, catcherShadow;

    // Custom passes (Store ... To AOV): at the camera's first hit, the graph hit program adds each value to its pass.
    uint32_t aovStoreCount;
    uint32_t aovStoreSlot[kCustomAovs]; // AovCustom0 + slot
    float4 aovStoreValue[kCustomAovs];
    GpuTexRef aovStoreTex[kCustomAovs];
};

// Visibility masks: a ray sees an instance when their masks share a bit.
enum VisibilityBit : uint32_t
{
    VisCamera = 1u,
    VisShadow = 2u,
    VisReflection = 4u,
    VisRefraction = 8u,
    VisGI = 16u,
    VisAO = 32u,
    VisProbe = 64u, // subsurface walks, motion: always
};

// Per-instance flags (LaunchParams::instanceFlags).
enum InstanceFlag : uint32_t
{
    InstMatte = 1u,
    InstMatteSecondary = 2u,
    InstMatteBackground = 4u,
    InstNoShadows = 8u, // doesn't receive shadows
    InstNested = 16u,   // solid see-through object touching or overlapping another (nested glass)
    InstCausticCaster = 32u, // bends / reflects caustic photons
};

// GpuMaterial::lobeFlags
enum LobeFlag : uint32_t
{
    LobeBeckmann = 1u,       // reflection / refraction use Beckmann instead of GGX
    LobeCoatBeckmann = 2u,   // the coat uses Beckmann
    LobeSkipInsideRefl = 4u, // no reflection inside glass (Redshift's Skip Inside Reflections)
    LobeRsTransmission = 8u, // refraction not reduced by the surface's reflection (as Redshift)
    LobeRsMetalness = 16u,   // reflection weight doesn't dim the metal (as Redshift)
    LobeSssSpread = 32u,     // subsurface spreads along the surface (diffusion profile), not a random walk
    LobeNormalWorld = 64u,   // the normal map's graph gives world-space normals (Round Corners)
    LobeRsSheen = 128u,      // sheen as the classic Redshift Material's (see sheenBrdf)
    LobeSssAll = 256u,       // subsurface: light may come out of (and so in from) any object with subsurface,
                             // not only this one (Redshift's Include Mode "All Objects")
    LobeSssRadiusTex = 512u, // the thin-film thickness texture slot holds a multiplier of the subsurface radius
                             // (a material with subsurface and no thin film: no new slot, no cost elsewhere)
    LobeHair = 4096u,        // hair fibres (hair.h): the fibre runs along the hit's tangent. (Was 128, the same bit as
                             // LobeRsSheen: every classic RedshiftMaterial was shaded as hair in the full programs.)
    LobeAshikhmin = 1024u,   // reflection highlights Ashikhmin-Shirley (sampled as Beckmann; full programs only)
    LobeCoatAshikhmin = 2048u,
    LobeMetalFullColour = 8192u, // the metal's colour is the base colour, not x base weight (Car Paint flakes; full programs)
    LobeShadowCatcher = 16384u,  // Redshift's Matte Shadow Catcher (camera hits; full programs)
};

// Bucket rendering: one bucket being worked on (launch index z picks it). w = 0: empty slot.
struct BucketSlot
{
    uint32_t x, y, w, h;      // image pixels
    uint32_t sampleOffset;    // samples this bucket already has
    uint32_t samples;         // samples each pixel takes in this launch
};

// One mesh's displacement, run by __raygen__displace (one thread per vertex).
struct DisplaceJob
{
    const float3* positions;
    const float3* normals;
    const float2* uvs;
    float3* out;
    uint32_t count;
    uint32_t material;
    float scale; // the object's own displacement scale
    const float4* tangents; // tangent-space vector displacement: per vertex, the u direction and (w) which way the other one runs
};

// --- lights -----------------------------------------------------------------------------

enum GpuLightType : uint32_t
{
    LightPoint = 0, // also spot (cosOuter < 1 marks a cone)
    LightRect,
    LightDisk,
    LightDirectional,
    LightCylinder, // a tube: axisU = half length, axisV / axisW = its radii
    LightMesh,     // the triangles triFirst.. of LaunchParams::lightTris
    LightDome,
    // A glowing volume (made by the renderer from Volume emission, not by hosts): triFirst = its volume,
    // triCount = its glowing cells, cdfFirst = where their triCount + 1 chances start in volumeEmitCdf (and the
    // cells in volumeEmitCells, at the same place minus this light's number of earlier cdf ends: texture),
    // radius = one cell's volume in cm^3, area = half a voxel's width (closest distance light sampling uses).
    LightVolume
};

enum : uint32_t { kLightStatsStride = 16u, kLightTileShift = 3u }; // (learned light choice: LaunchParams::lightStats)

struct GpuLight
{
    uint32_t type;
    uint32_t visible; // seen directly by camera rays
    float3 radiance;  // ball/area: emitted radiance. Point of radius 0: intensity.
                      // Directional: irradiance. Dome: multiplier on colour/texture.
    float3 position;  // point, spot, rect, disk centre
    float3 axisU;     // rect: half extent along local X (world); disk: radius along local X
    float3 axisV;     // rect: half extent along local Y; disk: radius along local Y
    float3 direction; // where the light shines (local -Z in world); directional: travel direction
    float3 axisW;     // cylinder: radius along local Z (world)
    uint32_t triFirst, triCount; // mesh: its triangles in LaunchParams::lightTris
    uint32_t cdfFirst;           // mesh: its triCount + 1 entries in LaunchParams::lightTriCdf (by area)
    float radius;     // point/spot ball radius
    uint32_t decay;   // point/spot: 0 inverse-square, 1 none, 2 linear between falloffStart and falloffStop (cm)
    float falloffStart, falloffStop;
    float area;       // rect/disk area (one side)
    float cosOuter;   // spot: cos of (cone/2 + penumbra); 1 = not a spot... (-1 = no cone)
    float cosInner;   // spot: cos of cone/2
    float cosAngle;   // directional: cos of half the angular diameter
    int32_t texture;  // dome / rect / disk: GpuTexture index, -1 = plain colour
    float rotation;   // dome: turn around Y, 0..1 = full turn
    float scaleDiffuse, scaleReflection, scaleTransmission; // ray contribution scales
    uint32_t scaled;  // any scale isn't 1
    uint32_t shadows; // 0: no shadow rays (lights through everything); bit 2 (value 2): caustic casters block
                      // them (photon caustics' Override Refraction Shadows, set only when this render has photons)
    uint32_t twoSided; // rect / disk: shines from both faces
    uint32_t photonCount;   // caustic photons it fires per frame (0 = none)
    float cameraScale; // dome: camera rays see its radiance times this
    int32_t backPlate;          // dome: back plate image (GpuTexture), -1 = none
    float backPlateScale;       // its brightness (exposure; divided by the camera's exposure unless that applies)
    float backPlateSaturation;
    float backPlateHue;         // degrees
    float pick;                 // how bright the light is, for choosing which light to sample (see lightPickWeight)
};

// --- launch -----------------------------------------------------------------------------

// Thin-lens camera, built from Maya-style settings on the CPU side.
struct GpuCamera
{
    float3 position;
    float3 right;   // scaled to half the film width at the focus distance
    float3 up;      // scaled to half the film height at the focus distance
    float3 forward; // scaled to the focus distance
    float lensRadius; // 0 = pinhole (no depth of field)
    uint32_t bladeCount; // aperture blades (0 = round)
    float bladeAngle;    // radians
    float exposure;      // brightness multiplier (photographic exposure)
    float vignetting;    // 0..1: cos^4 falloff amount
    uint32_t orthographic; // 1: parallel rays; right / up are then half the view's width / height in cm
};

// --- AOVs (render passes) ---------------------------------------------------------------

// Light passes split the beauty by what the light did at the first surface the camera sees;
// added together they give the beauty. Data passes describe that first surface.
enum AovId : uint32_t
{
    AovDiffuseLighting = 0, // direct light on matte lobes (diffuse, sheen, translucency)
    AovGI,                  // indirect light on matte lobes
    AovSpecularLighting,    // direct light in reflections (specular, metal, coat)
    AovReflections,         // indirect light in reflections (incl. the environment)
    AovRefractions,         // everything seen through glass
    AovSSS,                 // subsurface scattering
    AovEmission,            // glowing surfaces and lights seen directly
    AovBackground,          // the dome / sun seen directly
    AovVolume,              // light scattered by volumes (paths whose first event is a volume scatter)
    AovLightCount,          // (end of light passes)
    AovDiffuseFilter = AovLightCount, // diffuse surface colour
    AovDepth,               // distance along the camera's view axis (cm); 0 = background
    AovNormals,             // world-space shading normal
    AovPosition,            // world-space position (cm)
    AovAO,                  // ambient occlusion (Redshift's AO AOV)
    AovMotion,              // screen motion over one frame in pixels (x right, y up)
    AovUV,                  // texture coordinates (u, v, 0) of the first surface
    // Guides for Post FX (not light): first surface's object (instance + 1); how far the first
    // reflection ray went; how far a refracted path went from the first surface to what is seen
    // through it (every refraction on the way counted) (x = sum, y = samples that had one: divide
    // x by y); where on the image the thing seen through a refraction would be without the
    // refraction, minus the pixel (pixels, x right, y up; z = samples that had one: divide by z).
    AovObjectId,
    AovReflStrength,
    AovRefrDepth,
    AovRefrVector,
    // What subsurface scattering adds over a plain matte surface of the same colour: the light
    // leaving where the walk came out minus the light a matte surface would catch where the walk
    // went in (direct light; signed sums, shown clamped at 0). Part of the SSS pass, not extra light.
    AovSssScatter,
    // The first surface's normal before bump / normal maps (world space, like Normals). Post FX's Follow
    // Bumps takes Normals minus this, so only the bumps count, not the mesh's own bevels and curves.
    AovNormalsSmooth,
    // Custom passes written by Store Color / Scalar / Integer To AOV nodes (named by the scene: Scene::customAovs).
    AovCustom0,
    AovCustomLast = AovCustom0 + 7,
    AovCount
};

// Cryptomatte: ID mattes by object, material or asset (top-level group). Per pixel, the IDs the
// camera rays hit first are counted in kCryptoSlots (id, count) cells per type; the CPU ranks them.
enum CryptoType : uint32_t
{
    CryptoObject = 0,
    CryptoMaterial,
    CryptoAsset,
    CryptoTypeCount
};
constexpr uint32_t kCryptoSlots = 8; // different IDs one pixel can hold (files keep the top 6)

// Pixel filter (how the samples in a pixel are spread).
enum PixelFilter : uint32_t
{
    FilterBox = 0,
    FilterTriangle,
    FilterGauss
};

constexpr uint32_t kPhotonLevels = 7; // photon grids: cells photonRadius, /2, /4 ... /64 wide

// --- volumes (OpenVDB grids) ---------------------------------------------------------------------
// One float grid on the GPU, cut into cells of 8^3 voxels (OpenVDB's leaves). A cell's values live in a
// 9^3 brick of a 3D texture (the 9th row repeats the next cell's first, so hardware trilinear filtering
// works across cell edges). Index space: voxel centres at whole numbers, as in OpenVDB.
constexpr int32_t kVolumeCellEmpty = -1;    // nothing here (value 0)
constexpr int32_t kVolumeCellConstant = -2; // one value everywhere: cellMax
struct GpuVolumeGrid
{
    unsigned long long atlas; // cudaTextureObject_t of the bricks (0: no grid)
    const int32_t* cells;     // per cell: brick number (>= 0), kVolumeCellEmpty or kVolumeCellConstant
    const float* cellMax;     // per cell: the largest / smallest value filtering can give inside it
    const float* cellMin;
    int32_t cellLo[3];        // index of the first cell (cell = floor(index / 8))
    int32_t cellCount[3];
    uint32_t atlasBricks[3];  // bricks along each axis of the texture
    float worldToIndex[12];   // row-major 3x4
    float indexToWorld[12];
};

struct GpuVolume
{
    GpuVolumeGrid density;
    GpuVolumeGrid emission;  // atlas 0: no emission grid
    float indexToWorld[12];  // of the density grid
    float3 boundsLo, boundsHi; // world box around the density grid
    float3 scatter;          // per cm at density 1 (coefficient x tint)
    float3 absorb;
    float extinctionMax;     // largest channel of scatter + absorb
    float anisotropy;        // Henyey-Greenstein g
    float densityScale, densityOffset;   // density used = max(0, value x scale + offset) (Redshift's remap)
    float emissionScale, emissionOffset; // same for the emission grid
    float3 emissionTint;
    uint32_t emissionMode;   // 0 none, 1 grid value x tint, 2 blackbody: the grid value x blackbodyKelvin = temperature
    float blackbodyKelvin;
    float blackbodyIntensity;
    float blackbodyNorm;
    const float3* emissionRamp; // (mode 1) colour by emission value 0..1, emissionRampSize steps; null: the value itself
    uint32_t emissionRampSize;
    float shadowDensityScale;   // density multiplier for shadow rays     // luminance of a blackbody at blackbodyKelvin (blackbody.h units): value 1 glows at 1
    uint32_t visibility;     // Vis* bits: which rays see it
    // Velocity motion blur (velocity[0].atlas 0: none): at ray time tau the volume shows what was at
    // x - velocityToWorld (velocity(x)) x (shutterOpen + tau x shutterSpan) (seconds; velocityToWorld includes the scale).
    GpuVolumeGrid velocity[3];
    GpuVolumeGrid scatterColor[3], absorbColor[3], emitColor[3]; // colour grids (atlas 0 = none: white)
    float velocityToWorld[9];
    float shutterOpen, shutterSpan;
    // Majorants widened by how far anything moves while the shutter is open (blur only; cells over a bigger box).
    const float* blurMax;
    int32_t blurLo[3], blurCount[3];
};

// One writer per pixel. Only static primary hits with simple surface outputs
// participate. Entries live for one render, across its progressive launches.
struct NetworkSample
{
    uint32_t instancePlusOne, material;
    float3 position, normal;
    float2 uv;
    float3 colour;
    float metal, rough, height[3];
};

struct LaunchParams
{
    NetworkSample* networkSamples;
    uint32_t networkGrid, networkOneTap;
    // Output: running sums over all samples so far. Divide by sampleCount to read.
    float4* beauty;
    float4* albedo; // first-hit surface colour, for denoising
    float4* normal; // first-hit world normal, for denoising
    uint32_t width;
    uint32_t height;
    uint32_t sampleOffset;     // samples already accumulated before this launch
    uint32_t samplesPerLaunch; // samples each pixel takes in this launch
    uint32_t seed;             // noise pattern (0: the same every render)
    float* objectIds;          // per pixel: object (instance + 1) the very first sample hit, 0 = nothing
    // Per pixel, summed over the samples (AOV programs only): the two objects seen most often first
    // (x, z = their IDs; y, w = how many camera samples hit each). Post FX uses the coverage for
    // smooth edges between objects (edge-aware blurs, object groups). nullptr: not kept.
    float4* objectCover;

    // Trace depth, as in Redshift.
    uint32_t maxDiffuse;    // GI bounces
    uint32_t maxReflection;
    uint32_t maxRefraction;
    uint32_t maxTotal;      // hard limit on all bounces
    uint32_t maxCombined;   // reflection + refraction bounces together (Redshift's "combined")
    uint32_t maxTransparency; // cutout (opacity) surfaces passed straight through
    // 1: camera and bounce rays pass cut-out (opacity) parts of meshes and strands inside the ray traversal (the
    // any-hit program decides per surface, by chance) instead of coming back to the path loop for each one.
    // Set when the scene has cut-out materials (and none inside a Material Blender); built-in spheres always use
    // the path loop.
    uint32_t cutoutAnyHit;
    // 1 (BV_RAW_NORMALS=1, a test aid): shading normals are used as they come, without keepReflectionAbove.
    uint32_t keepRawNormals;
    // 0 = all plain random (BV_SAMPLER=random); otherwise the pixel and lens positions come from the low-discrepancy
    // pattern (see patternPair in pathtracer.cu).
    uint32_t patternDims;
    uint32_t maxSubsurfaceSteps;
    float clampIndirect;    // largest value one sample's indirect light may add (0 = off)
    uint32_t caustics;      // 1 = brute-force caustics (no caustics-off shortcuts)
    uint32_t textureSampling; // camera hits: 0 anisotropic, 1 trilinear, 2 bilinear (RenderSettings::textureSampling)
    float nestedGap;          // nested glass: surfaces closer than this (cm) count as touching (RenderSettings::nestedGlassGap)

    // Photon caustics. The photon pass (__raygen__photons, one launch per light) writes PhotonRecords to
    // `photons` (counting in photonCount, up to photonCapacity); the CPU then sorts them into hash grids, one
    // per level: level l has cells photonRadius / 2^l wide; photonCells[l][h]..[h + 1] are positions in
    // photonIndex[l], which lists indices into photonsSorted. photonCells[0] null = no map.
    struct PhotonRecord* photons;
    uint32_t* photonCount;
    uint32_t photonCapacity;
    uint32_t photonLight;       // the light this launch fires from
    float photonPower;          // multiplier on each photon's power: intensity / photons fired
    float4 casterSphere;        // world sphere around every caustic caster (w = 0: none)
    uint32_t photonMaxReflection, photonMaxRefraction, photonMaxCombined;
    const struct PhotonRecord* photonsSorted;
    const uint32_t* photonCells[kPhotonLevels];
    const uint32_t* photonIndex[kPhotonLevels];
    uint32_t photonCellMask[kPhotonLevels]; // hash table size - 1 per level
    uint32_t photonLevels;
    float3 photonLo, photonHi;  // box around every stored photon (gathers outside it return at once)
    // Fast Irradiance: per stored photon, the irradiance there (rgb) and the radius its gather used (w),
    // made by __raygen__photonIrradiance. null = gather photons directly.
    float4* photonIrradiance;
    uint32_t photonStored;
    float photonRadius;         // cm
    uint32_t photonGather;      // most photons a gather counts
    // Volumes (only the "full" path tracers, kHair, read them; volumeCount 0 = none).
    const GpuVolume* volumes;
    uint32_t volumeCount;
    uint32_t maxVolume;         // scattering events inside volumes per path
    // Glowing volumes as lights (LightVolume): per light, its cells' cumulative chances and the cells (indices into
    // the emission grid's cells). volumeLightCount 0: none (then rays count volume glow on their way everywhere).
    const float* volumeEmitCdf;
    const int32_t* volumeEmitCells;
    uint32_t volumeLightCount;
    uint32_t filterType;    // PixelFilter
    float filterSize;       // filter width in pixels

    // Adaptive sampling: per pixel, the running sum of each sample's brightness squared (noise
    // estimate); pixels whose noise is below the threshold after minSamples are skipped. Each
    // launch counts the pixels still working into adaptiveActive (one counter per bucket slot;
    // one in all when not bucket rendering). nullptr = off.
    float* adaptiveSumL2;
    uint32_t* adaptiveActive;
    // Bucket rendering: launch index z picks the bucket (nullptr: the launch covers the region).
    const BucketSlot* buckets;
    uint32_t adaptiveMin;
    float adaptiveThreshold;

    // AOVs: running sums like beauty. aovSlot[id] = index of the AOV's image in `aovs`
    // (each width * height), -1 = off. aovMask: bit per AovId that's on.
    float4* aovs;
    int32_t aovSlot[AovCount];
    uint32_t aovMask;

    // Cryptomatte: cryptoSlot[type] = index of the type's block in `crypto` (each width * height *
    // kCryptoSlots cells of (id bits, count bits)), -1 = off. IDs: Cryptomatte float hashes.
    uint2* crypto;
    int32_t cryptoSlot[CryptoTypeCount];
    uint32_t cryptoMask;
    const float* materialCrypto;  // per material
    const float2* instanceCrypto; // per instance: object, asset

    // Ambient Occlusion AOV
    float3 aoBright, aoDark;
    float aoSpread, aoFalloff, aoMaxDistance;
    // Motion Vectors AOV: per instance the object-to-world transforms half a frame before and
    // after (rows: 3 float4 each), and the camera at those times.
    const float4* instanceMotion; // 6 per instance
    GpuCamera cameraStart, cameraEnd;
    uint32_t motionRaw;
    float motionMax;

    // Per-instance matte / shadow flags (InstanceFlag) and matte alpha; nullptr = none set.
    const uint32_t* instanceFlags;
    const float* instanceMatteAlpha;

    // Render-time Clip Geo (Instance::clip*): per instance (x receiver bit, y cutters cutting it, z receivers this
    // cutter caps, w cutter index + 1); nullptr = no clipping in the scene. clipTrees[cutter] = (start, length) of
    // its triangle tree in clipTable.
    const uint4* clipInfo;
    const float* clipTable;
    const uint2* clipTrees;
    const uint2* clipReceiverTrees; // per receiver bit (32): its shape as rendered (subdivided, displaced)

    DisplaceJob displace; // only for the displacement launch

    // Shader-node graphs
    const GpuShaderOp* shaderOps;
    const float* shaderTable;         // ramp keys and curves
    const float4* instanceAttributes; // per instance: kMaxAttributes user-data values (x = NaN: missing)

    GpuCamera camera;
    const GpuMaterial* materials;
    const float* ggxAlbedo;   // kAlbedoTableSize^2, see microfacet.h
    const float* sheenAlbedo; // kAlbedoTableSize^2
    const float* anisoAlbedo; // kAnisoTableSize (anisotropic GGX), see microfacet.h
    const float* glassAlbedo; // kGlassTableSize (rough glass), see microfacet.h
    // Surface-spread subsurface: the share of light in the profile's long exponential (3x the width)
    // and whether probes also run along the surface (0 = along the normal only).
    float sssLongShare;
    float sssSpreadRatio; // 1 / (how much wider the spread width is than when the through-light was measured)
    float sssThroughAmount, sssThroughDepth; // light through thin parts: its strength and its reach (1 = as measured in Redshift)
    uint32_t sssSideProbes;

    // Motion blur: rays get a time in 0..1 (shutter open..close); 0 = off.
    uint32_t motionBlur;
    float motionKeySpan; // frames between the motion keys (Motion Vectors AOV: per frame)

    // Textures
    uint32_t renderInAcescg; // convert Rec.709 colour textures to ACEScg (GpuTexture::toRendering)
    const cudaTextureObject_t* textureObjects;
    const GpuTexture* textures;
    const int32_t* udimMap; // blocks of 100: tile 1001 + i -> textureObjects index, -1 = missing

    // Lights
    const GpuLight* lights;
    uint32_t lightCount;
    uint32_t lightPick;       // 1: the light to sample is chosen by how much each is expected to give at the point
    // Learned light choice (first surface of each path): per 8 x 8 pixel tile, kLightStatsStride running sums of
    // what light sampling of each light returned there. lightStats is read (unchanged during a launch),
    // lightStatsNew is added to; the CPU copies new -> read between launches. Null = off.
    const float* lightStats;
    float* lightStatsNew;
    uint32_t lightTilesX;
    int32_t domeLight;        // index of the dome, -1 = none (background black)
    // Dome importance sampling: brightness-weighted distribution over the HDRI.
    // Mesh lights: world-space triangles (corner, edge 1, edge 2) and, per light, their running area share.
    const float3* lightTris;
    const float* lightTriCdf;
    const int32_t* instanceLight; // per instance: the mesh light it is the surface of, -1 = none (null: no mesh lights)
    const float* domeRowCdf;  // domeHeight + 1 entries
    const float* domeColCdf;  // domeHeight rows of (domeWidth + 1) entries
    uint32_t domeWidth;
    uint32_t domeHeight;
    float domeIntegral;       // sum used to turn the distribution into a density

    OptixTraversableHandle scene;

    // Render region: the launch covers only part of the image, starting at this pixel.
    uint32_t regionX;
    uint32_t regionY;

    // Resolve pass (__raygen__resolve): averaged images for the denoiser.
    float4* resolvedBeauty; // RGB + alpha
    float4* resolvedAlbedo;
    float4* resolvedNormal;
};

// One stored caustic photon: where it landed (xyz; w = the surface normal on the side it arrived from,
// octahedron-packed 16:16) and its power (rgb; radiance x area x solid angle).
struct PhotonRecord
{
    float4 position;
    float4 power;
};

enum class GeomType : uint32_t
{
    Triangles = 0,
    Spheres = 1,
    Curves = 2 // hair strands: round Catmull-Rom tubes
};

// One record per geometry. The instance's sbtOffset picks it.
struct HitGroupData
{
    GeomType type;
    uint32_t materialId;
    const float3* positions; // triangles
    const float3* normals;   // triangles, optional (nullptr = faceted)
    const float2* uvs;       // triangles, optional
    const float4* tangents;  // triangles, optional: MikkTSpace, one per triangle corner (xyz + sign)
    const uint3* indices;    // triangles
    const float4* spheres;   // spheres: centre xyz, radius w
    // Curves, per segment: x = strand index (bits), y = how far along the strand the segment starts
    // (0 root .. 1 tip), z = how far it reaches, w = a random number per strand (0..1).
    const float4* curveSegs;
    // Per vertex (triangles), per sphere or per curve segment (its strand's): values of the scene's attribute names (vertex colour
    // sets, particle data), by attribute slot; nullptr = this geometry doesn't have it.
    const float4* attributes[kMaxAttributes];
    const float3* motion;    // per vertex / sphere: movement over one frame (object space), optional
};

} // namespace bv
