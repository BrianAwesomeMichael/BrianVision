#pragma once

// Shader nodes (texture and utility nodes plugged into material inputs).
//
// A host hands over a graph (bv::ShaderNode in scene.h). The renderer turns the part of the graph
// feeding each material input into a short list of steps ("ops"), each reading up to kNodeInputs
// inputs and writing one RGBA value into a small set of registers; the GPU runs the list at every
// hit (device/shader_graph.h). The settings of each op live in f[] (floats) and i[] (integers);
// this file says which is which. Inputs in[] can be connected to another node or left as values.
//
// Plain C++ (no CUDA types): included by the public scene.h too.

#include <cstdint>

namespace bv
{

constexpr uint32_t kNodeInputs = 6;     // inputs per node
constexpr uint32_t kNodeFloats = 16;    // float settings per node
constexpr uint32_t kNodeInts = 4;       // integer settings per node
constexpr uint32_t kShaderRegisters = 16; // values one input's graph can hold at once
constexpr uint32_t kMaxAttributes = 8;  // different attribute names (vertex colours, user data) per scene

enum ShaderOp : uint32_t
{
    // Image file. i0 = texture (set by the renderer), i1 = 1: alpha from luminance.
    // f0,f1 = uv repeat, f2,f3 = uv offset, f4 = uv rotation (turns, after the repeat as Maya), f5 = 1: invert,
    // f6 = alpha gain, f7 = alpha offset. in0 = colour gain, in1 = colour offset,
    // in2 = colour when the file is missing.
    OpFile = 0,

    // Maya checker. in0 = colour 1, in1 = colour 2, f0 = contrast, f1,f2 = uv repeat, f3,f4 = uv offset,
    // f5 = uv rotation (turns).
    OpChecker,

    // Maya ramp. i0 = type (0 V, 1 U, 2 diagonal, 3 radial, 4 circular, 5 box, 6 UV, 7 four corner),
    // i1 = interpolation (0 none, 1 linear, 2 exp up, 3 exp down, 4 smooth, 5 bump, 6 spike),
    // i2 = table offset, i3 = key count; table: (position, r, g, b) per key, sorted.
    // in0 / in1 = u / v when connected (f4 / f5 = 1), else the hit's uv with f0..f3 repeat/offset.
    OpRamp,

    // Maya remapValue. in0.x = value; f0,f1 = input min/max, f2,f3 = output min/max.
    // table at i0 (i1 keys): value curve (position, value, interp); at i2 (i3 keys): colour ramp
    // (position, r, g, b, interp). Output: rgb = colour ramp, a = value curve (outValue).
    OpRemapValue,

    // Maya remapColor / remapHsv. in0 = colour; f0,f1 input min/max, f2,f3 output min/max;
    // i0 = 1: remapHsv (curves act on hue, saturation, value). Curves (position, value, interp):
    // table at i1, counts packed in i2 = n0 | n1 << 10 | n2 << 20.
    OpRemapColor,

    // Maya blendColors: in0 = colour 1, in1 = colour 2, in2.x = blender (1 = colour 1).
    OpBlend,

    // One layer of a layered texture: in0 = what's below, in1 = layer colour, in2.x = layer alpha
    // (times mask), i0 = BlendMode. Output alpha: below's alpha "over" the layer's.
    OpLayer,

    // Redshift Color Correction: in0 = input; f0 gamma, f1 contrast (0.5 = unchanged),
    // f2 hue shift (degrees), f3 saturation, f4 level.
    OpColorCorrect,

    // Arithmetic. i0 = MathOp; in0, in1, in2, in3, in4 as the MathOp says.
    OpMath,

    // Surface state (Maya samplerInfo, Redshift State). i0 = StateValue.
    OpState,

    // Redshift Fresnel: in0 = facing colour, in1 = perpendicular colour; f0 = 1: use IOR,
    // f1 = user curve (exponent), f2 = IOR, f3 = extinction (conductor), f4 = 1: correct intensity,
    // i0 = 0 dielectric / 1 conductor.
    OpFresnel,

    // Ambient occlusion (traces rays): in0 = bright, in1 = dark; f0 spread, f1 falloff,
    // f2 max distance (cm, 0 = any), f3 = 1: invert, f4 = 1: occlusion in alpha; i0 = rays.
    OpOcclusion,

    // Procedural noise: in0 = colour 1, in1 = colour 2. i0 = NoiseType, i1 = octaves,
    // i2 = coordinates (NoiseSpace), i3 = seed. f0 = 1: invert colours, f1,f2 = range min/max,
    // f3 = range bias (0.5 = none), f4 = gain (amplitude kept per octave), f5 = lacunarity
    // (frequency per octave), f6 = distort, f7 = distort scale, f8 = time, f9..f11 = scale,
    // f12..f14 = offset, f15 = contrast.
    OpNoise,

    // Attribute: vertex colour set / per-particle value / per-object user data. i0 = attribute slot
    // (renderer-assigned, -1 = none), i1 = 1: alpha is luminance. in0 = default, in1 = colour gain,
    // in2 = colour offset; f0 = alpha gain, f1 = alpha offset.
    OpAttribute,

    // Redshift Jitter: in0 = colour. i0 = id source (0 object, 2 name, 4 user data), i1 = seed (all).
    // f0,f1 hue variation min/max (turns), f2,f3 saturation, f4,f5 value (multipliers),
    // f6,f7 float output min/max. Output: rgb = varied colour, a = the random float.
    OpJitter,

    // Curvature (traces rays): i0 = mode (0/2 convex, 1/3 concave), i1 = rays; f0 = radius (cm),
    // f1,f2 input min/max, f3 contrast, f4 contrast pivot, f5 bias, f6 gain, f7,f8 output min/max,
    // f9 = 1: clamp, f10,f11 clamp min/max.
    OpCurvature,

    // Switches the texture coordinates for the ops that follow: i0 = 0: back to the surface's
    // uv; 1, 2, 3: planar projection along X, Y, Z. f0..f2 scale, f3..f5 offset, f6..f8 rotation
    // (turns), i1 = space (0 world, 1 object). i3 > 0 (planar and mode 5): a placement matrix (world -> the
    // placement box's -1..1 space, 12 floats) in the shader table at i3 - 1, used instead of scale / offset / turn.
    OpSetUv,

    // Tri-planar blend of the three projections: in0 = X image, in1 = Y image, in2 = Z image
    // (the nodes feeding them see the projected uv). f0 = blend amount, f1 = blend curve,
    // f2..f4 = scale, f5..f7 = offset, f8..f10 = rotation (turns), i1 = space (0 world, 1 object).
    // Hosts set this one up; the renderer adds the OpSetUv steps. A placement matrix: the node's table holds it
    // (12 floats, world -> box -1..1; the box holds one image), the renderer sets i3 = its offset + 1.
    OpTriPlanar,

    // Matcap: in0 = the matcap image (the nodes feeding it see uv from the surface's direction as
    // the camera sees it). f2,f3 = scale u, v, f8 = rotation (turns), i1 = space (0 world, 1 camera,
    // 2 normal = camera). Output: in0. The renderer adds the OpSetUv step (mode 4).
    OpMatCap,

    // Image projected from the render camera: i0 = texture (renderer-set), in0 = colour off screen.
    // Output: the image at the hit's position on screen.
    OpCameraMap,

    // Redshift Ray Switch: what the hit was found by. in0 = camera (front), in1 = camera (back),
    // in2 = reflection, in3 = refraction, in4 = GI (matte bounces). f0 = 1: camera front/back
    // differ, f1, f2, f3 = 1: reflection / refraction / GI use their own input (else camera's).
    OpRaySwitch,

    // Maya grid. in0 = line colour, in1 = filler colour, f0 = contrast, f1..f4 = repeat u, v and
    // offset u, v, f5 / f6 = line width in u / v (fraction of a cell; lines on the cell edges),
    // f7 = uv rotation (turns).
    // Lines are filtered over the ray footprint (no shimmer when they are finer than a pixel).
    // Alpha = the line mask (after contrast), as Maya's outAlpha.
    OpGrid,

    // Round Corners (traces rays; Redshift's RoundCorners): the shading normal with edges rounded off:
    // the average normal of the surfaces within f0 cm of the hit (found by short rays across a sphere
    // of that radius, along the normal and the two surface directions, as Cycles' Bevel node).
    // i0 = rays at camera hits (later bounces: 1), i1 = 1: only the hit's own object counts. f1 = width of
    // the bell-shaped falloff with distance, as a fraction of the radius (0 = even weighting).
    // i1 = 2 (Clip Geo's cut edge): only instances f2 .. f4 - 1 count (one cut object), and the hit is
    // rounded only where a cut face (instances f3 .. f4 - 1) meets the original surface (f2 .. f3 - 1).
    // i1 = 3: render-time Clip Geo (LaunchParams::clipInfo): rounded only where a receiver meets its cut face.
    // Output: rgb = the world-space normal as 0.5 + 0.5 n, facing the side the ray came from.
    OpRoundCorners,

    // Faux Volume (traces rays): a fake glowing volume inside the object, after Disney's "Splat" shader
    // (Litaker et al., SIGGRAPH 2023 Talks): glow builds up along the camera ray's way through the object,
    // from where it enters to where it leaves, with the density looked up at one random point on the way.
    // in0 = colour, in1 = density multiplier at the surface (a mask). f0 = density per cm, f1 = noise size (cm,
    // object space), f2 = noise amount (0 = even), f3 = longest way through looked for (cm), f4 = intensity.
    // i0 = 1: other objects inside are passed through, i1 = noise octaves, i2 = mode (0: thick parts glow,
    // 1 - e^(-density x length); 1: thin parts glow, e^(-density x length)), i3 = noise seed. f5 = blur inside
    // (0..1: the way in tipped at random within a cone, so holes and objects inside go soft), f6 = 1: solid (hollows
    // count as filled: the length runs to the last way out along the ray, up to 16 rays).
    // Output: rgb = colour x glow x intensity, alpha = the glow (0..1). Back faces and shadow rays: 0.
    OpFauxVolume,

    // Paint flakes (Redshift Car Paint): the object's space cut into cubes of f0 cm; each holds a flake
    // with chance f1. i0 = seed. Output: rgb = 1 on a flake, 0 between them; alpha = the flake's own
    // random number (0..1). i1 = 1: a tangent-space normal map instead (Redshift's Flakes node): flakes tilted by
    // up to f2 (0..1), (0.5, 0.5, 1) between them; f3 = flake size (share of a cell, 0..1); i2 = space (0 world,
    // 1 object, 2 uv: cells of f0 in uv).
    OpFlakes,

    // UV Projection (Redshift's): in0 = the colour read with projected coordinates (the nodes feeding it see them),
    // in1.x = alpha. i0 = projection (1 planar, 2 spherical, 3 cylindrical, 4 ball, 5 cubic), i1 = space (0 world,
    // 1 object). f0..f2 = 1 / scale, f3..f5 offset (cm), f6..f8 rotation (turns), f9 / f10 = u / v angle (radians,
    // spherical and cylindrical: the span of the image), f11, f12 = uv repeat, f13, f14 = uv offset, f15 = uv
    // rotation (turns). The renderer adds the OpSetUv step (mode 5).
    OpUvProjection,

    // Closest mesh surface. in0/1: near/far colors, in2/3: interior colors.
    // i0: table offset, i1: ramp key count, i2: geometry float count, i3: target mode.
    // f0/1: near/far in cm, f2: normalize distance, f3: include backsides, f4: interior, f5: solid mode.
    // f6: output 0 colour (alpha = distance), 1 direction, 2 alpha (falloff + breakup). f7: falloff curve key count
    // (0 = straight line 1 -> 0), f8: breakup mode (0 none, 1 falloff only, 2 all), f9: breakup amount, f10: softness.
    // in0/1 near/far colour, in2/3 interior near/far, in4 breakup noise (x).
    // Table: gradient keys (5 floats each), falloff keys (position, value, interp), then the geometry records:
    // Geometry records: min xyz, max xyz, escape offset, triangle count, then triangles (xyz x 3, object ID).
    OpDistance,

    // A tangent-space normal map laid over a world-space normal (Round Corners' output): in0 = the world normal
    // as 0.5 + 0.5 n, in1 = the normal map's colour. The map tilts the normal in the surface's u / v directions,
    // f0 = strength, i0 = 1 flips the map's green. Output: world normal as 0.5 + 0.5 n.
    OpNormalTilt,

    // Particle Info: one value of the particle that was hit (Maya particles / nParticles, Alembic points, instancer
    // copies). i0: attribute slot of the packed record named in ShaderNode::attribute (filled by the compiler, as
    // OpAttribute), i1: ParticleInfoOutput. f0: lifetime to use when the particle has none (Age Normalized).
    // Records (bv::kParticleInfoA..P): A = (id, age s, lifetime s, size cm), V = (velocity xyz cm/s, speed),
    // C = (colour rgb, opacity), P = (world position xyz, 1). Not a particle: index 0, random per object,
    // colour white, the rest 0.
    OpParticleInfo,

    // Texture coordinates for the procedurals (OpPattern, OpNoise with NoiseFromInput): i0 = NoiseSpace (object,
    // uv as (u, v, 0), world). The point is first moved by f9..f11, then scaled by f0..f2, turned by f6..f8 (turns, about X then Y then Z) and moved
    // by f3..f5. Output: rgb = the point, alpha 0.
    OpCoord,

    // BrianVision's extra procedurals (device/procedural.h): i0 = PatternKind, in0 = colour 1, in1 = colour 2,
    // in2 = the point (an OpCoord), in3.x = an extra input (Stripes' Along, Muscle Ends' Bundles; i1 = 1 when connected).
    // f0.. = the kind's settings in the order PatternKind lists; f15 = 1: invert. Noise Lab kinds: i2 = fractal (1 basic,
    // 2 FBM, 3 turbulence, 4 ridged, 5 hybrid), i3 = metric (1..3) | shape << 4 (1 none, 2 bands, 3 sine, 4 steps).
    // Output: rgb = colour 1 .. colour 2 by the value, alpha = the value.
    OpPattern,

    OpCount
};

enum ParticleInfoOutput : uint32_t
{
    ParticleIndex,
    ParticleRandom,
    ParticleAge,
    ParticleLifetime,
    ParticleAgeNormalized,
    ParticleSize,
    ParticleVelocity,
    ParticleSpeed,
    ParticleColor,
    ParticleOpacity,
    ParticlePosition,
};

// Names of the per-particle records Particle Info reads (attribute sets / per-copy user data).
#define BV_PARTICLE_INFO_A "bv:particleInfo"
#define BV_PARTICLE_INFO_V "bv:particleVelocity"
#define BV_PARTICLE_INFO_C "bv:particleColor"
#define BV_PARTICLE_INFO_P "bv:particlePosition"

constexpr int kDistanceBounds = 8;
constexpr int kDistanceTriangle = 10;

// Layer blend modes (Redshift Color Layer's order, then Maya layeredTexture extras).
enum BlendMode : uint32_t
{
    BlendNormal = 0,
    BlendAverage,
    BlendAdd,
    BlendSubtract,
    BlendMultiply,
    BlendDifference,
    BlendLighten,
    BlendDarken,
    BlendScreen,
    BlendHardlight,
    BlendSoftlight,
    BlendBurn,
    BlendDodge,
    BlendOverlay,
    BlendExclusion,
    BlendDivide,
    BlendSaturate,   // Maya: below * (1 + layer)
    BlendDesaturate, // Maya: below * (1 - layer)
    BlendIlluminate, // Maya: below * 2 * layer
    BlendReplace     // Maya "None": the layer, ignoring its alpha
};

enum MathOp : uint32_t
{
    MathAdd = 0,  // in0 + in1 (+ in2 + in3)
    MathSubtract, // in0 - in1 - in2 - in3
    MathMultiply, // in0 * in1
    MathDivide,   // in0 / in1
    MathPower,    // in0 ^ in1
    MathAverage,  // average of in0..in(i1-1)
    MathReverse,  // 1 - in0
    MathClamp,    // in0 clamped to in1..in2
    MathSetRange, // in0 from in3..in4 to in1..in2 (Maya setRange)
    MathCondition, // in0.x <op f0> in1.x ? in2 : in3 (op: 0 ==, 1 !=, 2 >, 3 >=, 4 <, 5 <=)
    MathLuminance, // brightness of in0
    MathGamma,     // in0 ^ (1 / in1)
    MathRgbToHsv,
    MathHsvToRgb,
    MathMix,       // in0 + (in1 - in0) * in2.x
    MathMin,
    MathMax,
    MathAbs,
    MathContrast,  // Maya contrast: in0 with contrast in1 around bias in2
};

enum StateValue : uint32_t
{
    StateFacingRatio = 0, // 1 facing the camera ray, 0 edge-on
    StateUv,              // (u, v, 0)
    StatePointWorld,      // cm
    StatePointObject,     // cm, the object's own space
    StateNormalWorld,
    StateNormalObject,
    StateFlippedNormal,   // 1 on the back side
    StateRayDirection,    // world direction of the ray that hit
    StateRayLength,       // distance from the ray's start to the hit (cm)
};

enum NoiseType : uint32_t
{
    NoiseCell = 0,     // cellular (distance to the nearest random point)
    NoiseFractal = 2,  // fractal Brownian motion (Redshift's numbering: 1 is unused)
    NoiseTurbulence,   // sum of |noise| (billowy)
    NoiseRidged,       // ridged multifractal
    NoiseVoronoiEdges, // distance to the cell edge (F2 - F1)
    NoiseBox,          // flat-valued blocks with narrow blends at their walls (Maxon's Box Noise)
};

enum NoiseSpace : uint32_t
{
    NoiseObject = 0, // the object's own space (sticks to the object as it moves)
    NoiseUv,         // texture coordinates (u, v, 0)
    NoiseWorld,
    NoiseFromInput,  // OpNoise only: the point is in2 (an OpCoord, which did the scale / offset / rotation); then
                     // f9 = 1: absolute (|2v - 1|), f10 = brightness, f11 = cycles (Mod Noise's bands)
};

// Maxon Noise (Redshift's RedshiftMaxonNoise): OpNoise type NoiseMaxon + Redshift's noise_type number (1 Box ..
// 34 Ridged Multi Fractal; 18 is unused). Drawn by device/procedural.h's lookalikes.
constexpr uint32_t NoiseMaxon = 100;

// OpPattern kinds and their settings (f0, f1, ...).
enum PatternKind : uint32_t
{
    // The user's After Effects Noise Lab: f0 octaves, f1 lacunarity, f2 gain, f3 octave turn (radians), f4 cell jitter,
    // f5 warp, f6 warp scale, f7 contrast, f8 brightness, f9 bands (shapes, marble / wood bands), f12 seed.
    PatPerlin = 0, PatSimplex, PatValue, PatBlocky, PatCellF1, PatCellF2, PatCrackle, PatVoronoi, PatWaves, PatMarble, PatWood,
    // Escape-time fractals in the point's x, y: f0 iterations, f1 zoom, f2, f3 centre, f4, f5 Julia's c, f6 power
    // (Multibrot), f9 value inside the set, f10 growth (0..1: the set grows from its centre, detail builds up), f11 = 1 / 2: the point is in object / world space
    // (the fractal then lies across the axis the surface faces most; 0: uv).
    PatMandelbrot = 20, PatJulia, PatBurningShip, PatTricorn, PatMultibrot,
    // Michelangelo's tissue (3D), settings in the order of its functions (device/michelangelo_kinds.h):
    PatMuscle = 40,  // bundle, long, fibres, gap, twist, gives, angle, tilt, seed
    PatMuscleEnds,   // middle, length, ragged, finger, soft, ends, angle, tilt, seed (in3 = bundles)
    PatTendon,       // size, crimp, crimp length, streaks, gives, angle, tilt, random, seed
    PatFat,          // size, coverage, cluster, soft, gives, random size, squash, seed
    PatFascia,       // size, long, amount, detail, sharp, angle, tilt, seed
    PatVessels,      // size, thickness, branches, wander, amount, gives, taper, seed, trunk width, branch width, branch length
    PatBone,         // kind, size, porous, stretch, gives, angle, tilt, seed
    PatSuture,       // width, wiggle, size, detail, gives, angle, offset, seed
    PatFibres,       // thickness, length, angle, wave, seed
    // Michelangelo's surface patterns (2D, in the point's x, y):
    PatWeave = 60,   // weave, size, thread, round, strands, gives, bands, turn
    PatKnit,         // stitch, size, tall, yarn, rib, twist, turn, irregular
    PatScales,       // shape, size, long, overlap, bevel, gives, random, turn
    PatStripes,      // shape, size, count, profile, width, angle, bend, random (in3 = along)
    PatTiles,        // shape, size, fill, bevel, turn, random, shift rows, seed
    PatShape,        // shape, size, stretch, soft, sides, inner, turn
    PatScratches,    // length, width, count, angle, spread, seed, crossed
    PatSwirl,        // size, rings, cover, seed, one spin, arcs
};

} // namespace bv
