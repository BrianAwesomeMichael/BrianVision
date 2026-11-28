# Fur node: decisions

Choices made while building without being able to ask. Each says what was chosen and why. Newest last.

## Setup

1. **Baseline commit.** Almost all of BrianVision (sessions 2-13) had never been committed: only the roadmap
   was in git. The fur commits can't stand on their own without it, so the first commit on `feature/fur-node`
   is a snapshot of the working tree as it was (363 files, 3 MB; checked for secrets and large files first).
   `main` is untouched.
2. **Maya node ID** `0x00143502` for `bvFur`, claimed in `NODE_IDS.csv` per the shared rules.
3. **No new libraries.** Everything uses what the project already has: stb_image (public domain / MIT) and
   tinyexr (BSD-3) to read maps, MikkTSpace (zlib) for the tangent frame, OptiX's own curve primitive, the
   existing Chiang 2016 hair shader. The JSON reader for `.fur.json` is a small one written for this.
4. **Where the generator runs.** On the CPU in the core library (`core/src/fur.cpp`), when the scene is read,
   because OptiX needs every curve before it builds its acceleration structure. Both bvrender and the Maya
   plugin call the same code, so the tests check what Maya renders.

## Maps (Shared Groom Map Spec v2)

5. **Image orientation**: v = 0 is the bottom row of the image, v = 1 the top, as every other texture in the
   renderer (and Maya / Substance). Texel centres at (i + 0.5) / size; bilinear filtering; **clamped at the
   edges**, not repeated: the first plane render grew stray hairs at u = 1 where the map is bald, because the
   filter blended in the u = 0 column (density 1). Groom maps are painted in 0..1, so nothing should bleed
   across the UV border. UDIM tiles are not read (everything outside 0..1 takes the edge value).
6. **Data vs colour**: Groom and Style maps are read as stored (8-bit and 16-bit PNG divided by 255 /
   65535, EXR as is): no sRGB decoding, as the spec says "linear (non-color) data". Color and Tip Color maps
   are colours: 8- and 16-bit files are sRGB-decoded, EXR / HDR taken as linear.
7. **A missing Style map is flatness 1** (the spec: "missing map = all channels 1.0"), so without a Style map
   the hair lies at Max Lean. Max Lean defaults to 90 as the spec says; with no Style map that means flat fur.
   Kept literally because it is what Michelangelo will assume.
8. **Direction is normalized after filtering, magnitude < 0.02 = none** (spec). Tested: a part line where
   filtering averages opposite directions to ~0 falls back to the Default Direction.
9. **No UVs**: maps are ignored (warning) and the frame is any pair of directions perpendicular to the normal.

## Roots

10. **Scattering**: each triangle gets area x Density candidates (the fraction by a random number of the
    triangle's own), spread inside it by a low-discrepancy (R2) sequence jittered by half the spacing (the
    plain sequence formed visible rows on big triangles: seen in the first plane render, fixed). Then each
    candidate is kept with probability Groom A (its own random number). This is "stratified" rather than true
    blue noise: hairs on neighbouring small triangles can still land close together. Chosen because every
    hair stays where it is when other hairs or other triangles change, which matters more for animation.
11. **Rest pose**: roots (triangle + barycentrics) are chosen on a rest mesh when given (the Maya node's Rest
    Frame), so counts and places don't change as the mesh deforms. Without it, the current mesh: a deforming
    mesh then changes counts per triangle (popping).
12. **Root height**: the strand's centre starts one root radius above the surface so the tube sits on the skin
    instead of half inside it.

## Growth

13. **Length Variance** only shortens: length x (1 - variance x random). So Groom B = 1 stays the longest a
    hair gets, as "map 1.0 = full parameter value" suggests.
14. **Thickness** is the diameter in cm (Root 0.006 = 60 microns, Tip 0.002).
15. **Gravity**: the direction at fraction t is normalize(start + Gravity x t x down); Gravity 1 turns the tip
    ~45 degrees down. Where gravity would point the hair into the surface the direction is held at the surface
    (only against the root's own tangent plane: there is no collision with the rest of the mesh).
16. **Direction Noise** (degrees): 60% smooth swirls (noise of the rest position, size Direction Noise Scale
    cm) + 40% per-hair jitter. Pure per-hair noise looks like static; pure smooth noise looks combed in waves.
17. **Curl**: a helix centred on the uncurled hair, radius = Curl Radius x Style G, Frequency in turns per cm
    of hair (so short and long hairs curl alike), random phase per hair; Randomness spreads frequency and
    radius by +-50% x Randomness. Curl Start = fraction of the hair where curl begins; it sets in over the next
    10% of the hair so the root never moves.
18. **Clump**: Clump Count centres spread evenly over the surface by area (not by density). Each hair belongs
    to the centre nearest its rest root and is pulled towards the centre hair's point at the same fraction of
    the length by Clump Amount x Style B x t^Clump Shape (shape 1 = linear from the root, higher = only the
    tips). The centre hair is grown with the same rules (no clump / curl / frizz) from its own root.
19. **Frizz**: smooth random displacement (value noise, Frequency wiggles per cm), amplitude from Frizz Root to
    Frizz Tip, x Style A; it fades in over the first 10% so the root stays on the surface.
20. **Order**: gravity, then clump, then curl, then frizz (as the spec lists them), so clumps curl per hair.

## Colour and shading

21. **Colour mode** (new parameter, not in the spec's list): *Color* (default: root colour from the Color Map
    or Default Color, tip colour from the Tip Color Map or the root colour, used as the hair's albedo through the
    Chiang shader's colour mapping) or *Melanin* (physical pigments, Dye Color on top). The spec lists both a
    colour map and melanin; one switch says which one drives the shader.
22. **Root/Tip Blend** 0..1 = how much of the hair, counted from the tip, blends towards the tip colour
    (linear). **Tip Tint** (new): multiplies the tip colour, so a tip colour can be set without a map.
23. **Hue / Value Variation** per hair, the same random shift at root and tip. In Melanin mode, Value Variation
    varies the melanin per strand instead (the shader's own variation).
24. **Specular Strength x Specular Tint** colour the R lobe (surface reflection); **Transmission** scales the TT
    lobe (light through the fibre). Dye Color is the Melanin mode's dye; ignored in Color mode.

## Performance

25. **Max Hair Count and the memory budget** thin the fur to a stable random subset (each hair has its own
    "keep" number; the same hairs survive every frame) and thicken the survivors by 1 / sqrt(kept share) so the
    fur covers about as much. Memory is estimated at ~132 bytes per segment (points, segment data, colours,
    curve BVH); not measured per scene on the GPU.
26. **Ribbons** (flat camera-facing strips): not built. OptiX's flat curves are oriented by normals, not
    towards the camera, and would need their own hit program; round tubes are used and a warning says so.

## .fur.json

27. **Layout**: `{"groomSpec": 2, "name": ..., "maps": {"groom", "style", "color", "tipColor", "uvSet"},
    "params": {...}}`. Parameter keys are the camelCase names of docs/fur/GROOM_SPEC.md (also the Maya
    attribute names). Map paths may be relative to the preset's folder. A file without `"groomSpec": 2` is
    refused. Michelangelo has no groom code yet, so this layout is a proposal it should follow.
