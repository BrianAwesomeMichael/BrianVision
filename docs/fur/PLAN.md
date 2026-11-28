# Fur node: plan

Branch: `feature/fur-node`. Spec: the brief of 2026-11-28 ("Brian Vision – Procedural Fur/Hair Node",
Shared Groom Map Spec v2). Decisions are logged in `DECISIONS.md`, results in `STATUS.md`.

## What already exists (reviewed 2026-11-28)

- **Strands**: `bv::CurveSet` (scene.h): points (xyz + radius), strand starts, per-strand attributes.
  The renderer builds one OptiX GAS of round Catmull-Rom curves per set (renderer.cpp, "Hair:"), with a
  phantom point at each end so a strand passes through all its points. Hit program `hitCurves`
  (pathtracer.cu): tangent along the strand, uv = (random per strand, 0 root .. 1 tip). Per-strand
  attributes reach attribute shader nodes (spread per segment).
- **Hair shader**: Chiang et al. 2016 (R, TT, TRT + rest) in `core/device/hair.h`, set up through
  `Material::hair` (melanin, pheomelanin, albedo mode, roughness L/A, cuticle tilt, IOR, dye tint, per-lobe
  tints R / TT / TRT). White furnace 0.9997-1.0. Its own GPU programs (only used when a scene has hair).
- **Shader graph**: material inputs can be fed by node graphs (`ShaderNode`, shader_ops.h): attribute
  (per strand), state (uv: v = root..tip), maths (set range, clamp, mix).
- **Motion blur**: two-key GAS builds for meshes and particles; curves have one key (no deformation blur).
- **Tangents**: MikkTSpace per triangle corner (renderer.cpp, for normal maps).
- **Maya**: locator nodes with VP2 draw overrides (VolumeNodes.cpp, LightNodes.cpp), attribute tables
  (AttrTable.h), translator (SceneTranslator.cpp) with curve sets added after spheres (finishCurves).

So the fur node is mostly a **generator** (mesh + maps + parameters -> CurveSet + hair Material) on the
CPU in the core library, plus a Maya node that feeds it, plus two-key curves for deformation blur.

## Architecture

```
core/include/bv/fur.h     FurParams (every node parameter), FurMaps, FurImage, FurRoot, FurStats,
                          scatterFurRoots(), generateFur(), furMaterial(), loadFurPreset()
core/src/fur.cpp          map loading (PNG 8/16-bit, EXR via tinyexr), bilinear sampling,
                          MikkTSpace frame, root scattering, growth, clump/curl/frizz, LOD,
                          memory budget, parallel per-patch generation, .fur.json reader
core/src/renderer.cpp     CurveSet::motion -> two-key curve GAS (deformation blur)
apps/bvrender             scenes fur-sphere, fur-plane, fur-head (+ BV_FUR_DEBUG=roots)
tests/fur_tests.cpp       automated channel tests (executable `fur_tests`, no GPU needed)
maya/src/FurNode.*        bvFur: locator shape under the mesh's transform, inMesh from the mesh,
                          every parameter as an attribute, VP2 preview (display %, guides only)
maya/src/SceneTranslator  bvFur shapes -> CurveSet + hair Material (+ motion keys, rest pose)
maya/scripts              AEbvFurTemplate.mel, brianvision/fur.py (create, .fur.json load/save)
```

Generation runs on the CPU at scene-read time ("render start"), in parallel over patches of triangles,
deterministic per seed. Roots are (triangle, barycentrics, id) chosen on a rest pose, so they stay put on
deforming meshes; growth is then done on the current mesh (and on the shutter open / close meshes for
motion blur, from the same roots, so the two keys match hair for hair).

## Growth (per hair, in the mesh's object space)

1. Root: position, smooth normal N, UV, MikkTSpace tangent U and bitangent V at the root.
2. Maps at the root UV (bilinear): Groom (R, G direction; B length; A density), Style (R flatness,
   G curl, B clump, A frizz). Missing map = 1.0, direction = none.
3. Direction D in the surface = normalize((R-0.5)*2 U + (G-0.5)*2 V); magnitude < 0.02 = none ->
   Default Direction (angle in UV) or gravity projected on the surface. Direction Noise turns D about N.
4. Lean = Style R x Max Lean; start direction = cos(lean) N + sin(lean) D.
5. Length = Length x Groom B x (1 - Length Variance x random).
6. Gravity bends the direction towards world down along the hair; clump pulls towards the nearest clump
   guide (Clump Count guides over the surface); curl winds a helix around the hair; frizz adds smooth
   noise. Root stays on the surface.
7. Points: Segments + 1 (or fewer from Auto LOD: screen size), radius from Thickness Root -> Tip.

## Phases (commit after each)

1. Map readers + tangent frame + root scattering; debug render: roots as dots coloured by density.
2. Growth (direction, flatness, length, gravity) + curve rendering with flat colour.
3. Hair BSDF hookup + colour maps (root / tip, hue / value variation) + spec controls.
4. Curl, clump, frizz, variance.
5. Performance: parallel per-patch generation, auto LOD, memory budget, motion blur (two-key curves),
   .fur.json loading. Maya node, translator, AE, menu, smoke test.

Tests run after every phase: `fur_tests` (channel tests) + renders of the test scenes saved to
`docs/fur/renders/<phase>_<scene>.png`, numbers into STATUS.md.
