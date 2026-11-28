# Fur node: status

Branch `feature/fur-node`, 2026-11-28. Everything below was checked by automated tests, headless Maya (mayapy)
and renders I looked at as PNGs. **Nothing has been seen in the Maya GUI**: the viewport preview, the Attribute
Editor layout and the menu are untested by eye (the viewport doesn't run in headless Maya).

## Summary

**Done**
- Shared Groom Map Spec v2: Groom map (direction R/G, length B, density A) and Style map (flatness R, curl G,
  clump B, frizz A), 8/16-bit PNG and EXR, MikkTSpace frame from the chosen UV set, the spec's defaults for
  missing maps and weak directions. Written down for Michelangelo in `GROOM_SPEC.md`, with the `.fur.json` keys.
- Generator (`core/src/fur.cpp`, CPU, all cores): stable root scattering (triangle + barycentrics, from a rest
  pose), growth (lean, length, gravity), clump, curl, frizz, variance, root/tip colour with hue/value variation,
  thinning by Max Hair Count / memory budget, auto LOD, two-key growth for deformation blur.
- Rendering: OptiX round curves (existing) with the Chiang 2016 hair shader (existing); new two-key curve
  structures for deformation blur; new GPU-memory report from the renderer.
- Maya: `bvFur` node (ID 0x00143502) with every parameter, viewport preview, Attribute Editor, BrianVision >
  Fur menu (create on selected meshes, load / save `.fur.json`), scene translator, IPR (edits = full update,
  moves = quick), Hair Shader override, render layers / object settings like other objects.

**Partial / not built**
- Ribbons (flat camera-facing strips): a switch that does nothing yet (greyed); round tubes always.
- "Lazy per-patch generation": generation is parallel per patch, but not on demand (decision 28).
- Auto LOD works but is slower to render at coarse settings (decision 29); off by default.
- Viewport preview, AE layout and menu: built, parsed and loaded in headless Maya, never drawn.
- UDIM groom maps aren't read (maps are clamped to 0..1).
- No collision with the mesh beyond the root's own tangent plane (long gravity-bent hair can pass into a curved
  surface).

**Known issues**
- At default settings the 4 GB memory budget thins very dense grooms (1.8M hairs on the test head -> 69%), with
  thicker hairs to compensate. Raise Memory Budget on cards with more memory.
- Pre-existing, not fur (found while testing): in an IPR quick update, any material that doesn't come from a
  Maya shader node (e.g. the default hair material of a hair system without a shader) is replaced by a plain grey
  material. Fur's own material is handled (decision 33); the others are not.
- The memory estimate is calibrated on one GPU (RTX 4080) and one scene; not measured on an RTX 2080.

**Test results** (last run 2026-11-28)
- `fur_tests.exe`: 52 / 52 channel tests pass.
- `mayapy tools/maya_smoke_test.py`: 166 / 166 (was 157; 9 new fur checks).
- `mayapy tools/maya_fur_test.py`: 6 / 6 (clean scene: render, shader override, IPR full / moved / scaled).
- No GPU shader code changed (only how curves are uploaded), so plain render speed and the white furnace are
  unchanged; not re-measured.

**What to check first (by hand in Maya)**
1. Select a mesh, BrianVision > Fur > Create Fur on Selected Meshes. Is the viewport preview there, does it update
   when you change Length / Density / maps, and is Display % comfortable on your machine?
2. Load `tests/fur/head.fur.json` (or a Michelangelo export) with Load Preset: are the maps' directions right
   on your UV layout (R = along U, G = along V)?
3. A deforming character with a Rest Frame: does the fur stick to the skin without popping over the shot?
4. A smoothed (3-key / subdivided) mesh: set Smooth Surface Levels to 1-2 (decision 31), check the roots touch.
5. Render times and the look against the team's Redshift fur, if any.

## Phase 1: map readers, tangent frame, root scattering

- Built: `core/include/bv/fur.h`, `core/src/fur.cpp` (map reading: PNG 8/16-bit, EXR, HDR; bilinear sampling;
  MikkTSpace frame; scattering), `tests/fur_tests.cpp` (`fur_tests.exe`), `tools/make_fur_test_maps.py`
  (16-bit PNG test maps in `tests/fur/`), bvrender scenes `fur-sphere`, `fur-plane`, `fur-head`
  (`BV_FUR_PHASE=1` = roots as dots, blue = density 0 .. red = 1), `tools/exr_to_png.py`.
- Tests: 52 / 52 pass (the whole suite was written up front; the phase 1 ones: directions per channel,
  rotated UVs, density 0 / 0.5 / 1, striped density, defaults, stability).
- Renders (`renders/phase1_*.png`, 960x540, 64 spp, RTX 4080): plane bands read 1 / 0.25 / 1 / 0 across U as
  the map says; head hairline at 25 degrees below the equator as the map says. First plane render showed the
  scatter sequence as rows of dots on the two big triangles; fixed with jitter (decision 10).

| Scene | Root candidates (before the density map) | Scatter time | Render |
|---|---|---|---|
| fur-sphere | 125,693 | 0.002 s | 0.34 s |
| fur-plane | 60,000 | 0.001 s | 0.31 s |
| fur-head | 254,343 | 0.003 s | 0.32 s |

## Phase 2: growth (direction, flatness, length, gravity), curves with a flat colour

- Built: growth in `core/src/fur.cpp` (`Grower`: start direction = cos(lean) N + sin(lean) D, gravity bend,
  root lift), strands into a `CurveSet` (OptiX round Catmull-Rom curves, existing). `BV_FUR_PHASE=2` renders
  them with a plain matte colour.
- Tests: 52 / 52 (direction, lean, diagonal = straight, length B, flatness / Max Lean, gravity 45 degrees).
- Renders (`renders/phase2_*.png`, 960x540, 128 spp): sphere combed down away from the top pole; head parted
  along the top, combed away and down; plane length bands visible along V, hair leaning +U into the bald band.
  **Bug found and fixed**: stray hairs at the plane's bald edge (map filtering wrapped around; now clamped,
  decision 5).

| Scene | Hairs | Points | Generation | Est. GPU memory (first, too-low estimate) | Render (960x540, 128 spp, RTX 4080) |
|---|---|---|---|---|---|
| fur-sphere | 125,693 | 1,131,237 | 0.09 s | 132 MB | 1.38 s |
| fur-plane | 33,836 | 439,868 | 0.01 s | 53 MB | 0.72 s |
| fur-head | 181,575 | 3,086,775 | 0.20 s | 374 MB | 1.33 s |

## Phase 3: hair shader, colour maps, specular controls

- Built: `furMaterial()` turns the node's shading parameters into the existing Chiang 2016 hair material
  (`core/device/hair.h`, white furnace 0.9997-1.0 since session 13; no GPU code changed in this phase). Color
  mode: per-strand root / tip colours (Color Map / Tip Color Map / Default Color x Tip Tint, hue / value
  variation) blended along the hair by a small node graph (attribute -> set range on v -> mix). Melanin mode:
  melanin, pheomelanin, dye. Specular Strength x Tint -> R lobe; Transmission -> TT lobe.
- New test maps: `sphere_color.png` (six root colours around U), `sphere_tipcolor.png` (paler tips).
- Renders (`renders/phase3_*.png`, 960x540, 256 spp): sphere shows the six bands with paler tips; head is the
  preset's melanin 0.55 brown; plane is melanin 0.15 / pheomelanin 0.3 with a pink dye.
- Measured (fur-sphere, 480x270, 128 spp, mean of a box of fur in the middle of the ball, vs the default):

| Change | Fur brightness |
|---|---|
| Specular Strength 0 | 0.42 x |
| Specular Strength 2 | 1.80 x |
| Transmission 0 | 0.39 x |

| Scene | Hairs | Generation | Render (960x540, 256 spp) |
|---|---|---|---|
| fur-sphere | 125,693 | 0.09 s | 7.30 s |
| fur-plane | 33,836 | 0.01 s | 2.58 s |
| fur-head | 181,575 | 0.20 s | 3.71 s |

## Phase 4: curl, clump, frizz, variance

- Built (in `Grower::grow`): clump (guides = Clump Count centre hairs, nearest by rest root, pull x Style B x
  t^shape), curl (centred helix, frame carried along the hair, ramps in after Curl Start), frizz (smooth noise,
  root to tip amplitude x Style A), length variance and the per-hair curl randomness.
- Tests (in the 52): curl radius = Curl Radius x Style G (0.2 / 0.1 / 0 measured 0.200 / 0.100 / 0); clump tip
  distance to the centre hair x (1 - amount x B) (0.20004 / 0.60001 vs 0.2 / 0.6); frizz displacement x Style A
  (ratio 0.5 exact); roots stay on the surface with curl and frizz; length variance range.
- Renders (`renders/phase4_*.png`, 960x540, 256 spp): sphere with curl / clump / frizz alone and all three;
  plane with the Style map ramps (curl across U, clump along V: clumps grow towards the far edge); head preset.

| Scene | Hairs | Points | Clumps | Generation | Est. GPU memory (first, too-low estimate) | Render |
|---|---|---|---|---|---|---|
| fur-sphere curl | 125,693 | 3,142,325 | 0 | 0.11 s | 386 MB | 8.41 s |
| fur-sphere clump | 125,693 | 1,131,237 | 1,500 | 0.09 s | 132 MB | 7.57 s |
| fur-sphere frizz | 125,693 | 1,131,237 | 0 | 0.09 s | 132 MB | 8.18 s |
| fur-sphere all | 125,693 | 3,142,325 | 1,500 | 0.11 s | 386 MB | 8.59 s |
| fur-plane all | 33,836 | 845,900 | 600 | 0.02 s | 104 MB | 2.84 s |
| fur-head (preset) | 181,575 | 3,086,775 | 3,000 | 0.21 s | 374 MB | 4.29 s |

## Phase 5: performance, LOD, memory budget, motion blur, .fur.json, Maya

- Built: two-key curve structures (`core/src/renderer.cpp`, `CurveSet::motion`); GPU memory report
  (`RenderResult::sceneMemoryMb / sceneMemoryPeakMb`); `.fur.json` reader in the core and in Maya
  (`brianvision/fur.py`); the `bvFur` node (`maya/src/FurNode.*`), translator (`fur()` in SceneTranslator.cpp),
  IPR (IprTracker.cpp), AE template, menu, icon; `tools/maya_fur_test.py`.
- Renders: `renders/phase5_motion_blur.png` (ball moving 0.5 cm and swelling 10% over the shutter: the left edge
  barely moves and stays sharp, the right edge smears, the hair moves with the skin), `phase5_head_budget100MB.png`,
  `phase5_head_lod20px.png`, `phase5_head_1.8M_hairs.png`, `phase5_maya_ball.png` (rendered in headless Maya).

Memory (fur-head, measured by the renderer: the drop in free GPU memory; the renderer alone takes 250 MB):

| Hairs | Segments | Kept after the build | Peak while building | Estimate (215 B / segment) |
|---|---|---|---|---|
| 181,575 | 2.9 M | 264 MB | 366 MB | 596 MB |
| 1,248,116 (default budget) | 20.0 M | 1,750 MB | 3,938 MB | 4,095 MB |
| 1,816,055 (no budget) | 29.1 M | 2,538 MB | 5,840 MB | 5,958 MB |

Generation and render (960x540, 256 spp, RTX 4080):

| Case | Hairs | Points | Generation | Render | Image vs full fur (rms; noise between two seeds 0.014) |
|---|---|---|---|---|---|
| head, plain | 181,575 | 3,086,775 | 0.21 s | 4.30 s | - |
| head, budget 100 MB (old estimate) | 48,772 (26.7%, thickened) | 829,124 | 0.19 s | 2.63 s | 0.020, 1.6% brighter |
| head, auto LOD 20 px / segment | 181,575 | 1,323,229 | 0.20 s | 7.08 s | 0.0065 |
| head, auto LOD 8 px / segment | 181,575 | 2,696,119 | | 4.38 s | |
| head x10 density, no budget | 1,816,055 | 30,872,935 | 0.51 s (scene build 1.27 s) | 8.40 s | - |
| sphere, deformation blur | 125,693 | 1,131,237 | 0.14 s (grown twice) | 9.11 s | - |

- Maya (headless, 480x270, 64 spp): 240,820 hairs generated in 0.06 s, whole scene read + render 1.1-1.3 s.
- Found and fixed while testing in Maya: the node's bounding box was wrong (Maya gives an empty box for mesh data;
  now from the points); an IPR move of a furry mesh was a full update (now quick; decision 33).