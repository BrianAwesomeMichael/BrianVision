# Fur node: status

(Being written phase by phase; the final summary goes at the top when all phases are done.)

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

| Scene | Hairs | Points | Generation | Est. GPU memory | Render (960x540, 128 spp, RTX 4080) |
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

| Scene | Hairs | Points | Clumps | Generation | Est. GPU memory | Render |
|---|---|---|---|---|---|---|
| fur-sphere curl | 125,693 | 3,142,325 | 0 | 0.11 s | 386 MB | 8.41 s |
| fur-sphere clump | 125,693 | 1,131,237 | 1,500 | 0.09 s | 132 MB | 7.57 s |
| fur-sphere frizz | 125,693 | 1,131,237 | 0 | 0.09 s | 132 MB | 8.18 s |
| fur-sphere all | 125,693 | 3,142,325 | 1,500 | 0.11 s | 386 MB | 8.59 s |
| fur-plane all | 33,836 | 845,900 | 600 | 0.02 s | 104 MB | 2.84 s |
| fur-head (preset) | 181,575 | 3,086,775 | 3,000 | 0.21 s | 374 MB | 4.29 s |
