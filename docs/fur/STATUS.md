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
