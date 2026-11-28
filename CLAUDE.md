# BrianVision â€” session handoff and working rules

A photoreal GPU renderer for the team's anatomy and medical animation work. Built
in-house, NVIDIA only (CUDA + OptiX), internal use only. Maya first. Interface modelled
on Redshift. **Goal: retire the team's Redshift licences.** The plan is in
`docs/ROADMAP.md`; read it first.

## How the user works with me

- The user is a scripter and technical artist with 20 years of pipeline work (Python, MEL),
  not a C++ programmer. I write all the code. Explain in plain language, no code
  walkthroughs.
- Ask only for decisions that are expensive to reverse. State how loosely worded
  requests were read before building.
- The user tests by hand. Say plainly what was only checked by scripts or screenshots.
- Benchmarks are measured, never estimated. (RTX 2080 measurements: the user said on 2026-11-25 they
  don't care about them yet, "nor maybe for a long time". Don't list them as owed; the 2080 stays the
  lowest GPU the code must run on.)
- Standing rule: before creating any Maya node or assigning an MTypeId, read
  `Z:\_SharedResources\Programs\Maya\Plugins\NODE_IDS_RULES.md` and record the ID in
  `NODE_IDS.csv` there.

## Decisions (see ROADMAP section 2)

- Own core, borrowing from Cycles (Apache 2.0). Keep its licence in `third_party/cycles/`
  and mark each borrowed file at the top with its source.
- Lowest GPU is the RTX 2080 (Turing, 8 GB). 40-series features are optional speed-ups.
- C++20 core and Maya plugin. Maya UI in Python/MEL, so the user can edit it.
- Biased shortcuts are allowed only if they don't flicker in animation and don't change
  the look of tissue.

## Neighbouring projects

- **FarmerJoe** (`../../Renderfarm/FarmManager`): the team's render farm manager. Shared-folder design,
  one slot per GPU, keeps Maya open between packets, has licence-seat limits (used for Redshift now).
  BrianVision needs a FarmerJoe job type (ROADMAP phase 2).
- **Michaelangelo** (`../SculptPainter`): the user's sculpt and paint app (C++20, Vulkan).
  Optional future host. This project does not change it (ROADMAP section 9).
- The user's After Effects Denoiser effect: `../../AfterEffects/DEV/Plugins/BriansEffects/effects/Denoiser`
  (OIDN 2.5.1, OptiX, ONNX AI photo models SCUNet/NAFNet in `../../AfterEffects/DEV/ThirdParty`).

## Building and running

```powershell
$cmake = "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
& $cmake --preset vs2022            # first time, and after CMakeLists changes
& $cmake --build --preset release   # -> C:\build\BrianVision\RelWithDebInfo\bvrender.exe
C:\build\BrianVision\RelWithDebInfo\bvrender.exe --scene materials --out renders\test.exr --spp 256
python -I tools\furnace_check.py    # energy check of every material; all should read ~1.00
```

Scenes: `materials` (one ball per material), `textures` (textures, UDIM, normal/bump, anisotropy,
thin film, HDRI), `lights` (point, spot, rect, disk, dome), `lightshapes` (cylinder + mesh lights), `cells` (30k subsurface particles),
`bumptest` (bump/normal orientation), `basic`, `furnace` / `furnace-mesh` (white furnace test),
`nodes` (one ball per shader node, AO-node floor; BV_NODES_NO_AO=1 drops the floor's AO node), `motion`
(moving / deforming / particle motion for the Motion Vectors AOV), `glassbox` (faceted glass cube; BV_GLASS_NOSKIP,
BV_GLASS_SAMEROUGH, BV_GLASS_REFR_ROUGH=<r>). `nested` / `cup` (nested glass: liquid against glass; BV_NESTED_MODE, see session 13 notes). `hair` (three heads of
strands; BV_HAIR_STRANDS / BV_HAIR_ROUGH / BV_HAIR_RADIUS), `furnace-hair` (white strands in a white dome: every pixel 1.0;
BV_HAIR_ROUGH / BV_HAIR_ROUGHA / BV_HAIR_TILT). `caustics` (glass ball / metal ring over a floor, photon caustics;
BV_PHOTONS, BV_CAUSTIC_LIGHT rect|point|sun|dome|cylinder|mesh, BV_CAUSTIC_SHAPE ball|ring; compare with `--caustics` brute force at 16k spp;
`--no-photons`, `--photon-exact`, `--photon-radius`, `--photon-gather`). `volume` (an OpenVDB file, BV_VDB=<file>, 40 cm tall on a floor; BV_VDB_DENSITY / BV_VDB_EMIT grid names, BV_VDB_SCATTER / ABSORB / TINT / G / KELVIN / GLOW / SUN), `volume-check` (exact answers: BV_VOLCHECK=absorb -> exp(-1.6 x BV_VOLCHECK_TINT) (BV_VOLCHECK_VEL=cm/s slides it over a 1 s shutter, BV_VOLCHECK_COLOURGRID=1 the tint as a colour grid), =furnace -> 1 everywhere with `--volume-depth 1000 --total 1000`, =glow: a glowing cube over a floor, compare with BV_NO_VOLUME_LIGHTS=1; BV_VOLCHECK_RAMP=1 emission ramp to (0.5, 1, 2), BV_VOLCHECK_SHADOW=<shadow density scale>). Volume scene: BV_VDB_BLUR=<shutter s>, BV_VDB_VEL=<velocity grid>. `bvrender --vdb-info <file>` prints what the VDB reader makes of a file. `python -I tools/make_test_vdb.py out.vdb [radius [vx]]` writes a small test VDB (vx: plus a velocity grid v).
Maya: `mayapy tools/maya_smoke_test.py` (headless plugin test). Test images:
`python -I tools/make_test_textures.py`. Scenes live in `apps/bvrender/test_scenes.cpp`. Options: `--spp --width --height --gi
--reflection --refraction --total --combined --transparency --clamp --caustics --motion-raw --ao-distance --filter box|triangle|gauss
--filter-size --aov all|name,... --fstop --focal --sun --sss-steps --gpu --bucket <size> --bucket-order spiral|horizontal|hilbert
--adaptive <threshold> --denoise optix|oidn|scunet|scunet-gan|nafnet|nlm` (writes <out>.denoised.exr) `--blades N --vignette 0..1
--motion-blur --post <settings.txt>` (writes <out>.post.exr). With --aov it also writes <out>.aovs.exr and
prints whether the light AOVs add up to the beauty (they should: 1.00000).
Previews: render EXRs are linear; open them in Peeking Tom.

- Writes `<out>.exr` plus `.albedo.exr` and `.normal.exr` (denoiser guides). Plain uncompressed
  float EXR; Peeking Tom opens it.
- `pathtracer.optixir` (the GPU programs) must sit next to the program; the build copies it.
- **CUDA is pinned to 13.0** (CMakePresets.json + `find_package(... EXACT)`). Programs built with a CUDA
  newer than a PC's driver supports fail to load on that PC ("NvvmIRVersion newer than tool"): 13.5 failed
  on the dev PC's driver 610.88 (supports 13.3). 13.0 needs driver R580+ on every render PC. CUDA 13.5 is
  also installed here; don't use it. GPU programs are built for compute_75 (RTX 20xx) and up.

## Code layout

- `core/include/bv/`  public headers: `scene.h` (what a host hands over), `renderer.h`, `exr.h`,
                      `shader_ops.h` (shader-node ops and what their inputs/settings mean; GPU uses it too)
- `core/src/`         CPU side: OptiX setup, scene upload and acceleration structures, EXR writer
- `core/shared/`      headers used by both CPU and GPU: maths, launch parameters, per-object records,
                      `microfacet.h` (GGX, Fresnel, sheen, energy tables; the CPU builds the tables with it)
- `core/device/`      GPU programs: `pathtracer.cu` (path loop, sun, shadows, subsurface walk),
                      `standard_material.h` (the Standard Material's lobes), `shader_graph.h` (node-graph
                      interpreter, a direct callable; noise, ramps, AO...)
- `core/src/shader_compiler.*` node graph -> per-input op lists with register allocation
- `apps/bvrender/`    standalone command-line renderer with built-in test scenes
- `tools/`            `furnace_check.py` (energy test)

## Dev machine (2026-11-21)

- RTX 4080 16 GB, driver 610.88. Visual Studio 2022 (MSVC 14.44, bundled CMake 3.31).
- Maya 2023, 2024, 2026 installed. **The team renders with Maya 2026**, so that's the target.
  Devkit: `E:\Dropbox (Personal)\Art_Misc\scripts\Maya\Dev\DevKits\Maya2026\devkitBase`.
- Particles are made in Cinema 4D and come to Maya as Alembic (ROADMAP section 9). The Alembic
  importer moved to the user's own Maya plugins project, not this one.
- CUDA 13.0 (used) and 13.5 (not used), OptiX SDK 9.1.0 at `C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0`.
- Git: https://github.com/BrianAwesomeMichael/BrianVision (main). Repo-local author BrianAwesomeMichael.
  Commit and push only when the user asks.

## Where things stand

2026-11-21, session 2: **the Standard Material is in.** Built while the user was away; checked
by the furnace test and by eye from PNG previews; **not yet looked at by the user**.

- Lobes: coat, sheen, metal (F82 edge tint), dielectric specular, glass (rough refraction,
  thin-walled, absorption depth), diffuse, thin translucency, random-walk subsurface. Emission,
  opacity (stochastic cutout). One-sample MIS across lobes. See `core/device/standard_material.h`.
- Energy: rough metal multiple-scattering compensation and sheen energy balance from 32x32
  tables built on the CPU at start-up. `tools/furnace_check.py`: every material 0.99-1.00.
- Subsurface on built-in spheres computes the exit exactly (no rays): exact and fast for
  particles. Rays starting just inside a built-in sphere can slip through it, which lost 11%
  of SSS energy before this.
- Sun: light sampling + hitting it by chance, combined with MIS. Shadows pass through glass,
  tinted, and through cutouts.
- **Caustics off, as Redshift/Cycles:** after a matte or rough bounce (GGX alpha > 0.01),
  bounce rays no longer count the sun, sharp lobes are blurred to alpha 0.15 ("filter glossy"),
  and light sampling skips the glass lobe (transparent shadows already carry that light).
  Without these the materials scene was full of fireflies. Biased by design.
- Trace depth like Redshift: GI (diffuse) 3, reflection 4, refraction 8, combined 16. Optional
  indirect clamp (off by default).

Measured on the 4080, 1280x720, 512 samples: materials scene 1.5 s; cells scene (29k
subsurface spheres, glass, membrane, DOF) 3.6 s. Not measured on a 2080 yet.

Known gaps / to look at:
- Rough glass on a smoothed triangle mesh loses ~7% energy in the furnace (0.925; built-in
  spheres 0.996). Likely shading-normal vs geometric-normal mismatch.
- Glowing objects are only found by chance (no light sampling of emissive surfaces): small
  bright emitters are noisy. Real lights (area, dome, point, spot) are the next step.
- Not yet: textures, anisotropy, thin film, diffuse roughness, coat normal, nested dielectrics
  (liquid in glass), SSS that ignores internal objects on meshes (walk exits at any surface).
- Redshift attribute names: checked 2026-11-22 against the installed Redshift's AE template
  (`C:\ProgramData\redshift\Plugins\Maya\Common\scripts`): ours match its Standard Material.
- Speed: the `basic` scene went from 0.19 s to 0.68 s (256 samples) with the Standard Material.
  Causes: every surface now has a specular layer, and shadow rays run any-hit on every object
  (to pass glass and cutouts) instead of stopping at the first hit. Planned fix: split objects
  by visibility mask, trace opaque ones with terminate-on-first-hit and only the see-through
  ones with any-hit.

2026-11-22, session 3: **lights, textures, normal/bump maps, anisotropy, thin film.**
- Lights (`core/device/lights.h`), Maya conventions (shine down local -Z; area light = -1..1 square):
  point and spot (with radius), rect, disk, directional (angular size), dome (colour or lat-long
  HDRI, importance sampled from a brightness map dilated by one pixel). One light picked per
  shading point (uniform); MIS with bounce rays. Normalize (default): intensity I gives I/d^2 at d cm.
  The old built-in sky/sun is gone; test scenes use a gradient-HDRI dome + directional sun.
- Caustics-off rule now covers all lights; the dome is always MIS'd, except through glass after a
  rough bounce, where only light sampling (transparent shadows) counts. Shadow rays report
  "passed glass" so light sampling then takes full weight. Keep the two sides consistent: the
  furnace test catches mistakes here (it did once this session).
- Textures (`core/src/textures.cpp`): PNG/JPG/TGA/BMP/HDR via stb_image, EXR via tinyexr; 8-bit stay
  8-bit with hardware sRGB decode, others become half floats; `<UDIM>` tiles. No mipmaps yet
  (distant textures will shimmer in animation). A connected texture replaces the value.
- MikkTSpace tangents per triangle corner for meshes with UVs and normals. Normal maps (OpenGL,
  flip-Y option, strength) and bump maps (height in cm). Orientation verified by `--scene bumptest`.
- Anisotropic GGX (OpenPBR mapping) with rotation; thin film (Airy, 3 wavelengths, dielectric and
  metal bases via Gulbrandsen complex IOR).
- Test images: `python -I tools/make_test_textures.py` -> `tests/textures/`.
- Furnace: all 0.99-1.00 except anisotropic metal 0.96 (energy table is isotropic).
- Speed (4080, 720p, 512 spp): materials 2.4 s (was 1.5 s before this session: dome importance
  sampling + texture/light code paths), cells 3.9 s, textures 1.9 s, lights 3.2 s.

2026-11-22, session 3 (cont.): **first Maya plugin** (`maya/`). Built into a Maya module in the build
folder: `C:\build\BrianVision\maya\BrianVision.mod` -> `BrianVision\plug-ins\BrianVision.mll` (+ optixir)
and `BrianVision\scripts\*.mel`. `tools\install_maya_module.bat` copies the .mod into the user's
Documents\maya\modules (not run by me; the user installs).
- Nodes (IDs claimed in NODE_IDS.csv 2026-11-22): `bvStandardMaterial` 0x001434E2 (Redshift-style
  attribute names; VP2 shows it as a Lambert of base_color), `bvDomeLight` 0x001434E3 (locator; no
  viewport drawing yet), `bvRenderGlobals` 0x001434E4.
- `bvRender [-camera -width -height -samples -output]`: Render View (progressive, Esc stops) or EXR.
  `bvRenderFrames` (MEL) renders the frame range to <project>/images/<scene>.<frame>.exr for batch/farm.
- Renderer registered as "brianvision" with Common + BrianVision Render Settings tabs; BrianVision menu.
- Translator (`maya/src/SceneTranslator.cpp`): meshes split by shading group, welded by
  (vertex, normal id, uv id), current UV set; materials read by attribute NAME (bv / Redshift /
  standardSurface / lambert-blinn basics); file nodes (UDIM via computedFileTextureNamePattern, colour
  space, place2dTexture repeat/offset, outAlpha/outColorR.. channels); Maya point/spot/area/directional
  lights (intensity x 10000: "what a surface 1 m away receives") + bvDomeLight; camera with film fit and DOF.
- Tested headless with `mayapy tools/maya_smoke_test.py` (loads from the build folder, renders
  renders/maya_smoke.exr, checks not black): passes. NOT tested (needs the GUI): Render View display
  (pixels sent linear x255 with isHdr=true: may look washed out/dark depending on Maya colour
  management), Render Settings tab, menu, Attribute Editor layouts (they parse), VP2 material display.
- Not yet: IPR, Render.exe -r brianvision, smooth-mesh-preview/subdivision, particles/instancers,
  per-object visibility flags, bump2d nodes, non-file texture nodes, dome viewport drawing,
  Redshift light nodes.
- mayapy prints errors from the studio's zootools module (no Qt in headless Maya): unrelated noise. Still open in phase 0: Redshift benchmark scenes and times, a farm
PC's driver version, the Redshift-usage scan.

2026-11-22, session 4: **Maya UI: own Render View, Hypershade, swatches, icons.** Built and tested
headless (`mayapy tools/maya_smoke_test.py`, all OK); **the GUI parts are not yet seen by the user**.
- Plugin shuts the GPU down from Maya's exit callback (not static destructors), render thread first.
- **BrianVision Render View** (`maya/scripts/brianvision/render_view.py`, PySide6, dockable). Maya's
  Render buttons open it when BrianVision is the renderer; Maya's Render View is still in the menu
  ("old"). The C++ side (`RenderSession`) reads the scene on the main thread, renders on a background
  thread; the window polls `bvRenderView -status/-frame` every 100 ms and reads an 8-bit BGRA copy
  straight from memory (address in the JSON reply). Also `-pixel x y`, `-save x.exr`, `-stop`, and
  `-swatch <material> -save x.exr` (test aid). bvRender stops the session first (same GPU renderer).
- Alpha: the albedo buffer's 4th value now carries coverage (camera rays that hit an object); the
  beauty's 4th is the sample count. EXRs from bvRender/bvrender/the window have real alpha.
- Hypershade (`brianvision/hypershade.py`): Maya's `callbacks` hooks (same as Arnold's mtoa): Create
  panel section "BrianVision/Materials|Lights|Textures|Utilities" by classification
  `rendernode/brianvision/...`, Hypershade Create menu, Assign New Material.
- Swatches (`maya/src/SwatchRender.cpp`): own small `bv::Renderer`; ball (5 cm) in front of a checker,
  sky-gradient dome + key light, 256 samples at <=128 px. Classification `swatch/bvSwatch`.
  Row order (bottom-up MImage) and colour (sRGB bytes) not yet seen in the GUI.
- Icons: SVG sources in `maya/icons/`; `mayapy tools/make_icons.py` writes render_ (64), out_ (20/30/40)
  and plain (32) PNGs. Commit both. Module copies `icons/` (on XBMLANGPATH automatically).
- Viewport: material drawn with Maya 2026's `mayaOpenPBRSurface` fragment, attributes mapped (thin film
  and normal/bump not mapped). Falls back to Lambert if missing or `BV_VIEWPORT_LAMBERT=1`. Unseen.
- `bump_input` attribute (Redshift's name) takes bump2d or RedshiftBumpMap (height or tangent normal);
  AE has Height/Normal buttons that build bump2d + file. File `alphaIsLuminance` is respected.
- Headless mayapy on this PC takes ~145 s just to start (studio startup scripts), not our code.

2026-11-22, session 4 (cont.): **Render View: IPR, denoise, region, lock geometry, snapshots, A/B wipe.**
Tested headless (all OK in `maya_smoke_test.py`); the window's new buttons are **not yet seen by the user**.
- IPR (`maya/src/IprTracker.cpp`): Maya dirty-plug callbacks on watched nodes (meshes/lights/camera + their
  transforms, everything upstream of shading groups, bvRenderGlobals/defaultResolution) plus node added/
  removed, connection and time-change callbacks set change bits. The window calls `bvRenderView -update`
  every 100 ms: camera -> `Renderer::setCamera`; materials/textures/lights -> `Renderer::updateShading`
  (materials re-read from the nodes remembered at the last full read, textures cached, dome distribution
  reused when the HDRI file is unchanged); geometry/assignments/frame change -> full re-read. Moving an
  object is a full update for now (could be transforms-only later). `-lockGeometry` ignores geometry.
  Flag names: `-ipr` is the short name (long `-interactive`): Maya won't take a 3-letter long name.
- Denoise: OptiX AOV denoiser (albedo + world normal guides) on a `__raygen__resolve` pass that averages the
  sums. Preview only, every 0.5 s while rendering and once at the end. The user's AE denoiser stays the plan
  for finals.
- Render region: `RenderSettings::regionX0..Y1`, launch covers just the box; the session keeps the rest of
  the last image. Freeze tessellation: disabled button until subdivision exists.
- Snapshots/A|B: in the Python window only (QImages as shown, not float).
- Lights: Maya point/spot/area/directional + bvDomeLight; menu BrianVision > Create Light.
- zootools on this PC: `zootoolspro.mod` repointed from Z: to the local copy (backup `.network-backup`);
  mayapy start went from 145 s to ~6 s.

2026-11-22, session 4 (cont. 2): **Redshift-style nodes and layouts; one-row Render View toolbar.**
- Decision (user): copy Redshift's *Standard* Material only (not the classic RedshiftMaterial).
- Redshift's real attribute names/defaults/enums were dumped from Redshift 2026 in mayapy (load
  `redshift4maya`, listAttr/attributeQuery). bvStandardMaterial now has RS Standard Material's full list
  (`ss_depth` = absorption depth; `refr_depth` is RS's trace-depth override; `opacity_color`; thin film on
  when thickness > 0; no normal_map/bump_map attrs: use `bump_input`). Short names = long names (stable
  in saved scenes). Attributes are built from tables (`maya/src/AttrTable.h`).
- `bvPhysicalLight` (0x001434E5, claimed in NODE_IDS.csv): RS Physical Light attrs (Area/Point/Spot/
  Directional; Rectangle/Disc/Sphere built; cylinder/mesh drawn but rendered as rect). `bvDomeLight`: RS Dome
  Light attrs (`multiplier`, `exposure0`, `tex0`, `background_enable`...), turned by its transform's rotate Y.
  Both in `maya/src/LightNodes.cpp` with a VP2 draw override (wire shapes). "Image" units: intensity 100 =
  1.0 at 1 m (point/spot/normalized area), area un-normalized: surface brightness I/100, directional I/100.
  Not yet compared with Redshift renders. Softness: point/spot radius = softness x 5 cm, directional angle
  = softness x 10 deg. Temperature colour mode built.
- AE: `maya/scripts/bvAEHelpers.mel` greys out not-built settings (`bvNotBuilt`) and type-dependent ones;
  templates follow RS section order. Menu: BrianVision > Create Light (physical types, dome, Maya lights).
- Render View: one toolbar row of SVG icons (`maya/icons/renderview/`), sample count as text, visible
  A|B wipe line.

2026-11-22, session 4 (cont. 3): **Render Settings like Redshift's, AOVs, brute-force caustics, pixel filter.**
- bvRenderGlobals now uses RedshiftOptions attribute names and defaults (dumped from RS 2026 in mayapy):
  progressiveRenderingNumPasses (512), reflection/refraction/combined/transparencyMaxTraceDepth (4/6/6/16),
  GIEnabled + numGIBounces (4), glossyRayMaxOverbright (4 = indirect clamp), unifiedFilterType/Size (Gauss 2.5),
  causticsEnable, denoisingEnabled, aovGlobalEnableMode, exrForceMultilayer/exrBits/exrCompression; own:
  sssMaxSteps, previewUpdateSeconds, aov_<key> per AOV. Old names (samples, gi_bounces...) are gone.
  Tab: `maya/scripts/bvRenderSettings.mel` (inner tabs Sampling/Globals/GI/Caustics/AOV/Optimizations/System;
  not-built settings greyed via rules in bvRSAdd). Not built (greyed): bucket mode, adaptive sampling,
  max subsample intensity, caustic overrides, cut-offs, RR settings, texture sampling, OCIO.
- Combined depth now counts reflection + refraction bounces only (Redshift's meaning); maxTotal is a hard cap.
  Core defaults (bvrender, furnace) unchanged: box filter 1 px, combined 16, transparency 64, no clamp.
- AOVs (`AovId` in launch_params.h, names/EXR layers in `aovList()` renderer.cpp): Diffuse Lighting, GI,
  Specular Lighting, Reflections, Refractions, SSS, Emission, Background (light passes, split by the first
  bounce's lobe; sum = beauty to 1e-5, checked by `bvrender --aov all`), Diffuse Filter, Depth (Z, cm along
  view axis), Normals (N), World Position (P). Two raygen programs (`renderPixel<kAov>`): the AOV code inside
  the path loop cost 10-20% even when off, so renders without AOVs use the version without it. All 12 AOVs
  on: materials scene ~1.6x the time.
- Output (bvRender / bvRenderFrames): tinyexr writer `writeExrLayers` (half + ZIP by default); AOVs as layers
  or one file each in `<folder>/<Layer>/<name>.exr`; Denoising on = denoised beauty + "noisy" layer;
  .albedo/.normal guides still written (float). Render View: AOV dropdown (`bvRenderView -aov key`, status
  lists them). Maya's MImage reads the half/ZIP files.
- Caustics on (RenderSettings::caustics): no filter-glossy / caustics-off rules, MIS everywhere; solid glass
  blocks shadow rays (light arrives by refraction), thin-walled glass still passes them. Furnace 0.99-1.00 both
  ways. Small sun -> sparkly caustics (brute force, like RS); photon caustics not planned yet.
- Speed: measured A/B old vs new GPU program on the 4080 while other apps used ~25% of the GPU (Substance,
  Michaelangelo...), so absolute times are inflated: materials 2.74-2.94 s old vs 2.75-2.80 s new, cells
  4.42-4.46 vs 4.50-4.79 (within noise). Redo on a quiet GPU and on a 2080.

2026-11-22, session 4 (cont. 4): **Cryptomatte** (spec 1.2: MurmurHash3_32, uint32_to_float32, manifest).
- Types Object (transform partialPathName), Material (shader node name), Asset (top-level group under the
  world). `Instance::name/asset` from the translator; empty -> "object<i>". IDs per instance/material
  uploaded as floats; GPU counts first-surface hits per pixel in 8 (id, count) cells per type
  (`addCrypto`, AOV raygen only); CPU ranks, keeps 6 (layers <Type>00-02, 32-bit) + RGB preview layer
  <Type>, header cryptomatte/<7 hex>/name|hash|conversion|manifest (tinyexr custom attributes).
- Maya: `aov_crypto_object/material/asset` on bvRenderGlobals (show in the AOV lists); multilayer -> in
  the beauty file, else `<folder>/CryptoObject/<name>.exr`. Render View: preview in the AOV dropdown,
  `bvRenderView -matteNames x y` -> names + coverage under the cursor (window's pixel readout).
- `tools/crypto_check.py file.exr`: independent decoder (own EXR ZIP reader + MurmurHash3, checked against
  published values) verifies metadata, manifest hashes, IDs and coverage. Passes for bvrender and Maya files.
- EXR writes go to `<file>.writing` then rename (retried 2 s): a second write of a file Dropbox was still
  syncing failed before.
- Memory: 8 cells x 8 bytes per pixel per type (1080p: ~133 MB per type).
- Speed: no AOVs unchanged. Any AOV switches to the AOV program, which costs +40% even for one cheap AOV
  (depth), crypto x3 ~1.8x, 8 light AOVs ~1.9x (4080, noisy GPU). To profile on a quiet GPU: likely
  per-sample global read-modify-writes in the path loop; accumulate per launch in registers instead.


2026-11-22/23, session 5 (overnight, user asleep): **AO + Motion Vectors AOVs, shader nodes.** Checked by scripts
and renders only; **nothing seen by the user in the GUI**.
- AOVs `ao` (Redshift AO AOV settings on bvRenderGlobals: aoBright/aoDark/aoSpread/aoFallOff/aoMaxDistance) and
  `motion_vectors` (motionOutputRawVectors, motionMaxMotionInPixels; encoded 0.5 = still like RS, or raw pixels,
  x right / y up, over one frame = t-0.5..t+0.5). Maya: transforms and camera via worldMatrix at t+-0.5
  (MDGContextGuard); deforming meshes (inMesh connected) by evaluating outMesh at t+-0.5 (same point count).
  Verified: bvrender motion scene against hand projections (scratch motion_check), Maya smoke (6.22 px).
- Shader nodes: `Scene::shaderNodes` (bv::ShaderNode: op, 6 inputs, 16 floats, 4 ints, table, file, attribute);
  `TextureRef::node/component` points a material input at one. CPU compiles per input (memo per node/uv context,
  OpSetUv for tri-planar, 16 registers). GPU: `__direct_callable__graph` (needs nvcc `-rdc=true`; a __noinline__
  function gave OPTIX_ERROR_INTERNAL_COMPILER_ERROR; inlining everywhere = 2 min module compile).
- Speed rules learned (all measured A/B on the 4080 with -DBV_NO_GRAPHS builds): any call site (direct/continuation
  callable or extra optixTrace) in the raygen path loop costs ~4% on every render; writing extra Hit fields in the
  closest hit ~10%; copying a big Hit ~3x. So: graphs run in separate closest-hit programs
  (`__closesthit__*Graphs`, chosen per geometry by material), results go to `HitShading` (raygen local, never
  copied), object-space Hit fields only when asked (payload kObjectData), stack sized for graph programs only when
  the scene has graphs (depth 2 only with AO/curvature). Result: scenes without nodes render as before (+-1%).
- AO node: graph runs twice (ray clear / blocked) then ONE visibility ray (no closest hit, random length for the
  fall-off -> exact on average) decides. A floor covered by an AO node still ~2x that scene's time (nested trace).
- Maya nodes (IDs 0x001434E6-F0 in NODE_IDS.csv), RS attribute names: bvAmbientOcclusion, bvFresnel, bvNoise,
  bvColorCorrection, bvColorLayer, bvUserDataColor/Scalar, bvVertexColor, bvJitter, bvCurvature, bvTriPlanar
  (`maya/src/ShaderNodes.cpp`, AE templates generated, not-built attrs greyed). The translator reads the same
  Redshift nodes by name, plus Maya file (graph form when gain/offset/rotation/invert), checker, ramp (uv or driven
  u/v), remapValue/Color/Hsv, blendColors, layeredTexture, multiplyDivide, plusMinusAverage (4 inputs),
  reverse, clamp, setRange, condition, luminance, gammaCorrect, contrast, rgbToHsv/hsvToRgb, mult/addDoubleLinear,
  samplerInfo, bump2d with any graph; Maya noise/fractal and RS Maxon Noise approximated (warning).
  User data: colour sets named by the nodes, or a numeric/colour attribute of that name on the shape/transform.
- Guesses to check against Redshift renders: RS Noise frequency (scale / global per cm, gain = 1/noise_gain),
  Color Correction contrast (0.5 neutral) and hue (degrees), Jitter variation meaning, Tri-Planar scale (repeat
  size in cm), Curvature probe method. (Maya checker = 2x2 squares per tile, colour1 at 0,0: checked with
  colorAtPoint, matches.)
- IPR: a material gaining/losing graphs switches hit programs without a full update; new attribute names = full.
- Hypershade: our textures are created with -asUtility (no place2dTexture).
- OptiX cache DB at %LOCALAPPDATA%/NVIDIA/OptixCache gave "disk I/O error" while Maya was open; tests used
  OPTIX_CACHE_PATH=<scratch>. First load after a GPU-program change compiles ~10 s.

2026-11-23, session 6: **user's Maya scripts, light features, node batch 2, icons.** Checked by the headless Maya test
(90 checks) only; GUI not seen by the user.
- User's own scripts (their Maya scripts git repo `E:\...\scripts\Maya\Maya\scripts\MenuItems`, not committed):
  `brianUtilities.mel` BPM_openRenderview -> `bvOpenRenderView` when the renderer is brianvision (status-line button);
  `BM_LightSetups.mel` creates bvPhysicalLight / bvDomeLight instead of Redshift's when brianvision is current.
- Lights: image on rect/disk lights (file into `color`, e.g. the rigs' softbox EXR); Redshift's diffuse /
  reflection (x glossy) / transmission ray contribution scales (light sampling and bounce hits, via prevLobe);
  `shadow` off = no shadow rays.
- Nodes 0x001434F1-FB: bvNormalMap, bvBumpBlender, bvAttributeLookup, bvCameraMap, bvRaySwitch, bvIORToMetalTints,
  bvMatCap, bvState, and materials bvIncandescent, bvSprite, bvMaterialBlender (+ the same Redshift nodes by name).
  Material blender: the graph closest hit picks base/layer per hit from the masks (exact on average); GpuMaterial
  copies the base (shadows), masks in the first texture slots. IPR: a blender forces a full re-read.
  Bump inputs are now collected recursively (bump2d / Bump Map / Normal Map / Bump Blender): one normal map, any
  number of height maps summed as a graph. Ray switch: payload bits 4-5 carry the previous lobe.
- Icons: `tools/make_node_icons.py` writes one SVG per node (teal badge + white symbol; add a GLYPHS entry), then
  `mayapy tools/make_icons.py` makes the PNGs. bvRandomizedColorSwitch / bvRoundCorners icons exist for later.
- AttrTable: AttrKind::Float2 (children <name>0/<name>1, Redshift's repeats).
- Not done from the user's Redshift list: Displacement (+Blender), RoundCorners, Distance, Brick, Tiles, Flakes,
  Contour, CarPaint, Architectural, Hair/PrincipledHair/HairPosition/HairRandomColor/Shave, Toon, Skin,
  SubSurfaceScatter, OpenPBRMaterial, RedshiftMaterial (classic), MatteShadowCatcher, ShaderSwitch,
  RandomizedColor/MaterialSwitch, StoreColor/Scalar/IntegerToAOV, OSL, Distorter, UVProjection, Visibility.

2026-11-23, session 6 (cont.): **per-object settings, smooth mesh / subdivision, displacement, UV pass.** Headless
Maya test: 97 checks pass; GUI not seen by the user.
- Per-object settings, lowest first: Maya (primaryVisibility, castsShadows, receiveShadows, visibleInReflections/
  Refractions, holdOut, smooth mesh preview: displaySmoothMesh + useSmoothPreviewForRender ? smoothLevel :
  renderSmoothLevel) -> Arnold (aiSubdivType/Iterations when > 0, aiDispHeight, aiVisibleIn*, aiMatte) -> Redshift
  (rsEnableSubdivision.. when on, rsEnableDisplacement/rsDisplacementScale always, rsEnableVisibilityOverrides
  gate, rsMatte*) -> bv<Name> attributes on shape/transform (`bvAddObjectAttributes`, maya/scripts/
  bvObjectSettings.mel) -> bvObjectSettings sets (0x001434FC, MPxObjectSet, `maya/src/ObjectSettingsNode.cpp`;
  per-section override switches; membership on the object or any group above; nearest wins).
- Visibility = OptiX instance visibility masks (VisCamera/Shadow/Reflection/Refraction/GI/AO/Probe, ray mask by
  what the ray is). "Caster" attributes = visible to that kind of ray; receiver ones ("reflectionVisible" etc.)
  not built. Shadow receiving and matte: per-instance flags (instanceFlags/instanceMatteAlpha, uploaded only when
  used). Matte = black or dome behind it, camera alpha = matteAlpha; secondary rays optional.
- Subdivision: Maya's MFnMesh::generateSmoothMesh (OpenSubdiv, = the 3 key). Each base face -> 4^L (quad) or
  n*4^(L-1) faces, in order (checked), so per-face shading groups carry over. Screen-space adaptive = one uniform
  level per object from its average edge size on screen (minTessellationLength px); capped at 4M faces. Keep the
  smoothed MObject alive while MFnMesh uses it (a scoped one crashed Maya).
- Displacement: SG.displacementShader = Maya displacementShader / RedshiftDisplacement / bvDisplacement
  (0x001434FD, RS attrs) -> Material::displacement (+scale, old/new range); Mesh::displace / displacementScale from
  the object settings. GPU: `__raygen__displace` (one thread per vertex, same texture/graph evaluator), then CPU
  smooth normals grouped by original position+normal. Height only; no auto-bump, no vector displacement.
- UV AOV (`uv`, layer UV). Menu: BrianVision > Object Settings.

2026-11-23, session 7: **first artist test scene** (Z:\_PersonalFiles\Matt Peroutka\MayaTests\Maya\scenes\Shots\
Lighting\TestForFarmerJoe.mb, Redshift reference images\TestImage.exr; renders through cameraShape1, not persp;
render-setup layer rs_Beauty). Never save over it. Test scripts used: scratchpad render_test_scene.py / modes_test.py.
- Read now: classic RedshiftMaterial (all four Fresnel modes, refraction with absorption, first SSS layer, coat,
  sheen), Redshift Physical / Dome lights (same attrs as ours; IPR watches them), SG.rsDisplacementShader (Redshift
  keeps displacement there, not displacementShader). Maxon Noise frequency ~4 / coord_scale_global per cm (fit by eye).
- Refraction roughness separate from reflection (Material::transmissionRoughness, RS refr_roughness): glass picks
  reflection/refraction first by surface Fresnel (refrSplit); TIR samples in that mode are dropped (small bias).
- kCausticAlpha 0.01 -> 0.1: roughness-0.1 refraction counted as "rough" and filter-glossy frosted everything behind
  it. Furnace: all 0.99-1.00 except anisotropic metal now 1.04 (isotropic energy table; it was 0.96).
- Subdivided meshes use per-vertex smooth normals (getVertexNormals).
- Bucket rendering + adaptive sampling (RenderSettings bucket/adaptive/minSamples/adaptiveThreshold/bucketSize):
  per-pixel sum of luminance^2, skip when screen-space error (stdErr * 0.4545 * mean^-0.5455) < threshold;
  buckets launched a row group at a time (~256x256 px per launch). Maya: finalRenderingMode (default Bucket) for
  bvRender, interactiveRenderingMode for the Render View, IPR always progressive; unifiedMin/MaxSamples default
  16/1024 (our samples are whole paths). applyRenderMode() in SceneTranslator.
- IPR: shading-group dirt from materials = shading update; from (rs)displacementShader = full; full updates say
  which plug caused them (Maya script editor).
- Measured (4080, 1920x1080): BrianVision bucket 16-1024/0.01: 7.4 s render (+ ~4 s scene build: subdivision +
  displacement to 1.2M triangles); progressive 1024: 9.8 s. Redshift 2026 in mayapy rendered it in 2 min 19 s but
  on the CPU only (Embree, 2 CPU devices) - not a fair GPU comparison; check the team's Redshift device settings.

2026-11-23, session 8: **colour management, light units vs Redshift, Render View drops, bucket order/outlines.**
Headless Maya test 102 checks pass; furnace unchanged. GUI parts not seen by the user.
- Colour management follows Maya's prefs (as Redshift): rendering space ACEScg -> `Scene::renderInAcescg`; Rec.709
  colour textures/HDRIs converted on fetch (GpuTexture.toRendering; Raw/ACEScg files not), Kelvin colours converted.
  Render View view transforms: ACES 1.0 SDR (Hill fit of RRT+ODT, close to not exactly OCIO), Un-tone-mapped, Raw,
  sRGB. The artist scene uses ACEScg + ACES SDR.
- Light units calibrated against Redshift 2026 renders (within 0-3.5%): point / normalized area E = I/d^2 (d in cm),
  un-normalized area radiance = I, directional E = I, dome radiance = colour x multiplier x 2^exposure.
- Past a trace-depth limit the ray is still traced for lights only (`lightsOnly`), so MIS isn't lost (GI-off dome
  was 5.7x too dark). Glass with separate refraction roughness picks reflect/refract on entry only. Auto-bump.
- Render View: drop image files (EXR via `bvRenderView -loadImage`, tinyexr `bv::readExrRgba`, same view
  transform/exposure as the render; PNG/JPG/TIF via Qt) -> snapshot strip, set as B, A|B on. Bucket toolbar button
  = bvRenderGlobals.interactiveRenderingMode (IPR stays progressive). Active buckets outlined with corner marks
  (status JSON "buckets", from `Renderer::activeBuckets()` in the progress callback).
- Buckets: `bucketOrder` (RS enum Horizontal/Spiral/Hilbert, default Spiral from the centre). Buckets stream through
  a pool of slots (384^2/size^2 at once, 3D launch: z = slot, `LaunchParams::buckets`, per-slot sample offset and
  adaptive counter); a finished bucket makes room for the next. Bucket renders are bit-identical to progressive
  (checked all orders/sizes). Speed A/B of the raygen change not measured: GPU was 100% busy with other apps.
- Artist scene vs Redshift after these: sphere lit 0.97, shadow side 0.9, background 0.88, floor left ~1.65 (too
  bright, likely metalness-mode grazing tint), glass ~0.4 and speckled. To look at next.

2026-11-23, session 8 (cont.): **Render button = final render, project snapshots, Redshift look fixes.** Headless Maya
test 102 OK; snapshot save/load tested with stand-in Maya calls (scratchpad snap_test.py); GUI not seen by the user.
- Render View Render button uses Final Rendering mode (Bucket by default, like batch/farm); IPR always progressive.
  The Bucket toolbar button sets finalRenderingMode; interactiveRenderingMode is now unused (greyed).
- Snapshots: right-click Save to Project -> <project>/<images>/BrianVision_snapshots/<scene>/snapshot_*.png +
  snapshots.json (names relative). Loaded when the window opens or the scene/project changes (checked ~1 s); missing
  files dropped from the list. "Remove from Project" deletes the file.
- Classic RedshiftMaterial: refl_brdf/coat_brdf 0 = Beckmann (its default!), skip_inside_refl (default on: inside
  glass only refraction, plus reflection at total internal reflection). GpuMaterial::lobeFlags (LobeFlag). Beckmann in
  microfacet.h (mf* functions pick GGX or Beckmann); Beckmann metal skips the GGX energy top-up (furnace 0.998).
- Adaptive sampling: a pixel stops only when it and its 8 neighbours are under the threshold (a pixel whose first
  samples all found nothing stopped black: speckles behind glass).
- Glass fireflies with caustics off: light sampling where light would refract INTO solid glass (or reflect inside it)
  aimed a straight shadow ray through the object; now skipped (GlassSkipEntering). Furnace: GGX rough glass 0.985
  (the old 1.001 included that double count), all else unchanged.
- Subdivision: at least 2 levels when on; screen edge estimate doubled (cage faces vary). Script Editor lists each
  object's level. Artist scene now 1.8M triangles (was 1.2M), scene build ~9 s.
- Maxon Noise type 13 (default) frequency 7/global (8 too fine, 4.7 and 6 too big by the user's eye).
- Found by rendering Redshift (CPU, scratchpad rs_variants.py, BV_ONLY=1 for ours only): Redshift turns the artist's
  tiny-bevel cube (polyBevel 0.028 cm, all edges hard) into a rounded pillow; Maya's smoothing (ours, = the 3-key
  preview) keeps it nearly square. Same geometry (subdivision off in both): our glass matches except where light
  leaves after total internal reflection toward the HDRI's dark band (ours 0.08, Redshift 0.17; ours matches the
  HDRI). Open: Redshift's subdivision of hard-edged cages, floor left 1.6x too bright, background 0.88, noise shape.
- Dome orientation measured against Redshift (scratchpad dome_cal.py: HDRI of 8 coloured slices, cameras along +-X/+-Z,
  dome rotateY 0 and 90): Redshift's lat-long is a quarter turn round from ours, same direction. Redshift / bv dome
  lights now add 90 deg. Artist scene after this: background 1.00, floor 0.88-0.98, sphere 0.96-1.02 of Redshift.
- Why Redshift's ice cube is a pillow: its adaptive tessellation (4 px edges) under-tessellates the cube's hair-thin
  bevel strips (polyBevel fraction 0.01), cutting the edges round. With rsScreenSpaceAdaptive off + 6 subdivs, or
  min edge 0.25 px, Redshift's cube goes nearly square like ours (= Maya's 3-key preview). Not copied (yet).- Smooth mesh preview (3 key) level is applied first; render-settings subdivision (Redshift/Arnold/bv) adds on top:
  adaptive = max(preview, screen need), fixed = preview + levels. Off = render settings only.
- Ice cube top, still open: Redshift's top shows ~0.25-0.39 (floor tint x ~0.85) through REFRACTION (Redshift AOVs);
  ours ~0.05. Ruled out by Redshift test renders: key light, cube shape (same flat cage in both), floor displacement,
  sphere, the cube touching the floor, refraction roughness, Skip Inside Reflections, Redshift's caustics setting.
  Clean rebuild (scratchpad slab_test.py: band-coded HDRI, glass cube over mirror, also with the artist's HDRI and
  materials): Redshift and ours agree (dark top). So something else in the artist scene. Next: copy the artist's
  RedshiftOptions (legacy switches, shadingNormalAdaptionTechnique 0, secondaryGIEngine 4, sample overrides) into the
  clean test one at a time, or strip the artist scene down until Redshift's top goes dark.
- Measured: Redshift's glass loses almost no light to surface reflection (4% through 4 surfaces + mirror vs our
  physically correct ~17%): ours ~14% darker in the clean cube test. Not copied yet.
- Redshift Metalness mode: refl_weight 0 does not remove the metal reflection (ours: black). Not copied yet.
2026-11-23, session 8 (cont. 3): **OIDN denoiser, OptiX guide fix, Redshift-match switches.** Headless Maya test 103 OK.
- Denoise engines: RenderSettings::denoiseEngine Optix / Oidn. OIDN 2.5.1 (Apache 2.0) from the AE project's ThirdParty
  folder (CMake BV_OIDN_DIR); its DLLs are copied to an `oidn` folder next to bvrender.exe and BrianVision.mll and
  loaded at run time (core/src/oidn_denoise.cpp, adapted from the user's RenderDenoise.cpp); GPU (CUDA) first, CPU
  fallback; if missing, OptiX is used and denoiserUsed() says why. bvRenderGlobals.denoiseEngine now Redshift's
  numbers (3 OptiX, 4 OIDN, default 4 like Redshift; old 0 = OptiX) + denoiseOIDNQuality (default High).
  Render View status shows which ran.
- OptiX guide normals were world space; the (non-temporal) denoiser reads only x, y in camera space. Now camera space
  (resolve pass). Measured (960x540, 16 spp vs 4096 spp reference, error through a 2.2 curve): materials raw 0.064 rms,
  OptiX 0.029, OIDN 0.030; cells raw 0.055, OptiX 0.030, OIDN 0.032. OptiX 0.02 s, OIDN GPU 0.1-0.25 s. Artist scene at
  64 spp: both smear the fine bump on sphere and floor (OptiX more).
- Redshift match (LobeRsTransmission / LobeRsMetalness; Material::rsTransmission / rsMetalness): refraction not reduced
  by the surface's Fresnel; metal not dimmed by reflection weight. On for RedshiftMaterial / Redshift* types; checkboxes
  rs_match_refraction / rs_match_metalness on bvStandardMaterial (off). Clean cube-over-mirror test: 0.80 -> 0.94 of
  Redshift. Artist cube glass 0.37 -> 0.40 (the top-brightness question is separate, still open).
- AE Denoiser image filters in BrianVision (core/src/image_denoise.*; the user's code copied to core/src/briansfx with a
  header note; AiRuntime.cpp changed only to never destroy its ONNX objects: Maya exited with code 9 otherwise).
  Engines 10 AI SCUNet Real, 11 SCUNet Real GAN, 12 NAFNet SIDD, 13 Non-Local Means (+ denoiseNlmLuma/Chroma/Radius).
  Display values like the AE effect: scale so 99.5% of pixels fit 0..1, sRGB, denoise, back (brightest left alone).
  ONNX Runtime: After Effects' own (newest AE 2024+, DirectML GPU; BV_ONNXRUNTIME overrides). Maya's onnxruntime 1.16
  is too old (needs 1.17 API) and CPU only. Farm PCs without AE: no AI denoise (falls back to OptiX). Models copied from
  AfterEffects/DEV/ThirdParty/denoise_models to <program>/models. Tested inside Maya (smoke test 105 OK).
  960x540 16 spp vs 4096 reference (rms, 2.2 curve): materials OptiX .029 OIDN .030 SCUNet .028 (sparkle dots left)
  GAN .033 NAFNet .034 NLM .043; cells OptiX .030 OIDN .032 SCUNet .038 GAN .041 NAFNet .038 NLM .047.
  Time per frame: SCUNet 5-6 s, NAFNet 1.5 s, NLM 0.7 s (CPU), OIDN 0.1-0.25 s, OptiX 0.02 s.
- Redshift's pillow ice cube (smoothing): Redshift tests show it needs hard edges AND its default rsSubdivisionRule 0
  (Catmull-Clark + Loop): soft edges -> square, rule 1 (CC only) -> square, camera closer -> still pillow. Cutting the
  mesh at hard edges (our test) keeps faces flat: not that. Correct smoothing of 1%-wide support strips always stays
  square, so Redshift effectively ignores them. Rule not found yet; no Redshift smoothing mode built.
2026-11-23/24, session 8 (cont. 4, user away): **camera extras, Post FX, real motion blur.** Maya test 111 OK; Post FX
panel tested with stand-in Maya calls (scratchpad panel_test.py); GUI not seen by the user.
- Camera (Camera::bladeCount/bladeAngle/exposure/vignetting, GpuCamera too): polygonal bokeh, photographic exposure
  (exposureFromCamera: 1 at ISO 100, 1/100 s, f/8), physical vignetting (cos^4, amount). All scale the camera ray's
  starting throughput (passes stay consistent). bvRenderGlobals (Redshift names): tonemapEnable, tonemapFilmSpeed,
  tonemapShutterRatio, tonemapFstop, tonemapVignetting, dofBladeCount, dofBladeAngle. Tested: vignette corner 0.57.
- Post FX (core bv/postfx.h + src/postfx.cpp, CPU threads): light passes recombined as comp layers (blend Add/Screen/
  Multiply/Soft Light/Overlay/Normal, amount past 1, blur, depth blur = fake glossy blur, chroma, tint; non-light
  passes diffuse_filter/ao blend onto the image), exposure, fake DOF (Depth pass), fake motion blur (Motion Vectors),
  Holy Diffusion (user's AE effect: gaussian octaves per falloff; Camera Accurate / Creative Bloom), Glow, chroma
  shift, vignette. Text settings on bvRenderGlobals.postFx (format in postfx.h). 960x540: 0.15 s.
  Post FX on -> every light pass (+ depth / motion vectors for the fakes) rendered (o.postMask); costs render time.
  Render View: RenderSession keeps the passes (fetchPasses, twice a second while rendering) and applies Post FX in
  display() to the shown (raw or denoised) beauty, cached by version; -postFx text, -denoiseEngine n; status "post",
  "postMissing". Panel: maya/scripts/brianvision/post_fx_panel.py (fx toolbar button, side panel in a splitter):
  passes table, effect groups, denoiser picker. Batch (bvRender): postFxInFile -> beauty with Post FX + layer
  "nopost"; Post FX's own passes are written only if ticked as AOVs.
- Real motion blur: Scene::motionBlur/deformationBlur/motionKeySpan; the OptiX pipeline is rebuilt with
  usesMotionBlur + ALLOW_ANY graph (depth 3) only when a scene needs it (destroyPipeline/createPipeline). Moving
  instances -> OptixMatrixMotionTransform (2 keys); deforming meshes / particles -> 2-key GAS (still ones 1 key);
  closest hits move the points/centres to the ray time; camera lerped in raygen; every trace takes the ray time
  (graph traces optixGetRayTime()). Keys = shutter open/close: bvRenderGlobals motionBlurEnable,
  motionBlurDeformationEnable, motionBlurFrameDuration, motionBlurShutterStart/End (Redshift's; 0.25/0.75 of 1 frame);
  camera rsCameraMotionBlur off = still camera. Motion Vectors AOV divides by motionKeySpan (per frame). IPR camera
  moves drop camera blur until a full update. Off: no random number drawn, renders as before; measured no cost.
- Speed: the Beckmann/GGX switch cost ~5.5% everywhere; now two more raygen programs (__raygen__renderBeck /
  renderAovBeck) used only when a material has Beckmann (anyBeckmann). Materials scene 256 spp: 1.85 s (this morning's
  build 1.80 s; GPU ~21% busy with other apps, not separated further). Not measured on a 2080.
2026-11-24, session 8 (cont. 5): **Post FX on the GPU, grading, bokeh lens blur, panel rebuild, colour picker.**
Maya test 111 OK; panel + colour picker tested with stand-in Maya calls (scratchpad panel_test2.py, 12 OK).
- Post FX now runs on the GPU (core/src/postfx_gpu.cu, plain CUDA compiled by nvcc to an .obj in a custom command:
  the VS CUDA integration failed here, CudaToolkitDir/CUDA_PATH_V13_0 unset). Renderer::postFx reads the passes'
  running sums where they are (own stream, bufferMutex vs render()'s buffer setup). Blurs via a mip pyramid (cost
  independent of size); bokeh lens blur gathers discs/polygons by depth (blades, rotation, highlight boost); grading
  (white balance, contrast, saturation, highlights/shadows, levels, curve LUT on display values). CPU applyPostFx and
  RenderSession's pass copies removed. Measured (artist scene 1080p, 4080): slider change -> new image 31 ms; render
  with every light pass 1.28 s vs 0.88 s without Post FX. "render all 0": only adjusted passes rendered (passAdjusted).
- Focus: slider (log), Pick in image (-aovPixel depth x y, Renderer::aovPixel), focus object (translator per frame:
  distance along the view; panel live via the window's camera).
- Panel (post_fx_panel.py): SliderField everywhere (box goes past the slider), pass rows (on, S = solo -> shows that
  AOV, blend, amount; arrow: blur, depth blur, chroma, tint), Grade + Levels + CurveEditor, lens/bokeh controls.
  color_picker.py: SV square, hue bar, RGB/HSV/hex, swatches (optionVar bvColorSwatches), screen eyedropper;
  edits display colours, returns linear.
- User's status-line button (scripts repo: MenuItems/brianUtilities.mel BPM_updateRenderViewIcon /
  BPM_armRenderViewIcon; DefaultModified/2026/statusLine.mel arms it): icon/tooltip follow the current renderer.
  BPM_openRenderview already opened ours for brianvision.
- Post FX guides (cont. 6): the normal buffer's 4th value is now the first hit's depth along the view (was a duplicate
  sample count; every reader divides by beauty.w): normals + depth come free with every render (speed unchanged within
  noise). New AOVs (AOV raygen only): object_id (instance + 1), refl_distance / refr_depth (x = summed distance of the
  first reflection ray / first refraction ray's chord inside, y = samples that had one; ratio). Per pass: edgeAware
  (a-trous 5x5 rounds weighted by object ID, normal^16, depth jumps: keeps bump and object edges), distanceBlur (blur
  x ray distance / its median), dispersion (refractions: R/B shifted along the screen-space normal x refraction depth,
  only within the same object). Lens blur reads the free depth; bokeh: per-pixel spun spiral, prefiltered samples, up
  to 256 (no dotted rings). Translator drops Post FX light passes the scene can't have (SSS, refractions, emission,
  background) unless ticked as AOVs. Measured: each effect ~9 ms at 960x540.


2026-11-24, session 8 (cont. 7): **user feedback round.** Maya test 115 OK, panel test 12 OK; GUI not seen by the user.
- Object ID now always rendered: the first sample of each pixel writes instance + 1 into `LaunchParams::objectIds`
  (always allocated, cleared per full-frame render); Post FX edge-aware uses it, no object_id pass needed. Speed not
  measured (one write per pixel per render).
- Edge-aware pass blur: user finds it not as hoped (jagged edges where IDs average; wants bump kept, colour blurred
  invisibly). Back burner.
- Denoiser switch in the Post FX panel re-denoises the shown image at once (also while rendering) and turns Denoise on;
  OIDN quality and NLM luma/chroma/radius sliders there, saved on bvRenderGlobals, applied live (-denoiseEngine re-reads them).
- Randomize Pattern (unifiedRandomizePattern, default on) now works: RenderSettings::seed from the frame; off = same
  noise every frame.
- Camera's own exposure/lens: `bvAddCameraAttributes` (maya/scripts/bvCameraSettings.mel, menu BrianVision > Camera
  Settings) adds bvExposureEnable/bvFilmSpeed/bvShutterRatio/bvExposureFstop/bvExposureUseLensFstop/bvVignetting/
  bvBladeCount/bvBladeAngle to the camera shape (copied from Render Settings); present = wins over Render Settings.
- Post FX panel order: Denoiser, Exposure, Grade, effects..., Passes at the bottom. Render Settings labels/tab names
  shortened to fit (GI, Optimize, "GPU Memory %").

2026-11-23/24, session 9 (overnight, user asleep): **second artist scene, farm, converter, mip maps, own ONNX Runtime.**
GUI not seen by the user. Scene: Z:\Boston Scientific\BSC278 - FARAWATCH Patient Ed\Project Files\Maya\scenes\
BriansRenderTest.mb (never save over it; set the project first so its reference loads; saved at frame 4000, layer
rs_Beauty, camera Render:camera0Shape1). Redshift reference: ...\Maya\images\TestImage.exr (4:09 on the GPU). Test
scripts in the scratchpad bsc/ folder (render_bsc.py, bsc_variants.py = Redshift CPU + BV per variant, sheet.py).
- Render layers: only what the current render layer holds renders (MFnRenderLayer::inCurrentRenderLayer), meshes and lights.
- Redshift dome: Back Plate on = camera sees black (back plate images not shown yet); a dome without an image shows the
  camera colour x multiplier without the exposure (Light::cameraScale). With an HDRI BV and Redshift agree exactly.
- Classic RedshiftMaterial: coat_color = coat reflection tint (Material::coatTint), coat_transmittance tints below;
  SSS keeps the diffuse colour as overall colour, ms_color0 x ms_radius0 = per-channel spread; Colour + Edge Tint and
  IOR (n, k) metals: Gulbrandsen r/g -> n,k -> exact conductor Fresnel -> our F0 + F82 tint (was: edge tint passed as
  is, far too dark at grazing). Measured on the scene: with SSS/coat/refl off BV = Redshift within a few %.
- Texture mip maps (all textures, BV_NO_MIPMAPS=1 turns off): built on the CPU in linear, cudaMipmappedArray, tex2DLod.
  Ray cones in the path loop (coneWidth/coneSpread; HitShading carries them to the closest-hit graphs); LOD =
  log2(cone width / sqrt|dpdu x dpdv| x texture size x repeat); bump steps widen with the footprint. Converged image
  unchanged (rms 0.003 vs no mips), speed unchanged (textures scene 2048 spp 11.0 vs 11.1 s).
- AI denoisers without After Effects: Microsoft ONNX Runtime 1.20.1 DirectML + DirectML 1.15.4 (NuGet, fetched by
  tools/get_onnxruntime.py into third_party/onnxruntime-directml, DLLs git-ignored), copied to an "onnxruntime" folder
  next to bvrender.exe / BrianVision.mll; searched first, AE second. Checked: NAFNet / SCUNet run on the GPU with it.
- Farm: bvRenderFrames rewritten (renderable layers x cameras x frames, names from renderSettings -genericFrameImageName,
  skipExistingFrames, prints "Rendering frame", "NN% done" (bvRender in batch), "Saved file '...'", "Frame done - total
  time for frame N (BrianVision): Xs"); bvSelectGpu / BV_GPU picks the GPU; maya/rendererDesc/brianvisionRenderer.xml +
  .mod line MAYA_RENDER_DESC_PATH for Render.exe -r brianvision. FarmerJoe (../../Renderfarm/FarmManager)
  plugins/maya.py: renderer "brianvision" (no seat, loads the plugin, bvSelectGpu, bvRenderFrames, fatal on CUDA/OptiX
  errors), README section. Its test suite has 6 failures that were there before this change (EmptyFrames, sidebar).
  tools/publish_module.py copies the built module to a shared folder for render PCs (not run).
- Converter (maya/scripts/brianvision/convert.py, menu BrianVision > Convert Scene from Redshift): render settings
  (same names) + RS AOVs, materials/nodes with a bv twin, classic Material -> bvStandardMaterial (new attrs
  rs_coat_reflection_tint, rs_beckmann), Physical/Dome lights -> bv lights under the same transform. Originals kept
  in set bvConvertedFromRedshift (lights hidden); revert().
- Render Settings tab rebuilt like Redshift's: inner tabs pinned to the form layout (scroll layout per tab), so it
  follows the window width; Motion Blur and Camera moved to Globals.
- Later the same night: **SSS bug fixed**: the subsurface lobe was weighted by the SSS colour AND the random walk made the
  colour from its albedo, so coloured SSS came out ~colour^2 (too dark and saturated) in every scene with coloured SSS.
  Now the lobe is untinted (albedo guide still tinted); a big sphere's SSS = plain diffuse of the same colour (dome and
  area light checked). Walks now pass through other objects inside (only their own object is an exit, like Redshift's
  Only Self). Classic RedshiftMaterial SSS is drawn as diffuse (warning): every Redshift variant (point-based,
  ray-traced, 10x radius) rendered within a few % of SSS-off on the scene's thin tubes, ours (physical) lost red out
  the back. Classic metal modes: base weight forced to 1 (Redshift's diffuse weight doesn't dim its metals: the
  bands were half as bright). Maya `grid` texture (OpGrid, lines filtered over the ray footprint).
- Result vs the user's Redshift image (1920x1080, ours 512 spp): flower 0.96-1.06, black cap 0.94, background black,
  silver bands 0.76. Ours: render 15 s on the 4080, scene build 60 s (14.8M triangles: an Electrodes mesh subdivides
  5 levels to 3M; screen-space estimate needs work) vs Redshift 4:09. Converted scene (convert.py) renders within 1% of
  the unconverted one (converter now copies text attributes, e.g. the dome's HDRI path).
- Render.exe -r brianvision -gpu 0 -rd -im checked (frames + log lines). Headless Maya test 117 OK, panel test 12 OK,
  furnace unchanged.

2026-11-24, session 10: **scene build 59 s -> 2.7 s, area-light reflections fixed, back plates.** Headless Maya test 118 OK,
furnace unchanged, light AOVs still sum to the beauty. GUI not seen by the user. Test scripts: scratchpad lighttex/ (Redshift vs
BV: textured rect light, mirror floor, overbright), backplate/bp.py, bsc/render_bsc.py (BV_TWICE=1 renders a second frame).
- Adaptive subdivision measures every cage edge on screen (its own depth; out of frame counts 1/4 as Redshift's frustum
  factor) and uses the 90th percentile (`cageEdgePixels`). BSC: 14.8M -> 3.2M triangles, image unchanged (rms 0.002).
- BV_TIMING=1 prints where scene upload time goes. Findings: the Z: drive reads ~2 MB/s from this PC (an 8K JPG = 6 s);
  MikkTSpace tangents 7.6 s; dome distribution rebuilt every render.
- Textures (core/src/textures.cpp): header read during the scene read, files decoded + mips built in parallel in upload();
  kept on the GPU between scenes while file date+size are unchanged (pool_; freed when a scene stops using them); files read
  whole into memory (stb read network files in tiny pieces); local cache for network files like Redshift's
  (%LOCALAPPDATA%\BrianVision\TextureCache, BV_TEXTURE_CACHE=0 off, BV_TEXTURE_CACHE_DIR, BV_TEXTURE_CACHE_GB=20); a file
  that fails after its header read shows 1x1 grey. Mips: level 1 straight from 8-bit pixels, LUT re-encode, row-parallel.
  tinyexr multithreaded. Dome distribution kept while the HDRI's date+size are unchanged.
- Tangents only for meshes whose material (or blend layers) has a normal map or anisotropy; computed in parallel.
- BSC: fresh Maya session 2.7 s scene build (1.7 s of it reading Maya), next frame 1.8 s; render 5.8 s (4080, 1080p, 512).
- **Bug fixed (all scenes):** the indirect clamp (glossyRayMaxOverbright, default 4) capped lights found by the first bounce
  ray (a light seen in a mirror or sharp reflection), halving bright highlights of area lights. Redshift doesn't clamp those
  (measured at 1 and 4: identical). Now lights found up to the first bounce ray count as direct (`lightL`). Mirror test:
  1.001 of Redshift (was 0.52); roughness 0.3: 1.01.
- Area-light images now read the right way round looking into the light (u along local -X), as Redshift (one-corner test).
- Classic RedshiftMaterial: Metalness mode's diffuse weight dims only the non-metal part; metal modes (Colour + Edge Tint,
  IOR Advanced) keep diffuse_colour x diffuse_weight under the metal (Material::diffuseUnderMetal, lit by 1 - metal F).
  BSC silver bands now 0.97-1.01 of Redshift (were 0.62 this morning); whole image rms 0.046 -> 0.021.
- Dome back plate (Redshift's): camera rays that miss show tex1 stretched to the frame (both Aspect modes did that in
  Redshift), alpha 1, exposure1, saturation1 (percent), hue1 (degrees), image sequences (Image Number + Frame Offset into the
  file name's number), camera exposure only with Apply Camera Exposure Compensation. Matte objects showing the background
  show it too. tex1_gamma not applied (greyed). Corners match Redshift exactly.
- Still open on BSC: the see-through bluish shell behind the flower is darker than Redshift's and lacks its bright rim.
- Render View errors (2026-11-24, user report: an error flashed and vanished, nothing in the Script Editor): the poll
  rewrote the status line 100 ms later. Now a failed -start/-ipr/-update keeps its reason (`g_commandError`, status
  "commandError") on screen until a render starts; every error the window sees goes to the Script Editor and to
  %LOCALAPPDATA%\BrianVision\renderview.log (time, scene, message, traceback). Read that log first when the user
  reports a failed render.
- Redshift object property sets read (RedshiftMeshParameters / RedshiftVisibility (its `enable`) / RedshiftMatteParameters):
  same attribute names as bvObjectSettings, applied after the shape's own rs* attributes, before bv sets; nearest group wins.
  BSC: the FARAWAVE_Geo1 group's Mesh Parameters set (adaptive 4 px, max 6) now subdivides the shaft (5 levels, 1.2M tris),
  braid, wires, cylinders. BSC 3.2M -> 6.7M triangles; fresh-session scene build 6.6 s, render 7.05 s (4080, 1080p, 512).
- Post FX on by default in the Render View only: an empty bvRenderGlobals.postFx (panel never touched) reads as
  "post 1 / render all 1" when translateMayaScene(..., renderView=true) (startFull and IPR); batch/farm leave it off. The
  panel shows it on and saves only when something is changed (then batch uses it too).
- **Smoothing now OpenSubdiv** (as Maya's own preview and close to Redshift): MMeshSmoothOptions defaulted to the legacy
  Maya Catmull-Clark (crease-all borders), which cut open ends / thin bevels square. Now the shape's own settings:
  smoothDrawType 0 = legacy (boundaryRule, keepBorder, keepHardEdge, propagateEdgeHardness, continuity), else OpenSubdiv
  uniform with osdVertBoundary (1/2; 0 "none" crashed Maya in a test, clamped), osdFvarBoundary, osdSmoothTriangles,
  osdCreaseMethod. Sub-face order checked the same as legacy (scratchpad osd_order.py). BSC: the dark angular wedge at the
  shaft end behind the glass sleeve (user report) is gone, matches Redshift. Hard edges were NOT the cause (tested).
  BSC (4080, quiet GPU): render 5.7 s, scene build ~6 s per frame (5.6 s of it reading Maya, incl. smoothing 6.7M tris).
- Render View: Esc anywhere in Maya stops a running render / IPR (app event filter, key still passed on). Not seen in GUI.

2026-11-24, session 10 (cont., user feedback on BSC side view = `persp` camera, frame 4160): Maya test 120 OK, panel test 12 OK.
GUI not seen by the user. Test scripts: scratchpad bsc/views.py (zoomed Redshift CPU + BV views: VIEWS, BVS, RS=0), zoom_pre.py.
- **Arnold visibility switches only hide** (aiVisibleIn*: on every mesh once mtoa is loaded, all on): they overwrote Maya's
  Render Stats, so a mesh with Visible in Refractions off still showed through glass (BSC flower base inside the glass sleeve:
  orange in ours, teal wires in Redshift). Now matches Redshift.
- **place2dTexture Rotate UV**: measured against Maya's sampler (scratchpad rotuv.py, zero error): repeat + offset first, then
  rotation about (0.5, 0.5), counter-clockwise. `placeUv()` in shader_graph.h; grid (f7) and checker (f5) now rotate, file
  textures had the order wrong (rotation before repeat). BSC Watchman mesh pattern now diagonal as Redshift.
- Maxon Noise in UV space (coord_source 0 = UV, 2 = Object, 3 = World; noise_type enum starts at 1): frequency 3.5 / global per
  UV tile; a Redshift Bump Map fed by one gets x20 height. Both fitted by eye to the BSC shaft: a guess to measure properly
  (what Redshift's bump height means is still unknown; plain x0.1 cm made scale 0.01 invisible).
- **Post FX guide passes viewable**: PostFxSettings::guides ("guides 1") renders normals, depth, object_id, refl_distance,
  refr_depth; panel group "Guides (view only)" (buttons use the solo mechanism; clicking one with guides off switches them
  on and re-renders via the window's rerender callback). RenderSession::display draws them readable (normals 0.5+0.5n, depth
  0..99th percentile, ray distances d/(d+median), object ID hashed colours); the pixel readout keeps real numbers. Never-set-up
  Render View default = "post 1 / render all 1 / guides 1". Measured 960x540, 512 spp, 4080: Post FX off 1.84 s, light
  passes 2.31 s, + guides 2.39 s.
- BSC side view now: 8.7M triangles, scene build 8.5 s (7.5 s reading Maya: subdivision), render 7.4 s at 1080p.
- Refraction guides (2026-11-24, user: Refraction Depth was flat grey): `refr_depth` was the first refraction ray's chord = the
  wall thickness of a sleeve. Now the distance from the first surface to what is seen through the glass (every ray summed while
  the path only refracts; `refrChain` in the raygen). New AOV `refr_vector` (AovRefrVector, layer RefrVector, panel "Refraction
  Direction"): where the thing seen through the glass sits on the image minus the pixel, in pixels (x right, y up; sum / z =
  samples that refracted; `aovRatioChannel` in renderer.cpp). Display: depth 0..99th percentile (sky rays white), vector like a
  normal map scaled to the 99th percentile. Post FX does not read refr_vector yet (the refraction blur along it is the next step);
  Distance Blur / Dispersion on refractions now get the new depth meaning. Maya test 120 OK; seen only as a headless sheet.
- Post FX per-pass (2026-11-24, user request): `bendBlur` (refractions; panel "Bend Blur"): 9 taps along the refr_vector
  (x bendBlur, capped at 15% of the height, same object only) = smear along the way the glass bends the picture; needs the
  refr_vector pass (postFxNeededPasses adds it). `bumpFollow` (reflections / specular; "Follow Bumps"): layer x (1 + 6 x
  amount x relief), relief = bulge of the normals (kRelief: divergence of the screen normal at 1 and 4 px) minus its average
  on two rings (11 / 26 px) of the same object, so tubes and balls stay unchanged; no AO pass. Tried and dropped: subtracting
  a 4x wider bulge (ghost lines, bright band on tubes). At 3 it draws lines at seams (the BSC ring's lip). Seen only on
  headless sheets (scratchpad bsc/bend_look.py); speed of the two not measured.
- SSS Raw + Post FX object groups (2026-11-24, user request; GUI not seen by the user):
  `sss_raw` AOV (AovSssRaw, layer SSSRaw): at a first-hit SSS bounce, direct light where the walk comes out minus direct light
  a matte surface catches where it went in (same random numbers; signed sums, clamped at 0 when read). Part of the SSS pass;
  isLightPass() counts it (Post FX takes it out of the beauty and puts it back changed; rendered with "render all"), AovInfo
  light flag off (not in the sum-to-beauty check). Indirect light after the exit is not in it. Cost: cells 512 spp 9.6-13.0 s
  with --aov sss vs 10.3-14.3 s with sss,sss_raw (noisy GPU). The BSC scene has no SSS in BrianVision (classic material SSS is
  drawn as diffuse): the red in its creases is GI, so SSS Raw is empty there.
  Groups: text lines `group N name name...` + `pass <key> group N ...` (PostPass::group, PostFxSettings::groups). Renderer::postFx
  turns names into object IDs (Impl::instanceNames, ID = instance + 1); kComposite takes an ID list (max 64, include / exclude):
  a group's adjusted pass replaces the whole-image pass on its objects; earlier group wins. `bvRenderView -objectAt x y` = object
  name under a pixel (Renderer::objectAt). Panel: "+ Add Object Group" (starts with reflections, refractions, SSS; Pick in Image,
  + Selected, Clear, Delete Group, "+ Add a pass", x per row); structure changes save and rebuild the panel (_restructure).
  Edges of a group are per-pixel object IDs (first sample): not antialiased. Tests: scratchpad groups_panel_test.py (11 OK),
  sss_raw_test.py, bsc/groups_look.py; Maya test 120 OK, panel test 12 OK, furnace unchanged.
- 2026-11-24, user feedback round 3 (GUI not seen by the user after these):
  **Classic RedshiftMaterial SSS is real subsurface again** (user wants it in the SSS pass; reverses session 9's "drawn as
  diffuse"): diffuse colour = SSS colour, ms_color0 x ms_radius0 = radius, ms_amount x ms_weight0 = weight. Switch:
  bvRenderGlobals.rsClassicSubsurface (Render Settings > Optimize, default on; BV_RS_SSS_DIFFUSE=1 also turns it off). BSC side
  view with it: flower orange -> yellow, shaft purple -> blue and grainier, cap bluish (red travels furthest and leaves the lit
  side); render 11.3 s -> 19.6 s (1080p, 512 spp, all Post FX passes, 4080). Further from Redshift than the stand-in: open.
  Redshift's Point-Based mode has no twin (ours is always a ray-traced random walk).
  A pass that wasn't rendered now shows black in the Render View (it showed the beauty: read as "SSS has metal and spec").
  Post FX `highlights` per pass (panel "Keep Highlights"): the layer is raised to 1 + highlights before the blur and back
  after (kPower / passLight), so a blurred highlight's middle stays hot.
  Render View marks: `bvRenderView -markObjects "a b"` (18% warm tint) / `-aloneObjects` (rest black), RenderSession::
  drawMarked on the display bytes only. Panel: every block is a `Section` (rolls up, all start rolled up, state kept per Maya
  session in _OPEN); "Passes (whole image)" sits below the groups, above Guides; groups have S (objects alone) and S per pass
  row (+ x to remove); Pick in Image is sticky (click adds, Ctrl-click removes, tinted while picking; Esc, a click elsewhere or
  the button ends: ImageView.pick_sticky / end_pick, EscStops filter). Saved images (-save, batch postFxInFile) have Post FX in.
  Tests: scratchpad groups_panel_test.py 19 OK, panel_test2.py 12 OK, Maya test 120 OK, bsc/r3_look.py sheets.
- 2026-11-24, round 4 (user: real SSS made the flower yellow and the grey nose cone blue):
  **Redshift classic SSS radius measured** (scratchpad ssscal/ssscal.py: thick slab, hard shadow edge, top ortho camera,
  profile across the edge; Redshift CPU): Redshift's Point-Based and Ray-Traced modes agree with each other, and both equal
  our random walk at **1/8 of the radius** on all three channels (layer colour 1 / 0.5 / 0.25) to within 0.02 of the lit level.
  Translator: classic subsurfaceScale = ms_radius_scale x 0.125. BSC front view is orange / grey again with red only in the
  creases. So no separate point mode is needed to match either Redshift mode. RS Standard Material's ms_radius is NOT measured.
  `sss_raw` renamed `sss_scatter` ("SSS Scatter", layer SSSScatter, AovSssScatter). Saved postFx text with sss_raw is ignored.
  Edge-aware blur of sss / sss_scatter ignores normals (object ID + depth only). Blurring SSS inside a flat-coloured tube still
  changes little (measured 1.7/255 mean; plain blur 11/255): expected, not a bug.
  Group picking: click = the group is that object, Shift-click adds, Ctrl-click removes (callback(x, y, "only"|"add"|"remove")).
  Maya test 120 OK, panel 12 OK, groups panel 19 OK.
- 2026-11-24 evening: user away until Thursday 2026-11-26, asked to keep working alone through: energy errors (aniso metal
  1.04, rough glass on smoothed mesh -7%), AOV cost (+40%), edge-aware pass blur (jagged), then particles / instancers, hair,
  mesh + cylinder lights, nested glass, vector displacement, photon caustics, the missing Redshift nodes, greyed Render
  Settings (OCIO, texture sampling, cut-offs, caustic overrides), IPR transforms-only moves. Nothing to be committed.

2026-11-24/25, session 11 (user away until Thu 2026-11-26; working alone through the user's list). Nothing seen in the GUI.
- **AOV cost** (quiet 4080, 1280x720, 1024 spp; basic scene 6.7 s without AOVs): one cheap AOV (Depth) was 16.5 s (+148%; the
  old "+40%" was measured on a busy GPU), now 8.7 s (+30%); 8 light passes 10.0 s (+50%); all 21 + 3 Cryptomatte 18.6 s
  (materials scene: 7.3 / 9.4 / 10.7 / 19.9 s). What it was, each measured by compiling it out:
  (1) adding to the AOV images per sample from inside the path loop (global memory read-modify-write): now summed in a local
  array per launch (`aovSum`, lambda `addAov` shadows the global one inside renderPixel) and written once;
  (2) reading params.aovSlot per add: now `aovMask` in a register, `aovIs(id)`; an AOV that is off costs a bit test;
  (3) the light split in directLight ran on every AOV render: now only when a direct-light pass is on;
  (4) the Post FX ray-guide lines in the path loop cost 17% just by being there (carried state was NOT it: removing the state
  changed nothing): template flag kGuides, own programs `__raygen__renderAovGuides(Beck)`, picked when refl_distance /
  refr_depth / refr_vector are on (+1.1 s). Ruled out: the AO AOV's trace call site, the size of the local array.
  Left: the AOV program's fixed +28% over the plain one (firstBounceLight / lightPass state and code; not chased).
  Guides now carry no extra state: refr_depth counts its sample when the first bounce refracts and adds each ray's length
  while the path only refracts; refr_vector is written once, where the refractions end (z = its own sample count).
  Per-AOV extras (basic): AO +3 s (a ray), each Cryptomatte +0.3 s, motion vectors +0.7 s.
- **Energy errors** (2026-11-25). Furnace now 0.99-1.00 everywhere except: glass r0.3 0.988 (was 0.964 true / 0.981 on the old
  hollow spheres), thin translucent 0.965 and glass skip inside 0.897 (both by design / small per-bounce losses adding up in a
  closed shell; left). Built-in spheres and meshes now read the same to 3 decimals (`--scene furnace` vs `furnace-mesh`).
  Tools: `BV_FURNACE_ONLY=<n>` renders one ball (neighbours reflect in shiny ones and hide what a material does itself; run
  both ways), `BV_FURNACE_TESS=<rings>`. scratchpad furn_map.py prints a ball as a grid of values.
  What was wrong, in the order found:
  1. Anisotropic metal: one roughness can't predict its albedo (best single value, rms of the alphas, is off up to 0.2 at
     grazing; scratchpad aniso_fit*.py). Now a 4D table (`lookupAnisoAlbedo`, microfacet.h; built in threads at start-up):
     centre 0.978 -> 1.001, alone 1.00 over the whole ball.
  2. **Double count through glass (all scenes)**: a light sample that reaches a smooth-ish reflective lobe (alpha <= 0.1)
     through glass counted fully, and that lobe's bounce ray found the same light refracted. Seen as glass neighbours reflected
     up to 1.9x too bright. evalClosure(noSharp) leaves those lobes out of such a light sample.
  3. **Back faces of opaque surfaces** were shaded as glass seen from inside (eta 1/ior: a mirror past 42 degrees, -7%): the
     inside of cut-out shells, planes from behind. `inside` now only for solid transmissive materials; coat and thin film too.
  4. **Built-in spheres are hollow to OptiX** (Programming Guide 9.6 "Back-face culling": a ray starting inside a sphere
     primitive never hits it). Glass particles refracted only on the way in; cut-out ones had no far wall. Now: while a path is
     inside a sphere, `HitShading::insideSphere` holds it, the ray's tMax is the exit distance and `__miss__radiance` makes the
     far wall the hit (node-graph materials reuse the near side's node results; a sphere inside a sphere loses the outer one).
     Shadow rays: `__anyhit__shadow` squares a sphere's transmittance (two walls, one report); a shadow ray that would start
     inside its own sphere starts just outside instead and the any-hit counts that first hit once (directLight sphereSide).
  5. Rough glass: table of single-bounce albedo (`lookupGlassAlbedo`: mu, roughness, IOR, side), glass lobe / E.
  Redshift in the same furnace (scratchpad ssscal/rsfurnace.py, CPU): metals equal ours (0.498 vs 0.503 classic, 0.998 vs
  1.000 Standard); its rough glass GAINS light: ball 1.36 (classic GGX), 1.19 (Beckmann), 1.32 (Standard), centre 1.02-1.07;
  ours with the Redshift-match switches 1.10 / 1.14 / 1.11. Not chased.
- **Speed rules learned 2026-11-25** (4080, 1280x720, 1024 spp, each measured):
  * directLight traces the shadow ray BEFORE evaluating the material (less is alive across the trace): every render got
    faster. lights 9.40 -> 7.87 s, basic 6.65 -> 5.57 s, materials 7.31 -> 6.96 s (now with real glass interiors),
    cells 12.5 s (was 11.5 with hollow spheres).
  * NEVER put an optixTrace inside a loop in the path tracer (directLight evaluated twice in a loop around the shadow ray:
    7.3 -> 12.0 s), and never take the address of the resolved material to pass it down (+23%).
  * Keeping an extra float3 in every evalClosure cost 10%.
- **Edge-aware pass blur / group edges, no more stair steps** (2026-11-25): each pixel now knows its two main objects and how
  much of the pixel each covers. `LaunchParams::objectCover` (float4 per pixel: first object's ID, samples that hit it, another
  object seen, samples that hit any other; AOV programs only, +6% on AOV renders; the leanest of three variants measured).
  Post FX `kIds` -> (main ID, cover, second ID, cover; background counts as object 0). kAtrous weights neighbours by cover^2
  of the centre's main object; kComposite gives an edge pixel each object's blurred light from the nearest pixel that is mostly
  that object (5x5 search, same treatment for both: treating main / second differently drew a dotted line), and a group's pass
  applies by the part of the pixel its objects cover. Checked at 5x zoom on BSC (scratchpad bsc/edges_look.py): a faint saw
  tooth is left on some edges under a 16 px blur. Renders without AOVs fall back to one object per pixel.
- **IPR: moving objects is a quick update** (2026-11-25). `Renderer::updateTransforms` (new matrices into the kept
  OptixInstance list, top-level structure rebuilt; throws with real motion blur or a different count). Maya: change bit
  `ipr::Moved` when a transform's own attributes or the world-space outputs below it go dirty (list in IprTracker.cpp onDirty);
  `TranslatedScene::instancePaths` = the DAG path of each instance; update returns "moved" (Upload::Moved: transforms +
  materials / lights / camera). Maya also marks a mesh with construction history dirty (inMesh) when it is moved: the update
  then compares `meshShapeHash` (FNV of the raw points + counts) with the one taken at the last full read, and only reads
  everything again if a shape really changed. New: grouping / parenting during IPR is noticed (MDagMessage all-DAG-changes ->
  full + rewatch; before, a new group's moves were ignored). Lock Geometry ignores moves as before.
  BSC: its objects are inside a lattice (history FARAWAVEl1), so moving one really reshapes it: still a full update (7.3 s).
  Maya test 123 OK (object move, group turn, reshape); scratchpad ipr_dbg.py / bsc/ipr_time.py.
- **Maya particles and particle instancers** (2026-11-25; `maya/src/SceneTranslator.cpp` particles() / instancer(), links
  OpenMayaFX). particle / nParticle shapes -> one SphereSet each: `position` (shape space, the shape's world matrix as the
  instance), radius = radiusPP where there is one, else the shape's `radius` (0.5 if none); rgbPP as a per-sphere attribute
  "rgbPP" (user-data nodes); velocity -> SphereSet::motion (motion vectors / blur); material = the shape's shading group;
  object settings as meshes. Sphere sets are numbered after all meshes: finishSpheres() adds them last.
  Instancer (MFnInstancer::allInstances): world matrix of a copy = source shape's inclusive matrix x the particle's matrix
  (checked: Maya's matrices already take the source's own world position off, and keep its scale). Copies share the mesh's
  geometry (one Instance each, named after the instancer); a hidden source still renders as copies. IPR: a scene with copies
  can't be "moved" (full update). Not read: MASH / other instancers that aren't a Maya `instancer` node, sprites, blobby.
  Whatever node the user's own Alembic importer makes for C4D particles is NOT known here: if it isn't a Maya particle shape,
  it needs its own reader (ask the user what node type it creates).
  Tests: Maya test 125 OK (two new checks); scratchpad particles_test.py (picture).
- **Meshes kept between scene reads** (2026-11-25; SceneTranslator.cpp `g_keptMeshes`): a mesh whose points, counts, UVs
  (values + assignment), normals, creases, smoothing level and settings, per-face shading groups and their shaders are what they
  were at the last read is copied from memory instead of being read and smoothed again. One entry per mesh node, dropped when a
  full read doesn't use it. Not for meshes whose colour sets are read or whose deformation is sampled (motion vectors / blur
  with inMesh connected). `BV_NO_MESH_CACHE=1` turns it off. Measured on BSC side view (8.7M triangles, same Maya session):
  next frame's scene build 7.43 s -> 0.31 s (read from Maya 7.26 -> 0.04 s), image bit-identical (scratchpad exrdiff.py);
  IPR full update after moving one lattice-deformed object 7.3 s -> 2.4 s (22 of 23 meshes reused). The first read of a session
  is unchanged (8.3 s). Host memory: one extra copy of the scene's meshes.
  Camera moves that change an object's adaptive subdivision level re-read that object (the level is part of the key).
- First load after a GPU-program change now compiles ~32 s (was ~10 s: six path-tracer programs); 0.7 s once cached.
- Cylinder / mesh area lights: NOT built. Measured in Redshift (scratchpad ssscal/rscyl.py, CPU): un-normalized, the light a
  cylinder throws on a floor grows with scale X and with scale Y (x3 -> x3.0 / x3.1) and not with scale Z (x1.06); normalized
  it doesn't change with scale. With Visible on, the cylinder did not show to the camera in that test (orthographic or long
  lens), so its axis and size weren't confirmed. Needs a look in Redshift's own viewport / docs before building.
- Still open from the user's list (2026-11-25): hair, mesh + cylinder lights, nested glass (needs to know how the team models
  liquid in glass: overlapping, touching or with a gap), vector displacement, photon caustics, the missing Redshift nodes (see
  the usage scan below for which matter), greyed Render Settings (OCIO, texture sampling, cut-offs, caustic overrides).
- **Orthographic cameras** (2026-11-25): Camera::orthographicWidth (cm; > 0 = orthographic), GpuCamera::orthographic;
  parallel rays, no DOF / vignetting, ray cone = a pixel's width; Maya: MFnCamera::isOrtho / orthoWidth. Before this an
  orthographic camera silently rendered in perspective. Check: a tube lit from above, top view, SSS off: BrianVision and
  Redshift agree to 3 decimals in R, G and B (centre, sides and whole tube).
- **Classic RedshiftMaterial SSS, where it stands** (2026-11-25; SUPERSEDES the 1/8 radius note above, which compared
  Redshift's orthographic view with our perspective one):
  bvRenderGlobals.rsClassicSubsurface is now an enum: 0 Off (as diffuse), 1 Like Redshift (default), 2 Random Walk.
  Mode 1 = `Material::subsurfaceSpread` (LobeSssSpread): light comes out near where it went in, at a distance drawn from one
  exponential of width subsurfaceRadius x scale, found by a probe ray along the normal (inside subsurfaceWalk, using the
  walk's own trace); a probe that finds nothing returns the light at the entry. Scale: 0.17 x Redshift's radius for its
  Point-Based mode, 0.21 for Ray-Traced (ms_mode); random walk 0.1. Tuning knobs (env): BV_RS_SSS_MODE, BV_RS_SSS_SCALE,
  BV_SSS_TAIL (share of a 3x-wider exponential; Burley = 0.75, fitted 0), BV_SSS_SIDE (1 = probes along the surface too,
  2 = a probe that finds nothing loses its light).
  Measured against Redshift (scratchpad ssscal/: ssscal.py slab + shadow edge, tube.py thin tube, rsfurnace.py; bsc/rs_now.py,
  rs_radius.py, final_cmp.py; all Redshift renders on the CPU):
  * Shadow edge on a thick slab: mode 1 within 0.03 of Redshift's profile on R, G, B. Redshift's radius is in WORLD units
    (a slab or tube scaled to 0.2, directly or by a group, gives identical numbers); its Point and Ray modes nearly agree.
  * Thin tube (radius = 1/5 of the SSS radius), one hard light from above, red channel, whole tube: diffuse 0.256, Redshift
    point 0.205 / ray 0.200, ours mode 1 0.238, random walk 0.180, "lost on a miss" variant 0.196.
  * BSC front view, frame 4000 (soft dome + area lights; objects have world scale 0.2): Redshift's own render with SSS on vs
    off differs by ~1% (red 1.02 vs 1.03 of the reference image); radius x5: -6%, x25: -11%. Ours against the reference, red:
    mode 0 0.96-1.01, mode 1 0.89-0.93, random walk 0.70-0.78 (and the "lost on a miss" variant 0.79-0.82: rejected).
    Render 1080p 512 spp: 5.7 s / 9.1 s / 13.6 s. So on that scene the diffuse stand-in is still the closest to Redshift;
    mode 1 is the closest that has a real SSS pass. Why Redshift's effect is so small there while it is 20% on the lone tube
    is NOT understood (soft light explains part of it); to look at with the user.
- **Redshift usage scan** (scratchpad rs_scan.py, read-only: the first 2 MB of scene files; Z: is slow, 25 minutes reached
  only 18 files in 3 client folders, 16 using Redshift). Files using each node: RedshiftMaterial 14, BumpMap 12, DomeLight 9,
  SubSurfaceScatter 7, PhysicalLight 7, Displacement 6, AOV 6, Fresnel 5, MaterialBlender 4, Incandescent 4, AmbientOcclusion
  4, BumpBlender 4, RoundCorners 3, NormalMap 3, MaxonNoise 3, MeshParameters 2, Skin 2, Noise 2, StandardMaterial 1, Sprite
  1, UserDataColor 1, ColorCorrection 1, ColorLayer 1, DisplacementBlender 1, Volume 1. Not read yet among these:
  **RedshiftSubSurfaceScatter (7 of 16), RoundCorners, Skin, DisplacementBlender, Volume**. A longer scan needs the user to
  name the folders (or to run overnight).
- End of session 11: Maya test 125 OK, panel test 12 OK, groups panel test 19 OK, furnace as listed above. Speeds (4080,
  1280x720, 1024 spp, quiet GPU): basic 5.67 s, materials 7.08 s, lights 8.03 s, cells 13.2 s. Nothing committed; nothing
  seen in the GUI by the user since their last message of 2026-11-24.

2026-11-25, session 12 (user back; feedback + "work on the not-done list"). Maya test 129 OK, panel tests 12 + 19 OK,
furnace unchanged, light AOVs sum to the beauty. GUI not seen by the user.
- Classic Redshift SSS enum labels: "Off (as diffuse) / Point (as Redshift) / Ray (random walk)" (same numbers 0/1/2).
- **Reflection Strength** replaces the Reflection Distance guide (user: it did nothing). AOV `refl_strength`
  (AovReflStrength, layer ReflStrength; guides programs only): how strongly the first surface reflects towards the camera,
  0 matte .. 1 mirror = coat + metal + base reflection + glass, each with its Fresnel at that angle (`reflectStrength` in
  standard_material.h). Not what is reflected. Post FX per pass `holdStrength` (reflections / specular; panel "Hold
  Strength"): the blur weighs pixels by strength^(2 x hold) and divides by the blurred weights (kWeigh, PassFx::weighted),
  so strong reflectors spread over weak ones at full strength. Distance Blur is now refractions only. Seen on the
  materials scene: at 2 the bright glancing rims spread over the whole ball as a sheen. Whether this is the look the user
  meant ("stays strong, doesn't weaken, like a glow but not a glow") is NOT confirmed: ask after they try it.
- **Cylinder lights** (LightType::Cylinder / LightCylinder, lights.h). Redshift's shape measured with mirrors (scratchpad
  ssscal/rscyl3.py): a tube along the light's local X, half length = scale X, radii = scale Y and Z (an ellipse if they
  differ), open ends, radiance = intensity un-normalized; normalized divides by 2 pi x scaleZ x 2 scaleX. Sampling: a
  point on the tube, swapped for the one straight across when it faces away. **Redshift quirk copied:** its cylinder
  lights matte and rough surfaces 2x what the visible tube would (1.97 / 2.05 at 20 / 60 cm; 1.9 on a roughness-0.3
  metal), but a sharp reflection shows it once: so light sampling counts x2, a ray that finds the tube x1 (lights.h).
  Close up Redshift is under 2x (1.5 at 1 cm from a 2 cm tube): not copied. With unequal Y / Z scale Redshift's
  brightness goes wrong (follows Y / Z): not copied. Redshift did not show the tube to the camera with
  areaVisibleInRender on (ortho or long lens); ours does.
- **Mesh lights** (LightType::Mesh, Light::meshInstances): world-space triangles + area shares uploaded
  (LaunchParams::lightTris / lightTriCdf), sampled by area, front faces only; the objects' material is made black, they
  cast no shadows, visible to the camera per the light; a ray that hits one is recognised in the light loop
  (LaunchParams::instanceLight, null without mesh lights) and weighed against light sampling like the other lights.
  Maya: Redshift's link puts a Maya instance of the mesh shape under the light's transform (that copy is the light, the
  mesh where it was stays an ordinary object): finishMeshLights() looks for the instance under the light, else the
  plugged-in mesh anywhere; gives it its own mesh copy + material. Meshes with several DAG paths are now judged path by
  path (a hidden first path used to hide all). Menu: Create Light > Cylinder Light, Mesh Light from Selected Meshes
  (bvCreateMeshLights: light at the mesh, instance under it, mesh hidden). Against Redshift (ssscal/rsmesh.py, plane over
  a floor, normalized or not, light scaled, facing away): within 0.4-2%. Limits: IPR light / material tweaks in a scene
  with a mesh light are full updates; a displaced mesh shines from its undisplaced shape; no texture on it.
  bvrender scene `lightshapes` (BV_SHAPES_ONLY=cylinder|mesh, BV_SHAPES_BALL=1 = the ball light instead of the mesh
  ball: 0.7% apart).
- Speed lesson: weighing a mesh light's hit inside the emission code after prepareClosure cost every render 12%; the same
  test inside the existing light loop costs nothing. basic 5.81 s / lights 8.18 s (4080, 720p, 1024 spp) today with the
  new light code stubbed out or in (yesterday's 5.67 / 8.03 not reproduced: machine state, or something earlier today).
- **Vector displacement**: Material::displacementVector 1 = object x/y/z, 2 = tangent space (red along u, green along
  the normal, blue the other way; per-vertex u directions built on the CPU in displaceMesh). Redshift Displacement
  map_encoding 0 + space_type (1 object, 2 tangent; 0 world read as object), Maya displacementShader.vectorDisplacement +
  vectorSpace. The map is read raw (no colour conversion); old / new range applies per channel. The tangent convention
  (green = normal) is NOT checked against Redshift or a ZBrush / Mudbox map.
- Still not started: hair, nested glass (needs the user's answer: how the team models liquid in glass), photon caustics,
  greyed Render Settings (OCIO, texture sampling, cut-offs, caustic overrides), the unread Redshift nodes
  (RedshiftSubSurfaceScatter first), areaBidirectional on area lights.

2026-11-25/26, session 12 (cont.; the end of 11-25 was cut off by a PC restart and finished 11-26): **OCIO colour management.**
Maya test 129 OK, new `mayapy tools/ocio_display_check.py` OK. GUI not seen by the user.
- `maya/scripts/brianvision/ocio.py` (PyOpenColorIO, Maya's own config from its Color Management prefs; a config path of
  another Maya version is mapped to this one's): rec709_matrix() (sRGB colours / Kelvin -> rendering space),
  input_transform(space) per texture colour space (kind 0 data, 1/2 linear/sRGB curve + matrix, 3/4 nearest of those with
  the curve error, 5 can't be written that way) -> TextureRef::hasMatrix/matrix; view_lut() bakes the scene's display + view
  into a 65^3 table (log2-spaced input, cached in %LOCALAPPDATA%\BrianVision\ocio) that the Render View looks up
  (RenderSession::toDisplay). Without OCIO for Python or with colour management off, the old built-in conversions / ACES
  Hill fit are used (the Hill fit is up to ~60/255 off OCIO on saturated bright colours).
- Table format BVLUT2: display-LINEAR values (sRGB curve undone), clipped points carried on in a straight line (_unclip);
  the Render View blends, clips, then applies the sRGB curve. Storing encoded, clipped values (BVLUT1) was up to 31/255 off
  on saturated colours (the curve is steep near 0). Now vs OCIO (ACES 1.0 SDR-video, 4096 colours up to 8x white): median
  0.35/255, 99% 1.4/255, worst 16/255 (red 6x white with almost no blue and the like). The C++ reader rejects any other
  header and falls back to the Hill fit silently: if colours look off, check the view name in the status JSON.
- Fixed: colour management was read only when the scene had a bvRenderGlobals node (fresh scene -> plain sRGB view).
- Render Settings: the OCIO line is a button to Maya's Color Management prefs. Displays with another curve (Rec.1886, P3)
  still come out right (the sRGB decode at bake and encode at display cancel); only the blending is less ideal there. Not
  measured on such a display.

2026-11-26, session 13: **Render Settings: Texture Sampling, Clamp Colour AOVs.** Maya test 133 OK, furnace unchanged.
GUI not seen by the user.
- Texture Sampling (textureSamplingTechnique, camera hits only; RenderSettings::textureSampling, `setFootprint` in
  shader_graph.h; bvrender `--texture-sampling aniso|trilinear|bilinear`): Anisotropic (default) = what we always did: the mip
  level from the ray cone's width ACROSS the ray = the short side of the footprint, so already sharp at a slant (the samples in
  a pixel do the averaging). Trilinear = from the long side (width / cos, max 16x): blurrier at a slant, as Redshift's.
  Bilinear = level 0. Measured on `--scene texfloor` (new: long checker floor from 12 cm up) against bilinear 4096 spp:
  Anisotropic = reference (rms 0.0003), Trilinear loses far contrast (0.42 -> 0.22 at the far rows). Tried and dropped:
  hardware anisotropic filtering (tex2DGrad, footprint ellipse) on top: blurred past the reference, no less noise at 16 spp.
  Note: viewing a downscaled sheet of a checker floor shows moire that looks like different tile sizes; count edges instead.
- Clamp Colour AOVs (aovMaxOverbrightEnable / aovMaxOverbright): light passes + SSS Scatter capped per channel when saved
  (RenderCommand.cpp; TranslatedScene::Output::aovClamp). Beauty, data passes and the Render View untouched.
- Left greyed, on purpose: Russian roulette / ray cut-offs (ours: unbiased roulette from bounce 3; Redshift's numbers don't map
  onto it), caustic overrides (would split every light-sampling decision per lobe; few scenes use caustics), deep output,
  8-bit dithering, GPU memory %, volume depth, secondary GI engine, conserve reflection energy.
- **RedshiftSubSurfaceScatter** read (redshiftSubSurfaceScatter in SceneTranslator.cpp; attributes dumped from Redshift 2026):
  Sub Surface Colour = overall colour, Scatter Colour x Scatter Radius x Scale = per-channel spread, Diffuse Amount = 1 - SSS
  weight, Reflectivity / refl_color / Gloss (roughness = 1 - gloss) / Beckmann default / Fresnel from IOR or 0-degree
  reflectivity (90-degree and curve not read; Fresnel off = IOR 40). Uses the same Render Settings > Optimize > Classic
  Redshift SSS switch as the classic Material (classicSssMode / classicSssScale). **Measured** (scratchpad sssnode/: the
  slab + shadow edge test, Redshift CPU, colour (1, .5, .25), radius 1): at the same colour and radius this shader spreads
  TWICE as far as the classic Material, in both modes; ours at 2x the classic scale (0.34 point / 0.42 ray) is within 0.03
  of Redshift's edge profile on R, G, B. Random walk 0.2 by analogy, not measured. Not read: single scatter, Include Mode
  All Objects (drawn as Only Self), a texture on Scatter Colour.
- **Converter fix**: classic Material SSS was converted with SSS Amount 0 (left from when classic SSS was drawn as diffuse),
  so converted scenes lost their SSS. Now kept on; new bvStandardMaterial attribute `rs_classic_sss` (Off / Classic
  Material / SubSurfaceScatter Shader, in the AE's Redshift Match section) + ms_mode 0/1 make the converted material render
  exactly as the original (checked: all four cases identical before / after conversion). The SubSurfaceScatter shader is
  converted too (_sss_shader in convert.py).
- **RedshiftSkin** read (redshiftSkin in SceneTranslator.cpp) and converted (_skin_shader in convert.py, rs_classic_sss 3).
  Measured (scratchpad sssnode/skin*.py, Redshift CPU): a layer's colour is only its colour (lit level = colour / pi, all
  channels spread alike: one radius per layer). Ours: colour = weighted layer colours (Normalize Weights on: weights / sum),
  per-channel radius = sum(w c r) / sum(w c) (the deep red layer makes red travel furthest), x radius_scale x overall_scale
  (overall_scale's meaning not checked). Skin spreads 4.5x as far as the classic Material at the same radius
  (kSkinWider; one grey layer: within 0.04 of Redshift's edge profile in both modes; Redshift's profile has a sharper centre
  and longer tail). Redshift's default 3-layer skin (radius scale 10, reflections off): lit level within 1.5% per channel,
  profiles within 0.04. Reflection layers: layer 0 -> specular, layer 1 -> coat (Beckmann per brdf, gloss -> roughness).
  OPEN: with identical settings (weight .3, gloss .7, IOR 1.44, light and camera straight above) Redshift's layer 0 adds
  +0.114, its layer 1 only +0.079; ours +0.093 either way. Default skin with layer 1 at 0.3: ours 6-8% brighter. Not fudged.
  Not read: textures on the layer colours (plain values used, warning), single scatter, All Objects include mode.
- Redshift usage scan nodes still not read: RoundCorners (3 files, next), DisplacementBlender (1), Volume (1; needs a volume
  renderer: out of scope for now).
- **Round Corners** (Redshift's RoundCorners, our new `bvRoundCorners` 0x001434FE claimed in NODE_IDS.csv; converter twin).
  Shader op OpRoundCorners (shader_graph.h): rays across a sphere of the radius around the hit, along the normal (1/2) or
  either surface direction (1/4 each), through a random point of the disc across that axis (as Cycles' Bevel); every surface
  found within the radius adds its smoothed normal x 1 / (chance of finding a surface facing that way) x a bell falloff
  (width 0.28 of the radius); Same Object Only compares instances. Camera hits: Num Samples rays; later bounces: 1. Plugged
  in through bump networks (bumpTerms: directly or as a Bump Blender's base; heights still add on top; a second normal map
  is dropped with a warning). The op gives a world-space normal; the hit program (runHitGraphs, LobeNormalWorld) rewrites it
  as an ordinary tangent-space normal-map value, so the path loop's detailNormal is unchanged.
  Measured against Redshift (scratchpad round/: hard-edged 20 cm cube, side light, brightness across an edge; lit face 0.175):
  within 0.007 at radius 1 cm and 0.012 at 2 cm (one pixel right at the edge, where ours has a slight ridge). Even weighting
  (no falloff) rounded about twice as wide as Redshift. Cost where used: 320x240 512 spp cube 0.31 s vs 0.06 s without
  (16 rays per camera hit); scenes without it unchanged (A/B below). Converted scene renders identically.
  **Speed lessons (A/B, 4080, 720p 1024 spp, basic / materials / lights):** a branch added to detailNormal in the path loop
  cost 1.5% on every render; 40 more bytes in GraphState cost 2.5% (the shadow rays' any-hit programs run graphs for opacity
  and glass colour, so they carry it): the op keeps its sum in its own output register and the trace answers in
  origin / dir / tMax. One trace function for all graph rays (traceSurface; traceDistance is gone). Final build = this
  morning's speed within noise (5.96 / 7.35 / 8.40 s vs 5.97 / 7.38 / 8.42 s back to back; the machine drifted ~2% during
  the session, so compare only back-to-back runs).
- **Displacement Blender** (Redshift's; readDisplacement + displacementHeightNode): each input Displacement node becomes a
  height graph (map x scale x new/old range folded into one multiply + add), combined from the base: Additive on = + weight x
  input, off = mixed over what's below by weight (MathMix). Heights only (vector inputs left out with a warning). The mixing
  rule follows the attribute names; NOT measured against Redshift. Checked (scratchpad round/dispblend*.py, ours only):
  base-only = plain displacement through the graph route (rms 0.00001), base + same map at weight 1 = scale 2, mix of a map
  over itself = the map. No bv twin node (1 scene file in the scan): converted scenes keep Redshift's blender.
  Found on the way (pre-existing, open): the same displacement map read as a plain texture vs through a node graph (e.g. a file
  node with a colour gain) renders slightly differently (rms 0.002 on a displaced plane; a real height change was 0.015):
  probably the auto-bump step (one texel vs kGraphBumpStep).
- Still not read from the scan: RedshiftVolume (needs a volume renderer).

2026-11-26/27, session 13 (cont.): **nested glass** (user: liquid is simmed, so after meshing it is close to or overlapping
the glass; "probably need all 3 working": overlapping, touching, small gap). Maya test 135 OK, furnace unchanged (also with
BV_FORCE_NESTED=1), light AOVs sum to the beauty. GUI not seen by the user.
- Each path keeps a list of the solid see-through objects (transmission > 0, not thin-walled) it is inside, latest last
  (NestedState: instance + material, max 4). The latest entered decides the medium (overlap: the liquid's surface inside the
  glass wall is the boundary, the glass inner wall is passed by). Boundary eta = far-side IOR / this side's
  (prepareClosure(..., etaNested)); same IOR on both sides = no boundary (straight on; refraction's half-vector was NaN:
  grey). A wall of something not entered (inside something) / a front of something already entered / a wall inside
  something entered later: passed straight through (counts as transparency).
- Look-ahead probe (probeMedia): a short ray straight across the surface (along the normal, so a gap is measured as wide as
  it is) whose any-hit (probe branch at the top of __anyhit__shadow, kShadowProbe; results through a pointer like Hit*)
  notes solid see-through surfaces except the one being crossed (walls lying on top of each other come back in either order;
  face culling couldn't separate them). Leaving: a liquid surface within the gap = straight from glass into liquid; a wall of
  something below at this very point = left too. Entering: walls at this very point only.
- A boundary between two nested media is shaded as from inside (no coat / film, light sampling as inside glass): meeting the
  liquid's wall first, shaded as if from air, sparkled.
- When: nestedGlassNeeded (renderer.cpp) marks solid see-through instances whose world bounds come within 0.5 cm of another's
  (InstNested in instanceFlags); any marked -> the kNested path tracers (__raygen__renderNested / renderAovNested, Beckmann
  and guides built in; own stack sizes). Unmarked glass in the same scene skips the bookkeeping. BV_NO_NESTED=1 off,
  BV_FORCE_NESTED=1 marks every solid see-through object (test aid). bvRenderGlobals nestedGlass (on) / nestedGlassGap
  (0.1 cm, "Touching Within"), Render Settings > Globals > Nested Glass. bvrender --no-nested --nested-gap cm --seed n.
- **Speed lessons (4080, measured):** the bookkeeping written inside the path loop slowed every path ~70% even with no glass
  in the scene; moved into __noinline__ functions (nestedCross / nestedApply) called only at marked surfaces: no-glass scene
  +0%. On the nested objects themselves ~1.75x (the probe ~ a third of that: it's the trace itself, not its length). The
  any-hit probe branch costs plain renders nothing (A/B: basic / materials / lights 5.98 / 7.42 / 8.47 s with, 5.99 / 7.42 /
  8.47 s without).
- Checks (scratchpad nested/: run.py, sheet.py, diff.py, rsnest.py): bvrender scene `nested` (glass block over a liquid block;
  BV_NESTED_MODE one|touch|overlap|gap|apart, BV_NESTED_IOR2, BV_NESTED_TINT=1). Liquid IOR = glass IOR must look like one
  block: rms vs the single block (noise between two seeds 0.010): touch 0.002, overlap 0.012, gap 0.016 (left: the real air
  slit at the outer sides); without nesting 0.90 / 5.7 / 1.4. Scene `cup` (lathed tumbler, 0.25 cm wall, tinted water
  touching / 0.05 cm into the wall / 0.03 cm short): the three agree. Redshift 2026 (CPU, default settings, same blocks): seams
  in all three cases (touch grey bands, overlap dark line, gap dark band), so ours goes further than Redshift there.
- Not done / not tested: sphere sets (particles as bubbles) only by reasoning; IPR moves don't re-mark (full update does); an
  opaque object inside liquid still uses air for its own Fresnel; absorption of a medium entered through the look-ahead uses
  its plain (untextured) colour. Next on the list: hair, photon caustics, caustic overrides, areaBidirectional.

2026-11-27, session 13 (cont. 2): **hair.** Maya test 139 OK, furnace unchanged, light AOVs sum to the beauty with hair. GUI
not seen by the user. Scratch scripts: scratchpad hair/ (ab.sh speed A/B, fstat.py furnace, rs_vs_bv.py Redshift comparison,
convert_hair.py, maya_hair_look.py).
- Geometry: `Scene::curveSets` (bv::CurveSet: points xyz + radius, strandStarts, per-strand attributes; numbered after the
  sphere sets). OptiX round Catmull-Rom curves; renderer.cpp adds a phantom point at both ends so a strand passes through all
  its points. Per segment `HitGroupData::curveSegs` (strand index bits, v start / end, random per strand). `__closesthit__curves
  (Graphs)`: normal from the axis to the hit, tangent along the strand; uv = (random per strand, 0 root .. 1 tip). Attribute
  nodes read per strand; Jitter is per strand. Rays starting inside a strand don't hit it (checked: the furnace keeps light
  that passes through). No deformation blur on strands yet (transform blur works).
- Shader: `core/device/hair.h`, Chiang et al. 2016 (R, TT, TRT + rest; longitudinal / azimuthal roughness, cuticle tilt),
  written from the paper and pbrt-v3's description. Plus per-lobe tints and a matte lobe (Redshift's Diffuse Amount).
  Material::hair: baseColor = albedo, metalness (+ texture) = melanin, specularRoughness (+ texture) = longitudinal roughness,
  specularIor = IOR; hairPheomelanin, hairAlbedoMix, hairRoughnessA, hairCuticle (deg), hairTint (dye), hairTintR/TT/TRT,
  hairDiffuse(+Color). Works on meshes too (hair cards: fibres along the tangent). White furnace (`furnace-hair`): 0.9997-1.0000
  at roughness 0.05-0.8, azimuthal 0.1-0.9, strands tilted 0-75 degrees.
- **Speed (measured A/B):** a HairParams member in Closure made the Beckmann programs 57% slower with no hair in the scene
  (closure carried across every shadow ray); reusing Closure fields instead (glassReflect < 0 marks hair) still +32% (five call
  sites into hair code). So hair has its own programs: `__raygen__renderHair / renderAovHair` (template kHair, with Beckmann,
  guides and nested glass in them), picked when any material is hair (Impl::anyHair); every other program has no hair code.
  After: furnace (Beck) 2.65 s (2.63-2.70 before), basic / materials / lights 5.85-6.02 / 7.27 / 8.30-8.56 s (before 5.98 / 7.42 /
  8.47; 4080, 720p, 1024 spp). In hair scenes nested glass can't be switched off. Hair scene 960x540 512 spp, 90k strands: 12.3 s.
- Maya: `bvHairMaterial` (0x001434FF, claimed in NODE_IDS.csv; Redshift Principled Hair's names + bv_r_tint / bv_tt_tint /
  bv_trt_tint; glints, strays, variation, depth override greyed). Read: bvHairMaterial / RedshiftPrincipledHair, RedshiftHair
  (classic: white fibres, lobes tinted by Redshift's colour x weight, reflection tint / F0 when applyFresnel is off;
  approximation, warned, not measured). Geometry: NURBS curves in a RedshiftCurveSet (width = thickness, sampleRate points per
  span) or with `bvRenderCurve` (BrianVision > Hair > Render Selected Curves as Hair: bvCurveWidth, bvCurveSamples); Maya hair
  systems through their pfxHair node (MFnPfxGeometry::getLineData, world space, Paint Effects widths). Strands merged per
  (source, material) in world space. Material order for curves: shading group, the curve's / its transform's bvHairShader, the
  curve set's bvHairShader / rsHairShader, else a default hair; hair systems: bvHairShader, rsHairShader (a message attribute),
  else their Hair Colour. XGen: warned, not read. IPR: curves / hair systems are geometry (full re-read), materials plugged into
  bvHairShader / rsHairShader are shading updates. Converter: RedshiftPrincipledHair -> bvHairMaterial (twin), RedshiftHair ->
  bvHairMaterial (_classic_hair), hair systems' rsHairShader -> bvHairShader; both render pixel-identical before / after.
- **Against Redshift** (rs_vs_bv.py: hair system on a ball, one directional light, same hair both renders, Redshift CPU):
  coverage equal (alpha 0.790 both). Redshift's pheomelanin is a second pigment amount (more of it darkens: at 1 the hair went
  grey-dark in Redshift, ours went red), so ours now converts each amount as Cycles does (-log(1 - x)) and adds both pigments.
  After that, ours / Redshift: white hair 1.10 (radial strands) / 1.16 (strands towards the camera); melanin 0.5 + pheomelanin
  0.5: 1.05 / 1.00 / 0.96 (R/G/B, radial) and 1.18 / 1.12 / 1.12 (towards the camera). Trace depth isn't the cause (combined
  2..16 same). Not chased further: the usage scan found no Redshift hair in the team's scenes.

2026-11-27, session 13 (cont. 3): **Bi-Directional area lights, photon caustics.** Maya test 141 OK, furnace unchanged, light
AOVs sum to the beauty with caustics. GUI not seen by the user. Scratch: scratchpad bidir/rs_bidir.py, caust/ (rs_caust.py,
cmp.py, crop.py).
- **Bi-Directional** (areaBidirectional, rect / disk; Light::twoSided, GpuLight::twoSided): measured in Redshift: each face gives
  the full light, normalized or not; ours matches in all 7 cases within 0.3%. Cost (A/B): basic 0%, materials +0.6%, lights +0.2%.
- **Photon caustics** (Redshift 2026's Caustics tab is photons: photonCausticsEnable on by default, Photons =
  photonCausticsMaxNumToGather 200, Blur Radius = photonCausticsSearchRadius 0.1, Fast Irradiance photonUsePerPhotonIrradiance,
  photon trace depths 10; lights: emitCausticPhotons / numCausticPhotons / photonIntensityMultiplierCaustics /
  causticsOverrideAffectedByRefraction, Maya lights rs-prefixed (rsEmitCausticPhotons, rsCausticPhotons,
  rsPhotonCausticsMultiplier); objects: rsCausticCaster (+ Reflection / Refraction variants), all OFF by default in Redshift).
  Redshift's own photon caustics could NOT be measured here: mayapy Redshift renders on the CPU and produced none (pixel-
  identical with photons on, casters on) - likely GPU-only. Our reference is our brute-force caustics at 16k spp.
  How: before each render() (Renderer::Impl::buildPhotonMap) each photon light fires its photons at a sphere around the
  casters (__raygen__photons: point/spot from the centre with I x solid angle, rect/disk from the surface, directional from a
  disc; dome / cylinder / mesh: none, warned); a photon passes casters' smooth lobes (alpha <= kPhotonAlpha 0.25) and is stored
  where it then lands on something matte. CPU sorts the stored photons into hash grids at 7 cell sizes (radius / 2^level);
  Fast Irradiance (__raygen__photonIrradiance) gathers at every photon (k nearest within the radius, circle shrunk to hold
  ~k), and a camera hit (directly or through mirrors / glass, before any matte bounce) blends the photons within half the
  nearest photon's gather radius (tent). Exact mode gathers per hit. Map build 12-140 ms (200k-2M photons fired).
  Gathering lives in the hair programs (renamed in effect to the "full" programs: picked when anyHair or a photon map; the
  stack is sized for them, setStackSize big = nested || hair || photonMap: a plain-size stack crashed Maya with an illegal
  address). Override Refraction Shadows: GpuLight::shadows bit 2 (only uploaded when the render has a photon map:
  lightBufferNoPhotons otherwise); the shadow any-hit reports "passed a caster's glass" (kShadowPassedCaster) and directLight
  drops the light (handing the switch INTO the shadow ray cost every render 0.8%, measured; now measured free).
  Double count found and fixed: with caustics off, matte -> smooth caster -> light sampling (filter glossy) already gives a
  blurred reflection caustic; for lights with photons that reflection is dropped at casters after a matte bounce
  (photonCaster in directLight, kHair only). Ring was 1.27x, now 0.995 (whole) / 0.95 (thin brightest blocks).
  Accuracy vs brute force (caustics scene, 320x240): glass ball whole image 0.998, bright caustic 1.013 (fast) / 0.999 / 0.997
  (exact). Time 320x240 256 spp: no photons 0.15 s, fast 0.59 s, exact 0.95 s (200k photons); 2M photons fast 0.93 s (exact was
  15 s with one grid level; levels brought it to 1.8 s). Plain renders: free (A/B, on5 vs off).
  Maya: bvRenderGlobals photon attrs (Redshift names; Mode / File greyed: rebuilt every frame), bvPhysicalLight
  emitCausticPhotons / numCausticPhotons, Object Settings "Casts Caustics" (causticCaster; bvCausticCaster attribute too).
  Brute force renamed "Brute-Force Caustics" in its own section; photons are skipped when it is on.
  Not done: photons from dome / mesh / cylinder lights; per-light causticsMode; the Caustics AOV (caustic light goes to Diffuse
  Lighting at the first hit, to the path's pass after mirrors / glass); IPR rebuilds the map on every restart; caustics seen
  after a matte bounce (in GI) aren't gathered.
- Hair extras (2026-11-27): Redshift Principled Hair's Variation (melaninVar, pheomelaninVar, roughnessLVar, roughnessAVar,
  varSeed: value x random factor in 1 +- amount per strand), Strays (strayFraction of strands take strayAlbedo as albedo) and
  Glints (TRT tint x (1 + strength (8 r^7 - 1)) per 1/glintSize of the strand; average unchanged). Per strand = from the hit's
  uv.x (curves: random per strand; hair cards: across u). My own reading of the attribute names: NOT measured against Redshift
  (its hair renders only on the CPU here). bvrender `BV_HAIR_EXTRAS=1`. Only the hair programs changed.
- Caustic Global Overrides (causticsOverrides*): left greyed. They belong to brute-force caustics, which Redshift 2026's own
  Caustics tab no longer shows (its tab is photons), so scenes are unlikely to set them.
- The user's list (2026-11-24) is done except: RedshiftVolume (needs a
  volume renderer), and the Redshift comparisons that couldn't be made on this PC (photon caustics, hair extras).

2026-11-27, session 13 (cont. 4): **XGen hair.** Maya test 144 OK. GUI not seen by the user. Scratch: scratchpad xgen/
(xgen_test.py builds both kinds, classic_render.py, png.py EXR -> PNG for bvRender's half/ZIP files).
- `maya/src/XGenReader.cpp` uses Maya's own XGen SDK (plug-ins/xgen/include + lib/AdskXGen.lib; CMake BV_MAYA_XGEN, define
  BV_HAS_XGEN; AdskXGen.dll is DELAY-LOADED so the plugin still loads without XGen; xgenAvailable() checks the DLL is in the
  process). Calls follow the devkit examples (plug-ins/xgen/devkit: xgenSplineArnoldExtension, xgenArnoldProcedural).
  * Interactive Groom (xgmSplineDescription): `xgmSplineApplyRenderOverride`, outRenderData -> MPxData::writeBinary ->
    XGenSplineAPI::XgFnSpline load + executeScript (density multiplier etc.); description's world matrix applied.
  * Classic (xgmDescription): `brianvision/xgen_export.py` writes the palette (xg.exportPalette) and the patch geometry
    (AbcExport -worldSpace -attrPrefix xgen) to %TEMP%/BrianVision/xgen/<pid>/<palette>.xgen/.abc once per palette per read;
    XGenRenderAPI::PatchRenderer / FaceRenderer per patch (patch name = descriptionPatches() minus "_<description>"), our
    ProceduralCallbacks collects spline primitives in flush(). Files deleted at the end of every scene read (xgenFinishRead).
    **XGen splits its arguments at spaces**: folders go as short 8.3 paths, file names as they are (a short name ends ".ABC"
    and XGen then reads it as its old .caf format: "Caf Error ... No base geometry"). Cards / spheres / archives: warned,
    not drawn. Needs a saved scene in a project (XGen's own rule). Test aids: BV_XGEN_DEBUG=1 (prints XGen's arguments,
    XGen debug on), BV_XGEN_EXTRA="<more args>", BV_XGEN_NOGEOM=1.
  * XGen strands are uniform cubic B-splines: we pass the curve's points at each knot ((P[j] + 4 P[j+1] + P[j+2]) / 6, with
    phantom ends 2 c0 - c1), which our Catmull-Rom strands pass through. Width per point (diameter) / 2 = radius.
  * Material: the description's shading group, else bvHairShader / rsHairShader on it, else default hair. Maya's
    **hairPhysicalShader** (what Interactive Groom assigns) is read as physical hair: colour = average of root/tip diffuse,
    roughness from longitudinalWidthR (degrees, solved from 0.726 r + 0.812 r^2), cuticle = longitudinalShiftR; its lobe
    colours / intensities are not copied (warned, not matched to anything).
  * Script Editor line per description: strand count, typical length and root width (to spot unit / width mix-ups).
  * IPR: xgmSplineDescription / xgmDescription watched as geometry (groom edits reach the description through Maya's graph:
    full re-read, checked). Classic edits made in XGen's own editor don't tell Maya: re-render. Checked that the override /
    export commands don't dirty the description (no update loop).
  * Measured (4080, headless): 11k-strand groom read 0.1 s; classic 6k strands 0.06 s including writing both files.
  * Not done: deformation motion blur of strands (as for all hair), per-strand colour / XGen custom attributes, LOD /
    camera culling settings (the camera is passed to XGen; inCameraOnly untested), namespaced palettes (untested).

2026-11-27, session 13 (cont. 5): **caustic photons from dome, cylinder and mesh lights.** Maya test 145 OK, furnace unchanged.
- emitPhoton (pathtracer.cu): dome = a direction as light sampling picks it (HDRI importance), from a disc as wide as the
  caster sphere, power = radiance x disc area / density; cylinder = uniform point on the tube (outward), counted ONCE (the
  2x of light sampling is Redshift's matte quirk; brute-force caustics count the tube once); mesh = triangle by area, front
  faces. renderer.cpp no longer refuses any light type. bvDomeLight got emitCausticPhotons / numCausticPhotons (default 1M;
  BrianVision's own, Redshift's dome has no photons); translator reads them with the physical light's names.
- Double count found for the dome (it is MIS'd from bounce rays even after a matte bounce): a bounce ray leaving a caster's
  smooth surface after a matte bounce (casterChain, kHair programs only) doesn't count a dome that fires photons. Written as
  `kHair && casterChain && ...`: without the explicit kHair the materials scene was 0.35% slower (A/B, twice); with it 0.1%.
- Against brute force at 16k spp (scratchpad caust/cmp.py, 320x240): cylinder whole 0.994 / bright 0.966, mesh 1.002 /
  1.043 (rect for comparison 0.998 / 1.013; the dark blocks next to the ball are the view through the ball from above, same
  for every light). Dome at the default Blur Radius 0.1 cm, 200k photons: 0.970 (whole floor ~0.93: its refracted light
  spreads thin, pixels with no photon in reach get none); 2M photons 0.993; radius 0.5 cm 0.998, 2 cm 1.002. Told in the
  Render Settings caustics note.

2026-11-27/28, session 13 (cont. 6): **OpenVDB volumes (first part).** Maya test 147 OK, furnace unchanged, light AOVs sum to the
beauty with a glowing volume. GUI not seen by the user. Scratch: scratchpad vdb/ (dl/ = OpenVDB sample models bunny_cloud,
smoke1, explosion from artifacts.aswf.io; probe.py header dump; region.py mean of an EXR region; vol_maya.py Redshift vs BV).
- **Reader** (core/include/bv/vdb.h, core/src/vdb_reader.cpp; own code from the file format, no OpenVDB library): file
  versions 220-224 (old 220-221: one file-wide ZIP byte after the offsets flag, no per-node metadata byte, internal nodes store
  only non-child values, leaf buffers carry origin + buffer count), Tree_float_5_4_3 (+ _HalfFloat), compression none / ZIP
  (stb's zlib) / Blosc (own frame parser: split/unsplit streams tried both ways, byte shuffle; codecs LZ4 via lz4.c 1.9.4 fetched
  in CMake, zlib; BloscLZ / Zstd / bit-shuffle not yet: clear errors), active-mask compression, tiles (any level), maps
  Uniform/Scale(Translate)/Translation/Affine/Unitary (frustum: error). Reads Houdini, Cinema 4D (Blosc) and 2012 files; bunny
  82 MB in 0.7 s.
- **GPU** (core/src/volumes.*, launch_params.h GpuVolume / GpuVolumeGrid, core/device/volume.h): per grid, cells of 8^3
  (= VDB leaves) with 9^3 half-float bricks in one 3D texture (hardware trilinear across cell edges), constant / empty cells
  without a brick, cell min/max for majorants; one extra cell below the lowest leaves (filtering reaches one voxel down; a test
  caught it). Bricks cached per VdbGrid object between uploads. Tracking: DDA over cells with a majorant per cell; delta
  tracking with **hero-channel + MIS for coloured media** (pbrt-v4 style: heroR = each channel's path chance / the hero's, kept
  summing to 3; picking events by the channels' average gave a tinted furnace 0.915); emission added at every tentative
  collision (throughput x Le / majorant); shadow rays by ratio tracking (+ roulette below 0.1). Scatter = new bounce: light
  sampled with Henyey-Greenstein through directLight (phase branch, kHair only: no new shadow call site), phase sampling,
  counts as matte for the caustics-off rules, RenderSettings::maxVolume (8) and maxTotal cap it. Volume light goes to Diffuse
  Lighting / GI / Emission passes for now (no Volume pass yet). Volumes live outside the OptiX BVH (looped per ray, max 32).
  Overlapping volumes: taken in order of entry (approximate where they overlap).
- **Speed** (4080, A/B with -DBV_NO_VOLUMES): plain programs unchanged (basic / materials / lights 5.95-6.03 / 7.41-7.50 /
  8.41-8.45 s both ways); the full programs (hair, photons, volumes) +1.8% (hair scene 12.41 -> 12.65 s). Not split into own
  programs (more GPU compile time); revisit if it matters.
- **Checks** (volume-check): absorption exp(-1.6 x tint) exact to 4 decimals (leaf half and tile half); white furnace 0.998-1.002
  grey and with tints (1, .5, .25) and (.2, 1, .05). Samples render (smoke, explosion with temperature as blackbody, bunny).
- **Maya**: RedshiftVolumeShape read (fileName with '#' frame padding, useFrameExtension / frameExtension / frameOffset,
  project-relative via MFileObject), shader = its SG's volumeShader / surfaceShader of type RedshiftVolume (Redshift's names:
  density_name (empty -> "density" in ours), scatter/absorption coeff + tint, anisotropy, density / emission remaps,
  emission_name + blackbody_mode (Blackbody -> grid x blackbody_temperature K; Color Ramp -> grid x tint; both guesses),
  emission_tint). Colour grids, ramps, velocity: not read. VDB grids cached by file + grid (date + size), dropped when unused
  two reads running. IPR: volume shapes and RedshiftVolume shaders are full updates. translateMayaScene / setScene accept
  volume-only scenes.
- **Redshift comparison impossible here**: Redshift's CPU render in mayapy loads 0 voxels from every file tried (bunny, smoke,
  C4D; log level 2: "Num voxels total: 0"), as with photon caustics. Coefficient units (ours: per cm of world) and emission
  brightness are NOT matched to Redshift.
- Not done yet: own Maya nodes (bvVolumeShape with viewport box, bvVolume shader: need node IDs), converter twins, Volume AOV
  passes, light sampling of glowing volumes (fire lights the scene only by chance: noisy), velocity motion blur, colour grids,
  Maya fluids, blackbody table (computed per sample: slow fire), Redshift's emission / ramp semantics.

2026-11-27/28, session 13 (cont. 7): **volumes, second part.** Maya test 155 OK, furnace unchanged, light AOVs sum to the beauty.
GUI not seen by the user.
- **Nodes** (IDs claimed in NODE_IDS.csv 2026-11-27): bvVolumeShape 0x00143500 (maya/src/VolumeNodes.cpp; a locator: Redshift
  Volume Shape's names + volumeShader message input, gridNames computed from the file, VP2 box from the grids' file_bbox
  metadata or a one-time full read, cached per file; volumeFileNow() shared with the translator) and bvVolume 0x00143501 (in
  ShaderNodes.cpp's table: RedshiftVolume's names + bv_emission_intensity). Menu BrianVision > Create Volume (OpenVDB)
  (bvVolume.mel: bvCreateVolume, bvCreateVolumeShaderFor, bvVolumeShaderOf), AE templates with grid lists, Hypershade section
  BrianVision/Volumes (shader/volume), icons. IPR: the shape and its shader (also through volumeShader) are full updates.
- **Converter**: convert_volumes() (RedshiftVolumeShape -> bvVolumeShape under the same transform, RedshiftVolume -> bvVolume;
  run with materials). **Bug fixed in revert() (lights too)**: listConnections names a shape's transform unless shapes=True,
  so Revert deleted the whole transform with the Redshift original. Also seen: Redshift replaces a new RedshiftVolume node
  with another (rsVolume1 -> rsVolume2) on a deferred callback; tests find it through its shading group.
- **Volume Lighting pass** (AovVolume, key volume, layer VolumeLighting, light pass; Post FX and converter names): paths whose
  first event is a volume scatter. bvrender's sum check counted 8 light passes by hand: now from aovList.
- **Glowing volumes as lights** (LightVolume, appended by uploadLights from VolumeUploader::emitters(): per emission-grid cell
  that can glow, weight = brightest value x tint (blackbody: its physical brightness)): light sampling picks a cell, a point
  in it, glow x cell volume / (chance x max(d^2, half voxel^2)), no MIS. Partition so nothing is counted twice: surfaces
  light-sample it with their rough lobes only (noSharp); rays after a matte / rough bounce don't collect glow (track countGlow),
  except rays leaving a volume scatter, which collect it themselves (scatter points don't light-sample glowing volumes: a
  sample a hair's breadth away gave fireflies, rms 1.7 -> 0.45). Check (volume-check glow, vs glow found by chance at 16k):
  floor 0.0727 / 0.0726, cube 1.2055 / 1.2055; floor noise at 64 spp 0.20 vs 0.66. BV_NO_VOLUME_LIGHTS=1 off.
  **Speed lesson**: a LightVolume case in sampleLight (shared by every program) cost every render 1.5% (A/B); now only the
  full programs' directLight calls volumeLightSample.
- **Blackbody is physical now** (core/shared/blackbody.h, CPU + GPU): brightness relative to Temperature (grid value 1 = that
  temperature = luminance 1 x intensity), so cool smoke barely glows (before every temperature glowed at the same brightness:
  pink haze on everything near the explosion). The explosion sample (temperature up to 0.88) needs Temperature ~4500+ to
  glow. Redshift's own blackbody semantics still unknown. Per-sample cost of the 40-wavelength integral: 4% of the explosion
  render (measured); no table yet.
- **Vector grids** read (Tree_vec3s_5_4_3 -> <name>.x/.y/.z float grids; Context::comps). Velocity seen in the explosion.
- **Velocity motion blur**: Volume::velocity[3] + shutterOpen/Close (seconds around the file's moment) + velocityScale. Lookups at
  x - velocity(x) x dt (density and glow); majorants widened: blurMax over a box grown by each cells (max filter of the
  cells' largest densities), world bounds grown. Glow light samples carried forward along the velocity. Maya: Motion Blur +
  Deformation Blur on, velocityGridX/Y/Z (X alone = a vector grid), shutter frames / fps. Checks (volume-check absorb,
  BV_VOLCHECK_VEL=40, 1 s shutter): 0.3615 / 0.3557 / 0.3609 vs exact 0.3604 / 0.3564 / 0.3604. **bvrender bug fixed**: it
  overwrote Scene::motionBlur with its --motion-blur option (scenes couldn't ask for blur).
- **Bug fixed (bricks)**: constant tile cells next to a different value (or the grid's edge) got no filtering brick, so tiles
  ended sharply instead of fading over a voxel; any cell whose 9^3 samples aren't one value gets a brick now.
- **Colour grids** (scatter / absorption / emission colour channels, vector grids): multiply the tints (scatter / absorption
  clamped 0..1). Check: absorption colour grid = tint: exact.
- Speed (A/B, -DBV_NO_VOLUMES): plain programs unchanged (5.86 / 6.99 / 8.28 s both ways); full programs unchanged or faster.
- Still open: Redshift comparisons (its CPU render here loads 0 voxels), emission ramps (Color Ramp mode drawn as grid x tint),
  Maya fluids, blackbody lookup table, viewport points display, Redshift's extinction falloff / start depth / diameter.

2026-11-28, session 13 (cont. 8): **volumes, third part.** Maya test 157 OK. GUI not seen by the user.
- Redshift Volume's own editor (AERedshiftVolumeTemplate.mel) shows only: channels, coefficients, tints, the three ramps, colour
  channels, anisotropy, emission Scale, Mode / Temperature / Offset / Color Mode, Shadow Density Scale and the two remap ranges.
  So diameter / extinction_falloff / anisotropy_falloff / anisotropy_mode / start_depth are hidden in bvVolume's editor too.
- bvVolume: emission_scale (Redshift's; replaces my bv_emission_intensity, never used in scenes), shadow_density_scale,
  scatter_ramp / absorption_ramp / emission_ramp (AttrKind::ColorRamp; bvCreateVolumeShaderFor sets black at 0, white at 1 as
  Redshift's defaults; the converter copies ramps entry by entry).
- **Emission Color Ramp** (blackbody_mode 1): the emission value (0..1, after the remap) looks the colour up in the ramp
  (Volume::emissionRamp, 64 steps from MRampAttribute::getColorAtPosition; empty = the plain value), x tint x Scale. Glow-light
  weights use the brightest ramp colour up to a cell's largest value. Check: ramp ending (0.5, 1, 2) -> floor x (0.5, 1, 2)
  exactly. Not read: emission Color Mode (warned), scatter / absorption ramps (greyed: their default black-to-white ramp would
  darken thin smoke if simply multiplied, so Redshift must use them some other way: unknown without measuring).
- **Shadow Density Scale**: density x scale on shadow rays only (transmittance; majorant x max(scale, 1)). Floor in the glow
  test: 0.0915 / 0.0701 / 0.0558 at 0 / 1 / 2.
- The glow test's base changed 0.0724 -> 0.0701 after the tile-brick fix (the cube's tile half now fades over a voxel like the
  other half); light sampling vs found-by-chance still agree (0.0702 / 0.0702, 0.0705 / 0.0705 with scattering).
- **Maya fluids** (fluidShape): rendered as volumes from their own grids (mayaFluidGrids: density, temperature, fuel when their
  method is a grid; velocity faces averaged to centres -> velocity.x/y/z; voxel (i,j,k) at -dim/2 + (i + 0.5) dim/res), with a
  bvVolume / RedshiftVolume in their shading group (channel names density / temperature / fuel), else plain smoke (warned:
  Maya's fluid shading isn't read). Velocity blur uses the fluid's velocity. IPR watches fluids (full update). Check: a 6^3
  block in a 20^3 fluid lands where expected; Maya test renders one.
- bvVolumeShape Display Mode Points / Bounding Box & Points: up to Max Points voxels above Prune Threshold (density grid,
  random even pick, cached per file + settings). Only compiled: VP2 doesn't run in mayapy.
- Volume list left: Redshift comparisons (impossible here), scatter / absorption ramps and emission Color Mode (meaning
  unknown), blackbody table (4%, not worth it yet), Maya fluid shading (colour / opacity / incandescence ramps).

2026-11-28, session 14 (user away, autonomous brief): **procedural Fur node**, on branch `feature/fur-node` (main untouched;
the first commit on the branch is a baseline snapshot of sessions 2-13). Everything is in `docs/fur/`: PLAN, DECISIONS (35
numbered choices), GROOM_SPEC (Shared Groom Map Spec v2 + `.fur.json` keys, for Michelangelo), STATUS (results, what to check
first), renders/. Core generator `core/src/fur.cpp` (bv/fur.h), tests `fur_tests.exe` (52 OK), bvrender scenes `fur-sphere`,
`fur-plane`, `fur-head` (BV_FUR_PHASE 1-4, BV_FUR_STYLE, BV_FUR_PRESET, BV_FUR_MOTION, BV_FUR_LOD, BV_FUR_BUDGET), test maps
`python -I tools/make_fur_test_maps.py` -> tests/fur, `tools/exr_to_png.py`. Maya: `bvFur` (0x00143502, claimed in NODE_IDS.csv),
BrianVision > Fur menu, `brianvision/fur.py`; `mayapy tools/maya_fur_test.py` (clean-scene fur + IPR checks). Renderer: curve sets
with `CurveSet::motion` build two-key curves (deformation blur); `RenderResult::sceneMemoryMb / sceneMemoryPeakMb` (bvrender prints
them). Maya smoke test 166 OK. GUI not seen by the user.
