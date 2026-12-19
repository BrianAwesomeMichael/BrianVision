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
  x - velocity(x) x dt (density and glow); majorants widened: blurMax over a box grown by 
each cells (max filter of the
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

2026-11-29, session 15 (on the user's second PC, MAYA-08, RTX 5080; main branch, nothing committed): **new artist test
scene BV_Test.mb, TIFF reader, texture memory, Redshift-match fixes.** Maya smoke test 166 OK, fur tests 52 OK, furnace
unchanged. GUI not seen by the user. Scene: Z:\Boston Scientific\BSC284 - Luxera Animation\Project Files\Maya\scenes\BV_Test.mb
(never save over it), layer rs_Tools_Cut_Heart_Beauty, frame 1795, camera Render:Heart_CamShape2 (not renderable-flagged:
found from the Redshift EXR's rs/camera/transform). Redshift references: ...\images\Shot00030AB\TestBV.exr (2 min 12 s).
- **MAYA-08 build**: local `CMakeUserPresets.json` (presets `maya08` / `maya08-release`; CUDA 13.0 redist + OptiX headers in
  C:\build\deps, Dropbox at E:\Dropbox). The Z: server's clock runs ~9 min ahead: after editing CMakeLists.txt set its
  modified time to the PC's clock or parallel CMake re-runs collide. .vscode has MAYA-08 tasks / debug config.
- **TIFF reader** (core/src/tiff.cpp, own code): none / LZW / Deflate / PackBits, 8 / 16 / 32-bit ints, 16 / 32 / 64-bit
  floats, grey / RGB / alpha / palette, strips / tiles, both predictors, BigTIFF, big-endian. JPEG-in-TIFF: clear error.
  Checked against Windows' decoder (WIC) on the scene's files: same to 1e-6. Float TIFFs default to linear like EXR.
- **Material Blender Additive Mode**: weights can sum past 1; one material is still picked per hit (by weight / total) and
  the path's throughput is multiplied by the total (Hit::blendScale). The heart was black without it (specular layer over SSS).
- **Shading-group bump** (rsBumpmapShader) is read (materialForShadingGroup; each material of a blender gets a copy with the
  bump). Bump Blender weights driven by a texture are per pixel for height bumps (a masked normal map: full weight, warned).
- **Displacement off on the mesh** (rsEnableDisplacement): the plain material is used; the displacement map is neither loaded
  nor drawn as auto bump. Measured: Redshift renders the same with the displacement shaders disconnected.
- **Measured against Redshift (scratchpad calib/, Render.exe -r redshift needs MAYA_RENDER_DESC_PATH set)**:
  Redshift Bump Map height: scale 1 = 1 cm (was read as 0.1: slopes 0.100 / 0.500 at 0.1 / 0.5, ours now the same to 4
  digits). Decay Type None / Linear for point and spot lights (Light::decay, falloffStart / Stop): centre and off-axis
  values equal Redshift's to 4 digits. Maxon Noise type 1 = Box Noise: NoiseBox added (blocks ~0.21 x global scale cm;
  two crisp octaves, soft detail; "similar, not identical").
- **Texture memory**. The scene's textures were 12.8 GB (now 8.4 GB without the unused displacement maps) on a 16 GB card.
  Windows doesn't fail an over-full GPU: it pages, and the render ran 20x slower (22 min; 83 W at "99%"). Windows' allowance
  for a program = card - other programs' use - ~16% (measured: 9.75 GB with 4 GB used by others); CUDA's free memory and
  DXGI's budget asked up front both overstate it. TextureManager::fitToMemory: room = card - in use by all (NVML) - 16% -
  a reserve for geometry (200 bytes a triangle + 768 MB); if the waiting textures don't fit, the biggest are loaded a mip
  level down until they do (warned per file). BV_TEXTURE_BUDGET_MB / BV_TEXTURE_BUDGET=0. BV_TIMING lists the biggest
  textures; bvRender's summary prints the scene's GPU memory.
- **Result** (1920x1080, 1024 samples): 67 s render + 28 s scene (11 s reading Maya, 9 s tangents) = 96 s vs Redshift 132 s.
  Frame means (sRGB) 0.366 / 0.228 / 0.197 vs Redshift 0.408 / 0.235 / 0.201.
- Still different: the red subsurface glow through thin edges and between touching objects (Include Mode "All Objects"
  drawn as "Only Self"), the catheter (ours lighter, braid visible), only one normal map per material, textures on Diffuse
  Amount / Scatter Radius of the SubSurfaceScatter shader. Memory ideas not done: 1-channel images stored as 4 channels,
  16-bit colour as half floats. Tangents (9 s) and subdivision (11 s) dominate scene time.

2026-11-30, session 16 (MAYA-08, RTX 5080; main, nothing committed): **BV_Test.mb: where the time goes, noise, SSS between
objects, light through thin tissue, catheter.** Furnace unchanged, light AOVs sum to the beauty (1.00000), Maya smoke test 166
OK, fur tests 52 OK. GUI not seen by the user. Scratch: scratchpad bvtest/ (variants.py = several renders in one mayapy session
from a text list of env / bvRenderGlobals / node settings; ex.py numpy EXR helpers: sheet, stats, region; noise3.py), ssscal/
(make.py SSS slabs / seams / back-lit sheets, make_sheen.py, make_noise.py, rs_render.ps1 = Redshift on every .mb of a folder).
- **Where the time went** (1920x1080, adaptive 16-1024 at 0.01, before today's changes; each a measured render): default
  (Classic SSS "Point") 67.5 s; SSS off (as diffuse) 40.4 s; SSS "Ray" (random walk) 112 s; GI off 19.7 s (wrong picture:
  subsurface was black with GI off, see below). So the SSS probe ray at every bounce was ~40% of the time.
- **Noise, honestly**: at the default threshold BrianVision's picture is about 1.8x as grainy as Redshift's (smooth lit areas,
  display values: BV ~0.009-0.010, Redshift ~0.005; Redshift's from one image by a structure-corrected high-pass, not from two
  renders). Redshift here = unified 8-128 with light / reflection / refraction sample overrides 1024 and SSS 2048, no denoiser.
  Matching its grain without a denoiser needs ~3x the samples (~170 s). With OIDN: 256 samples + denoise 16.6 s render, or
  adaptive + denoise 52 s, both cleaner than Redshift's but fine wrinkles soften. bvRender's summary now prints the average
  samples used (RenderResult::averageSamples).
- **Speed / noise changes** (all measured on the shot):
  * `sssInBouncedLight` (bvRenderGlobals, Render Settings > Optimize; RenderSettings::subsurfaceInGi; bvrender --sss-gi 0|1):
    off = subsurface on surfaces reached after a matte bounce is drawn as matte of the same colour (no probe). 17% less time,
    regions differ 0.4-3.6%. **Maya default is off** (core default stays on).
  * Material Blender pick leans towards the material that returns more light (GpuMaterial::blendPick = sqrt of a rough
    albedo guess; BV_BLEND_PICK=0 off): a specular layer added over tissue took half the samples for ~10% of the light.
    Noise variance -41% at equal samples.
  * Light choice: by expected brightness at the point (lights.h lightPickWeight / pickLight, GpuLight::pick; point, spot,
    rect, disk, directional, dome; 2-16 lights; any other light kind in the scene = even choice; BV_LIGHT_PICK=0) and, at a
    path's first surface, learned per 8x8-pixel tile from what each light actually returned so far (LaunchParams::lightStats
    / lightStatsNew, copied between launches; BV_LIGHT_LEARN=0). Variance -16% on the shot; built-in scenes: same picture
    (means equal to 4 digits), pick on vs off costs +1-4% time (basic 6.63 / 6.77 s, materials 7.74 / 7.65, lights 9.45 /
    9.28, cells 9.40 / 9.07 at 1280x720 1024 spp on the 5080). NOT measured: yesterday's build against today's on the
    built-in scenes (the path carries a float3 + bool more: pickFrom / pickLearned).
  * Bucket pool 384^2 -> 1024^2 pixels at once (BV_BUCKET_POOL): 5% faster on the 5080.
  * Result: 52 s render at the same threshold (was 67.5 s), 503 samples a pixel on average (was 632). Scene 28 s first
    frame, 11 s the next (tangents 9 s are recomputed every frame: not kept with the meshes yet).
- **Bug fixed (all scenes): subsurface was black with GI off**, and lost its light at the last GI bounce (the SSS branch
  stopped before lighting the exit). First-surface SSS light is now direct light: no longer capped by the indirect clamp.
- **Redshift SubSurfaceScatter, measured** (ssscal/make.py: ray-traced mode, colour .8, scatter (.38, .155, .11)):
  * Include Mode All Objects: two slabs side by side read exactly as one slab; a neighbour with another SSS shader gives light
    too (the receiver's own profile); a plain matte neighbour gives nothing; across a 0.5 cm gap ~1%. Ours: LobeSssAll /
    Material::subsurfaceAllObjects, the spread probe accepts any object whose material has subsurface. Edge profile within 0.004.
  * Light through thin parts (sheet lit only from behind, share of the lit level, red): 26% through 0.2 cm, 6.4% at 0.5,
    1.2% at 1 cm at radius 1; scales with the radius (radius 0.4: 6.4% at 0.2 cm). Ours: 15% of spread samples probe
    straight through from the entry point, weight 0.45 x (e^(-T/d) + 3 e^(-T/3d)) / 4 per channel, d = 0.62 x our spread
    width (pathtracer.cu subsurfaceWalk, kSssThrough...; sssSideProbes bit 8 = off). Matches at 0.5 and 1 cm, 28% low at 0.2.
  * A texture on Diffuse Amount is read (subsurface weight = 1 - it, a MathReverse node); Scatter Radius textures still not.
- **Classic RedshiftMaterial sheen measured** (ball under a headlight and a dome): Redshift's is a plain quarter of the
  sin^(1/r) lobe (no rise at grazing angles, where ours was 4-5x brighter) and weaker at low roughness (0.57 at 0.1, 0.94 at
  0.3). Material::rsSheen / LobeRsSheen (sheenBrdf with a negative roughness), set for the classic Material only; it doesn't
  dim what is below. The converter does NOT carry it yet (a converted classic material gets BrianVision's own sheen).
- **Maya noise node**: Amplitude scales around mid grey (0.85 x amplitude of our noise's contrast, measured); it was ignored
  (bump from a low-amplitude noise 2.5x too strong). noiseType (wispy etc.) still not copied.
- Catheter now matches Redshift closely (it was the sheen and that bump). Left: its tip slightly greyer, faint bump streaks.
- **Still different on the shot**: Redshift has more RED (green / blue equal) on the shadowed right wall (+18%), next to the
  right rim (+54%) and on the valve tissue (2.3x): frame means (sRGB) ours 0.372 / 0.228 / 0.197 vs 0.408 / 0.235 / 0.201.
  Cause NOT found: thin-wall light at this material's radius (0.4) is far too weak by the measurements above.
- **Redshift on this PC**: it takes ~10 GB of GPU memory even for a tiny scene (percentageOfGPUMemoryToUse 90), and with
  ~4 GB used by the desktop apps that pages: the shot took 12+ minutes instead of 2. Set redshiftOptions.
  percentageOfGPUMemoryToUse 30-40 in test scenes (then ~1 min each). For BV_Test.mb itself: Render.exe -preRender did not
  run; a scratch copy saved from mayapy with that setting rendered in 2 min but nearly BLACK (alpha right): not understood, so
  no Redshift A/B on the real shot yet. Redshift's EXRs from the shot are DWAA: convert with Arnold's oiiotool
  (C:\Program Files\Autodesk\Arnold\Maya2026\bin) before reading them with our tools.

2026-11-30, session 16 (cont.; user asked what makes the scene slow to respond when Render is pressed, and for cheap SSS ideas).
Maya smoke test 166 OK. GUI not seen by the user. Scratch: scratchpad bvtest/ (rv_test.py = Render View start timing on the
shot, layers.py = SSS / SSS Scatter sheets, v11-v15).
- **Where the wait after Render went** (BV_Test.mb, BV_TIMING=1): first render 27 s = 10.5 s reading Maya (subdividing three big
  meshes, main thread, can't be threaded) + 4.5 s textures + 10 s MikkTSpace tangents + 2 s rest. EVERY later render: 10.7 s,
  all of it tangents recomputed (one 3.6M-triangle mesh; MikkTSpace is one thread per mesh).
- **Tangents kept between uploads** (Renderer::Impl::tangentCache, by a hash of points / normals / uvs / triangles; dropped when
  an upload doesn't use them; BV_NO_TANGENT_CACHE=1 off; host memory 48 bytes a triangle of the meshes that need them).
  Later renders: upload 10.7 s -> 0.6 s. First render unchanged (a faster own tangent maker would be the next step).
- **Full uploads run on the render thread** (RenderSession::start takes the scene, launch() calls setScene in the worker;
  preparing() / status JSON "preparing"; the window says "Preparing scene"; renderer warnings reach the Script Editor through
  the next -status poll: takeWarnings). While preparing, the main thread leaves the renderer alone (postFx, marks, aovPixel,
  objectAt guarded); stop() / an IPR change during it waits for the upload to finish. Measured in mayapy with bvRenderView on
  the shot: first Render blocks Maya 10.5 s (was ~25 s), then 14.7 s in the background; later Renders block 0.06 s and the
  first pixels come after 0.6 s. Batch bvRender is unchanged (it uploads on its own thread as before).
- **Fast Subsurface** (bvRenderGlobals.sssFast, Render Settings > Optimize; RenderSettings::subsurfaceFast, sssSideProbes bit 16;
  bvrender --sss-fast): no scatter rays, the light comes out where it went in but stays in the SSS pass (for a Post FX blur).
  Shot, 1080p: 128 samples 8.4 -> 7.0 s; adaptive 53.2 -> 39.9 s (502 -> 445 samples); red mean 0.2080 -> 0.2043. It still
  costs a second shadow ray per hit against plain diffuse ("Off": 5.0 s at 128); folding it into the ordinary light sample
  would reach that. Off by default.
- **The missing red, what was ruled out by rendering the shot** (frame mean, linear red; Redshift 0.2536, ours 0.2080): scatter
  distance x3 0.2147, x10 0.2196; a long tail (BV_SSS_TAIL 0.5 / 0.75) no change; thin-wall light off 0.2044. The SSS Scatter
  pass on this shot is 2% of the SSS pass and has the SAME colour balance as it (no extra red): on this softly lit cavity our
  SSS moves almost nothing, so "Off" looks like "Point". Redshift's extra is red only, strongest at thin rims and folds: looks
  like light through the wall. Not yet checked: whether the heart's walls are closed shells or single sheets (a single sheet
  has no far side for our straight-through probe, so it gets no back light at all).
- **SSS look-at passes** (user asked, "might be thrown away"; AOV tab, then the Render View's AOV list; black and white, only
  where the first surface has subsurface; guides programs, `sssBackGuides` in pathtracer.cu, a __noinline__ function):
  `sss_thinness` (e^(-thickness in cm) from a probe straight in to the first surface facing away, any object; 0 = none within
  50 cm), `sss_back_light` (one shadowed light sample on that far side, as a white matte surface is lit, x the thinness; no far
  side: the back of the surface itself), `sss_back_point` (every light's unshadowed light on the back of the surface itself: no
  rays, no thickness). Shot, 128 samples: 9.8 s -> 12.8 s with all three. Sheet: renders/bsc284_sss_back_passes_2026-11-30.png.
  What they show on the shot: walls are closed shells (cavity ~0.38-0.42 cm thick, right wall 0.15 cm, cut rim ~1.4 cm); the
  cavity's outside gets ~6x the light its inside does (back 0.31 unattenuated vs front SSS 0.053); the right wall's outside is
  in shadow (rays 0.008, point 1.0). Redshift / ours, red: cavity centre 0.221 / 0.192, cavity left 0.386 / 0.337, right wall
  0.298 / 0.178. Our straight-through light adds under 1% there (same with the test switch BV_SSS_SIDE bit 32 = any object's
  far side counts: bit-identical, so the probe isn't rejecting far sides). The right wall has Redshift's biggest extra red and
  almost no direct light behind it: so that red is NOT direct light straight through the wall. Cause still open.
- 2026-11-30 (later; user showed Disney's "Splat" shader talk and asked for scatter that is redder on thin parts, plus a faux
  volume node). Maya smoke test 167 OK, light AOVs sum 1.00000. GUI not seen by the user.
  * **Measured: Redshift's SubSurfaceScatter with Sub-Surface Colour black renders pure black** (scratchpad ssscal/black: thick
    slab + shadow edge, sheets 0.2 / 0.5 / 1 cm lit from the front and from behind, scatter colour (.38, .155, .11)). The user's
    recipe "main black, scatter red -> red only on thin spots" is therefore from another shader (not asked which yet).
  * **Redshift on the CPU on MAYA-08** when the GPU is busy: copy C:\ProgramData
edshift\preferences.xml to a scratch folder, set
    SelectedComputeDevices to the CPU entry only, point env REDSHIFT_PREFSPATH at the copy (ssscal/rsprefs). A control scene
    (thin0.5, edge) rendered the same on CPU and GPU to 3 decimals.
  * **Thin Scatter dial** (bvRenderGlobals sssThinScatter / sssThinScatterDepth, Render Settings > Optimize; RenderSettings::
    subsurfaceThinAmount / Depth; LaunchParams::sssThroughAmount / Depth; bvrender --sss-thin / --sss-thin-depth): strength and
    reach of the light straight through thin parts, as multiples of the Redshift sheet measurement (1, 1 = default, unchanged
    render). More samples go that way as it grows (share 0.15 x sqrt(amount x depth), max 0.5).
    **On BV_Test.mb, Amount 2 / Depth 6 matches Redshift**: frame mean 0.2424 / 0.0910 / 0.0683 vs Redshift 0.2536 / 0.0895 /
    0.0671 (default: 0.2068 / 0.0829 / 0.0637); cavity centre 0.2221 / 0.0465 / 0.0303 vs 0.2210 / 0.0471 / 0.0315; cavity left
    0.3923 / 0.1069 / 0.0693 vs 0.3856 / 0.1070 / 0.0709; right wall 0.2168 / 0.0458 / 0.0293 vs 0.2980 / 0.0454 / 0.0284 (red
    still short there). Amount 5 / Depth 3 overshoots (frame red 0.269). So the missing red IS light through the walls, reaching
    ~6x deeper in this scene than the sheet calibration says. WHY is not known (suspects: the Scatter Radius texture on the
    cavity's material, read as 1.0 everywhere; sheets vs a curved closed wall). Defaults were NOT changed: the user decides.
    (These renders ran with the user's Maya holding 4 GB of the GPU: 80 textures loaded smaller, times not comparable.)
  * **SSS Scatter pass** now holds everything that came through the wall: a first-surface sample that leaves facing away from
    where it went in adds its whole exit light (no entry light subtracted), and the path's later bounce light too (sssThrough,
    AOV programs). Shot at 2 / 6: scatter mean 0.029 / 0.007 / 0.004 (was 0.006 at 1 / 1). One more bool carried by AOV paths:
    speed not measured.
  * The three SSS look-at passes are in the Post FX guides ("guides 1" renders them; panel buttons; shown as grey, back light
    to the 99th percentile). They cost a probe + shadow ray per camera sample on SSS surfaces whenever guides are on (the Render
    View's never-set-up default): drop them from the guides list in postfx.cpp once the user is done looking.
  * **bvFauxVolume** (0x00143505, claimed in NODE_IDS.csv; ShaderNodes.cpp table, AE template, icon; OpFauxVolume in
    shader_graph.h; translator kind "FauxVolume"): after Disney's Splat talk (Litaker et al. 2023): glow built up along the
    camera ray's way through the object (kTraceSurface rays to the first surface facing away, other objects passed when
    Ignore Other Objects Inside is on), density x length, the density from fractal noise at ONE random point on the way, in
    object space (rigid moves carry it; deforming meshes would need a rest position: not built). Mode Thick Parts Glow
    (1 - e^-x) / Thin Parts Glow (e^-x). Plug into Emission Color. bvrender `--scene fauxvolume` (three blobs: thick, thick +
    noise, thin). In Maya only node creation is tested, not a render through the translator. Not built from the talk: the
    limb "bleed" control, rest-pose (PRef) lookup, region gradients, the chromatic edge (multiple-scattering sheen).
- 2026-11-30 (evening): **the user's own SSS look scene** Z:/_PersonalFiles/Matt Peroutka/MayaTests/Maya/scenes/
  BrianTest_Scene_SSS.mb (never save over it; camera cameraShape1, layer rs_Beauty; Redshift's render images/SSS_Test.exr;
  scratchpad mattsss/: bv_render.py = variants with env + bvRenderGlobals settings, cmp.py = region table + sheet). It is the
  "black with red SSS" recipe: RedshiftSubSurfaceScatter, Sub-Surface Colour DARK RED (0.16, 0.01, 0) not black, scatter
  (0.47, 0.06, 0.04), radius 1, Point-Based, Only Self, on two balls (8 / 6 cm), a 4 cm cube and a one-sided floor, ONE area
  light from behind and below. What Redshift shows: thick bodies stay dark, the glow hugs silhouettes and wraps round edges
  onto faces next to the lit ones. **This is the look the user wants from the SSS Scatter pass.**
  * **Spread mode changed to match it (all classic Redshift SSS: Material, SubSurfaceScatter, Skin):** probes along the surface
    too (sssSideProbes bit 1, now the renderer's default) and the spread width x 2.3 (kSssWider in classicSssScale; the
    renderer's sssSpreadRatio 1 / 2.3 keeps the straight-through light's reach where it was measured). Red x 1000, Redshift /
    before / now: top sphere rim 8.67 / 5.05 / 8.61, sphere body 0.27 / 0.21 / 0.31, cube right edge 37.3 / 8.7 / 33.2, cube
    top face 20.1 / 4.6 / 21.6, left sphere rim 5.26 / 3.46 / 4.07, floor 10.94 / 10.78 / 10.81, whole frame 3.69 / 3.06 /
    3.58. Ours is grainier than Redshift's there at equal-looking settings (not measured).
    Re-checked against the slabs (ssscal/side, Redshift = the earlier GPU renders): shadow edge within 0.012 (was 0.004),
    back-lit sheets as before (0.5 and 1 cm match, 0.2 cm 0.045 vs 0.066), two touching slabs read as one (0.220 vs 0.219),
    a slab next to a 0.5 cm gap 0.231 vs 0.250 one cm from the gap (worst case found).
    Seams: a spread probe that meets a wall from inside looks 100 cm ahead; if the next surface is another subsurface
    object's, also met from inside, the wall was a seam and the probe goes on (All Objects only; one more ray there).
    Tried and dropped: only counting walls met from outside (cube edge fell to 16-21 against 37: light that went in on a
    lit face close by IS found from inside).
    Test knobs: BV_SSS_SIDE (all the bits: 1 side probes, 4 matte in bounced light, 8 no straight-through, 16 fast, 32),
    BV_RS_SSS_SCALE with BV_SSS_WIDER = scale / old scale. Old behaviour: BV_SSS_SIDE=4 BV_SSS_WIDER=1 BV_RS_SSS_SCALE=0.34
    (point) or 0.42 (ray).
  * **On BV_Test.mb (the heart) this changes almost nothing** (frame red 0.2080 -> 0.2033, cavity 0.192 -> 0.190): its
    missing red is NOT the wrap. Thin Scatter 2 / 6 is still the only thing that matched it; cause open (Scatter Radius
    texture not read is the suspect). Speed of the new probes on the heart NOT measured (the user's Maya was rendering on the
    same GPU: 19 s instead of 8.5 s for both old and new).
  * **SSS Scatter Pass option** (bvRenderGlobals.sssScatterFrom, Optimize; RenderSettings::subsurfaceScatterFrom; bvrender
    --sss-scatter-from n): 0 What Scattering Adds (as before), 1 / 2 / 3 = the first surface's SSS light x SSS Thinness /
    Back Light (rays) / Back Light (point), per sample (guides programs). "Under options for now, to clean up later" (user).
    What drives those look-at passes: thinness = e^(-thickness in cm), a fixed 1 cm scale; back light = the lights only
    (as a white matte surface is lit). Neither reads the material's scatter colour, radius or amount.
    Sheet on the user's scene: renders/sss_backlit_scatter_options_2026-11-30.png (each normalised to its own 99.5th
    percentile); renders/sss_backlit_rs_old_new_2026-11-30.png = Redshift / before / now.
  * mayapy hung at exit several times this evening after os._exit (renders done): wrap calls in `timeout`.
  * Maya smoke test 167 OK. GUI not seen by the user.
- 2026-11-30 (night; user: read the Scatter Radius texture, drop the SSS look-at passes, auto AOVs, "GI pass isn't blurring").
  Maya smoke test 168 OK, furnace unchanged, light AOVs sum 1.00000. GUI not seen by the user. Scratch: scratchpad radius/
  (make_radius*.py + cal*/ = Redshift vs BV slabs, run.py = heart variants + Post FX blur variants).
  * **Scatter Radius texture read** (RedshiftSubSurfaceScatter): Material::subsurfaceRadiusTexture multiplies the radius per
    point. On the GPU it rides in the thin-film thickness texture slot (LobeSssRadiusTex; a material with both thin film and
    a radius map keeps the thin film): no new slot, speed unchanged (basic 6.54 s, materials 7.42 s, 5080 720p 1024 spp).
    Measured against Redshift (CPU; slab + shadow edge): a texture's value IS the radius in cm (x scatter colour); a Color
    Layer's alpha with base alpha 0, layer 1 mask 0.4, layer 2 mask m is 0.4 + 0.6 m. Ours within ~0.01 of Redshift's profile.
  * **File Out Alpha without an alpha channel = luminance in Redshift** (measured with plain red / green / blue / grey RGB
    PNGs driving the radius: Rec.709 weights; Maya alone gives 1). Translator: alphaIsBrightness() (Alpha Is Luminance on, or
    the file node's fileHasAlpha off). Applies to every file node, bv materials too. Colour-managed (sRGB) files not measured.
  * **Neither changes the heart** (BV_Test.mb frame red 0.2031 with or without; Redshift 0.2536): the Scatter Radius texture
    is ruled out as the cause of the missing red. Thin Scatter 2 / 6 still matches (0.2371; cavity 0.2224 vs 0.2210). Cause open.
  * **Removed**: the AOVs sss_thinness / sss_back_light / sss_back_point, sssBackGuides, bvRenderGlobals.sssScatterFrom (and
    RenderSettings::subsurfaceScatterFrom, bvrender --sss-scatter-from). SSS Scatter is back to one meaning: what scattering
    adds + light through walls. A scene saved with sssScatterFrom set prints a harmless setAttr error on load.
  * **Skip AOVs the Scene Can't Have** (bvRenderGlobals.aovAutoSkip, AOV tab, default ON; TranslatedScene::Output::aovAutoSkip):
    ticked passes that would be black are neither rendered nor written, per frame: SSS + SSS Scatter (no subsurface
    material), Refractions (no transmission), Emission (no emissive material, visible light or volume), Background (no dome),
    Volume Lighting (no volumes), GI (GI off). Script Editor lists what was skipped. Risk told to the user: a frame range
    where a pass appears part-way has that layer in some frames only (switch off then).
  * **"GI pass isn't blurring"**: measured on the heart (960x540, 128 spp, pass gi blur 40): the blur works (edge-aware on or
    off about the same), but the GI pass is 4% of that picture (mean 0.0043 of 0.1164): bounce light landing on subsurface
    tissue is in the SSS pass (passes split by the first surface's lobe). Blurring SSS changes the picture 4x as much.
  * Seen, NOT fixed: with the GPU nearly full (the user's Maya open), the dome's HDRI is uploaded again on every render of a
    session and then shrunk to 1280x640 ("Textures need 536 MB but the GPU has room for 0 MB"): the dome texture isn't kept
    between renders and the budget counts our own earlier textures as taken.

2026-11-30 (late; user: fix the dome HDRI reloading smaller, prepare a small farm test). Checked by scripts only.
- **Dome HDRI reload fixed**: setScene uploads textures twice (materials first, lights later); the first upload freed every
  image not yet asked for, so light images (dome HDRI, back plate, softbox) were freed and read again on every render, and
  shrunk when the GPU was nearly full. `TextureManager::keepForLater` (called for every light's texture / backPlate before the
  first upload) keeps them. Check: second frame in one Maya says "0 files loaded, 2 reused" with no dome line.
- **GPU numbers follow nvidia-smi / FarmerJoe** (PCI bus order; Renderer constructor sorts CUDA's devices by bus). CUDA's own
  order is fastest-first: on RENDER-13 (only GPU listed by the farm is index 1) BV_GPU=1 could have been the other card.
  A number past the PC's GPUs throws "CUDA error: GPU n was asked for..." (FarmerJoe's fatal pattern). NOT tested on a
  two-GPU PC (none here). OIDN / the AI denoisers still pick their own GPU (the first) on two-GPU PCs.
- **bvRenderFrames fails when nothing rendered** (no renderable camera): it used to end OK with no files (farm: packet "done").
- **Farm package**: `python -I tools/publish_module.py [folder]` (default C:\build\BrianVision\publish): BrianVision.mod with
  a RELATIVE path (./BrianVision; checked: Maya loads it), no .pdb / *.old-* files, 351 MB (254 MB of it AI denoise models).
  Meant to be moved by the user to Z:\_SharedResources\Maya\Modules\2026\BrianVision (don't write there: see that folder's
  AGENTS.md). `Z:\_SharedResources\Programs\Maya\2026\Maya.env` (the template the user pushes to every PC with FarmerJoe) got
  `;%MEDITECH_PATH%\Modules\%MEDITECH_MAYA_VERSION%\BrianVision` on MAYA_MODULE_PATH (backup .bak_2026-11-30 beside it).
- Farm facts (Z:\_farm\workers\*\launcher.json, 2026-11-30): every PC has Maya 2026 and driver 610.88 / 616.92; GPUs 2080
  SUPER, 3070 (Ti) 8 GB (some PCs two), 4070 Ti S, 5070 12 GB, 3090, 4080, 4090, 5080. FarmerJoe source on MAYA-08:
  E:\Dropbox\Art_Misc\scripts\Renderfarm\FarmManager (has the brianvision job type; farm folder Z:\_farm). The Shotlist
  Manager submits with the scene's current renderer, so a scene set to BrianVision becomes a brianvision job; `--only` limits PCs.
- Dry run (scratchpad farm/: make_scene.py, dry_run.py): mayabatch -prompt with FarmerJoe's own packet scripts, module found
  only through a Maya.env MAYA_MODULE_PATH line pointing at the published folder: two packets in one Maya (frames 1-2, then
  3 with the scene kept open) OK, FarmerJoe's parser saw every "Saved file" / "Frame done" line, Maya quit cleanly (1.3 s).
- (Superseded below: the denoiser guides are now off by default.)
- This PC's own Documents/maya/2026/Maya.env was overwritten by the template (a FarmerJoe push) at 20:54 and restored by
  hand (dev lines: C:/build/BrianVision/maya, BRIANS_PLUGINS_DEV). It keeps differing from the template on purpose: leave
  MAYA-08 out of FarmerJoe's Maya.env push.

2026-11-30/12-01 (night; user ran the first farm test, then: guides switch, BV_Test.mb layers, Post FX switches, FarmerJoe's
requests). Maya smoke test (new checks below), furnace, panel switch test (scratchpad farm/panel_switch_test.py, 9 OK).
GUI not seen by the user. Scratch: scratchpad bvtest/layer_render.py (one render-setup layer of BV_Test.mb: FRAME, BV_ATTRS,
SG_INFO=1), layers_dump.py / ovr_dump.py (layers, collections, shader overrides), valve_obj.py (objects under pixels).
- **Batch output for FarmerJoe** (all lines printf'd straight to the console in batch / mayapy, not in the GUI):
  * Version line at plugin load and at the start of bvRenderFrames: `BrianVision 0.1 build 2026-11-30 23:15` (the .mll's file
    date; `bvRender -version` returns it; brianVisionVersion()). `BrianVision: GPU n: <name> (<MB>)` when the renderer starts.
  * `BrianVision: compiling GPU programs (first render after an update)` after 5 s of renderer start-up, then
    `BrianVision: still compiling GPU programs, N s so far` every 30 s; `BrianVision: building the scene, N s so far` every
    30 s during scene read + upload (maya/src/Heartbeat.h: helper thread, nothing in interactive Maya).
  * Per frame: `BrianVision: stats frame=1795 seconds=48.7 gpu_mb_peak=2804 triangles=10945844 lights=8 scene_seconds=30.8
    render_seconds=17.7 average_samples=172`. gpu_mb_peak = RenderResult::gpuPeakMb = drop in the card's free memory since
    the renderer was made (Renderer::gpuMemoryPeakMb; textures kept from earlier frames included, CUDA context not; other
    programs' changes meanwhile count too).
  * Out of GPU memory (CUDA "out of memory" / OptiX OUT_OF_MEMORY): only `BrianVision: GPU out of memory (needs ~N MB, has M
    MB)` (no "CUDA error" text, so FarmerJoe doesn't treat it as fatal); N = what BrianVision held when it ran out (a lower
    bound). Not tested with a real out-of-memory.
  * Warning prefixes: `PROBLEM:` (picture will be wrong: no lights while something needs light, mesh light without mesh,
    volume without file, `texture not found: '<path>'` from textures.cpp) and `UNSUPPORTED: <node> (<type>): ...` (node not
    read in a material, unknown material type, light type, displacement shader, bump input). "No lights" is no longer a
    problem when every visible material is a glow-only Surface Shader (UV / AO / Fresnel layers).
  * Per-AOV / Cryptomatte / guide files: `Saved pass '<layer>' '<path>'` (bvRender); the beauty stays `Saved file` (MEL).
  * EXR header on every file: software = version, bv/frame, bv/renderLayer, bv/camera, bv/samples, bv/averageSamples,
    bv/renderSeconds, bv/sceneSeconds, bv/gpu, bv/gpuMemoryPeakMB, bv/hostname.
  * The empty line after every farm log line is Maya's: mayabatch ends EVERY line (Maya's own too) with CR CR LF (raw bytes
    checked, scratchpad farm/nl_test.py); FarmerJoe's session.py reads with text=True, which splits that in two. Fix belongs
    in FarmerJoe (read bytes, split on LF, strip CR). Not changed (FarmerJoe is another project).
- **Denoiser guides off by default**: bvRenderGlobals.writeDenoiseGuides ("Write Denoiser Guides", AOV tab); on = written to
  `<frame folder>/_guides/<name>.albedo.exr / .normal.exr`. They were written by every batch frame since session 2 (meant for
  compositing denoisers, before AOVs existed); the Render View and our own denoisers never needed them.
- **Per-channel colour inputs** (perChannelNode in SceneTranslator.cpp): a colour wired channel by channel (samplerInfo.uCoord
  -> outColorR, vCoord -> outColorG: BV_Test.mb's Heart_UV layer, a Surface Shader) becomes one graph node; before, all three
  channels took the first child's source (a grey U ramp). Checked: R = u, G = v. Redshift's own Heart_UV frames (Oct 10) show
  another view of frame 1600, so no pixel comparison.
- **Shader nodes see the bumped surface** (runHitGraphs: normal / bump maps first, then ctx.N = detailNormal for the other
  inputs): Redshift's AO and Fresnel nodes show the bump (BV_Test.mb AO layer: a Surface Shader AO override over shading
  groups whose rsBumpmapShader stays). Ours showed the AO smooth. Now matches by eye (sheet scratchpad bvtest/layers/
  ao2_crop_cmp.png); ours grainier at 256 spp. Speed not measured (one detailNormal per graph hit with bump/normal maps).
- **Several normal maps per material** (combineNormalMaps): a Bump Blender's normal-map layers (and any under a textured
  weight) are added as tilts (x/z, y/z x strength x weights x mask textures) and encoded as one normal-map graph. Before:
  only the first was used ("only one normal map per material" warning). BV_Test.mb's valve tissue (rsBumpBlender1/2/3) now
  shows Redshift's ripples in the AO layer and the beauty (sheets layers/valve3_cmp.png, beauty_valve3_cmp.png).
- **Post FX panel**: the Denoiser section has an on/off box (= the toolbar's Denoise, kept in sync); Exposure has one
  (text `exposure <stops> on 0|1`; off keeps the value; postfx.cpp reads it, old texts = on).
- **Denoising a finished render runs on the render thread** (RenderSession::denoiseInBackground; status "denoising"; the
  window shows "Denoising..." and a moving progress bar, also while preparing a scene). Before, an AI denoiser froze Maya
  for seconds. While it runs the main thread leaves the renderer alone (busy(): aovPixel, objectAt, marks, Post FX).
- Deployed by the user (not me) to Z:/_SharedResources/Maya/Modules itself (BrianVision.mod + BrianVision folder + BUILD.txt);
  the template Maya.env's MAYA_MODULE_PATH is now %MEDITECH_PATH%/Modules (user's edit, 22:06). New build published to
  C:/build/BrianVision/publish (plugin 2026-11-30 23:25) for the user to copy there.
- Farm test 2026-11-30 (user, with the old build): BrianVision frames were written into Shot00030AB folders that hold
  Redshift frames of the same names (e.g. Tools_Cut_Heart_AO: Redshift 1300-1559 from Oct 9, BrianVision 1560-1599 today).

2026-12-01, session 17 (MAYA-08, RTX 5080; user: "run the frosted bones denoiser test, and look for ways to speed up our renders").
Everything measured on BV_Test.mb at 1920x1080 unless said. GUI not seen by the user. Scratch: scratchpad bvtest/ (frames_render.py =
frames of one layer as the farm renders them, or VARIANTS=<file> lines `name | ENV=.. | bvRenderGlobals attr=.. | node.attr=..`;
frost_test.py = sample counts x every denoiser through bvRenderView; score.py = display-space RMS against a reference with
Arnold's oiiotool; beam_info.py), C:\build\bench (bench.sh <folder with bvrender.exe> = built-in scenes at 720p 1024 spp; base\ =
the build before this session).
- **What the first farm test spent its time on** (Z:\_farm\jobs\20261130-2116*\logs, old build): frosted bones 47 s render a
  frame (4070 Ti S) and 0.3 s scene from the second frame of a packet; heart AO 2.5 s render + 1.3-4.5 s scene; ICE layers ~17 s
  scene on EVERY frame (16 of 31 meshes deform) + 11 s (Rays) / 105-127 s (Reflect) render. The first frame of every 10-frame
  packet: scene open + 25 s first read + the GPU program compile (143 s once per PC per build).
- **Tangents without MikkTSpace** (computeTangents in renderer.cpp): our meshes are already welded, so MikkTSpace's own grouping
  (seconds per million triangles, one thread) isn't needed: per triangle the direction of rising u, per vertex the angle-weighted
  sum in the normal's plane, mirrored and unmirrored triangles summed apart. Against the library on the heart meshes: 99.94-99.995%
  of corners within 1 degree (the rest: degenerate triangles; fans touching at one vertex), signs equal. Heart scene: 9.8 s ->
  0.3 s per read. BV_MIKK=1 = the library, BV_TANGENT_CHECK=1 prints the comparison. (fur.cpp still uses the library.)
- **Meshes that only change shape keep their layout** (KeptMesh::topoKey / sources / cornerVertex, SceneTranslator.cpp): same
  faces, corners, uvs and materials as at the last read -> vertices and uvs kept, points and normals fetched, triangles listed
  again (Maya cuts quads differently as the shape moves, so the triangle list is not part of the key). Welding 1.5 s -> 0.3 s a
  frame; image equal to 2e-7. BV_NO_TOPO_CACHE=1 off. BV_TIMING now prints "Maya meshes: smoothing by Maya / reading arrays /
  welding". **ICE layers: scene 15.9 s -> 5.25 s a frame**; what is left is Maya's own smoothing (generateSmoothMesh, 3.9 s a
  frame for the deforming heart): only our own subdivision (OpenSubdiv stencils kept per layout) would remove it. Not built.
- **Solid objects skip the shadow any-hit program** (Impl::applySolidFlags: instances whose material has no cut-out and no
  transmission get OPTIX_INSTANCE_FLAG_DISABLE_ANYHIT; shadow rays TERMINATE_ON_FIRST_HIT; the nested-glass probe ENFORCE_ANYHIT;
  updateShading rebuilds the top level when a material's solidity changes). Built-in scenes 1-3% faster (basic 6.34 -> 6.26 s,
  materials 7.31 -> 7.08, lights 9.04 -> 8.89, cells 8.96 -> 8.78). BV_NO_SOLID_FLAGS=1 off.
- **Low-discrepancy sampling** (Rng in pathtracer.cu; LaunchParams::patternDims): the first 16 numbers of every camera sample
  come in pairs from the first two Sobol dimensions, Owen-scrambled by hash per pixel, sample order reshuffled per pair (Burley
  2020). Error at equal samples against 8192-spp references (display RMS, 720p): basic -18 / -21% (64 / 256 spp), lights -10 /
  -10%, materials -11 / -9%, textures -12 / -7%, cells -5 / 0%. Time unchanged except cells +5%. 4 or 8 numbers: less gain; 32
  and up: no more gain, cells slower. Furnace and the AOV sum unchanged. BV_SAMPLER=random = as before; BV_PATTERN_DIMS=<n>.
  **It does NOT shorten adaptive renders**: the stop test reads each pixel's raw sample spread, which stratifying doesn't change
  (frosted bones 41.0 vs 40.6 s, heart beauty 62.4 vs 62.3 s, same sample counts); the image is just cleaner at the same time.
  A stop test that knows about the pattern (e.g. comparing half-buffers) is the way to turn it into time. Not built.
- **Cut-outs passed inside the traversal** (LaunchParams::cutoutAnyHit; radiance branch at the top of __anyhit__shadow): built,
  measured, left OFF (BV_CUTOUT_ANYHIT=1 turns it on): ICE_Reflect 104.6 s vs 102.2 s. Lesson: its first version tested the
  probe flag (payload 3) before knowing the ray kind; radiance rays carry a random seed there, so half of them were read as
  probes and glass vanished at random. The furnace test caught it (thin translucent 0.965 -> 0.997).
- **ICE_Reflect is slow because it is noisy**, not because of a pathology: 45,000 glowing thin-glass cards with Fresnel opacity
  (BeamGrid01, primary visibility off) seen in a bumpy coat; the object pixels run to the 1024-sample cap. Transparency depth 2
  made it 3x faster by cutting paths short (wrong picture). Note: that layer overrides redshiftOptions.GIEnabled off, which
  BrianVision does not see (it reads bvRenderGlobals): render-setup overrides on redshiftOptions don't carry over.
- **Adaptive sampling has no scheduling overhead** (suspected, ruled out): frosted bones 444 samples on average takes 41 s while
  a fixed 512 takes 21 s because the frosted pixels (the expensive ones) all run to 1024 and the black background stops at 16.
  BV_BUCKET_POOL=2048: 41.2 -> 39.1 s there (not changed: the heart showed no gain earlier).
- **Frosted bones denoiser test** (frame 1300, progressive, reference 4096 spp = 170 s; display RMS): raw 32 / 64 / 128 / 256 /
  512 spp (1.3 / 2.6 / 5.2 / 10.4 / 20.9 s): 0.045 / 0.037 / 0.030 / 0.024 / 0.019. OptiX: 0.0132 / 0.0123 / 0.0116 / 0.0110 /
  0.0104 (0.02 s). OIDN: 0.0139 / 0.0127 / 0.0119 / 0.0112 / 0.0105 (0.08 s). SCUNet 0.033 .. 0.013 (1.2 s), NAFNet 0.058 ..
  0.020 (0.4 s), NLM 0.041 .. 0.016 (2.2 s, CPU). So OptiX / OIDN on 32 spp beat raw 512 spp; the AI photo denoisers and NLM
  are far behind on render noise. By eye (crop sheet frostden/crop_sheet.png) OIDN at 64 spp is close to the reference,
  slightly softer.
- **Recipes with adaptive sampling + OIDN, frosted bones** (render s / error / change between frames 1300 and 1301 of a still
  subject): 0.01 max 1024 raw (the farm's settings) 41.0 / 0.0178 / 0.0214; same + OIDN 41.1 / 0.0107 / 0.0058; 0.03 max 1024
  28.9 / 0.0119 / 0.0069; 0.03 max 256 9.2 / 0.0121 / 0.0073; 0.05 max 128 4.4 / 0.0130 / 0.0082; 0.1 max 64 1.9 / 0.0141 /
  0.0093. Denoised frames differ less from each other than raw ones, but what is left is low-frequency (can read as boiling):
  to be judged by the user on a played sequence.
- **Same recipes on the heart beauty** (frame 1795, reference 2048 spp = 156 s; render s / error): 0.01 max 1024 raw 59.3 /
  0.0064; + OIDN 59.3 / 0.0051; 0.03 (max 1024 or 256, ~79 samples) 9.7-10.3 / 0.0080; 0.05 max 128 4.1 / 0.0099; 0.1 max 64
  1.6 / 0.0122. By eye (rec_heart/crop_sheet.png): 0.03 softens the fine wrinkles a little, 0.05 more, 0.1 loses them. The
  denoiser's normal guide already holds the bumped normal (checked), so that softening is the denoiser's own.
- Redshift's per-lobe sample counts (more samples for reflection / refraction only): not built, on purpose. Adaptive sampling
  already does the same job per pixel (frosted pixels 1024 samples, background 16); splitting only the first surface's lobe
  would save the camera ray and first shading of each path at most. Not measured.
- Tests: byte-for-byte file comparisons need BV_NO_EXR_INFO=1 (leaves the bv/* header data out); both Maya tests set it.
  Maya smoke test 172 OK, fur_tests 52 OK, maya_fur_test 6 OK, furnace unchanged, light AOVs sum 1.00000.
- Ideas left, by expected gain: (1) own subdivision with kept stencils (3.9 s a frame on deforming meshes); (2) an adaptive
  stop test that sees the pattern's gain; (3) the glowing-card case (emission through stacked see-through cards) summed in
  one pass instead of by chance; (4) 1-channel textures stored as 4 (memory on 8 GB cards).

2026-12-01, session 17 (cont.; user: Post FX per render layer, the panel as the AOV output list, Depth as a pass, pass order).
`mayapy tools/maya_postfx_layers_test.py` (new: the real panel, Qt offscreen, on real Render Setup layers + small renders; 25 OK).
GUI not seen by the user (the panel's new look least of all: offscreen Qt has no fonts and a light theme).
- **Per-layer settings = ordinary Render Setup overrides** of bvRenderGlobals attributes, kept in one collection per layer called
  `bvLayerSettings` (`maya/scripts/brianvision/layer_settings.py`: current_layer, is_claimed, overridden, set_value, release; the
  only file that knows Render Setup, so a C4D-takes version later replaces just it). Checked in mayapy: absolute overrides work for
  the postFx string, the aov_<key> switches and enums; batch renders per layer pick them up (layer A's file has Z, B's not).
  No new node (so no node ID): bvRenderGlobals stays hidden like redshiftOptions; the overrides show in the Render Setup editor.
- Panel top: "Only on layer: <name>" (greyed on the master layer). Ticked: the layer gets its own copy of the Post FX text and
  everything changed in the panel after that (Post FX, disk buttons, denoiser) is an override on that layer (PostFxPanel._set).
  Unticked: changes go to the shared values. Unticking asks, then deletes the layer's collection. The Render View reloads the
  panel when the visible layer changes (checked about once a second). Render Settings' own AOV tab still writes plain values.
- **Pass rows**: box (use), eye (was S), disk = bvRenderGlobals.aov_<key> (the same switch as the AOV tab; turns AOV mode on if it
  was Disable), small up / down arrows. **Pass order = the order of the pass lines in the text** (the GPU already composited in
  that order; parse() now keeps it). Blend **None** (PostBlend::None) = no effect.
- **Depth is a pass row** (key depth, blend None by default): the free depth (normals' 4th value) as a layer, 0 at Near cm .. 1 at
  Far cm and beyond / background, Invert, x tint (kDepthLayer; text depthNear / depthFar / invert; Far 0 = twice the median depth).
  It needs no AOV (postFxNeededPasses leaves depth out, so no AOV-program cost). Test: Multiply + Invert 168.7 -> 78.9, Screen ->
  179.1, None = unchanged.
- **"More AOVs"** replaces "Guides (view only)": Normals, World Position, UV, Motion Vectors, Object ID, the three Cryptomattes,
  Reflection Strength, Refraction Depth / Direction, each with eye + disk. The "render the guide passes" switch is gone (panel
  writes "guides 0"; the Render View's never-set-up default is now "post 1 / render all 1"): an eye on a pass the shown render
  doesn't have adds its key to the optionVar `bvViewAovs` (per user, not in the scene, cleared when the window opens) and renders
  again; the translator adds those passes for Render View renders only (Cryptomatte too).
- Not done: object groups' rows have no disk / reorder (they are settings of the same pass); dragging rows; the AOV tab's lists
  don't know about layers; legacy render layers (not Render Setup) are treated as "no layers".
- 2026-12-01 (later; user saw the panel in Maya: line things up, soloed pass should show its effects, groups in the pass list,
  Redshift-style Depth settings as "AOV settings", no auto re-render). Checked by `tools/maya_postfx_layers_test.py` only.
  * **A pass shown alone is drawn by Post FX with its own settings** (PostFxSettings::solo, not part of the text;
    RenderSession::displayed sets it for the shown AOV when Post FX is on and the panel has a row for it: light passes,
    sss_scatter, diffuse_filter, ao, depth): on black, added plainly (amount, tint, blurs, its object groups), without the
    whole-image effects. A pass that is off or has no line: as rendered. Depth alone = the Depth layer, from the free depth
    (no Depth AOV needed). Other AOVs (normals, IDs...) as before. Test: diffuse alone 75.2, amount 0.25 -> 26.2.
  * **One list**: s["layout"] = ("pass", key) / ("group", id) entries (layout_of); the text's line order is the comp order,
    object groups between the whole-image passes; small arrows move either. "Add Object Group" sits below the list. Group rows
    leave the disk / arrow room empty so columns line up; sections without an on/off box are indented by one box; names and
    blend boxes have fixed widths (NAME_WIDTH / BLEND_WIDTH).
  * **Depth AOV settings as Redshift's** (attribute names from Redshift's Depth AOV node, prefixed): bvRenderGlobals depthMode
    (Z / Z Normalized / Z Normalized Inverted), depthUseCameraNearFar (default on), depthMinDepth, depthMaxDepth,
    depthSetEnvironmentRaysToBlack, depthFilterMode (greyed: ours is the average over the pixel; Min / Max / Centre not built).
    Applied when the Z layer is saved (RenderCommand; mode Z = cm as before; background 1, or 0 inverted / set to black) and to
    the Post FX Depth layer (translator fills the depth pass's depthNear / depthFar / invert / envBlack; the panel does the same
    live in _sync_depth; mode Z = the layer's automatic range). Render Settings > AOV > Depth AOV has them too. The panel's own
    Near / Far / Invert on the Depth row are gone.
  * "AOV Settings" block inside a pass's fold-down (PostFxPanel._aov_settings): Depth (above), Ambient Occlusion (spread, fall
    off, max distance; bright / dark colours stay in Render Settings), Motion Vectors (in More AOVs). Through _set, so they
    follow "Only on layer".
  * **The eye never starts a render.** Status JSON "aovsEmpty" (TranslatedScene::Output::emptyAovs: passes nothing in the scene
    makes); pass names turn grey with "- not rendered" / "- not in scene". The eyed pass (only that one) is in optionVar
    bvViewAovs, so the next render the user starts makes it.
  * Render Settings: AOV lists in a formLayout (two equal columns from the top), Colour Management button in a row layout.
    Not seen in the GUI.
- 2026-12-01 (later still; user saw the panel again: group rows like pass rows, groups start at the top, sliders struck out per
  pass, guides back, black outline in the Depth layer). `tools/maya_postfx_layers_test.py` 40 OK, smoke test 172 OK. GUI not seen.
  * **Object group header = a pass row's columns**: arrow, box (new: group on / off), eye, room where the disk would be, up /
    down, name. Text: `groupoff N` line + the group's pass lines written `on <row and group> own <row>` (the renderer reads
    "on" only; postfx.cpp untouched). A new group goes to the TOP of the list.
  * **Per-pass controls** (post_fx_panel.py DEPTH_BLUR / KEEP_HIGHLIGHTS): Depth Blur only on GI, Refractions, Volume, Depth;
    Keep Highlights only on Specular Lighting, Reflections, Refractions, Depth. A pass without the control has its value set to 0.
  * "AOV Settings" is a fold-down (closed to start) inside the pass's fold-down.
  * **Normals, Depth, Object ID viewable from every render** (Renderer::currentAov falls back to the normal buffer / object-ID
    image when the pass wasn't asked for; panel FREE_GUIDES: never "not rendered", eye asks for nothing). Reflection Strength,
    Refraction Depth / Direction, World Position, UV, Motion Vectors, Cryptomatte still need their eye on + the next render.
  * **Depth outline fixed**: the free depth was averaged over all samples, so a pixel half on the background read as half the
    distance (a near = dark line round every object). kGuides divides by the samples that hit (albedo's 4th value, PostGpuInputs::
    cover); the Depth layer and the saved normalized Z mix object value and background value by coverage. Background = far
    (white; black when inverted or Set Environment Rays to Black), as Redshift. Lens blur / edge-aware read the same depth.
- 2026-12-01 (evening; user: decal normals look off, a no-bump normal pass, Spread, what Keep Highlights / Hold Strength do).
  Panel test 40 OK, smoke 172 OK. GUI not seen by the user. Sheet: scratchpad spread/sheet.png (textures scene, plain / bump /
  spread 20 / both).
  * New AOV `normals_smooth` (AovNormalsSmooth, "Normals (No Bump)", layer NNoBump; AOV programs; More AOVs list): the shading
    normal before bump / normal maps. Follow Bumps asks for it (postFxNeededPasses) and then reads the bumps alone: kBumpRelief =
    bulge of the bumped guide minus bulge of the smooth normals, neighbours only on the same object (PassFx::pureBump; no ring
    average). Without the pass: the old kRelief + ring average. Bevels, plain curves and object edges (decals) no longer count.
  * Spread (PostPass::spread, "Spread px", reflections / specular): only light standing out above its local bell average spreads;
    max filter (by luminance) with a bell falloff, across then down (kBellLine, kSpread), on squeezed values x/(1+x) so HDR glints
    don't reach further than plain highlights; adds max(grown - own, 0); Follow Bumps keeps it off hollows (x clamp(1 + 6 a b, 0,
    1)). Edge Aware = same object only. Strong at 20 px on the very bright textures scene.
  * Relief / spread now applied after the edge-pixel blend in kComposite (they were mixed out at edges before).
  * Decal normals (user's screenshot of a handle with L / R / lock decals; scene not found among recent files): not diagnosed.
    The normal buffer is faced to the camera; a back-wound decal shows its flat geometric normal.
- 2026-12-01 (night; user: see the bump-only result, order spread -> blur -> follow bumps, decal normals on BV_Test.mb's
  handle, do we have Redshift's BRDF / diffuse models). Panel test 43 OK, smoke 172 OK. GUI not seen by the user.
  * **Bump Only (temporary)** in More AOVs (panel key bump_relief): `bvRenderView -aov bump_relief` shows the Normals (No Bump)
    pass as what Follow Bumps reads (RenderSession::setReliefView / reliefFx_, PostFx solo "bump_relief" -> kReliefView: 0.5 x
    clamp(1 + 6 x relief, 0, 2): grey flat, bright tops, black hollows). Its eye asks for normals_smooth. Remove when done.
  * Spread is now added to the pass BEFORE its blur (kAddInto), and Follow Bumps multiplies the blurred result (spread included)
    afterwards: order spread -> blur -> follow bumps (user's request). Sheet: scratchpad spread/sheet2_*.png.
  * BV_Test.mb handle decals (LuxeraRig1 HandleMain, dark-grey rsDarkGrayPlastic pieces polySurface5.001 / 7.001 / 11.001 /
    13.001 / 14.001 "Remeshed"): flat pieces whose stored vertex normals point AGAINST their faces at 16-18% of corners
    (healthy meshes here: 1-5%), no UVs at all, plus an SG bump (rsBumpMap6) that can't do anything without UVs. The odd
    Normals-pass look is the meshes' own normals (scratchpad bvtest/handle.py). Fix is in the mesh (Set to Face / Conform).
  * Redshift classic refl_brdf: Beckmann and GGX built, Ashikhmin-Shirley drawn as GGX (warned). Diffuse Model (Oren-Nayar /
    d'Eon Lambertian Spheres / EON) and diffuse roughness: attributes exist on bvStandardMaterial, NOT built (plain Lambert).

2026-12-01, session 18 (MAYA-08; user: EON + Ashikhmin-Shirley, Architectural / Car Paint / Skin / Shadow Catcher / Toon, test scene
Z:/_PersonalFiles/Matt Peroutka/MayaTests/Maya/scenes/BrianTest_Scene1.mb (never save over it), "Redshift broke"). Furnace as before
except glass skip inside (below), light AOVs sum 1.00000, Maya smoke test (see end). GUI not seen by the user. Scratch: scratchpad
calib2/ (mk.py builds 116 Redshift test scenes: ortho ball r5, 'dir' / 'side' / 'dome' lights; rs_render.ps1 renders them with
Redshift GPU; bv_render.py renders them with BrianVision; cmp.py compares; onfit.py; bench_maya.py), scene1/ (scratch copies).
- **Hypershade bug (ours, all sessions since 4):** `callbacks -clearAllCallbacks -owner brianvision` IGNORES -owner and clears every
  plug-in's hooks (checked in mayapy), so loading our plugin wiped Redshift's Hypershade hooks (its nodes fell into Maya's sections:
  the user's "Redshift broke"). hypershade.py now removes only its own callbacks (removeCallback with the same function objects, kept
  in a sys.modules entry that survives reloads). NEVER use clearAllCallbacks. Needs a Maya restart with the new build.
- **BrianTest_Scene1's missing spheres are the scene, not Redshift**: its Render Setup layer's "AllObjects" collection lists only
  Floor, pSphere1, pCube1; the Car Paint / Architectural / Toon spheres were added later and are only in the legacy layer membership
  (editRenderLayerMembers lists them; Redshift follows the collection and leaves them out). BrianVision follows the legacy
  membership (MFnRenderLayer::inCurrentRenderLayer) and renders them: OPEN, differs from Redshift / Render Setup when they disagree.
- **Hair flag clash fixed (all scenes):** LobeHair was 128 = LobeRsSheen, so every classic RedshiftMaterial was shaded AS HAIR in the
  full programs (any scene with hair, photon caustics or volumes, and now the new materials). LobeHair = 4096.
- Full programs ("kHair") now also run when a material needs: rough diffuse, Ashikhmin-Shirley, a reflection strength curve, full-
  colour metal (flakes) or a shadow catcher (Impl::anyFullShading). prepareClosure / resolveMaterial / specularFresnel are templated
  <kFull>: their new fields are written only there. **Speed lesson**: the closure is passed by address to directLight, so fields
  written in the plain programs cost even if never read (+14-31% measured until the writes went under `if constexpr (kFull)`).
- **EON** (eonBrdf, microfacet.h; Material::diffuseRoughness > 0): matches Redshift's EON exactly (1.000, roughness 0.5 / 1, albedo
  0.8 / 0.2, side light and dome). White furnace 1.002.
- **Classic Oren-Nayar** (orenNayarBrdf; diffuseRoughness < 0): Redshift's "Oren-Nayar" (Standard Material's default model, the
  classic Material's and Architectural's diffuse roughness) is the 1994 simplified ON with sigma = pi x roughness (radians): within
  0.6% under directional, rect and point lights. Redshift's DOME lights it far brighter (0.93 of Lambert at the centre where the
  formula allows 0.56): ours 0.65-0.68 of Redshift under a dome. Not copied (a dome-only exception; ask the user). d'Eon Lambertian
  Spheres ignores roughness in Redshift and is within 3-4% of Lambert: drawn as Lambert. Translator diffuseRoughness(fn, model).
- **Ashikhmin-Shirley** (ashikhminD / ashikhminReflection; Material::ashikhmin / coatAshikhmin, sampled as Beckmann): exponent
  2/alpha^2 - 2, normalised (e+2) (the paper's e+1 read 7% dark at roughness 0.6), f = D / (4 (h.wo) max(n.wo, n.wi)). Within
  0.5% of Redshift at roughness 0.1 / 0.3 / 0.6, dome and light, reflection and coat. Read for classic Material, SubSurfaceScatter,
  Skin, Architectural, Car Paint; bvStandardMaterial.rs_ashikhmin (converter sets it from refl_brdf 2).
- **Reflection strength curves** (Material::specularCurve* / coatCurve*: facing + (edge - facing) (1 - cos)^curve, at the VIEWING
  angle n.wo, not the facet's: Redshift's, measured): Car Paint spec / clear coat, Architectural with BRDF Fresnel off.
- **Architectural** (redshiftArchitectural): diffuse + roughness (ON), reflection (IOR Fresnel locked to refr_ior or own, conductor
  n/k -> metal with the diffuse under it lit by 1 - reflectivity x F, or the curve), base-layer reflection (top -> coat), Refl Is Metal
  = reflection tinted by the diffuse colour (diffuse unchanged), glass WITHOUT rsTransmission (conserves energy: 1.000 in a white dome,
  as Redshift), anisotropy, falloff, cutout, additional colour. Translucency: Redshift renders it as plain glass, so ignored. All 12
  cases within ~1-4% of Redshift (dir light cases: the mirror dot, see below). Not read: AO, hl_vs_refl_balance, refl_hl_only, No Bump.
- **Car Paint** (redshiftCarPaint): measured: layers stack (not added). Base = diffuse x diffuse_weight with the colour blended
  base -> edge by (1 - cos)^edge_color_bias (OpFresnel user curve: within 0.2%); spec layer + clear coat with curves; flakes = metal
  patches (OpFlakes: cubes of flake_scale cm in object space, chance 0.19 x density^2, Material::metalFullColour so they keep the base
  colour). Default paint in a white dome within 1-2% of Redshift; flakes alone ~1.25x. Flake normals / strength / decay not read.
- **Toon** (redshiftToon): no Tonemap = Lambert + GGX highlight (exact, 1.000) + rim: unlit band of rim colour x weight x 0.52 where the
  facing ratio ramps from width + 0.13 softness down to width - 0.03 softness (fitted at width 0.2 / softness 1 only; 2-3%). Tonemaps
  (Redshift's Tonemap Pattern halftones; a Maya ramp there renders BLACK in Redshift) and light lists not read.
- **Matte Shadow Catcher** (redshiftShadowCatcher; LobeShadowCatcher, catcherVisibility in pathtracer.cu, camera hits, full programs):
  background (colour + alpha, or the environment behind with alpha 0) mixed towards the shadow colour / alpha by one light sample's
  transmittance (lights picked as for shading; the dome gives a soft contact shadow). Matches Redshift's colours and alpha closely;
  the dome's contact shadow a bit weaker (floor alpha 0.011 vs 0.016) and grainier. Not read: Catch Diffuse, reflections, AO, ambient,
  emissive, transparency (warned). Other rays see a plain diffuse.
- **Skip Inside Reflections** now lets the light out (c.rsTransmission when inside): Redshift's glass ball reads 1.000 in a white dome;
  furnace "glass skip inside" 0.897 -> 0.963. Inside-glass renders a little slower (+4% on a glass ball: longer paths).
- Skin: already read (session 13); the test scene has none (its SubSurfaceScatter uses preset 5). Shader Switch is in the scene but
  unassigned: not read yet.
- BrianTest_Scene1 (scratch copy with all spheres in the collection, cameraShape1, 960x540) vs Redshift: Car Paint 0.94-0.98, SSS
  ball 0.97, Architectural 0.95, Toon 1.03, floor / background 1.00. Glass cube still differs (older open item).
- Pre-existing, seen today: a 0-angle directional light leaves a tiny bright dot in perfect mirrors (Redshift: none); classic Material
  anisotropy 11-19% darker than Redshift (Beckmann / GGX); roughness-0.1 highlights under a directional light 4-9% brighter.
- Speed: bvrender was 11% / 28% slower (basic / cells) than the 01:14 build: found and fixed next session (the sampling pattern).
- Maya smoke test 172 OK. Published to C:/build/BrianVision/publish.
- mayapy gotcha: a script named copy.py (or any stdlib name) next to itself crashes maya.standalone.initialize.

2026-12-02, session 18 (cont.; user: curves rendered from object settings, Redshift Skin on a curve to match, set overrides off by
default, find the slowdown). GUI not seen by the user. Scratch: scratchpad scene1/ (scene1_skin.mb = scratch copy with rsSkin1
plugged into rsCurveSet1.shader; curve_test.py headless set / curve checks, all OK).
- **The slowdown found and fixed**: session 17's low-discrepancy pattern drew the first 16 numbers of every camera sample through
  Rng::next(): the Sobol + 3 Owen scrambles written out at every one of the dozens of call sites (and 6 words of Rng state carried
  everywhere) cost every render 9-28% (cells 11.2 s vs 8.6 s before it). Tried and dropped, all slower: the work in a __noinline__
  function taking the Rng by reference (~2x: Rng forced into memory), one taking plain values (~2x: a call at every site), a cheap
  R2 lattice (still +5-8% and NO noise gain: -5 / +6 / +3%), a CPU-made Sobol table read per draw (+20%). Now: Rng is one hash
  again; patternPair() (the Owen-scrambled Sobol) gives only the pixel and lens positions, once per sample. bvrender 1280x720 1024
  spp: basic 5.73 / materials 6.50 / lights 8.05 / cells 8.59 s vs the 01:14 build 5.98 / 6.77 / 8.39 / 8.68 s. Noise at 64 spp vs
  plain random: 0 to -1% (the 16-number pattern gave -10..-18% at a fixed sample count but, as session 17 found, no time saved
  with adaptive sampling, the default for finals). BV_SAMPLER=random still turns the pattern off.
  **Lesson**: anything added to Rng::next() is paid at every draw site; never put per-draw work there.
- **Curves as geometry** (curve() / curveMesh() in SceneTranslator.cpp): NURBS curves render when they are in a Redshift Curve Set
  (now also its `shader` slot: Redshift's way to give a curve set a material; rsHairShader / bvHairShader still read), in a
  bvObjectSettings set with the new Curves section on (curveOverride, curveRender, mode Ribbon / Thick, width, sampleRate,
  curveSides, curveCaps, shader message; Redshift's names where it has them; nearest set wins over Redshift's), or with
  bvRenderCurve. A hair material (or none: default hair) -> OptiX round strands as before; any other material -> a mesh made here:
  Thick = round tube (parallel-transport frames, the twist of a closed curve spread along it, caps on open ends, uvs u along /
  v around), Ribbon = a strip across the view (camera at translate time; turns stale if only the camera moves in IPR). Built in the
  curve's object space, placed by its world matrix. Segments: Sample Rate per span AND at least one per half radius (40 segments on
  a 39 cm ring showed bands). **Redshift's Width is the RADIUS in world cm** (measured: Thick width 1 = 2 cm thick, independent of
  the curve's scale 6.26); ours the same (bvRenderCurve's bvCurveWidth keeps its old meaning, the width across). Sides default 32
  (16 showed faint bands under subsurface).
- **BrianTest_Scene1 ring** (nurbsCircle1, Redshift Curve Set Thick width 1, RedshiftSkin): in the user's file the Skin is NOT plugged
  in (Redshift logs "Invalid material being set for mesh 'rsCurveSet1'! Using the RED material." and draws it red). Plug
  rsSkin1.message into rsCurveSet1.shader. With that (scratch copy): ring thickness equal to the pixel, whole ring 1.01 / 1.01 /
  1.01 of Redshift (front 1.07-1.09, lit top 0.96-0.97).
- Maya smoke test 172 OK; published. Pixel / lens pattern still draws (and drops) the four stream numbers it replaced: skipping them
  lined the Material Blender pick up with another choice (25% blend read 66%).
- bvObjectSettings made by BrianVision > Object Settings > Create start with every override off (set by bvCreateObjectSettings, not as
  attribute defaults: sets saved earlier keep their overrides). The user's bvObjectSettings2 (pSphere3) has Matte on, alpha 0:
  Matte isn't behind an override switch, so that sphere is a hole in our renders (Redshift ignores our sets).

2026-12-02, session 18 (cont. 2; user: curve sides faceted; our own nodes for every Redshift node we read; Store To AOV x3;
UV Projection; start a particle-instancing set for Alembic points). Maya smoke test 184 OK (12 new node types), furnace
unchanged, light AOVs sum 1.00000. GUI not seen by the user (AE layouts only checked to parse). Scratch: scratchpad scene1/
nodes_test.py (twins render pixel-identical to Redshift's, store passes, UV projection, flakes, shader switch: all OK),
curve_test.py (all OK).
- Curve tubes: Sides is now a minimum (default 8); sides and segments follow the tube's size on screen (edges ~3 px, as
  Redshift's 4 px tessellation; pixelsPerCmAt1cm_ at the curve's nearest point). The skin ring is smooth now.
- **Node IDs claimed 2026-12-02** (NODE_IDS.csv, 0x00143507-12): bvSkin, bvCarPaint, bvArchitectural, bvToonMaterial,
  bvMatteShadowCatcher, bvSubSurfaceScatter, bvStoreColorToAOV, bvStoreScalarToAOV, bvStoreIntegerToAOV, bvUVProjection, bvFlakes,
  bvShaderSwitch (all in ShaderNodes.cpp g_types). (NODE_IDS.csv also shows the user's Alembic points node: abcPointsShape
  0x00143503, AbcImport.mll upgrade.)
- **Twins**: attribute tables generated from the installed Redshift by `mayapy tools/make_redshift_twin_tables.py` ->
  maya/src/RedshiftTwinTables.h (names, defaults, enums, ranges; bump inputs as K::Vector; new AttrKind::Float3 = children 0/1/2);
  AE templates by `python -I tools/make_twin_ae_templates.py` from Redshift's AE templates (same sections and labels; our bump
  control). The translator reads twin and Redshift node through the same function (dispatch by `kind`, the type minus its
  bv / Redshift prefix). Converter: Redshift Skin and SubSurfaceScatter now become their exact twins (no longer an approximating
  Standard Material); Store To AOV lists -> our 8 fixed slots (_store_aov). Icons: make_node_icons.py entries.
- **Store Color / Scalar / Integer To AOV**: material plugged into beauty_input passes through; each named value goes to a custom
  pass. Scene::customAovs (names, at most 8), Material::aovStores; AovCustom0..7 (AovCount 30; aovMask still fits 32 bits;
  bv::customAovId / kMaxCustomAovs for the Maya side); saved under the scene's names (AovImage::name / layer()). On whenever the
  scene has store nodes and AOVs are on (finishCustomAovs); no aov_custom switches on bvRenderGlobals. GPU: written by the graph
  closest hit at the camera's first hit (HitShading::pixel), atomicAdd into the pass. Materials with stores use their own closest
  hits (__closesthit__*Stores, runHitGraphs<kStores>) so the ordinary graph programs keep their old loop. **Speed lesson**: a
  second runGraph call site in runHitGraphs cost node-graph renders 18%; folded into the one loop it was still 4-6%: hence the
  separate programs. Integer passes are averaged over the pixel like any AOV (warned).
- **UV Projection** (OpUvProjection + OpSetUv mode 5: planar / spherical / cylindrical / ball / cubic, world or object space,
  coord scale / rotate / offset, angle u / v, uv scale / offset / rotate; the compiler adds the step for the nodes feeding Color).
  Reference Object space read as object (warned). Not compared with Redshift.
- **Flakes** (Redshift's Flakes and bvFlakes): OpFlakes mode i1 = 1 gives a tangent-space normal map (cells 0.05 cm / In Scale,
  density, flake size, randomize = tilt; world / object / uv space). Its scale and look are NOT measured against Redshift.
- **Shader Switch**: Selector + Selector Offset picks shader0..9, else Default; a connected selector (per-object user data) isn't
  read yet (warned).
- **Particle instancing set** (bvObjectSettings "Particle Instancing", no longer greyed): Alembic point clouds (abcPointsShape:
  reads its outInstanceData = position, rotation in degrees, scale, objectIndex, visibility, velocity + passed-through attributes)
  in a set with Override Particle Instancing on render as Spheres (radius = the points' scale x Radius Scale, else Radius), Points
  (Radius x Radius Scale) or Instanced Objects (new multi message attribute instanceObjects; objectIndex picks one; a group keeps its
  children's layout; colour Cd / color / rgbPP carried as per-copy user data; copies share geometry through copies_). Sphere mode
  makes every point attribute readable by attribute / user-data nodes; velocity -> motion. Material: the set's Material slot
  (shader, shared with curves). NOT tested: the user's AbcImport plugin isn't installed on MAYA-08 (user will hook up a scene).
  A Maya instancer fed by abcPointsShape already rendered through the existing instancer reader.
- Speed: plain scenes unchanged (basic / materials / cells 0.97-1.00 of the 01:14 build). The `nodes` scene is ~5% slower than
  the 01:14 build (19.2 vs 18.3 s); ruled out: the store code, stack sizes, the graph loop's shape, the UV projection code. Possibly
  session 17's "shader nodes see the bumped surface" (runHitGraphs runs detailNormal first). Open.

2026-12-06 (user: FarmerJoe now manages every PC's Maya environment; dev paths via dev.env; publish as a module).
- FarmerJoe rewrites Documents\maya\<version>\Maya.env every few minutes and hands plug-ins out as Maya modules
  (%LOCALAPPDATA%\FarmerJoe\maya\mods\<version>\*.mod, first on MAYA_MODULE_PATH). Never edit Maya.env. A developer's own
  extras: Documents\maya\dev.env (all versions) / Documents\maya\2026\dev.env (KEY = value; path lists appended after the
  farm's; merged within seconds, this PC only). The rules are in FarmerJoe's farmerjoe/modules.py (maya_note). The team
  Maya.env template moved to the MayaScripts git repo (Z:\_SharedResources\Maya\maya2026.env; never edit Z: directly).
- MAYA-08: Documents\maya\2026\dev.env = MAYA_MODULE_PATH = C:/build/BrianVision/maya (the dev build's module; the line
  FarmerJoe's first rewrite on 12-04 had dropped).
- tools/publish_module.py: .mod line now `+ MAYAVERSION:2026 PLATFORM:win64 BrianVision 0.1.<build yyyymmddhhmm> ./BrianVision`
  (version = build date, shown by moduleInfo); `--zip` also writes C:uild\BrianVision\BrianVision-module-<date>.zip with one
  top folder (FarmerJoe unpacks that). Checked with FarmerJoe's own mod_text(): it makes the path absolute correctly. For the
  farm: Admin > Plugins > Maya > "Module or plug-in", kind ".mod file", the publish folder or the zip; leave MAYA-08 out of that
  item (else the farm copy, first on MAYA_MODULE_PATH, shadows the dev build).

2026-12-08, session 19 (BobOfAction, RTX 4080; user: images don't match Redshift, fix my fur, start the hair node: a set that
adds it to objects below, UDIM / texture maps, match Redshift's fur). Nothing committed. GUI not seen by the user. Scratch:
scratchpad scene1/ (s1_look.py, s1_bv.py render a scene headless, s1_fix.py), geofur/ (calibration scenes + measuring scripts).
- **This PC's build was from 11-29** (sessions 15-18 were built on MAYA-08 only); the user's open Maya ran it. Rebuilt here.
  Maya loads C:/build/BrianVision/maya directly on this PC (no dev.env); restart Maya after a build (the .mll is renamed aside).
- **Redshift renders here on the GPU**: Render.exe -r redshift with MAYA_MODULE_PATH=%LOCALAPPDATA%\FarmerJoe\maya\mods\2026 (MAYA-08: C:\ProgramData\FarmerJoe\maya\mods\2026) (else
  "Cannot open renderer description file"). DWAA EXRs / IFFs: Arnold's oiiotool (C:\Program Files\Autodesk\Arnold\Maya2026\bin).
  Gotchas: Maya scenes already have cameras front/side/top: a new camera named so becomes front1 (use the name cmds.camera
  returns); Redshift draws curves as camera-facing strips (a hair pointing at the lens is invisible); a mayapy script named like a
  stdlib module (inspect.py) crashes standalone.initialize.
- **BrianTest_Scene1 fixed and saved** (user asked; backup BrianTest_Scene1.before-fur-fix-20261208.mb next to it): its
  RedshiftGeoFur (rsGeoFur2) sat outside |Scene, and the rs_Beauty layer's collection holds only |Scene, so Redshift silently
  dropped the fur. Moved into |Scene (world matrix kept). bvObjectSettings2 Matte turned off (made pSphere3 / pSphere6 holes in BV
  only). Headless save lost only the saved panel layout (uiConfigurationScriptNode); every node / connection checked identical.
  Batch renders of that scene start at frame 1.25 (the user looks at 1100).
- **RedshiftGeoFur read** (SceneTranslator geoFur(), bvmaya::geoFurSettings in FurNode.cpp): Redshift's Link puts an instance of
  the mesh under the fur transform and connects mesh.message -> mesh_object_con; the fur is in that transform's space; its material
  is the shading group of the mesh instance under the fur transform (measured); that instance isn't rendered as a surface
  (isGeoFurMeshInstance). Measured mapping (Redshift GPU, ortho cameras, emissive hair): grows along the normal with no comb map;
  density per cm^2 of the mesh's OWN surface (scaled objects scale the fur); thickness = RADIUS; taper thins near the end (t^4);
  droop from gravity x bend (our gravity 0.069 (g b)^0.7); length variation both ways; direction variation tilt ~ var x 90 deg x
  sqrt(rnd); curl radius 0.0128 curl L^2 at ~0.3 turns / cm. Not measured / not read: density variation (+scale), thickness /
  bend / curl variation meaning, the texture maps (warned), LOD, deformation blur of GeoFur. New FurParams (default off, bvFur
  unchanged): tiltVariation, lengthVarianceBothWays, thicknessVariance, gravityVariance, taperPower, rootOffset, densityNoise(+Scale);
  .fur.json keys of the same names. Scene1: 4886 hairs, BV 3.7 s vs Redshift 24 s (960x540); shape matches; colour differs: the
  classic RedshiftHair shader is still an approximation (ours greyer, Redshift orange).
- **UDIM fur maps** (by ChatGPT / Codex, reviewed; branch codex/brianvision-011-udim, copied into main's working tree): <UDIM> /
  <udim> in groom / style / colour map paths, tiles 1001-1999, clamped per tile, missing tile = missing map. fur_tests 63 OK.
  bvFur's resolveMap resolves a project-relative <UDIM> path through tile 1001 (only compiled; no Maya test with tile files).
- Not built yet: the fur SET (fur on every mesh in a set and below). HQ card 011 merged into 008 (user).
- BrianTest_Scene1 now also has (user asked, saved; backup .before-hair3-20261208.mb): XGen Interactive Groom xgenGroom on pSphere3
  (RedshiftPrincipledHair xgenHair, under |Scene) and bvFur on pSphere1 with the spec test maps (project sourceimages/bvFur).
  All three render in BV; shapes match Redshift; colours don't: Principled Hair ours red-brown vs Redshift olive-gold, classic Hair
  ours grey vs orange. Asked on 008 whether to queue matching. HQ is delegate-only (Codex / Gemini) until 2026-12-10 22:00.

2026-12-14, session 20 (MAYA-08; user: pulled Codex's merges, rebuilt; questions on Clip Geo and bvDistance; feature asks). GUI not seen by
the user. Scratch: scratchpad new_features_check.py (mayapy; all 10 checks pass). maya_clip_geo_test.py and maya_distance_test.py pass.
- **Clip Geo cut faces now take the CUTTER's material** (bvClipGeo.capMaterial "Cut Faces Use": 0 Cutter's Material (default), 1
  Receiver's Material, which was the only behaviour before). Nearest cutter's own per-face shading group (ClipGeometry.cpp
  transferCutMaterials). Cut faces get their own material COPIES (slots appended to sgs from Result::capSlotStart), so they are
  separate instances. Arnold aiClipGeo rules keep the receiver's material. Cut faces' UVs: what Maya's boolean carries, else planar.
- **Edge Radius rounds only the cut edge** now (it rounded every hard edge of the receiver, shading only): OpRoundCorners mode i1 = 2,
  f2..f4 = the cut object's instance range, cut-face pieces last; a hit is rounded only if a ray within the radius found a piece from
  the other side of the cut (cut face vs original surface). Falls back to the old whole-object rounding when the pieces aren't in one
  run (default material created later, instancer copies). Relies on instance index = OptiX instanceId (renderer.cpp).
- **Edge Radius works with normal maps** (was skipped on any material with one): new op OpNormalTilt lays the material's tangent-space
  map (strength, flip Y) over the rounded world normal along dpdu / dpdv. Height bumps were already kept. NOT solved: displacement
  and subdivision on cut objects (cut meshes are read at subdivision level 0 and cut before displacement; the cut faces don't share
  the receiver's displacement, so displacing would crack the rim). Shading-only rounding (silhouette stays sharp).
- **bvDistance**: outAlpha (own graph node per output, f6 = 2); Falloff curve (new AttrKind::Curve, value 1 solid .. 0 empty across
  Near .. Far; colours / gradient follow it; postConstructor replaces Maya's one flat default key with a 1 -> 0 line); Noise Breakup
  (None / Falloff Only / All) + Breakup Noise (colour input, .x used) / Amount / Softness, on outAlpha only: Falloff Only erodes by
  threshold (amount - n (1 - s)) / s (solid stays solid, empty stays empty); All also cuts holes where noise < amount / 2. Colours
  are NOT broken up. Target sets made from the AE are bvDistanceSet#; demo scene renamed (bvDistance1, bvDistanceSet1).
  Any material can use the node (no special receiving shader).
- Particles: a material assigned straight to a Maya particle / nParticle shape renders (checked, no set needed); Alembic points take no
  shading group, so they need the set's Particle Material. Object Settings AE: Particle Material / Curve Material moved to the top of
  their sections; labels shortened (Default Radius (cm), Ring Thickness) because the AE cut them off. Maya smoke test 184 OK.
- **Render-time Clip Geo** (user: "do the render-time clipping so displacement works", as an option, default on; then "make cut
  faces cast shadows too and fix the light leak"). bvClipGeo.clipMode "Render Time" (default, also for scenes saved before) /
  "Cut the Mesh" (Maya's boolean, as before; Arnold aiClipGeo rules stay mesh cut). Render time: receivers render whole
  (subdivision, displacement, bump as usual); cutters are read last (finishClip) as ordinary objects (their own visibility
  settings, their displacement off). Everything is decided in __anyhit__shadow for EVERY kind of ray (camera, bounce, shadow, AO,
  node-graph, SSS probes, photons), behind one `if (params.clipInfo)` -> __noinline__ clipAnyHit: a receiver hit inside one of
  its cutters is ignored; a cutter hit is kept only inside a receiver it cuts (the cut face) and not inside another cutter of that
  receiver. "Inside" = odd count of a software ray (clipInside) against a stackless triangle tree (bv/distance_tree.h, moved from
  maya/src): cutters' trees built by the translator from the mesh as rendered (smoothed too), receivers' trees built by the
  renderer from the meshes AFTER displacement (meshPtrs in setScene; world space, one tree per receiver bit). LaunchParams
  clipInfo (per instance: receiver bit, cutters cutting it / for a cutter the other cutters, receivers it caps, cutter index + 1),
  clipTable, clipTrees, clipReceiverTrees. Receivers and cutters lose the solid flag; traceInto / traceClosest / traceBlocked turn
  any-hit on when clipInfo is set. SSS: sameBody() lets a walk leave through its receiver's cut faces (and any cut face of that
  receiver). Cut faces: the cutter's material or the receiver's (a cutter copy per receiver). Edge Radius: OpRoundCorners i1 = 3.
  Max 32 cutters / receivers. Limits: cutters' motion blur ignored; a non-closed receiver warns; each cut-face hit walks the
  receiver's whole tree (cost grows with receiver size; not measured on a big mesh).
  Checks: scratchpad clip_rt_check.py 15 OK (hollow shows the cutter / receiver material, render time vs mesh cut 0.003 apart,
  light reaches the floor through a hole, hole stays cut on a subdivided + displaced plate, displacement raises the top; two
  pockets with a thin wall and a low light: render time = mesh cut, near-wall floor 0.035 vs 0.46 lit; control with the cut faces'
  shadows off: 0.387 = the leak); clip_sss_check.py: SSS block with two pockets vs ONE modelled mesh (polyCBoolOp, one material):
  1.000 / 0.999 / 1.000. ("Cut the Mesh" mode is not a fair SSS reference: its cut faces are separate pieces and a walk only
  exits through its own piece, so it leaks / differs: 0.64-0.87 there.) tools/maya_clip_geo_test.py passes in render-time mode.
  renders/clip-geo-render-time-vs-mesh-cut_2026-12-14.png, renders/clip-geo-cut-face-shadows_2026-12-14.png (render time / mesh
  cut / control). Speed, back to back against the committed build, order alternated (5080 with ~10 GB held by other apps):
  basic 7.53 / 7.56 s, materials 8.17 / 8.10, lights 10.44 / 10.14, cells 9.60 / 9.54 (base / new); pictures equal to 3e-4.
  Lesson: the clip code written inline in __anyhit__shadow made materials 5% slower; one __noinline__ call behind
  `if (params.clipInfo)` costs nothing. Maya smoke test 184 OK. GUI not seen by the user.
- **Add Shader + Particle Info** (user: additive, a bit see-through glowing particle dots "pop"; Cycles-style nodes). IDs claimed
  2026-12-14: bvAddShader 0x00143515, bvParticleInfo 0x00143516. Also recorded bvDistance 0x00143513 / bvClipGeo 0x00143514 in
  NODE_IDS.csv: in code since the Codex merge (498d514) but still listed Free there.
  * bvAddShader (Shader 1, Shader 2 = materials' outColor; See-Through 0..1 = that much of what is behind added on top): drawn as an
    additive material blender (+ a made opacity-0 material for See-Through). Shadows: Material::blendShadowOpacity = 1 - the parts'
    see-through amounts (shadow rays otherwise see the blender's base). Glow dots: Shader 1 = emission-only material, See-Through 1.
  * **Fix (all Material Blenders)**: throughput x blendScale now BEFORE the opacity pass-through in the path loop (the photon loop
    already had it): samples that passed a see-through pick weren't weighted, so what showed through came out too dark.
    blendPick counts an untextured see-through material as fairly bright (0.8).
  * bvParticleInfo outputs: outIndex (id), outRandom (hash of the id: stays with the particle), outAge, outLifetime,
    outAgeNormalized (Lifetime When Missing for particles without one), outSize (cm, world), outVelocity (cm/s world, alpha =
    speed), outSpeed, outColor (rgbPP / Cd / color), outOpacity (opacityPP...), outPosition (world; children R/G/B). OpParticleInfo
    reads four packed records (BV_PARTICLE_INFO_A/V/C/P in shader_ops.h) like OpAttribute (4 of the 8 attribute slots), filled
    only when the scene has a bvParticleInfo (particleInfo_): Maya particles / nParticles (particleIds, age, lifespanPP /
    finalLifespanPP), Alembic points in a Particle Instancing set (sphere / point / sprite modes, and Instanced Objects copies),
    Maya instancer copies (inputPoints: the particle shape itself when that is the source, else the array data, e.g. MASH).
    Not a particle: index 0, random per object, colour white.
  * Checks (scratchpad addpi_check.py, 16 OK): add over an emissive floor = floor x see-through + emission (1 / 0.5 / 0), two
    shaders + see-through, shadows pass at see-through 1 and block at 0; on Maya particles colour = rgbPP, index = id, size =
    radiusPP, random per particle and stable, world position; instancer copies get the rgbPP. NOT tested: age / lifetime on a
    running sim, MASH, Alembic points (AbcImport not on MAYA-08). Speed of the moved multiply not measured.
- **Object Settings material slots fixed** (user: Particle Material "lets me type a string but never connects"): Maya draws a
  message attribute as a dead text box. Particle Material / Curve Material now a slot control (bvAEMaterialSlotNew in
  bvAEHelpers.mel: what is plugged in, Use Selected = the selected material, its shading group's or an object's, > go, x unplug;
  brianvision/ae.py material_from_selection), Instance Objects a list in objectIndex order (Set from Selection / Add Selected /
  Clear). Checked in mayapy (scratchpad slot_check.py); layout not seen.
- **Edge Radius in Render Time mode was nearly invisible** (user: "can't see round corners"): the probe summed the cutter's own
  outward normal for cut faces (pointing into the receiver's material), which cancelled the receiver's: rim 0.018 before. Now a
  cutter hit's normal is turned round in mode 3, and far sides of thin walls (normal against the surface's, dot < -0.5) are left
  out (they smudged the block's front face under the bowl at 1 cm). Seen on renders/bv-clip/Clip Geo.ma: 0.21 cm (its setting, on a
  6 cm block) = a thin highlight on the cut rim; 1 cm = a clear roll. Shading only: the silhouette stays sharp.
- **A texture / utility plugged straight into a shading group** (noise -> SG.surfaceShader) now glows its colour like a Surface
  Shader, no warning (isMaterialType: classification shader/surface|volume|displacement; else graphNode of outColor / out...).
  Before: "UNSUPPORTED ... doesn't know this material". Maya noise's own "similar, not identical" note stays.
- Asked next by the user: as many of Redshift Maxon Noise's types as possible (its AE list: Box, Blistered Turbulence, Buya, Cell,
  Cranal, Dents, Displaced Turbulence, FBM, Hama, Luka, Mod, Naki, Noise, Nutous, Ober, Pezo, Poxo, Sema, Stupl, Turbulence, VL,
  Wavy Turbulence, Cell / Displaced Voronoi, Sparse Convolution, Voronoi 1-3, Zada, Fire, Electric, Gaseous, Ridged Multifractal)
  plus Mandelbrot and others. The user's AE NoiseLab (E:\Dropbox\Art_Misc\scripts\AfterEffects\DEV\Plugins\BriansEffects\effects\
  NoiseLab\NoiseCore.h: perlin, simplex, value, blocky, cell F1/F2, crackle, voronoi, waves; fbm / turbulence / ridged / hybrid)
  is a source. Built: see "Procedural noise nodes" below.
- Build gotcha seen today: after the Z: clock-skew re-run, an orphaned cl.exe (parent MSBuild gone) sat idle for 30 min; kill it
  and build again.
- **Particles from C4D Alembic + Object Settings slots** (user: Particle Info colour didn't reach the particles; slot should take
  the shading group): point attribute names are matched case-insensitively (C4D writes "Color", "Age", "Lifetime"). The
  Particle / Curve Material slots now hold a SHADING GROUP: Use Selected or dropping a material plugs in its SG (made if
  missing); a shading group or an object gives its SG (ae.py shading_group_of / connect_shading_group, bvAEHelpers.mel
  bvAESlotDrop). Drag-drop not tried in the GUI. Add Shader See-Through default now 1. The user's IonParticles looked grey
  because in a fresh headless Maya 99% of its rgbPP values are black (no sim run-up): read and uploaded correctly.
- **Procedural noise nodes** (IDs claimed 2026-12-14: bvMaxonNoise 0x00143517 (renamed bvNoise 2026-12-15), bvNoiseLab 0x00143518, bvTissue 0x00143519,
  bvSurfacePattern 0x0014351A). GPU code in core/device/procedural.h (included by shader_graph.h); two new ops: OpCoord (the
  point: object / uv / world, pre-offset f9-11, scale, rotation in turns, offset) and OpPattern (i0 = PatternKind, colour 1 ..
  colour 2 by the value; shader_ops.h lists each kind's settings order). OpNoise can take its point from an input
  (NoiseFromInput) and Maxon types (NoiseMaxon + Redshift's number).
  * bvMaxonNoise = twin of Redshift Maxon Noise (table from make_redshift_twin_tables.py; converter maps it). Both read by one
    translator branch (kind "MaxonNoise"): all 33 types. Box / Noise / FBM / Turbulence / Ridged keep the looks fitted to
    Redshift before; the rest are BrianVision lookalikes written from the type names (cells, voronoi, sparse convolution, fire,
    electric, gaseous, wavy / displaced turbulence...): NOT compared with Redshift renders.
  * bvNoiseLab: the user's AE NoiseLab kinds (Perlin, Simplex, Value, Blocky, Cells F1/F2, Crackle, Voronoi, Waves) + Marble,
    Wood, fractal layering (Basic / FBM / Turbulence / Ridged / Hybrid), warp, bands / sine / steps shaping; escape-time
    fractals Mandelbrot, Julia, Burning Ship, Tricorn, Multibrot (smooth escape count; in UV one tile = -1.5..1.5, Zoom / Centre).
  * bvTissue / bvSurfacePattern: Michelangelo's pattern kinds. `python -I tools/import_michelangelo_kinds.py` copies its
    NodeKindsShared.h (E:/Dropbox/Art_Misc/scripts/Programs/SculptPainterNodeNetwork/core/scene) into
    core/device/michelangelo_kinds.h (namespace mk, generated: re-run after Michelangelo changes them). Tissue: muscle, muscle
    ends, tendon, fat, fascia, vessels, bone, suture, fibres (fibres run along object Y; on a flat XZ plane Muscle Ends is
    all "inside"). Surface: weave, knit, scales, stripes, tiles, shape, scratches, swirl. Each type's settings are attributes
    named <kind>Name; the AE greys the other types' (bvAEDimPatternKinds).
  * Checked: scratchpad noise/noise_sheet.py renders every type of all four nodes (66 renders, all show a pattern; sheets
    noise/sheet_*.png). Look of each against Michelangelo itself NOT compared.
    Redshift's Maxon Noise and bvMaxonNoise render identically (types 1, 5, 13). Speed A/B against the same build without
    the new GPU code (5080, 720p, 1024 spp, two rounds): basic 7.47 / 7.48 s, materials 8.38 / 8.39 s, nodes 22.1 / 21.9 s.
    Maya smoke test 184 OK, addpi_check 16 OK, clip_rt_check 15 OK, slot_check 10 OK (now expects the shading group).

2026-12-15, session 21 (MAYA-08; user: rename, Node Editor clean-up, Material Viewer look for every material, noises "empty").
GUI not seen by the user.
- **bvMaxonNoise is now bvNoise** (same ID 0x00143517, so .mb files saved with it still load; .ma files name the old type).
  The old bvNoise (Redshift Noise twin, 0x001434E8) is removed and its ID marked Retired in NODE_IDS.csv (never reuse it).
  Translator: stripPrefix maps bvNoise to kind "MaxonNoise"; Redshift's own RedshiftNoise is still read (kind "Noise") but the
  converter no longer converts it (no twin now). Icon: the old wavy-lines glyph.
- **Texture swatches were always a plain grey ball** (every BrianVision texture / utility node, since session 4): the swatch
  read what FEEDS the node's output instead of the node itself. Translator::outputTexture; a texture's swatch now glows its
  colours on the ball (like a texture plugged straight into a shading group). That was the user's "Cell / Buya noise renders
  empty": the noises themselves render (all 33 Maxon types, plain renders and IPR updates, scratchpad iprnoise/ipr.py).
- **Node Editor layouts** (maya/scripts/NETemplates/NE<node>Template.xml, 48 nodes; `mayapy tools/make_node_editor_templates.py`
  regenerates them after attribute changes): outputs, then the inputs one plugs into (colours, alpha / opacity, weights,
  roughness, bump, shader slots) in the Attribute Editor's order, plus whatever Redshift's own NE layout lists for a twin.
  Shown in the Node Editor's Custom view (key 4 on a node). The .mod files (CMake + publish_module.py) add
  `MAYA_CUSTOM_TEMPLATE_PATH +:= scripts/NETemplates` (Maya reads NE layouts only from there and its own folder).
- **Viewport / Material Viewer (Hardware) look of every material** (maya/src/ViewportLook.cpp, MaterialViewOverride; replaces
  StandardMaterialOverride): Maya's mayaOpenPBRSurface fragment, values read per material type (Standard, classic Redshift
  Material, Architectural, Car Paint, Skin, SSS, Toon, Shadow Catcher, Incandescent, Hair; blender = base mixed with layers by
  mask value (texture-driven mask = 0.5), Shader Switch = picked slot, Store To AOV / Sprite = their input, Add Shader = sum).
  Colours that map one to one stay real connections (kDirect: Maya file textures show); BrianVision's own textures show their
  plain colour. Materials carry drawdb/shader/surface/bvMaterialView (bvStandardMaterial keeps its own drawdb). **Bug fixed:**
  the viewport shader divides emission luminance by 1000, so bvStandardMaterial's glow never showed in the viewport (now
  emission_weight x 1000). Nothing here runs during renders. NOT checked at all: VP2 doesn't run in mayapy.
- Redshift "Rendering time ... 2 device(s)" lines when the user opens BrianTest_Particles.mb: every Redshift node and
  redshiftOptions setting is identical to the backup from before we worked on it (scratchpad rsdiff/dump.py); only the saved
  window layout differs. So those are Redshift's own swatch / Material Viewer renders for panels that open with the scene.
- 2026-12-15 (later; user: our shaders straight into an SG turn green in the viewport, bvNoise empty in the Material Viewer,
  IPR froze on an SG drag-drop, fractals look tiny, Faux Volume shows the insides). Maya smoke test 184 OK. GUI not seen.
  * **Textures / utilities in the viewport** (TextureViewOverride in ViewportLook.cpp, drawdb/shader/texture/2d/bvTextureView on
    the 19 table nodes with outColor): Maya's own colorConstant fragment (bin/ShadeFragment, loaded if missing) with one flat
    colour: average of color1 / color2 (followed through upstream bv nodes), Faux Volume 0.6 x colour, else the node's main
    colour. Not run: VP2 doesn't run in mayapy.
  * **IPR**: -update does nothing while the render thread is still uploading the last full update (the changes wait), so a
    drag-drop's several changes no longer freeze Maya behind the upload. The kept-mesh key now holds which slots share a
    material, not which materials: a new material / shading group on an object reuses its read + smoothed geometry. Not timed.
  * **Fractals** (bvNoiseLab): Growth (f10; set grows from its centre, iterations x sqrt(growth)), Fractal Size (cm; the whole
    set's width in object / world space, default 20: it was 3 cm), and in object / world space the fractal lies across the axis
    the surface faces most (f11; it read x, y only, so on a floor it was stripes). Checked by renders (scratchpad frac/).
  * **Faux Volume**: Inside = Solid (Fill Hollows) (default; f6: length to the LAST way out along the ray, up to 16 rays, kept
    in the op's output register) or Up to the First Way Out (as before); Blur Inside (f5: way in tipped within a cone per
    sample). bvrender fauxvolume: BV_FAUX_SOLID / BV_FAUX_BLUR; overlapping parts no longer show (0.84 -> 0.96 s, 960x540 128).
- 2026-12-15 (evening; user: open-hole Clip Geo, see bvNoise in the Material Viewer, a nicer placement manipulator for UV
  Projection / Tri-Planar, a noise in an SG renders nothing without lights). Maya smoke test 184 OK, clip_rt_check 15 OK,
  scratchpad place/check.py 17 OK. GUI not seen by the user; Material Viewer, manipulator and placement drawing NOT run (GUI only).
  * **Noise into an SG with no lights**: NOT reproduced (batch, Render View start and IPR, Post FX on or off, swapping into the SG
    during IPR: all show the noise; scratchpad nolight/). Ask the user for the scene / Script Editor output.
  * **Material Viewer renderer** (maya/src/MaterialViewer.cpp, MPxRenderer registered as "BrianVision" in interactive Maya only;
    its own bv::Renderer, released at exit): Maya's preview meshes (one vertex per triangle corner), camera, lights, the IBL
    image (any image path sent by setProperty; the property names are undocumented), materials through translateMaterial
    (textures glow as in swatches); progressive 512 samples, image sent every 100 ms (float RGBA, rows flipped). Nothing lights
    the preview -> a soft grey sky. BV_MATVIEW_LOG=1 prints every call Maya makes (to learn the property names).
  * **Clip Geo Cut Faces "None (Open Hole)"** (capMaterial 2): render time = the cutter instance gets clipCaps 0 (never kept);
    Cut the Mesh = cut faces keep slot kClipOpenFace (ClipGeometry.h) and the mesh reader skips them (deleteFace scrambled the
    per-face materials: tried, dropped).
  * **bvPlacement** (0x0014351B) + **bvPlacementManip** (0x0014351C), maya/src/PlacementNode.cpp: locator under a transform;
    Extent -X..+Z (cm from the pivot, per side); placementMatrix = world -> box -1..1 (like place3dTexture.worldInverseMatrix),
    boxMatrix; parentWorldMatrix <- transform.worldMatrix[0]. VP2: box, dashed face centre lines, axis-coloured side dots, pivot
    cross, U / V arrows on +Z. Manip (T): six distance handles on the extents; on release the pivot moves to the box middle
    (move + setAttr in one undo chunk, executeCommandOnIdle). brianvision/placement.py: create / connect / fit / fit_to_users /
    auto; the Hypershade Create panel's post command runs auto() (UV Projection / Tri-Planar get one); AE "Placement" section
    (Create / Select / Fit to Objects / Remove). bvUVProjection / bvTriPlanar have a new placementMatrix input (AttrKind::Matrix;
    make_redshift_twin_tables.py OURS keeps it): ShaderNode::table holds the 12 floats; OpSetUv / OpTriPlanar i3 = offset + 1
    (planar: the box holds one image, U along X, V along Y; mode 5: box -1..1 -> the unit projection; tri-planar weights in the
    box's axes). Works with Maya / Arnold nodes that take placementMatrix; Redshift's UV Projection / Tri-Planar have no matrix
    input. Speed of the graph change not measured.
- 2026-12-15 (later; user: placement should look like the projection, a centre for displacement). Maya smoke test 184 OK,
  scratchpad place/check2.py 13 OK. Drawing / manipulator still NOT seen (VP2 doesn't run in mayapy).
  * bvPlacement.shape (0 Auto, 1 Plane, 2 Sphere, 3 Cylinder, 4 Ball, 5 Box = UV Projection's proj_type numbers; Cubic /
    Tri-Planar / 3D textures draw as Box). Auto reads the first node fed by placementMatrix (proj_type, Maya projType,
    *TriPlanar) at every draw (the draw override is always dirty), so changing the projection's type redraws. Drawing only:
    the matrix is the same box. Sphere / Cylinder: rings, seam at -Z, U from the front towards +X, V up; Ball: front = image
    middle, back point = image edge; Plane: rectangle at the box's middle depth, Z handles hidden (setVisible, decided when
    the manipulator connects). Checked through the box: spherical / cylindrical / ball / cubic U and V as expected.
  * bvDisplacement bv_center_enable / bv_center ("Center (No Move)", default 0.5): the new range is shifted by the
    remapped centre (displacementCenterShift), Displacement Blender too. Measured on a sphere's silhouette: grey + centre
    0.5 = no move, black = in by scale / 2, white with centre 1 = no move.
- 2026-12-16 (user: Clip Geo did nothing in BSC293_Faraflex_Procedure_Animation_BrianTest.mb, layer rs_Clipping_Beauty_03,
  frame 1345, camera FaraflexProcedure_Camera01Shape1; never save over it). **Bug fixed (render-time Clip Geo, all scenes with
  more than 32 meshes):** the "at most 32 receivers" count counted every mesh asked about, not only cut ones, so a receiver read
  after the 32nd mesh was refused ("more than 32 objects are cut... is not cut"). Now counts receivers only. The scene's atrium
  now shows the hole (scratchpad bsc293/cmp.png). Its receiver has 60 open border edges (warned: cut faces may show wrongly).
  maya_clip_geo_test.py now waits for IPR's first upload before asking for an update (it failed since updates wait during it).
  Clip test PASS x3, clip_rt_check 15 OK.
- 2026-12-16 (user: Edge Radius / Round Corners should bevel any hard edge however thin, "more angle than size", and join
  objects that meet). **Round Corners rebuilt after Redshift measurements** (scratchpad rcal/: slabs 0.35 mm - 2 cm thick,
  radius 0.5 / 1 cm, wall on a floor, wall pushed into a floor; Redshift GPU via Render.exe with MAYA_MODULE_PATH=
  C:\ProgramData\FarmerJoe\maya\mods\2026; GI off, light at exposure -2). Found: Redshift clamps samples at ~21 (the first
  "26 degree" fit was clipped data: keep test lights dim). Redshift's rule: rays along the surface 0.1 x radius below it (and
  above it for inward corners); a surface found with another normal is the other side of an edge; the normal turns towards it by
  half the angle between them x (1 - s)^1.92, s = distance to that surface's plane / radius. Independent of thickness; walls
  thinner than 0.1 x radius aren't found (Redshift: nothing at all). OpRoundCorners now does exactly that (the old area-average
  couldn't round more than half a wall's thickness). Against Redshift: every slab within ~1%, wall pushed into a floor within
  ~1% on both faces. Open: a wall whose bottom face lies exactly on a floor's top face: Redshift darkens the wall slightly near
  the floor, ours brightens it slightly (coincident faces). Clip Geo Edge Radius uses the same op (cut edge only): on
  BSC293 the cut rim now rounds (that camera: 0.1 cm ~ 150 px). Cost there: 1.9 s -> 7.4 s at 0.1 cm (960x540, 128 spp).
  Clip test PASS x3, clip_rt_check 15 OK, Maya smoke 184 OK.
- 2026-12-17: **Min Edge Angle** (bvRoundCorners.minEdgeAngle and bvClipGeo.minEdgeAngle, degrees, default 0 = every edge as
  Redshift; OpRoundCorners f5; 5 degree soft ramp; Clip Geo uses the smallest over its nodes): only edges whose faces turn by at
  least that much round. Checked on an octagonal prism (scratchpad rcal/angle.py): at 75 the 45-degree side edges stay sharp,
  the 90-degree rim rounds; at 0 both round. Radius still sets the bevel's width.
- 2026-12-17: **MNode (Michelangelo node networks)**. Codex's branch codex/brianvision-mnode (renderer side: core/src/mnode_load.*,
  mnode_jit.cpp, core/device/mnode.cu, core/shared/mnode_gpu.h; the MNode library from E:/Dropbox/Art_Misc/scripts/Programs/MNode,
  CMake BV_MNODE_DIR, set in CMakeUserPresets.json) merged into the working tree (backup of the state before:
  refs/backup/before-mnode-2026-12-17). The network runs on the GPU as it is (no baking): VM, or compiled by NVRTC (CUDA 13.0's
  nvrtc64_130_0.dll + nvrtc-builtins64_130.dll, copied by CMake into an `nvrtc` folder next to bvrender.exe / BrianVision.mll;
  missing = the slower VM, "MNode specialization failed, using VM"). On MAYA-08 NVRTC 13.0.88 lives in C:/build/deps/cuda-13.0.
  Codex's mnodeFile attribute on bvStandardMaterial was REMOVED (user: wants its own node). **bvMNode** (0x0014351D, claimed in
  NODE_IDS.csv; ShaderNodes.cpp kMNode: file, settings "Label=value" per line or ';'): one output per channel (outColor,
  outMetal, outRoughness, outAO, outOpacity, outEmission, outHeight, outSSS, outSSSColor, outMask, outSculpt). Translator
  mnodeOutput(): a material input wired to an output -> TextureRef::mnode (index into Scene::mnodes) + mnodeChannel; Height /
  Sculpt through bump2d / Bump Map (bump) or a displacement node (displacement, with its ranges); one MNode file per material;
  into any other node: warned, left out. Renderer: GpuMaterial::networkSlots[channel] = the MaterialInput bits it feeds,
  networkBump / networkOpacity / networkDisplace = the channel for those (0xff none); emission weight 0 becomes 1 when glow is
  wired from a network. bvrender --mnode keeps the whole-surface fixed routing (Material::mnodeFile), except AO no longer darkens
  the colour. Test files: tests/mnode/*.mnode, exported by Michelangelo built from current source into C:/build/mich_mnode
  (Michaelangelo.exe --graph-file <preset .mgraph> --mnode-export out.mnode; presets in SculptPainterNodeNetwork/presets/graphs).
  Test: `mayapy tools/maya_mnode_test.py <folder>` (10 OK). A single output into a colour's R, G and B = that value as a colour;
  outputs into other nodes are left out (warned). Swatch / Material Viewer carry Scene::mnodes. A bad Settings line or an
  unreadable file = a warning, the render goes on.
  **Speed lesson (measured A/B against the pre-merge build, C:/build/bv_base, 5080, 720p 1024 spp):** the network block in
  runHitGraphs made every node-graph render 6% slower (nodes 20.6 -> 21.8 s) just by being there; __noinline__ made it
  worse (22.4 s). Now networks run only in the "Stores" closest hits (materialStores = stores OR a network, also through a
  blender's layers): nodes 20.6 / 20.7 s, basic 7.17 -> 6.72 s, materials 7.97 -> 7.48 s (faster than before the merge; why
  not found); pictures identical (max diff 8e-6). The any-hit opacity calls go through __noinline__ networkOpacity (free).
  Smoke test 184 OK, clip test PASS x3, furnace unchanged after the merge. Substance (.sbs): deferred by the user. tools/import_michelangelo_kinds.py
  no longer matches Michelangelo's NodeKindsShared.h (now a shim for mnode/kinds.h).
- 2026-12-17 (later; user: Edge Radius shows nothing on BSC293; wants a Bump Map node like Redshift's). Smoke test 184 OK,
  scratchpad rc/bump_test.py 11 OK. GUI not seen by the user.
  * **Clip Geo Edge Radius on BSC293: applied but invisible** (measured, radius 0.01-1): normals turn up to 17-19 degrees
    (half the ~35-degree edge angle there: Redshift's rule caps the turn at half the edge angle, a bigger radius only widens
    the band), but the beauty changes under 4% (9% with a test headlight): the layer's only light is a plain white dome and the
    cut material is matte. My 12-16 "the cut rim now rounds" was judged from the Normals pass. Offered: side light / HDRI +
    reflection, a rim tint on Clip Geo (brighten / darken the band along the cut edge; shows in any light), or real geometry.
    User's answer pending.
  * **bvBumpMap** (0x0014351E, claimed in NODE_IDS.csv; ShaderNodes.cpp kBumpMap = Redshift Bump Map's names and defaults:
    inuse, inputType, input, scale 0.01, factorInObjScale, old / new range, unbiasedNormalMap, flipY, legacyNormalMap; output
    `out`). Read by the same translator branch as RedshiftBumpMap (kind "BumpMap"); new for both: Enabled off = no bump,
    Change Range (heights) = scale x new span / old span (by the names, not measured against Redshift). Greyed: Affected By
    Object Scale, Unbiased Normals, Legacy. Object-space normals still warned. Converter: RedshiftBumpMap -> bvBumpMap.
    Checked: height 0.5 = bump2d depth 5 = RedshiftBumpMap 0.5 (identical files), through a Bump Blender too.
  * **Bump slots on every material are Maya's ordinary input control now** (bvAEBumpInputNew: attrNavigationControlGrp; the
    checker button runs ae.create_bump_map = new bvBumpMap plugged in; arrow = go to it; right-click Break Connection). The
    Height / Normal / > / x buttons and the bump2d + file maker are gone. The control itself is NOT run (no UI in mayapy).
  * **IPR bug fixed (all sessions since IPR existed): nodes in a material's bump slot were never watched** (user: Round
    Corners "nothing is happening" while trying values live). watchAll walked upstream with MItDependencyGraph, which only
    follows inputs a node declares as affecting its outputs; bump_input doesn't affect outColor, so Round Corners, bump maps,
    normal maps and bump blenders got no callbacks: their edits were noticed once (the shading group going dirty), then
    not again. Now an own walk over every connected input, plus MNodeMessage::addAttributeChangedCallback (kAttributeSet)
    beside the dirty callback on every watched node (Maya reports "dirty" once until something reads the output). Checked
    (scratchpad rc/rc_dbg.py, rc_ipr.py): radius and Min Edge Angle edits each give an update, plugged in before or during
    IPR; smoke 184 OK, clip test PASS x3. Round Corners itself works in batch, Render button and IPR (cubes 10-100 cm,
    scaled transforms). Min Edge Angle above the edge's own angle = no rounding (a cube's edges are 90). A soft-edged
    (smoothed-normal) cube gets no rounding (measured: 0 pixels change): not looked into.
