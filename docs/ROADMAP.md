# BrianVision — Roadmap

A photoreal GPU renderer for our anatomy and medical animation work. Built in-house,
NVIDIA only, internal team use only. Maya first. The interface follows Redshift so the
team feels at home. **The goal is to retire our Redshift licences.**

Last updated: 2026-11-21.

---

## 1. What "done" means

We can cancel Redshift when, on our own benchmark scenes (section 5):

1. **The look matches or beats Redshift**, especially skin and tissue subsurface, wet
   surfaces, translucent membranes and glowing volumes.
2. **Frame times are equal or faster** on the farm's 2080s and 3070s, at the same
   noise level after denoising.
3. **Animations do not flicker.**
4. **Every Redshift scene we still need opens and renders** through the Redshift
   converter (phase 5).
5. **FarmerJoe renders it** as a normal job type.

---

## 2. Decisions made

| Decision | Choice | Why |
|---|---|---|
| Build or adopt | **Build our own core.** Borrow freely from Cycles. | Full control over speed, the biased options and the Redshift-style settings. Cycles is Blender-shaped and not Redshift-fast. |
| Borrowing from Cycles | Allowed. Cycles is Apache 2.0. | Keep its licence text in `third_party/cycles/LICENSE` and mark each borrowed file at the top with where it came from. Copying is fine; hiding the source is not. |
| GPU | NVIDIA only. CUDA + OptiX (hardware ray tracing). | Matches the farm. |
| Lowest GPU | **RTX 2080 (Turing)**. 8 GB VRAM is the real limit. | Farm has 2080s and 3070s. 40-series features are optional speed-ups, switched on when found. |
| CUDA version | **13.0**, with OptiX 9.1 | The CUDA version sets the oldest driver that can run our GPU programs. 13.0 needs driver R580 or newer on every render PC. |
| Language | C++20 for the core and the Maya plugin. Python/MEL for Maya UI. | Same as Michaelangelo. The Maya UI side is the user's home ground and stays editable by them. |
| First host | **Maya.** Then C4D, then Blender. Michaelangelo optional. | The team renders in Maya. |
| Licence | Internal team use only. | Decides which libraries are allowed. |
| Who builds | Claude writes the code. The user directs, tests and decides. | No programmers on the team. |

---

## 3. What our work needs (priority order)

Anatomy and medical animation, not archviz or product. This sets the order of the
features.

1. **Subsurface scattering, best in class.** Skin, muscle, organs, fat, cartilage, wax-like
   tissue. A random-walk method (Cycles has a good one, including its "skin" variant),
   plus a cheaper mode for background objects. SSS on top of a wet clear coat.
2. **Thin translucency.** Membranes, vessel walls, cell walls, ears and fingers against
   light. Much cheaper than full SSS, and often all a shot needs.
3. **Huge particle and instance counts.** Cells, blood cells, molecules, platelets.
   Millions of copies of a few shapes, plus true sphere primitives for particles (no
   mesh needed). Maya nParticles, MASH and Bifrost as sources.
4. **Volumes.** Glows, plasma, fluid in vessels, haze. A cheap path for simple uniform fog,
   the full path only for real smoke and VDB data.
5. **Glass and liquid with colour absorption.** Cells, droplets, vessels. Transparent
   shadows instead of true caustics.
6. **Depth of field.** Macro and microscope looks. Cheap in a path tracer.
7. **Motion blur**, including deforming meshes.
8. **Emission and additive effects.** Glowing particles, signals along nerves. Cycles'
   "Add Shader" style of stacking light. (Confirm what "additive particles" means, see
   section 7.)
9. **Denoise-ready outputs and clean AOVs** for comp in After Effects (section 6).

---

## 4. Speed rules

The renderer gets fast by not doing work the picture doesn't need. Each rule below is a
default the artist can change.

| What | Default | Why |
|---|---|---|
| Caustics | **Off.** Shadows pass through glass instead. | Real caustics are huge noise for a small look difference. Redshift does the same. |
| Bounces | 3 diffuse, 4–8 glossy, 8–12 refraction, set like Redshift's trace depth | Bounces past that add time and almost nothing visible. |
| Adaptive sampling | On | Stops sampling pixels that are already clean. |
| Many lights | Light tree | Samples the lights that matter for each point. |
| Hard indirect light (lit through openings, inside bodies) | Path guiding (Intel's open library, Apache 2.0) | Learns where light comes from. Stays unbiased, so it doesn't flicker. |
| Fireflies | Clamp indirect, on | Biased but invisible in practice. Redshift does this too. |
| Rough glossy bounces | "Filter glossy" blur, on | Biased, cuts noise a lot. |
| SSS | Random walk on hero objects, cheaper mode elsewhere | Per-material choice, like Redshift's. |
| Light caches (irradiance cache and similar) | **Optional, off for animation** | They flicker frame to frame. Allowed for stills. |
| Spectral rendering, nested liquids in glass | Not built | Accuracy our shots don't show. |

**Bias policy:** biased tricks are allowed when they don't flicker and don't change the
look of tissue. Anything that flickers is stills-only.

**Memory rules for 8 GB cards** (from day one, not bolted on later): instancing everywhere;
textures as mipmapped tiles loaded on demand; compressed geometry; a clear error, never
a crash, when a scene doesn't fit.

---

## 5. Benchmarks (the speed track)

Measured, never estimated. Every feature that affects speed adds a row when it's built.

**Benchmark scenes (to collect in phase 0):** 4–6 real shots from our work, for example:
skin close-up, organ cluster with SSS and wet coat, blood cells in a vessel (instancing
and volume), a cellular scene with membranes and DOF, a glowing particle or nerve scene,
and one heavy scene that tests 8 GB cards.

| Scene | Redshift 2080 | Redshift 3070 | BrianVision 2080 | BrianVision 3070 | BrianVision 4080 | Notes |
|---|---|---|---|---|---|---|
| (to be filled in phase 0) | | | | | | |

Development happens on an RTX 4080. **Every speed number must also be measured on a
2080**, because the 4080 hides problems the farm will hit (memory most of all).

---

## 6. Denoising

The user's After Effects Denoiser effect is at
`E:\Dropbox (Personal)\Art_Misc\scripts\AfterEffects\DEV\Plugins\BriansEffects\effects\Denoiser`.
It offers non-local means (with a temporal option), AI models (SCUNet and NAFNet, run
with ONNX Runtime and DirectML), and OIDN and OptiX fed with albedo and normal passes.

**Its own notes explain why OIDN and OptiX disappoint on our renders.** They only remove
noise that sits on single pixels. A pixel filter wider than one pixel (Gaussian,
Blackman-Harris) spreads the noise across neighbours, and then they barely touch it.
Redshift's default filter is that kind of filter. SCUNet copes because it was trained on
real camera noise, which is spread out too.

**BrianVision fixes this at the source.** The renderer keeps an unfiltered copy of the
beauty (one pixel, box filter) plus albedo and normal from the same samples, and
denoises that. The nice pixel filter is applied afterwards. Every denoiser then sees
the noise it was built for.

Other things to keep in mind:

- run denoisers on linear 32-bit images, never tonemapped
- start from enough samples
- all three are single-frame, so animations can flicker; a temporal mode is the open problem

**Plan:**
1. The renderer writes everything a denoiser can use: beauty, albedo, normal, depth,
   motion vectors, the diffuse/specular/SSS/emission split, and two half-sample images
   (even and odd samples) that show how noisy each pixel still is.
2. Test the user's AE denoiser, OIDN and OptiX on the same frames, each fed properly,
   and keep what wins. The comparison is measured on the benchmark scenes.
3. If the AE denoiser wins, FarmerJoe runs it as a follow-up job after the frames render.
   Later we can look at running the same model inside the renderer.

---

## 7. Open questions

1. ~~Where is the AE denoiser?~~ Answered, see section 6.
2. **"Additive particles" in Cycles:** is that the Add Shader, emission on particles with
   additive blending, the Particle Info node, or something else? A screenshot of the
   node setup is enough.
3. ~~Which Maya version?~~ **Maya 2026** (answered 2026-11-21).
4. ~~Which Maya particle tools?~~ Particle work is done in **Cinema 4D** and brought into
   Maya as Alembic (answered 2026-11-21). Still open: what makes the particles in C4D
   (built-in, X-Particles, Thinking Particles)? That sets what data the Alembic carries.
5. **Which Redshift features do current shots actually use?** For example, the RS Skin
   material vs the RS Standard Material's SSS, Redshift proxies, light groups, Cryptomatte,
   ray switches and AOV setups. A scan of real scene files answers this (phase 0).

---

## 8. Phases

Each phase ends with something the user can try. Rough order of size: phases 1–2 are the
big ones.

### Phase 0 — Set up and set targets
- Install the CUDA toolkit and OptiX SDK on the dev PC. Set up git for this folder.
- Collect the benchmark scenes. Render them in Redshift on a 2080 and a 3070 through
  FarmerJoe and record the times and settings in section 5.
- Write a small script that scans our Maya scenes and lists which Redshift nodes,
  settings and AOVs are actually used (answers question 5, guides phase 5).
- **Done when:** the target table has real Redshift numbers.

### Phase 1 — The core renders a picture (standalone)
- Standalone command-line renderer: reads our own scene file, writes EXR.
- Meshes, instances, sphere primitives for particles.
- Camera with DOF. Area, dome (HDRI), sun and point/spot lights.
- **Standard Material** (OpenPBR model, matching the RS Standard Material's parameters):
  diffuse, specular, coat, sheen, transmission with absorption, emission, opacity,
  thin translucency. First SSS (random walk).
- Textures: tiled, mipmapped, loaded on demand. UDIMs. Colour management (OpenColorIO).
- Adaptive sampling, light tree, the denoise-ready outputs from section 6.
- **Done when:** the simplest benchmark scenes, exported by hand, render correctly
  and we have the first speed comparison against Redshift.

### Phase 2 — Maya, first usable version
- Maya plugin (C++) that sends the scene to the renderer: meshes, transforms,
  instances, cameras, lights, materials, textures.
- **BrianVision Render View**: our own render window (the team dislikes Maya's). Started
  2026-11-22: Render/Stop, background rendering, RGB/R/G/B/A, exposure, zoom/pan, pixel
  values, save EXR/PNG, **IPR**, denoised preview, render region, lock geometry, snapshots
  with A/B wipe. Still to come: lens and post effects panel (exposure, white balance,
  bloom/glare, vignette, LUT/OCIO view), AOV picker, transform-only IPR updates (moving an
  object currently re-reads all geometry), freeze tessellation (with subdivision).
- Hypershade integration: BrianVision section in the Create panel, live material swatches
  rendered by BrianVision, icons shipped with the plugin (no separate icon pack).
- **Render Settings tab laid out like Redshift's** (unified sampling, GI, trace
  depths, AOVs, output). UI in Python/MEL so the user can edit it.
- Our own material and light nodes with Redshift-style attribute names. Before creating any Maya node or MTypeId,
  read `Z:\_SharedResources\Programs\Maya\Plugins\NODE_IDS_RULES.md` and record the ID in `NODE_IDS.csv` (standing rule).
- Batch rendering, and a **FarmerJoe job type**. Same as Redshift: FarmerJoe keeps Maya
  open, and the plugin translates each frame in memory and renders it. (Writing scene
  files for a standalone renderer, like Redshift's `.rs` or Arnold's `.ass`, is a later
  option, not the default.)
- **Done when:** a team member can light and render a simple shot in Maya and send it
  to the farm.

### Phase 3 — Anatomy-grade features
- SSS polish: skin mode, the cheaper mode, SSS under a wet coat, per-object SSS sets
  (tissue that blends across objects).
- Volumes: uniform fog fast path, OpenVDB/NanoVDB, Maya fluids if used.
- Particles from nParticles, MASH and Bifrost. Hair and curves if XGen is used.
- Motion blur (transform and deformation).
- Displacement and subdivision at render time.
- AOVs: light groups, Cryptomatte, per-component passes, custom AOVs.
- Light linking and ray visibility switches (camera, shadow, reflection), like Redshift's.
- Out-of-core textures and geometry for 8 GB cards.
- **Done when:** every benchmark scene renders with the right look.

### Phase 4 — Speed
- Path guiding, filter glossy and the clamps from section 4.
- Optional light caches for stills.
- GPU tuning: sorting rays by material, 40-series shader reordering and opacity
  micromaps (cutout leaves and alpha planes) when found.
- Denoiser comparison and integration (section 6).
- **Done when:** the speed table beats Redshift on the 2080 and 3070.

### Phase 5 — Leave Redshift
- **Redshift scene converter** for Maya: RS materials, lights, AOVs and render settings
  become ours. Built from the phase 0 scan, so it covers what we actually use.
  Run it while Redshift is still installed, since reading RS nodes needs the plugin
  loaded (it loads without a licence).
- Shader nodes the team relies on, borrowed from Cycles' node set: noise, Voronoi,
  ramps, math, layer weight and Fresnel, attribute and particle info, Add and Mix shaders.
- Side-by-side test renders of real shots and sign-off by the team.
- **Done when:** the Redshift licences can be cancelled.

### Phase 6 — More hosts (optional)
- C4D, then Blender, then maybe Michaelangelo. The core is a standalone library from
  phase 1, so each host is a translator plus UI. Michaelangelo's side is handled in its
  own project (see section 10).

---

## 9. Alembic (particles come from C4D)

Particle work is done in Cinema 4D and brought to Maya as Alembic. Maya's own Alembic
importer ignores particles (Alembic "points") and often loses vertex colours from C4D.

- **Shared Alembic reader library**, written once and used by both pieces below.
- **Render-time Alembic cache node** in Maya (like a Redshift proxy): shows a viewport
  preview, and the renderer reads points and meshes straight from the file at render
  time. Millions of particles never become Maya objects. Part of phase 3.
- **Alembic importer plugin for Maya:** moved to the user's own Maya plugins project
  (2026-11-21). Not part of BrianVision. Native Maya particles are not needed.

## 10. Michaelangelo (optional)

If Michaelangelo is targeted later, these points keep the door open. They're for its
own sessions; this project does not change Michaelangelo.

- Paint channels use OpenPBR meanings (roughness, not glossiness).
- One written-down normal-map convention, with MikkTSpace tangents.
- Every channel is tagged colour or data. One shared working colour space and tonemap.
- Centimetres, Y up, as in Maya.
- Cameras stored as focal length plus film back, not only a field of view.
- A written displacement convention: mid-grey point, units, tangent vs object space,
  `<UDIM>` naming.
- Vulkan memory that can be exported to CUDA, at least for the output image.
- The renderer is loaded as an optional plugin, never linked into the main program.
