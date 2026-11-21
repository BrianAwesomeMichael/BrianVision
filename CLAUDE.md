# BrianVision — session handoff and working rules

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
- Benchmarks are measured, never estimated. Every speed number must also be measured
  on an RTX 2080, not only on the dev PC's 4080.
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
- The user has their own After Effects AI denoiser (location to be confirmed).

## Dev machine (2026-11-21)

- RTX 4080 16 GB, driver 610.88. Visual Studio 2022.
- Maya 2023, 2024, 2026 installed. **The team renders with Maya 2026**, so that's the target.
  Devkit: `E:\Dropbox (Personal)\Art_Misc\scripts\Maya\Dev\DevKits\Maya2026\devkitBase`.
- Particles are made in Cinema 4D and come to Maya as Alembic (ROADMAP section 9). The Alembic
  importer moved to the user's own Maya plugins project, not this one.
- Not yet installed: CUDA toolkit, OptiX SDK. This folder is not a git repo yet.

## Where things stand

2026-11-21: planning only. Roadmap written. Phase 0 (setup and Redshift benchmark numbers) is next.
