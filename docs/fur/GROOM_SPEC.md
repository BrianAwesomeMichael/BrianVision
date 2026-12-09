# Shared Groom Map Spec v2 (BrianVision side)

What BrianVision's Fur node reads. Michelangelo must write exactly this. The spec text is the user's
(2026-11-28); the details marked **[BV]** are BrianVision's reading of it (see DECISIONS.md).

## General

- All maps: linear (non-colour) data, 16-bit PNG or EXR, same UV set. 8-bit PNG is read too (values / 255).
- **[BV]** v = 0 is the bottom row of the image, v = 1 the top (the usual UV convention). Bilinear filtering,
  clamped at the image edges.
- Tangent frame: MikkTSpace tangents from the selected UV set (U = tangent, V = bitangent).
- Every map value multiplies its node parameter (1.0 = the full value). A missing map = 1.0 in every channel,
  except direction, which is "none".

## MAP 1: Groom Map (RGBA)

| Channel | Meaning |
|---|---|
| R | direction along U: 0.5 none, < 0.5 left (-U), > 0.5 right (+U) |
| G | direction along V: 0.5 none, < 0.5 down (-V), > 0.5 up (+V) |
| B | length multiplier: 0 no length, 1 full Length |
| A | density: 0 no hair, 1 full Density |

Direction = normalize((R - 0.5) x 2, (G - 0.5) x 2), normalized after filtering; magnitude only says which
way. Magnitude < 0.02 = no direction: the node's Default Direction (or gravity) decides.

## MAP 2: Style Map (RGBA)

| Channel | Meaning |
|---|---|
| R | flatness: lean = flatness x Max Lean (default 90 degrees); 0 along the normal, 1 flat in the direction |
| G | curl amount (x Curl parameters: the radius) |
| B | clump amount (x Clump Amount) |
| A | frizz amount (x Frizz Root / Tip) |

## Colour maps

Color Map (root colour) and Tip Color Map: ordinary colour images (**[BV]** 8- / 16-bit sRGB, EXR linear).

## UDIM tiles

Groom, Style, Color and Tip Color paths can use `<UDIM>` or `<udim>`, for example
`head_groom.<UDIM>.png`. The number is `1001 + floor(u) + 10 * floor(v)` (ten columns per row,
tiles 1001–1999). Each tile filters in its own 0..1 UV space and clamps at its edges. On an exact
tile border, a triangle on the lower side samples that lower tile. A missing tile uses the same
defaults as a missing map.

## `<name>.fur.json`

```json
{
  "groomSpec": 2,
  "name": "head",
  "maps": {"groom": "head_groom.png", "style": "head_style.png", "color": "", "tipColor": "", "uvSet": "map1"},
  "params": { "density": 250, "length": 7.0, "...": "..." }
}
```

- `groomSpec` must be 2. **[BV]** Map paths may be relative to the .fur.json's folder. Missing keys keep the
  node's current value. Colours are `[r, g, b]` (linear).
- **[BV]** Parameter keys and defaults (units: cm, degrees):

| Key | Default | Meaning |
|---|---|---|
| density | 100 | hairs per cm^2 at Groom A = 1 |
| maxHairCount | 2000000 | safety cap (stable thinning) |
| seed | 1 | |
| length | 1.0 | cm |
| lengthVariance | 0.2 | each hair 1 - variance x random of the length |
| thicknessRoot / thicknessTip | 0.006 / 0.002 | diameter, cm |
| segments | 8 | per hair |
| autoLod | false | fewer segments for hairs small on screen |
| defaultDirection | 90 | degrees in UV when there is no direction: 0 = +U, 90 = +V |
| gravityWhenNoDirection | false | no direction: lean downhill instead |
| maxLean | 90 | degrees at flatness 1 |
| directionNoise | 0 | degrees |
| directionNoiseScale | 1.0 | cm, size of the noise swirls |
| gravity | 0 | 1 = tip ~45 degrees further down |
| curlRadius | 0 | cm |
| curlFrequency | 2.0 | turns per cm of hair |
| curlRandomness | 0.3 | 0..1 |
| curlStart | 0 | fraction along the hair |
| clumpCount | 0 | clumps over the whole surface |
| clumpAmount | 0 | 0..1 |
| clumpShape | 1.0 | pull along the hair = t^shape |
| frizzRoot / frizzTip | 0 / 0 | cm |
| frizzFrequency | 4.0 | wiggles per cm |
| colorMode | "color" | "color" (maps / defaultColor) or "melanin" (also 0 / 1) |
| defaultColor | [0.35, 0.22, 0.12] | root colour without a Color Map |
| tipTint | [1, 1, 1] | multiplies the tip colour |
| rootTipBlend | 0.5 | share of the hair (from the tip) blending to the tip colour |
| hueVariation | 0 | degrees +- per hair |
| valueVariation | 0 | 0..1 +- per hair |
| melanin / pheomelanin | 0.3 / 0.2 | 0..1 |
| dyeColor | [1, 1, 1] | melanin mode |
| specularStrength | 1.0 | R lobe |
| specularTint | [1, 1, 1] | |
| longitudinalRoughness / azimuthalRoughness | 0.25 / 0.4 | 0..1 |
| cuticleTilt | 3.0 | degrees |
| ior | 1.55 | |
| transmission | 1.0 | TT lobe |
| ribbons | false | not built yet |
| memoryBudgetMb | 4096 | thinning above it |
