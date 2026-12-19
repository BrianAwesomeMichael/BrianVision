"""Writes the SVG icon sources for BrianVision's texture / utility / material nodes into maya/icons/.

Every node gets the same badge (a rounded teal square, BrianVision's colour) with its own white
symbol, the way Redshift marks its nodes with red badges. Add a node: add an entry to GLYPHS, run

    python tools/make_node_icons.py
    "C:\\Program Files\\Autodesk\\Maya2026\\bin\\mayapy.exe" tools\\make_icons.py

and commit the SVGs and PNGs. Symbols are drawn in a 64 x 64 box; the badge leaves 10 px round.
"""

import os
import re

ICONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "maya", "icons")

W = 'fill="none" stroke="#FFFFFF" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"'
F = 'fill="#FFFFFF"'

GLYPHS = {
    # Ambient occlusion: a ball sitting in a dark contact shadow.
    "bvAmbientOcclusion": f'''<ellipse cx="32" cy="46" rx="20" ry="5" fill="#062A35" opacity="0.8"/>
      <circle cx="32" cy="30" r="13" {F}/>
      <path d="M 19 30 A 13 13 0 0 0 45 30 A 13 7 0 0 1 19 30 Z" fill="#7FB8C4"/>''',
    # Fresnel: a ball bright at its rim.
    "bvFresnel": f'''<circle cx="32" cy="32" r="17" fill="#0B4F63"/>
      <circle cx="32" cy="32" r="17" {W} stroke-width="6"/>''',
    # Colour correction: red, green and blue circles overlapping.
    "bvColorCorrection": '''<circle cx="26" cy="27" r="11" fill="#FF5A5A" opacity="0.9"/>
      <circle cx="38" cy="27" r="11" fill="#5AE07A" opacity="0.9"/>
      <circle cx="32" cy="38" r="11" fill="#5A8CFF" opacity="0.9"/>''',
    # Colour layers: three stacked sheets.
    "bvColorLayer": f'''<path d="M 32 16 L 50 25 L 32 34 L 14 25 Z" {F}/>
      <path d="M 14 32 L 32 41 L 50 32" {W}/>
      <path d="M 14 39 L 32 48 L 50 39" {W} opacity="0.7"/>''',
    # User data (colour): a tag with a colour dot.
    "bvUserDataColor": f'''<path d="M 14 20 L 34 20 L 50 32 L 34 44 L 14 44 Z" {W}/>
      <circle cx="26" cy="32" r="6" fill="#FFB347"/>''',
    # User data (number): a tag with a #.
    "bvUserDataScalar": f'''<path d="M 14 20 L 34 20 L 50 32 L 34 44 L 14 44 Z" {W}/>
      <path d="M 22 26 L 20 38 M 29 26 L 27 38 M 18 30 L 31 30 M 17 35 L 30 35" {W} stroke-width="2.5"/>''',
    # Vertex colours: a triangle with coloured corners.
    "bvVertexColor": f'''<path d="M 32 14 L 50 46 L 14 46 Z" {W} stroke-width="3"/>
      <circle cx="32" cy="14" r="5" fill="#FF5A5A"/>
      <circle cx="50" cy="46" r="5" fill="#5AE07A"/>
      <circle cx="14" cy="46" r="5" fill="#5A8CFF"/>''',
    # Jitter: a die.
    "bvJitter": f'''<rect x="16" y="16" width="32" height="32" rx="6" {W}/>
      <circle cx="24" cy="24" r="3.5" {F}/><circle cx="40" cy="24" r="3.5" {F}/>
      <circle cx="32" cy="32" r="3.5" {F}/>
      <circle cx="24" cy="40" r="3.5" {F}/><circle cx="40" cy="40" r="3.5" {F}/>''',
    # Faux volume: a blob with a glowing core.
    "bvFauxVolume": f'''<path d="M 32 12 C 48 12, 54 26, 50 38 C 46 52, 22 54, 14 42 C 8 30, 16 12, 32 12 Z" {W}/>
      <circle cx="32" cy="33" r="9" {F}/>''',
    # Curvature: a bumpy surface with bright tops.
    "bvCurvature": f'''<path d="M 12 42 C 18 22, 26 22, 32 36 C 38 22, 46 22, 52 42" {W}/>
      <circle cx="22" cy="27" r="3" fill="#FFE07A"/><circle cx="42" cy="27" r="3" fill="#FFE07A"/>''',
    # Tri-planar: a cube, three faces.
    "bvTriPlanar": '''<path d="M 32 13 L 49 22 L 32 31 L 15 22 Z" fill="#FFFFFF"/>
      <path d="M 15 22 L 32 31 L 32 51 L 15 42 Z" fill="#BFE6EE"/>
      <path d="M 49 22 L 32 31 L 32 51 L 49 42 Z" fill="#7FB8C4"/>''',
    # Normal map: a ball in normal-map colours.
    "bvNormalMap": '''<circle cx="32" cy="32" r="18" fill="#8080FF"/>
      <path d="M 32 14 A 18 18 0 0 1 50 32 L 32 32 Z" fill="#C080FF"/>
      <path d="M 32 50 A 18 18 0 0 1 14 32 L 32 32 Z" fill="#4080C0"/>
      <circle cx="32" cy="32" r="18" fill="none" stroke="#FFFFFF" stroke-width="3"/>''',
    # Bump map: one bump profile over its base line.
    "bvBumpMap": f'''<path d="M 10 38 q 7 -18 14 0 t 14 0 t 14 0" {W}/>
      <path d="M 10 48 L 54 48" {W} stroke-width="3" opacity="0.7"/>''',
    # Bump blender: two bump profiles stacked.
    "bvBumpBlender": f'''<path d="M 12 28 q 5 -9 10 0 t 10 0 t 10 0 t 10 0" {W}/>
      <path d="M 12 42 q 7 -11 14 0 t 14 0 t 14 0" {W} opacity="0.7"/>
      <path d="M 32 31 L 32 38" {W} stroke-width="3"/>''',
    # Attribute lookup: a magnifier.
    "bvAttributeLookup": f'''<circle cx="28" cy="28" r="11" {W}/>
      <path d="M 36 36 L 48 48" {W} stroke-width="6"/>''',
    # Camera map: a camera.
    "bvCameraMap": f'''<rect x="12" y="24" width="30" height="20" rx="3" {F}/>
      <path d="M 42 30 L 52 24 L 52 44 L 42 38 Z" {F}/>
      <circle cx="22" cy="20" r="5" {W} stroke-width="3"/><circle cx="33" cy="20" r="5" {W} stroke-width="3"/>''',
    # Ray switch: one ray splitting into three.
    "bvRaySwitch": f'''<path d="M 12 32 L 28 32 M 28 32 L 50 18 M 28 32 L 50 32 M 28 32 L 50 46" {W}/>
      <circle cx="28" cy="32" r="4" {F}/>''',
    # Randomized colour switch: three swatches, shuffled.
    "bvRandomizedColorSwitch": '''<rect x="12" y="20" width="14" height="24" rx="3" fill="#FF8A5B"/>
      <rect x="25" y="16" width="14" height="24" rx="3" fill="#FFE07A" transform="rotate(8 32 28)"/>
      <rect x="38" y="20" width="14" height="24" rx="3" fill="#9FF3E6" transform="rotate(-8 45 32)"/>''',
    # IOR to metal tints: a metal bar.
    "bvIORToMetalTints": '''<path d="M 14 36 L 22 24 L 50 24 L 42 36 Z" fill="#E8E8F0"/>
      <path d="M 14 36 L 42 36 L 42 44 L 14 44 Z" fill="#A8B0C0"/>
      <path d="M 42 36 L 50 24 L 50 32 L 42 44 Z" fill="#7F8898"/>''',
    # MatCap: a lit ball inside a frame.
    "bvMatCap": f'''<rect x="12" y="12" width="40" height="40" rx="4" {W} stroke-width="3"/>
      <circle cx="32" cy="32" r="13" fill="#C8E8F0"/><circle cx="27" cy="27" r="4" {F}/>''',
    # State: an info sign.
    "bvState": f'''<circle cx="32" cy="32" r="18" {W}/>
      <circle cx="32" cy="23" r="3" {F}/><path d="M 32 30 L 32 43" {W}/>''',
    # Hair material: three wavy strands.
    "bvHairMaterial": f'''<path d="M 20 12 Q 14 24 20 34 Q 26 44 20 54" {W} stroke-width="3.5"/>
      <path d="M 32 10 Q 26 22 32 32 Q 38 42 32 54" {W} stroke-width="3.5"/>
      <path d="M 44 12 Q 38 24 44 34 Q 50 44 44 54" {W} stroke-width="3.5"/>''',
    # Volume shader: a puff of smoke (three overlapping circles).
    "bvVolume": f'''<circle cx="24" cy="38" r="11" {F}/><circle cx="38" cy="34" r="13" {F}/><circle cx="31" cy="22" r="10" {F}/>''',
    # Volume shape: a smoke puff inside a box outline.
    "bvVolumeShape": f'''<rect x="10" y="10" width="44" height="44" {W} stroke-width="3"/><circle cx="26" cy="38" r="8" {F}/><circle cx="37" cy="34" r="9" {F}/><circle cx="32" cy="25" r="7" {F}/>''',
    # Fur: a curved surface with a row of leaning hairs.
    "bvFur": f'''<path d="M 8 50 Q 32 40 56 50" {W} stroke-width="4"/>
      <path d="M 14 47 Q 14 32 22 22 M 24 44 Q 25 28 33 18 M 34 43 Q 36 28 44 19 M 44 45 Q 47 31 54 24" {W} stroke-width="3"/>''',
    # Round corners: a box with one rounded corner.
    "bvRoundCorners": f'''<path d="M 16 48 L 16 30 Q 16 16 30 16 L 48 16" {W} stroke-width="6"/>''',
    # Incandescent: a light bulb.
    "bvIncandescent": f'''<circle cx="32" cy="27" r="12" {F}/>
      <rect x="26" y="38" width="12" height="9" rx="2" fill="#BFE6EE"/>
      <path d="M 32 7 L 32 11 M 14 27 L 10 27 M 50 27 L 54 27 M 19 14 L 16 11 M 45 14 L 48 11" {W} stroke-width="3"/>''',
    # Sprite: a leaf cut out of a card.
    "bvSprite": f'''<rect x="13" y="13" width="38" height="38" rx="3" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-dasharray="4 3"/>
      <path d="M 20 44 C 20 24, 34 18, 46 18 C 46 32, 38 44, 20 44 Z" {F}/>
      <path d="M 20 44 L 38 26" stroke="#0E5A73" stroke-width="2.5"/>''',
    # Displacement: a surface pushed up into bumps.
    "bvDisplacement": f'''<path d="M 10 46 L 18 46 C 22 46, 22 26, 28 26 C 34 26, 34 46, 38 46 C 42 46, 42 34, 46 34 C 50 34, 50 46, 54 46" {W}/>
      <path d="M 10 50 L 54 50" {W} stroke-width="2" opacity="0.6"/>''',
    # Object settings set: three objects in a dashed group with a gear dot.
    "bvObjectSettings": f'''<rect x="11" y="15" width="42" height="34" rx="6" fill="none" stroke="#FFFFFF" stroke-width="2.5" stroke-dasharray="5 3"/>
      <circle cx="23" cy="34" r="6" {F}/><rect x="31" y="27" width="11" height="11" rx="2" {F}/>
      <path d="M 44 42 L 50 30 L 38 30 Z" fill="#BFE6EE"/>''',
    # Material blender: a ball split between two materials.
    "bvMaterialBlender": '''<circle cx="32" cy="32" r="18" fill="#FFB347"/>
      <path d="M 32 14 A 18 18 0 0 0 32 50 Z" fill="#E8E8F0"/>
      <circle cx="32" cy="32" r="18" fill="none" stroke="#FFFFFF" stroke-width="3"/>''',
    # Skin: a ball with layered warm bands under its surface.
    "bvSkin": '''<circle cx="32" cy="32" r="18" fill="#F2B8A0"/>
      <path d="M 16 38 Q 32 46 48 38" fill="none" stroke="#C2453B" stroke-width="4"/>
      <path d="M 18 30 Q 32 37 46 30" fill="none" stroke="#E8856A" stroke-width="3"/>''',
    # Car paint: a red ball with sparkles and a highlight.
    "bvCarPaint": '''<circle cx="32" cy="32" r="18" fill="#C21E1E"/>
      <circle cx="25" cy="25" r="5" fill="#FFFFFF" opacity="0.85"/>
      <circle cx="38" cy="36" r="1.5" fill="#FFE9A0"/><circle cx="31" cy="42" r="1.5" fill="#FFE9A0"/>
      <circle cx="42" cy="28" r="1.5" fill="#FFE9A0"/>''',
    # Architectural: a building outline.
    "bvArchitectural": f'''<path d="M 16 48 L 16 26 L 32 16 L 48 26 L 48 48 Z" {W}/>
      <path d="M 26 48 L 26 36 L 38 36 L 38 48" {W}/>''',
    # Toon: a ball in two flat tones with a hard edge.
    "bvToonMaterial": '''<circle cx="32" cy="32" r="18" fill="#FFFFFF"/>
      <path d="M 32 14 A 18 18 0 0 1 32 50 A 12 18 0 0 0 32 14 Z" fill="#7FB8C4"/>
      <circle cx="32" cy="32" r="18" fill="none" stroke="#062A35" stroke-width="3"/>''',
    # Shadow catcher: a ball and its shadow on a see-through floor.
    "bvMatteShadowCatcher": f'''<path d="M 10 46 L 54 46" {W} stroke-dasharray="4 4"/>
      <ellipse cx="38" cy="46" rx="14" ry="4" fill="#062A35"/>
      <circle cx="28" cy="30" r="10" {F}/>''',
    # SubSurfaceScatter: a glowing ball with light inside.
    "bvSubSurfaceScatter": '''<circle cx="32" cy="32" r="18" fill="#F7C9A8"/>
      <circle cx="32" cy="32" r="10" fill="#FF8F6B" opacity="0.8"/>
      <circle cx="32" cy="32" r="4" fill="#FFFFFF"/>''',
    # Store to AOV: an arrow into a layer (colour / value / number).
    "bvStoreColorToAOV": f'''<path d="M 32 12 L 32 30 M 25 23 L 32 30 L 39 23" {W}/>
      <path d="M 14 38 L 32 46 L 50 38 L 32 30 Z" fill="#FF8A5B"/>''',
    "bvStoreScalarToAOV": f'''<path d="M 32 12 L 32 30 M 25 23 L 32 30 L 39 23" {W}/>
      <path d="M 14 38 L 32 46 L 50 38 L 32 30 Z" fill="#BBBBBB"/>''',
    "bvStoreIntegerToAOV": f'''<path d="M 32 12 L 32 30 M 25 23 L 32 30 L 39 23" {W}/>
      <path d="M 14 38 L 32 46 L 50 38 L 32 30 Z" fill="#5A8CFF"/>
      <text x="32" y="43" font-size="10" font-family="Arial" font-weight="bold" text-anchor="middle" fill="#FFFFFF">1</text>''',
    # UV projection: a projector beam onto a grid.
    "bvUVProjection": f'''<path d="M 12 18 L 30 28 L 30 36 L 12 46 Z" {F}/>
      <path d="M 36 20 L 52 20 L 52 44 L 36 44 Z M 44 20 L 44 44 M 36 32 L 52 32" {W} stroke-width="3"/>''',
    # Flakes: scattered tilted chips.
    "bvFlakes": '''<rect x="16" y="18" width="8" height="5" fill="#FFFFFF" transform="rotate(20 20 20)"/>
      <rect x="36" y="16" width="8" height="5" fill="#FFE9A0" transform="rotate(-30 40 18)"/>
      <rect x="26" y="32" width="8" height="5" fill="#FFFFFF" transform="rotate(50 30 34)"/>
      <rect x="42" y="38" width="8" height="5" fill="#BFE6FF" transform="rotate(10 46 40)"/>
      <rect x="14" y="42" width="8" height="5" fill="#FFE9A0" transform="rotate(-15 18 44)"/>''',
    # Shader switch: three inputs, one picked.
    "bvShaderSwitch": f'''<circle cx="16" cy="20" r="4" {F}/><circle cx="16" cy="32" r="4" {F}/><circle cx="16" cy="44" r="4" {F}/>
      <path d="M 20 32 L 40 32 M 40 32 L 50 32" {W}/><circle cx="48" cy="32" r="5" {F}/>''',
    # Add shader: two balls joined by a plus.
    "bvAddShader": f'''<circle cx="16" cy="32" r="9" {F}/><circle cx="48" cy="32" r="9" {F} opacity="0.6"/>
      <path d="M 32 25 L 32 39 M 25 32 L 39 32" {W}/>''',
    # Particle info: a spray of dots, one picked out.
    "bvParticleInfo": f'''<circle cx="18" cy="44" r="4" {F}/><circle cx="28" cy="30" r="5" {F}/><circle cx="40" cy="40" r="3" {F}/>
      <circle cx="44" cy="20" r="7" fill="none" stroke="#FFFFFF" stroke-width="3"/><circle cx="44" cy="20" r="3" {F}/>''',
    # Noise: wobbly lines.
    "bvNoise": f'''<path d="M 14 24 q 6 -8 12 0 t 12 0 t 12 0" {W}/>
      <path d="M 14 34 q 6 -8 12 0 t 12 0 t 12 0" {W} opacity="0.75"/>
      <path d="M 14 44 q 6 -8 12 0 t 12 0 t 12 0" {W} opacity="0.5"/>''',
    # Noise Lab: a Mandelbrot-like outline.
    "bvNoiseLab": f'''<circle cx="38" cy="32" r="11" {F}/><circle cx="23" cy="32" r="6" {F}/><circle cx="15" cy="32" r="2.5" {F}/>
      <circle cx="38" cy="18" r="3" {F}/><circle cx="38" cy="46" r="3" {F}/>''',
    # Tissue: muscle bundles with fibre lines.
    "bvTissue": f'''<path d="M 12 22 Q 32 14 52 22" {W}/><path d="M 12 32 Q 32 24 52 32" {W}/><path d="M 12 42 Q 32 34 52 42" {W}/>
      <path d="M 18 48 Q 30 44 46 50" {W} opacity="0.6"/>''',
    # Surface Pattern: a woven grid.
    "bvSurfacePattern": f'''<rect x="14" y="16" width="16" height="7" {F}/><rect x="34" y="16" width="16" height="7" {F} opacity="0.6"/>
      <rect x="14" y="28" width="16" height="7" {F} opacity="0.6"/><rect x="34" y="28" width="16" height="7" {F}/>
      <rect x="14" y="40" width="16" height="7" {F}/><rect x="34" y="40" width="16" height="7" {F} opacity="0.6"/>''',
    # MNode: a small node network (three boxes wired into one).
    "bvMNode": f'''<rect x="10" y="14" width="14" height="10" rx="2" {F}/><rect x="10" y="40" width="14" height="10" rx="2" {F}/>
      <rect x="40" y="27" width="14" height="10" rx="2" {F}/><path d="M 24 19 Q 32 19 40 32" {W}/><path d="M 24 45 Q 32 45 40 32" {W}/>''',
}

BADGE = '''<?xml version="1.0" encoding="UTF-8"?>
<!-- {name}: generated by tools/make_node_icons.py (edit the symbol there). -->
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">
  <defs>
    <linearGradient id="badge" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#2EC4B6"/>
      <stop offset="1" stop-color="#0E5A73"/>
    </linearGradient>
  </defs>
  <rect x="3" y="3" width="58" height="58" rx="12" fill="url(#badge)" stroke="#06202F" stroke-width="2"/>
  {glyph}
</svg>
'''


def tidy(glyph):
    # A symbol may override the default line width: keep only the last stroke-width in a tag.
    def fix(tag):
        t = tag.group(0)
        widths = re.findall(r'stroke-width="[^"]*"', t)
        for w in widths[:-1]:
            t = t.replace(w + " ", "", 1)
        return t
    return re.sub(r"<[^>]+>", fix, glyph)


def main():
    for name, glyph in GLYPHS.items():
        glyph = tidy(glyph)
        with open(os.path.join(ICONS, name + ".svg"), "w", encoding="utf-8", newline="\n") as f:
            f.write(BADGE.format(name=name, glyph=glyph))
        print("wrote", name + ".svg")


if __name__ == "__main__":
    main()
