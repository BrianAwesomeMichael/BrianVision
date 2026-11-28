"""Writes the fur test maps (Shared Groom Map Spec v2) as 16-bit RGBA PNGs into tests/fur/.

    python -I tools/make_fur_test_maps.py

Maps (all for a latitude-longitude UV sphere as bvrender's makeSphereMesh: u around from +X towards +Z,
v = 1 at the top), except the plane maps (u along +X, v along -Z: bvrender's makeFloor):

  sphere_groom.png  radial comb: every hair combed down (-V), away from the top pole.
  sphere_style.png  flatness 0.6, curl / clump / frizz 1.
  plane_groom.png   comb along +U; density (A) in four bands across U (1, 0.25, 1, 0), length (B) in four
                    bands along V (1, 0.5, 0.25, 0.75).
  plane_style.png   flatness 0.5; curl (G) rising across U, clump (B) rising along V, frizz (A) 0.5.
  head_groom.png    a head: part line along the top (the x = 0 plane, front to back); hair combed away from it
                    and down; bald below the hairline (A = 0 under 25 degrees below the equator); longer on top.
  head_style.png    flatness 0.85 (lying flat), curl 0.3, clump 1, frizz 0.3.
  head.fur.json     a preset that uses the two head maps.
Only the standard library is used (zlib + struct).
"""

import json
import math
import os
import struct
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "tests", "fur")


def write_png16(path, width, height, pixel):
    """pixel(x, y) -> (r, g, b, a) floats 0..1; row 0 = top of the image (v = 1)."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter: none
        for x in range(width):
            for c in pixel(x, y):
                raw += struct.pack(">H", max(0, min(65535, int(round(c * 65535.0)))))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 16, 6, 0, 0, 0)  # 16-bit RGBA
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


def uv_of(x, y, w, h):
    return (x + 0.5) / w, 1.0 - (y + 0.5) / h


def sphere_frame(u, v):
    """Point (unit sphere), east (+U) and north (+V) directions of the lat-long parameterisation."""
    phi = 2.0 * math.pi * u
    theta = math.pi * (1.0 - v)
    p = (math.sin(theta) * math.cos(phi), math.cos(theta), math.sin(theta) * math.sin(phi))
    east = (-math.sin(phi), 0.0, math.cos(phi))
    north = (-math.cos(theta) * math.cos(phi), math.sin(theta), -math.cos(theta) * math.sin(phi))
    return p, east, north


def encode_direction(d, east, north):
    du = sum(a * b for a, b in zip(d, east))
    dv = sum(a * b for a, b in zip(d, north))
    l = math.hypot(du, dv)
    if l < 1e-6:
        return 0.5, 0.5
    return 0.5 + 0.5 * du / l, 0.5 + 0.5 * dv / l


def main():
    os.makedirs(OUT, exist_ok=True)

    write_png16(os.path.join(OUT, "sphere_groom.png"), 64, 32, lambda x, y: (0.5, 0.0, 1.0, 1.0))
    write_png16(os.path.join(OUT, "sphere_style.png"), 8, 8, lambda x, y: (0.6, 1.0, 1.0, 1.0))

    # Colour maps (sRGB, read as colours): root colour in six muted bands around U; tips a pale version.
    bands = [(0.45, 0.25, 0.12), (0.20, 0.12, 0.08), (0.55, 0.42, 0.25), (0.35, 0.12, 0.06), (0.10, 0.09, 0.08),
             (0.60, 0.55, 0.50)]

    def sphere_color(x, y):
        u, _ = uv_of(x, y, 192, 8)
        r, g, b = bands[min(5, int(u * 6))]
        return r, g, b, 1.0

    def sphere_tip(x, y):
        u, _ = uv_of(x, y, 192, 8)
        r, g, b = bands[min(5, int(u * 6))]
        return min(1.0, r * 1.6 + 0.25), min(1.0, g * 1.6 + 0.22), min(1.0, b * 1.6 + 0.18), 1.0

    write_png16(os.path.join(OUT, "sphere_color.png"), 192, 8, sphere_color)
    write_png16(os.path.join(OUT, "sphere_tipcolor.png"), 192, 8, sphere_tip)

    def plane_groom(x, y):
        u, v = uv_of(x, y, 256, 256)
        density = (1.0, 0.25, 1.0, 0.0)[min(3, int(u * 4))]
        length = (1.0, 0.5, 0.25, 0.75)[min(3, int(v * 4))]
        return 1.0, 0.5, length, density

    write_png16(os.path.join(OUT, "plane_groom.png"), 256, 256, plane_groom)

    def plane_style(x, y):
        u, v = uv_of(x, y, 64, 64)
        return 0.5, u, v, 0.5

    write_png16(os.path.join(OUT, "plane_style.png"), 64, 64, plane_style)

    W, H = 512, 256

    def head_groom(x, y):
        u, v = uv_of(x, y, W, H)
        p, east, north = sphere_frame(u, v)
        lat = math.degrees(math.asin(max(-1.0, min(1.0, p[1]))))
        # Away from the part (the x = 0 plane), then down: on top mostly sideways, on the sides mostly down.
        side = 1.0 if p[0] >= 0.0 else -1.0
        top = max(0.0, p[1])
        d = (side * top, -(1.0 - top) - 0.2, 0.0)
        r, g = encode_direction(d, east, north)
        density = 1.0 if lat > -25.0 else 0.0
        length = 0.55 + 0.45 * top  # longer on top
        return r, g, length, density

    write_png16(os.path.join(OUT, "head_groom.png"), W, H, head_groom)
    write_png16(os.path.join(OUT, "head_style.png"), 8, 8, lambda x, y: (0.85, 0.3, 1.0, 0.3))

    preset = {
        "groomSpec": 2,
        "name": "head",
        "maps": {"groom": "head_groom.png", "style": "head_style.png", "uvSet": "map1"},
        "params": {
            "density": 250, "length": 7.0, "lengthVariance": 0.2, "thicknessRoot": 0.008, "thicknessTip": 0.003,
            "segments": 16, "defaultDirection": 270, "maxLean": 90, "directionNoise": 8, "directionNoiseScale": 2.0,
            "gravity": 0.25, "curlRadius": 0.15, "curlFrequency": 0.8, "curlRandomness": 0.4, "curlStart": 0.3,
            "clumpCount": 3000, "clumpAmount": 0.5, "clumpShape": 1.5, "frizzRoot": 0.0, "frizzTip": 0.1,
            "frizzFrequency": 1.5, "colorMode": "melanin", "melanin": 0.55, "pheomelanin": 0.35,
            "longitudinalRoughness": 0.25, "azimuthalRoughness": 0.4, "cuticleTilt": 3.0, "ior": 1.55,
            "valueVariation": 0.3, "seed": 3,
        },
    }
    with open(os.path.join(OUT, "head.fur.json"), "w") as f:
        json.dump(preset, f, indent=2)
    print("wrote maps to", os.path.normpath(OUT))


if __name__ == "__main__":
    sys.exit(main())
