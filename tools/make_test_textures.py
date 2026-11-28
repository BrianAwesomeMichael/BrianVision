"""Writes the small test images the bvrender test scenes use, into tests/textures/.

    python -I tools/make_test_textures.py

Pure Python (no packages needed). Images:
    checker.png           sRGB colour checker (base colour)
    tiles_1001.png/1002   two UDIM tiles with different colours and numbers of squares
    rough_stripes.png     roughness stripes (data, 0..1)
    height_bumps.png      a grid of round bumps (height, for bump mapping)
    normal_bumps.png      the same bumps as a tangent-space normal map (OpenGL: green = up)
    film_thickness.png    smooth gradient for thin-film thickness
    sky_sun.hdr           latitude-longitude sky with a small, very bright sun (dome light test)
"""

import math
import os
import struct
import zlib

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "textures")


def write_png(path, w, h, pixel):
    """pixel(x, y) -> (r, g, b) as 0..255 ints; y = 0 is the top row."""
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            row.extend(pixel(x, y))
        rows.append(bytes(row))

    def chunk(t, b):
        return struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b) & 0xFFFFFFFF)

    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    data += chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(data)


def write_hdr(path, w, h, pixel):
    """Radiance .hdr, flat (uncompressed) scanlines. pixel(x, y) -> (r, g, b) linear floats."""
    out = bytearray(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n" % (h, w))
    for y in range(h):
        for x in range(w):
            r, g, b = pixel(x, y)
            m = max(r, g, b)
            if m < 1e-32:
                out.extend(b"\0\0\0\0")
                continue
            e = math.frexp(m)[1]
            scale = 256.0 / (2.0 ** e)
            out.extend(bytes([min(255, int(r * scale)), min(255, int(g * scale)), min(255, int(b * scale)), e + 128]))
    with open(path, "wb") as f:
        f.write(out)


def bump_height(u, v, n=8):
    """Round bumps on an n x n grid, 0..1."""
    fx, fy = (u * n) % 1.0 - 0.5, (v * n) % 1.0 - 0.5
    r = math.sqrt(fx * fx + fy * fy) / 0.4
    return 0.0 if r >= 1.0 else 0.5 * (1.0 + math.cos(math.pi * r))


def main():
    os.makedirs(OUT, exist_ok=True)
    s = 256

    def checker(x, y):
        on = ((x // 32) + (y // 32)) % 2 == 0
        return (230, 220, 200) if on else (60, 90, 160)
    write_png(os.path.join(OUT, "checker.png"), s, s, checker)

    def tile(colour_a, colour_b, n):
        def f(x, y):
            on = ((x * n // s) + (y * n // s)) % 2 == 0
            return colour_a if on else colour_b
        return f
    write_png(os.path.join(OUT, "tiles_1001.png"), s, s, tile((220, 60, 50), (240, 230, 220), 4))
    write_png(os.path.join(OUT, "tiles_1002.png"), s, s, tile((40, 150, 70), (240, 230, 220), 8))

    write_png(os.path.join(OUT, "rough_stripes.png"), s, s,
              lambda x, y: (int(255 * (0.08 + 0.7 * ((x // 32) % 2))),) * 3)

    def height(x, y):
        h = bump_height((x + 0.5) / s, 1.0 - (y + 0.5) / s)
        return (int(255 * h),) * 3
    write_png(os.path.join(OUT, "height_bumps.png"), s, s, height)

    def normal(x, y):
        # Slope of the height field in u and v (v up), turned into an OpenGL-style normal.
        u, v, e = (x + 0.5) / s, 1.0 - (y + 0.5) / s, 1.0 / s
        k = 0.02  # slope per unit of UV: steepest tilt about 30 degrees
        dhdu = (bump_height(u + e, v) - bump_height(u - e, v)) / (2 * e) * k
        dhdv = (bump_height(u, v + e) - bump_height(u, v - e)) / (2 * e) * k
        nx, ny, nz = -dhdu, -dhdv, 1.0
        ln = math.sqrt(nx * nx + ny * ny + nz * nz)
        return tuple(int(255 * (c / ln * 0.5 + 0.5)) for c in (nx, ny, nz))
    write_png(os.path.join(OUT, "normal_bumps.png"), s, s, normal)

    write_png(os.path.join(OUT, "film_thickness.png"), s, s,
              lambda x, y: (int(255 * (0.25 + 0.75 * y / (s - 1))),) * 3)

    # Sky: blue zenith, pale horizon, dark ground, and a sun about 1 degree across that is
    # thousands of times brighter than the sky (what real HDRIs look like).
    w, h = 512, 256
    sun_dir = (0.45, 0.55, -0.7)
    ln = math.sqrt(sum(c * c for c in sun_dir))
    sun_dir = tuple(c / ln for c in sun_dir)
    cos_sun = math.cos(math.radians(1.2))

    def sky(x, y):
        u, v = (x + 0.5) / w, (y + 0.5) / h
        theta, phi = math.pi * v, 2 * math.pi * (u - 0.5)
        d = (math.sin(theta) * math.sin(phi), math.cos(theta), -math.sin(theta) * math.cos(phi))
        if sum(a * b for a, b in zip(d, sun_dir)) >= cos_sun:
            return (9000.0, 8500.0, 7600.0)
        if d[1] >= 0:
            t = math.sqrt(d[1])
            return tuple((1 - t) * hz + t * zn for hz, zn in zip((0.9, 0.95, 1.0), (0.25, 0.45, 1.0)))
        t = min(1.0, -d[1] * 8)
        return tuple((1 - t) * hz + t * gr for hz, gr in zip((0.9, 0.95, 1.0), (0.25, 0.23, 0.2)))
    write_hdr(os.path.join(OUT, "sky_sun.hdr"), w, h, sky)
    print("wrote test textures to", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
