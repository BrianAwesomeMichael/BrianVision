"""White furnace check for the Standard Material.

Renders `bvrender --scene furnace` and prints the average brightness in the middle of each
ball. In a uniform white sky every material should come out at 1.0 if it conserves energy.
Below 1 = the material loses light, above 1 = it invents light.

    python tools/furnace_check.py [extra bvrender options]
"""

import os
import struct
import subprocess
import sys

NAMES = ["diffuse", "plastic r0.3", "metal r0.05", "metal r0.5", "glass r0",
         "glass r0.3", "coat on plastic", "subsurface", "sheen on plastic", "thin translucent",
         "half opacity", "anisotropic metal", "beckmann metal r0.5", "beckmann glass r0.3",
         "beckmann coat r0.3", "glass skip inside"]
# "glass skip inside" (Redshift's Skip Inside Reflections) loses the light that would reflect inside
# the glass on purpose: it reads below 1.
# BV_FURNACE_FULL=1: two more balls drawn by the full programs (rough diffuse; Ashikhmin-Shirley metal, which
# has no shadowing between microfacets and so isn't expected to read exactly 1).
if os.environ.get("BV_FURNACE_FULL"):
    NAMES += ["rough diffuse r1", "ashikhmin metal r0.5"]
PER_ROW = 6


def read_exr_rgb(path):
    """Reads the uncompressed float EXR that bvrender writes. Returns (w, h, {channel: rows})."""
    d = open(path, "rb").read()
    pos = 8
    attrs = {}
    while d[pos] != 0:
        e = d.index(b"\0", pos); name = d[pos:e].decode(); pos = e + 1
        e = d.index(b"\0", pos); pos = e + 1
        size = struct.unpack_from("<i", d, pos)[0]; pos += 4
        attrs[name] = d[pos:pos + size]; pos += size
    pos += 1
    chl = attrs["channels"]; chans = []; p = 0
    while chl[p] != 0:
        e = chl.index(b"\0", p); chans.append(chl[p:e].decode()); p = e + 1 + 16
    x0, y0, x1, y1 = struct.unpack("<4i", attrs["dataWindow"])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    offsets = struct.unpack_from("<%dQ" % h, d, pos)
    img = {c: [None] * h for c in chans}
    for off in offsets:
        y, _ = struct.unpack_from("<ii", d, off)
        data = struct.unpack_from("<%df" % (w * len(chans)), d, off + 8)
        for i, c in enumerate(chans):
            img[c][y] = data[i * w:(i + 1) * w]
    return w, h, img


def project(x, y, z, w, h, focal_mm=35.0, film_mm=36.0, cam_z=150.0):
    """Pixel position of a point for the furnace scene's camera (looking down -z from z=150)."""
    depth = cam_z - z
    half_w = depth * (film_mm * 0.5) / focal_mm
    half_h = half_w * h / w
    px = (x / half_w * 0.5 + 0.5) * w
    py = (0.5 - y / half_h * 0.5) * h
    return int(px), int(py)


def main():
    exe = r"C:\build\BrianVision\RelWithDebInfo\bvrender.exe"
    extra = sys.argv[1:]  # extra bvrender options, e.g. --sss-steps 8192 or --scene furnace-mesh
    out = os.path.join(os.environ.get("TEMP", "."), "bv_furnace.exr")
    subprocess.run([exe, "--scene", "furnace", "--spp", "1024", "--width", "960", "--height", "540",
                    "--gi", "64", "--reflection", "64", "--refraction", "64", "--total", "128", "--out", out] + extra,
                   check=True, stdout=subprocess.DEVNULL)
    w, h, img = read_exr_rgb(out)
    print("material             centre  whole ball  R/G/B whole   (1.00 = conserves energy)")
    for i, name in enumerate(NAMES):
        row, col = divmod(i, PER_ROW)
        x, y = (col - (PER_ROW - 1) * 0.5) * 22.0, 20.0 - 20.0 * row
        cx, cy = project(x, y, 0.0, w, h)
        ex, _ = project(x + 9.0, y, 0.0, w, h)
        r_px = (ex - cx) * 0.95  # stay just inside the silhouette
        centre, nc = 0.0, 0
        rgb, nd = [0.0, 0.0, 0.0], 0
        for py in range(int(cy - r_px), int(cy + r_px) + 1):
            for px in range(int(cx - r_px), int(cx + r_px) + 1):
                d2 = (px - cx) ** 2 + (py - cy) ** 2
                if d2 > r_px * r_px:
                    continue
                v = (img["R"][py][px], img["G"][py][px], img["B"][py][px])
                for k in range(3):
                    rgb[k] += v[k]
                nd += 1
                if d2 <= 36:
                    centre += sum(v) / 3.0
                    nc += 1
        rgb = [c / nd for c in rgb]
        print("%-20s %5.3f   %5.3f       %.3f %.3f %.3f" % (name, centre / nc, sum(rgb) / 3.0, *rgb))


if __name__ == "__main__":
    main()
