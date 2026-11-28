"""Converts BrianVision EXRs to an sRGB PNG for quick viewing (docs, reports).

    python -I tools/exr_to_png.py out.png a.exr [b.exr ...]      (several EXRs are stacked top to bottom)
    options before the files: --exposure <stops>   --scale <n> (shrink by n, box filter)

Reads any compression bvrender / bvRender write (tools/crypto_check.py's reader). Standard library only.
"""

import os
import struct
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crypto_check import read_exr  # noqa: E402


def srgb(v):
    v = max(0.0, min(1.0, v))
    return 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055


def main(argv):
    exposure, scale, files = 0.0, 1, []
    i = 0
    while i < len(argv):
        if argv[i] == "--exposure":
            exposure = float(argv[i + 1])
            i += 2
        elif argv[i] == "--scale":
            scale = max(1, int(argv[i + 1]))
            i += 2
        else:
            files.append(argv[i])
            i += 1
    if len(files) < 2:
        print(__doc__)
        return 1
    out, inputs = files[0], files[1:]
    gain = 2.0 ** exposure
    rows, width = [], None
    for f in inputs:
        w, h, _, img = read_exr(f)
        chans = [img.get(c) or img.get("." + c) for c in "RGB"]
        ow, oh = w // scale, h // scale
        width = ow if width is None else min(width, ow)
        for y in range(oh):
            r = bytearray([0])
            for x in range(width):
                for ch in chans:
                    s = 0.0
                    for dy in range(scale):
                        row = ch[y * scale + dy]
                        for dx in range(scale):
                            s += row[x * scale + dx]
                    r.append(int(srgb(s / (scale * scale) * gain) * 255 + 0.5))
            rows.append(bytes(r))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, len(rows), 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(b"".join(rows), 6)) + chunk(b"IEND", b"")
    with open(out, "wb") as fh:
        fh.write(png)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
