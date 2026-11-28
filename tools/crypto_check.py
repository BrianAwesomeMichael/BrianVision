"""Cryptomatte check: reads an EXR written by BrianVision and checks it against the Cryptomatte spec
(1.2) with its own decoder (not BrianVision's code).

    python -I tools/crypto_check.py file.exr

Checks, per Cryptomatte type in the file:
- header metadata: name, hash = MurmurHash3_32, conversion = uint32_to_float32, manifest; the key is
  the first 7 hex digits of the layer name's hash
- every manifest entry's hex ID is MurmurHash3 of its name (with the float exponent fix)
- every ID in the rank layers is in the manifest; coverage per pixel adds up to 0..1
- ranks are sorted (coverage never goes up from one rank to the next)
Prints the names covering the most pixels. Reads uncompressed, ZIP and ZIPS EXRs, half and float.
"""

import json
import struct
import sys
import zlib


def murmur3(data, seed=0):
    data = data.encode("utf-8")
    c1, c2 = 0xcc9e2d51, 0x1b873593
    h = seed
    n = len(data) // 4
    for i in range(n):
        k = struct.unpack_from("<I", data, i * 4)[0]
        k = (k * c1) & 0xffffffff
        k = ((k << 15) | (k >> 17)) & 0xffffffff
        k = (k * c2) & 0xffffffff
        h ^= k
        h = ((h << 13) | (h >> 19)) & 0xffffffff
        h = (h * 5 + 0xe6546b64) & 0xffffffff
    tail = data[n * 4:]
    k = 0
    if len(tail) >= 3:
        k ^= tail[2] << 16
    if len(tail) >= 2:
        k ^= tail[1] << 8
    if len(tail) >= 1:
        k ^= tail[0]
        k = (k * c1) & 0xffffffff
        k = ((k << 15) | (k >> 17)) & 0xffffffff
        k = (k * c2) & 0xffffffff
        h ^= k
    h ^= len(data)
    h ^= h >> 16
    h = (h * 0x85ebca6b) & 0xffffffff
    h ^= h >> 13
    h = (h * 0xc2b2ae35) & 0xffffffff
    h ^= h >> 16
    return h


def id_bits(name):
    h = murmur3(name)
    e = (h >> 23) & 255
    if e == 0 or e == 255:
        h ^= 1 << 23
    return h


def read_exr(path):
    d = open(path, "rb").read()
    pos = 8
    attrs = {}
    while d[pos] != 0:
        e = d.index(b"\0", pos); name = d[pos:e].decode(); pos = e + 1
        e = d.index(b"\0", pos); typ = d[pos:e].decode(); pos = e + 1
        size = struct.unpack_from("<i", d, pos)[0]; pos += 4
        attrs[name] = (typ, d[pos:pos + size]); pos += size
    pos += 1
    chl = attrs["channels"][1]
    chans = []
    p = 0
    while chl[p] != 0:
        e = chl.index(b"\0", p)
        ptype = struct.unpack_from("<i", chl, e + 1)[0]
        chans.append((chl[p:e].decode(), ptype))
        p = e + 1 + 16
    x0, y0, x1, y1 = struct.unpack("<4i", attrs["dataWindow"][1])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    comp = attrs["compression"][1][0]
    lines = {0: 1, 1: 1, 2: 1, 3: 16}[comp]
    nblocks = (h + lines - 1) // lines
    offsets = struct.unpack_from("<%dQ" % nblocks, d, pos)
    img = {c: [] for c, _ in chans}
    for off in offsets:
        y, size = struct.unpack_from("<ii", d, off)
        raw = d[off + 8:off + 8 + size]
        n = min(lines, h - (y - y0))
        expected = sum(w * n * (2 if t == 1 else 4) for _, t in chans)
        if comp != 0 and len(raw) < expected:
            if comp == 1:  # RLE: count < 0 = that many literal bytes; else count + 1 copies of one byte
                t = bytearray()
                i = 0
                while i < len(raw):
                    c = raw[i] - 256 if raw[i] > 127 else raw[i]
                    if c < 0:
                        t += raw[i + 1:i + 1 - c]
                        i += 1 - c
                    else:
                        t += bytes([raw[i + 1]]) * (c + 1)
                        i += 2
            else:
                t = bytearray(zlib.decompress(raw))
            for i in range(1, len(t)):  # undo the predictor
                t[i] = (t[i - 1] + t[i] - 128) & 255
            half = (len(t) + 1) // 2
            out = bytearray(len(t))
            out[0::2] = t[:half]
            out[1::2] = t[half:]
            raw = bytes(out)
        p = 0
        for row in range(n):
            for c, t in chans:
                if t == 1:
                    vals = struct.unpack_from("<%de" % w, raw, p); p += 2 * w
                else:
                    vals = struct.unpack_from("<%df" % w, raw, p); p += 4 * w
                img[c].append(vals)
    return w, h, attrs, img


def main():
    path = sys.argv[1]
    w, h, attrs, img = read_exr(path)
    ok = True

    def check(cond, what):
        nonlocal ok
        print(("OK    " if cond else "FAIL  ") + what)
        ok = ok and cond

    keys = sorted({k.split("/")[1] for k in attrs if k.startswith("cryptomatte/")})
    check(bool(keys), "file has Cryptomatte metadata (%d types)" % len(keys))
    for key in keys:
        get = lambda f: attrs["cryptomatte/%s/%s" % (key, f)][1].decode()
        name = get("name")
        check(key == ("%08x" % murmur3(name))[:7], "%s: key %s matches its name" % (name, key))
        check(get("hash") == "MurmurHash3_32" and get("conversion") == "uint32_to_float32", name + ": hash/conversion")
        manifest = json.loads(get("manifest"))
        bad = [n for n, hx in manifest.items() if int(hx, 16) != id_bits(n)]
        check(not bad, "%s: %d manifest IDs match MurmurHash3 of their names %s" % (name, len(manifest), bad[:3]))
        by_bits = {int(hx, 16): n for n, hx in manifest.items()}
        ranks = sorted({c.split(".")[0] for c in img if c.startswith(name) and c.split(".")[0] != name})
        check(len(ranks) >= 1, "%s: rank layers %s" % (name, ", ".join(ranks)))
        unknown, worst_sum, unsorted = set(), 0.0, 0
        area = {}
        for y in range(h):
            for x in range(w):
                total, prev = 0.0, 2.0
                for layer in ranks:
                    for idc, covc in (("R", "G"), ("B", "A")):
                        cov = img[layer + "." + covc][y][x]
                        if cov <= 0:
                            continue
                        bits = struct.unpack("<I", struct.pack("<f", img[layer + "." + idc][y][x]))[0]
                        if bits not in by_bits:
                            unknown.add(bits)
                        else:
                            area[by_bits[bits]] = area.get(by_bits[bits], 0.0) + cov
                        if cov > prev + 1e-6:
                            unsorted += 1
                        prev = cov
                        total += cov
                worst_sum = max(worst_sum, total)
        check(not unknown, "%s: every ID in the image is in the manifest" % name)
        check(worst_sum <= 1.0001, "%s: coverage per pixel at most 1 (largest %.4f)" % (name, worst_sum))
        check(unsorted == 0, "%s: ranks sorted by coverage" % name)
        top = sorted(area.items(), key=lambda kv: -kv[1])[:6]
        print("      biggest: " + ", ".join("%s %.0f px" % kv for kv in top))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
