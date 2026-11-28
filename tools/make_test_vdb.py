"""Writes a small OpenVDB file for tests: a soft ball of fog (density 1 in the middle, fading to 0 at the edge),
one float grid "density", uncompressed, file format 224 (as OpenVDB 10 writes it). Voxels 1 unit; the ball sits at
voxel (40, 40, 40) with radius RADIUS voxels, so it lies in OpenVDB's first 128^3 node.

    python tools/make_test_vdb.py out.vdb [radius [vx]]    (vx: also a vector grid v = (vx, 0, 0) in the ball)

Written from the OpenVDB file format, independently of BrianVision's reader, so a mismatch shows up as a test
failure rather than two halves of the same mistake agreeing (the reader is also checked on real files)."""
import struct
import sys

out = sys.argv[1]
RADIUS = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0
CENTRE = (40.0, 40.0, 40.0)


def density(x, y, z):
    d = ((x - CENTRE[0]) ** 2 + (y - CENTRE[1]) ** 2 + (z - CENTRE[2]) ** 2) ** 0.5 / RADIUS
    return max(0.0, min(1.0, 2.0 * (1.0 - d)))  # 1 inside half the radius, fading to 0 at the radius


def s(text):
    b = text.encode("latin1")
    return struct.pack("<I", len(b)) + b


# Leaves (8^3) with something in them, in internal-node order (x major, then y, then z).
leaves = []
for lx in range(0, 128, 8):
    for ly in range(0, 128, 8):
        for lz in range(0, 128, 8):
            vals = [density(lx + i, ly + j, lz + k) for i in range(8) for j in range(8) for k in range(8)]
            if any(v > 0.0 for v in vals):
                leaves.append(((lx, ly, lz), vals))


def mask_words(bits, count):
    words = [0] * (count // 64)
    for b in bits:
        words[b >> 6] |= 1 << (b & 63)
    return struct.pack("<%dQ" % len(words), *words)


def values_block(vals):
    return struct.pack("<b", 6) + struct.pack("<%df" % len(vals), *vals)  # 6 = all values stored


VELOCITY = None
if len(sys.argv) > 3:  # a third argument: also a vector grid "v" = (vx, 0, 0) everywhere the ball is
    VELOCITY = (float(sys.argv[3]), 0.0, 0.0)

lo = [min(o[k] + i for o, vals in leaves for n, v in enumerate(vals) if v > 0 for i in [(n >> (6 - 3 * k)) & 7]) for k in range(3)]
hi = [max(o[k] + i for o, vals in leaves for n, v in enumerate(vals) if v > 0 for i in [(n >> (6 - 3 * k)) & 7]) for k in range(3)]
child_bits = [((o[0] >> 3) << 8) | ((o[1] >> 3) << 4) | (o[2] >> 3) for o, _ in leaves]
order = sorted(range(len(leaves)), key=lambda i: child_bits[i])


def grid_bytes(start, name, gtype, comps, leaf_values, cls):
    """One grid's descriptor and data, starting at file offset `start`. leaf_values(i) -> per-voxel values (comps each)."""
    desc = s(name) + s(gtype) + s("")
    pos = start + len(desc) + 24
    g = struct.pack("<I", 0)  # compression: none
    g += struct.pack("<I", 3) + s("class") + s("string") + s(cls)
    g += s("file_bbox_min") + s("vec3i") + struct.pack("<I3i", 12, *lo) + s("file_bbox_max") + s("vec3i") + struct.pack("<I3i", 12, *hi)
    g += s("UniformScaleMap") + struct.pack("<15d", 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.5, 0.5, 0.5)
    g += struct.pack("<i", 1) + struct.pack("<%df" % comps, *([0.0] * comps)) + struct.pack("<II", 0, 1)
    g += struct.pack("<3i", 0, 0, 0)
    g += mask_words([0], 32768) + mask_words([], 32768) + values_block([0.0] * (32768 * comps))  # 4096^3 node
    g += mask_words(child_bits, 4096) + mask_words([], 4096) + values_block([0.0] * (4096 * comps))  # 128^3 node
    for i in order:
        g += mask_words([n for n, v in enumerate(leaves[i][1]) if v > 0.0], 512)
    block = pos + len(g)
    for i in order:
        g += mask_words([n for n, v in enumerate(leaves[i][1]) if v > 0.0], 512) + values_block(leaf_values(i))
    return desc + struct.pack("<qqq", pos, block, pos + len(g)) + g


header = struct.pack("<qI", 0x56444220, 224) + struct.pack("<II", 10, 0) + b"\x01"
header += b"00000000-0000-4000-8000-000000000000" + struct.pack("<I", 0)  # uuid, no file metadata
header += struct.pack("<i", 2 if VELOCITY else 1)
body = grid_bytes(len(header), "density", "Tree_float_5_4_3", 1, lambda i: leaves[i][1], "fog volume")
if VELOCITY:
    body += grid_bytes(len(header) + len(body), "v", "Tree_vec3s_5_4_3", 3,
                       lambda i: [c for v in leaves[i][1] for c in (VELOCITY if v > 0.0 else (0.0, 0.0, 0.0))], "unknown")
with open(out, "wb") as f:
    f.write(header + body)
print("wrote %s: %d leaves%s" % (out, len(leaves), ", velocity %s" % (VELOCITY,) if VELOCITY else ""))