"""Render View colour management check: the plugin's display (the OCIO view baked to a table by
brianvision/ocio.py, looked up in RenderSession.cpp) against OpenColorIO itself, headless.

    "C:/Program Files/Autodesk/Maya2026/bin/mayapy.exe" tools/ocio_display_check.py

Writes renders/ocio_colours.exr (4096 random colours, up to 8x white), shows it through
bvRenderView -loadImage and compares every byte with OCIO's answer for the scene's view.
Passes when 99% are within 2.5/255 and none is off by 20/255 or more."""
import os, sys, struct, json, time, random, array, ctypes
os.environ["MAYA_MODULE_PATH"] = "C:/build/BrianVision/maya" + os.pathsep + os.environ.get("MAYA_MODULE_PATH", "")
import maya.standalone
maya.standalone.initialize(name="python")
import maya.cmds as cmds

HERE = os.path.dirname(os.path.abspath(__file__))
EXR = os.path.join(HERE, "..", "renders", "ocio_colours.exr").replace("\\", "/")
W = H = 64


def write_exr(path, w, h, rgba):
    def attr(name, typ, data):
        return name.encode() + b"\0" + typ.encode() + b"\0" + struct.pack("<i", len(data)) + data
    chans = b"".join(c.encode() + b"\0" + struct.pack("<iBBBBii", 2, 0, 0, 0, 0, 1, 1) for c in "ABGR") + b"\0"
    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    head = struct.pack("<ii", 20000630, 2)
    head += attr("channels", "chlist", chans) + attr("compression", "compression", b"\0")
    head += attr("dataWindow", "box2i", box) + attr("displayWindow", "box2i", box)
    head += attr("lineOrder", "lineOrder", b"\0") + attr("pixelAspectRatio", "float", struct.pack("<f", 1))
    head += attr("screenWindowCenter", "v2f", struct.pack("<ff", 0, 0)) + attr("screenWindowWidth", "float", struct.pack("<f", 1))
    head += b"\0"
    line_bytes = 8 + w * 4 * 4
    start = len(head) + 8 * h
    out = bytearray(head)
    for y in range(h):
        out += struct.pack("<Q", start + y * line_bytes)
    for y in range(h):
        out += struct.pack("<ii", y, w * 16)
        for c in (3, 2, 1, 0):  # A B G R
            out += struct.pack("<%df" % w, *[rgba[(y * w + x) * 4 + c] for x in range(w)])
    open(path, "wb").write(out)


random.seed(7)
pix = []
for _ in range(W * H):
    pix += [random.choice([random.random() * 0.02, random.random() * 0.3, random.random(), random.random() * 8]) for _ in range(3)] + [1.0]
write_exr(EXR, W, H, pix)

cmds.loadPlugin("BrianVision")
cmds.colorManagementPrefs(e=True, cmEnabled=True)
cmds.setAttr("defaultRenderGlobals.currentRenderer", "brianvision", type="string")
cmds.polySphere()
cmds.bvRenderView(start=True, camera="perspShape", width=64, height=64, samples=4)
t0 = time.time()
while json.loads(cmds.bvRenderView(status=True))["running"] and time.time() - t0 < 120:
    time.sleep(0.05)
print("view:", json.loads(cmds.bvRenderView(status=True)).get("view"))

loaded = json.loads(cmds.bvRenderView(loadImage=EXR, channel="rgb"))
data = ctypes.string_at(loaded["address"], W * H * 4)

from brianvision import ocio as bvo
config, _ = bvo._config()
d, v = bvo.display_and_view()
cpu = config.getProcessor(bvo.ocio.DisplayViewTransform(src=bvo.rendering_space(), display=d, view=v)).getDefaultCPUProcessor()
ref = array.array("f", [p for i, p in enumerate(pix) if i % 4 != 3])
cpu.applyRGB(ref)
# The display buffer is BGRA; score both row orders and keep the better one.
def score(flip):
    e = []
    for i in range(W * H):
        y, x = divmod(i, W)
        row = (H - 1 - y) if flip else y
        b = data[(row * W + x) * 4: (row * W + x) * 4 + 3]
        shown = [b[2], b[1], b[0]]
        want = [min(max(ref[i * 3 + c], 0), 1) * 255 for c in range(3)]
        e.append((max(abs(shown[c] - want[c]) for c in range(3)), i, shown, [round(w_) for w_ in want]))
    return sorted(e, reverse=True)
e = min(score(False), score(True), key=lambda s: sum(t[0] for t in s))
vals = sorted(t[0] for t in e)
print("bytes vs OCIO: median %.2f, 99%% %.2f, worst %.2f" % (vals[len(vals) // 2], vals[int(len(vals) * 0.99)], vals[-1]))
for err, i, shown, want in e[:5]:
    print("  input", [round(p, 3) for p in pix[i * 4:i * 4 + 3]], "shown", shown, "ocio", want)
ok = vals[int(len(vals) * 0.99)] < 2.5 and vals[-1] < 20
print("RESULT", "OK" if ok else "FAIL")

sys.exit(0 if ok else 1)
