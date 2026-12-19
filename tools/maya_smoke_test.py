"""Headless Maya test for the BrianVision plugin.

Builds a small scene in Maya 2026 without the GUI (mayapy), renders it with bvRender, and
writes renders/maya_smoke.exr. Checks that the plugin loads, the nodes and menu procedures
work, file textures, Maya lights and the dome come through, and the render isn't black.

    "C:/Program Files/Autodesk/Maya2026/bin/mayapy.exe" tools/maya_smoke_test.py

The plugin is loaded from the build folder (C:/build/BrianVision/maya), nothing is installed.
"""

import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
TEXTURES = os.path.join(ROOT, "tests", "textures").replace("\\", "/")
OUT = os.path.join(ROOT, "renders", "maya_smoke.exr").replace("\\", "/")

os.environ["MAYA_MODULE_PATH"] = "C:/build/BrianVision/maya" + os.pathsep + os.environ.get("MAYA_MODULE_PATH", "")

import maya.standalone  # noqa: E402

maya.standalone.initialize(name="python")
import maya.cmds as cmds  # noqa: E402
import maya.mel as mel  # noqa: E402


def check(cond, what):
    print(("OK    " if cond else "FAIL  ") + what)
    if not cond:
        sys.exit(1)


cmds.loadPlugin("BrianVision")
check(cmds.pluginInfo("BrianVision", q=True, loaded=True), "plugin loaded")
check(mel.eval("renderer -exists brianvision") == 1, "renderer registered")

# Floor with a checker file texture through a place2dTexture (tiling 8x8).
floor = cmds.polyPlane(width=300, height=300, sx=1, sy=1, name="floor")[0]
cmds.select(floor)
floor_mat = mel.eval("bvCreateStandardMaterial()")
tex = cmds.shadingNode("file", asTexture=True, name="checkerFile")
place = cmds.shadingNode("place2dTexture", asUtility=True)
cmds.connectAttr(place + ".outUV", tex + ".uvCoord")
cmds.connectAttr(place + ".outUvFilterSize", tex + ".uvFilterSize")
cmds.setAttr(place + ".repeatU", 8)
cmds.setAttr(place + ".repeatV", 8)
cmds.setAttr(tex + ".fileTextureName", TEXTURES + "/checker.png", type="string")
cmds.connectAttr(tex + ".outColor", floor_mat + ".base_color")
cmds.setAttr(floor_mat + ".refl_roughness", 0.5)

# Skin-like subsurface sphere.
ball = cmds.polySphere(radius=12, sx=64, sy=32, name="ball")[0]
cmds.move(-20, 12, 0, ball)
cmds.select(ball)
skin = mel.eval("bvCreateStandardMaterial()")
cmds.setAttr(skin + ".base_color", 0.8, 0.5, 0.4, type="double3")
cmds.setAttr(skin + ".ms_amount", 1.0)
cmds.setAttr(skin + ".ms_color", 0.85, 0.5, 0.4, type="double3")
cmds.setAttr(skin + ".refl_roughness", 0.35)

# Gold sphere with a Maya lambert on another object, to check other materials come through.
gold_ball = cmds.polySphere(radius=12, sx=64, sy=32, name="goldBall")[0]
cmds.move(20, 12, 0, gold_ball)
cmds.select(gold_ball)
gold = mel.eval("bvCreateStandardMaterial()")
cmds.setAttr(gold + ".metalness", 1.0)
cmds.setAttr(gold + ".base_color", 1.0, 0.71, 0.29, type="double3")
cmds.setAttr(gold + ".refl_roughness", 0.2)

cube = cmds.polyCube(width=10, height=10, depth=10, name="lambertCube")[0]
cmds.move(0, 5, 25, cube)
lam = cmds.shadingNode("lambert", asShader=True)
cmds.setAttr(lam + ".color", 0.2, 0.4, 0.9, type="double3")
cmds.select(cube)
cmds.hyperShade(assign=lam)

# Lights: HDRI dome and a Maya area light above.
dome = mel.eval("bvCreateDomeLight()")
if cmds.nodeType(dome) == "transform":
    dome = cmds.listRelatives(dome, shapes=True)[0]
dome_xf = cmds.listRelatives(dome, parent=True)[0]
cmds.setAttr(dome + ".tex0", TEXTURES + "/sky_sun.hdr", type="string")
cmds.setAttr(dome + ".multiplier", 0.6)
area_xf = cmds.shadingNode("areaLight", asLight=True)  # returns the transform
area = cmds.listRelatives(area_xf, shapes=True)[0]
cmds.xform(area_xf, translation=(0, 60, 20), rotation=(-90, 0, 0), scale=(15, 15, 15))
cmds.setAttr(area + ".intensity", 1.5)

# Camera.
cmds.xform("persp", translation=(0, 45, 110), worldSpace=True)
cmds.viewPlace("persp", lookAt=(0, 8, 0))

mel.eval("bvMakeCurrentRenderer()")
check(cmds.getAttr("defaultRenderGlobals.currentRenderer") == "brianvision", "current renderer set")
check(cmds.objExists("bvRenderGlobals"), "bvRenderGlobals exists")
cmds.setAttr("bvRenderGlobals.progressiveRenderingNumPasses", 128)
cmds.setAttr("bvRenderGlobals.finalRenderingMode", 0)  # progressive: the tests count samples
# Plain float, uncompressed EXR: exr_mean below reads that layout directly.
cmds.setAttr("bvRenderGlobals.exrCompression", 1)
cmds.setAttr("bvRenderGlobals.exrBits", 32)

for _old in (OUT, os.path.splitext(OUT)[0] + ".albedo.exr", os.path.splitext(OUT)[0] + ".normal.exr"):
    if os.path.exists(_old):
        os.remove(_old)  # (guides from builds that always wrote them beside the frame)
result = cmds.bvRender(camera="perspShape", width=640, height=360, output=OUT)
check(os.path.exists(OUT), "render written to " + OUT)
version = cmds.bvRender(version=True)
check(version.startswith("BrianVision 0.1 build 20"), "bvRender -version ('%s')" % version)
_head = open(OUT, "rb").read(4096)
check(b"software" in _head and version.encode() in _head and b"bv/gpu" in _head and b"bv/frame" in _head,
      "EXR header names the build, GPU and frame")
_guides = os.path.join(os.path.dirname(OUT), "_guides")
_stem = os.path.splitext(os.path.basename(OUT))[0]
check(not os.path.exists(os.path.splitext(OUT)[0] + ".albedo.exr") and
      not os.path.exists(os.path.join(_guides, _stem + ".albedo.exr")), "denoiser guides not written by default")
cmds.setAttr("bvRenderGlobals.writeDenoiseGuides", 1)
cmds.bvRender(camera="perspShape", width=64, height=36, samples=4, output=OUT)
check(os.path.exists(os.path.join(_guides, _stem + ".albedo.exr")) and
      os.path.exists(os.path.join(_guides, _stem + ".normal.exr")), "Write Denoiser Guides -> _guides folder")
cmds.setAttr("bvRenderGlobals.writeDenoiseGuides", 0)
for _f in (_stem + ".albedo.exr", _stem + ".normal.exr"):
    if os.path.exists(os.path.join(_guides, _f)):
        os.remove(os.path.join(_guides, _f))
# From here on files are compared byte for byte: leave the per-render header data (times...) out.
os.environ["BV_NO_EXR_INFO"] = "1"
cmds.bvRender(camera="perspShape", width=640, height=360, output=OUT)


def exr_mean(path):
    d = open(path, "rb").read()
    pos = 8
    attrs = {}
    while d[pos] != 0:
        e = d.index(b"\0", pos); name = d[pos:e].decode(); pos = e + 1
        e = d.index(b"\0", pos); pos = e + 1
        size = struct.unpack_from("<i", d, pos)[0]; pos += 4
        attrs[name] = d[pos:pos + size]; pos += size
    x0, y0, x1, y1 = struct.unpack("<4i", attrs["dataWindow"])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    offsets = struct.unpack_from("<%dQ" % h, d, pos + 1)
    total = 0.0
    for off in offsets:
        vals = struct.unpack_from("<%df" % (w * 4), d, off + 8)
        total += sum(vals[w:])  # skip the alpha channel (first in the file)
    return total / (w * h * 3)


mean = exr_mean(OUT)
check(mean > 0.02, "image isn't black (mean %.3f)" % mean)

# --- Render View window's path: background render with bvRenderView ---
import ctypes  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

# A bump2d on the floor through the new bump_input.
bump = cmds.shadingNode("bump2d", asUtility=True)
cmds.setAttr(tex + ".alphaIsLuminance", 1)
cmds.connectAttr(tex + ".outAlpha", bump + ".bumpValue")
cmds.connectAttr(bump + ".outNormal", floor_mat + ".bump_input")


def wait_for_render(limit=60.0):
    t0 = time.time()
    while json.loads(cmds.bvRenderView(status=True))["running"] and time.time() - t0 < limit:
        time.sleep(0.02)
    return json.loads(cmds.bvRenderView(status=True))


cmds.bvRenderView(start=True, camera="perspShape", width=320, height=180, samples=64)
st = wait_for_render()
check(not st["running"] and st["samples"] == 64 and not st["error"] and st["width"] == 320,
      "background render finished (%d samples, %.2f s)" % (st["samples"], st["seconds"]))

frame = json.loads(cmds.bvRenderView(frame=True, channel="rgb"))
w, h = frame["width"], frame["height"]
data = ctypes.string_at(frame["address"], w * h * 4)
check(sum(data[0::4]) / (w * h) > 10, "display image isn't black")
check(cmds.bvRenderView(frame=True, since=frame["version"]) == "", "no new image when nothing changed")

top = cmds.bvRenderView(pixel=(5, 2))
middle = cmds.bvRenderView(pixel=(160, 120))
check(top[3] < 0.01 and middle[3] > 0.99, "alpha: sky 0 (%.2f), floor 1 (%.2f)" % (top[3], middle[3]))

BG_OUT = os.path.join(ROOT, "renders", "maya_background.exr").replace("\\", "/")
if os.path.exists(BG_OUT):
    os.remove(BG_OUT)
cmds.bvRenderView(save=BG_OUT)
check(os.path.exists(BG_OUT), "saved " + BG_OUT)

# An EXR dropped on the window (e.g. Redshift's render) is shown exactly like the render.
loaded = json.loads(cmds.bvRenderView(loadImage=BG_OUT, channel="rgb"))
check(loaded["width"] == w and loaded["height"] == h, "loadImage reads the saved EXR (%dx%d)" % (w, h))
ldata = ctypes.string_at(loaded["address"], w * h * 4)
diff = sum(abs(a - b) for a, b in zip(ldata, data)) / float(len(data))
check(diff < 1.0, "loaded EXR displays like the render (mean byte difference %.3f)" % diff)

# Stop: a long render ends early and keeps its image.
cmds.bvRenderView(start=True, camera="perspShape", width=320, height=180, samples=100000)
time.sleep(0.5)
cmds.bvRenderView(stop=True)
st = json.loads(cmds.bvRenderView(status=True))
check(not st["running"] and 0 < st["samples"] < 100000, "stop works (stopped at %d samples)" % st["samples"])

# Bucket rendering in the Render View: the buckets being worked on are reported for outlining.
check(cmds.getAttr("bvRenderGlobals.bucketOrder") == 1, "Bucket Order defaults to Spiral")
cmds.setAttr("bvRenderGlobals.finalRenderingMode", 2)
cmds.setAttr("bvRenderGlobals.bucketSize", 64)
cmds.setAttr("bvRenderGlobals.unifiedMaxSamples", 4096)
cmds.setAttr("bvRenderGlobals.unifiedAdaptiveErrorThreshold", 0.0001)
cmds.bvRenderView(start=True, camera="perspShape", width=640, height=360)
seen = []
t0 = time.time()
while time.time() - t0 < 3.0 and not seen:
    st = json.loads(cmds.bvRenderView(status=True))
    seen = st["buckets"]
    time.sleep(0.05)
check(st["bucketMode"] and seen and all(b[2] - b[0] <= 64 and b[3] - b[1] <= 64 for b in seen),
      "bucket render reports its active buckets (%d, e.g. %s)" % (len(seen), seen[:1]))
cmds.bvRenderView(stop=True)
check(json.loads(cmds.bvRenderView(status=True))["buckets"] == [], "no buckets once stopped")
cmds.setAttr("bvRenderGlobals.finalRenderingMode", 0)
cmds.setAttr("bvRenderGlobals.unifiedMaxSamples", 1024)
cmds.setAttr("bvRenderGlobals.unifiedAdaptiveErrorThreshold", 0.01)
cmds.setAttr("bvRenderGlobals.bucketSize", 128)

# --- IPR: each kind of change gives the smallest update ---
cmds.bvRenderView(ipr=True, camera="perspShape", width=320, height=180, samples=32)
st = wait_for_render()
check(st["ipr"] and not st["running"] and st["samples"] == 32, "IPR on, first render done")


def ipr_change(action, expected, what):
    action()
    result = cmds.bvRenderView(update=True)
    check(result == expected, "IPR %s -> '%s' (got '%s')" % (what, expected, result))
    wait_for_render()


ipr_change(lambda: None, "", "nothing changed")
ipr_change(lambda: cmds.setAttr(skin + ".base_color", 0.2, 0.6, 0.9, type="double3"), "shading", "material edit")
ipr_change(lambda: cmds.setAttr(tex + ".alphaGain", 0.5), "shading", "texture node edit")
ipr_change(lambda: cmds.setAttr(area + ".intensity", 2.0), "shading", "light edit")
ipr_change(lambda: cmds.setAttr(dome_xf + ".rotateY", 45), "shading", "dome rotation (its transform)")
ipr_change(lambda: cmds.xform("persp", translation=(5, 45, 110), worldSpace=True), "camera", "camera move")
def pixel_at(x, y):
    return cmds.bvRenderView(pixel=(x, y))[:3]


before = [pixel_at(x, 90) for x in range(20, 300, 20)]
ipr_change(lambda: cmds.move(-22, 12, 0, ball), "moved", "object move (its place only, meshes kept)")
after = [pixel_at(x, 90) for x in range(20, 300, 20)]
check(max(abs(a[k] - b[k]) for a, b in zip(before, after) for k in range(3)) > 0.05, "the moved object is drawn in its new place")
ball_group = cmds.group(ball, name="ballGroup")
cmds.bvRenderView(update=True)
wait_for_render()
ipr_change(lambda: cmds.setAttr(ball_group + ".rotateY", 30), "moved", "a group above the object turned")
ipr_change(lambda: cmds.polySphere(ball, edit=True, radius=11), "full", "the object's shape changed")
cmds.bvRenderView(lockGeometry=True)
ipr_change(lambda: cmds.move(-18, 12, 0, ball), "", "object move with geometry locked")
ipr_change(lambda: cmds.setAttr(gold + ".refl_roughness", 0.4), "shading", "material edit with geometry locked")
cmds.bvRenderView(lockGeometry=False)
ipr_change(lambda: cmds.setAttr("bvRenderGlobals.progressiveRenderingNumPasses", 48), "settings",
           "render settings edit")
new_mat = cmds.shadingNode("bvStandardMaterial", asShader=True)
new_sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True)
cmds.connectAttr(new_mat + ".outColor", new_sg + ".surfaceShader")
cmds.bvRenderView(update=True)  # making the material is a connection: ok to update
wait_for_render()
ipr_change(lambda: cmds.sets(cube, edit=True, forceElement=new_sg), "full", "material assignment")
spot = cmds.listRelatives(cmds.shadingNode("spotLight", asLight=True), shapes=True)[0]
result = cmds.bvRenderView(update=True)
check(result in ("shading", "full"), "IPR new light -> update ('%s')" % result)
wait_for_render()
ipr_change(lambda: cmds.setAttr(spot + ".intensity", 3.0), "shading", "new light watched")
st = json.loads(cmds.bvRenderView(status=True))
check(not st["error"], "no render errors during IPR")
cmds.bvRenderView(ipr=False)
check(not json.loads(cmds.bvRenderView(status=True))["ipr"], "IPR off")

# --- Denoise ---
def wait_denoised(limit=120.0):
    """Denoising a finished render runs on the render thread: wait until it is done."""
    t = time.time()
    seen_busy = False
    while time.time() - t < limit:
        st = json.loads(cmds.bvRenderView(status=True))
        seen_busy = seen_busy or st.get("denoising", False)
        if not st.get("denoising", False):
            return seen_busy
        time.sleep(0.05)
    return seen_busy


cmds.bvRenderView(start=True, camera="perspShape", width=320, height=180, samples=16)
wait_for_render()
raw = cmds.bvRenderView(pixel=(160, 120))
cmds.bvRenderView(denoise=True)
wait_denoised()
st = json.loads(cmds.bvRenderView(status=True))
den = cmds.bvRenderView(pixel=(160, 120))
check(st["denoised"] and den != raw and sum(den[:3]) > 0.01, "denoised image made (pixel %.3f -> %.3f)" % (raw[0], den[0]))
check(json.loads(cmds.bvRenderView(status=True)).get("denoiser", "").startswith("OIDN"),
      "default denoiser is OIDN, loaded in Maya (%s)" % json.loads(cmds.bvRenderView(status=True)).get("denoiser"))
# The AE Denoiser's image filters inside Maya: AI (After Effects' ONNX Runtime) and non-local means.
for engine, name in ((10, "AI SCUNet Real"), (13, "Non-Local Means")):
    cmds.setAttr("bvRenderGlobals.denoiseEngine", engine)
    cmds.bvRenderView(denoise=False)
    cmds.bvRenderView(start=True, camera="perspShape", width=320, height=180, samples=16)
    wait_for_render()
    cmds.bvRenderView(denoise=True)
    wait_denoised()
    used = json.loads(cmds.bvRenderView(status=True)).get("denoiser", "")
    check(used.startswith(name), "denoiser %s runs in Maya (%s)" % (name, used))
cmds.setAttr("bvRenderGlobals.denoiseEngine", 4)
cmds.bvRenderView(denoise=False)

def exr_channels(path):
    """Channel names from an EXR header."""
    d = open(path, "rb").read()
    pos = 8
    while d[pos] != 0:
        e = d.index(b"\0", pos); name = d[pos:e].decode(); pos = e + 1
        e = d.index(b"\0", pos); pos = e + 1
        size = struct.unpack_from("<i", d, pos)[0]; pos += 4
        if name == "channels":
            chl, names, p = d[pos:pos + size], [], 0
            while chl[p] != 0:
                e = chl.index(b"\0", p); names.append(chl[p:e].decode()); p = e + 1 + 16
            return names
        pos += size
    return []




# --- Post FX: passes recombined live, saved on bvRenderGlobals.postFx ---
from brianvision import post_fx_panel as pfx  # noqa: E402
settings = pfx.default_settings()
check(pfx.parse(pfx.text_of(settings))["passes"][3]["key"] == "reflections", "Post FX text round trip")
cmds.setAttr("bvRenderGlobals.postFx", pfx.text_of(settings), type="string")
cmds.bvRenderView(start=True, camera="perspShape", width=320, height=180, samples=32)
st = wait_for_render()
check(st.get("post") and st.get("postMissing") == [], "Post FX on: the render made its passes (missing %s)" % st.get("postMissing"))
frame = json.loads(cmds.bvRenderView(frame=True, since=-1))
plain = ctypes.string_at(frame["address"], frame["width"] * frame["height"] * 4)
settings["passes"][0]["amount"] = 3.0  # diffuse lighting x3
settings["vignette"]["on"] = 1
cmds.bvRenderView(postFx=pfx.text_of(settings))
frame = json.loads(cmds.bvRenderView(frame=True, since=-1))
boosted = ctypes.string_at(frame["address"], frame["width"] * frame["height"] * 4)
mean = lambda b: sum(b[1::4]) / (len(b) / 4)
check(mean(boosted) > mean(plain) * 1.08, "Post FX live: diffuse x3 brightens (%.1f -> %.1f)" % (mean(plain), mean(boosted)))
POST_OUT = os.path.join(ROOT, "renders", "maya_post.exr").replace("\\", "/")
cmds.setAttr("bvRenderGlobals.exrForceMultilayer", 1)
cmds.setAttr("bvRenderGlobals.postFx", pfx.text_of(settings), type="string")
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=POST_OUT)
check("nopost.R" in exr_channels(POST_OUT), "batch render: Post FX in the file, the plain image as layer 'nopost'")
cmds.setAttr("bvRenderGlobals.postFx", "", type="string")
cmds.setAttr("bvRenderGlobals.exrForceMultilayer", 0)
cmds.bvRenderView(postFx="")
DN_OUT = os.path.join(ROOT, "renders", "maya_denoised.exr").replace("\\", "/")
cmds.bvRenderView(save=DN_OUT)
cmds.bvRenderView(denoise=False)
cmds.bvRenderView(save=os.path.join(ROOT, "renders", "maya_noisy.exr").replace("\\", "/"))
check(not json.loads(cmds.bvRenderView(status=True))["denoised"], "denoise off shows the raw image")

# --- Region: only the box re-renders, the rest keeps the last image ---
before_outside = cmds.bvRenderView(pixel=(300, 170))
cmds.bvRenderView(region=(0, 0, 160, 90))
st = wait_for_render()
check(st["region"] == [0, 0, 160, 90] and st["samples"] == st["total"], "region render finished")
after_outside = cmds.bvRenderView(pixel=(300, 170))
check(after_outside == before_outside, "outside the region kept the last image")
cmds.bvRenderView(region=(0, 0, 0, 0))
st = wait_for_render()
check(st["region"] == [0, 0, 0, 0], "region cleared")

# --- BrianVision Physical Light: every type lights the scene on its own ---
mel.eval('source "AEbvStandardMaterialTemplate.mel"; source "AEbvPhysicalLightTemplate.mel"; '
         'source "AEbvDomeLightTemplate.mel"')
check(mel.eval('exists bvAEUpdateDims') == 1, "Attribute Editor scripts load")
for light in (dome, area):
    cmds.setAttr(light + (".on" if light == dome else ".visibility"), 0)
for light_type, name in ((0, "area"), (1, "point"), (2, "spot"), (3, "directional")):
    shape = mel.eval("bvCreatePhysicalLight %d" % light_type)
    xf = cmds.listRelatives(shape, parent=True)[0]
    cmds.xform(xf, translation=(0, 80, 40), rotation=(-60, 0, 0), worldSpace=True)
    # Redshift units: point / spot give intensity / d^2 (d in cm), so they need much bigger numbers.
    cmds.setAttr(shape + ".intensity", {0: 1000, 1: 50000, 2: 50000, 3: 100}[light_type])
    cmds.bvRenderView(start=True, camera="perspShape", width=160, height=90, samples=16)
    wait_for_render()
    frame = json.loads(cmds.bvRenderView(frame=True))
    data = ctypes.string_at(frame["address"], frame["width"] * frame["height"] * 4)
    mean = sum(data[0::4]) / (frame["width"] * frame["height"])
    check(mean > 5, "physical %s light lights the scene (mean %.1f)" % (name, mean))
    cmds.delete(xf)
cmds.setAttr(dome + ".on", 1)
cmds.setAttr(area + ".visibility", 1)
st = json.loads(cmds.bvRenderView(status=True))
check(not st["error"], "no render errors with physical lights")

# --- Render Settings tab script, AOVs, caustics ---
check(mel.eval('exists bvCreateGlobalsTab') == 1 and mel.eval('exists bvRSAovRefresh') == 1,
      "Render Settings tab script loads")


for key in ("diffuse_lighting", "gi", "specular_lighting", "depth", "normals"):
    cmds.setAttr("bvRenderGlobals.aov_" + key, 1)
cmds.setAttr("bvRenderGlobals.exrForceMultilayer", 1)
cmds.setAttr("bvRenderGlobals.exrCompression", 0)  # zip, half: the normal output
cmds.setAttr("bvRenderGlobals.exrBits", 16)
AOV_OUT = os.path.join(ROOT, "renders", "maya_aovs.exr").replace("\\", "/")
cmds.bvRender(camera="perspShape", width=320, height=180, samples=32, output=AOV_OUT)
chans = exr_channels(AOV_OUT)
check(all(c in chans for c in ("R", "A", "DiffuseLighting.R", "GI.B", "SpecularLighting.G", "Z", "N.R")),
      "multilayer EXR has the AOV layers (%d channels)" % len(chans))
# Skip AOVs the Scene Can't Have: Volume Lighting ticked in a scene without volumes.
cmds.setAttr("bvRenderGlobals.aov_volume", 1)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=8, output=AOV_OUT)
skipped = "VolumeLighting.R" not in exr_channels(AOV_OUT) and "GI.B" in exr_channels(AOV_OUT)
cmds.setAttr("bvRenderGlobals.aovAutoSkip", 0)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=8, output=AOV_OUT)
check(skipped and "VolumeLighting.R" in exr_channels(AOV_OUT),
      "Skip AOVs the Scene Can't Have: Volume Lighting left out without volumes, written with the switch off")
cmds.setAttr("bvRenderGlobals.aovAutoSkip", 1)
cmds.setAttr("bvRenderGlobals.aov_volume", 0)
cmds.setAttr("bvRenderGlobals.exrForceMultilayer", 0)
SEP_OUT = os.path.join(ROOT, "renders", "aovtest", "maya_sep.exr").replace("\\", "/")
cmds.bvRender(camera="perspShape", width=320, height=180, samples=32, output=SEP_OUT)
folder = os.path.dirname(SEP_OUT)
check(all(os.path.exists(os.path.join(folder, layer, "maya_sep.exr")) for layer in ("DiffuseLighting", "GI", "Z", "N")),
      "separate AOV files, one folder per AOV")
check(exr_channels(os.path.join(folder, "Z", "maya_sep.exr")) == ["Z"], "depth file has channel Z")

# --- Clamp Colour AOVs and Texture Sampling ---
def exr_max(path):
    """Largest value in any channel of a plain float, uncompressed EXR."""
    d = open(path, "rb").read()
    pos = 8
    attrs = {}
    while d[pos] != 0:
        e = d.index(b"\0", pos); name = d[pos:e].decode(); pos = e + 1
        e = d.index(b"\0", pos); pos = e + 1
        size = struct.unpack_from("<i", d, pos)[0]; pos += 4
        attrs[name] = d[pos:pos + size]; pos += size
    nch = len(exr_channels(path))
    x0, y0, x1, y1 = struct.unpack("<4i", attrs["dataWindow"])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    best = 0.0
    for off in struct.unpack_from("<%dQ" % h, d, pos + 1):
        best = max(best, max(struct.unpack_from("<%df" % (w * nch), d, off + 8)))
    return best


CLAMP_OUT = os.path.join(ROOT, "renders", "maya_clamp.exr").replace("\\", "/")
SPEC_OUT = os.path.join(ROOT, "renders", "DiffuseLighting", "maya_clamp.exr").replace("\\", "/")
cmds.setAttr("bvRenderGlobals.exrBits", 32)
cmds.setAttr("bvRenderGlobals.exrCompression", 1)
cmds.setAttr("bvRenderGlobals.aov_diffuse_lighting", 1)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
spec_free = exr_max(SPEC_OUT)
cmds.setAttr("bvRenderGlobals.aovMaxOverbrightEnable", 1)
cmds.setAttr("bvRenderGlobals.aovMaxOverbright", 0.05)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
spec_clamped, beauty = exr_max(SPEC_OUT), exr_max(CLAMP_OUT)
check(spec_free > 0.05 and spec_clamped <= 0.05 + 1e-6 and beauty > 0.05,
      "Clamp Colour AOVs: diffuse lighting %.3f -> %.3f, beauty untouched (%.3f)" % (spec_free, spec_clamped, beauty))
cmds.setAttr("bvRenderGlobals.aovMaxOverbrightEnable", 0)
cmds.setAttr("bvRenderGlobals.aov_diffuse_lighting", 0)
for mode in (1, 2, 0):
    cmds.setAttr("bvRenderGlobals.textureSamplingTechnique", mode)
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
    check(exr_max(CLAMP_OUT) > 0.01, "texture sampling %s renders" % ["anisotropic", "trilinear", "bilinear"][mode])
# Round Corners: rounds a hard-edged cube's edges in the shading (rays traced from the hit program).
rc_cube = cmds.polyCube(w=20, h=20, d=20, name="roundCube")[0]
cmds.polySoftEdge(rc_cube, angle=0)
cmds.setAttr(rc_cube + ".translate", 0, 10, 0, type="double3")
cmds.setAttr(rc_cube + ".rotateY", 30)
rc_mat = cmds.shadingNode("bvStandardMaterial", asShader=True, name="roundMat")
rc_sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="roundMatSG")
cmds.connectAttr(rc_mat + ".outColor", rc_sg + ".surfaceShader")
cmds.sets(rc_cube, edit=True, forceElement=rc_sg)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
hard = exr_max(CLAMP_OUT), open(CLAMP_OUT, "rb").read()
rc = cmds.shadingNode("bvRoundCorners", asUtility=True, name="roundEdges")
cmds.setAttr(rc + ".radius", 2.0)
cmds.connectAttr(rc + ".out", rc_mat + ".bump_input")
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
rounded = open(CLAMP_OUT, "rb").read()
check(exr_max(CLAMP_OUT) > 0.01 and rounded != hard[1], "Round Corners renders and changes the cube's shading")
cmds.delete(rc_cube, rc, rc_mat, rc_sg)
# Nested glass: a glass block with a water block overlapping into it; the boundary between them bends by
# both IORs only with Nested Glass on (so the images must differ).
ng = []
for name, ior, y in (("nestGlass", 1.5, 14), ("nestWater", 1.33, 6.1)):
    cube = cmds.polyCube(w=16, h=8, d=16, name=name)[0]
    cmds.setAttr(cube + ".translate", 0, y, 0, type="double3")
    mat = cmds.shadingNode("bvStandardMaterial", asShader=True, name=name + "Mat")
    cmds.setAttr(mat + ".refr_weight", 1.0)
    cmds.setAttr(mat + ".refl_ior", ior)
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=name + "SG")
    cmds.connectAttr(mat + ".outColor", sg + ".surfaceShader")
    cmds.sets(cube, edit=True, forceElement=sg)
    ng += [cube, mat, sg]
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
nested_on = exr_max(CLAMP_OUT), open(CLAMP_OUT, "rb").read()
cmds.setAttr("bvRenderGlobals.nestedGlass", 0)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
nested_off = open(CLAMP_OUT, "rb").read()
cmds.setAttr("bvRenderGlobals.nestedGlass", 1)
check(nested_on[0] > 0.01 and nested_on[1] != nested_off, "Nested Glass renders and changes glass touching water")
cmds.delete(ng)
# Hair: curves switched to render as hair (BrianVision > Hair), with a hair material; melanin changes them.
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
no_hair = open(CLAMP_OUT, "rb").read()
hair_curves = []
for i in range(40):
    x = -10.0 + 0.5 * i
    hair_curves.append(cmds.curve(p=[(x, 0, 0), (x + 1, 6, 1), (x - 1, 12, 0), (x, 18, -1)], name="hairCurve%d" % i))
cmds.select(hair_curves)
mel.eval("bvRenderCurvesAsHair 1")
for c in hair_curves:
    cmds.setAttr(cmds.listRelatives(c, shapes=True)[0] + ".bvCurveWidth", 0.25)
hair_mat = mel.eval("bvAssignHairMaterial")
cmds.setAttr(hair_mat + ".melanin", 0.1)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
blond = exr_mean(CLAMP_OUT), open(CLAMP_OUT, "rb").read()
cmds.setAttr(hair_mat + ".melanin", 0.95)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
dark = exr_mean(CLAMP_OUT)
check(blond[1] != no_hair and dark < blond[0],
      "Curves render as hair with a hair material (blond mean %.3f, dark %.3f)" % (blond[0], dark))
# IPR: the hair material (plugged into the curves, not a shading group) is a shading update; reshaping a curve
# reads the scene again.
cmds.bvRenderView(ipr=True, camera="perspShape", width=160, height=90, samples=16)
wait_for_render()
ipr_change(lambda: cmds.setAttr(hair_mat + ".melanin", 0.3), "shading", "hair material edit")
ipr_change(lambda: cmds.move(0, 2, 0, hair_curves[0] + ".cv[3]", relative=True), "full", "hair curve reshaped")
cmds.bvRenderView(stop=True)
cmds.delete(hair_curves, hair_mat)
# Bi-Directional area light: one facing away from everything lights the scene only from its back face.
bd_shape = cmds.createNode("bvPhysicalLight")
bd_xf = cmds.listRelatives(bd_shape, parent=True)[0]
cmds.setAttr(bd_xf + ".translate", 0, 25, 0, type="double3")
cmds.setAttr(bd_xf + ".rotateX", 90)  # facing up, away from the floor
cmds.setAttr(bd_xf + ".scale", 5, 5, 5, type="double3")
cmds.setAttr(bd_shape + ".intensity", 500.0)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
one_sided = exr_mean(CLAMP_OUT)
cmds.setAttr(bd_shape + ".areaBidirectional", 1)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
two_sided = exr_mean(CLAMP_OUT)
check(two_sided > one_sided * 1.02, "Bi-Directional area light lights from its back too (mean %.3f -> %.3f)" % (one_sided, two_sided))
cmds.delete(bd_xf)
# Photon caustics: a glass ball (Casts Caustics) under a light with Caustic Photons focuses light on the floor.
pc_ball = cmds.polySphere(r=6, sx=48, sy=32, name="causticBall")[0]
cmds.setAttr(pc_ball + ".translate", 0, 8, 0, type="double3")
pc_mat = cmds.shadingNode("bvStandardMaterial", asShader=True, name="causticGlass")
cmds.setAttr(pc_mat + ".refr_weight", 1.0)
pc_sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="causticGlassSG")
cmds.connectAttr(pc_mat + ".outColor", pc_sg + ".surfaceShader")
cmds.sets(pc_ball, edit=True, forceElement=pc_sg)
cmds.select(pc_ball)
mel.eval('bvAddObjectAttributes "visibility"')
pc_shape = cmds.listRelatives(pc_ball, shapes=True)[0]
cmds.setAttr(pc_shape + ".bvCausticCaster", 1)
pc_light = cmds.createNode("bvPhysicalLight")
pc_xf = cmds.listRelatives(pc_light, parent=True)[0]
cmds.setAttr(pc_xf + ".translate", 0, 40, 0, type="double3")
cmds.setAttr(pc_xf + ".rotateX", -90)
cmds.setAttr(pc_light + ".intensity", 400.0)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
no_photons = open(CLAMP_OUT, "rb").read()
cmds.setAttr(pc_light + ".emitCausticPhotons", 1)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
check(open(CLAMP_OUT, "rb").read() != no_photons, "Photon caustics: a light's Caustic Photons change the render")
# A dome light fires photons too (BrianVision's own switch on bvDomeLight).
cmds.setAttr(pc_light + ".emitCausticPhotons", 0)
pc_domes = cmds.ls(type="bvDomeLight")
pc_dome = pc_domes[0] if pc_domes else cmds.createNode("bvDomeLight")
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
no_photons = open(CLAMP_OUT, "rb").read()
cmds.setAttr(pc_dome + ".emitCausticPhotons", 1)
cmds.setAttr(pc_dome + ".numCausticPhotons", 200000)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
check(open(CLAMP_OUT, "rb").read() != no_photons, "Photon caustics: a dome light's Caustic Photons change the render")
cmds.setAttr(pc_dome + ".emitCausticPhotons", 0)
if not pc_domes:
    cmds.delete(cmds.listRelatives(pc_dome, parent=True))
cmds.delete(pc_ball, pc_mat, pc_sg, pc_xf)
# A Maya hair system (nHair) renders through its Paint Effects hair node.
try:
    hs_plane = cmds.polyPlane(w=12, h=12, sx=4, sy=4, name="hairScalp")[0]
    cmds.setAttr(hs_plane + ".translate", 0, 8, 0, type="double3")
    cmds.setAttr(hs_plane + ".rotateX", 90)
    cmds.select(hs_plane)
    mel.eval("createHair 6 6 10 0 0 0 0 5 0 1 1 1")  # (output mode 1: Paint Effects hair)
    systems = cmds.ls(type="hairSystem")
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
    with_system = open(CLAMP_OUT, "rb").read()
    for h in systems:
        cmds.setAttr(cmds.listRelatives(h, parent=True)[0] + ".visibility", 0)
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CLAMP_OUT)
    check(systems and with_system != open(CLAMP_OUT, "rb").read(), "A Maya hair system renders as hair (%d systems)" % len(systems))
    cmds.delete(cmds.ls(type=("hairSystem", "pfxHair", "follicle", "nucleus")) + [hs_plane])
    for g in cmds.ls("hairSystem*OutputCurves", "hairSystem*Follicles") or []:
        if cmds.objExists(g):
            cmds.delete(g)
except Exception as e:  # noqa: BLE001
    check(False, "A Maya hair system renders as hair (%s)" % e)

cmds.setAttr("bvRenderGlobals.exrBits", 16)
cmds.setAttr("bvRenderGlobals.exrCompression", 0)


# Render View: AOVs listed, one shown.
cmds.bvRenderView(start=True, camera="perspShape", width=160, height=90, samples=16)
st = wait_for_render()
keys = [k for k, _ in st["aovs"]]
# The ticked AOVs, plus the light passes Post FX renders in the Render View when it was never set up.
check(all(k in keys for k in ("diffuse_lighting", "gi", "specular_lighting", "depth", "normals", "reflections"))
      and st["aov"] == "beauty", "Render View lists the AOVs, light passes for Post FX too (%s)" % ", ".join(keys))
beauty_px = cmds.bvRenderView(pixel=(80, 60))
cmds.bvRenderView(aov="diffuse_lighting")
st = json.loads(cmds.bvRenderView(status=True))
diff_px = cmds.bvRenderView(pixel=(80, 60))
check(st["aov"] == "diffuse_lighting" and diff_px != beauty_px, "Render View shows an AOV")
cmds.bvRenderView(aov="depth")
depth_px = cmds.bvRenderView(pixel=(80, 60))
check(depth_px[0] > 10 and depth_px[0] == depth_px[1], "depth AOV in cm (%.1f)" % depth_px[0])
cmds.bvRenderView(aov="beauty")
cmds.setAttr("bvRenderGlobals.aovGlobalEnableMode", 2)  # batch only: none in the Render View
cmds.bvRenderView(start=True, camera="perspShape", width=160, height=90, samples=16)
st = wait_for_render()
LIGHT_PASSES = ("diffuse_lighting", "gi", "specular_lighting", "reflections", "refractions", "sss", "emission", "background",
                "normals", "depth", "object_id", "refl_strength", "refr_depth", "refr_vector", "sss_scatter")  # + Post FX guide passes, SSS Scatter
check(all(k in LIGHT_PASSES for k, _ in st["aovs"]),
      "'Batch Only' leaves AOVs out of the Render View (only Post FX's light and guide passes: %s)" % [k for k, _ in st["aovs"]])

# Post FX guide passes: rendered when asked ("guides 1") and shown as something readable (0..1).
cmds.setAttr("bvRenderGlobals.postFx", "post 1\nrender all 1\nguides 1\n", type="string")
cmds.bvRenderView(start=True, camera="perspShape", width=160, height=90, samples=16)
st = wait_for_render()
GUIDES = ("normals", "depth", "object_id", "refl_strength", "refr_depth")
check(all(k in [key for key, _ in st["aovs"]] for k in GUIDES + ("refr_vector",)), "Post FX guide passes are rendered when asked")
shown = {}
for key in GUIDES:
    cmds.bvRenderView(aov=key)
    shown[key] = [cmds.bvRenderView(pixel=(x, 60))[:3] for x in (40, 80, 120)]
flat = [v for px in shown.values() for p in px for v in p]
frame = json.loads(cmds.bvRenderView(frame=True, since=-1))  # the picture: built without error
check(all(v == v and v >= -1.001 for v in flat) and shown["depth"][1][0] > 1.0 and len(set(shown["normals"][1])) > 1
      and all(abs(v) <= 1.001 for p in shown["normals"] for v in p) and frame["width"] == 160,
      "guide passes: real numbers under the cursor (normal %s, depth %.1f cm, object %s)"
      % ([round(v, 2) for v in shown["normals"][1]], shown["depth"][1][0], shown["object_id"][1][0]))
cmds.bvRenderView(aov="beauty")
cmds.setAttr("bvRenderGlobals.postFx", "", type="string")
cmds.setAttr("bvRenderGlobals.aovGlobalEnableMode", 1)

# Caustics, GI off, filter: still renders.
for attr, value in (("causticsEnable", 1), ("GIEnabled", 0), ("unifiedFilterType", 0)):
    cmds.setAttr("bvRenderGlobals." + attr, value)
cmds.bvRenderView(start=True, camera="perspShape", width=160, height=90, samples=16)
st = wait_for_render()
frame = json.loads(cmds.bvRenderView(frame=True))
data = ctypes.string_at(frame["address"], frame["width"] * frame["height"] * 4)
check(not st["error"] and sum(data[0::4]) / (160 * 90) > 5, "caustics on, GI off, box filter renders")
for attr, value in (("causticsEnable", 0), ("GIEnabled", 1), ("unifiedFilterType", 2)):
    cmds.setAttr("bvRenderGlobals." + attr, value)

# --- Cryptomatte: files checked against the spec by tools/crypto_check.py's own decoder ---
sys.path.insert(0, os.path.join(ROOT, "tools"))
import crypto_check  # noqa: E402
for key in ("crypto_object", "crypto_material", "crypto_asset"):
    cmds.setAttr("bvRenderGlobals.aov_" + key, 1)
cmds.setAttr("bvRenderGlobals.exrForceMultilayer", 1)
CR_OUT = os.path.join(ROOT, "renders", "maya_crypto.exr").replace("\\", "/")
cmds.bvRender(camera="perspShape", width=320, height=180, samples=32, output=CR_OUT)
w, h, attrs, img = crypto_check.read_exr(CR_OUT)
names = {}
for k, (_, v) in attrs.items():
    if k.endswith("/manifest"):
        names[attrs[k.replace("manifest", "name")][1].decode()] = json.loads(v.decode())
check(set(names) == {"CryptoObject", "CryptoMaterial", "CryptoAsset"}, "Cryptomatte metadata for 3 types")
check(ball in names["CryptoObject"] and gold in names["CryptoMaterial"],
      "manifest has Maya names (%s, %s)" % (ball, gold))
check(all(int(hx, 16) == crypto_check.id_bits(n) for m in names.values() for n, hx in m.items()),
      "manifest IDs are MurmurHash3 of the names")
check(all(c in img for c in ("CryptoObject00.R", "CryptoObject02.A", "CryptoMaterial01.G", "CryptoObject.R")),
      "Cryptomatte rank and preview layers")
cmds.setAttr("bvRenderGlobals.exrForceMultilayer", 0)
cmds.bvRender(camera="perspShape", width=320, height=180, samples=32, output=SEP_OUT)
check(os.path.exists(os.path.join(folder, "CryptoObject", "maya_sep.exr")), "Cryptomatte in its own file and folder")

# Render View: preview and names under the cursor.
cmds.bvRenderView(start=True, camera="perspShape", width=320, height=180, samples=16)
st = wait_for_render()
check("crypto_object" in [k for k, _ in st["aovs"]], "Render View lists Cryptomatte")
cmds.bvRenderView(aov="crypto_object")
found = set()
for y in range(10, 180, 20):
    for x in range(10, 320, 20):
        for entry in cmds.bvRenderView(matteNames=(x, y)) or []:
            found.add(entry.rsplit(" ", 1)[0])
check(ball in found, "names under the cursor include %s (%s)" % (ball, ", ".join(sorted(found))))
cmds.bvRenderView(aov="beauty")
for key in ("crypto_object", "crypto_material", "crypto_asset"):
    cmds.setAttr("bvRenderGlobals.aov_" + key, 0)

# --- Shader nodes: glowing planes, each showing one node network; pixel colours checked ---
cmds.bvRenderView(stop=True)
SWATCH_MATS = (skin, gold, floor_mat, lam)  # swatch test below, from the first scene
cmds.file(new=True, force=True)
mel.eval("bvMakeCurrentRenderer()")
for t in ("bvAmbientOcclusion", "bvFresnel", "bvNoise", "bvColorCorrection", "bvColorLayer", "bvUserDataColor",
          "bvUserDataScalar", "bvVertexColor", "bvJitter", "bvCurvature", "bvTriPlanar", "bvFauxVolume",
          "bvSkin", "bvCarPaint", "bvArchitectural", "bvToonMaterial", "bvMatteShadowCatcher", "bvSubSurfaceScatter",
          "bvStoreColorToAOV", "bvStoreScalarToAOV", "bvStoreIntegerToAOV", "bvUVProjection", "bvFlakes", "bvShaderSwitch"):
    n = cmds.createNode(t)
    check(cmds.objExists(n + ".outColor") or cmds.objExists(n + ".out"), "node type %s" % t)
cam_xf, cam = cmds.camera(name="nodeCam")
cmds.move(0, 0, 100, cam_xf)


def glow_plane(name, x, y):
    plane = cmds.polyPlane(width=18, height=18, sx=2, sy=2, axis=(0, 0, 1), name=name)[0]
    cmds.move(x, y, 0, plane)
    mat = cmds.shadingNode("bvStandardMaterial", asShader=True, name=name + "Mat")
    cmds.setAttr(mat + ".base_color", 0, 0, 0, type="double3")
    cmds.setAttr(mat + ".refl_weight", 0.0)
    cmds.setAttr(mat + ".emission_weight", 1.0)
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=name + "SG")
    cmds.connectAttr(mat + ".outColor", sg + ".surfaceShader")
    cmds.sets(plane, edit=True, forceElement=sg)
    return plane, mat


def px(x, y):  # pixel of a point on the z = 0 plane (camera at z 100, 35 mm, 320 x 180)
    half_w = 100.0 * 18.0 / 35.0
    return int((0.5 + x / (2 * half_w)) * 320), int((0.5 - y / (2 * half_w * 180 / 320)) * 180)


# 1 colour correction: red, hue turned 120 degrees -> green
p1, m1 = glow_plane("ccPlane", -30, 14)
cc = cmds.shadingNode("bvColorCorrection", asUtility=True)
cmds.setAttr(cc + ".input", 1, 0, 0, type="double3")
cmds.setAttr(cc + ".hue", 120)
cmds.connectAttr(cc + ".outColor", m1 + ".emission_color")
# 2 Maya layeredTexture: red at 25% over blue
p2, m2 = glow_plane("layerPlane", 0, 14)
lt = cmds.shadingNode("layeredTexture", asTexture=True)
cmds.setAttr(lt + ".inputs[0].color", 1, 0, 0, type="double3")
cmds.setAttr(lt + ".inputs[0].alpha", 0.25)
cmds.setAttr(lt + ".inputs[0].blendMode", 1)
cmds.setAttr(lt + ".inputs[1].color", 0, 0, 1, type="double3")
cmds.setAttr(lt + ".inputs[1].alpha", 1.0)
cmds.connectAttr(lt + ".outColor", m2 + ".emission_color")
# 3 samplerInfo.facingRatio -> remapValue colour ramp (black -> yellow): facing the camera = yellow
p3, m3 = glow_plane("facingPlane", 30, 14)
si = cmds.shadingNode("samplerInfo", asUtility=True)
rv = cmds.shadingNode("remapValue", asUtility=True)
cmds.connectAttr(si + ".facingRatio", rv + ".inputValue")
cmds.setAttr(rv + ".color[0].color_Position", 0.0)
cmds.setAttr(rv + ".color[0].color_Color", 0, 0, 0, type="double3")
cmds.setAttr(rv + ".color[1].color_Position", 1.0)
cmds.setAttr(rv + ".color[1].color_Color", 1, 1, 0, type="double3")
cmds.setAttr(rv + ".color[1].color_Interp", 1)
cmds.connectAttr(rv + ".outColor", m3 + ".emission_color")
# 4 per-object user data: a colour attribute "tint" on the transform
p4, m4 = glow_plane("tintPlane", -30, -14)
cmds.addAttr(p4, longName="tint", attributeType="float3", usedAsColor=True)
for ch in "XYZ":
    cmds.addAttr(p4, longName="tint" + ch, attributeType="float", parent="tint")
cmds.setAttr(p4 + ".tint", 0, 1, 1, type="float3")
ud = cmds.shadingNode("bvUserDataColor", asUtility=True)
cmds.setAttr(ud + ".attributeName", "tint", type="string")
cmds.connectAttr(ud + ".out", m4 + ".emission_color")
# 5 vertex colours: the plane painted magenta
p5, m5 = glow_plane("vcPlane", 0, -14)
cmds.polyColorPerVertex(p5, rgb=(1, 0, 1), alpha=1, colorDisplayOption=True)
vc = cmds.shadingNode("bvVertexColor", asUtility=True)
cmds.connectAttr(vc + ".outColor", m5 + ".emission_color")
# 6 noise: varies across the plane
p6, m6 = glow_plane("noisePlane", 30, -14)
nz = cmds.shadingNode("bvNoise", asTexture=True, name="noiseNode")
cmds.setAttr(nz + ".coord_scale_global", 20)  # big blobs (the default is fine grain)
cmds.connectAttr(nz + ".outColor", m6 + ".emission_color")

cmds.setAttr("bvRenderGlobals.progressiveRenderingNumPasses", 64)
cmds.bvRenderView(start=True, camera=cam, width=320, height=180, samples=64)
st = wait_for_render()
check(not st["error"], "node networks render without errors")


def pixel(x, y):
    return cmds.bvRenderView(pixel=px(x, y))


c = pixel(-30, 14)
check(c[1] > 0.5 and c[0] < 0.2, "colour correction hue 120: red -> green (%.2f %.2f %.2f)" % tuple(c[:3]))
c = pixel(0, 14)
check(abs(c[0] - 0.25) < 0.05 and abs(c[2] - 0.75) < 0.05, "layeredTexture 25%% red over blue (%.2f %.2f %.2f)" % tuple(c[:3]))
c = pixel(30, 14)
check(c[0] > 0.7 and c[1] > 0.7 and c[2] < 0.05, "facing ratio -> remapValue: yellow (%.2f %.2f %.2f)" % tuple(c[:3]))
c = pixel(-30, -14)
check(c[0] < 0.05 and c[1] > 0.9 and c[2] > 0.9, "user data 'tint' on the object: cyan (%.2f %.2f %.2f)" % tuple(c[:3]))
c = pixel(0, -14)
check(c[0] > 0.9 and c[1] < 0.05 and c[2] > 0.9, "vertex colours: magenta (%.2f %.2f %.2f)" % tuple(c[:3]))
vals = [pixel(30 + dx, -14 + dy)[0] for dx, dy in ((-6, -6), (6, -6), (0, 0), (-6, 6), (6, 6))]
check(max(vals) - min(vals) > 0.05, "noise varies across the plane (%s)" % ", ".join("%.2f" % v for v in vals))

# AO and Motion Vectors AOVs: the colour-correction plane moves 2 cm per frame along X.
cmds.setKeyframe(p1, attribute="translateX", time=0, value=-32)
cmds.setKeyframe(p1, attribute="translateX", time=2, value=-28)
cmds.keyTangent(p1, inTangentType="linear", outTangentType="linear")
cmds.currentTime(1)
for key in ("ao", "motion_vectors"):
    cmds.setAttr("bvRenderGlobals.aov_" + key, 1)
cmds.setAttr("bvRenderGlobals.motionOutputRawVectors", 1)
cmds.setAttr("bvRenderGlobals.exrForceMultilayer", 1)
cmds.setAttr("bvRenderGlobals.exrBits", 32)
MV_OUT = os.path.join(ROOT, "renders", "maya_motion.exr").replace("\\", "/")
cmds.bvRender(camera=cam, width=320, height=180, samples=32, output=MV_OUT)
w, h, attrs, img = crypto_check.read_exr(MV_OUT)
check("AO.R" in img and "MotionVectors.R" in img, "AO and MotionVectors layers in the file")
x, y = px(-30, 14)
expect = 2.0 * 320 / (2 * 100.0 * 18.0 / 35.0)
got = img["MotionVectors.R"][y][x]
check(abs(got - expect) < 0.3 and abs(img["MotionVectors.G"][y][x]) < 0.1,
      "motion vector of the moving plane: %.2f px (expected %.2f)" % (got, expect))
x, y = px(0, 14)
check(abs(img["MotionVectors.R"][y][x]) < 0.05, "still plane: no motion (%.3f)" % img["MotionVectors.R"][y][x])
check(img["AO.R"][y][x] > 0.95, "AO of an open plane is white (%.2f)" % img["AO.R"][y][x])
# Real motion blur: the moving plane's edge (2 cm/frame) smears over the shutter (4 frames open: ~8 cm).
cmds.setAttr("bvRenderGlobals.motionBlurEnable", 1)
cmds.setAttr("bvRenderGlobals.motionBlurFrameDuration", 4)
cmds.setAttr("bvRenderGlobals.motionBlurShutterStart", 0)
cmds.setAttr("bvRenderGlobals.motionBlurShutterEnd", 1)
MB_OUT = os.path.join(ROOT, "renders", "maya_motionblur.exr").replace("\\", "/")
cmds.bvRender(camera=cam, width=320, height=180, samples=64, output=MB_OUT)
_, _, _, mb = crypto_check.read_exr(MB_OUT)
xe, ye = px(-30 + 9 + 1, 14)  # 1 cm past the right edge (covered ~1/4 of the shutter: keys end at frame 2)
alphaBlur = mb["A"][ye][xe]
xs, ys = px(0, 14)  # the still plane's centre
check(0.1 < alphaBlur < 0.9 and mb["A"][ys][xs] > 0.99,
      "motion blur: moving edge part-covered (alpha %.2f), still plane solid (%.2f)" % (alphaBlur, mb["A"][ys][xs]))
cmds.setAttr("bvRenderGlobals.motionBlurEnable", 0)
cmds.bvRender(camera=cam, width=320, height=180, samples=16, output=MB_OUT)
_, _, _, nb = crypto_check.read_exr(MB_OUT)
check(nb["A"][ye][xe] < 0.05, "no motion blur: nothing past the edge (alpha %.2f)" % nb["A"][ye][xe])
cmds.setAttr("bvRenderGlobals.motionBlurFrameDuration", 1)
cmds.setAttr("bvRenderGlobals.motionBlurShutterStart", 0.25)
cmds.setAttr("bvRenderGlobals.motionBlurShutterEnd", 0.75)
for key in ("ao", "motion_vectors"):
    cmds.setAttr("bvRenderGlobals.aov_" + key, 0)
# --- Second batch: special materials and more utility nodes, on the same six spots ---
cmds.cutKey(p1, attribute="translateX")
cmds.delete(p1, p2, p3, p4, p5, p6)


def plain_plane(name, x, y, mat):
    plane = cmds.polyPlane(width=18, height=18, sx=2, sy=2, axis=(0, 0, 1), name=name)[0]
    cmds.move(x, y, 0, plane)
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=name + "SG")
    cmds.connectAttr(mat + ".outColor", sg + ".surfaceShader")
    cmds.sets(plane, edit=True, forceElement=sg)
    return plane


# 1 Incandescent: orange glow
inc = cmds.shadingNode("bvIncandescent", asShader=True)
cmds.setAttr(inc + ".color", 1, 0.5, 0, type="double3")
plain_plane("incPlane", -30, 14, inc)
# 2 Material blender: red glow base, blue glow layer at 25%
_, red = glow_plane("tmpA", 500, 500)
cmds.setAttr(red + ".emission_color", 1, 0, 0, type="double3")
_, blue = glow_plane("tmpB", 600, 600)
cmds.setAttr(blue + ".emission_color", 0, 0, 1, type="double3")
mb = cmds.shadingNode("bvMaterialBlender", asShader=True)
cmds.connectAttr(red + ".outColor", mb + ".baseColor")
cmds.connectAttr(blue + ".outColor", mb + ".layerColor1")
cmds.setAttr(mb + ".blendColor1", 0.25, 0.25, 0.25, type="double3")
plain_plane("blendPlane", 0, 14, mb)
# 3 Ray switch as the material: camera colour yellow
rs = cmds.shadingNode("bvRaySwitch", asUtility=True)
cmds.setAttr(rs + ".cameraColor", 1, 1, 0, type="double3")
rs_sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="raySG")
cmds.connectAttr(rs + ".outColor", rs_sg + ".surfaceShader")
ray_plane = cmds.polyPlane(width=18, height=18, axis=(0, 0, 1), name="rayPlane")[0]
cmds.move(30, 14, 0, ray_plane)
cmds.sets(ray_plane, edit=True, forceElement=rs_sg)
# 4 IOR to metal tints: facing colour of IOR 1.5 / k 0 = 0.04
q4, m4b = glow_plane("iorPlane", -30, -14)
ior = cmds.shadingNode("bvIORToMetalTints", asUtility=True)
cmds.connectAttr(ior + ".facing", m4b + ".emission_color")
# 5 Sprite: a green glow cut out by the checker image (checker squares: some see-through)
_, green = glow_plane("tmpC", 700, 700)
cmds.setAttr(green + ".emission_color", 0, 1, 0, type="double3")
sp = cmds.shadingNode("bvSprite", asShader=True)
cmds.connectAttr(green + ".outColor", sp + ".input")
cmds.setAttr(sp + ".tex0", TEXTURES + "/checker.png", type="string")
cmds.setAttr(sp + ".repeats", 2, 2, type="float2")
plain_plane("spritePlane", 0, -14, sp)
# 6 MatCap: a flat plane facing the camera reads one point of the image (uniform colour)
q6, m6b = glow_plane("matcapPlane", 30, -14)
mc = cmds.shadingNode("bvMatCap", asUtility=True)
mcf = cmds.shadingNode("file", asTexture=True)
cmds.setAttr(mcf + ".fileTextureName", TEXTURES + "/checker.png", type="string")
cmds.connectAttr(mcf + ".outColor", mc + ".color")
cmds.connectAttr(mc + ".outColor", m6b + ".emission_color")

cmds.bvRenderView(start=True, camera=cam, width=320, height=180, samples=64)
st = wait_for_render()
check(not st["error"], "second node batch renders without errors")
c = pixel(-30, 14)
check(c[0] > 0.9 and abs(c[1] - 0.5) < 0.05 and c[2] < 0.05, "Incandescent: orange (%.2f %.2f %.2f)" % tuple(c[:3]))
c = pixel(0, 14)
check(abs(c[0] - 0.75) < 0.08 and abs(c[2] - 0.25) < 0.08, "Material Blender 25%% blue over red (%.2f %.2f %.2f)" % tuple(c[:3]))
c = pixel(30, 14)
check(c[0] > 0.9 and c[1] > 0.9 and c[2] < 0.05, "Ray Switch as a material: camera colour (%.2f %.2f %.2f)" % tuple(c[:3]))
c = pixel(-30, -14)
check(abs(c[0] - 0.04) < 0.005, "IOR to Metal Tints: facing of IOR 1.5 = 0.04 (%.3f)" % c[0])
alphas = [pixel(dx, -14 + dy)[3] for dx, dy in ((-6, -6), (-2, -6), (2, -6), (6, -6), (-6, 6), (6, 6))]
check(min(alphas) < 0.1 and max(alphas) > 0.9, "Sprite cuts out (alpha %s)" % ", ".join("%.2f" % a for a in alphas))
a, b = pixel(26, -10), pixel(34, -18)
check(abs(a[0] - b[0]) < 0.02, "MatCap on a flat plane: one colour (%.2f, %.2f)" % (a[0], b[0]))

# Lights: an image across an area light, and Redshift's ray contribution scales.
cmds.file(new=True, force=True)
mel.eval("bvMakeCurrentRenderer()")
cam_xf, cam = cmds.camera(name="lightCam")
cmds.move(0, 0, 100, cam_xf)
floor = cmds.polyPlane(width=200, height=200, axis=(0, 0, 1), name="wall")[0]
wall_mat = cmds.shadingNode("bvStandardMaterial", asShader=True)
cmds.setAttr(wall_mat + ".refl_weight", 0.0)
wsg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True)
cmds.connectAttr(wall_mat + ".outColor", wsg + ".surfaceShader")
cmds.sets(floor, edit=True, forceElement=wsg)
light = mel.eval("bvCreatePhysicalLight(0)")
lxf = cmds.listRelatives(light, parent=True)[0]
cmds.move(0, 0, 40, lxf)
cmds.setAttr(lxf + ".scale", 20, 20, 20)
cmds.bvRenderView(start=True, camera=cam, width=320, height=180, samples=64)
wait_for_render()
lit = cmds.bvRenderView(pixel=(160, 90))[0]
cmds.setAttr(light + ".diffuseRayContributionScale", 0.0)
cmds.bvRenderView(start=True, camera=cam, width=320, height=180, samples=64)
wait_for_render()
unlit = cmds.bvRenderView(pixel=(160, 90))[0]
check(lit > 0.05 and unlit < 0.002, "light's Diffuse contribution 0 leaves a matte wall dark (%.3f -> %.4f)" % (lit, unlit))
cmds.setAttr(light + ".diffuseRayContributionScale", 1.0)
lf = cmds.shadingNode("file", asTexture=True)
cmds.setAttr(lf + ".fileTextureName", TEXTURES + "/checker.png", type="string")
cmds.connectAttr(lf + ".outColor", light + ".color")
cmds.bvRenderView(start=True, camera=cam, width=320, height=180, samples=64)
st = wait_for_render()
tex_lit = cmds.bvRenderView(pixel=(160, 90))[0]
check(not st["error"] and 0.05 * lit < tex_lit < lit, "image on an area light dims it (%.3f -> %.3f)" % (lit, tex_lit))

# --- Per-object settings, subdivision, displacement, UV pass ---
cmds.file(new=True, force=True)
mel.eval("bvMakeCurrentRenderer()")
cam_xf, cam = cmds.camera(name="objCam")
cmds.move(0, 0, 100, cam_xf)


def emissive(obj, rgb=(1, 1, 1)):
    mat = cmds.shadingNode("bvStandardMaterial", asShader=True)
    cmds.setAttr(mat + ".base_color", 0, 0, 0, type="double3")
    cmds.setAttr(mat + ".refl_weight", 0.0)
    cmds.setAttr(mat + ".emission_weight", 1.0)
    cmds.setAttr(mat + ".emission_color", *rgb, type="double3")
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True)
    cmds.connectAttr(mat + ".outColor", sg + ".surfaceShader")
    cmds.sets(obj, edit=True, forceElement=sg)
    return mat, sg


def view(aov="beauty"):
    cmds.bvRenderView(start=True, camera=cam, width=320, height=180, samples=16)
    st = wait_for_render()
    cmds.bvRenderView(aov=aov)
    return st


cube = cmds.polyCube(width=16, height=16, depth=16, name="smoothCube")[0]
cmds.move(-30, 12, 0, cube)
emissive(cube)
corner = px(-30 + 7.5, 12 + 7.5)  # inside the cube's square, near its corner
view()
before = cmds.bvRenderView(pixel=corner)[3]
cube_shape = cmds.listRelatives(cube, shapes=True)[0]
cmds.setAttr(cube_shape + ".displaySmoothMesh", 2)  # the 3 key
cmds.setAttr(cube_shape + ".smoothLevel", 3)
view()
after = cmds.bvRenderView(pixel=corner)[3]
check(before > 0.9 and after < 0.1, "smooth mesh preview renders smoothed (corner alpha %.2f -> %.2f)" % (before, after))

# Displacement: a plane facing the camera pushed 5 cm towards it (depth 100 -> 95).
plane = cmds.polyPlane(width=16, height=16, sx=4, sy=4, axis=(0, 0, 1), name="dispPlane")[0]
cmds.move(0, 12, 0, plane)
_, dsg = emissive(plane)
cmds.setAttr("bvRenderGlobals.aov_depth", 1)
cmds.setAttr("bvRenderGlobals.aov_uv", 1)
view("depth")
d0 = cmds.bvRenderView(pixel=px(0, 12))[0]
disp = cmds.shadingNode("bvDisplacement", asUtility=True)
white = cmds.shadingNode("bvColorCorrection", asUtility=True)
cmds.setAttr(white + ".input", 1, 1, 1, type="double3")
cmds.connectAttr(white + ".outColor", disp + ".texMap")
cmds.setAttr(disp + ".scale", 5.0)
cmds.connectAttr(disp + ".out", dsg + ".displacementShader")
view("depth")
d1 = cmds.bvRenderView(pixel=px(0, 12))[0]
check(abs(d0 - 100) < 0.5 and abs(d1 - 95) < 0.5, "displacement moves the plane 5 cm (depth %.2f -> %.2f)" % (d0, d1))
# Vector displacement: object space (blue = the plane's own z, towards the camera), then tangent space
# (green = along the normal; red = along u, which slides the plane sideways: the UV under the pixel moves).
cmds.setAttr(disp + ".map_encoding", 0)
cmds.setAttr(disp + ".space_type", 1)
cmds.setAttr(white + ".input", 0, 0, 0.6, type="double3")
view("depth")
d2 = cmds.bvRenderView(pixel=px(0, 12))[0]
cmds.setAttr(disp + ".space_type", 2)
cmds.setAttr(white + ".input", 0, 0.4, 0, type="double3")
view("depth")
d3 = cmds.bvRenderView(pixel=px(0, 12))[0]
cmds.setAttr(white + ".input", 0.4, 0, 0, type="double3")
view("depth")
d4 = cmds.bvRenderView(pixel=px(0, 12))[0]
cmds.bvRenderView(aov="uv")
slid = cmds.bvRenderView(pixel=px(0, 12))
check(abs(d2 - 97) < 0.5 and abs(d3 - 98) < 0.5 and abs(d4 - 100) < 0.5 and abs(slid[0] - 0.375) < 0.03,
      "vector displacement: object z 3 cm (depth %.2f), tangent normal 2 cm (%.2f), tangent u slides 2 cm (depth %.2f, u %.3f)"
      % (d2, d3, d4, slid[0]))
cmds.setAttr(disp + ".map_encoding", 2)
cmds.setAttr(white + ".input", 1, 1, 1, type="double3")
view("depth")
cmds.bvRenderView(aov="uv")
uv = cmds.bvRenderView(pixel=px(0, 12))
check(abs(uv[0] - 0.5) < 0.05 and abs(uv[1] - 0.5) < 0.05, "UV pass: middle of the plane is (0.5, 0.5) (%.2f, %.2f)" % (uv[0], uv[1]))
cmds.bvRenderView(aov="beauty")

# Visibility from a settings set, and the set outranking attributes on the object.
ball = cmds.polySphere(radius=8, name="setBall")[0]
cmds.move(30, 12, 0, ball)
emissive(ball)
cmds.select(ball)
vis_set = mel.eval("bvCreateObjectSettings()")
cmds.setAttr(vis_set + ".visibilityOverride", 1)
cmds.setAttr(vis_set + ".primaryRayVisible", 0)
view()
check(cmds.bvRenderView(pixel=px(30, 12))[3] < 0.05, "settings set hides an object from the camera")
cmds.setAttr(vis_set + ".primaryRayVisible", 1)
cmds.select(ball)
mel.eval('bvAddObjectAttributes "visibility"')
ball_shape = cmds.listRelatives(ball, shapes=True)[0]
cmds.setAttr(ball_shape + ".bvPrimaryRayVisible", 0)
view()
check(cmds.bvRenderView(pixel=px(30, 12))[3] > 0.95, "the set outranks the object's own bv attribute")
cmds.setAttr(vis_set + ".visibilityOverride", 0)
view()
check(cmds.bvRenderView(pixel=px(30, 12))[3] < 0.05, "with the set's override off, the object's bv attribute counts")
# Matte from Maya's own Hold-Out: black, alpha 0.
hold = cmds.polySphere(radius=6, name="holdBall")[0]
cmds.move(0, -14, 0, hold)
emissive(hold)
cmds.setAttr(cmds.listRelatives(hold, shapes=True)[0] + ".holdOut", 1)
view()
c = cmds.bvRenderView(pixel=px(0, -14))
check(c[3] < 0.05 and c[0] < 0.01, "Maya Hold-Out: black with alpha 0 (%.2f, alpha %.2f)" % (c[0], c[3]))
for key in ("depth", "uv"):
    cmds.setAttr("bvRenderGlobals.aov_" + key, 0)

nz = cmds.shadingNode("bvNoise", asTexture=True, name="noiseNode")
path = os.path.join(ROOT, "renders", "swatch_noiseNode.exr").replace("\\", "/")
cmds.bvRenderView(swatch=nz, save=path, width=128)
check(os.path.exists(path), "swatch of a texture node (noise)")

# Camera's own exposure: ISO 400 on the camera (Render Settings exposure off) = 4x brighter.
CAM_OUT = os.path.join(ROOT, "renders", "maya_camexp.exr").replace("\\", "/")
cmds.setAttr("bvRenderGlobals.exrCompression", 1)
cmds.setAttr("bvRenderGlobals.exrBits", 32)
cam_light = cmds.pointLight(intensity=1.0)
cmds.xform(cmds.listRelatives(cam_light, parent=True)[0], translation=(0, 50, 100))
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CAM_OUT)
base = exr_mean(CAM_OUT)
cmds.select("perspShape")
mel.eval("bvAddCameraAttributes")
check(cmds.attributeQuery("bvFilmSpeed", node="perspShape", exists=True), "camera exposure attributes added")
cmds.setAttr("perspShape.bvExposureEnable", 1)
cmds.setAttr("perspShape.bvFilmSpeed", 400)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=CAM_OUT)
ratio = exr_mean(CAM_OUT) / max(base, 1e-6)
check(3.8 < ratio < 4.2, "camera ISO 400 = 4x the light (%.2f)" % ratio)
mel.eval("bvRemoveCameraAttributes")
cmds.select(clear=True)

# Randomize Pattern: frames differ in noise; off = the same pattern.
def noise_at(frame, randomize):
    cmds.setAttr("bvRenderGlobals.unifiedRandomizePattern", randomize)
    cmds.currentTime(frame)
    cmds.bvRender(camera="perspShape", width=64, height=36, samples=1, output=CAM_OUT)
    # The pixels only (the end of the uncompressed file): the header names the frame and the render time.
    return open(CAM_OUT, "rb").read()[-30000:]
check(noise_at(1, 1) != noise_at(2, 1), "Randomize Pattern on: a new noise pattern each frame")
check(noise_at(1, 0) == noise_at(2, 0), "Randomize Pattern off: the same pattern")
cmds.setAttr("bvRenderGlobals.unifiedRandomizePattern", 1)
cmds.currentTime(1)
cmds.delete(cmds.listRelatives(cam_light, parent=True)[0])

# Batch render (Render.exe / mayabatch / FarmerJoe): frame range, renderable camera, File Name Prefix.
batch_light = cmds.pointLight(intensity=1.0)
cmds.setAttr("defaultRenderGlobals.animation", 1)
cmds.setAttr("defaultRenderGlobals.startFrame", 1)
cmds.setAttr("defaultRenderGlobals.endFrame", 2)
cmds.setAttr("defaultRenderGlobals.imageFilePrefix", "bvbatch/smoke", type="string")
cmds.setAttr("defaultRenderGlobals.extensionPadding", 4)
cmds.setAttr("defaultResolution.width", 64)
cmds.setAttr("defaultResolution.height", 36)
for c in cmds.ls(type="camera"):
    cmds.setAttr(c + ".renderable", c == "perspShape")
cmds.setAttr("bvRenderGlobals.progressiveRenderingNumPasses", 4)
cmds.setAttr("bvRenderGlobals.finalRenderingMode", 0)
first = mel.eval('bvImagePath("perspShape", 1)')
check(first.endswith("bvbatch/smoke.0001.exr"), "batch file name from the File Name Prefix (%s)" % first)
for f in (first, first.replace("0001", "0002")):
    if os.path.exists(f):
        os.remove(f)
mel.eval("bvRenderFrames()")
check(os.path.exists(first) and os.path.exists(first.replace("0001", "0002")), "bvRenderFrames wrote frames 1 and 2")
cmds.delete(cmds.listRelatives(batch_light, parent=True)[0])
cmds.setAttr("defaultRenderGlobals.animation", 0)
cmds.setAttr("defaultRenderGlobals.imageFilePrefix", "", type="string")

# Dome back plate (Redshift's): camera rays that miss everything show the image across the frame,
# alpha 1. A 64x32 plate, left half red, right half green; a camera looking up into empty sky.
plate = os.path.join(ROOT, "renders", "backplate_test.tga").replace("\\", "/")
with open(plate, "wb") as f:
    f.write(struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 64, 32, 24, 0x20))
    f.write(b"".join((b"\x00\x00\xcc" if x < 32 else b"\x00\xcc\x00") for y in range(32) for x in range(64)))
plate_dome = cmds.shadingNode("bvDomeLight", asLight=True)
plate_shape = cmds.listRelatives(plate_dome, shapes=True)[0]
cmds.setAttr(plate_shape + ".backPlateEnabled", 1)
cmds.setAttr(plate_shape + ".tex1", plate, type="string")
cmds.setAttr(plate_shape + ".tex1_colorSpace", "Raw", type="string")
cmds.setAttr(plate_shape + ".exposure1", 1.0)
sky_cam, sky_cam_shape = cmds.camera()
cmds.setAttr(sky_cam + ".translate", 0, 5000, 0)
cmds.setAttr(sky_cam + ".rotate", 90, 0, 0)
plate_out = os.path.join(ROOT, "renders", "maya_backplate.exr").replace("\\", "/")
cmds.bvRender(camera=sky_cam_shape, width=64, height=32, samples=16, output=plate_out)


def exr_pixel(path, x, y):
    """(r, g, b, a) of one pixel of a plain float, uncompressed EXR (channels A, B, G, R)."""
    d = open(path, "rb").read()
    pos = 8
    attrs = {}
    while d[pos] != 0:
        e = d.index(b"\0", pos); name = d[pos:e].decode(); pos = e + 1
        e = d.index(b"\0", pos); pos = e + 1
        size = struct.unpack_from("<i", d, pos)[0]; pos += 4
        attrs[name] = d[pos:pos + size]; pos += size
    x0, y0, x1, y1 = struct.unpack("<4i", attrs["dataWindow"])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    off = struct.unpack_from("<%dQ" % h, d, pos + 1)[y]
    vals = struct.unpack_from("<%df" % (w * 4), d, off + 8)
    return vals[3 * w + x], vals[2 * w + x], vals[w + x], vals[x]


left, right = exr_pixel(plate_out, 8, 16), exr_pixel(plate_out, 56, 16)
check(abs(left[0] - 1.6) < 0.05 and left[1] < 0.01 and abs(right[1] - 1.6) < 0.05 and right[0] < 0.01
      and left[3] > 0.99 and right[3] > 0.99,
      "dome back plate fills the frame, exposure 1 doubles it, alpha 1 (left %s, right %s)"
      % (tuple(round(v, 2) for v in left), tuple(round(v, 2) for v in right)))
cmds.delete(plate_dome, sky_cam)

# The Python UI modules import (the window itself needs the GUI).
import brianvision.hypershade  # noqa: E402,F401
import brianvision.render_view  # noqa: E402,F401
import brianvision.ae  # noqa: E402,F401
import brianvision.convert  # noqa: E402,F401
check(True, "brianvision Python modules import")

# Swatches (what the Hypershade shows), written to renders/swatch_<material>.exr.
glass = cmds.shadingNode("bvStandardMaterial", asShader=True, name="glassSwatchTest")
cmds.setAttr(glass + ".refr_weight", 1.0)
cmds.setAttr(glass + ".refl_roughness", 0.0)
for mat in (wall_mat, glass):
    path = os.path.join(ROOT, "renders", "swatch_%s.exr" % mat).replace("\\", "/")
    cmds.bvRenderView(swatch=mat, save=path, width=128)
    check(os.path.exists(path), "swatch " + mat)

# --- Maya particles (as spheres) and a particle instancer (copies of a hidden mesh) ---
np_xf, np_shape = cmds.nParticle(position=[(-12 + 6 * i, 14, 40) for i in range(5)], name="testParticles")
cmds.setAttr(np_shape + ".radius", 2.5)
src = cmds.polyCube(w=3, h=3, d=3, name="instancerSource")[0]
cmds.setAttr(src + ".translateX", 500)
driver = cmds.particle(position=[(-9 + 6 * i, 22, 40) for i in range(4)], name="instancerPoints")[0]
instancer = cmds.particleInstancer(driver, addObject=True, object=src, name="testInstancer")
cmds.setAttr(src + ".visibility", 0)
cmds.setAttr(driver + ".visibility", 0)
cmds.setAttr("bvRenderGlobals.postFx", "post 0" + chr(10), type="string")
cmds.xform("persp", translation=(0, 30, 110), rotation=(-8, 0, 0), worldSpace=True)
cmds.bvRenderView(start=True, camera="perspShape", width=320, height=180, samples=16)
st = wait_for_render()
seen = set(cmds.bvRenderView(objectAt=(x, y)) for y in range(4, 180, 4) for x in range(4, 320, 4))
check(not st["error"] and "testParticles" in seen, "Maya particles render as spheres (objects seen: %d)" % len(seen))
check("testInstancer" in seen and "instancerSource" not in seen, "particle instancer: copies of the hidden mesh, where the particles are")

# --- cylinder and mesh area lights: each adds light to the picture ---
def light_adds(shape_node, what):
    out = os.path.join(ROOT, "renders", "maya_lightshape.exr").replace("\\", "/")
    means = []
    for on in (0, 1):
        cmds.setAttr(shape_node + ".on", on)
        cmds.bvRender(camera="perspShape", width=160, height=90, samples=32, output=out)
        means.append(exr_mean(out))
    check(means[1] > means[0] * 1.05 + 1e-4, "%s lights the scene (mean %.4f -> %.4f)" % (what, means[0], means[1]))
    cmds.setAttr(shape_node + ".on", 0)


tube = cmds.shadingNode("bvPhysicalLight", asLight=True, name="tubeLight")
tube_shape = cmds.listRelatives(tube, shapes=True)[0]
cmds.setAttr(tube + ".translate", 0, 30, 45, type="double3")
cmds.setAttr(tube + ".scale", 10, 1, 1, type="double3")
cmds.setAttr(tube_shape + ".areaShape", 3)
cmds.setAttr(tube_shape + ".normalize", 0)
cmds.setAttr(tube_shape + ".intensity", 200)
light_adds(tube_shape, "cylinder light")
glow_mesh = cmds.polySphere(r=3, name="meshLightBall")[0]
cmds.setAttr(glow_mesh + ".translate", 0, 30, 45, type="double3")
cmds.select(glow_mesh)
mesh_light = mel.eval("bvCreateMeshLights()")[0]
mesh_light_shape = cmds.listRelatives(mesh_light, shapes=True, type="bvPhysicalLight")[0]
cmds.setAttr(mesh_light_shape + ".intensity", 200)
check(len(cmds.listRelatives(mesh_light, shapes=True)) == 2 and not cmds.getAttr(glow_mesh + ".visibility"),
      "Mesh Light from Selected: the light carries a copy of the mesh, the mesh is hidden")
light_adds(mesh_light_shape, "mesh light")
cmds.setAttr(mesh_light_shape + ".on", 0)
cmds.setAttr(tube_shape + ".on", 0)

# --- volumes: a Redshift Volume shape (OpenVDB file written by tools/make_test_vdb.py) renders ---
try:
    import subprocess
    cmds.loadPlugin("redshift4maya", quiet=True)
    VOL_FILE = os.path.join(ROOT, "renders", "smoke_ball.vdb").replace("\\", "/")
    subprocess.check_call([sys.executable.replace("mayapy.exe", "mayapy.exe"), os.path.join(ROOT, "tools", "make_test_vdb.py"),
                           VOL_FILE, "12"])
    VOL_OUT = os.path.join(ROOT, "renders", "maya_volume.exr").replace("\\", "/")
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=VOL_OUT)
    no_volume = exr_mean(VOL_OUT)
    vol_shape = cmds.createNode("RedshiftVolumeShape")
    vol_xf = cmds.listRelatives(vol_shape, parent=True)[0]
    cmds.setAttr(vol_shape + ".fileName", VOL_FILE, type="string")
    cmds.setAttr(vol_xf + ".translate", -40, -10, -40, type="double3")  # (the ball sits at voxel 40)
    vol_mat = cmds.shadingNode("RedshiftVolume", asShader=True)
    # (Redshift later replaces a new RedshiftVolume with another node on the same shading group: find it there.)
    cmds.setAttr(vol_mat + ".density_name", "density", type="string")
    cmds.setAttr(vol_mat + ".scatter_coeff", 0.0)
    cmds.setAttr(vol_mat + ".absorption_coeff", 2.0)
    vol_sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True)
    cmds.connectAttr(vol_mat + ".outColor", vol_sg + ".surfaceShader")
    cmds.sets(vol_shape, edit=True, forceElement=vol_sg)
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=VOL_OUT)
    with_volume = exr_mean(VOL_OUT)
    check(with_volume < no_volume * 0.99, "a Redshift Volume shape renders (dark smoke: mean %.4f -> %.4f)" % (no_volume, with_volume))
    cmds.bvRenderView(ipr=True, camera="perspShape", width=160, height=90, samples=16)
    wait_for_render()
    ipr_change(lambda: cmds.setAttr(vol_mat + ".absorption_coeff", 0.5), "full", "volume shader edit")
    cmds.bvRenderView(stop=True)
    # Converted to BrianVision's nodes: the same picture.
    vol_mat = (cmds.listConnections(vol_sg + ".surfaceShader") or [vol_mat])[0]
    cmds.setAttr(vol_mat + ".absorption_coeff", 2.0)
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=VOL_OUT)
    before = open(VOL_OUT, "rb").read()
    import brianvision.convert as bvconvert
    bvconvert.convert_volumes([])
    twins = cmds.ls(type="bvVolumeShape")
    shader = mel.eval('bvVolumeShaderOf "%s"' % twins[0]) if twins else ""
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=VOL_OUT)
    check(len(twins) == 1 and cmds.nodeType(shader) == "bvVolume" and open(VOL_OUT, "rb").read() == before,
          "Redshift volume converted to bvVolumeShape + bvVolume renders the same")
    check(list(cmds.getAttr(twins[0] + ".gridNames")) == ["density"], "bvVolumeShape lists the file's grids")
    box = cmds.exactWorldBoundingBox(twins[0])
    check(-17 < box[0] < -10 and 10 < box[3] < 17 and 15 < box[1] < 22, "bvVolumeShape's viewport box from the file (%s)" %
          ", ".join("%.1f" % b for b in box))
    bvconvert.revert()
    vol_mat = (cmds.listConnections(vol_sg + ".surfaceShader") or [vol_mat])[0]
    gone = [n for n in (vol_xf, vol_mat, vol_sg) if not cmds.objExists(n)]
    check(not gone, "Revert puts the Redshift volume back (missing: %s)" % gone)
    cmds.delete([n for n in (vol_xf, vol_mat, vol_sg) if cmds.objExists(n)])
    # A volume made from BrianVision's menu pieces.
    own = cmds.createNode("bvVolumeShape")
    own_xf = cmds.listRelatives(own, parent=True)[0]
    cmds.setAttr(own + ".fileName", VOL_FILE, type="string")
    cmds.setAttr(own_xf + ".translate", -40, -10, -40, type="double3")
    own_shader = mel.eval('bvCreateVolumeShaderFor "%s"' % own)
    cmds.setAttr(own_shader + ".scatter_coeff", 0.0)
    cmds.setAttr(own_shader + ".absorption_coeff", 2.0)
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=VOL_OUT)
    check(exr_mean(VOL_OUT) < no_volume * 0.99, "a bvVolumeShape with a bvVolume renders (mean %.4f)" % exr_mean(VOL_OUT))
    # Velocity motion blur: a file with a velocity grid (300 units/s along x), Motion Blur on in Render Settings.
    VEL_FILE = os.path.join(ROOT, "renders", "smoke_ball_v.vdb").replace("\\", "/")
    subprocess.check_call([sys.executable, os.path.join(ROOT, "tools", "make_test_vdb.py"), VEL_FILE, "12", "300"])
    cmds.setAttr(own + ".fileName", VEL_FILE, type="string")
    cmds.setAttr(own + ".velocityGridX", "v", type="string")
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=64, output=VOL_OUT)
    sharp = open(VOL_OUT, "rb").read()
    cmds.setAttr("bvRenderGlobals.motionBlurEnable", 1)
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=64, output=VOL_OUT)
    check(open(VOL_OUT, "rb").read() != sharp and list(cmds.getAttr(own + ".gridNames")) == ["density", "v"],
          "a volume's velocity grid motion-blurs it")
    cmds.setAttr("bvRenderGlobals.motionBlurEnable", 0)
    # Emission with the Color Ramp: the ramp's colour shows (its end turned blue).
    cmds.setAttr(own_shader + ".emission_name", "density", type="string")
    cmds.setAttr(own_shader + ".blackbody_mode", 1)
    cmds.setAttr(own_shader + ".emission_scale", 5.0)
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=32, output=VOL_OUT)
    white_glow = open(VOL_OUT, "rb").read()
    cmds.setAttr(own_shader + ".emission_ramp[1].emission_ramp_Color", 0, 0, 1)
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=32, output=VOL_OUT)
    check(open(VOL_OUT, "rb").read() != white_glow, "a volume's emission Color Ramp changes its glow")
    cmds.setAttr(own_shader + ".emission_name", "", type="string")
    cmds.bvRenderView(ipr=True, camera="perspShape", width=160, height=90, samples=16)
    wait_for_render()
    ipr_change(lambda: cmds.setAttr(own_shader + ".absorption_coeff", 0.5), "full", "bvVolume edit")
    cmds.bvRenderView(stop=True)
    # A Maya fluid renders (its own density grid; a bvVolume through its shading group gives it a look).
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=VOL_OUT)
    before_fluid = open(VOL_OUT, "rb").read()
    old_fluids = set(cmds.ls(type="fluidShape") or [])
    mel.eval("create3DFluid 12 12 12 30 30 30")
    fluid_shape = [f for f in cmds.ls(type="fluidShape") if f not in old_fluids][0]
    fluid_xf = cmds.listRelatives(fluid_shape, parent=True)[0]
    cmds.setAttr(fluid_shape + ".densityMethod", 1)
    cmds.setAttr(fluid_xf + ".translate", 0, 15, 0, type="double3")
    for i in range(3, 9):
        for j in range(3, 9):
            for k in range(3, 9):
                cmds.setFluidAttr(fluid_shape, attribute="density", floatValue=1.0, xIndex=i, yIndex=j, zIndex=k)
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=VOL_OUT)
    check(open(VOL_OUT, "rb").read() != before_fluid, "a Maya fluid renders as a volume")
    cmds.delete(fluid_xf)
    for tpl in ("AEbvVolumeShapeTemplate", "AEbvVolumeTemplate"):
        mel.eval('source "%s.mel"' % tpl)
    check(True, "volume Attribute Editor templates parse")
    cmds.delete(own_xf, own_shader)
except Exception as e:  # noqa: BLE001
    check(False, "volumes render (%s)" % e)

# --- fur (bvFur): created on a mesh, grows and renders; presets; IPR; deformation blur ---
try:
    import json
    import tempfile
    import brianvision.fur as bvfur
    FUR_OUT = os.path.join(ROOT, "renders", "maya_fur.exr").replace("\\", "/")
    fur_ball = cmds.polySphere(r=6, sx=32, sy=16, name="furBall")[0]
    cmds.setAttr(fur_ball + ".translate", 30, 6, 30, type="double3")
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=FUR_OUT)
    bare_fur = open(FUR_OUT, "rb").read()
    furs = bvfur.create_fur([fur_ball])
    fur = furs[0] if furs else ""
    ball_shape = cmds.listRelatives(fur_ball, shapes=True, type="mesh", fullPath=True)[0]
    check(fur and cmds.nodeType(fur) == "bvFur" and cmds.listRelatives(fur, parent=True, fullPath=True)[0].endswith(fur_ball)
          and cmds.isConnected(ball_shape + ".outMesh", fur + ".inMesh"),
          "Create Fur: a bvFur under the mesh's transform, fed by the mesh")
    cmds.setAttr(fur + ".density", 40)
    cmds.setAttr(fur + ".length", 3)
    cmds.setAttr(fur + ".thicknessRoot", 0.05)
    cmds.setAttr(fur + ".thicknessTip", 0.02)
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=FUR_OUT)
    furry = open(FUR_OUT, "rb").read()
    check(furry != bare_fur, "fur renders")
    box = cmds.exactWorldBoundingBox(fur)
    check(box[3] - box[0] > 12.0, "fur's bounding box covers the ball plus the hair (%.1f wide)" % (box[3] - box[0]))
    # Presets: the test head preset fills the parameters and map paths (relative to the preset's folder).
    preset = os.path.join(ROOT, "tests", "fur", "head.fur.json").replace("\\", "/")
    bvfur.load_preset(fur, preset)
    check(abs(cmds.getAttr(fur + ".density") - 250) < 1e-4 and cmds.getAttr(fur + ".colorMode") == 1 and
          cmds.getAttr(fur + ".groomMap").endswith("tests/fur/head_groom.png") and cmds.getAttr(fur + ".clumpCount") == 3000,
          "load .fur.json: parameters and map paths")
    saved = os.path.join(tempfile.mkdtemp(prefix="bv_fur_"), "copy.fur.json")
    bvfur.save_preset(fur, saved)
    data = json.load(open(saved))
    check(data["groomSpec"] == 2 and data["params"]["density"] == 250 and data["params"]["colorMode"] == "melanin" and
          data["maps"]["groom"].endswith("head_groom.png"), "save .fur.json (groomSpec 2)")
    other = bvfur.create_fur([cmds.polyPlane(name="furPlaneCopy")[0]])[0]
    bvfur.load_preset(other, saved)
    same = all(abs(cmds.getAttr(other + "." + k) - cmds.getAttr(fur + "." + k)) < 1e-5 for k in bvfur.FLOATS + bvfur.INTS)
    check(same, "a saved preset loads back the same values")
    cmds.delete(cmds.listRelatives(other, parent=True, fullPath=True))
    for attr, value in (("density", 40), ("length", 3), ("clumpCount", 0), ("curlRadius", 0), ("frizzTip", 0)):
        cmds.setAttr(fur + "." + attr, value)
    cmds.setAttr(fur + ".thicknessRoot", 0.05)
    cmds.setAttr(fur + ".thicknessTip", 0.02)
    for attr in ("groomMap", "styleMap"):
        cmds.setAttr(fur + "." + attr, "", type="string")
    # IPR: a fur setting is a full update; moving the ball moves the fur quickly.
    cmds.bvRenderView(ipr=True, camera="perspShape", width=160, height=90, samples=16)
    wait_for_render()
    ipr_change(lambda: cmds.setAttr(fur + ".length", 4), "full", "fur length edit")
    # (Moving a furry ball is a quick 'moved' update: checked in tools/maya_fur_test.py. Here the scene's particle
    # instancer and world-space hair from earlier checks make every move a full update.)
    cmds.bvRenderView(stop=True)
    # Deformation blur: the ball swells over the frame; with Motion Blur + Deformation Blur the fur follows.
    cmds.setKeyframe(fur_ball, attribute="scaleX", time=1, value=1.0)
    cmds.setKeyframe(fur_ball, attribute="scaleX", time=2, value=1.6)
    cmds.currentTime(1.5)
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=32, output=FUR_OUT)
    still = open(FUR_OUT, "rb").read()
    cmds.setAttr("bvRenderGlobals.motionBlurEnable", 1)
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=32, output=FUR_OUT)
    check(open(FUR_OUT, "rb").read() != still, "fur motion-blurs with its mesh")
    cmds.setAttr("bvRenderGlobals.motionBlurEnable", 0)
    cmds.currentTime(1)
    mel.eval('source "AEbvFurTemplate.mel"')
    check(mel.eval("exists bvFurMenu") == 1, "fur menu and Attribute Editor template parse")
    cmds.delete(fur_ball)
except Exception as e:  # noqa: BLE001
    check(False, "fur (%s)" % e)

# --- XGen hair: an Interactive Groom and a classic description each render as hair ---
try:
    import glob
    import tempfile
    cmds.loadPlugin("xgenToolkit", quiet=True)
    XG_OUT = os.path.join(ROOT, "renders", "maya_xgen.exr").replace("\\", "/")
    xg_ball = cmds.polySphere(r=8, name="xgenBall")[0]
    cmds.setAttr(xg_ball + ".translate", 0, 12, 0, type="double3")
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=XG_OUT)
    bare = open(XG_OUT, "rb").read()
    cmds.select(xg_ball)
    ig = cmds.xgmCreateSplineDescription(createDefaultHair=True, name="smokeGroom", density=20.0, length=6.0,
                                         widthScale=0.2, cvCount=5, generatorSeed=1)
    ig_shape = cmds.ls(ig, long=True)[0]
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=XG_OUT)
    groomed = open(XG_OUT, "rb").read()
    check(groomed != bare and cmds.nodeType(ig_shape) == "xgmSplineDescription",
          "XGen Interactive Groom renders as hair")
    # IPR: a groom setting reaches the description through Maya's graph: a full re-read.
    cmds.bvRenderView(ipr=True, camera="perspShape", width=160, height=90, samples=16)
    wait_for_render()
    ipr_change(lambda: cmds.setAttr(ig_shape + ".width", 0.4), "full", "XGen groom width edit")
    cmds.bvRenderView(stop=True)
    cmds.delete(cmds.listRelatives(ig_shape, parent=True, fullPath=True))
    # Classic XGen needs a saved scene in a project (it keeps its collections there).
    import xgenm as xg
    xg_proj = tempfile.mkdtemp(prefix="bv_xgen_").replace("\\", "/")
    os.makedirs(xg_proj + "/scenes")
    open(xg_proj + "/workspace.mel", "w").write('workspace -fr "scene" "scenes";\n')
    cmds.workspace(xg_proj, openWorkspace=True)
    cmds.file(rename=xg_proj + "/scenes/smoke_xgen.ma")
    cmds.file(save=True, type="mayaAscii")
    cmds.select(xg_ball)
    xg.createBindDescription("smokePal", "smokeDesc", "Spline", "Random", "Renderman", "Attribute")
    xg.setAttr("density", "20.0", "smokePal", "smokeDesc", "RandomGenerator")
    xg.setAttr("length", "6.0", "smokePal", "smokeDesc", "SplinePrimitive")
    xg.setAttr("width", "0.2", "smokePal", "smokeDesc", "SplinePrimitive")
    cmds.bvRender(camera="perspShape", width=160, height=90, samples=16, output=XG_OUT)
    classic = open(XG_OUT, "rb").read()
    leftovers = [f for f in glob.glob(os.path.join(tempfile.gettempdir(), "BrianVision", "xgen", str(os.getpid()), "*"))]
    check(classic != bare and not leftovers, "XGen classic description renders as hair (temporary files removed: %s)"
          % (not leftovers))
except Exception as e:  # noqa: BLE001
    check(False, "XGen hair renders (%s)" % e)



# Start a render and quit Maya while it runs: the plugin must stop it and exit cleanly.
cmds.bvRenderView(start=True, camera="perspShape", width=320, height=180, samples=100000)
time.sleep(0.3)
print("done")
maya.standalone.uninitialize()
