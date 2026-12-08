"""Headless Maya test: the Post FX panel across render layers, its AOV save / eye buttons, pass order, Depth layer.

Runs the real panel (Qt offscreen) against real Render Setup layers in mayapy and renders small pictures.

    "C:/Program Files/Autodesk/Maya2026/bin/mayapy.exe" tools/maya_postfx_layers_test.py

The plugin is loaded from the build folder (C:/build/BrianVision/maya). Nothing here shows a window: what the
panel looks like still needs a look in Maya.
"""

import ctypes
import json
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
os.environ["MAYA_MODULE_PATH"] = "C:/build/BrianVision/maya" + os.pathsep + os.environ.get("MAYA_MODULE_PATH", "")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["BV_NO_EXR_INFO"] = "1"

# The panel's widgets need a real QApplication, and it has to exist before Maya makes its own (windowless) one.
from PySide6 import QtWidgets  # noqa: E402

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

import maya.standalone  # noqa: E402

maya.standalone.initialize(name="python")
import maya.cmds as cmds  # noqa: E402
import maya.mel as mel  # noqa: E402

failed = 0


def check(cond, what):
    global failed
    print(("OK    " if cond else "FAIL  ") + what)
    sys.stdout.flush()
    failed += 0 if cond else 1


def exr_channels(path):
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


cmds.loadPlugin("BrianVision")
node = mel.eval("bvGlobalsNode")

# A small scene: floor, three balls at different depths, a dome.
cmds.polyPlane(w=200, h=200)
for i, z in enumerate((-40, 0, 40)):
    ball = cmds.polySphere(r=8)[0]
    cmds.move(-20 + 20 * i, 8, z, ball)
mel.eval("bvCreateDomeLight" if mel.eval("exists bvCreateDomeLight") else "createNode bvDomeLight")
cmds.setAttr("perspShape.focalLength", 35)
cmds.move(0, 40, 140, "persp")
cmds.rotate(-14, 0, 0, "persp")

import maya.app.renderSetup.model.renderSetup as render_setup  # noqa: E402

rs = render_setup.instance()
layer_a = rs.createRenderLayer("LayerA")
layer_b = rs.createRenderLayer("LayerB")
for layer in (layer_a, layer_b):
    c = layer.createCollection("everything")
    c.getSelector().setPattern("*")

from brianvision import layer_settings as ls  # noqa: E402
from brianvision import post_fx_panel as pfx  # noqa: E402

QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes)  # (no dialogs here)

sent, rerenders, soloed = [], [], []


def make_panel():
    return pfx.PostFxPanel(lambda text: (sent.append(text), cmds.bvRenderView(postFx=text)),
                           solo=lambda key: (soloed.append(key), cmds.bvRenderView(aov=key or "beauty")),
                           rerender=lambda: rerenders.append(1), camera=lambda: "perspShape")


# --- text: order, Depth, None ---
s = pfx.default_settings()
keys = [p["key"] for p in s["passes"]]
check(keys[-1] == "depth" and s["passes"][-1]["blend"] == "none", "Depth is a pass row, blend None to start")
s["passes"].insert(0, s["passes"].pop())  # depth to the top
again = pfx.parse(pfx.text_of(s))
check([p["key"] for p in again["passes"]][0] == "depth", "pass order is kept by the saved text")
old = pfx.parse("post 1\npass reflections group 0 on 1 blend add amount 2 tint 1 1 1\nguides 1\n")
check([p["key"] for p in old["passes"]][0] == "reflections" and "depth" in [p["key"] for p in old["passes"]]
      and old["guides"] == 0, "older saved text still reads (missing passes added after)")

# --- master layer: shared values ---
rs.switchToLayer(rs.getDefaultRenderLayer())
panel = make_panel()
check(not panel.layer_box.isEnabled() and not panel.layer_only, "master layer: 'Only on layer' greyed")
panel.s["exposure"] = 0.5
panel._send()
check("exposure 0.5" in cmds.getAttr(node + ".postFx"), "master layer: change saved on the node")

# --- layer A: its own ---
rs.switchToLayer(layer_a)
panel.load()
check(panel.layer_box.isEnabled() and not panel.layer_box.isChecked() and "LayerA" in panel.layer_box.text(),
      "on a layer the box is live and names the layer")
check(abs(panel.s["exposure"] - 0.5) < 1e-6, "a layer without its own shows the shared settings")
panel.layer_box.setChecked(True)
check(ls.is_claimed() and ls.overridden("postFx"), "ticking it makes the layer's override of the Post FX text")
panel.s["exposure"] = 2.0
panel._send()
check("exposure 2 " in cmds.getAttr(node + ".postFx"), "layer A: its own exposure")
depth_save = panel._save_button("depth")
check(depth_save is not None and not depth_save.isChecked(), "Depth has a save (disk) button, off")
depth_save.setChecked(True)
check(cmds.getAttr(node + ".aov_depth") == 1 and ls.overridden("aov_depth"), "disk on: aov_depth, as this layer's override")
panel._set("denoiseEngine", 3)
check(cmds.getAttr(node + ".denoiseEngine") == 3 and ls.overridden("denoiseEngine"), "denoiser choice too")

# --- layer B and master: untouched ---
rs.switchToLayer(layer_b)
panel.load()
check("exposure 0.5" in cmds.getAttr(node + ".postFx") and cmds.getAttr(node + ".aov_depth") == 0
      and cmds.getAttr(node + ".denoiseEngine") == 4, "layer B still has the shared values")
check(not panel.layer_box.isChecked() and abs(panel.s["exposure"] - 0.5) < 1e-6, "panel on layer B shows them")
panel.s["exposure"] = 0.75
panel._send()  # shared (box off)
rs.switchToLayer(layer_a)
panel.load()
check(panel.layer_box.isChecked() and abs(panel.s["exposure"] - 2.0) < 1e-6,
      "back on layer A: box ticked, its own values (a shared change didn't touch them)")

# --- batch renders per layer: AOVs follow the layer ---
cmds.setAttr(node + ".exrForceMultilayer", 1)
out_a = os.path.join(ROOT, "renders", "maya_layer_a.exr").replace("\\", "/")
out_b = os.path.join(ROOT, "renders", "maya_layer_b.exr").replace("\\", "/")
cmds.bvRender(camera="perspShape", width=160, height=90, samples=8, output=out_a)
rs.switchToLayer(layer_b)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=8, output=out_b)
ca, cb = exr_channels(out_a), exr_channels(out_b)
check("Z" in ca and "Z" not in cb, "layer A's file has Depth, layer B's doesn't (%d / %d channels)" % (len(ca), len(cb)))

# --- releasing ---
rs.switchToLayer(layer_a)
panel.load()
panel.layer_box.setChecked(False)
check(not ls.is_claimed() and "exposure 0.75" in cmds.getAttr(node + ".postFx") and cmds.getAttr(node + ".aov_depth") == 0,
      "unticking removes the layer's own settings: shared values again")

# --- Render View: eye buttons, Depth as a layer ---
def status():
    return json.loads(cmds.bvRenderView(status=True))


def wait():
    t = time.time()
    while time.time() - t < 300:
        st = status()
        if not st["running"] and not st.get("preparing") and st["samples"] >= st["total"] > 0:
            return st
        time.sleep(0.05)
    return status()


def shown_mean():
    frame = json.loads(cmds.bvRenderView(frame=True, since=-1))
    b = ctypes.string_at(frame["address"], frame["width"] * frame["height"] * 4)
    return sum(b[1::4]) / (len(b) / 4)


rs.switchToLayer(rs.getDefaultRenderLayer())
panel = make_panel()  # (a new window forgets what was asked for to look at)
plain_text = pfx.text_of(pfx.default_settings())
cmds.setAttr(node + ".postFx", plain_text, type="string")
cmds.bvRenderView(start=True, camera="perspShape", width=320, height=180, samples=32)
st = wait()
rendered = [k for k, _ in st.get("aovs", [])]
panel.set_rendered(rendered, st.get("aovsEmpty", []), True)
check("position" not in rendered and "refr_depth" not in rendered, "nothing extra is rendered until asked for (%d passes)"
      % len(rendered))
check("sss" in st.get("aovsEmpty", []), "status lists passes nothing in the scene makes (%s)" % ", ".join(st.get("aovsEmpty", [])))
names = {k: v[0][0].text() for k, v in panel.row_names.items()}
check("not in scene" in names["sss"] and "not rendered" in names["position"] and names["diffuse_lighting"] == "Diffuse Lighting"
      and names["depth"] == "Depth", "pass names say 'not in scene' / 'not rendered' (%s | %s)" % (names["sss"], names["position"]))
cmds.bvRenderView(postFx=plain_text)
plain = shown_mean()
del rerenders[:]
panel.solo_buttons["position"].setChecked(True)
check(len(rerenders) == 0 and cmds.optionVar(query=pfx.VIEW_AOVS) == "position",
      "eye on a pass that isn't there: no render is started; it is asked for in the next one")
cmds.bvRenderView(start=True, camera="perspShape", width=320, height=180, samples=32)
st = wait()
check("position" in [k for k, _ in st.get("aovs", [])], "the next Render View render has it")
panel.set_rendered([k for k, _ in st.get("aovs", [])], st.get("aovsEmpty", []), True)
check(panel.row_names["position"][0][0].text() == "World Position", "its name is plain again")
panel.solo_buttons["position"].setChecked(False)
check(not cmds.optionVar(exists=pfx.VIEW_AOVS), "eye off: not asked for any more")
# Normals and the object ID come with every render: the eye shows them at once, nothing is asked for.
check(panel.row_names["normals"][0][0].text() == "Normals" and panel.row_names["object_id"][0][0].text() == "Object ID",
      "Normals and Object ID are never 'not rendered'")
panel.solo_buttons["normals"].setChecked(True)
seen = shown_mean()
check(seen > 20 and not cmds.optionVar(exists=pfx.VIEW_AOVS) and len(rerenders) == 0,
      "eye on Normals: shown from what every render has, no pass asked for (%.1f)" % seen)
panel.solo_buttons["object_id"].setChecked(True)
seen = shown_mean()
check(seen > 5, "eye on Object ID: shown the same way (%.1f)" % seen)
panel.solo_buttons["object_id"].setChecked(False)
check("bvViewAovs" not in (cmds.getAttr(node + ".postFx") or ""), "what is looked at is not saved in the scene")

# --- a pass shown alone keeps its own settings ---
panel.load()
panel.solo_buttons["diffuse_lighting"].setChecked(True)
alone = shown_mean()
diffuse = [q for q in panel.s["passes"] if q["key"] == "diffuse_lighting"][0]
diffuse["amount"] = 0.25
panel._send()
quarter = shown_mean()
check(alone > 5 and quarter < alone * 0.7, "eye on Diffuse Lighting, then its amount to 0.25: the soloed pass darkens (%.1f -> %.1f)"
      % (alone, quarter))
diffuse["amount"] = 1.0
panel._send()
panel.solo_buttons["diffuse_lighting"].setChecked(False)
back = shown_mean()
check(abs(back - plain) < 1.0, "eye off: the whole picture again (%.1f / %.1f)" % (plain, back))

# --- pass and group order ---
panel._add_group()
layout = pfx.layout_of(panel.s)
check(layout[0] == ("group", 1), "a new object group joins the top of the Passes list")
panel._move_item(("group", 1), 1)
panel._move_item(("group", 1), 1)
text = cmds.getAttr(node + ".postFx")
first = text.index("pass " + pfx.layout_of(panel.s)[0][1])
check(pfx.layout_of(pfx.parse(text))[2] == ("group", 1) and first < text.index("group 1"),
      "moved down twice: saved in that place, and read back there")
panel.s["groups"][0]["on"] = 0
panel._send()
text = cmds.getAttr(node + ".postFx")
back = pfx.parse(text)
check("groupoff 1" in text and " group 1 on 0 " in text and back["groups"][0]["on"] == 0
      and all(q["on"] == 1 for q in back["groups"][0]["passes"]),
      "group box off: its passes are written as off, and their own boxes come back ticked")
panel.s["groups"].remove(panel.s["groups"][0])
panel._restructure()

# --- Depth: None, then as a layer following the Depth AOV settings ---
same = shown_mean()
check(abs(same - plain) < 1.0, "Depth with blend None leaves the picture alone (%.2f / %.2f)" % (plain, same))
depth = [q for q in panel.s["passes"] if q["key"] == "depth"][0]
cmds.setAttr(node + ".depthMode", 2)
cmds.setAttr(node + ".depthUseCameraNearFar", 0)
cmds.setAttr(node + ".depthMinDepth", 80)
cmds.setAttr(node + ".depthMaxDepth", 260)
depth.update(blend="multiply", amount=1.0)
panel._send()
check(depth["invert"] == 1 and depth["depthNear"] == 80 and depth["depthFar"] == 260,
      "the Depth layer takes its range and direction from the Depth AOV settings")
dark = shown_mean()
check(dark < plain * 0.85, "Depth as Multiply, Z Normalized Inverted 80-260: darker with distance (%.1f -> %.1f)" % (plain, dark))
panel.solo_buttons["depth"].setChecked(True)
layer = shown_mean()
check(5 < layer < 250, "eye on Depth shows the layer itself, no Depth AOV rendered (%.1f)" % layer)
panel.solo_buttons["depth"].setChecked(False)
cmds.setAttr(node + ".depthMode", 1)
depth.update(blend="screen", tint=[0.6, 0.7, 1.0])
panel._send()
fog = shown_mean()
check(fog > plain * 1.05, "Depth as Screen, Z Normalized: fog with distance (%.1f -> %.1f)" % (plain, fog))
# The same through the scene read (what batch renders do): the saved text is completed from the settings.
cmds.bvRenderView(start=True, camera="perspShape", width=320, height=180, samples=32)
wait()
again = shown_mean()
check(abs(again - fog) < 3.0, "a new render gives the same picture (%.1f / %.1f)" % (fog, again))
depth_out = os.path.join(ROOT, "renders", "maya_layer_depth.exr").replace("\\", "/")
cmds.setAttr(node + ".aov_depth", 1)
cmds.setAttr(node + ".exrForceMultilayer", 1)
cmds.setAttr(node + ".exrBits", 32)
cmds.setAttr(node + ".exrCompression", 1)
cmds.bvRender(camera="perspShape", width=160, height=90, samples=8, output=depth_out)
import subprocess  # noqa: E402
oiio = r"C:\Program Files\Autodesk\Arnold\Maya2026\bin\oiiotool.exe"
if os.path.isfile(oiio):
    out = subprocess.run([oiio, depth_out, "--ch", "Z", "--printstats"], capture_output=True, text=True).stdout
    lo = float(out.split("Stats Min:")[1].split()[0])
    hi = float(out.split("Stats Max:")[1].split()[0])
    check(0.0 <= lo < 0.9 and 0.99 < hi <= 1.0001, "saved Depth AOV is normalized 0..1 (min %.3f max %.3f)" % (lo, hi))
# Bump Only view (temporary): its eye asks for Normals (No Bump); the next render makes it; the view is grey where flat.
panel.solo_buttons["bump_relief"].setChecked(True)
check(cmds.optionVar(q=pfx.VIEW_AOVS) == "normals_smooth", "Bump Only's eye asks for Normals (No Bump)")
cmds.bvRenderView(start=True, camera="perspShape", width=320, height=180, samples=32)
st = wait()
check("normals_smooth" in [k for k, _ in st.get("aovs", [])], "the next render has Normals (No Bump)")
cmds.bvRenderView(aov="bump_relief")
relief = shown_mean()
cmds.bvRenderView(aov="normals_smooth")
smooth_view = shown_mean()
check(20 < relief < 200 and abs(relief - smooth_view) > 1.0, "Bump Only view drawn (%.1f; Normals (No Bump) %.1f)"
      % (relief, smooth_view))
panel.solo_buttons["bump_relief"].setChecked(False)
cmds.bvRenderView(stop=True)

print("%s  (%d failed)" % ("ALL OK" if not failed else "FAILED", failed))
sys.stdout.flush()
os._exit(1 if failed else 0)
