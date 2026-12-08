"""Headless Maya test of the Fur node (bvFur) in a clean scene: IPR moves, the hair shader override, a picture.

    "C:/Program Files/Autodesk/Maya2026/bin/mayapy.exe" tools/maya_fur_test.py

Loads the plugin from the build folder. Writes renders/maya_fur_ball.exr (and docs/fur/renders/phase5_maya_ball.png
when tools/exr_to_png.py can convert it). The rest of the fur checks run in tools/maya_smoke_test.py.
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
os.environ["MAYA_MODULE_PATH"] = "C:/build/BrianVision/maya" + os.pathsep + os.environ.get("MAYA_MODULE_PATH", "")

import os as _os
_os.environ["BV_NO_EXR_INFO"] = "1"  # files are compared byte for byte below
import maya.standalone  # noqa: E402

maya.standalone.initialize(name="python")
import maya.cmds as cmds  # noqa: E402

failed = 0


def check(cond, what):
    global failed
    print(("OK    " if cond else "FAIL  ") + what)
    if not cond:
        failed += 1


def wait_for_render(limit=60.0):
    import json
    start = time.time()
    while time.time() - start < limit:
        status = json.loads(cmds.bvRenderView(status=True))
        if not status.get("running", False) or status.get("samples", 0) >= 4:
            return
        time.sleep(0.1)


def ipr_change(action, expected, what):
    wait_for_render()
    action()
    result = cmds.bvRenderView(update=True)
    check(result == expected, "IPR %s -> '%s' (got '%s')" % (what, expected, result))


cmds.loadPlugin("BrianVision")
import brianvision.fur as bvfur  # noqa: E402

OUT = os.path.join(ROOT, "renders", "maya_fur_ball.exr").replace("\\", "/")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
cmds.setAttr("defaultRenderGlobals.currentRenderer", "brianvision", type="string")

floor = cmds.polyPlane(width=200, height=200, name="floor")[0]
ball = cmds.polySphere(r=8, sx=64, sy=32, name="furBall")[0]
cmds.setAttr(ball + ".translate", 0, 8, 0, type="double3")
sun = cmds.directionalLight(intensity=2.5)
sun_xf = cmds.listRelatives(sun, parent=True)[0]
cmds.setAttr(sun_xf + ".rotate", -50, 30, 0, type="double3")
dome = cmds.createNode("bvDomeLight")
cmds.setAttr(dome + ".color", 0.55, 0.62, 0.75, type="double3")
cam, cam_shape = cmds.camera(focalLength=40)
cmds.setAttr(cam + ".translate", 0, 16, 40, type="double3")
cmds.setAttr(cam + ".rotate", -15, 0, 0, type="double3")

fur = bvfur.create_fur([ball])[0]
check(cmds.nodeType(fur) == "bvFur", "fur created on the ball")
# The radial comb (sphere test maps) with a warm colour and some clumping.
maps = os.path.join(ROOT, "tests", "fur").replace("\\", "/")
cmds.setAttr(fur + ".groomMap", maps + "/sphere_groom.png", type="string")
cmds.setAttr(fur + ".styleMap", maps + "/sphere_style.png", type="string")
for attr, value in (("density", 300), ("length", 2.5), ("segments", 12), ("thicknessRoot", 0.012), ("thicknessTip", 0.004),
                    ("gravity", 0.4), ("clumpCount", 1200), ("clumpAmount", 0.5), ("clumpShape", 1.5), ("frizzTip", 0.08),
                    ("rootTipBlend", 0.6), ("valueVariation", 0.25), ("hueVariation", 5), ("displayPercent", 5)):
    cmds.setAttr(fur + "." + attr, value)
cmds.setAttr(fur + ".defaultColor", 0.35, 0.2, 0.08, type="double3")
cmds.setAttr(fur + ".tipTint", 1.8, 1.6, 1.3, type="double3")

t0 = time.time()
cmds.bvRender(camera=cam_shape, width=480, height=270, samples=64, output=OUT)
check(os.path.exists(OUT), "furry ball renders in Maya (%.1f s with the scene read)" % (time.time() - t0))
furry = open(OUT, "rb").read()

# Hair Shader override: a bvHairMaterial plugged in replaces the node's own shading.
hair = cmds.shadingNode("bvHairMaterial", asShader=True)
cmds.connectAttr(hair + ".message", fur + ".hairShader")
cmds.bvRender(camera=cam_shape, width=480, height=270, samples=64, output=OUT + ".shader.exr")
check(open(OUT + ".shader.exr", "rb").read() != furry, "Hair Shader override changes the look")
cmds.disconnectAttr(hair + ".message", fur + ".hairShader")

# IPR: a fur setting reads everything again; moving the ball only moves the fur (quick update).
cmds.bvRenderView(ipr=True, camera=cam_shape, width=160, height=90, samples=16)
wait_for_render()
ipr_change(lambda: cmds.setAttr(fur + ".gravity", 0.6), "full", "fur gravity edit")
wait_for_render()
ipr_change(lambda: cmds.setAttr(ball + ".translateX", 2), "moved", "moving the furry ball")
wait_for_render()
ipr_change(lambda: cmds.setAttr(ball + ".scaleY", 1.3), "moved", "scaling the furry ball (its points don't change)")
cmds.bvRenderView(stop=True)

png = os.path.join(ROOT, "docs", "fur", "renders", "phase5_maya_ball.png")
try:
    subprocess.check_call([sys.executable, os.path.join(HERE, "exr_to_png.py"), png, OUT])
except Exception as e:  # noqa: BLE001
    print("(no PNG: %s)" % e)

print("\n%s" % ("all fur checks passed" if not failed else "%d fur checks FAILED" % failed))
cmds.quit(force=True) if hasattr(cmds, "quit") else None
sys.exit(1 if failed else 0)
