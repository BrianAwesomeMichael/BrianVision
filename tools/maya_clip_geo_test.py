"""Create and test a non-destructive BrianVision Clip Geo scene in Maya 2026."""

import argparse
import json
from pathlib import Path
import time

from crypto_check import read_exr


def run(output):
    import maya.cmds as cmds
    import maya.mel as mel

    def assign(mesh, name, rgb):
        material = cmds.shadingNode("bvStandardMaterial", name=name, asShader=True)
        cmds.setAttr(material + ".base_color", *rgb, type="double3")
        cmds.setAttr(material + ".refl_roughness", 0.28)
        group = cmds.sets(empty=True, renderable=True, noSurfaceShader=True, name=name + "SG")
        cmds.connectAttr(material + ".outColor", group + ".surfaceShader")
        cmds.sets(mesh, forceElement=group)
        return material

    def render(name, camera="ClipCamera", width=900, height=650, samples=64):
        path = output / (name + ".exr")
        cmds.bvRender(camera=camera, width=width, height=height, samples=samples, output=path.as_posix())
        return path

    def pixels(path):
        return read_exr(path)[3]

    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    receiver = cmds.polyCube(w=6, h=3, d=5, name="TexturedReceiver")[0]
    cutter = cmds.polySphere(r=1.75, sx=48, sy=32, name="SphereCutter")[0]
    cmds.move(0.85, 1.6, 0.65, cutter)
    bore = cmds.polyCylinder(r=0.56, h=6, sx=48, name="BoreCutter")[0]
    cmds.move(-1.9, 0, -0.85, bore)
    marker = cmds.polyCube(w=0.65, h=0.65, d=0.65, name="UntouchedMarker")[0]
    cmds.move(-4.1, 0.0, 1.1, marker)

    material = assign(receiver, "ReceiverFinish", (0.08, 0.43, 0.51))
    checker = cmds.shadingNode("checker", name="ReceiverTexture", asTexture=True)
    place = cmds.shadingNode("place2dTexture", name="ReceiverUV", asUtility=True)
    cmds.connectAttr(place + ".outUV", checker + ".uvCoord")
    cmds.setAttr(place + ".repeatUV", 6, 6, type="double2")
    cmds.setAttr(checker + ".color1", 0.05, 0.24, 0.27, type="double3")
    cmds.setAttr(checker + ".color2", 0.36, 0.65, 0.63, type="double3")
    cmds.connectAttr(checker + ".outColor", material + ".base_color")
    assign(marker, "MarkerFinish", (0.9, 0.31, 0.09))
    assign([cutter, bore], "CutterGuide", (0.87, 0.28, 0.16))

    cmds.select(receiver)
    clip = mel.eval("bvCreateClipGeo()")
    cmds.select(cutter, bore)
    mel.eval('source "AEbvClipGeoTemplate.mel"')
    mel.eval(f'bvClipGeoSetSelection "{clip}.cutters"')
    cmds.setAttr(clip + ".edgeRadius", 0.21)

    light = cmds.directionalLight(intensity=2.3)
    cmds.setAttr(cmds.listRelatives(light, parent=True)[0] + ".rotate", -55, -28, 0)
    rim = cmds.directionalLight(intensity=1.25, rgb=(0.76, 0.86, 1.0))
    cmds.setAttr(cmds.listRelatives(rim, parent=True)[0] + ".rotate", -29, 130, 0)
    camera, shape = cmds.camera(orthographic=True, orthographicWidth=11.5)
    camera = cmds.rename(camera, "ClipCamera")
    cmds.setAttr(camera + ".translate", 7, 10, 12)
    target = cmds.spaceLocator(name="CameraAim")[0]
    cmds.setAttr(target + ".translateX", -0.4)
    cmds.delete(cmds.aimConstraint(target, camera, aimVector=(0, 0, -1), upVector=(0, 1, 0),
                                   worldUpType="vector", worldUpVector=(0, 1, 0)))
    cmds.delete(target)
    top, _ = cmds.camera(orthographic=True, orthographicWidth=10.0)
    top = cmds.rename(top, "ClipTopCamera")
    cmds.setAttr(top + ".translateY", 15)
    cmds.setAttr(top + ".rotateX", -90)
    cmds.setAttr("defaultRenderGlobals.currentRenderer", "brianvision", type="string")
    cmds.setAttr("defaultResolution.width", 900)
    cmds.setAttr("defaultResolution.height", 650)
    cmds.setAttr("defaultResolution.deviceAspectRatio", 900 / 650)
    cmds.setKeyframe(cutter, attribute="translateX", time=1, value=0.85)
    cmds.setKeyframe(cutter, attribute="translateX", time=40, value=1.95)
    cmds.currentTime(1)
    cmds.select(clip)
    scene = output / "Clip Geo.ma"
    cmds.file(rename=scene.as_posix())
    cmds.file(save=True, type="mayaAscii", force=True)
    cmds.file(scene.as_posix(), open=True, force=True)
    original = cmds.polyEvaluate(receiver, face=True)

    rounded = render("clip-rounded")
    cmds.setAttr(clip + ".edgeRadius", 0)
    sharp = render("clip-no-rounding")
    cmds.setAttr(clip + ".edgeRadius", 0.21)
    smooth_pixels, sharp_pixels = pixels(rounded), pixels(sharp)
    changed = sum(abs(a - b) > 0.015 for row_a, row_b in zip(smooth_pixels["G"], sharp_pixels["G"])
                  for a, b in zip(row_a, row_b))
    assert changed > 100, changed
    clipped = pixels(render("clip-top", top, 200, 200, 32))
    assert clipped["A"][83][62] < 0.05, clipped["A"][83][62]  # Through-hole.
    assert clipped["A"][113][117] > 0.95  # The cavity retains a shaded cap.
    assert clipped["A"][122][18] > 0.95  # Object outside the receiver set.
    cap_colors = [clipped["G"][y][x] for y in range(102, 122) for x in range(107, 126)]
    assert max(cap_colors) - min(cap_colors) > 0.15
    cmds.currentTime(40)
    moved = pixels(render("clip-moved"))
    assert moved["G"] != smooth_pixels["G"]
    assert cmds.polyEvaluate(receiver, face=True) == original == 6
    print(f"PASS: through-hole, textured cap, receiver-set isolation, moving cutter, original topology, "
          f"and {changed} pixels changed by Round Corners", flush=True)

    cmds.currentTime(1)
    cmds.bvRenderView(ipr=True, camera=top, width=200, height=200, samples=16)
    try:
        # Updates wait while the first upload is still running: let it finish first.
        deadline = time.monotonic() + 60
        while json.loads(cmds.bvRenderView(status=True)).get("preparing") and time.monotonic() < deadline:
            time.sleep(0.1)
        cmds.setAttr(bore + ".translateX", -0.9)
        update = cmds.bvRenderView(update=True)
        assert update == "full", update
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            status = json.loads(cmds.bvRenderView(status=True))
            assert not status.get("error"), status
            if status.get("samples", 0) >= 4:
                break
            time.sleep(0.1)
        else:
            raise AssertionError("IPR did not render the moved cutter")
        ipr_image = output / "clip-ipr-moved.exr"
        cmds.bvRenderView(save=ipr_image.as_posix())
        alpha = pixels(ipr_image)["A"]
        assert alpha[83][62] > 0.95 and alpha[83][82] < 0.05
    finally:
        cmds.bvRenderView(stop=True)
    print("PASS: the hole follows a translated cutter in IPR", flush=True)

    cmds.setAttr(bore + ".scale", 20, 20, 20)
    covered = pixels(render("clip-covered", top, 200, 200, 16))["A"]
    assert covered[100][100] < 0.05 and covered[122][18] > 0.95
    print("PASS: a fully enclosed receiver is removed and the unselected marker remains", flush=True)


def check_arnold(output):
    from maya import cmds

    cmds.loadPlugin("mtoa", quiet=True)
    cmds.file(new=True, force=True)
    left, right = [cmds.polyCube(w=3, h=2, d=3)[0] for _ in range(2)]
    cmds.setAttr(left + ".translateX", -2)
    cmds.setAttr(right + ".translateX", 2)
    left_shape = cmds.listRelatives(left, shapes=True)[0]
    cmds.setAttr(left_shape + ".aiTraceSets", "ClipTargets", type="string")
    cutter = cmds.polyCube(w=9, h=5, d=1.0)[0]
    cmds.setAttr(cutter + ".translateZ", 0.3)
    shader = cmds.shadingNode("aiClipGeo", asShader=True)
    group = cmds.sets(empty=True, renderable=True, noSurfaceShader=True)
    cmds.connectAttr(shader + ".outColor", group + ".surfaceShader")
    cmds.sets(cutter, forceElement=group)
    cmds.setAttr(shader + ".traceSet", "ClipTargets", type="string")
    camera, _ = cmds.camera(orthographic=True, orthographicWidth=10)
    cmds.setAttr(camera + ".translateY", 15)
    cmds.setAttr(camera + ".rotateX", -90)
    for inclusive in (True, False):
        cmds.setAttr(shader + ".inclusive", inclusive)
        path = output / ("arnold-inclusive.exr" if inclusive else "arnold-exclusive.exr")
        cmds.bvRender(camera=camera, width=200, height=200, samples=16, output=path.as_posix())
        alpha = read_exr(path)[3]["A"]
        assert (alpha[106][60] < 0.05) == inclusive
        assert (alpha[106][140] < 0.05) != inclusive
    print("PASS: Arnold root aiClipGeo with inclusive and exclusive trace sets", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arnold", action="store_true", help="Also test an Arnold aiClipGeo scene.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    import maya.standalone
    maya.standalone.initialize()
    from maya import cmds
    cmds.loadPlugin("BrianVision", quiet=True)
    run(args.output.resolve())
    if args.arnold:
        check_arnold(args.output.resolve())
    maya.standalone.uninitialize()
