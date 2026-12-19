"""Build and render a Maya distance-falloff demo and check numerical falloff in EXR."""

import argparse
import json
import math
from pathlib import Path
import time

from crypto_check import read_exr


def colour(node, attr, value):
    from maya import cmds

    cmds.setAttr(f"{node}.{attr}", *value, type="double3")


def emissive(mesh, name, value, redshift=False):
    from maya import cmds

    material = cmds.shadingNode("RedshiftStandardMaterial" if redshift else "bvStandardMaterial",
                                asShader=True, name=name)
    cmds.setAttr(material + ".base_color_weight", 0)
    cmds.setAttr(material + ".refl_weight", 0)
    cmds.setAttr(material + ".emission_weight", 1)
    if isinstance(value, str):
        cmds.connectAttr(value, material + ".emission_color")
    else:
        colour(material, "emission_color", value)
    group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=name + "SG")
    cmds.connectAttr(material + ".outColor", group + ".surfaceShader")
    cmds.sets(mesh, forceElement=group)
    return material


def camera(name, x, width):
    from maya import cmds

    transform, shape = cmds.camera(orthographic=True, orthographicWidth=width)
    cmds.setAttr(transform + ".translate", x, 20, 0)
    cmds.setAttr(transform + ".rotateX", -90)
    cmds.setAttr(shape + ".renderable", True)
    return cmds.rename(transform, name)


def distance_node(name, targets, far, native=True):
    from maya import cmds

    node = cmds.shadingNode("bvDistance" if native else "RedshiftDistance", asTexture=True, name=name)
    if native:
        group = cmds.sets(targets, name="bvDistanceSet#")
    else:
        cmds.setAttr(node + ".includeMode", 3)
        group = cmds.createNode("RedshiftTraceSet", name=name + "Targets")
        cmds.setAttr(group + ".mode", 1)
        cmds.sets(targets, edit=True, forceElement=group)
    cmds.connectAttr(group + ".message", node + ".traceset")
    cmds.setAttr(node + ".distanceFar", far)
    return node


def gradient(node, keys):
    from maya import cmds

    cmds.setAttr(node + ".useGradient", True)
    for index, (position, rgb) in enumerate(keys):
        entry = f"{node}.gradient[{index}]"
        cmds.setAttr(entry + ".gradient_Position", position)
        cmds.setAttr(entry + ".gradient_Interp", 1)
        colour(entry, "gradient_Color", rgb)


def render(output, view, width, height, samples=32):
    from maya import cmds

    cmds.bvRender(camera=view, width=width, height=height, samples=samples, output=output.as_posix())
    assert output.is_file(), output


def wait_for_ipr():
    from maya import cmds

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        status = json.loads(cmds.bvRenderView(status=True))
        assert not status.get("error"), status
        if status.get("samples", 0) >= 4:
            return
        time.sleep(0.1)
    raise AssertionError("IPR did not produce a preview")


def demo(output):
    from maya import cmds

    cmds.file(new=True, force=True)
    for shape in cmds.ls(type="camera"):
        cmds.setAttr(shape + ".renderable", False)
    for prefix, x, native in (("Native", 0, True), ("Redshift", 17, False)):
        plate = cmds.polyPlane(name=prefix + "Receiver", w=13, h=8.6, sx=1, sy=1)[0]
        cmds.setAttr(plate + ".translateX", x)
        ring = cmds.polyTorus(name=prefix + "Ring", r=1.38, sr=0.24, sx=64, sy=16)[0]
        cmds.setAttr(ring + ".translate", x - 2.45, 0.27, -0.55)
        capsule = cmds.polyCube(name=prefix + "Bar", w=1.0, h=0.8, d=2.7)[0]
        cmds.polyBevel3(capsule, fraction=0.27, segments=5)
        cmds.setAttr(capsule + ".translate", x + 1.58, 0.44, 0.31)
        cmds.setAttr(capsule + ".rotateY", -33)
        sphere = cmds.polySphere(name=prefix + "Marker", r=0.51, sx=32, sy=20)[0]
        cmds.setAttr(sphere + ".translate", x + 3.92, 0.58, -1.15)
        targets = [ring, capsule, sphere]
        proximity = distance_node(prefix + "Distance", targets, 2.15, native)
        if native:
            gradient(proximity, ((0.00, (1.0, 0.72, 0.30)), (0.19, (1.0, 0.23, 0.075)),
                                 (0.44, (0.65, 0.045, 0.20)), (0.71, (0.14, 0.026, 0.34)),
                                 (1.00, (0.012, 0.015, 0.055))))
        else:
            colour(proximity, "colorNear", (0.15, 0.9, 0.95))
            colour(proximity, "colorFar", (0.008, 0.025, 0.08))
        emissive(plate, prefix + "Falloff", proximity + ".outColor", not native)
        for index, target in enumerate(targets):
            emissive(target, target + "Material", (0.025 + 0.01 * index, 0.04 + 0.01 * index, 0.07), not native)
        if native:
            cmds.setKeyframe(capsule, attribute="translateZ", time=1, value=0.31)
            cmds.setKeyframe(capsule, attribute="translateZ", time=40, value=2.25)
        camera(prefix + "Camera", x, 13.4)
    cmds.setAttr("defaultRenderGlobals.currentRenderer", "brianvision", type="string")
    cmds.setAttr("defaultResolution.width", 900)
    cmds.setAttr("defaultResolution.height", 600)
    cmds.setAttr("defaultResolution.deviceAspectRatio", 1.5)
    cmds.currentTime(1)
    cmds.file(rename=(output / "Distance Falloff.ma").as_posix())
    cmds.file(save=True, type="mayaAscii", force=True)
    cmds.file((output / "Distance Falloff.ma").as_posix(), open=True, force=True)
    render(output / "native.exr", "NativeCamera", 900, 600)
    render(output / "redshift-node-in-brianvision.exr", "RedshiftCamera", 900, 600)
    cmds.currentTime(40)
    render(output / "native-target-moved.exr", "NativeCamera", 900, 600)


def checks(output):
    from maya import cmds

    width = 200
    view_width = 10.0
    for native in (True, False):
        cmds.file(new=True, force=True)
        plate = cmds.polyPlane(w=10, h=10, sx=1, sy=1)[0]
        target = cmds.polyCube(w=2, h=1, d=2)[0]
        cmds.setAttr(target + ".translateY", 0.5)
        # The nearby cube is outside the target set. Its presence must not affect the field.
        decoy = cmds.polyCube(w=0.2, h=1, d=0.2)[0]
        cmds.setAttr(decoy + ".translate", 3, 0.5, 0.3)
        node = distance_node("distanceTest", [target], 3, native)
        colour(node, "colorNear", (1, 0, 0))
        colour(node, "colorFar", (0, 0, 1))
        material = emissive(plate, "distanceTestMaterial", node + ".outColor", not native)
        view = camera("TestCamera", 0, view_width)

        def values(label, x, z=0):
            path = output / (label + ".exr")
            render(path, view, width, width, samples=16)
            _, _, _, channels = read_exr(path)
            u = int((x / view_width + 0.5) * width)
            v = int((z / view_width + 0.5) * width)
            return [channels[channel][v][u] for channel in "RGB"]

        prefix = "native" if native else "redshift"
        mid = values(prefix + "-test", 2.5)
        assert abs(mid[0] - 0.5) < 0.04 and abs(mid[2] - 0.5) < 0.04, mid
        cmds.setAttr(target + ".translateX", -2)
        far = values(prefix + "-moved-test", 2.5)
        assert far[0] < 0.02 and far[2] > 0.98, far
        cmds.setAttr(target + ".translateX", 0)

        cmds.disconnectAttr(node + ".outColor", material + ".emission_color")
        colour(material, "emission_color", (0, 0, 0))
        cmds.connectAttr(node + ".outDistance", material + ".emission_colorR")
        scalar = values(prefix + "-scalar-test", 2.5)
        assert math.isclose(scalar[0], 1.5, abs_tol=0.05), scalar
        cmds.setAttr(node + ".normalizeToRange", True)
        normalized = values(prefix + "-normalized-test", 2.5)
        assert math.isclose(normalized[0], 0.5, abs_tol=0.04), normalized

        if native:
            cmds.disconnectAttr(node + ".outDistance", material + ".emission_colorR")
            cmds.connectAttr(node + ".outColor", material + ".emission_color")
            gradient(node, ((0, (1, 0, 0)), (0.5, (0, 1, 0)), (1, (0, 0, 1))))
            green = values("native-gradient-test", 2.5)
            assert green[1] > 0.93 and max(green[0], green[2]) < 0.09, green
            print("PASS native: reads the middle gradient stop", flush=True)
            cmds.bvRenderView(ipr=True, camera=view, width=width, height=width, samples=16)
            try:
                wait_for_ipr()
                cmds.setAttr(target + ".translateX", -2)
                assert cmds.bvRenderView(update=True) in ("moved", "full")
                wait_for_ipr()
                image = output / "native-ipr-moved-test.exr"
                cmds.bvRenderView(save=image.as_posix())
                _, _, _, pixels = read_exr(image)
                assert pixels["B"][100][150] > 0.98 and pixels["G"][100][150] < 0.02
            finally:
                cmds.bvRenderView(stop=True)
            print("PASS native: IPR updates when the target moves", flush=True)
        else:
            cmds.disconnectAttr(node + ".outDistance", material + ".emission_colorR")
            cmds.connectAttr(node + ".outDirection0", material + ".emission_colorR")
            direction = values("redshift-direction-test", -2.5)
            assert direction[0] > 0.98, direction
            cmds.disconnectAttr(node + ".outDirection0", material + ".emission_colorR")
            cmds.connectAttr(node + ".outColor", material + ".emission_color")
            cmds.setAttr(node + ".includeMode", 0)
            default_mode = values("redshift-exclude-self-test", -2.5)
            assert abs(default_mode[0] - 0.5) < 0.04 and abs(default_mode[2] - 0.5) < 0.04, default_mode
            print("PASS redshift: direction and default self-exclusion", flush=True)
        print(f"PASS {prefix}: halfway color, moved target, distance in cm, normalized distance", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    import maya.standalone
    maya.standalone.initialize()
    from maya import cmds
    cmds.loadPlugin("redshift4maya", quiet=True)
    cmds.loadPlugin("BrianVision", quiet=True)
    cmds.currentUnit(linear="cm")
    if not args.checks_only:
        demo(args.output.resolve())
    checks(args.output.resolve())
    maya.standalone.uninitialize()
