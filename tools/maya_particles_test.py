"""Render Maya particles with every Particle Instancing mode and measure the EXRs.

Run with mayapy and a BrianVision module on MAYA_MODULE_PATH. Pass a writable output
directory. The Python executable on PATH builds the contact sheet with Pillow.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from crypto_check import read_exr

WIDTH, HEIGHT = 320, 180
MODES = (
    ("Spheres", "spheres"),
    ("Instanced Objects", "instanced-objects"),
    ("Points", "points"),
    ("Dot", "dot"),
    ("Circle", "circle"),
    ("Circle Filled", "circle-filled"),
    ("Square", "square"),
    ("Streak", "streak"),
)


def bounds(channels, channel):
    pixels = [(x, y) for y, row in enumerate(channels[channel])
              for x, value in enumerate(row) if value > 0.35]
    assert pixels, "Missing " + channel + " particle"
    xs, ys = zip(*pixels)
    return min(xs), min(ys), max(xs) + 1, max(ys) + 1


def size(box):
    left, top, right, bottom = box
    return right - left, bottom - top


def contact_sheet(out):
    from PIL import Image, ImageDraw

    header = 25
    cell = HEIGHT + header
    sheet = Image.new("RGB", (WIDTH * 4, cell * 2), (23, 25, 30))
    draw = ImageDraw.Draw(sheet)

    def srgb(value):
        value = max(0.0, min(1.0, value))
        return round(255 * (12.92 * value if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055))

    for index, (label, stem) in enumerate(MODES):
        w, h, _, channels = read_exr(out / (stem + ".exr"))
        data = bytes(srgb(channels[c][y][x]) for y in range(h) for x in range(w) for c in "RGB")
        x, y = (index % 4) * WIDTH, (index // 4) * cell
        draw.text((x + 10, y + 7), label, fill=(235, 237, 243))
        sheet.paste(Image.frombytes("RGB", (w, h), data), (x, y + header))
    sheet.save(out / "modes.png")


def test(out, alembic_plugin):
    import maya.standalone

    maya.standalone.initialize(name="python")
    import maya.cmds as cmds

    cmds.loadPlugin("BrianVision")
    print("BrianVision module", cmds.pluginInfo("BrianVision", q=True, path=True), flush=True)
    cmds.currentUnit(time="film")
    cmds.setAttr("defaultRenderGlobals.currentRenderer", "brianvision", type="string")
    cam, cam_shape = cmds.camera(orthographic=True, orthographicWidth=16, focalLength=35)
    cmds.setAttr(cam + ".translateZ", 18)
    transform, shape = cmds.particle(position=[(-4, 0, 0), (4, 0, -4)], name="modeParticles")
    def set_particle_data(shape):
        for attr, kind, values in (
            ("rgbPP", "vectorArray", [(1, 0, 0), (0, 1, 0)]),
            ("radiusPP", "doubleArray", [0.6, 1.0]),
            ("velocity", "vectorArray", [(0, 0, 0), (48, 0, 0)]),
            ("spriteTwistPP", "doubleArray", [0, 45]),
            ("opacityPP", "doubleArray", [1.0, 1.0]),
        ):
            if not cmds.attributeQuery(attr, node=shape, exists=True):
                cmds.addAttr(shape, longName=attr, dataType=kind)
            flag = "vectorValue" if kind == "vectorArray" else "floatValue"
            for particle_id, value in enumerate(values):
                cmds.particle(shape, edit=True, attribute=attr, id=particle_id, **{flag: value})

    set_particle_data(shape)

    # Instanced Objects keeps the source mesh's material, which can read the particle colour.
    source = cmds.polyCube(width=0.9, height=0.9, depth=0.9, name="particleSource")[0]
    cmds.setAttr(source + ".visibility", False)
    material = cmds.shadingNode("bvStandardMaterial", asShader=True)
    shader_group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True)
    cmds.connectAttr(material + ".outColor", shader_group + ".surfaceShader")
    cmds.sets(source, edit=True, forceElement=shader_group)
    cmds.setAttr(material + ".base_color_weight", 0)
    cmds.setAttr(material + ".refl_weight", 0)
    cmds.setAttr(material + ".emission_weight", 1)
    userdata = cmds.shadingNode("bvUserDataColor", asUtility=True)
    cmds.setAttr(userdata + ".attributeName", "rgbPP", type="string")
    cmds.connectAttr(userdata + ".out", material + ".emission_color")

    settings = []
    for index, (_, stem) in enumerate(MODES):
        mode_set = cmds.createNode("bvObjectSettings", name=stem.replace("-", "_") + "Settings")
        settings.append(mode_set)
        for attr, value in (("particleInstanceMode", index), ("particleDotSize", 12.0),
                            ("particleRadius", 0.25), ("particleShading", 1)):
            cmds.setAttr(mode_set + "." + attr, value)
        if index == 1:
            cmds.connectAttr(source + ".message", mode_set + ".instanceObjects[0]")
        cmds.sets(transform, edit=True, addElement=mode_set)

    def enable(index):
        for i, mode_set in enumerate(settings):
            cmds.setAttr(mode_set + ".instanceOverride", i == index)

    def render(stem):
        path = out / (stem + ".exr")
        cmds.bvRender(camera=cam_shape, width=WIDTH, height=HEIGHT, samples=64, output=path.as_posix())
        w, h, _, channels = read_exr(path)
        assert (w, h) == (WIDTH, HEIGHT)
        red, green = bounds(channels, "R"), bounds(channels, "G")
        assert red[2] < green[0], (stem, red, green)
        print("OK", stem, "red", size(red), "green", size(green), flush=True)
        return channels, red, green

    results = {}
    for index, (_, stem) in enumerate(MODES):
        enable(index)
        results[stem] = render(stem)

    for stem, expected in (("dot", (12, 12)), ("points", (10, 10)), ("circle-filled", (40, 40)),
                           ("circle", (40, 40)), ("square", (57, 57)), ("streak", (60, 20))):
        assert all(abs(a - b) <= 2 for a, b in zip(size(results[stem][2]), expected)), (stem, expected)
    assert size(results["circle-filled"][1]) == (24, 24), "radiusPP changes the disc diameter"
    ring, _, green = results["circle"]
    cx, cy = (green[0] + green[2]) // 2, (green[1] + green[3]) // 2
    assert ring["G"][cy][cx] < 0.05 and ring["G"][cy][green[2] - 2] > 0.7
    print("OK ring centre and rim", ring["G"][cy][cx], ring["G"][cy][green[2] - 2], flush=True)

    enable(7)
    cmds.setAttr(settings[7] + ".particleStreakLength", 0)
    _, _, stopped = render("streak-zero-length")
    length = size(results["streak"][2])[0] - size(stopped)[0]
    assert abs(length - 40) <= 2, length
    print("OK velocity adds", length, "pixels to streak length", flush=True)
    cmds.setAttr(settings[7] + ".particleStreakLength", 1)
    cmds.setAttr(settings[7] + ".particleStreakRoundEnds", False)
    square_ends, _, box = render("streak-square-ends")
    rounded, _, _ = results["streak"]
    assert square_ends["G"][box[1] + 1][box[0] + 1] > 0.9
    assert rounded["G"][box[1] + 1][box[0] + 1] < 0.1
    print("OK streak rounded and square corners",
          rounded["G"][box[1] + 1][box[0] + 1], square_ends["G"][box[1] + 1][box[0] + 1], flush=True)

    enable(3)
    cmds.setAttr(cam_shape + ".orthographic", False)
    _, left_dot, right_dot = render("dot-perspective")
    for dot in (left_dot, right_dot):
        assert all(abs(d - 12) <= 1 for d in size(dot)), dot

    cmds.bvRenderView(ipr=True, camera=cam_shape, width=WIDTH, height=HEIGHT, samples=16)
    try:
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            status = json.loads(cmds.bvRenderView(status=True))
            if not status.get("running", False) or status.get("samples", 0) >= 4:
                break
            time.sleep(0.1)
        cmds.setAttr(cam + ".rotateY", 10)
        update = cmds.bvRenderView(update=True)
        assert update == "full", update
        print("OK IPR camera orbit rebuilds sprites", flush=True)
    finally:
        cmds.bvRenderView(stop=True)

    cmds.setAttr(cam + ".rotateY", 0)
    cmds.setAttr(cam_shape + ".orthographic", True)
    settings_node = cmds.createNode("bvRenderGlobals", name="bvRenderGlobals")
    for name, value in (("motionBlurEnable", 1), ("motionBlurDeformationEnable", 1),
                        ("motionBlurFrameDuration", 1), ("motionBlurShutterStart", 0), ("motionBlurShutterEnd", 1)):
        cmds.setAttr(settings_node + "." + name, value)
    blur_path = out / "dot-motion-blur.exr"
    cmds.bvRender(camera=cam_shape, width=WIDTH, height=HEIGHT, samples=128, output=blur_path.as_posix())
    _, _, _, blurred = read_exr(blur_path)
    dots, _, green = results["dot"]
    row, col = HEIGHT // 2, green[2] + 6
    sharp, smeared = dots["A"][row][col], blurred["A"][row][col]
    assert sharp < 0.05 and 0.1 < smeared < 0.8, (sharp, smeared)
    print("OK velocity motion blur coverage", sharp, smeared, flush=True)
    cmds.setAttr(settings_node + ".motionBlurEnable", 0)

    cmds.setAttr(transform + ".visibility", False)
    n_transform, n_shape = cmds.nParticle(position=[(-4, 0, 0), (4, 0, -4)], name="modeNParticles")
    set_particle_data(n_shape)
    cmds.sets(n_transform, edit=True, addElement=settings[3])

    glow = cmds.shadingNode("bvStandardMaterial", asShader=True)
    cmds.setAttr(glow + ".emission_color", 1, 1, 1, type="double3")
    cmds.setAttr(glow + ".emission_weight", 2)
    cmds.connectAttr(glow + ".message", settings[3] + ".particleShader")
    glow_channels, _, _ = render("nparticle-material-glow")
    peak = max(map(max, glow_channels["G"]))
    assert 1.95 <= peak <= 2.05, peak
    print("OK nParticle set material emission peak", peak, flush=True)

    cmds.particle(n_shape, edit=True, attribute="opacityPP", id=1, floatValue=0)
    opacity_path = out / "nparticle-opacity.exr"
    cmds.bvRender(camera=cam_shape, width=WIDTH, height=HEIGHT, samples=64, output=opacity_path.as_posix())
    _, _, _, alpha_channels = read_exr(opacity_path)
    green_peak = max(map(max, alpha_channels["G"]))
    assert green_peak < 0.01 and max(map(max, alpha_channels["R"])) > 1.9
    print("OK transparent nParticle green peak", green_peak, flush=True)

    cmds.particle(n_shape, edit=True, attribute="opacityPP", id=1, floatValue=1)
    cmds.setAttr(settings[3] + ".particleShading", 0)
    cmds.setAttr(glow + ".emission_weight", 0)
    cmds.setAttr(glow + ".refl_weight", 0)
    cmds.directionalLight(intensity=4)
    lit, _, _ = render("nparticle-lit")
    lit_peak = max(map(max, lit["G"]))
    print("OK nParticle lit green peak", lit_peak, flush=True)

    if alembic_plugin:
        cmds.loadPlugin("AbcExport")
        fixture = (out / "particle-fixture.abc").as_posix()
        cmds.AbcExport(j='-frameRange 1 1 -root %s -file "%s"' % (n_transform, fixture))
        cmds.setAttr(n_transform + ".visibility", False)
        cmds.loadPlugin(alembic_plugin.as_posix())
        cmds.AbcImport(fixture, mode="import")
        # The upgraded importer also creates a Maya preview instancer.
        for preview in cmds.ls(type="instancer"):
            cmds.setAttr(preview + ".visibility", False)
        (abc_shape,) = cmds.ls(type="abcPointsShape")
        (abc_transform,) = cmds.listRelatives(abc_shape, parent=True, fullPath=True)
        abc_set = cmds.createNode("bvObjectSettings", name="alembicSettings")
        cmds.sets(abc_transform, edit=True, addElement=abc_set)
        cmds.setAttr(abc_set + ".instanceOverride", True)
        cmds.setAttr(abc_set + ".particleInstanceMode", 3)
        cmds.setAttr(abc_set + ".particleDotSize", 12)
        cmds.setAttr(abc_set + ".particleShading", 1)
        abc_path = out / "alembic-dot.exr"
        cmds.bvRender(camera=cam_shape, width=WIDTH, height=HEIGHT, samples=64, output=abc_path.as_posix())
        _, _, _, channels = read_exr(abc_path)
        left = {"R": [row[:WIDTH // 2] for row in channels["R"]]}
        right = {"R": [row[WIDTH // 2:] for row in channels["R"]]}
        diameters = [size(bounds(side, "R")) for side in (left, right)]
        assert all(abs(d - 12) <= 1 for diameter in diameters for d in diameter), diameters
        print("OK Alembic point dots", diameters, flush=True)

    subprocess.run(["python", __file__, str(out), "--contact-sheet"], check=True)
    maya.standalone.uninitialize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alembic-plugin", type=Path, help="AbcImport upgrade with abcPointsShape support")
    parser.add_argument("--contact-sheet", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.contact_sheet:
        contact_sheet(args.output)
    else:
        test(args.output, args.alembic_plugin)


