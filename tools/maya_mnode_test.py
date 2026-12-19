"""Test the bvMNode node in Maya 2026: a Michelangelo .mnode file wired channel by channel into a material.

mayapy tools/maya_mnode_test.py <output folder>   (uses tests/mnode/*.mnode, exported from Michelangelo)
"""

import argparse
from pathlib import Path

from crypto_check import read_exr

HERE = Path(__file__).resolve().parent
FILES = HERE.parent / "tests" / "mnode"


def run(output):
    import maya.cmds as cmds

    ok = []

    def check(name, condition, detail=""):
        print(("OK   " if condition else "FAIL ") + name + (" (" + detail + ")" if detail else ""))
        ok.append(bool(condition))

    def mean(path, x0=0.3, x1=0.7, y0=0.3, y1=0.7):
        w, h, _, img = read_exr(path)
        sums = [0.0, 0.0, 0.0]
        n = 0
        for y in range(int(h * y0), int(h * y1)):
            for x in range(int(w * x0), int(w * x1)):
                for c, k in enumerate("RGB"):
                    sums[c] += img[k][y][x]
                n += 1
        return [s / n for s in sums]

    def render(name, samples=64):
        path = output / (name + ".exr")
        cmds.bvRender(camera=cam, width=320, height=240, samples=samples, output=path.as_posix())
        return path

    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    ball = cmds.polySphere(r=5, sx=96, sy=64, name="mnBall")[0]
    cam = cmds.camera(name="mnCam")[0]
    cmds.move(0, 0, 22, cam)
    cmds.setAttr(cam + ".renderable", True)
    light = cmds.shadingNode("bvDomeLight", asLight=True)
    material = cmds.shadingNode("bvStandardMaterial", asShader=True, name="mnMaterial")
    cmds.setAttr(material + ".base_color", 0.2, 0.4, 0.9, type="double3")
    group = cmds.sets(empty=True, renderable=True, noSurfaceShader=True, name="mnMaterialSG")
    cmds.connectAttr(material + ".outColor", group + ".surfaceShader")
    cmds.sets(ball, forceElement=group)
    check("bvStandardMaterial has no mnodeFile any more", not cmds.attributeQuery("mnodeFile", node=material, exists=True))

    plain = mean(render("plain"))
    network = cmds.shadingNode("bvMNode", asTexture=True, name="barrel")
    outs = ["outColor", "outMetal", "outRoughness", "outAO", "outOpacity", "outEmission", "outHeight", "outSSS",
            "outSSSColor", "outMask", "outSculpt"]
    check("bvMNode has every channel output", all(cmds.attributeQuery(o, node=network, exists=True) for o in outs))
    cmds.setAttr(network + ".file", (FILES / "Barrel_staves.mnode").as_posix(), type="string")

    # Colour alone.
    cmds.connectAttr(network + ".outColor", material + ".base_color")
    colour = mean(render("colour"))
    check("Out Color changes the ball", max(abs(a - b) for a, b in zip(colour, plain)) > 0.02,
          "plain %s, wired %s" % (["%.3f" % v for v in plain], ["%.3f" % v for v in colour]))
    check("Out Color isn't the material's blue any more", colour[2] < colour[0] * 1.5)

    # Colour into a different input: emission (glows the wood colour, base made black).
    cmds.disconnectAttr(network + ".outColor", material + ".base_color")
    cmds.setAttr(material + ".base_color", 0, 0, 0, type="double3")
    cmds.setAttr(material + ".refl_weight", 0)
    cmds.setAttr(light + ".multiplier", 0)
    cmds.connectAttr(network + ".outColor", material + ".emission_color")
    cmds.setAttr(material + ".emission_weight", 1)
    glow = mean(render("glow"))
    check("Out Color into Emission Color glows", sum(glow) > 0.05, "%s" % ["%.3f" % v for v in glow])
    ratio_glow = glow[0] / max(glow[2], 1e-6)
    ratio_colour = colour[0] / max(colour[2], 1e-6)
    check("glow has the wood's colour balance", 0.6 < ratio_glow / max(ratio_colour, 1e-6) < 1.6,
          "R/B glow %.2f, lit %.2f" % (ratio_glow, ratio_colour))
    cmds.disconnectAttr(network + ".outColor", material + ".emission_color")
    cmds.setAttr(material + ".emission_weight", 0)
    cmds.setAttr(light + ".multiplier", 1)
    cmds.setAttr(material + ".refl_weight", 1)
    cmds.setAttr(material + ".base_color", 0.2, 0.4, 0.9, type="double3")

    # Full set: colour, metal, roughness, bump through bump2d.
    cmds.connectAttr(network + ".outColor", material + ".base_color")
    cmds.connectAttr(network + ".outMetal", material + ".metalness")
    cmds.connectAttr(network + ".outRoughness", material + ".refl_roughness")
    # (Under an even dome a bump hardly shows: a low side light for this check.)
    cmds.setAttr(light + ".multiplier", 0.1)
    sun = cmds.directionalLight(intensity=3)
    cmds.rotate(0, 80, 0, cmds.listRelatives(sun, parent=True)[0])
    no_bump = render("no_bump")
    bump = cmds.shadingNode("bump2d", asUtility=True)
    cmds.setAttr(bump + ".bumpDepth", 1.0)  # = 0.1 cm, what bvrender --mnode uses
    cmds.connectAttr(network + ".outHeight", bump + ".bumpValue")
    cmds.connectAttr(bump + ".outNormal", material + ".bump_input")
    with_bump = render("bump")
    a, b = read_exr(no_bump)[3], read_exr(with_bump)[3]
    flat_a = [v for row in a["R"] for v in row]
    flat_b = [v for row in b["R"] for v in row]
    diff = sum(abs(x - y) for x, y in zip(flat_a, flat_b)) / len(flat_a)
    check("Out Height through bump2d changes the shading", diff > 0.001, "mean |diff| %.4f" % diff)
    cmds.delete(cmds.listRelatives(sun, parent=True)[0])
    cmds.setAttr(light + ".multiplier", 1)

    # Settings line that doesn't exist: a warning, the render still works.
    cmds.setAttr(network + ".settings", "No Such Setting=1", type="string")
    bad = mean(render("bad_setting"))
    check("an unknown setting doesn't stop the render", sum(bad) > 0.01)
    cmds.setAttr(network + ".settings", "", type="string")

    # Missing file: input keeps its own value.
    cmds.setAttr(network + ".file", "Z:/does/not/exist.mnode", type="string")
    missing = mean(render("missing"))
    check("a missing file renders without the network", sum(missing) > 0.01)

    # Swatch of the node itself.
    cmds.setAttr(network + ".file", (FILES / "Coarse_skin.mnode").as_posix(), type="string")
    swatch = output / "swatch.exr"
    cmds.bvRenderView(swatch=network, save=swatch.as_posix())
    sw = mean(swatch, 0.4, 0.6, 0.4, 0.6)
    check("the node's swatch shows its colour", sum(sw) > 0.05 and sw[0] > sw[2], "%s" % ["%.3f" % v for v in sw])
    return all(ok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    import maya.standalone
    maya.standalone.initialize()
    from maya import cmds
    cmds.loadPlugin("BrianVision", quiet=True)
    good = run(args.output.resolve())
    print("ALL OK" if good else "SOME FAILED")
    maya.standalone.uninitialize()
