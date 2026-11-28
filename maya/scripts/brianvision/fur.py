"""BrianVision Fur (bvFur): create fur on meshes, load and save .fur.json presets.

The .fur.json layout is docs/fur/GROOM_SPEC.md (Shared Groom Map Spec v2, shared with Michelangelo):
    {"groomSpec": 2, "name": ..., "maps": {"groom", "style", "color", "tipColor", "uvSet"}, "params": {...}}
Parameter keys are the bvFur attribute names. The core renderer reads the same files (bv::loadFurPreset).

    import brianvision.fur as fur
    shapes = fur.create_fur()                     # on the selected meshes
    fur.load_preset(shapes[0], "C:/grooms/head.fur.json")
    fur.save_preset(shapes[0], "C:/grooms/copy.fur.json")
"""

import json
import os

import maya.cmds as cmds

SPEC_VERSION = 2

# Parameter keys (= attribute names) by kind.
FLOATS = ["density", "length", "lengthVariance", "thicknessRoot", "thicknessTip", "lodPixelsPerSegment",
          "defaultDirection", "maxLean", "directionNoise", "directionNoiseScale", "gravity", "curlRadius",
          "curlFrequency", "curlRandomness", "curlStart", "clumpAmount", "clumpShape", "frizzRoot", "frizzTip",
          "frizzFrequency", "rootTipBlend", "hueVariation", "valueVariation", "melanin", "pheomelanin",
          "specularStrength", "longitudinalRoughness", "azimuthalRoughness", "cuticleTilt", "ior", "transmission",
          "memoryBudgetMb"]
INTS = ["maxHairCount", "seed", "segments", "clumpCount"]
BOOLS = ["autoLod", "gravityWhenNoDirection", "ribbons"]
COLORS = ["defaultColor", "tipTint", "dyeColor", "specularTint"]
MAPS = {"groom": "groomMap", "style": "styleMap", "color": "colorMap", "tipColor": "tipColorMap"}


def _mesh_shapes(nodes):
    shapes = []
    for n in nodes:
        if cmds.nodeType(n) == "mesh":
            if not cmds.getAttr(n + ".intermediateObject"):
                shapes.append(n)
            continue
        for s in cmds.listRelatives(n, shapes=True, fullPath=True, type="mesh") or []:
            if not cmds.getAttr(s + ".intermediateObject"):
                shapes.append(s)
    return shapes


def create_fur(meshes=None, preset=None):
    """A bvFur shape under each mesh's transform, fed by the mesh (it moves and deforms with it). Rest Frame = the
    start of the playback range. Returns the new fur shapes (and selects them)."""
    meshes = _mesh_shapes(meshes if meshes is not None else cmds.ls(selection=True, long=True) or [])
    if not meshes:
        cmds.warning("BrianVision Fur: select one or more meshes first.")
        return []
    if not cmds.pluginInfo("BrianVision", query=True, loaded=True):
        cmds.loadPlugin("BrianVision")
    made = []
    for mesh in meshes:
        xf = cmds.listRelatives(mesh, parent=True, fullPath=True)[0]
        short = xf.split("|")[-1]
        fur = cmds.createNode("bvFur", parent=xf, name=short + "FurShape")
        fur = cmds.ls(fur, long=True)[0]
        cmds.connectAttr(mesh + ".outMesh", fur + ".inMesh")
        cmds.setAttr(fur + ".restFrame", cmds.playbackOptions(query=True, minTime=True))
        if preset:
            load_preset(fur, preset)
        made.append(fur)
    cmds.select(made, replace=True)
    return made


def load_preset(node, path):
    """Fills a bvFur's parameters and map paths from a .fur.json (keys not in the file keep their values)."""
    with open(path, "r") as f:
        data = json.load(f)
    if data.get("groomSpec") != SPEC_VERSION:
        raise ValueError("%s: not a groom spec v%d preset (\"groomSpec\": %d missing)" % (path, SPEC_VERSION, SPEC_VERSION))
    params = data.get("params", data)
    for key, value in params.items():
        if not cmds.attributeQuery(key, node=node, exists=True) and key != "colorMode":
            continue
        if key == "colorMode":
            mode = value if isinstance(value, int) else (1 if str(value).lower() == "melanin" else 0)
            cmds.setAttr(node + ".colorMode", mode)
        elif key in COLORS:
            cmds.setAttr(node + "." + key, float(value[0]), float(value[1]), float(value[2]), type="double3")
        elif key in BOOLS:
            cmds.setAttr(node + "." + key, bool(value))
        elif key in INTS:
            cmds.setAttr(node + "." + key, int(value))
        elif key in FLOATS:
            cmds.setAttr(node + "." + key, float(value))
    folder = os.path.dirname(os.path.abspath(path))
    maps = data.get("maps", {})
    for key, attr in MAPS.items():
        if key in maps:
            value = maps[key] or ""
            if value and not os.path.isabs(value):
                value = os.path.normpath(os.path.join(folder, value)).replace("\\", "/")
            cmds.setAttr(node + "." + attr, value, type="string")
    if "uvSet" in maps:
        cmds.setAttr(node + ".uvSet", maps["uvSet"] or "", type="string")
    cmds.setAttr(node + ".presetFile", path.replace("\\", "/"), type="string")


def save_preset(node, path, name=None):
    """Writes a bvFur's parameters and map paths as a .fur.json. Map paths inside the preset's folder are written
    relative to it."""
    params = {}
    for key in FLOATS:
        params[key] = round(cmds.getAttr(node + "." + key), 6)
    for key in INTS:
        params[key] = int(cmds.getAttr(node + "." + key))
    for key in BOOLS:
        params[key] = bool(cmds.getAttr(node + "." + key))
    for key in COLORS:
        params[key] = [round(v, 6) for v in cmds.getAttr(node + "." + key)[0]]
    params["colorMode"] = "melanin" if cmds.getAttr(node + ".colorMode") == 1 else "color"
    params["maxHairCount"] = int(cmds.getAttr(node + ".maxHairCount"))
    folder = os.path.dirname(os.path.abspath(path))
    maps = {}
    for key, attr in MAPS.items():
        value = cmds.getAttr(node + "." + attr) or ""
        if value:
            try:
                rel = os.path.relpath(value, folder)
                if not rel.startswith(".."):
                    value = rel
            except ValueError:  # another drive
                pass
        maps[key] = value.replace("\\", "/")
    maps["uvSet"] = cmds.getAttr(node + ".uvSet") or ""
    data = {"groomSpec": SPEC_VERSION, "name": name or os.path.basename(path).split(".")[0], "maps": maps, "params": params}
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return path


def load_preset_dialog(node=None):
    node = node or _selected_fur()
    if not node:
        return
    files = cmds.fileDialog2(fileMode=1, caption="Load fur preset", fileFilter="Fur presets (*.fur.json);;JSON (*.json)")
    if files:
        load_preset(node, files[0])


def save_preset_dialog(node=None):
    node = node or _selected_fur()
    if not node:
        return
    files = cmds.fileDialog2(fileMode=0, caption="Save fur preset", fileFilter="Fur presets (*.fur.json)")
    if files:
        path = files[0]
        if not path.lower().endswith(".fur.json"):
            path = os.path.splitext(path)[0] + ".fur.json"
        save_preset(node, path)


def _selected_fur():
    sel = cmds.ls(selection=True, long=True) or []
    for n in sel:
        if cmds.nodeType(n) == "bvFur":
            return n
        for s in cmds.listRelatives(n, shapes=True, fullPath=True, type="bvFur") or []:
            return s
    cmds.warning("BrianVision Fur: select a fur node (or the mesh it grows on).")
    return None
