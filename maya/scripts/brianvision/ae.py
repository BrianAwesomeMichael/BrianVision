"""Attribute Editor helpers for BrianVision nodes."""

import maya.cmds as cmds
import maya.mel as mel


def connected_node(plug):
    """The node plugged into `plug`, or None."""
    src = cmds.listConnections(plug, source=True, destination=False, plugs=False) or []
    return src[0] if src else None


def create_bump_map(plug):
    """Plugs a new bvBumpMap into a bump input and shows it (the map itself goes into the node's Input)."""
    if connected_node(plug):
        return go_to(plug)
    node = plug.split(".")[0]
    cmds.undoInfo(openChunk=True, chunkName="bvCreateBumpMap")
    try:
        bump = cmds.shadingNode("bvBumpMap", asUtility=True, name=node + "_bump")
        cmds.connectAttr(bump + ".out", plug, force=True)
    finally:
        cmds.undoInfo(closeChunk=True)
    cmds.select(bump, replace=True)
    mel.eval("showEditor {}".format(bump))
    return bump


def go_to(plug):
    node = connected_node(plug)
    if node:
        cmds.select(node, replace=True)
        mel.eval("showEditor {}".format(node))


def disconnect(plug):
    src = cmds.listConnections(plug, source=True, destination=False, plugs=True) or []
    for s in src:
        cmds.disconnectAttr(s, plug)


# --- message slots (Particle / Curve Material, Instance Objects) -------------------------------------

def _material_of(node):
    """The material a selected thing stands for: a material itself, a shading group's surface shader, or the
    surface shader of an object's shading group. None when there isn't one."""
    if cmds.nodeType(node) == "shadingEngine":
        src = cmds.listConnections(node + ".surfaceShader", source=True, destination=False) or []
        return src[0] if src else None
    if cmds.objectType(node, isAType="dagNode"):
        shapes = [node] if cmds.objectType(node, isAType="shape") else (
            cmds.listRelatives(node, shapes=True, noIntermediate=True, fullPath=True) or [])
        for shape in shapes:
            for sg in cmds.listConnections(shape, type="shadingEngine") or []:
                found = _material_of(sg)
                if found:
                    return found
        return None
    classes = cmds.getClassification(cmds.nodeType(node)) or []
    if any("shader/surface" in c or "shader/volume" in c for c in classes):
        return node
    return None


def shading_group_of(node):
    """The shading group a node stands for: itself, an object's (first) shading group, or a material's (made when
    the material has none). None when it is neither."""
    if not node or not cmds.objExists(node):
        return None
    if cmds.nodeType(node) == "shadingEngine":
        return node
    if cmds.objectType(node, isAType="dagNode"):
        shapes = [node] if cmds.objectType(node, isAType="shape") else (
            cmds.listRelatives(node, shapes=True, noIntermediate=True, fullPath=True) or [])
        for shape in shapes:
            sgs = cmds.listConnections(shape, type="shadingEngine") or []
            if sgs:
                return sgs[0]
        return None
    if not _material_of(node):
        return None
    for out in ("outColor", "outValue", "message"):
        if cmds.attributeQuery(out, node=node, exists=True):
            sgs = cmds.listConnections(node + "." + out, source=False, destination=True, type="shadingEngine") or []
            if sgs:
                return sgs[0]
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=node + "SG")
    cmds.connectAttr(node + ".outColor", sg + ".surfaceShader", force=True)
    return sg


def connect_shading_group(plug, nodes):
    """Plugs the shading group of the first usable node into a material slot (Particle / Curve Material)."""
    for node in nodes:
        sg = shading_group_of(node)
        if sg:
            cmds.connectAttr(sg + ".message", plug, force=True)
            return sg
    cmds.warning("BrianVision: drop or select a material, a shading group or an object that has one.")
    return None


def material_from_selection(plug):
    """Use Selected: the selected material's shading group (or the selected shading group / object's)."""
    return connect_shading_group(plug, cmds.ls(selection=True) or [])


def instance_objects(plug):
    """The objects plugged into a multi message slot, in index order (objectIndex 0, 1, ...)."""
    out = []
    for i in cmds.getAttr(plug, multiIndices=True) or []:
        src = cmds.listConnections("{}[{}]".format(plug, i), source=True, destination=False) or []
        if src:
            out.append(src[0])
    return out


def set_instance_objects(plug, append=False):
    """Plugs the selected objects into Instance Objects in selection order (objectIndex 0 = the first)."""
    picked = cmds.ls(selection=True, transforms=True) or []
    if not picked:
        cmds.warning("BrianVision: select the objects (or groups) to copy onto the points first.")
        return
    cmds.undoInfo(openChunk=True, chunkName="bvInstanceObjects")
    try:
        have = instance_objects(plug) if append else []
        if not append:
            clear_multi(plug)
        for node in picked:
            if node in have:
                continue
            index = len(have)
            cmds.connectAttr(node + ".message", "{}[{}]".format(plug, index), force=True)
            have.append(node)
    finally:
        cmds.undoInfo(closeChunk=True)


def clear_multi(plug):
    for i in cmds.getAttr(plug, multiIndices=True) or []:
        element = "{}[{}]".format(plug, i)
        for s in cmds.listConnections(element, source=True, destination=False, plugs=True) or []:
            cmds.disconnectAttr(s, element)
        cmds.removeMultiInstance(element, b=True)
