"""Attribute Editor helpers for BrianVision nodes."""

import maya.cmds as cmds
import maya.mel as mel


def connected_node(plug):
    """The node plugged into `plug`, or None."""
    src = cmds.listConnections(plug, source=True, destination=False, plugs=False) or []
    return src[0] if src else None


def create_bump(plug, kind):
    """Plugs a new bump2d + file texture into a bump input and shows the file node.

    kind: "height" (greyscale height map) or "normal" (tangent-space normal map).
    """
    node = plug.split(".")[0]
    old = connected_node(plug)
    if old:
        answer = cmds.confirmDialog(title="BrianVision", message="Replace '{}'?".format(old),
                                    button=["Replace", "Cancel"], defaultButton="Replace",
                                    cancelButton="Cancel", dismissString="Cancel")
        if answer != "Replace":
            return
    cmds.undoInfo(openChunk=True, chunkName="bvCreateBump")
    try:
        bump = cmds.shadingNode("bump2d", asUtility=True, name=node + ("_normal" if kind == "normal" else "_bump"))
        # Maya's own "create file texture" (makes the place2dTexture and wires it up).
        tex = mel.eval('createRenderNodeCB -as2DTexture "" file ""')
        cmds.setAttr(tex + ".colorSpace", "Raw", type="string")
        cmds.setAttr(tex + ".ignoreColorSpaceFileRules", 1)
        if kind == "normal":
            cmds.setAttr(bump + ".bumpInterp", 1)  # tangent-space normals
        else:
            cmds.setAttr(tex + ".alphaIsLuminance", 1)
        cmds.connectAttr(tex + ".outAlpha", bump + ".bumpValue", force=True)
        cmds.connectAttr(bump + ".outNormal", plug, force=True)
    finally:
        cmds.undoInfo(closeChunk=True)
    # Show the file node so the image can be picked straight away.
    cmds.select(tex, replace=True)
    mel.eval("showEditor {}".format(tex))


def go_to(plug):
    node = connected_node(plug)
    if node:
        cmds.select(node, replace=True)
        mel.eval("showEditor {}".format(node))


def disconnect(plug):
    src = cmds.listConnections(plug, source=True, destination=False, plugs=True) or []
    for s in src:
        cmds.disconnectAttr(s, plug)
