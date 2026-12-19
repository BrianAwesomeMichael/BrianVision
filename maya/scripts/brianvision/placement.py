"""bvPlacement: a 3D placement box for projections (see maya/src/PlacementNode.h).

create(node)        a placement box (transform + bvPlacement shape), plugged into node's placementMatrix if given
connect(shape, node)    bvPlacement.placementMatrix -> node.placementMatrix (ours, Maya's projection / 3D textures,
                        Arnold's aiUvProjection: they all take a world -> -1..1 box matrix there)
fit(placement, objects) box around the objects (world bounding box)
fit_to_users(node)      box around the objects whose materials use the node
placement_of(node)      the bvPlacement shape plugged into node, or None
auto(node)              after the Hypershade made a node: UV Projection / Tri-Planar get a placement of their own
"""

import maya.cmds as cmds

# Nodes that get a placement box automatically when made in the Hypershade.
AUTO_TYPES = ("bvUVProjection", "bvTriPlanar")


def _shape(placement):
    if not placement or not cmds.objExists(placement):
        return None
    if cmds.nodeType(placement) == "bvPlacement":
        return placement
    shapes = cmds.listRelatives(placement, shapes=True, type="bvPlacement", fullPath=True) or []
    return shapes[0] if shapes else None


def _transform(shape):
    return (cmds.listRelatives(shape, parent=True, fullPath=True) or [shape])[0]


def create(node=None, objects=None, name="bvPlacement1"):
    xform = cmds.createNode("transform", name=name, skipSelect=True)
    shape = cmds.createNode("bvPlacement", parent=xform, name=xform.split("|")[-1] + "Shape", skipSelect=True)
    cmds.connectAttr(xform + ".worldMatrix[0]", shape + ".parentWorldMatrix", force=True)
    if objects:
        fit(shape, objects)
    elif node:
        fit_to_users(node, shape)
    if node:
        connect(shape, node)
    return xform


def connect(placement, node):
    shape = _shape(placement)
    if not shape or not cmds.attributeQuery("placementMatrix", node=node, exists=True):
        return False
    cmds.connectAttr(shape + ".placementMatrix", node + ".placementMatrix", force=True)
    return True


def placement_of(node):
    if not cmds.attributeQuery("placementMatrix", node=node, exists=True):
        return None
    src = cmds.listConnections(node + ".placementMatrix", source=True, destination=False, shapes=True) or []
    for s in src:
        if cmds.nodeType(s) == "bvPlacement":
            return s
    return src[0] if src else None


def disconnect(node):
    plug = node + ".placementMatrix"
    for src in cmds.listConnections(plug, source=True, destination=False, plugs=True) or []:
        cmds.disconnectAttr(src, plug)


def fit(placement, objects):
    """The box around the objects' world bounding box (no rotation, pivot in the middle)."""
    shape = _shape(placement)
    objects = [o for o in (objects or []) if cmds.objExists(o)]
    if not shape or not objects:
        return False
    box = cmds.exactWorldBoundingBox(objects)
    xform = _transform(shape)
    centre = [(box[i] + box[i + 3]) * 0.5 for i in range(3)]
    half = [max((box[i + 3] - box[i]) * 0.5, 0.01) for i in range(3)]
    cmds.xform(xform, worldSpace=True, translation=centre, rotation=(0, 0, 0), scale=(1, 1, 1))
    for attr in ("extentNeg", "extentPos"):
        cmds.setAttr(shape + "." + attr, half[0], half[1], half[2], type="double3")
    return True


def users(node):
    """Objects whose shading groups use the node (directly or further down the network)."""
    sgs = [n for n in (cmds.listHistory(node, future=True, pruneDagObjects=True) or [])
           if cmds.nodeType(n) == "shadingEngine"]
    out = []
    for sg in sgs:
        for m in cmds.sets(sg, query=True) or []:
            obj = m.split(".")[0]
            if obj not in out:
                out.append(obj)
    return out


def fit_to_users(node, placement=None):
    placement = placement or placement_of(node)
    objs = users(node)
    if not placement or not objs:
        return False
    return fit(placement, objs)


def auto(node):
    """Hypershade post-create step: a UV Projection / Tri-Planar gets its own placement box."""
    if not node or not cmds.objExists(node) or cmds.nodeType(node) not in AUTO_TYPES:
        return None
    if placement_of(node):
        return None
    return create(node)


def select(node):
    p = placement_of(node)
    if p:
        cmds.select(_transform(p) if cmds.nodeType(p) == "bvPlacement" else p, replace=True)
