"""Puts BrianVision's nodes into the Hypershade, the way Arnold and Redshift do.

- Create panel (left of the Hypershade): a "BrianVision" section with Materials, Lights,
  Textures and Utilities, with icons. Our nodes are kept out of Maya's own sections.
- Hypershade Create menu: BrianVision Materials / Lights submenus.
- "Assign New Material" (right-click on an object) lists BrianVision materials too.

Nodes join a section through their classification string, e.g. a material is classified
"rendernode/brianvision/shader/surface". New node types show up here with no changes.
Uses Maya's documented UI hooks (the `callbacks` command), registered when the plugin loads.
"""

import maya.cmds as cmds
import maya.mel as mel

OWNER = "brianvision"
CLASSIFICATION = "rendernode/brianvision"
TREE_ROOT = "BrianVision"

# (path in the Create panel, classification, createRenderNodeCB "as" flag, its extra flag)
SECTIONS = [
    (TREE_ROOT + "/Materials", CLASSIFICATION + "/shader/surface", "-asShader", "surfaceShader"),
    (TREE_ROOT + "/Volumes", CLASSIFICATION + "/shader/volume", "-asShader", "volumeShader"),
    (TREE_ROOT + "/Lights", CLASSIFICATION + "/light", "-asLight", ""),
    # Created like utilities: "-as2DTexture" would also make a place2dTexture, and our texture
    # nodes have no uv inputs to connect it to (they place themselves: object space, tri-planar).
    (TREE_ROOT + "/Textures", CLASSIFICATION + "/texture", "-asUtility", ""),
    (TREE_ROOT + "/Utilities", CLASSIFICATION + "/utility", "-asUtility", ""),
]

# Hypershade Create menu: (submenu label, classification, hyperShadePanelCreate "as" argument)
MENUS = [
    ("BrianVision Materials", CLASSIFICATION + "/shader/surface", "shader"),
    ("BrianVision Volumes", CLASSIFICATION + "/shader/volume", "shader"),
    ("BrianVision Lights", CLASSIFICATION + "/light", "light"),
    ("BrianVision Textures", CLASSIFICATION + "/texture", "texture"),
    ("BrianVision Utilities", CLASSIFICATION + "/utility", "utility"),
]


def _mel_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


# --- callbacks ------------------------------------------------------------------------------

def _classification():
    # Tells Maya which node types are ours, so its own sections leave them out.
    return CLASSIFICATION


def _owns_classification(classification):
    return classification.startswith(CLASSIFICATION)


def _build_tree(tree_lister, post_command, filter_string):
    # Maya hands the post-create command encoded; addToRenderNodeTreeLister encodes it again.
    post_command = post_command.replace('\\"', '"').replace("\\\\", "\\")
    filters = filter_string.split()
    # UV Projection / Tri-Planar made here get a placement box of their own (brianvision.placement.auto; other node
    # types are left alone by it).
    auto = 'python("import brianvision.placement as _bvp; _bvp.auto(\'%node\')")'
    for path, classification, as_flag, flag in SECTIONS:
        if filters and not any(classification.startswith(f) or f.startswith(classification) for f in filters):
            continue
        if not cmds.listNodeTypes(classification):
            continue
        command = post_command
        if as_flag == "-asUtility":
            command = (post_command.rstrip().rstrip(";") + "; " if post_command.strip() else "") + auto
        mel.eval("addToRenderNodeTreeLister({}, {}, {}, {}, {}, {})".format(
            _mel_str(tree_lister), _mel_str(command), _mel_str(path), _mel_str(classification),
            _mel_str(as_flag), _mel_str(flag)))


def _filtered_classifications(classification):
    # "Assign New Material" only lists materials that suit the object; include ours.
    return CLASSIFICATION + "/shader/surface"


def _can_be_material(node_type, owner):
    # Favourite materials in the marking menu: ours are listed under "BrianVision/...".
    return 1 if owner == TREE_ROOT else 0


def _build_create_menu():
    for label, classification, as_arg in MENUS:
        if not cmds.listNodeTypes(classification):
            continue
        cmds.menuItem(label=label, subMenu=True, tearOff=True)
        mel.eval('buildCreateSubMenu({}, "hyperShadePanelCreate \\"{}\\"")'.format(_mel_str(classification), as_arg))
        cmds.setParent("..", menu=True)
    cmds.menuItem(divider=True)


HOOKS = [
    ("renderNodeClassification", _classification),
    ("hyperShadePanelBuildCreateSubMenu", _classification),
    ("createRenderNodePluginChange", _owns_classification),
    ("buildRenderNodeTreeListerContent", _build_tree),
    ("provideClassificationStringsForFilteredTreeLister", _filtered_classifications),
    ("nodeCanBeUsedAsMaterial", _can_be_material),
    ("hyperShadePanelBuildCreateMenu", _build_create_menu),
]


# The functions actually registered, kept where a reload of this module can still find them:
# removeCallback needs the very same function object. NEVER use "callbacks -clearAllCallbacks":
# it ignores -owner and wipes every plug-in's hooks (Redshift's nodes then fell into Maya's
# own Hypershade sections; checked in mayapy 2026-12-01).
import sys as _sys
_REGISTERED = _sys.modules.setdefault("_brianvision_hypershade_registered", type(_sys)("_bv"))
if not hasattr(_REGISTERED, "items"):
    _REGISTERED.items = []


def register():
    if cmds.about(batch=True):
        return
    unregister()
    for hook, fn in HOOKS:
        cmds.callbacks(addCallback=fn, hook=hook, owner=OWNER)
        _REGISTERED.items.append((hook, fn))
    _refresh_open_hypershades()


def unregister():
    if cmds.about(batch=True):
        return
    for hook, fn in _REGISTERED.items:
        try:
            cmds.callbacks(removeCallback=fn, hook=hook, owner=OWNER)
        except RuntimeError:
            pass
    _REGISTERED.items = []
    _refresh_open_hypershades()


def _refresh_open_hypershades():
    # A Hypershade that's already open built its Create panel before we were loaded.
    try:
        for lister in cmds.lsUI(type="nodeTreeLister") or []:
            mel.eval('refreshRenderNodeTreeLister({}, "", "")'.format(_mel_str(lister)))
    except RuntimeError:
        pass
