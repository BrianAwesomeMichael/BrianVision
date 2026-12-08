"""Render settings that differ per render layer (Maya Render Setup).

BrianVision's settings live on one node (bvRenderGlobals). A layer that needs its own Post FX look, its own
saved AOVs or its own denoiser gets ordinary Render Setup overrides of those attributes, kept together in one
collection of that layer called "bvLayerSettings" (visible and editable in the Render Setup editor like any
other override). Layers without it use the shared values. Batch and farm renders switch layers the normal way,
so they pick the overrides up with no further help.

    current_layer()            the visible render layer, or None on the master layer
    is_claimed()               does the visible layer have its own settings
    set_value(node, attr, v, layer_only)
                               sets a value: as an override on the visible layer (layer_only, or the attribute
                               already has one there), else on the node for every layer
    release()                  removes the visible layer's own settings (it follows the shared values again)

Other hosts (Cinema 4D takes) will need their own version of this file; nothing else knows about Render Setup.
"""

import maya.cmds as cmds

COLLECTION = "bvLayerSettings"


def _render_setup():
    try:
        import maya.app.renderSetup.model.renderSetup as render_setup
        return render_setup.instance()
    except Exception:  # noqa: BLE001  (Render Setup not available: legacy render layers, or no UI modules)
        return None


def current_layer():
    """The visible Render Setup layer, or None on the master layer (or without Render Setup)."""
    rs = _render_setup()
    if rs is None:
        return None
    try:
        layer = rs.getVisibleRenderLayer()
        if layer is None or layer is rs.getDefaultRenderLayer() or layer.name() == "defaultRenderLayer":
            return None
        return layer
    except Exception:  # noqa: BLE001
        return None


def layer_name():
    layer = current_layer()
    return layer.name() if layer else ""


def _collection(layer, create=False, node=None):
    for c in layer.getCollections():
        if c.name() == COLLECTION or c.name().startswith(COLLECTION):
            return c
    if not create:
        return None
    c = layer.createCollection(COLLECTION)
    selector = c.getSelector()
    try:
        import maya.app.renderSetup.model.selector as selector_model
        selector.setFilterType(selector_model.Filters.kAll)
    except Exception:  # noqa: BLE001
        pass
    selector.staticSelection.set([node])
    return c


def _override(collection, attr):
    for o in collection.getOverrides():
        try:
            if o.attributeName() == attr:
                return o
        except Exception:  # noqa: BLE001
            pass
    return None


def is_claimed():
    """True if the visible layer has its own BrianVision settings."""
    layer = current_layer()
    if layer is None:
        return False
    c = _collection(layer)
    return bool(c and c.getOverrides())


def overridden(attr):
    """True if `attr` has its own value on the visible layer."""
    layer = current_layer()
    if layer is None:
        return False
    c = _collection(layer)
    return bool(c and _override(c, attr))


def _plain_set(node, attr, value):
    if isinstance(value, str):
        cmds.setAttr(node + "." + attr, value, type="string")
    else:
        cmds.setAttr(node + "." + attr, value)


def set_value(node, attr, value, layer_only=False):
    """Sets node.attr. layer_only: as an override on the visible layer (made if needed). An attribute that
    already has an override on the visible layer is always set there. Returns "layer" or "shared"."""
    layer = current_layer()
    if layer is not None:
        c = _collection(layer, create=layer_only, node=node)
        if c is not None:
            o = _override(c, attr)
            if o is None and layer_only:
                o = c.createAbsoluteOverride(node, attr)
            if o is not None:
                o.setAttrValue(value)
                return "layer"
    _plain_set(node, attr, value)
    return "shared"


def release():
    """Removes the visible layer's own settings; it shows the shared values again."""
    layer = current_layer()
    if layer is None:
        return
    c = _collection(layer)
    if c is None:
        return
    import maya.app.renderSetup.model.collection as collection_model
    layer.detachCollection(c)
    collection_model.delete(c)
