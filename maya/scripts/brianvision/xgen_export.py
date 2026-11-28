"""Files XGen's render API needs to grow classic XGen descriptions (used by BrianVision's XGen reader).

Classic XGen (palettes / descriptions, not Interactive Groom) is grown at render time from two files, as XGen's
own batch render does: the palette written out as a .xgen file and the geometry the hair grows on (its
"patches") as an Alembic file. Both go to a temporary folder for the current frame.
"""
import os

import maya.cmds as cmds
import maya.mel as mel


def _xg():
    import xgenm
    return xgenm


def patches(description):
    """The patch names of a description, ';' between them."""
    return ";".join(str(p) for p in _xg().descriptionPatches(description))


def export(palette, folder, frame):
    """Write <folder>/<palette>.xgen and .abc; returns 'xgen;abc', or 'error: ...'."""
    xg = _xg()
    if not os.path.isdir(folder):
        os.makedirs(folder)
    safe = palette.replace(":", "__ns__").replace("|", "_")
    xgen_file = os.path.join(folder, safe + ".xgen").replace("\\", "/")
    abc_file = os.path.join(folder, safe + ".abc").replace("\\", "/")
    for f in (xgen_file, abc_file):
        if os.path.exists(f):
            os.remove(f)
    xg.exportPalette(palette, xgen_file)
    if not os.path.exists(xgen_file):
        return "error: couldn't write the palette '%s' to %s" % (palette, xgen_file)
    roots = set()
    for d in xg.descriptions(palette):
        for p in xg.descriptionPatches(d):
            geom = mel.eval('xgmPatchInfo -p "%s" -g' % p)
            full = cmds.ls(geom, long=True) if geom else []
            if full:
                roots.add(full[0])
    if not roots:
        return "error: the palette '%s' has no geometry to grow on" % palette
    if not cmds.pluginInfo("AbcExport", query=True, loaded=True):
        cmds.loadPlugin("AbcExport", quiet=True)
    job = "-frameRange %r %r -uvWrite -attrPrefix xgen -worldSpace %s -stripNamespaces -file '%s'" % (
        float(frame), float(frame), " ".join("-root " + r for r in sorted(roots)), abc_file)
    cmds.AbcExport(j=job)
    if not os.path.exists(abc_file):
        return "error: couldn't write the patch geometry to %s" % abc_file
    return xgen_file + ";" + abc_file
