"""Writes Node Editor layouts (maya/scripts/NETemplates/NE<node>Template.xml) for every BrianVision node.

Run with mayapy (it loads the plugin to read the nodes' attributes):
    mayapy tools/make_node_editor_templates.py

The Node Editor's Custom view (key 4 on a node) shows what such a file lists: here the outputs, then the
inputs one usually plugs a texture into (colours, alpha / opacity, weights, roughness, bump, shader slots),
top to bottom in the order of the node's Attribute Editor (base, reflection, refraction ...). For a twin of a
Redshift node, everything Redshift's own layout lists is kept too. The module adds the folder to
MAYA_CUSTOM_TEMPLATE_PATH.
"""
import os
import re
import sys
import glob
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "maya", "scripts", "NETemplates")
AE = os.path.join(ROOT, "maya", "scripts")
REDSHIFT_NE = [r"C:\ProgramData\redshift\Plugins\Maya\Common\scripts\NETemplates"] + glob.glob(
    r"C:\ProgramData\FarmerJoe\maya\modules\Redshift-*\r*\Plugins\Maya\Common\scripts\NETemplates")

# Words that make an input worth showing (matched against the attribute name, lower case).
WANTED = ("weight", "rough", "gloss", "opacity", "alpha", "metal", "mask", "cutout", "transparen",
          "bump", "normal_map", "input", "shader", "material", "amount", "blend")
# Never shown even if a word above matches.
UNWANTED = ("samples", "_ior", "depth", "mode", "enable", "override", "uvset", "uv_set", "falloff_curve")

import maya.standalone
maya.standalone.initialize()
from maya import cmds

cmds.loadPlugin("BrianVision", quiet=True)


def redshift_list(bv_type):
    """The attribute names Redshift's own Node Editor layout shows for this node's Redshift twin."""
    rs = "Redshift" + bv_type[2:]
    for folder in REDSHIFT_NE:
        p = os.path.join(folder, "NE%sTemplate.xml" % rs)
        if os.path.exists(p):
            root = ET.parse(p).getroot()
            return [e.get("name") for e in root.iter("property")]
    return []


def ae_order(bv_type, names):
    """Attribute names in the order the node's Attribute Editor template first mentions them."""
    p = os.path.join(AE, "AE%sTemplate.mel" % bv_type)
    order = []
    if os.path.exists(p):
        text = open(p, encoding="utf-8", errors="replace").read()
        for s in re.findall(r'"([^"]*)"', text):
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", s):
                if tok in names and tok not in order:
                    order.append(tok)
    return order


def xml_type(node, a):
    t = cmds.getAttr("%s.%s" % (node, a), type=True) if not cmds.attributeQuery(a, node=node, message=True) else "message"
    return {"float3": "maya.float3", "double3": "maya.float3", "message": "maya.message", "float": "maya.float",
            "double": "maya.float", "long": "maya.long", "short": "maya.short", "enum": "maya.enum",
            "bool": "maya.bool", "float2": "maya.float2", "double2": "maya.float2"}.get(t, "maya.float")


def label(node, a):
    try:
        return cmds.attributeQuery(a, node=node, niceName=True)
    except Exception:
        return a


def wanted_input(node, a):
    low = a.lower()
    if any(w in low for w in UNWANTED):
        return False
    if cmds.attributeQuery(a, node=node, message=True):
        return any(w in low for w in ("shader", "material", "input"))
    try:
        t = cmds.getAttr("%s.%s" % (node, a), type=True)
    except Exception:
        return False
    if cmds.attributeQuery(a, node=node, usedAsColor=True) and t in ("float3", "double3"):
        return True
    if t in ("float", "double"):
        return any(w in low for w in WANTED)
    if t in ("float3", "double3"):  # bump / normal inputs (vectors)
        return "bump" in low or "normal" in low or "input" in low
    if t == "matrix":  # a placement box plugs in here (UV Projection / Tri-Planar)
        return low == "placementmatrix"
    return False


def main():
    os.makedirs(OUT, exist_ok=True)
    types = sorted(set(cmds.pluginInfo("BrianVision", query=True, dependNode=True) or []))
    base_dep = set(cmds.listAttr(cmds.createNode("network")) or [])
    shape_base = set(cmds.listAttr(cmds.createNode("locator")) or [])
    written = 0
    for t in types:
        cls = " ".join(cmds.getClassification(t) or [])
        if not ("rendernode" in cls or "light" in cls or "shader" in cls or "texture" in cls or "utility" in cls):
            continue
        try:
            node = cmds.createNode(t)
        except Exception as e:
            print("skip %s: %s" % (t, e))
            continue
        if cmds.objectType(node, isAType="shape"):
            base = shape_base
        else:
            base = base_dep
        attrs = [a for a in (cmds.listAttr(node) or []) if "." not in a and a not in base]
        attrs = [a for a in attrs if not cmds.attributeQuery(a, node=node, listParent=True)]
        attrs = [a for a in attrs if not cmds.attributeQuery(a, node=node, hidden=True)]
        outputs = [a for a in attrs if not cmds.attributeQuery(a, node=node, writable=True)
                   and cmds.attributeQuery(a, node=node, readable=True)]
        inputs = [a for a in attrs if cmds.attributeQuery(a, node=node, writable=True)]
        rs = [a for a in redshift_list(t) if a in inputs]
        chosen = set(a for a in inputs if wanted_input(node, a)) | set(rs)
        order = ae_order(t, set(inputs))
        ordered = [a for a in order if a in chosen] + [a for a in inputs if a in chosen and a not in order]
        # outColor first, then the other outputs as the node lists them
        outputs.sort(key=lambda a: 0 if a == "outColor" else 1)
        props = outputs + ordered
        if not props:  # nothing to plug (e.g. a set): leave the Node Editor's own view
            cmds.delete(cmds.listRelatives(node, parent=True) or node)
            continue
        name = "NE%s" % t
        lines = ["<?xml version='1.0' encoding='UTF-8'?>",
                 "<!-- Generated by tools/make_node_editor_templates.py: what the Node Editor's Custom view (key 4) shows. -->",
                 "<templates>", "\t<using package='maya'/>", "\t<template name='%s'>" % name]
        for a in props:
            lines += ["\t\t<attribute name='%s' type='%s'>" % (a, xml_type(node, a)),
                      "\t\t\t<label>%s</label>" % label(node, a).replace("&", "&amp;").replace("<", "&lt;"),
                      "\t\t</attribute>"]
        lines += ["\t</template>", "\t<view name='NEDefault' template='%s'>" % name]
        lines += ["\t\t<property name='%s'/>" % a for a in props]
        lines += ["\t</view>", "</templates>", ""]
        with open(os.path.join(OUT, "%sTemplate.xml" % name), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines))
        written += 1
        print("%-26s %2d outputs, %2d inputs: %s" % (t, len(outputs), len(ordered), " ".join(ordered)))
        cmds.delete(cmds.listRelatives(node, parent=True) or node)
    print("wrote %d layouts to %s" % (written, OUT))


main()
sys.stdout.flush()
os._exit(0)
