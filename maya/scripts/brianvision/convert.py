"""Redshift -> BrianVision scene converter (BrianVision > Convert Scene from Redshift).

BrianVision already renders Redshift's nodes as they are (it reads them by name), but only while
Redshift is loaded: a render PC without Redshift sees them as unknown nodes. This makes a scene
native, and nothing is lost on the way:

* Render settings: every redshiftOptions setting that bvRenderGlobals shares (most of them: ours use
  Redshift's names) is copied, and Redshift's AOV nodes tick the matching BrianVision AOVs.
* Materials and shader nodes with a BrianVision twin (Standard Material, the RS texture/utility nodes,
  Material Blender, Displacement...) become that twin: same settings, same connections. Redshift's
  classic Material becomes a Standard Material with the same look (mapping as the renderer's own:
  Fresnel modes, coat tint, SSS, Beckmann highlights); so do its SubSurfaceScatter and Skin shaders.
* Lights: Physical and Dome lights become bvPhysicalLight / bvDomeLight under the same transform.

The Redshift originals are kept, disconnected (lights: hidden), in the set "bvConvertedFromRedshift";
revert() puts everything back. Nodes with no BrianVision twin (e.g. RS Bump Map, Maxon Noise) stay
connected: BrianVision reads them while Redshift is loaded, and the report lists them.

    import brianvision.convert as c; c.convert()      # whole scene
    c.convert(settings=True, materials=False, lights=False)
    c.revert()
"""
import maya.cmds as cmds

SET = "bvConvertedFromRedshift"

# Redshift node type -> BrianVision node type with the same attribute names.
TWINS = {
    "RedshiftStandardMaterial": "bvStandardMaterial",
    "RedshiftAmbientOcclusion": "bvAmbientOcclusion",
    "RedshiftFresnel": "bvFresnel",
    "RedshiftColorCorrection": "bvColorCorrection",
    "RedshiftColorLayer": "bvColorLayer",
    "RedshiftUserDataColor": "bvUserDataColor",
    "RedshiftUserDataScalar": "bvUserDataScalar",
    "RedshiftJitter": "bvJitter",
    "RedshiftCurvature": "bvCurvature",
    "RedshiftTriPlanar": "bvTriPlanar",
    "RedshiftNormalMap": "bvNormalMap",
    "RedshiftBumpBlender": "bvBumpBlender",
    "RedshiftBumpMap": "bvBumpMap",
    "RedshiftCameraMap": "bvCameraMap",
    "RedshiftRaySwitch": "bvRaySwitch",
    "RedshiftIORToMetalTints": "bvIORToMetalTints",
    "RedshiftMatCap": "bvMatCap",
    "RedshiftState": "bvState",
    "RedshiftIncandescent": "bvIncandescent",
    "RedshiftSprite": "bvSprite",
    "RedshiftMaterialBlender": "bvMaterialBlender",
    "RedshiftDisplacement": "bvDisplacement",
    "RedshiftRoundCorners": "bvRoundCorners",
    "RedshiftPrincipledHair": "bvHairMaterial",
    # (2026-12-02: exact twins; Skin and SubSurfaceScatter used to become an approximating Standard Material)
    "RedshiftSkin": "bvSkin",
    "RedshiftSubSurfaceScatter": "bvSubSurfaceScatter",
    "RedshiftCarPaint": "bvCarPaint",
    "RedshiftArchitectural": "bvArchitectural",
    "RedshiftToonMaterial": "bvToonMaterial",
    "RedshiftMatteShadowCatcher": "bvMatteShadowCatcher",
    "RedshiftFlakes": "bvFlakes",
    "RedshiftUVProjection": "bvUVProjection",
    "RedshiftMaxonNoise": "bvNoise",
    "RedshiftShaderSwitch": "bvShaderSwitch",
}
# Store To AOV: Redshift's aov_input_list[i] (.input, .name) -> our aov_input<i> / aov_name<i> (8 slots).
STORE_AOVS = {"RedshiftStoreColorToAOV": "bvStoreColorToAOV", "RedshiftStoreScalarToAOV": "bvStoreScalarToAOV",
              "RedshiftStoreIntegerToAOV": "bvStoreIntegerToAOV"}
LIGHTS = {"RedshiftPhysicalLight": "bvPhysicalLight", "RedshiftDomeLight": "bvDomeLight"}

# Redshift AOV type (lower case) -> BrianVision AOV switch on bvRenderGlobals.
AOVS = {
    "diffuse lighting": "aov_diffuse_lighting", "global illumination": "aov_gi", "specular lighting": "aov_specular_lighting",
    "reflections": "aov_reflections", "refractions": "aov_refractions", "sub surface scatter": "aov_sss",
    "emission": "aov_emission", "background": "aov_background", "diffuse filter": "aov_diffuse_filter",
    "depth": "aov_depth", "normals": "aov_normals", "world position": "aov_world_position", "z": "aov_depth",
    "ambient occlusion": "aov_ao", "volume lighting": "aov_volume", "motion vectors": "aov_motion_vectors", "uv": "aov_uv",
}

SKIP_ATTRS = {"message", "caching", "frozen", "isHistoricallyInteresting", "nodeState", "binMembership"}


def _globals():
    import maya.mel as mel
    return mel.eval("bvGlobalsNode()")


def _set():
    if not cmds.objExists(SET):
        cmds.sets(name=SET, empty=True)
    return SET


def _remember(original, new):
    """Keeps the original in the set and links it to its replacement (for revert)."""
    cmds.sets(original, add=_set())
    if not cmds.attributeQuery("bvReplacedBy", node=original, exists=True):
        cmds.addAttr(original, longName="bvReplacedBy", attributeType="message")
    if not cmds.attributeQuery("bvConvertedFrom", node=new, exists=True):
        cmds.addAttr(new, longName="bvConvertedFrom", attributeType="message")
    cmds.connectAttr(new + ".bvConvertedFrom", original + ".bvReplacedBy", force=True)


def _scalar_attrs(node):
    """Numbers, switches, colour channels and text (file paths) that can be copied one by one."""
    out = []
    for a in cmds.listAttr(node, write=True, scalar=True) or []:
        if "." in a or a in SKIP_ATTRS:
            continue
        out.append(a)
    for a in cmds.listAttr(node, write=True) or []:  # text attributes aren't "scalar"
        if "." in a or a in SKIP_ATTRS or a in out:
            continue
        try:
            if cmds.getAttr(node + "." + a, type=True) == "string":
                out.append(a)
        except Exception:  # noqa: BLE001
            pass
    return out


def _copy_values(src, dst, names=None, rename=None):
    """Copies settings that exist on both nodes (string, numbers, colours by channel)."""
    rename = rename or {}
    done = 0
    for a in names or _scalar_attrs(src):
        b = rename.get(a, a)
        if not cmds.attributeQuery(b, node=dst, exists=True):
            continue
        try:
            if cmds.listConnections(dst + "." + b, source=True, destination=False):
                continue
            v = cmds.getAttr(src + "." + a)
            if isinstance(v, str):
                cmds.setAttr(dst + "." + b, v, type="string")
            elif isinstance(v, (list, tuple)):
                continue  # compound: its children are copied one by one
            else:
                cmds.setAttr(dst + "." + b, v)
            done += 1
        except Exception:  # noqa: BLE001 - locked, wrong type...: leave it
            pass
    return done


def _move_inputs(src, dst, rename=None):
    """Incoming connections of src -> the same-named (or renamed) plugs of dst."""
    rename = rename or {}
    pairs = cmds.listConnections(src, source=True, destination=False, connections=True, plugs=True) or []
    for i in range(0, len(pairs), 2):
        dst_plug, src_plug = pairs[i], pairs[i + 1]
        attr = dst_plug.split(".", 1)[1]
        root = attr.split("[")[0]
        if root in ("bvReplacedBy", "message") or root.startswith("rsAov"):
            continue
        b = rename.get(attr, attr)
        if cmds.attributeQuery(b.split("[")[0].split(".")[0], node=dst, exists=True):
            try:
                cmds.connectAttr(src_plug, dst + "." + b, force=True)
            except Exception:  # noqa: BLE001
                pass


def _move_outputs(src, dst):
    """Outgoing connections (outColor -> shading group, other nodes) now come from dst."""
    pairs = cmds.listConnections(src, source=False, destination=True, connections=True, plugs=True) or []
    for i in range(0, len(pairs), 2):
        src_plug, dst_plug = pairs[i], pairs[i + 1]
        attr = src_plug.split(".", 1)[1]
        if attr.split("[")[0] in ("message", "bvReplacedBy"):
            continue
        if cmds.attributeQuery(attr.split("[")[0].split(".")[0], node=dst, exists=True):
            try:
                cmds.connectAttr(dst + "." + attr, dst_plug, force=True)
            except Exception:  # noqa: BLE001
                pass


# --- classic RedshiftMaterial -> bvStandardMaterial ------------------------------------------------

def _get(n, a, default=None):
    try:
        return cmds.getAttr(n + "." + a)
    except Exception:  # noqa: BLE001
        return default


def _free(plug):
    """Drops what's connected into plug (a later mapping step replaces an earlier one)."""
    for src in cmds.listConnections(plug, source=True, destination=False, plugs=True) or []:
        cmds.disconnectAttr(src, plug)


def _set_color(n, a, c):
    _free(n + "." + a)
    cmds.setAttr(n + "." + a, c[0], c[1], c[2], type="double3")


def _input(n, a):
    s = cmds.listConnections(n + "." + a, source=True, destination=False, plugs=True)
    return s[0] if s else None


def _conductor(n, k, c):
    n2, k2, c2 = n * n, k * k, c * c
    s2 = 1.0 - c2
    t0 = n2 - k2 - s2
    a2b2 = max(t0 * t0 + 4 * n2 * k2, 0.0) ** 0.5
    t1 = a2b2 + c2
    a = max(0.5 * (a2b2 + t0), 0.0) ** 0.5
    t2 = 2 * c * a
    rs = (t1 - t2) / max(t1 + t2, 1e-9)
    t3, t4 = c2 * a2b2 + s2 * s2, t2 * s2
    rp = rs * (t3 - t4) / max(t3 + t4, 1e-9)
    return 0.5 * (rp + rs)


def metal_from_nk(n, k):
    """Complex IOR per channel -> (F0, edge tint) of BrianVision's F82-tint metal (as the renderer)."""
    f0, tint = [], []
    for c in range(3):
        nn, kk = max(n[c], 1e-3), max(k[c], 0.0)
        r = ((nn - 1) ** 2 + kk * kk) / ((nn + 1) ** 2 + kk * kk)
        mu = 1.0 / 7.0
        schlick = r + (1 - r) * (1 - mu) ** 5
        f0.append(r)
        tint.append(min(max(_conductor(nn, kk, mu) / max(schlick, 1e-6), 0.0), 1.0))
    return f0, tint


def gulbrandsen_nk(r, g):
    """Redshift's reflectivity + edge tint (Gulbrandsen 2014) -> n, k."""
    r, g = min(max(r, 0.0), 0.99), min(max(g, 0.0), 1.0)
    sr = r ** 0.5
    n = g * (1 - r) / (1 + r) + (1 - g) * (1 + sr) / (1 - sr)
    k = max((r * (n + 1) ** 2 - (n - 1) ** 2) / (1 - r), 0.0) ** 0.5
    return n, k


def _classic(src):
    """A Standard Material with the classic Material's look (as SceneTranslator reads the classic one)."""
    dst = cmds.shadingNode("bvStandardMaterial", asShader=True, name=src.split(":")[-1] + "_bv")
    col = lambda a, d=(0, 0, 0): (tuple(_get(src, a)[0]) if _get(src, a) else d)  # noqa: E731
    link = lambda a, b: _input(src, a) and cmds.connectAttr(_input(src, a), dst + "." + b, force=True)  # noqa: E731
    _set_color(dst, "base_color", col("diffuse_color"))
    link("diffuse_color", "base_color")
    _free(dst + ".base_color_weight"); cmds.setAttr(dst + ".base_color_weight", _get(src, "diffuse_weight", 1.0))
    for a in ("refl_weight", "refl_roughness", "refl_aniso", "refl_aniso_rotation", "refl_isGlossiness",
              "refr_weight", "refr_roughness", "refr_isGlossiness", "refr_thin_walled", "sheen_weight",
              "sheen_roughness", "sheen_isGlossiness", "coat_weight", "coat_roughness", "coat_ior",
              "coat_isGlossiness", "emission_weight", "ms_amount", "ms_radius_scale"):
        if cmds.attributeQuery(a, node=dst, exists=True) and _get(src, a) is not None:
            cmds.setAttr(dst + "." + a, _get(src, a))
            link(a, a)
    for a in ("refl_color", "refr_color", "sheen_color", "emission_color", "opacity_color"):
        _set_color(dst, a, col(a, (1, 1, 1)))
        link(a, a)
    link("bump_input", "bump_input")
    _free(dst + ".refl_ior"); cmds.setAttr(dst + ".refl_ior", _get(src, "refl_ior", 1.5))
    mode = _get(src, "refl_fresnel_mode", 3)
    if mode == 2:  # metalness
        _free(dst + ".metalness"); cmds.setAttr(dst + ".metalness", _get(src, "refl_metalness", 0.0))
        link("refl_metalness", "metalness")
    elif mode == 1:  # colour + edge tint: a metal
        _free(dst + ".metalness"); cmds.setAttr(dst + ".metalness", 1.0)
        _free(dst + ".base_color_weight"); cmds.setAttr(dst + ".base_color_weight", 1.0)  # diffuse weight doesn't dim Redshift's metals
        _set_color(dst, "base_color", col("refl_reflectivity", (1, 1, 1)))
        link("refl_reflectivity", "base_color")
        r, g = col("refl_reflectivity", (1, 1, 1)), col("refl_edge_tint", (0, 0, 0))
        nk = [gulbrandsen_nk(r[i], g[i]) for i in range(3)]
        _, tint = metal_from_nk([x[0] for x in nk], [x[1] for x in nk])
        _set_color(dst, "refl_color", tint)
    elif mode == 0:  # IOR advanced: n, k per channel
        n = [_get(src, "refl_ior3%d" % i, 1.5) for i in range(3)]
        k = [_get(src, "refl_k3%d" % i, 0.0) for i in range(3)]
        if sum(k) > 0:
            facing, edge = metal_from_nk(n, k)
            _free(dst + ".metalness"); cmds.setAttr(dst + ".metalness", 1.0)
            _free(dst + ".base_color_weight"); cmds.setAttr(dst + ".base_color_weight", 1.0)
            _set_color(dst, "base_color", facing)
            _set_color(dst, "refl_color", edge)
        else:
            _free(dst + ".refl_ior"); cmds.setAttr(dst + ".refl_ior", sum(n) / 3.0)
    if (_get(src, "refr_weight", 0) or 0) > 0:
        if not _get(src, "refr_use_base_IOR", False):
            _free(dst + ".refl_ior"); cmds.setAttr(dst + ".refl_ior", _get(src, "refr_ior", 1.5))
        tr = col("refr_transmittance", (1, 1, 1))
        if min(tr) < 1.0:
            rc = col("refr_color", (1, 1, 1))
            _set_color(dst, "refr_color", [rc[i] * tr[i] for i in range(3)])
            _free(dst + ".ss_depth"); cmds.setAttr(dst + ".ss_depth", max(_get(src, "refr_absorption_scale", 1.0), 1e-3))
    if (_get(src, "ms_amount", 0) or 0) > 0:
        # Classic SSS: the diffuse colour stays the overall colour; layer colour x radius = spread.
        # Rendered as the original (rs_classic_sss: its radius meaning and Render Settings > Optimize >
        # Classic Redshift SSS). (Until 2026-11-26 this set SSS Amount to 0, from when Redshift's classic
        # SSS was drawn as plain diffuse.)
        _set_color(dst, "ms_color", col("diffuse_color"))
        link("diffuse_color", "ms_color")
        r, lc = _get(src, "ms_radius0", 1.0), col("ms_color0", (1, 0.9, 0.7))
        _set_color(dst, "ms_radius", [max(lc[i] * r, 1e-4) for i in range(3)])
        _free(dst + ".ms_amount")
        cmds.setAttr(dst + ".ms_amount", _get(src, "ms_amount", 0.0) * min(_get(src, "ms_weight0", 1.0), 1.0))
        cmds.setAttr(dst + ".ms_mode", 0 if _get(src, "ms_mode", 1) == 0 else 1)
        cmds.setAttr(dst + ".rs_classic_sss", 1)
    # coat: coat_color tints the coat's reflection, coat_transmittance what's below
    _set_color(dst, "coat_color", col("coat_transmittance", (1, 1, 1)))
    _set_color(dst, "rs_coat_reflection_tint", col("coat_color", (1, 1, 1)))
    _free(dst + ".rs_beckmann"); cmds.setAttr(dst + ".rs_beckmann", 1 if _get(src, "refl_brdf", 0) == 0 else 0)
    if cmds.attributeQuery("rs_ashikhmin", node=dst, exists=True):
        _free(dst + ".rs_ashikhmin"); cmds.setAttr(dst + ".rs_ashikhmin", 1 if _get(src, "refl_brdf", 0) == 2 else 0)
    # Rough diffuse: the classic Material's is Oren-Nayar, the Standard Material's Diffuse Model 0.
    if (_get(src, "diffuse_roughness", 0) or 0) > 0:
        _free(dst + ".diffuse_roughness"); cmds.setAttr(dst + ".diffuse_roughness", _get(src, "diffuse_roughness", 0.0))
        _free(dst + ".diffuse_model"); cmds.setAttr(dst + ".diffuse_model", 0)
        link("diffuse_roughness", "diffuse_roughness")
    _free(dst + ".rs_match_refraction"); cmds.setAttr(dst + ".rs_match_refraction", 1)
    _free(dst + ".rs_match_metalness"); cmds.setAttr(dst + ".rs_match_metalness", 1)
    return dst


def _sss_shader(src):
    """A Standard Material with the look of Redshift's SubSurfaceScatter shader (as SceneTranslator reads it)."""
    dst = cmds.shadingNode("bvStandardMaterial", asShader=True, name=src.split(":")[-1] + "_bv")
    col = lambda a, d=(0, 0, 0): (tuple(_get(src, a)[0]) if _get(src, a) else d)  # noqa: E731
    link = lambda a, b: _input(src, a) and cmds.connectAttr(_input(src, a), dst + "." + b, force=True)  # noqa: E731
    for a in ("base_color", "ms_color"):
        _set_color(dst, a, col("sub_surface_color", (0.5, 0.5, 0.5)))
        link("sub_surface_color", a)
    _free(dst + ".base_color_weight"); cmds.setAttr(dst + ".base_color_weight", 1.0)
    _set_color(dst, "refl_color", col("refl_color", (1, 1, 1)))
    link("refl_color", "refl_color")
    _free(dst + ".refl_weight"); cmds.setAttr(dst + ".refl_weight", _get(src, "reflectivity", 0.1))
    link("reflectivity", "refl_weight")
    _free(dst + ".refl_roughness"); cmds.setAttr(dst + ".refl_roughness", min(max(1.0 - _get(src, "refl_gloss", 1.0), 0.0), 1.0))
    ior = max(_get(src, "ior", 1.3), 1.0001)
    if not _get(src, "enableFresnel", True):
        ior = 40.0  # no Fresnel: about the same reflection at every angle
    elif not _get(src, "refl_fresnel_useior", True):
        s = min(max(_get(src, "refl_fresnel_0_degree_refl", 0.2), 0.0), 0.95) ** 0.5
        ior = max((1 + s) / max(1 - s, 1e-3), 1.0001)
    _free(dst + ".refl_ior"); cmds.setAttr(dst + ".refl_ior", ior)
    _free(dst + ".rs_beckmann"); cmds.setAttr(dst + ".rs_beckmann", 1 if _get(src, "refl_brdf", 0) == 0 else 0)
    r, sc = _get(src, "scatter_radius", 2.0), col("scatter_color", (0.5, 0.5, 0.5))
    _set_color(dst, "ms_radius", [max(sc[i] * r, 1e-4) for i in range(3)])
    _free(dst + ".ms_amount"); cmds.setAttr(dst + ".ms_amount", 1.0 - min(max(_get(src, "diffuse_amount", 0.0), 0.0), 1.0))
    _free(dst + ".ms_radius_scale"); cmds.setAttr(dst + ".ms_radius_scale", _get(src, "scale", 1.0))
    cmds.setAttr(dst + ".ms_mode", 0 if _get(src, "mode", 1) == 0 else 1)
    cmds.setAttr(dst + ".rs_classic_sss", 2)
    link("bump_input", "bump_input")
    return dst


def _skin_shader(src):
    """A Standard Material with the look of Redshift's Skin shader (as SceneTranslator reads it: the layers'
    weighted colour; per channel, the radius of the layers that make that colour)."""
    dst = cmds.shadingNode("bvStandardMaterial", asShader=True, name=src.split(":")[-1] + "_bv")
    col = lambda a, d=(1, 1, 1): (tuple(_get(src, a)[0]) if _get(src, a) else d)  # noqa: E731
    cs = [col(p + "_color") for p in ("shallow", "mid", "deep")]
    ws = [max(_get(src, p + "_weight", 0.0), 0.0) for p in ("shallow", "mid", "deep")]
    rs = [max(_get(src, p + "_radius", 0.1), 1e-5) for p in ("shallow", "mid", "deep")]
    total = sum(ws)
    if _get(src, "normalize_weights", True) and total > 0:
        ws = [w / total for w in ws]
    plain = sum((w if total > 0 else 1.0 / 3) * r for w, r in zip(ws, rs))
    colour, radius = [], []
    for k in range(3):
        s = sum(ws[i] * cs[i][k] for i in range(3))
        colour.append(min(s, 1.0))
        radius.append(sum(ws[i] * cs[i][k] * rs[i] for i in range(3)) / s if s > 1e-6 else plain)
    for a in ("base_color", "ms_color"):
        _set_color(dst, a, colour)
    _free(dst + ".base_color_weight"); cmds.setAttr(dst + ".base_color_weight", 1.0)
    _set_color(dst, "ms_radius", radius)
    _free(dst + ".ms_amount"); cmds.setAttr(dst + ".ms_amount", 1.0 - min(max(_get(src, "diffuse_amount", 0.0), 0.0), 1.0))
    _free(dst + ".ms_radius_scale")
    cmds.setAttr(dst + ".ms_radius_scale", _get(src, "radius_scale", 1.0) * _get(src, "overall_scale", 1.0))
    cmds.setAttr(dst + ".ms_mode", 1 if _get(src, "mode", 1) >= 1 else 0)
    cmds.setAttr(dst + ".rs_classic_sss", 3)
    gloss = lambda i: (1.0 - _get(src, "refl_gloss%d" % i, 0.5)) if _get(src, "refl_isGlossiness", True) else _get(src, "refl_gloss%d" % i, 0.5)  # noqa: E731
    _set_color(dst, "refl_color", col("refl_color0"))
    _free(dst + ".refl_weight"); cmds.setAttr(dst + ".refl_weight", _get(src, "refl_weight0", 0.2))
    _free(dst + ".refl_roughness"); cmds.setAttr(dst + ".refl_roughness", min(max(gloss(0), 0.0), 1.0))
    _free(dst + ".refl_ior"); cmds.setAttr(dst + ".refl_ior", max(_get(src, "refl_ior0", 1.44), 1.0001))
    _free(dst + ".coat_weight"); cmds.setAttr(dst + ".coat_weight", _get(src, "refl_weight1", 0.0))
    _free(dst + ".coat_roughness"); cmds.setAttr(dst + ".coat_roughness", min(max(gloss(1), 0.0), 1.0))
    _free(dst + ".coat_ior"); cmds.setAttr(dst + ".coat_ior", max(_get(src, "refl_ior1", 1.44), 1.0001))
    _set_color(dst, "rs_coat_reflection_tint", col("refl_color1"))
    _free(dst + ".rs_beckmann"); cmds.setAttr(dst + ".rs_beckmann", 1 if _get(src, "refl_brdf0", 0) == 0 else 0)
    link = lambda a, b: _input(src, a) and cmds.connectAttr(_input(src, a), dst + "." + b, force=True)  # noqa: E731
    link("bump_input", "bump_input")
    return dst


def _classic_hair(src):
    """A hair material with the look of Redshift's classic Hair shader (as SceneTranslator reads it): white
    fibres, each lobe tinted by Redshift's colour x weight. An approximation, not matched to Redshift."""
    dst = cmds.shadingNode("bvHairMaterial", asShader=True, name=src.split(":")[-1] + "_bv")
    col = lambda a, d=(1, 1, 1): (tuple(_get(src, a)[0]) if _get(src, a) else d)  # noqa: E731
    ior = max(_get(src, "ior", 1.55), 1.01)
    f0 = ((ior - 1.0) / (ior + 1.0)) ** 2
    k = _get(src, "refl_weight", 0.1) / (1.0 if _get(src, "applyFresnel", False) else f0)
    _set_color(dst, "bv_r_tint", [c * k for c in col("refl_color")])
    _set_color(dst, "bv_tt_tint", [c * _get(src, "trans_weight", 0.5) for c in col("trans_color", (1, 0.5, 0.2))])
    _set_color(dst, "bv_trt_tint", [c * _get(src, "irefl_weight", 0.5) for c in col("irefl_color", (1, 0.5, 0.2))])
    for a, v in (("melanin", 0.0), ("albedoMix", 0.0), ("ior", ior),
                 ("roughness_l", min(max(1.0 - _get(src, "refl_gloss", 0.85), 0.02), 1.0)),
                 ("roughness_a", min(max(1.0 - _get(src, "trans_wgloss", 0.5), 0.02), 1.0)),
                 ("alpha", -_get(src, "angularShift", -5.0)),
                 ("diffuse_amount", min(max(_get(src, "diffuse_weight", 0.0), 0.0), 1.0))):
        cmds.setAttr(dst + "." + a, v)
    _set_color(dst, "diffuse_albedo", col("diffuse_color", (1, 0.5, 0.2)))
    return dst


def _hair_links(report):
    """Hair systems whose Redshift hair shader was converted: the BrianVision one is plugged into bvHairShader."""
    n = 0
    for hs in cmds.ls(type="hairSystem") or []:
        if not cmds.attributeQuery("rsHairShader", node=hs, exists=True):
            continue
        src = cmds.listConnections(hs + ".rsHairShader", source=True, destination=False) or []
        if not src:
            continue
        new = cmds.listConnections(src[0] + ".bvReplacedBy", source=True, destination=False) if cmds.attributeQuery(
            "bvReplacedBy", node=src[0], exists=True) else None
        if not new:
            continue
        if not cmds.attributeQuery("bvHairShader", node=hs, exists=True):
            cmds.addAttr(hs, longName="bvHairShader", attributeType="message")
        cmds.connectAttr(new[0] + ".message", hs + ".bvHairShader", force=True)
        n += 1
    if n:
        report.append("Hair systems: %d now use the converted hair material." % n)


# --- the steps ---------------------------------------------------------------------------------------

def convert_settings(report):
    if not cmds.objExists("redshiftOptions"):
        report.append("No redshiftOptions node: render settings left as they are.")
        return
    g = _globals()
    n = _copy_values("redshiftOptions", g)
    report.append("Render settings: %d copied from Redshift." % n)
    aovs = 0
    for a in cmds.ls(type="RedshiftAOV") or []:
        if not _get(a, "enabled", True):
            continue
        t = str(_get(a, "aovType", "")).lower()
        if t == "cryptomatte":
            for key in ("aov_crypto_object", "aov_crypto_material"):
                if cmds.attributeQuery(key, node=g, exists=True):
                    cmds.setAttr(g + "." + key, 1)
            aovs += 1
        elif t in AOVS and cmds.attributeQuery(AOVS[t], node=g, exists=True):
            cmds.setAttr(g + "." + AOVS[t], 1)
            aovs += 1
        else:
            report.append("  AOV '%s' (%s): no BrianVision equivalent yet." % (a, t))
    if aovs:
        report.append("AOVs: %d turned on." % aovs)


def _store_aov(src, bv_type, report):
    """Redshift's Store ... To AOV (a list of AOVs) -> ours (8 fixed slots)."""
    dst = cmds.createNode(bv_type, name=src.split(":")[-1] + "_bv", skipSelect=True)
    s = cmds.listConnections(src + ".beauty_input", source=True, destination=False, plugs=True)
    if s:
        cmds.connectAttr(s[0], dst + ".beauty_input", force=True)
    else:
        cmds.setAttr(dst + ".beauty_input", *cmds.getAttr(src + ".beauty_input")[0], type="double3")
    slot = 0
    for i in cmds.getAttr(src + ".aov_input_list", multiIndices=True) or []:
        if slot >= 8:
            report.append("  %s: more than 8 AOVs; the rest are left out." % src)
            break
        p = "%s.aov_input_list[%d]" % (src, i)
        cmds.setAttr("%s.aov_name%d" % (dst, slot), cmds.getAttr(p + ".name") or "", type="string")
        s = cmds.listConnections(p + ".input", source=True, destination=False, plugs=True)
        if s:
            cmds.connectAttr(s[0], "%s.aov_input%d" % (dst, slot), force=True)
        else:
            v = cmds.getAttr(p + ".input")
            if isinstance(v, list):
                cmds.setAttr("%s.aov_input%d" % (dst, slot), *v[0], type="double3")
            else:
                cmds.setAttr("%s.aov_input%d" % (dst, slot), v)
        slot += 1
    return dst


def convert_materials(report):
    done, kept = 0, set()
    # Leaves first (texture / utility nodes), then materials: connections move to built nodes.
    late = ("RedshiftStandardMaterial", "RedshiftMaterialBlender", "RedshiftShaderSwitch")
    order = [t for t in TWINS if t not in late]
    order += ["RedshiftStandardMaterial", "RedshiftMaterial", "RedshiftHair", "RedshiftMaterialBlender", "RedshiftShaderSwitch"]
    order += list(STORE_AOVS)
    for t in order:
        for src in cmds.ls(type=t) or []:
            if cmds.attributeQuery("bvReplacedBy", node=src, exists=True) and cmds.listConnections(src + ".bvReplacedBy"):
                continue  # converted before
            if t == "RedshiftMaterial":
                dst = _classic(src)
            elif t in STORE_AOVS:
                dst = _store_aov(src, STORE_AOVS[t], report)
            elif t == "RedshiftHair":
                dst = _classic_hair(src)
            else:
                dst = cmds.createNode(TWINS[t], name=src.split(":")[-1] + "_bv", skipSelect=True)
                _copy_values(src, dst)
                _move_inputs(src, dst)
            _move_outputs(src, dst)
            _remember(src, dst)
            done += 1
    handled = set(TWINS) | set(LIGHTS) | set(STORE_AOVS) | {"RedshiftMaterial", "RedshiftHair",
                                         "RedshiftVolumeShape", "RedshiftVolume",
                                         "RedshiftOptions", "RedshiftAOV", "RedshiftPostEffects"}
    for n in cmds.ls() or []:
        t = cmds.nodeType(n)
        if t.startswith("Redshift") and t not in handled:
            kept.add(t)
    report.append("Materials and shader nodes: %d converted." % done)
    _hair_links(report)
    if kept:
        report.append("Kept as Redshift nodes (BrianVision reads them while Redshift is loaded): " + ", ".join(sorted(kept)))


def convert_lights(report):
    done = 0
    for t, bt in LIGHTS.items():
        for shape in cmds.ls(type=t, long=True) or []:
            if cmds.attributeQuery("bvReplacedBy", node=shape, exists=True) and cmds.listConnections(shape + ".bvReplacedBy"):
                continue
            parent = cmds.listRelatives(shape, parent=True, fullPath=True)[0]
            dst = cmds.createNode(bt, parent=parent, name=shape.split("|")[-1].split(":")[-1] + "_bv", skipSelect=True)
            _copy_values(shape, dst)
            _move_inputs(shape, dst)
            dst = cmds.ls(dst, long=True)[0]
            _remember(shape, dst)
            try:
                cmds.setAttr(shape + ".visibility", 0)  # hidden: neither renderer uses it
            except Exception:  # noqa: BLE001 - driven by a connection: switch it off instead
                try:
                    cmds.setAttr(shape + ".on", 0)
                except Exception:  # noqa: BLE001
                    report.append("  Couldn't hide '%s': both lights may render." % shape)
            done += 1
    report.append("Lights: %d converted." % done)


def convert_volumes(report):
    """Redshift Volume shapes -> bvVolumeShape under the same transform (same attribute names), their Redshift
    Volume shader -> a bvVolume plugged into it. The Redshift shape is hidden."""
    done = 0
    for shape in cmds.ls(type="RedshiftVolumeShape", long=True) or []:
        if cmds.attributeQuery("bvReplacedBy", node=shape, exists=True) and cmds.listConnections(shape + ".bvReplacedBy"):
            continue
        parent = cmds.listRelatives(shape, parent=True, fullPath=True)[0]
        dst = cmds.createNode("bvVolumeShape", parent=parent, name=shape.split("|")[-1].split(":")[-1] + "_bv", skipSelect=True)
        dst = cmds.ls(dst, long=True)[0]
        _copy_values(shape, dst)
        _move_inputs(shape, dst)
        # Its shader: the shading group's surface / volume shader.
        shader = None
        for sg in cmds.listConnections(shape, type="shadingEngine") or []:
            for slot in ("volumeShader", "surfaceShader"):
                src = cmds.listConnections(sg + "." + slot, source=True, destination=False) or []
                if src and cmds.nodeType(src[0]) == "RedshiftVolume":
                    shader = src[0]
                    break
            if shader:
                break
        if shader:
            made = cmds.listConnections(shader + ".bvReplacedBy", source=True, destination=False) if cmds.attributeQuery(
                "bvReplacedBy", node=shader, exists=True) else None
            if made:
                bv = made[0]  # (shared by several shapes: converted once)
            else:
                bv = cmds.createNode("bvVolume", name=shader.split(":")[-1] + "_bv", skipSelect=True)
                _copy_values(shader, bv)
                for ramp in ("scatter_ramp", "absorption_ramp", "emission_ramp"):  # (ramp lists: entry by entry)
                    for i in cmds.getAttr(shader + "." + ramp, multiIndices=True) or []:
                        r_src = "%s.%s[%d].%s" % (shader, ramp, i, ramp)
                        r_dst = "%s.%s[%d].%s" % (bv, ramp, i, ramp)
                        cmds.setAttr(r_dst + "_Position", cmds.getAttr(r_src + "_Position"))
                        cmds.setAttr(r_dst + "_Color", *cmds.getAttr(r_src + "_Color")[0])
                        cmds.setAttr(r_dst + "_Interp", cmds.getAttr(r_src + "_Interp"))
                _move_inputs(shader, bv)
                _remember(shader, bv)
            cmds.connectAttr(bv + ".message", dst + ".volumeShader", force=True)
        _remember(shape, dst)
        try:
            cmds.setAttr(parent + "|" + shape.split("|")[-1] + ".visibility", 0)
        except Exception:  # noqa: BLE001
            report.append("  Couldn't hide '%s': both volumes may render." % shape)
        done += 1
    report.append("Volumes: %d converted." % done)


def convert(settings=True, materials=True, lights=True):
    """Converts the open scene. Returns the report (also printed)."""
    report = []
    cmds.undoInfo(openChunk=True, chunkName="bvConvertFromRedshift")
    try:
        if settings:
            convert_settings(report)
        if materials:
            convert_materials(report)
        if lights:
            convert_lights(report)
        if materials:
            convert_volumes(report)
    finally:
        cmds.undoInfo(closeChunk=True)
    report.append("Originals kept in the set '%s' (BrianVision > Convert > Revert puts them back)." % SET)
    text = "\n".join(report)
    print("BrianVision conversion:\n" + text)
    return text


def revert():
    """Puts the Redshift originals back and deletes what convert() made."""
    if not cmds.objExists(SET):
        return "Nothing to revert."
    n = 0
    for src in cmds.sets(SET, query=True) or []:
        # (shapes=True: for a shape Maya otherwise names its transform, and deleting that took the Redshift
        # original with it: lights and volumes keep both shapes under one transform.)
        new = cmds.listConnections(src + ".bvReplacedBy", source=True, destination=False, shapes=True) if cmds.attributeQuery(
            "bvReplacedBy", node=src, exists=True) else None
        if new:
            if cmds.nodeType(src) == "RedshiftVolume":
                pass  # (its twin is deleted below; the shape it was plugged into is reverted separately)
            elif cmds.nodeType(src) in LIGHTS or cmds.nodeType(src) == "RedshiftVolumeShape":
                try:
                    cmds.setAttr(src + ".visibility", 1)
                except Exception:  # noqa: BLE001
                    pass
            else:
                _move_outputs(new[0], src)
            cmds.delete(new[0])
            n += 1
    cmds.delete(SET)
    text = "Reverted %d node(s) to Redshift." % n
    print("BrianVision: " + text)
    return text
