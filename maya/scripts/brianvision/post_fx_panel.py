"""Post FX panel of the BrianVision Render View: the render passes recombined like a comp, lens and glow
effects and grading, live on the GPU (no re-render). Also the denoiser picker.

Every change is applied at once (bvRenderView -postFx) and saved on bvRenderGlobals.postFx, so batch
renders get the same look (Render Settings: Post FX in Saved Images). The settings are plain text, one
effect per line (core/include/bv/postfx.h).

Passes: each light pass is a layer of the beauty. Amount = opacity (past 1 boosts it), Blend = how it
goes on; open a row (arrow) for Blur / Depth Blur (more blur further away) / Distance Blur (more blur
where the reflection or refraction ray went further: glossy-like) / Dispersion (refraction: red and
blue split by how deep the light went in) / Chroma / Tint. Edge Aware: blurs stop at other objects,
different normals (bump detail stays) and depth jumps. S = solo: show just that pass.
Depth and normals come with every render; the object ID and ray distances are small passes rendered
only when a setting needs them.
"Render every light pass" makes all of them (to dial any live; costs render time); off renders only
the passes you've changed (faster).

Per pass row: box = use its settings, eye = show only that pass, disk = save it as an AOV in rendered files
(the same switch as Render Settings > AOV), arrows = move it up or down (passes are put together top to
bottom). Blend None = the pass does nothing to the picture (Depth starts that way).
"Only on layer" (top): on a render layer, everything changed in this panel (the Post FX text, the saved
AOVs, the denoiser) becomes that layer's own Render Setup override (brianvision/layer_settings.py).
"""

import os

import maya.cmds as cmds
from PySide6 import QtCore, QtGui, QtWidgets

from brianvision import layer_settings
from brianvision.color_picker import pick_color, to_display

ICON_FOLDER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icons", "renderview"))
VIEW_AOVS = "bvViewAovs"  # optionVar: passes rendered only to be looked at (the eye buttons); not saved in the scene

LIGHT_PASSES = [("diffuse_lighting", "Diffuse Lighting"), ("gi", "GI"), ("specular_lighting", "Specular Lighting"),
                ("reflections", "Reflections"), ("refractions", "Refractions"), ("sss", "SSS"),
                ("emission", "Emission"), ("background", "Background"), ("volume", "Volume")]
# Parts of a light pass, taken out of the picture and put back changed.
RAW_PASSES = [("sss_scatter", "SSS Scatter")]
EXTRA_PASSES = [("diffuse_filter", "Diffuse Filter"), ("ao", "Ambient Occlusion"), ("depth", "Depth")]
NAME_WIDTH = 190   # the pass names' column (room for "- not rendered" after a name)
BLEND_WIDTH = 96
# Controls only some passes have (the rest: Blur, Chroma, Tint).
DEPTH_BLUR = ("gi", "refractions", "volume", "depth")
KEEP_HIGHLIGHTS = ("specular_lighting", "reflections", "refractions", "depth")
# In every render, asked for or not (the eye shows them at once).
FREE_GUIDES = ("normals", "object_id")
# What a new object group starts with.
GROUP_START = ["reflections", "refractions", "sss"]


def new_pass(key):
    extra = key in [k for k, _ in EXTRA_PASSES]
    p = {"key": key, "on": 0 if extra else 1, "blend": "softlight" if extra else "add", "amount": 0.5 if extra else 1.0,
         "blur": 0, "depthBlur": 0, "chroma": 0, "edgeAware": 1, "distanceBlur": 0, "dispersion": 0, "bendBlur": 0,
         "bumpFollow": 0, "highlights": 0, "holdStrength": 0, "spread": 0, "depthNear": 0, "depthFar": 0, "invert": 0,
         "envBlack": 0, "tint": [1, 1, 1]}
    if key == "depth":
        p.update(on=1, blend="none", amount=1.0)  # there to look at and save; no effect until a blend is picked
    return p


def pass_label(key):
    return dict(LIGHT_PASSES + RAW_PASSES + EXTRA_PASSES).get(key, key)
# The other AOVs: to look at (eye) and to save (disk). They don't go into the picture.
GUIDE_PASSES = [("normals", "Normals", "Surface direction, bump included (what keeps bump detail in an edge-aware blur)"),
                ("bump_relief", "Bump Only (temporary)", "What Follow Bumps reads: Normals minus Normals (No "
                                                         "Bump), as Follow Bumps at 1 multiplies a pass. Grey = flat, "
                                                         "brighter = bump tops, black = hollows the light is cut out of"),
                ("normals_smooth", "Normals (No Bump)", "Surface direction before bump and normal maps. Follow Bumps takes "
                                                        "Normals minus this, so only the bumps count, not the mesh's own "
                                                        "bevels or the edges between objects"),
                ("position", "World Position", "Where each pixel's surface is in the scene (cm)"),
                ("uv", "UV", "Texture coordinates: red = u, green = v"),
                ("motion_vectors", "Motion Vectors", "How far each pixel moves over the frame (settings: Render Settings > AOV)"),
                ("object_id", "Object ID", "One flat colour per object (blurs stop at these edges)"),
                ("crypto_object", "Cryptomatte Object", "Mattes per object for comp (Cryptomatte)"),
                ("crypto_material", "Cryptomatte Material", "Mattes per material for comp (Cryptomatte)"),
                ("crypto_asset", "Cryptomatte Asset", "Mattes per top-level group for comp (Cryptomatte)"),
                ("refl_strength", "Reflection Strength", "How strongly each surface reflects towards the camera: black = matte, "
                                                         "white = a mirror; brighter at glancing edges. Not what is reflected. "
                                                         "(Hold Strength on reflections)"),
                ("refr_depth", "Refraction Depth", "How far behind the glass surface the thing you see through it is: black right "
                                                   "behind, white the farthest in the picture (Distance Blur and Dispersion on "
                                                   "refractions)"),
                ("refr_vector", "Refraction Direction", "Which way glass bends the picture, like a normal map: grey = straight "
                                                        "through, red / green = what you see sits further right / up than it "
                                                        "would without the glass. The readout gives the shift in pixels.")]
BLENDS = ["add", "screen", "multiply", "softlight", "overlay", "normal", "none"]
BLEND_LABELS = ["Add", "Screen", "Multiply", "Soft Light", "Overlay", "Normal", "None"]
SOURCES = [("beauty", "Beauty")] + LIGHT_PASSES
DENOISERS = [(4, "OIDN (Intel)"), (3, "OptiX (NVIDIA)"), (10, "AI: SCUNet Real"), (11, "AI: SCUNet Real GAN"),
             (12, "AI: NAFNet SIDD"), (13, "Non-Local Means")]
WORD_KEYS = ("source", "blend", "focusObject")


def globals_node():
    nodes = cmds.ls(type="bvRenderGlobals") or []
    if nodes:
        return nodes[0]
    import maya.mel as mel
    return mel.eval("bvGlobalsNode()")


def default_settings():
    s = {"post": 1, "exposure": 0.0, "exposureOn": 1, "passes": [], "groups": [], "renderAll": 1, "guides": 0,
         "diffusion": {"on": 0, "mode": 0, "intensity": 0.2, "radius": 3, "falloff": 2, "threshold": 1, "source": "beauty"},
         "glow": {"on": 0, "intensity": 0.5, "threshold": 2, "softness": 0.5, "radius": 2, "tint": [1, 1, 1],
                  "source": "beauty"},
         "dof": {"on": 0, "focus": 100, "strength": 8, "maxBlur": 24, "focusObject": "-", "blades": 0, "rotation": 0,
                 "boost": 0, "boostThreshold": 1},
         "motion": {"on": 0, "shutter": 0.5, "samples": 16},
         "chroma": {"on": 0, "amount": 3},
         "grade": {"on": 0, "temperature": 0, "tint": 0, "contrast": 1, "saturation": 1, "highlights": 0, "shadows": 0},
         "levels": {"inBlack": 0, "inWhite": 1, "gamma": 1, "outBlack": 0, "outWhite": 1},
         "curve": [],
         "vignette": {"on": 0, "amount": 0.4, "softness": 0.5}}
    for key, _ in LIGHT_PASSES + RAW_PASSES + EXTRA_PASSES:
        s["passes"].append(new_pass(key))
    return s


def layout_of(s):
    """The comp order, top to bottom: ("pass", key) and ("group", id) entries. Kept in s["layout"]; entries
    whose pass or group is gone are dropped, new passes and groups go to the bottom."""
    passes = [p["key"] for p in s["passes"]]
    groups = [g["id"] for g in s.get("groups", [])]
    out = []
    for kind, what in s.get("layout", []):
        if (kind, what) not in out and ((kind == "pass" and what in passes) or (kind == "group" and what in groups)):
            out.append((kind, what))
    for key in passes:
        if ("pass", key) not in out:
            out.append(("pass", key))
    for gid in groups:
        if ("group", gid) not in out:
            out.append(("group", gid))
    s["layout"] = out
    return out


def parse(text):
    s = default_settings()
    if not text or not text.strip():
        return s  # never set up: on (the Render View renders every light pass for it; batch leaves it off)
    seen = {}
    order = []
    layout = []
    for line in text.splitlines():
        t = line.split()
        if not t:
            continue
        what = t[0]
        if what in ("post", "exposure", "guides") and len(t) > 1:
            s[what] = float(t[1]) if what == "exposure" else int(float(t[1]))
            if what == "exposure" and len(t) > 3 and t[2] == "on":
                s["exposureOn"] = int(float(t[3]))
            continue
        if what == "curve":
            s["curve"] = [float(v) for v in t[1:]]
            continue
        if what == "group" and len(t) > 1:
            s["groups"].append({"id": int(float(t[1])), "on": 1, "objects": t[2:], "passes": []})
            layout.append(("group", int(float(t[1]))))
            continue
        if what == "groupoff" and len(t) > 1:
            for g in s["groups"]:
                if g["id"] == int(float(t[1])):
                    g["on"] = 0
            continue
        rest = t[1:]
        key = None
        if what == "pass" and rest:
            key, rest = rest[0], rest[1:]
        kv, i = {}, 0
        while i < len(rest):
            name = rest[i]
            if name == "tint" and what in ("pass", "glow"):
                kv[name] = [float(v) for v in rest[i + 1:i + 4]]
                i += 4
            else:
                kv[name] = rest[i + 1] if i + 1 < len(rest) else ""
                i += 2
        if what == "pass" and key and int(float(kv.get("group", 0))):
            # a group's pass: its own row in that group
            for g in s["groups"]:
                if g["id"] == int(float(kv["group"])):
                    p = new_pass(key)
                    p["on"] = 1
                    for name, v in kv.items():
                        if name in p:
                            p[name] = v if (name in WORD_KEYS or isinstance(v, list)) else float(v)
                    if "own" in kv:  # (a group that is off writes its passes as off; this is the row's own box)
                        p["on"] = float(kv["own"])
                    g["passes"].append(p)
        elif what == "pass" and key:
            seen[key] = kv
            if key not in order:
                order.append(key)
                layout.append(("pass", key))
        elif what == "render":
            s["renderAll"] = int(float(kv.get("all", 1)))
        elif what in s and isinstance(s[what], dict):
            for name, v in kv.items():
                if name in s[what]:
                    s[what][name] = v if (name in WORD_KEYS or isinstance(v, list)) else float(v)
    for p in s["passes"]:
        kv = seen.get(p["key"])
        if kv:
            for name, v in kv.items():
                if name in p:
                    p[name] = v if (name in WORD_KEYS or isinstance(v, list)) else float(v)
    # Top to bottom as saved (passes a saved text doesn't know come last).
    s["passes"].sort(key=lambda p: order.index(p["key"]) if p["key"] in order else len(order))
    s["guides"] = 0  # (the old "render the guide passes" switch: the eye buttons ask for what they show now)
    s["layout"] = layout
    layout_of(s)
    return s


def text_of(s):
    lines = ["post %d" % int(s["post"]), "exposure %g on %d" % (s["exposure"], int(s.get("exposureOn", 1)))]
    def pass_line(p, group):
        return ("pass %s group %d on %d blend %s amount %g blur %g depthBlur %g chroma %g edgeAware %d distanceBlur %g "
                "dispersion %g bendBlur %g bumpFollow %g highlights %g holdStrength %g spread %g depthNear %g depthFar %g invert %d "
                "envBlack %d tint %g %g %g" % (
                    p["key"], group, int(float(p["on"])), p["blend"], p["amount"], p["blur"], p["depthBlur"], p["chroma"],
                    int(float(p["edgeAware"])), p["distanceBlur"], p["dispersion"], p["bendBlur"], p["bumpFollow"],
                    p["highlights"], p.get("holdStrength", 0), p.get("spread", 0), p.get("depthNear", 0), p.get("depthFar", 0),
                    int(float(p.get("invert", 0))), int(float(p.get("envBlack", 0))), *p["tint"]))
    # Top to bottom as listed in the panel: that is the order they are put together in.
    for kind, what in layout_of(s):
        if kind == "pass":
            lines.append(pass_line([p for p in s["passes"] if p["key"] == what][0], 0))
        else:
            g = [g for g in s["groups"] if g["id"] == what][0]
            lines.append("group %d %s" % (g["id"], " ".join(g["objects"])))
            group_on = int(float(g.get("on", 1)))
            if not group_on:
                lines.append("groupoff %d" % g["id"])
            for p in g["passes"]:
                # (the renderer reads "on"; "own" keeps the row's own box while the group is off)
                shown = dict(p, on=int(float(p["on"])) and group_on)
                lines.append(pass_line(shown, g["id"]) + " own %d" % int(float(p["on"])))
    d = s["diffusion"]
    lines.append("diffusion on %d mode %d intensity %g radius %g falloff %d threshold %g source %s" % (
        int(d["on"]), int(d["mode"]), d["intensity"], d["radius"], int(d["falloff"]), d["threshold"], d["source"]))
    g = s["glow"]
    lines.append("glow on %d intensity %g threshold %g softness %g radius %g tint %g %g %g source %s" % (
        int(g["on"]), g["intensity"], g["threshold"], g["softness"], g["radius"], *g["tint"], g["source"]))
    f = s["dof"]
    lines.append("dof on %d focus %g strength %g maxBlur %g focusObject %s blades %d rotation %g boost %g "
                 "boostThreshold %g" % (int(f["on"]), f["focus"], f["strength"], f["maxBlur"], f["focusObject"] or "-",
                                        int(f["blades"]), f["rotation"], f["boost"], f["boostThreshold"]))
    m = s["motion"]
    lines.append("motion on %d shutter %g samples %d" % (int(m["on"]), m["shutter"], int(m["samples"])))
    c = s["chroma"]
    lines.append("chroma on %d amount %g" % (int(c["on"]), c["amount"]))
    gr = s["grade"]
    lines.append("grade on %d temperature %g tint %g contrast %g saturation %g highlights %g shadows %g" % (
        int(gr["on"]), gr["temperature"], gr["tint"], gr["contrast"], gr["saturation"], gr["highlights"], gr["shadows"]))
    lv = s["levels"]
    lines.append("levels inBlack %g inWhite %g gamma %g outBlack %g outWhite %g" % (
        lv["inBlack"], lv["inWhite"], lv["gamma"], lv["outBlack"], lv["outWhite"]))
    if s["curve"]:
        lines.append("curve " + " ".join("%g" % v for v in s["curve"]))
    lines.append("render all %d" % int(s["renderAll"]))
    lines.append("guides %d" % int(s.get("guides", 0)))
    v = s["vignette"]
    lines.append("vignette on %d amount %g softness %g" % (int(v["on"]), v["amount"], v["softness"]))
    return "\n".join(lines) + "\n"


# --- widgets ------------------------------------------------------------------------------------

class SliderField(QtWidgets.QWidget):
    """A slider with a number box. The box takes values past the slider's range (hard limits)."""
    changed = QtCore.Signal(float)

    def __init__(self, value, lo, hi, decimals=2, hard=None, log=False, tip="", parent=None):
        super().__init__(parent)
        self.lo, self.hi, self.log = float(lo), float(hi), log
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.box = QtWidgets.QDoubleSpinBox()
        hlo, hhi = hard if hard else (lo, hi)
        self.box.setRange(hlo, hhi)
        self.box.setDecimals(decimals)
        self.box.setSingleStep((hi - lo) / 100.0 if not log else 1.0)
        self.box.setKeyboardTracking(False)
        self.box.setFixedWidth(64)
        self.setToolTip(tip)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.box)
        self.set_value(value)
        self.slider.valueChanged.connect(self._from_slider)
        self.box.valueChanged.connect(self._from_box)

    def _to_slider(self, v):
        if self.log:
            import math
            a, b = math.log(max(self.lo, 1e-4)), math.log(self.hi)
            t = (math.log(max(v, 1e-4)) - a) / (b - a)
        else:
            t = (v - self.lo) / max(self.hi - self.lo, 1e-9)
        return int(round(min(max(t, 0.0), 1.0) * 1000))

    def _from_t(self, t):
        if self.log:
            import math
            a, b = math.log(max(self.lo, 1e-4)), math.log(self.hi)
            return math.exp(a + (b - a) * t)
        return self.lo + (self.hi - self.lo) * t

    def set_value(self, v):
        self.slider.blockSignals(True)
        self.box.blockSignals(True)
        self.box.setValue(float(v))
        self.slider.setValue(self._to_slider(float(v)))
        self.slider.blockSignals(False)
        self.box.blockSignals(False)

    def _from_slider(self, i):
        v = self._from_t(i / 1000.0)
        self.box.blockSignals(True)
        self.box.setValue(v)
        self.box.blockSignals(False)
        self.changed.emit(self.box.value())

    def _from_box(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(self._to_slider(v))
        self.slider.blockSignals(False)
        self.changed.emit(v)


class ColorButton(QtWidgets.QToolButton):
    changed = QtCore.Signal()

    def __init__(self, rgb, parent=None):
        super().__init__(parent)
        self.rgb = list(rgb)
        self.setFixedSize(34, 20)
        self.clicked.connect(self._pick)
        self._paint()

    def _paint(self):
        c = QtGui.QColor.fromRgbF(*[to_display(v) for v in self.rgb])
        self.setStyleSheet("QToolButton { background: %s; border: 1px solid #222; border-radius: 3px; }" % c.name())

    def _pick(self):
        rgb = pick_color(self.rgb, self)
        if rgb is not None:
            self.rgb = rgb
            self._paint()
            self.changed.emit()


class CurveEditor(QtWidgets.QWidget):
    """Master curve on display values: drag points, double-click to add, right-click to remove."""
    changed = QtCore.Signal(list)

    def __init__(self, points, parent=None):
        super().__init__(parent)
        self.setMinimumSize(200, 200)
        self.points = self._pairs(points) or [(0.0, 0.0), (1.0, 1.0)]
        self._drag = None

    @staticmethod
    def _pairs(flat):
        return sorted((flat[i], flat[i + 1]) for i in range(0, len(flat) - 1, 2))

    def flat(self):
        straight = len(self.points) == 2 and self.points[0] == (0.0, 0.0) and self.points[1] == (1.0, 1.0)
        return [] if straight else [v for p in sorted(self.points) for v in p]

    def _to_widget(self, p):
        r = self.rect().adjusted(6, 6, -6, -6)
        return QtCore.QPointF(r.left() + p[0] * r.width(), r.bottom() - p[1] * r.height())

    def _from_widget(self, q):
        r = self.rect().adjusted(6, 6, -6, -6)
        return (min(max((q.x() - r.left()) / r.width(), 0.0), 1.0), min(max((r.bottom() - q.y()) / r.height(), 0.0), 1.2))

    def _value(self, x):
        pts = sorted(self.points)
        for a, b in zip(pts, pts[1:]):
            if a[0] <= x <= b[0]:
                t = (x - a[0]) / max(b[0] - a[0], 1e-6)
                t = t * t * (3 - 2 * t)
                return a[1] + (b[1] - a[1]) * t
        return pts[-1][1] if x > pts[-1][0] else pts[0][1]

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = self.rect().adjusted(6, 6, -6, -6)
        p.fillRect(r, QtGui.QColor(30, 30, 30))
        p.setPen(QtGui.QColor(60, 60, 60))
        for k in range(1, 4):
            p.drawLine(QtCore.QPointF(r.left() + r.width() * k / 4, r.top()), QtCore.QPointF(r.left() + r.width() * k / 4, r.bottom()))
            p.drawLine(QtCore.QPointF(r.left(), r.top() + r.height() * k / 4), QtCore.QPointF(r.right(), r.top() + r.height() * k / 4))
        p.setPen(QtGui.QPen(QtGui.QColor(90, 90, 90), 1, QtCore.Qt.DashLine))
        p.drawLine(QtCore.QPointF(r.left(), r.bottom()), QtCore.QPointF(r.right(), r.top()))
        path = QtGui.QPainterPath()
        for k in range(101):
            q = self._to_widget((k / 100.0, self._value(k / 100.0)))
            path.moveTo(q) if k == 0 else path.lineTo(q)
        p.setPen(QtGui.QPen(QtGui.QColor(230, 230, 230), 1.5))
        p.drawPath(path)
        p.setBrush(QtGui.QColor("#ffcc33"))
        for pt in self.points:
            p.drawEllipse(self._to_widget(pt), 4, 4)

    def _nearest(self, q):
        best, dist = None, 1e9
        for i, pt in enumerate(self.points):
            d = (self._to_widget(pt) - q).manhattanLength()
            if d < dist:
                best, dist = i, d
        return best if dist < 12 else None

    def mousePressEvent(self, e):
        q = e.position()
        i = self._nearest(q)
        if e.button() == QtCore.Qt.RightButton:
            if i is not None and len(self.points) > 2:
                self.points.pop(i)
                self.update()
                self.changed.emit(self.flat())
            return
        self._drag = i

    def mouseDoubleClickEvent(self, e):
        self.points.append(self._from_widget(e.position()))
        self.points.sort()
        self.update()
        self.changed.emit(self.flat())

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        x, y = self._from_widget(e.position())
        pts = self.points
        # Ends stay at the ends (x); inner points stay between their neighbours.
        order = sorted(range(len(pts)), key=lambda k: pts[k][0])
        rank = order.index(self._drag)
        if rank == 0:
            x = 0.0
        elif rank == len(pts) - 1:
            x = 1.0
        else:
            x = min(max(x, pts[order[rank - 1]][0] + 0.01), pts[order[rank + 1]][0] - 0.01)
        pts[self._drag] = (x, y)
        self.update()
        self.changed.emit(self.flat())

    def mouseReleaseEvent(self, e):
        self._drag = None

    def reset(self):
        self.points = [(0.0, 0.0), (1.0, 1.0)]
        self.update()
        self.changed.emit([])


# --- the panel -----------------------------------------------------------------------------------

_OPEN = {}  # section title -> open (this Maya session); everything starts rolled up


def icon_toggle(icon, tip, colour="#b8452f"):
    """A small on / off icon button (icons/renderview/<icon>.svg)."""
    b = QtWidgets.QToolButton()
    b.setIcon(QtGui.QIcon(os.path.join(ICON_FOLDER, icon + ".svg")))
    b.setIconSize(QtCore.QSize(14, 14))
    b.setCheckable(True)
    b.setAutoRaise(True)
    b.setToolTip(tip)
    b.setStyleSheet("QToolButton { padding: 2px; } QToolButton:checked { background: %s; border-radius: 2px; }" % colour)
    return b


class Section(QtWidgets.QWidget):
    """A titled block that rolls up: arrow + title (click to open or close), an optional on/off
    box for the effect, and `body` for the controls."""

    def __init__(self, title, tip="", data=None, changed=None, parent=None):
        super().__init__(parent)
        self.title = title
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        head = QtWidgets.QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(4)
        self.head = head
        self.arrow = QtWidgets.QToolButton()
        self.arrow.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.arrow.setText(title)
        self.arrow.setCheckable(True)
        self.arrow.setAutoRaise(True)
        self.arrow.setToolTip(tip)
        self.arrow.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.arrow.setStyleSheet("QToolButton { font-weight: bold; text-align: left; padding: 3px; background: #4a4a4a; "
                                 "border: none; }")
        if data is not None:
            self.on = QtWidgets.QCheckBox()
            self.on.setToolTip("Effect on / off")
            self.on.setChecked(bool(int(float(data["on"]))))
            self.on.toggled.connect(lambda v: (data.__setitem__("on", int(v)), changed and changed()))
            head.addWidget(self.on)
        else:
            head.addSpacing(QtWidgets.QCheckBox().sizeHint().width() + head.spacing())  # (titles line up)
        head.addWidget(self.arrow, 1)
        lay.addLayout(head)
        self.body = QtWidgets.QWidget()
        self.body.setToolTip(tip)
        lay.addWidget(self.body)
        self.arrow.toggled.connect(self._show)
        self.arrow.setChecked(bool(_OPEN.get(title, False)))
        self._show(self.arrow.isChecked())

    def _show(self, opened):
        _OPEN[self.title] = opened
        self.body.setVisible(opened)
        self.arrow.setArrowType(QtCore.Qt.DownArrow if opened else QtCore.Qt.RightArrow)


class PostFxPanel(QtWidgets.QScrollArea):
    """The side panel. apply(text) is called (debounced) after every change; solo(key or None) shows a
    pass alone; pick_focus(callback) asks the window for a click in the image (callback(x, y))."""

    def __init__(self, apply, solo=None, pick_focus=None, camera=None, on_denoise=None, rerender=None, mark=None,
                 set_denoise=None, denoise_on=None, parent=None):
        super().__init__(parent)
        self.set_denoise_cb = set_denoise  # the window: Denoise on / off (its toolbar button)
        self.denoise_on_cb = denoise_on    # the window: is Denoise on
        self.mark_cb = mark  # the window: mark(names, alone) tints objects in the view or shows them alone
        self.rerender_cb = rerender  # the window: render again (a pass that wasn't rendered was asked for)
        self.apply, self.solo_cb, self.pick_cb, self.camera_cb = apply, solo, pick_focus, camera
        self.on_denoise = on_denoise  # the window: show the denoised image
        self.setWidgetResizable(True)
        self.setMinimumWidth(500)
        self.empty = set()       # passes nothing in the scene can make
        self.any_render = False
        self.row_names = {}      # pass key -> [(label widget, plain name)]
        self.layer_only = False  # changes become overrides on the visible render layer
        self.rendered = set()    # keys of the passes the shown render has
        try:
            cmds.optionVar(remove=VIEW_AOVS)  # a new window: nothing is being rendered just to look at
        except Exception:  # noqa: BLE001
            pass
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._send)
        self._loading = False
        self.solo_key = None
        self.solo_buttons = {}
        self.s = default_settings()
        body = QtWidgets.QWidget()
        self.setWidget(body)
        self.form = QtWidgets.QVBoxLayout(body)
        self.form.setContentsMargins(6, 6, 6, 6)
        self.form.setSpacing(4)
        self.load()

    # --- building ---

    def load(self):
        node = globals_node()
        text = ""
        if node and cmds.attributeQuery("postFx", node=node, exists=True):
            text = cmds.getAttr(node + ".postFx") or ""
        self.s = parse(text)
        self.layer_only = layer_settings.is_claimed()
        self._loading = True
        while self.form.count():
            item = self.form.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.solo_buttons = {}
        self.row_names = {}
        self._build()
        self._show_states()
        self._loading = False

    def _changed(self):
        if not self._loading:
            self._timer.start()

    def _send(self):
        self._update_focus_object()
        self._sync_depth()
        text = text_of(self.s)
        self._set("postFx", text)
        self.apply(text)

    def _set(self, attr, value):
        """Saves a Render Settings value: on the visible layer only ("Only on layer"), else for all layers."""
        node = globals_node()
        if not node or not cmds.attributeQuery(attr, node=node, exists=True):
            return
        try:
            layer_settings.set_value(node, attr, value, self.layer_only)
        except Exception as e:  # noqa: BLE001
            cmds.warning("BrianVision: couldn't set %s (%s)" % (attr, e))

    def _layer_toggled(self, on):
        if self._loading:
            return
        if on:
            # This layer gets its own copy of what is shown, and every later change here stays on it.
            self.layer_only = True
            self._timer.stop()
            self._send()
            return
        name = layer_settings.layer_name()
        answer = QtWidgets.QMessageBox.question(
            self, "Post FX", "Remove the layer's own Post FX, AOV and denoiser settings?\n\n'%s' will use the shared "
            "ones again (the override collection 'bvLayerSettings' on that layer is deleted)." % name)
        if answer != QtWidgets.QMessageBox.Yes:
            self.layer_box.blockSignals(True)
            self.layer_box.setChecked(True)
            self.layer_box.blockSignals(False)
            return
        try:
            layer_settings.release()
        except Exception as e:  # noqa: BLE001
            cmds.warning("BrianVision: couldn't remove the layer's settings (%s)" % e)
        self.layer_only = False
        self.load()
        self.apply(text_of(self.s))

    def _group(self, title, data=None, tip="", collapsed=False, changed=None):
        box = Section(title, tip, data, changed or self._changed)
        grid = QtWidgets.QGridLayout(box.body)
        grid.setContentsMargins(6, 4, 6, 4)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(2)
        grid.setColumnStretch(1, 1)
        self.form.addWidget(box)
        return grid

    def _slider(self, grid, row, label, data, key, lo, hi, decimals=2, hard=None, log=False, tip=""):
        grid.addWidget(QtWidgets.QLabel(label), row, 0)
        w = SliderField(data[key], lo, hi, decimals, hard, log, tip)
        w.changed.connect(lambda v: (data.__setitem__(key, v), self._changed()))
        grid.addWidget(w, row, 1, 1, 2)
        return w

    def _combo(self, grid, row, label, items, data, key, numeric=False):
        grid.addWidget(QtWidgets.QLabel(label), row, 0)
        c = QtWidgets.QComboBox()
        for value, text in items:
            c.addItem(text, value)
        current = int(float(data[key])) if numeric else data[key]
        c.setCurrentIndex(max(c.findData(current), 0))
        c.currentIndexChanged.connect(lambda _i: (data.__setitem__(key, c.currentData()), self._changed()))
        grid.addWidget(c, row, 1, 1, 2)
        return c

    def _build(self):
        s = self.s
        top = QtWidgets.QHBoxLayout()
        enable = QtWidgets.QCheckBox("Post FX")
        enable.setChecked(bool(s["post"]))
        enable.setToolTip("Post effects on the render, live on the GPU.")
        enable.toggled.connect(lambda on: (s.__setitem__("post", int(on)), self._changed()))
        top.addWidget(enable)
        top.addStretch(1)
        reset = QtWidgets.QPushButton("Reset")
        reset.setToolTip("Back to no effects (every pass as rendered)")
        reset.clicked.connect(self._reset)
        top.addWidget(reset)
        w = QtWidgets.QWidget()
        w.setLayout(top)
        self.form.addWidget(w)
        self.enable = enable

        # Per render layer: changes here as overrides on the visible layer.
        layer = layer_settings.layer_name()
        self.layer_box = QtWidgets.QCheckBox(("Only on layer:  " + layer) if layer else "Only on this layer  (master layer: for all layers)")
        self.layer_box.setEnabled(bool(layer))
        self.layer_box.setChecked(bool(layer) and self.layer_only)
        self.layer_box.setToolTip(
            "On: this render layer gets its own Post FX, saved AOVs and denoiser. Everything changed in this panel while "
            "it is on is stored as a Render Setup override on this layer only (collection 'bvLayerSettings', also "
            "visible in the Render Setup editor); the farm renders each layer with its own.\n"
            "Off: changes go to the shared settings that every layer without its own uses.\n"
            "Unticking it removes this layer's own settings.")
        if self.layer_only:
            self.layer_box.setStyleSheet("QCheckBox { color: #e8a060; font-weight: bold; }")
        self.layer_box.toggled.connect(self._layer_toggled)
        self.form.addWidget(self.layer_box)

        self.missing = QtWidgets.QLabel("")
        self.missing.setWordWrap(True)
        self.missing.setStyleSheet("color: #e0b050;")
        self.form.addWidget(self.missing)

        self.dn_state = {"on": int(bool(self.denoise_on_cb and self.denoise_on_cb()))}
        g = self._group("Denoiser", self.dn_state,
                        tip="Tick to show the denoised image (same as the toolbar's Denoise button). Pick the denoiser "
                            "and its settings here; the shown image is denoised again at once. AI denoisers take a "
                            "few seconds (the status line says Denoising...).",
                        changed=self._denoise_switched)
        self.dn_box = self.form.itemAt(self.form.count() - 1).widget()
        g.addWidget(QtWidgets.QLabel("Engine"), 0, 0)
        self.denoiser = QtWidgets.QComboBox()
        for value, text in DENOISERS:
            self.denoiser.addItem(text, value)
        node = globals_node()
        if node:
            self.denoiser.setCurrentIndex(max(self.denoiser.findData(cmds.getAttr(node + ".denoiseEngine")), 0))
        self.denoiser.currentIndexChanged.connect(self._denoiser_changed)
        g.addWidget(self.denoiser, 0, 1, 1, 2)
        # The chosen denoiser's own settings (saved on bvRenderGlobals; applied at once).
        self.dn = {"denoiseOIDNQuality": 2, "denoiseNlmLuma": 15.0, "denoiseNlmChroma": 25.0, "denoiseNlmRadius": 5}
        if node:
            for k in self.dn:
                if cmds.attributeQuery(k, node=node, exists=True):
                    self.dn[k] = cmds.getAttr(node + "." + k)
        quality = QtWidgets.QComboBox()
        quality.addItems(["Fast", "Balanced", "High"])
        quality.setCurrentIndex(int(self.dn["denoiseOIDNQuality"]))
        quality.currentIndexChanged.connect(lambda i: self._denoise_setting("denoiseOIDNQuality", i))
        g.addWidget(QtWidgets.QLabel("OIDN Quality"), 1, 0)
        g.addWidget(quality, 1, 1, 1, 2)
        for row, (key, label, lo, hi, dec) in enumerate((("denoiseNlmLuma", "NLM Luma", 0, 50, 1),
                                                          ("denoiseNlmChroma", "NLM Chroma", 0, 50, 1),
                                                          ("denoiseNlmRadius", "NLM Radius", 1, 10, 0)), start=2):
            w = self._slider(g, row, label, self.dn, key, lo, hi, dec,
                             tip="Non-Local Means (as the AE Denoiser effect): noise level to remove / search size")
            w.changed.disconnect()
            w.changed.connect(lambda v, k=key: self._denoise_setting(k, v))

        self.exp_state = {"on": int(s.get("exposureOn", 1))}
        g = self._group("Exposure", self.exp_state, tip="Brighter or darker in stops (untick to compare without)",
                        changed=lambda: (s.__setitem__("exposureOn", self.exp_state["on"]), self._changed()))
        self._slider(g, 0, "Stops", s, "exposure", -5, 5, 2, (-20, 20))

        self._build_grade()

        d = s["diffusion"]
        g = self._group("Holy Diffusion", d, "A lens diffusion filter (Pro-Mist style): light scatters into a halo. "
                                             "Camera Accurate takes the halo's light from the image; Creative "
                                             "Bloom adds a glow of what's above the threshold.")
        self._combo(g, 0, "Mode", [(0, "Camera Accurate"), (1, "Creative Bloom")], d, "mode", numeric=True)
        self._slider(g, 1, "Intensity", d, "intensity", 0, 1, 2, (0, 10))
        self._slider(g, 2, "Radius %", d, "radius", 0.1, 30, 2, (0.1, 100), log=True)
        self._combo(g, 3, "Falloff", [(0, "Gaussian"), (1, "Soft Halo"), (2, "Inverse Square"), (3, "Long Tail"),
                                      (4, "Tight")], d, "falloff", numeric=True)
        self._slider(g, 4, "Threshold", d, "threshold", 0, 10, 2, (0, 1000))
        self._combo(g, 5, "Source", SOURCES, d, "source")

        gl = s["glow"]
        g = self._group("Glow", gl, "What's brighter than the threshold glows (inverse-square falloff).")
        self._slider(g, 0, "Intensity", gl, "intensity", 0, 5, 2, (0, 50))
        self._slider(g, 1, "Radius %", gl, "radius", 0.1, 30, 2, (0.1, 100), log=True)
        self._slider(g, 2, "Threshold", gl, "threshold", 0, 10, 2, (0, 1000))
        self._slider(g, 3, "Softness", gl, "softness", 0, 1)
        g.addWidget(QtWidgets.QLabel("Tint"), 4, 0)
        tint = ColorButton(gl["tint"])
        tint.changed.connect(lambda t=tint: (gl.__setitem__("tint", t.rgb), self._changed()))
        g.addWidget(tint, 4, 1)
        self._combo(g, 5, "Source", SOURCES, gl, "source")

        self._build_lens(s["dof"])

        m = s["motion"]
        g = self._group("Motion Blur (fake, from Motion Vectors)", m,
                        "Each pixel smeared along its motion vector. Fast; overlaps are approximate. Real motion "
                        "blur: Render Settings > Motion Blur.")
        self._slider(g, 0, "Shutter", m, "shutter", 0, 2, 2, (0, 10))
        self._slider(g, 1, "Samples", m, "samples", 2, 64, 0)

        c = s["chroma"]
        g = self._group("Chroma Shift", c, "Lens chromatic aberration: red and blue split towards the edges.")
        self._slider(g, 0, "Pixels", c, "amount", -20, 20, 2, (-200, 200))


        v = s["vignette"]
        g = self._group("Vignette", v, "Darkening towards the corners (negative brightens).")
        self._slider(g, 0, "Amount", v, "amount", -1, 1)
        self._slider(g, 1, "Softness", v, "softness", 0.01, 1)

        # Passes
        box = Section("Passes",
                      "Each pass is a layer of the picture, put together top to bottom. Eye = show only that pass, with "
                      "its settings (blur, tint, amount) applied. Disk = save that pass as an AOV in rendered files. "
                      "Small arrows = move the pass (or an object group) up or down; the order matters for blends other "
                      "than Add. The arrow at the left opens the pass's settings. Blend None = no effect on the picture. "
                      "A greyed name: the shown render doesn't have that pass.")
        vbox = QtWidgets.QVBoxLayout(box.body)
        vbox.setContentsMargins(4, 4, 4, 4)
        vbox.setSpacing(1)
        render_all = QtWidgets.QCheckBox("Render every light pass (dial any live)")
        render_all.setToolTip("On: every light pass is rendered so any of them can be changed live (renders slower). "
                              "Off: only the passes changed here are rendered (faster); change another and render again.")
        render_all.setChecked(bool(int(float(s["renderAll"]))))
        render_all.toggled.connect(lambda on: (s.__setitem__("renderAll", int(on)), self._changed()))
        vbox.addWidget(render_all)
        # Whole-image passes and object groups (the same pass settings for picked objects only), in comp order.
        for kind, what in layout_of(s):
            if kind == "pass":
                p = [q for q in s["passes"] if q["key"] == what][0]
                vbox.addWidget(self._pass_row(p, pass_label(p["key"])))
            else:
                vbox.addWidget(self._group_box([g for g in s["groups"] if g["id"] == what][0]))
        self.form.addWidget(box)
        add_group = QtWidgets.QPushButton("Add Object Group")
        add_group.setToolTip("A group of objects with their own pass settings (blur these three one way, those four "
                             "another). On its objects a group's pass replaces the same pass of the whole image. It joins "
                             "the top of the Passes list; move it with its small arrows.")
        add_group.clicked.connect(self._add_group)
        self.form.addWidget(add_group)

        # Guides: the passes the smart blurs read, to look at.
        gbox = Section("More AOVs",
                       "The passes that don't go into the picture. Eye = look at it in the view (click again for the "
                       "beauty). Normals and Object ID come with every render (the smart blurs, Follow Bumps and the "
                       "object groups read them); the others are made by the next render when their eye is on. Disk = "
                       "save it as an AOV in rendered files.")
        gv = QtWidgets.QVBoxLayout(gbox.body)
        gv.setContentsMargins(4, 4, 4, 4)
        gv.setSpacing(1)
        for key, label, tip in GUIDE_PASSES:
            line = QtWidgets.QHBoxLayout()
            line.setSpacing(4)
            eye = icon_toggle("eye", "Show this pass in the view (click again: the beauty). " + tip)
            eye.toggled.connect(lambda v, k=key: self._solo(k, v))
            self.solo_buttons[key] = eye
            line.addWidget(eye)
            save = self._save_button(key)
            if save:
                line.addWidget(save)
            else:
                line.addSpacing(icon_toggle("save", "").sizeHint().width() + line.spacing())  # (columns line up)
            text = QtWidgets.QLabel(label)
            text.setToolTip(tip)
            line.addWidget(text, 1)
            self.row_names.setdefault(key, []).append((text, label))
            holder = QtWidgets.QWidget()
            holder.setLayout(line)
            line.setContentsMargins(0, 0, 0, 0)
            gv.addWidget(holder)
            extra = self._aov_settings(key)
            if extra is not None:
                extra.setContentsMargins(40, 0, 0, 4)
                gv.addWidget(extra)
        self.form.addWidget(gbox)

        self.form.addStretch(1)

    # --- object groups ---

    def _restructure(self):
        """Rows were added or removed: save, apply and build the panel again."""
        self._timer.stop()
        self._send()
        bar = self.verticalScrollBar()
        at = bar.value()
        self.load()
        QtCore.QTimer.singleShot(0, lambda: bar.setValue(at))

    def _add_group(self):
        used = [g["id"] for g in self.s["groups"]]
        _OPEN["Object Group %d" % (max(used + [0]) + 1)] = True  # a new group opens
        _OPEN["Passes"] = True
        g = {"id": max(used + [0]) + 1, "on": 1, "objects": [], "passes": [new_pass(k) for k in GROUP_START]}
        for p in g["passes"]:
            p["on"] = 1
        self.s["groups"].append(g)
        layout = [item for item in layout_of(self.s) if item != ("group", g["id"])]
        self.s["layout"] = [("group", g["id"])] + layout  # (top of the list; its arrows move it)
        self._restructure()

    def _group_box(self, g):
        title = "Object Group %d" % g["id"]
        tip = ("These objects get the pass settings below instead of the whole-image ones in this list. A pass "
               "left as it is (Add, amount 1, no blur) changes nothing.")
        box = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(box)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(1)
        # The header has a pass row's columns: arrow, box, eye, (no disk), up / down, name.
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(4)
        arrow = QtWidgets.QToolButton()
        arrow.setAutoRaise(True)
        arrow.setCheckable(True)
        arrow.setToolTip("Open or close the group")
        head.addWidget(arrow)
        g.setdefault("on", 1)
        on = QtWidgets.QCheckBox()
        on.setChecked(bool(int(float(g["on"]))))
        on.setToolTip("Use this group (off: its objects get the whole-image passes again)")
        on.toggled.connect(lambda v_: (g.__setitem__("on", int(v_)), self._changed()))
        head.addWidget(on)
        gkey = "group%d" % g["id"]
        alone = icon_toggle("eye", "Show only this group's objects in the view (click again: everything)")
        alone.toggled.connect(lambda on_: self._solo_group(g, None, on_))
        self.solo_buttons[(gkey, None)] = alone
        head.addWidget(alone)
        head.addSpacing(icon_toggle("save", "").sizeHint().width() + head.spacing())  # (a group has nothing to save)
        for step, kind, mtip in ((-1, QtCore.Qt.UpArrow, "Move this group up"), (1, QtCore.Qt.DownArrow, "Move this group down")):
            move = QtWidgets.QToolButton()
            move.setArrowType(kind)
            move.setAutoRaise(True)
            move.setFixedSize(14, 18)
            move.setToolTip(mtip + " in the Passes list (its passes are put on the picture at that point)")
            move.clicked.connect(lambda _c=False, d=step: self._move_item(("group", g["id"]), d))
            head.addWidget(move)
        name = QtWidgets.QLabel("<b>%s</b>" % title)
        name.setToolTip(tip)
        head.addWidget(name, 1)
        outer.addLayout(head)
        body = QtWidgets.QWidget()
        body.setStyleSheet("")
        outer.addWidget(body)

        def show_body(opened):
            _OPEN[title] = opened
            body.setVisible(opened)
            arrow.setArrowType(QtCore.Qt.DownArrow if opened else QtCore.Qt.RightArrow)
        arrow.toggled.connect(show_body)
        arrow.setChecked(bool(_OPEN.get(title, False)))
        show_body(arrow.isChecked())
        v = QtWidgets.QVBoxLayout(body)
        v.setContentsMargins(0, 2, 0, 6)  # (its pass rows start where the list's do: the columns line up)
        v.setSpacing(2)
        names = QtWidgets.QLabel()
        names.setWordWrap(True)

        def show_names():
            names.setText("Objects: " + (", ".join(g["objects"]) if g["objects"] else
                                         "none yet - pick in the image, or add what is selected in Maya"))
        show_names()
        v.addWidget(names)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(4)

        pick_button = QtWidgets.QPushButton("Pick in Image")
        pick_button.setCheckable(True)
        pick_button.setProperty("bvKeepsPicking", True)  # (a click on it isn't "a click elsewhere")
        pick_button.setStyleSheet("QPushButton:checked { background: #b8452f; color: white; }")

        def tint():
            if self.mark_cb and pick_button.isChecked():
                self.mark_cb(list(g["objects"]), False)

        def add_objects(found):
            added = [n for n in found if n and n not in g["objects"]]
            if added:
                g["objects"].extend(added)
                show_names()
                tint()
                self._changed()
            return added

        def pick(on):
            if not self.pick_cb:
                return
            if not on:
                self.pick_cb(None)  # (ends it; ended() below tidies up)
                return

            def picked(x, y, how="only"):
                # click: the group is just that object; Shift-click adds one; Ctrl-click takes one out
                try:
                    name = cmds.bvRenderView(objectAt=(x, y)) or ""
                except RuntimeError:
                    name = ""
                if not name:
                    self.missing.setText("No object there (the background, or nothing rendered yet).")
                    return
                self.missing.setText("")
                before = list(g["objects"])
                if how == "remove":
                    if name in g["objects"]:
                        g["objects"].remove(name)
                elif how == "add":
                    if name not in g["objects"]:
                        g["objects"].append(name)
                else:
                    g["objects"][:] = [name]
                if g["objects"] != before:
                    show_names()
                    tint()
                    self._changed()

            def ended():
                pick_button.blockSignals(True)
                pick_button.setChecked(False)
                pick_button.blockSignals(False)
                if self.mark_cb:
                    self.mark_cb([], False)
            self.pick_cb(picked, True, ended)
            tint()

        def selected():
            # the renderer names objects by their transform (shortest unique path)
            found = []
            for node in cmds.ls(selection=True, long=True) or []:
                shapes = cmds.listRelatives(node, allDescendents=True, type="mesh", fullPath=True) or []
                if cmds.nodeType(node) == "mesh":
                    shapes.append(node)
                for shape in shapes:
                    parent = cmds.listRelatives(shape, parent=True, fullPath=True) or []
                    found += cmds.ls(parent, shortNames=True) or []
            add_objects(list(dict.fromkeys(found)))

        def clear():
            del g["objects"][:]
            show_names()
            tint()
            self._changed()

        def remove():
            self.s["groups"].remove(g)
            self._restructure()

        pick_button.setToolTip("Then, in the render: click = the group is that object, Shift-click adds one, "
                               "Ctrl-click takes one out. The group's objects are tinted while you pick. A click "
                               "anywhere else, or this button again, ends it.")
        pick_button.toggled.connect(pick)
        row.addWidget(pick_button)
        for text, tip, call in (("+ Selected", "Add the objects selected in Maya (groups add every mesh below them)", selected),
                                ("Clear", "Take every object out of the group", clear),
                                ("Delete Group", "Remove this group and its settings", remove)):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(call)
            row.addWidget(b)
        v.addLayout(row)
        for p in g["passes"]:
            v.addWidget(self._pass_row(p, pass_label(p["key"]), group=g))
        more = QtWidgets.QComboBox()
        more.addItem("+  Add a pass to this group...")
        have = [p["key"] for p in g["passes"]]
        for key, label in LIGHT_PASSES + RAW_PASSES + EXTRA_PASSES:
            if key not in have:
                more.addItem(label, key)

        def add_pass(i):
            if i > 0:
                p = new_pass(more.itemData(i))
                p["on"] = 1
                g["passes"].append(p)
                self._restructure()
        more.currentIndexChanged.connect(add_pass)
        v.addWidget(more)
        return box

    def _pass_row(self, p, label, group=None):
        row = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(4)
        arrow = QtWidgets.QToolButton()
        arrow.setArrowType(QtCore.Qt.RightArrow)
        arrow.setAutoRaise(True)
        arrow.setCheckable(True)
        on = QtWidgets.QCheckBox()
        on.setChecked(bool(int(float(p["on"]))))
        on.setToolTip("Use this pass's settings")
        on.toggled.connect(lambda v: (p.__setitem__("on", int(v)), self._changed()))
        solo = icon_toggle("eye", "Show only this pass in the view (click again: the beauty)")
        save = self._save_button(p["key"]) if group is None else None
        if group is None:
            solo.toggled.connect(lambda v, k=p["key"]: self._solo(k, v))
            self.solo_buttons[p["key"]] = solo
        else:
            # a group's row: solo shows this pass on the group's objects only
            solo.setToolTip("Solo: show only this pass, on this group's objects (click again: the beauty)")
            solo.toggled.connect(lambda v, k=p["key"]: self._solo_group(group, k, v))
            self.solo_buttons[("group%d" % group["id"], p["key"])] = solo
        name = QtWidgets.QLabel(label)
        name.setFixedWidth(NAME_WIDTH)
        if group is None:
            self.row_names.setdefault(p["key"], []).append((name, label))
        blend = QtWidgets.QComboBox()
        blend.addItems(BLEND_LABELS)
        blend.setFixedWidth(BLEND_WIDTH)
        blend.setCurrentIndex(BLENDS.index(p["blend"]) if p["blend"] in BLENDS else 0)
        blend.currentIndexChanged.connect(lambda i: (p.__setitem__("blend", BLENDS[i]), self._changed()))
        amount = SliderField(p["amount"], 0, 3, 2, (0, 50), tip="Amount (opacity; past 1 boosts)")
        amount.changed.connect(lambda v: (p.__setitem__("amount", v), self._changed()))
        for w in (arrow, on, solo, save):
            if w is not None:
                head.addWidget(w)
        if group is None:
            for step, kind, tip in ((-1, QtCore.Qt.UpArrow, "Move this pass up"), (1, QtCore.Qt.DownArrow, "Move this pass down")):
                move = QtWidgets.QToolButton()
                move.setArrowType(kind)
                move.setAutoRaise(True)
                move.setFixedSize(14, 18)
                move.setToolTip(tip + " (passes are put together top to bottom; the order matters for blends other "
                                      "than Add)")
                move.clicked.connect(lambda _c=False, d=step: self._move_item(("pass", p["key"]), d))
                head.addWidget(move)
        if group is not None:
            # (no disk or move arrows on a group's rows: the same room left empty, so the columns line up)
            head.addSpacing(icon_toggle("save", "").sizeHint().width() + 2 * 14 + 3 * head.spacing())
        head.addWidget(name)
        head.addWidget(blend)
        head.addWidget(amount, 1)
        if group is not None:
            gone = QtWidgets.QToolButton()
            gone.setText("x")
            gone.setAutoRaise(True)
            gone.setToolTip("Remove this pass from the group")
            gone.clicked.connect(lambda: (group["passes"].remove(p), self._restructure()))
            head.addWidget(gone)
        lay.addLayout(head)
        details = QtWidgets.QWidget()
        details.setVisible(False)
        grid = QtWidgets.QGridLayout(details)
        grid.setContentsMargins(28, 0, 0, 4)
        grid.setColumnStretch(1, 1)
        edge = QtWidgets.QCheckBox("Edge Aware")
        edge.setToolTip("Blurs stop at other objects, different normals (bump detail stays) and depth jumps")
        edge.setChecked(bool(int(float(p["edgeAware"]))))
        edge.toggled.connect(lambda v: (p.__setitem__("edgeAware", int(v)), self._changed()))
        grid.addWidget(edge, 0, 1)
        self._slider(grid, 1, "Blur px", p, "blur", 0, 50, 1, (0, 500))
        r = 2
        if p["key"] in DEPTH_BLUR:
            self._slider(grid, r, "Depth Blur", p, "depthBlur", 0, 50, 1, (0, 500), tip="More blur further from the camera")
            r += 1
        else:
            p["depthBlur"] = 0  # (no such control on this pass: an old saved value mustn't act unseen)
        if p["key"] in KEEP_HIGHLIGHTS:
            self._slider(grid, r, "Keep Highlights", p, "highlights", 0, 3, 2, (0, 8),
                         tip="A blur averages a highlight down and its middle goes dull. This lets the bright parts count "
                             "for more in the blur (as a lens blurs light before it clips), so the middle of a blurred "
                             "highlight stays hot and blows out. 0 = plain blur; 1 is a good start. Only does something "
                             "with a blur.")
            r += 1
        else:
            p["highlights"] = 0
        if p["key"] == "depth":
            name.setToolTip("The Depth pass as a layer, x Tint. Blend None (the start) leaves the picture alone. Screen "
                            "with a pale tint = fog; Multiply with Depth Mode Z Normalized Inverted = darker with "
                            "distance. Its range and direction are the Depth AOV's settings below (AOV Settings). Move it "
                            "with the small arrows to put it over or under other passes.")
        if p["key"] == "refractions":
            self._slider(grid, r, "Distance Blur", p, "distanceBlur", 0, 50, 1, (0, 500),
                         tip="More blur the further behind the glass the thing you see is (the Refraction Depth guide)")
            r += 1
        if p["key"] in ("reflections", "specular_lighting"):
            p.setdefault("holdStrength", 0)
            self._slider(grid, r, "Hold Strength", p, "holdStrength", 0, 3, 2, (0, 8),
                         tip="In the blur, surfaces that reflect strongly (white in the Reflection Strength guide) count "
                             "for more: a strong reflection spreads over its weaker surroundings and stays as strong as "
                             "it was, instead of being averaged down. 0 = plain blur. Only does something with a blur.")
            r += 1
            p.setdefault("spread", 0)
            self._slider(grid, r, "Spread px", p, "spread", 0, 50, 1, (0, 256),
                         tip="Pushes the bright light outward at full strength, fading over this many pixels. The "
                             "highlight itself stays crisp (Blur softens it instead). With Follow Bumps the spread "
                             "stays off the hollows of the bumps, so it lands on the bump tops only.")
            r += 1
        if p["key"] in ("reflections", "specular_lighting"):
            self._slider(grid, r, "Follow Bumps", p, "bumpFollow", 0, 3, 2, (0, 20),
                         tip="Brighter on the tops of the bumps, darker in the hollows, and Spread kept off the "
                             "hollows. Reads the bumps alone: Normals minus Normals (No Bump), which is rendered for "
                             "it, so bevels and edges between objects don't count")
            r += 1
        if p["key"] == "sss_scatter":
            name.setToolTip("Only what subsurface scattering adds over a plain matte surface: the light bleeding "
                            "through thin parts and into shadows. Amount 0 removes it, past 1 boosts it; blur and "
                            "tint change just that light. (The SSS pass above stays the whole thing.)")
        if p["key"] == "refractions":
            self._slider(grid, r, "Bend Blur", p, "bendBlur", 0, 2, 2, (0, 10),
                         tip="Smears the refraction along the way the glass bends the picture (the Refraction Direction "
                             "guide), like rough glass: 1 = a smear as long as the bend itself. Stays inside the object")
            r += 1
        if p["key"] == "refractions":
            self._slider(grid, r, "Dispersion px", p, "dispersion", -20, 20, 2, (-200, 200),
                         tip="Red and blue split by how deep the light went into the object (stays inside it)")
            r += 1
        self._slider(grid, r, "Chroma px", p, "chroma", -10, 10, 2, (-100, 100), tip="Lens red/blue split towards the edges")
        grid.addWidget(QtWidgets.QLabel("Tint"), r + 1, 0)
        tint = ColorButton(p["tint"])
        tint.changed.connect(lambda t=tint: (p.__setitem__("tint", t.rgb), self._changed()))
        grid.addWidget(tint, r + 1, 1)
        extra = self._aov_settings(p["key"]) if group is None else None
        if extra is not None:
            grid.addWidget(extra, r + 2, 0, 1, 3)
        lay.addWidget(details)
        arrow.toggled.connect(lambda v: (details.setVisible(v), arrow.setArrowType(
            QtCore.Qt.DownArrow if v else QtCore.Qt.RightArrow)))
        return row

    def _build_lens(self, f):
        g = self._group("Lens Blur (fake, from Depth)", f,
                        "Depth of field in post from the Depth pass, with bokeh. Focus: drag, pick a point in the "
                        "image, or follow an object (per frame in batch renders). Fast; edges are approximate. For "
                        "the real thing use the camera's Depth of Field.")
        self.focus_slider = self._slider(g, 0, "Focus cm", f, "focus", 1, 10000, 1, (0.1, 1e6), log=True,
                                         tip="Distance from the camera along its view")
        pick = QtWidgets.QPushButton("Pick in image")
        pick.setToolTip("Click a point in the image: focus there (its depth)")
        pick.clicked.connect(self._pick_focus)
        g.addWidget(pick, 1, 1)
        g.addWidget(QtWidgets.QLabel("Focus object"), 2, 0)
        obj = QtWidgets.QLineEdit("" if f["focusObject"] in ("-", "") else f["focusObject"])
        obj.setPlaceholderText("none: the Focus value")
        obj.setToolTip("Follow this object (its distance along the camera's view, each frame)")
        obj.editingFinished.connect(lambda: (f.__setitem__("focusObject", obj.text().strip() or "-"), self._changed()))
        g.addWidget(obj, 2, 1)
        use = QtWidgets.QPushButton("Use selected")
        use.clicked.connect(lambda: self._use_selected(obj, f))
        g.addWidget(use, 2, 2)
        self._slider(g, 3, "Strength", f, "strength", 0, 50, 1, (0, 1000), tip="Blur (px) of something twice as far as the focus")
        self._slider(g, 4, "Max Blur px", f, "maxBlur", 0, 100, 1, (0, 1000))
        self._slider(g, 5, "Blades", f, "blades", 0, 12, 0, tip="Bokeh shape: 0 round, else that many sides")
        self._slider(g, 6, "Rotation", f, "rotation", 0, 360, 0)
        self._slider(g, 7, "Bokeh Boost", f, "boost", 0, 10, 2, (0, 100), tip="Bright spots bloom into visible bokeh")
        self._slider(g, 8, "Boost Threshold", f, "boostThreshold", 0, 10, 2, (0, 1000))

    def _build_grade(self):
        gr = self.s["grade"]
        g = self._group("Grade", gr, "Colour grading of the whole image (after the effects). Levels and the curve work "
                                     "on display values.")
        self._slider(g, 0, "Temperature", gr, "temperature", -100, 100, 0, tip="Warmer (+) / cooler (-)")
        self._slider(g, 1, "Tint", gr, "tint", -100, 100, 0, tip="Magenta (+) / green (-)")
        self._slider(g, 2, "Contrast", gr, "contrast", 0, 2)
        self._slider(g, 3, "Saturation", gr, "saturation", 0, 2, 2, (0, 5))
        self._slider(g, 4, "Highlights", gr, "highlights", -2, 2, 2, tip="Stops on the bright parts")
        self._slider(g, 5, "Shadows", gr, "shadows", -2, 2, 2, tip="Stops on the dark parts")
        lv = self.s["levels"]
        g.addWidget(QtWidgets.QLabel("<b>Levels</b>"), 6, 0)
        self._slider(g, 7, "In Black", lv, "inBlack", 0, 0.5, 3)
        self._slider(g, 8, "In White", lv, "inWhite", 0.5, 1.5, 3)
        self._slider(g, 9, "Gamma", lv, "gamma", 0.2, 3, 2)
        self._slider(g, 10, "Out Black", lv, "outBlack", 0, 0.5, 3)
        self._slider(g, 11, "Out White", lv, "outWhite", 0.5, 1.5, 3)
        g.addWidget(QtWidgets.QLabel("<b>Curve</b>"), 12, 0)
        curve = CurveEditor(self.s["curve"])
        curve.setToolTip("Drag points; double-click adds one, right-click removes it.")
        curve.changed.connect(lambda pts: (self.s.__setitem__("curve", pts), self._changed()))
        g.addWidget(curve, 13, 0, 1, 3)
        reset = QtWidgets.QPushButton("Straight")
        reset.clicked.connect(curve.reset)
        g.addWidget(reset, 12, 2)

    # --- actions ---

    def _solo(self, key, on):
        if self._loading:
            return
        for k, b in self.solo_buttons.items():
            if k != key and b.isChecked():
                b.blockSignals(True)
                b.setChecked(False)
                b.blockSignals(False)
        self.solo_key = key if on else None
        # A pass the shown render doesn't have is not rendered for it (that would restart a slow render on every
        # click): its name says so. The pass being looked at is made by the next render the user starts
        # (for looking only: not saved in the scene, not in batch renders).
        try:
            need = "normals_smooth" if key == "bump_relief" else key
            if on and need not in self.rendered and need not in self.empty and need != "depth" and need not in FREE_GUIDES:
                cmds.optionVar(stringValue=(VIEW_AOVS, need))
            else:
                cmds.optionVar(remove=VIEW_AOVS)
        except Exception:  # noqa: BLE001
            pass
        if self.mark_cb:
            self.mark_cb([], False)  # (a group's solo showed its objects alone)
        if self.solo_cb:
            self.solo_cb(self.solo_key)

    def _solo_group(self, group, key, on):
        """A group's S buttons: its objects alone in the view, showing one pass (key) or the beauty (None)."""
        if self._loading:
            return
        mine = ("group%d" % group["id"], key)
        for k, b in self.solo_buttons.items():
            if k != mine and b.isChecked():
                b.blockSignals(True)
                b.setChecked(False)
                b.blockSignals(False)
        self.solo_key = key if on else None
        if self.solo_cb:
            self.solo_cb(self.solo_key)
        if self.mark_cb:
            self.mark_cb(list(group["objects"]) if on else [], on)

    def _pick_focus(self):
        if not self.pick_cb:
            return

        def picked(x, y):
            try:
                v = cmds.bvRenderView(aovPixel=("depth", x, y))
            except RuntimeError:
                v = None
            if v and v[0] > 0:
                self.s["dof"]["focus"] = float(v[0])
                self.s["dof"]["focusObject"] = "-"
                self.focus_slider.set_value(v[0])
                self._changed()
            else:
                self.missing.setText("No depth there (render with the Depth pass: turn Lens Blur on and render).")
        self.pick_cb(picked)

    def _use_selected(self, field, f):
        sel = cmds.ls(selection=True, transforms=True) or cmds.ls(selection=True)
        if sel:
            field.setText(sel[0])
            f["focusObject"] = sel[0]
            self._changed()

    def _update_focus_object(self):
        """Following an object: its distance along the view now (batch renders do it per frame)."""
        f = self.s["dof"]
        name = f.get("focusObject") or "-"
        if name == "-" or not cmds.objExists(name):
            return
        cam = self.camera_cb() if self.camera_cb else ""
        if not cam or not cmds.objExists(cam):
            return
        cam_xf = cam if cmds.nodeType(cam) != "camera" else (cmds.listRelatives(cam, parent=True) or [cam])[0]
        m = cmds.xform(cam_xf, q=True, ws=True, matrix=True)
        pos = m[12:15]
        fwd = [-m[8], -m[9], -m[10]]
        p = cmds.xform(name, q=True, ws=True, rotatePivot=True)
        d = sum((p[k] - pos[k]) * fwd[k] for k in range(3)) / max(sum(v * v for v in fwd) ** 0.5, 1e-6)
        if d > 0:
            f["focus"] = d
            self.focus_slider.set_value(d)

    def _reset(self):
        self._set("postFx", text_of(default_settings()))
        self.load()
        self._send()

    def set_rendered(self, keys, empty=(), any_render=True):
        """The window: which passes the shown render has, and which nothing in the scene can make."""
        state = (set(keys), set(empty), bool(any_render))
        if state == (self.rendered, self.empty, self.any_render):
            return
        self.rendered, self.empty, self.any_render = state
        self._show_states()

    def _show_states(self):
        """Pass names say when the shown render doesn't have them."""
        for key, labels in self.row_names.items():
            note = ""
            if key == "bump_relief":
                key = "normals_smooth"
            if self.any_render and key not in self.rendered and key != "depth" and key not in FREE_GUIDES:
                note = "not in scene" if key in self.empty else "not rendered"
            for label, name in labels:
                try:
                    label.setText(name + ("  - " + note if note else ""))
                    label.setStyleSheet("color: #8a8a8a; font-style: italic;" if note else "")
                    if note:
                        label.setToolTip("Nothing in this scene makes this pass." if note == "not in scene" else
                                         "The shown render doesn't have this pass. Click its eye and render again to "
                                         "see it, or tick its disk to save it with every render.")
                except RuntimeError:
                    pass  # (the row was rebuilt)

    def _move_item(self, item, step):
        """A pass or an object group up or down the Passes list."""
        layout = layout_of(self.s)
        if item not in layout:
            return
        i = layout.index(item)
        j = i + step
        if 0 <= j < len(layout):
            layout[i], layout[j] = layout[j], layout[i]
            self.s["layout"] = layout
            self._restructure()

    def _sync_depth(self):
        """The Depth layer follows the Depth AOV's settings (mode Z: the layer finds its own range)."""
        node = globals_node()
        if not node or not cmds.attributeQuery("depthMode", node=node, exists=True):
            return
        try:
            mode = int(cmds.getAttr(node + ".depthMode"))
            lo, hi = cmds.getAttr(node + ".depthMinDepth"), cmds.getAttr(node + ".depthMaxDepth")
            if cmds.getAttr(node + ".depthUseCameraNearFar"):
                cam = self.camera_cb() if self.camera_cb else ""
                if cam:
                    lo, hi = cmds.getAttr(cam + ".nearClipPlane"), cmds.getAttr(cam + ".farClipPlane")
            black = int(bool(cmds.getAttr(node + ".depthSetEnvironmentRaysToBlack")))
        except Exception:  # noqa: BLE001
            return
        rows = list(self.s["passes"]) + [p for g in self.s.get("groups", []) for p in g["passes"]]
        for p in rows:
            if p["key"] == "depth":
                p.update(depthNear=lo if mode else 0, depthFar=hi if mode else 0, invert=int(mode == 2), envBlack=black)

    def _aov_settings(self, key):
        """The render-side settings of a pass (Render Settings attributes), or None when it has none."""
        node = globals_node()
        specs = {
            "depth": [("depthMode", "Depth Mode", "enum", ["Z (cm)", "Z Normalized", "Z Normalized Inverted"]),
                      ("depthUseCameraNearFar", "Use Camera Near/Far", "bool", None),
                      ("depthMinDepth", "Min Depth", "float", (0, 1000, 3, (0, 1e7))),
                      ("depthMaxDepth", "Max Depth", "float", (0, 10000, 3, (0, 1e7))),
                      ("depthSetEnvironmentRaysToBlack", "Set Environment Rays to Black", "bool", None)],
            "ao": [("aoSpread", "Spread", "float", (0, 1, 2, None)),
                   ("aoFallOff", "Fall Off", "float", (0, 4, 2, (0, 100))),
                   ("aoMaxDistance", "Max Distance cm", "float", (0, 100, 2, (0, 1e6)))],
            "motion_vectors": [("motionOutputRawVectors", "Output Raw Vectors", "bool", None),
                               ("motionMaxMotionInPixels", "Max Motion in Pixels", "float", (1, 64, 0, (1, 4096)))],
        }.get(key)
        if not specs or not node or not cmds.attributeQuery(specs[0][0], node=node, exists=True):
            return None
        live = key == "depth"
        holder = QtWidgets.QWidget()
        fold = QtWidgets.QVBoxLayout(holder)
        fold.setContentsMargins(0, 2, 0, 0)
        fold.setSpacing(0)
        opener = QtWidgets.QToolButton()
        opener.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        opener.setText("AOV Settings")
        opener.setCheckable(True)
        opener.setAutoRaise(True)
        opener.setStyleSheet("QToolButton { font-weight: bold; border: none; padding: 2px; }")
        fold.addWidget(opener)
        inner = QtWidgets.QWidget()
        fold.addWidget(inner)
        open_key = "AOV Settings " + key

        def show_inner(opened):
            _OPEN[open_key] = opened
            inner.setVisible(opened)
            opener.setArrowType(QtCore.Qt.DownArrow if opened else QtCore.Qt.RightArrow)
        opener.toggled.connect(show_inner)
        opener.setChecked(bool(_OPEN.get(open_key, False)))
        show_inner(opener.isChecked())
        grid = QtWidgets.QGridLayout(inner)
        grid.setContentsMargins(18, 2, 0, 4)
        grid.setColumnStretch(1, 1)
        title = QtWidgets.QLabel("The layer here follows at once; saved files on the next render." if live else
                                 "Render again to see a change.")
        title.setStyleSheet("color: #9a9a9a; font-style: italic;")
        opener.setToolTip("How the renderer makes this pass (the same for every object group). Also in Render Settings > "
                          "AOV.")
        title.setToolTip("How the renderer makes this pass (the same for every object group). Also in Render Settings > AOV."
                         + (" Depth Mode Z saves real distances in cm; the layer here then finds its own range. "
                            "Redshift's Filter (Min / Max Depth, Centre Sample) is not built: depth is the average over "
                            "the pixel." if live else ""))
        grid.addWidget(title, 0, 0, 1, 3)

        def changed(attr, value):
            if self._loading:
                return
            self._set(attr, value)
            if live:
                self._changed()

        for row, (attr, label, kind, more) in enumerate(specs, start=1):
            value = cmds.getAttr(node + "." + attr)
            if kind == "bool":
                box = QtWidgets.QCheckBox(label)
                box.setChecked(bool(value))
                box.toggled.connect(lambda v, a=attr: changed(a, bool(v)))
                grid.addWidget(box, row, 1, 1, 2)
            elif kind == "enum":
                grid.addWidget(QtWidgets.QLabel(label), row, 0)
                combo = QtWidgets.QComboBox()
                combo.addItems(more)
                combo.setCurrentIndex(int(value))
                combo.currentIndexChanged.connect(lambda i, a=attr: changed(a, int(i)))
                grid.addWidget(combo, row, 1, 1, 2)
            else:
                lo, hi, decimals, hard = more
                grid.addWidget(QtWidgets.QLabel(label), row, 0)
                w = SliderField(float(value), lo, hi, decimals, hard)
                w.changed.connect(lambda v, a=attr, d=decimals: changed(a, int(round(v)) if d == 0 else float(v)))
                grid.addWidget(w, row, 1, 1, 2)
        return holder

    def _save_button(self, key):
        """The disk button of a pass: save it as an AOV in rendered files (Render Settings' aov_<key>)."""
        node = globals_node()
        attr = "aov_" + key
        if not node or not cmds.attributeQuery(attr, node=node, exists=True):
            return None
        b = icon_toggle("save", "Save this pass as an AOV when the image is saved (batch and farm renders). The same "
                                "switch as Render Settings > AOV.", "#2f8f8a")
        b.setChecked(bool(cmds.getAttr(node + "." + attr)))
        b.toggled.connect(lambda on, a=attr: self._save_toggled(a, on))
        return b

    def _save_toggled(self, attr, on):
        if self._loading:
            return
        self._set(attr, bool(on))
        node = globals_node()
        if on and node and cmds.getAttr(node + ".aovGlobalEnableMode") == 0:
            self._set("aovGlobalEnableMode", 1)  # (AOVs were switched off as a whole)

    def _denoiser_changed(self, _i):
        """Another denoiser: saved, and the shown render denoised again with it (Denoise turns on)."""
        self._set("denoiseEngine", self.denoiser.currentData())
        self._redenoise()

    def _denoise_setting(self, key, value):
        self.dn[key] = value
        self._set(key, int(round(value)) if key in ("denoiseOIDNQuality", "denoiseNlmRadius") else value)
        self._redenoise()

    def _denoise_switched(self):
        """The Denoiser section's box: Denoise on / off (the window's toolbar button follows)."""
        if self.set_denoise_cb:
            self.set_denoise_cb(bool(self.dn_state["on"]))

    def set_denoise_checked(self, on):
        """The window's Denoise button changed: the box follows (without calling back)."""
        box = getattr(self, "dn_box", None)
        if box is None or not hasattr(box, "on"):
            return
        self.dn_state["on"] = int(bool(on))
        box.on.blockSignals(True)
        box.on.setChecked(bool(on))
        box.on.blockSignals(False)

    def _redenoise(self):
        try:
            cmds.bvRenderView(denoiseEngine=self.denoiser.currentData())
        except RuntimeError:
            pass
        if self.on_denoise:
            self.on_denoise()

    def show_missing(self, missing):
        self.missing.setText(("Render again to make these passes: " + ", ".join(missing)) if missing else "")
