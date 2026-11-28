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
"""

import maya.cmds as cmds
from PySide6 import QtCore, QtGui, QtWidgets

from brianvision.color_picker import pick_color, to_display

LIGHT_PASSES = [("diffuse_lighting", "Diffuse Lighting"), ("gi", "GI"), ("specular_lighting", "Specular Lighting"),
                ("reflections", "Reflections"), ("refractions", "Refractions"), ("sss", "SSS"),
                ("emission", "Emission"), ("background", "Background"), ("volume", "Volume")]
# Parts of a light pass, taken out of the picture and put back changed.
RAW_PASSES = [("sss_scatter", "SSS Scatter")]
EXTRA_PASSES = [("diffuse_filter", "Diffuse Filter (colour)"), ("ao", "Ambient Occlusion")]
# What a new object group starts with.
GROUP_START = ["reflections", "refractions", "sss"]


def new_pass(key):
    extra = key in [k for k, _ in EXTRA_PASSES]
    return {"key": key, "on": 0 if extra else 1, "blend": "softlight" if extra else "add", "amount": 0.5 if extra else 1.0,
            "blur": 0, "depthBlur": 0, "chroma": 0, "edgeAware": 1, "distanceBlur": 0, "dispersion": 0, "bendBlur": 0,
            "bumpFollow": 0, "highlights": 0, "holdStrength": 0, "tint": [1, 1, 1]}


def pass_label(key):
    return dict(LIGHT_PASSES + RAW_PASSES + EXTRA_PASSES).get(key, key)
# Guide passes: what the edge-aware blur, distance blur and dispersion read. Only to look at.
GUIDE_PASSES = [("normals", "Normals", "Surface direction, bump included (what keeps bump detail in an edge-aware blur)"),
                ("depth", "Depth", "Distance from the camera: black near, white far (lens blur, depth blur)"),
                ("object_id", "Object ID", "One flat colour per object (blurs stop at these edges)"),
                ("refl_strength", "Reflection Strength", "How strongly each surface reflects towards the camera: black = matte, "
                                                         "white = a mirror; brighter at glancing edges. Not what is reflected. "
                                                         "(Hold Strength on reflections)"),
                ("refr_depth", "Refraction Depth", "How far behind the glass surface the thing you see through it is: black right "
                                                   "behind, white the farthest in the picture (Distance Blur and Dispersion on "
                                                   "refractions)"),
                ("refr_vector", "Refraction Direction", "Which way glass bends the picture, like a normal map: grey = straight "
                                                        "through, red / green = what you see sits further right / up than it "
                                                        "would without the glass. The readout gives the shift in pixels.")]
BLENDS = ["add", "screen", "multiply", "softlight", "overlay", "normal"]
BLEND_LABELS = ["Add", "Screen", "Multiply", "Soft Light", "Overlay", "Normal"]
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
    s = {"post": 1, "exposure": 0.0, "passes": [], "groups": [], "renderAll": 1, "guides": 1,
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


def parse(text):
    s = default_settings()
    if not text or not text.strip():
        return s  # never set up: on (the Render View renders every light pass for it; batch leaves it off)
    seen = {}
    seen_guides = False
    for line in text.splitlines():
        t = line.split()
        if not t:
            continue
        what = t[0]
        if what in ("post", "exposure", "guides") and len(t) > 1:
            s[what] = float(t[1]) if what == "exposure" else int(float(t[1]))
            seen_guides = seen_guides or what == "guides"
            continue
        if what == "curve":
            s["curve"] = [float(v) for v in t[1:]]
            continue
        if what == "group" and len(t) > 1:
            s["groups"].append({"id": int(float(t[1])), "objects": t[2:], "passes": []})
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
                    g["passes"].append(p)
        elif what == "pass" and key:
            seen[key] = kv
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
    if not seen_guides:
        s["guides"] = 0  # saved before guides existed: off, as the renderer reads it
    return s


def text_of(s):
    lines = ["post %d" % int(s["post"]), "exposure %g" % s["exposure"]]
    def pass_line(p, group):
        return ("pass %s group %d on %d blend %s amount %g blur %g depthBlur %g chroma %g edgeAware %d distanceBlur %g "
                "dispersion %g bendBlur %g bumpFollow %g highlights %g holdStrength %g tint %g %g %g" % (
                    p["key"], group, int(float(p["on"])), p["blend"], p["amount"], p["blur"], p["depthBlur"], p["chroma"],
                    int(float(p["edgeAware"])), p["distanceBlur"], p["dispersion"], p["bendBlur"], p["bumpFollow"],
                    p["highlights"], p.get("holdStrength", 0), *p["tint"]))
    for p in s["passes"]:
        lines.append(pass_line(p, 0))
    for g in s.get("groups", []):
        lines.append("group %d %s" % (g["id"], " ".join(g["objects"])))
        for p in g["passes"]:
            lines.append(pass_line(p, g["id"]))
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
                 parent=None):
        super().__init__(parent)
        self.mark_cb = mark  # the window: mark(names, alone) tints objects in the view or shows them alone
        self.rerender_cb = rerender  # the window: render again (a pass that wasn't rendered was asked for)
        self.apply, self.solo_cb, self.pick_cb, self.camera_cb = apply, solo, pick_focus, camera
        self.on_denoise = on_denoise  # the window: show the denoised image
        self.setWidgetResizable(True)
        self.setMinimumWidth(380)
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
        self._loading = True
        while self.form.count():
            item = self.form.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.solo_buttons = {}
        self._build()
        self._loading = False

    def _changed(self):
        if not self._loading:
            self._timer.start()

    def _send(self):
        self._update_focus_object()
        text = text_of(self.s)
        node = globals_node()
        if node:
            cmds.setAttr(node + ".postFx", text, type="string")
        self.apply(text)

    def _group(self, title, data=None, tip="", collapsed=False):
        box = Section(title, tip, data, self._changed)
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

        self.missing = QtWidgets.QLabel("")
        self.missing.setWordWrap(True)
        self.missing.setStyleSheet("color: #e0b050;")
        self.form.addWidget(self.missing)

        g = self._group("Denoiser", tip="Which denoiser the Denoise button uses (Render Settings > Denoising)")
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

        g = self._group("Exposure")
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
        box = Section("Passes (whole image)",
                      "Each light pass is a layer of the beauty, for every object not in an Object Group. S = solo "
                      "(show only that pass). The arrow opens Blur / Depth Blur (more blur further away: fake glossy "
                      "blur) / Chroma / Tint.")
        vbox = QtWidgets.QVBoxLayout(box.body)
        vbox.setContentsMargins(4, 4, 4, 4)
        vbox.setSpacing(1)
        render_all = QtWidgets.QCheckBox("Render every light pass (dial any live)")
        render_all.setToolTip("On: every light pass is rendered so any of them can be changed live (renders slower). "
                              "Off: only the passes changed here are rendered (faster); change another and render again.")
        render_all.setChecked(bool(int(float(s["renderAll"]))))
        render_all.toggled.connect(lambda on: (s.__setitem__("renderAll", int(on)), self._changed()))
        vbox.addWidget(render_all)
        for p in s["passes"]:
            vbox.addWidget(self._pass_row(p, pass_label(p["key"])))
        passes_box = box  # (goes below the groups)

        # Object groups: the same pass settings for picked objects only.
        for g in s["groups"]:
            self.form.addWidget(self._group_box(g))
        add_group = QtWidgets.QPushButton("+  Add Object Group")
        add_group.setToolTip("A group of objects with their own pass settings (blur these three one way, those four "
                             "another). On its objects a group's pass replaces the same pass in the list above.")
        add_group.clicked.connect(self._add_group)
        self.form.addWidget(add_group)
        self.form.addWidget(passes_box)

        # Guides: the passes the smart blurs read, to look at.
        gbox = Section("Guides (view only)",
                       "What the edge-aware blur, Distance Blur and Dispersion read. Click one to see it in the view; "
                       "click again for the beauty. They don't change the picture.")
        gv = QtWidgets.QVBoxLayout(gbox.body)
        gv.setContentsMargins(4, 4, 4, 4)
        gv.setSpacing(2)
        self.guides_box = QtWidgets.QCheckBox("Render the guide passes")
        self.guides_box.setToolTip("On: normals, depth, object ID and the two ray-distance passes are rendered with every "
                                   "Render View render so they can be looked at. Off: a little faster.")
        self.guides_box.setChecked(bool(int(float(s.get("guides", 0)))))
        self.guides_box.toggled.connect(lambda on: (s.__setitem__("guides", int(on)), self._changed()))
        gv.addWidget(self.guides_box)
        for key, label, tip in GUIDE_PASSES:
            b = QtWidgets.QToolButton()
            b.setText(label)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            b.setStyleSheet("QToolButton:checked { background: #b8452f; color: white; }")
            b.toggled.connect(lambda v, k=key: self._solo(k, v))
            self.solo_buttons[key] = b
            gv.addWidget(b)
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
        g = {"id": max(used + [0]) + 1, "objects": [], "passes": [new_pass(k) for k in GROUP_START]}
        for p in g["passes"]:
            p["on"] = 1
        self.s["groups"].append(g)
        self._restructure()

    def _group_box(self, g):
        box = Section("Object Group %d" % g["id"],
                      "These objects get the pass settings below instead of the ones in Passes (whole image). A pass "
                      "left as it is (Add, amount 1, no blur) changes nothing.")
        v = QtWidgets.QVBoxLayout(box.body)
        gkey = "group%d" % g["id"]
        alone = QtWidgets.QToolButton()
        alone.setText("S")
        alone.setCheckable(True)
        alone.setToolTip("Solo: show only this group's objects in the view (click again: everything)")
        alone.setStyleSheet("QToolButton:checked { background: #b8452f; color: white; }")
        alone.toggled.connect(lambda on: self._solo_group(g, None, on))
        self.solo_buttons[(gkey, None)] = alone
        box.head.insertWidget(0, alone)
        v.setContentsMargins(4, 4, 4, 4)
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
        solo = QtWidgets.QToolButton()
        solo.setText("S")
        solo.setCheckable(True)
        solo.setToolTip("Solo: show only this pass in the view (click again: the beauty)")
        solo.setStyleSheet("QToolButton:checked { background: #b8452f; color: white; }")
        if group is None:
            solo.toggled.connect(lambda v, k=p["key"]: self._solo(k, v))
            self.solo_buttons[p["key"]] = solo
        else:
            # a group's row: solo shows this pass on the group's objects only
            solo.setToolTip("Solo: show only this pass, on this group's objects (click again: the beauty)")
            solo.toggled.connect(lambda v, k=p["key"]: self._solo_group(group, k, v))
            self.solo_buttons[("group%d" % group["id"], p["key"])] = solo
        name = QtWidgets.QLabel(label)
        name.setMinimumWidth(110)
        blend = QtWidgets.QComboBox()
        blend.addItems(BLEND_LABELS)
        blend.setCurrentIndex(BLENDS.index(p["blend"]) if p["blend"] in BLENDS else 0)
        blend.currentIndexChanged.connect(lambda i: (p.__setitem__("blend", BLENDS[i]), self._changed()))
        amount = SliderField(p["amount"], 0, 3, 2, (0, 50), tip="Amount (opacity; past 1 boosts)")
        amount.changed.connect(lambda v: (p.__setitem__("amount", v), self._changed()))
        for w in (arrow, on, solo, name, blend):
            head.addWidget(w)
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
        self._slider(grid, 2, "Depth Blur", p, "depthBlur", 0, 50, 1, (0, 500), tip="More blur further from the camera")
        self._slider(grid, 3, "Keep Highlights", p, "highlights", 0, 3, 2, (0, 8),
                     tip="A blur averages a highlight down and its middle goes dull. This lets the bright parts count for "
                         "more in the blur (as a lens blurs light before it clips), so the middle of a blurred highlight "
                         "stays hot and blows out. 0 = plain blur; 1 is a good start. Only does something with a blur.")
        r = 4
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
        if p["key"] in ("reflections", "specular_lighting"):
            self._slider(grid, r, "Follow Bumps", p, "bumpFollow", 0, 3, 2, (0, 20),
                         tip="A blurred reflection keeps the surface's relief: brighter on the tops of bumps and outward "
                             "curves of the mesh, darker in the hollows. Read from the normals (no AO pass needed)")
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
        if on and key in [k for k, _, _ in GUIDE_PASSES] and not int(float(self.s.get("guides", 0))):
            # Not rendered yet: switch the guides on, save, and render again.
            self.s["guides"] = 1
            self.guides_box.blockSignals(True)
            self.guides_box.setChecked(True)
            self.guides_box.blockSignals(False)
            self._timer.stop()
            self._send()
            if self.rerender_cb:
                self.rerender_cb()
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
        node = globals_node()
        if node:
            cmds.setAttr(node + ".postFx", text_of(default_settings()), type="string")
        self.load()
        self._send()

    def _denoiser_changed(self, _i):
        """Another denoiser: saved, and the shown render denoised again with it (Denoise turns on)."""
        node = globals_node()
        if node:
            cmds.setAttr(node + ".denoiseEngine", self.denoiser.currentData())
        self._redenoise()

    def _denoise_setting(self, key, value):
        self.dn[key] = value
        node = globals_node()
        if node and cmds.attributeQuery(key, node=node, exists=True):
            cmds.setAttr(node + "." + key, int(round(value)) if key in ("denoiseOIDNQuality", "denoiseNlmRadius") else value)
        self._redenoise()

    def _redenoise(self):
        try:
            cmds.bvRenderView(denoiseEngine=self.denoiser.currentData())
        except RuntimeError:
            pass
        if self.on_denoise:
            self.on_denoise()

    def show_missing(self, missing):
        self.missing.setText(("Render again to make these passes: " + ", ".join(missing)) if missing else "")
