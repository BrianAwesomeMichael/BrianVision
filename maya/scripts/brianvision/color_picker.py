"""BrianVision colour picker: saturation/value square, hue bar, RGB / HSV / hex fields, saved swatches
(kept between sessions in the optionVar bvColorSwatches) and a screen eyedropper.

    from brianvision.color_picker import pick_color
    rgb = pick_color([1, 0.5, 0.2], parent)   # linear values in, linear out (None if cancelled)

The picker shows and edits display colours (sRGB); what it hands back is linear, which is what
renderer tints multiply light by.
"""

import maya.cmds as cmds
from PySide6 import QtCore, QtGui, QtWidgets

FIELD_STYLE = ("QSpinBox, QLineEdit { background: #243650; color: #e8ecf0; border: 1px solid #34506e; "
               "border-radius: 4px; padding: 3px 6px; }")
BUTTON_STYLE = ("QPushButton { background: #243650; color: #e8ecf0; border: 1px solid #34506e; border-radius: 4px; "
                "padding: 4px 8px; } QPushButton:hover { background: #2e4668; }")


def to_display(v):
    v = max(0.0, min(1.0, float(v)))
    return v * 12.92 if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055


def to_linear(v):
    v = max(0.0, min(1.0, float(v)))
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


class SVSquare(QtWidgets.QWidget):
    changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.hue, self.sat, self.val = 0.0, 1.0, 1.0
        self.setMinimumSize(240, 240)

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        r = self.rect().adjusted(0, 0, -1, -1)
        p.fillRect(r, QtGui.QColor.fromHsvF(self.hue, 1.0, 1.0))
        white = QtGui.QLinearGradient(r.topLeft(), r.topRight())
        white.setColorAt(0, QtGui.QColor(255, 255, 255, 255))
        white.setColorAt(1, QtGui.QColor(255, 255, 255, 0))
        p.fillRect(r, white)
        black = QtGui.QLinearGradient(r.topLeft(), r.bottomLeft())
        black.setColorAt(0, QtGui.QColor(0, 0, 0, 0))
        black.setColorAt(1, QtGui.QColor(0, 0, 0, 255))
        p.fillRect(r, black)
        x = r.left() + self.sat * r.width()
        y = r.top() + (1 - self.val) * r.height()
        p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0), 2))
        p.drawEllipse(QtCore.QPointF(x, y), 7, 7)
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 2))
        p.drawEllipse(QtCore.QPointF(x, y), 6, 6)

    def _set(self, pos):
        self.sat = min(max(pos.x() / max(self.width() - 1, 1), 0.0), 1.0)
        self.val = 1.0 - min(max(pos.y() / max(self.height() - 1, 1), 0.0), 1.0)
        self.update()
        self.changed.emit()

    def mousePressEvent(self, e):
        self._set(e.position())

    def mouseMoveEvent(self, e):
        if e.buttons() & QtCore.Qt.LeftButton:
            self._set(e.position())


class HueBar(QtWidgets.QWidget):
    changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.hue = 0.0
        self.setFixedWidth(30)

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        r = self.rect().adjusted(6, 0, -6, -1)
        g = QtGui.QLinearGradient(r.topLeft(), r.bottomLeft())
        for k in range(7):
            g.setColorAt(k / 6.0, QtGui.QColor.fromHsvF(k / 6.0 % 1.0, 1, 1))
        p.fillRect(r, g)
        y = self.hue * r.height()
        p.setBrush(QtGui.QColor(255, 255, 255))
        p.setPen(QtCore.Qt.NoPen)
        p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(0, y - 5), QtCore.QPointF(6, y), QtCore.QPointF(0, y + 5)]))
        w = self.width()
        p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(w, y - 5), QtCore.QPointF(w - 6, y), QtCore.QPointF(w, y + 5)]))

    def _set(self, pos):
        self.hue = min(max(pos.y() / max(self.height() - 1, 1), 0.0), 0.9999)
        self.update()
        self.changed.emit()

    def mousePressEvent(self, e):
        self._set(e.position())

    def mouseMoveEvent(self, e):
        if e.buttons() & QtCore.Qt.LeftButton:
            self._set(e.position())


class ColorPicker(QtWidgets.QDialog):
    def __init__(self, linear_rgb=(1, 1, 1), parent=None):
        super().__init__(parent)
        self.setWindowTitle("Colour")
        self.setStyleSheet("QDialog { background: #1d1d1d; } QLabel { color: #e8ecf0; }")
        self._busy = False
        self.sv = SVSquare()
        self.hue = HueBar()
        self.sv.changed.connect(self._from_square)
        self.hue.changed.connect(self._from_hue)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.sv, 1)
        top.addWidget(self.hue)

        def spin(prefix, hi):
            s = QtWidgets.QSpinBox()
            s.setRange(0, hi)
            s.setPrefix(prefix)
            s.setAlignment(QtCore.Qt.AlignCenter)
            s.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
            s.setStyleSheet(FIELD_STYLE)
            return s

        self.r, self.g, self.b = spin("R:", 255), spin("G:", 255), spin("B:", 255)
        self.h, self.s, self.v = spin("H:  ", 359), spin("S:  ", 255), spin("V:", 255)
        rgb = QtWidgets.QHBoxLayout()
        hsv = QtWidgets.QHBoxLayout()
        for w in (self.r, self.g, self.b):
            rgb.addWidget(w)
            w.valueChanged.connect(self._from_rgb)
        for w in (self.h, self.s, self.v):
            hsv.addWidget(w)
            w.valueChanged.connect(self._from_hsv)
        self.hex = QtWidgets.QLineEdit()
        self.hex.setStyleSheet(FIELD_STYLE)
        self.hex.editingFinished.connect(self._from_hex)

        self.preview = QtWidgets.QLabel()
        self.preview.setFixedHeight(22)

        save = QtWidgets.QPushButton("Save as swatch")
        save.setStyleSheet(BUTTON_STYLE)
        save.clicked.connect(self._save_swatch)
        eyedrop = QtWidgets.QPushButton("Pick from screen")
        eyedrop.setStyleSheet(BUTTON_STYLE)
        eyedrop.setToolTip("Click anywhere on the screen to take its colour (Esc cancels)")
        eyedrop.clicked.connect(self._eyedropper)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(save)
        buttons.addWidget(eyedrop)
        buttons.addStretch(1)

        self.swatches = QtWidgets.QHBoxLayout()
        self.swatches.setSpacing(3)
        swatch_row = QtWidgets.QWidget()
        swatch_row.setLayout(self.swatches)

        ok = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        ok.accepted.connect(self.accept)
        ok.rejected.connect(self.reject)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(top, 1)
        layout.addWidget(self.preview)
        layout.addLayout(rgb)
        layout.addLayout(hsv)
        layout.addWidget(self.hex)
        layout.addLayout(buttons)
        layout.addWidget(swatch_row)
        layout.addWidget(ok)
        self._load_swatches()
        self.set_color(QtGui.QColor.fromRgbF(*[to_display(c) for c in linear_rgb]))

    # --- keeping everything in step ---

    def color(self):
        return QtGui.QColor.fromHsvF(self.hue.hue, self.sv.sat, self.sv.val)

    def linear(self):
        c = self.color()
        return [to_linear(c.redF()), to_linear(c.greenF()), to_linear(c.blueF())]

    def set_color(self, c):
        h, s, v, _ = c.getHsvF()
        if h >= 0:
            self.hue.hue = h
        self.sv.hue, self.sv.sat, self.sv.val = self.hue.hue, s, v
        self._refresh()

    def _refresh(self):
        self._busy = True
        c = self.color()
        for w, val in ((self.r, c.red()), (self.g, c.green()), (self.b, c.blue()),
                       (self.h, int(self.hue.hue * 359)), (self.s, int(self.sv.sat * 255)), (self.v, int(self.sv.val * 255))):
            w.setValue(val)
        self.hex.setText(c.name().upper())
        self.preview.setStyleSheet("background: %s; border: 1px solid #34506e; border-radius: 4px;" % c.name())
        self.sv.hue = self.hue.hue
        self.sv.update()
        self.hue.update()
        self._busy = False

    def _from_square(self):
        if not self._busy:
            self._refresh()

    def _from_hue(self):
        if not self._busy:
            self.sv.hue = self.hue.hue
            self._refresh()

    def _from_rgb(self):
        if not self._busy:
            self.set_color(QtGui.QColor(self.r.value(), self.g.value(), self.b.value()))

    def _from_hsv(self):
        if not self._busy:
            self.hue.hue = min(self.h.value() / 359.0, 0.9999)
            self.sv.sat = self.s.value() / 255.0
            self.sv.val = self.v.value() / 255.0
            self._refresh()

    def _from_hex(self):
        c = QtGui.QColor(self.hex.text().strip())
        if c.isValid():
            self.set_color(c)

    # --- swatches ---

    def _swatch_list(self):
        raw = cmds.optionVar(q="bvColorSwatches") if cmds.optionVar(exists="bvColorSwatches") else ""
        return [s for s in (raw or "").split() if QtGui.QColor(s).isValid()]

    def _load_swatches(self):
        while self.swatches.count():
            item = self.swatches.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for name in self._swatch_list()[-16:]:
            b = QtWidgets.QToolButton()
            b.setFixedSize(20, 20)
            b.setToolTip(name + "  (right-click: remove)")
            b.setStyleSheet("QToolButton { background: %s; border: 1px solid #222; }" % name)
            b.clicked.connect(lambda _=False, n=name: self.set_color(QtGui.QColor(n)))
            b.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
            b.customContextMenuRequested.connect(lambda _p, n=name: self._remove_swatch(n))
            self.swatches.addWidget(b)
        self.swatches.addStretch(1)

    def _save_swatch(self):
        names = self._swatch_list()
        name = self.color().name().upper()
        if name not in names:
            names.append(name)
        cmds.optionVar(sv=("bvColorSwatches", " ".join(names[-32:])))
        self._load_swatches()

    def _remove_swatch(self, name):
        cmds.optionVar(sv=("bvColorSwatches", " ".join(n for n in self._swatch_list() if n != name)))
        self._load_swatches()

    # --- eyedropper ---

    def _eyedropper(self):
        self._grabber = _ScreenGrabber(self.set_color)


class _ScreenGrabber(QtWidgets.QWidget):
    """Full-screen overlay: the next click takes the colour under the cursor."""

    def __init__(self, callback):
        super().__init__(None, QtCore.Qt.FramelessWindowHint | QtCore.Qt.WindowStaysOnTopHint | QtCore.Qt.Tool)
        self.callback = callback
        screen = QtGui.QGuiApplication.screenAt(QtGui.QCursor.pos()) or QtGui.QGuiApplication.primaryScreen()
        self.shot = screen.grabWindow(0)
        self.setGeometry(screen.geometry())
        self.setCursor(QtCore.Qt.CrossCursor)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.showFullScreen()

    def paintEvent(self, event):
        QtGui.QPainter(self).drawPixmap(self.rect(), self.shot)

    def mousePressEvent(self, e):
        img = self.shot.toImage()
        ratio = self.shot.devicePixelRatio()
        p = e.position()
        c = img.pixelColor(int(p.x() * ratio), int(p.y() * ratio))
        self.close()
        self.callback(c)

    def keyPressEvent(self, e):
        if e.key() == QtCore.Qt.Key_Escape:
            self.close()


def pick_color(linear_rgb, parent=None):
    """Opens the picker; returns the chosen colour (linear) or None if cancelled."""
    dialog = ColorPicker(linear_rgb, parent)
    if dialog.exec() == QtWidgets.QDialog.Accepted:
        return dialog.linear()
    return None
