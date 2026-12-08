"""BrianVision Render View: BrianVision's own render window (instead of Maya's Render View).

Open it from the BrianVision menu, or with Maya's Render buttons when BrianVision is the
current renderer. From Python:

    import brianvision.render_view as rv
    rv.open_window()     # show the window
    rv.render()          # show it and start rendering (optionally rv.render("camera1"))

Toolbar
    Render            the real render, as batch / farm renders do (Render Settings: Final Rendering,
                      Bucket by default)
    IPR               progressive preview that keeps re-rendering as the scene changes (camera,
                      lights, materials, geometry)
    Stop              stop rendering (and IPR); keeps the image
    Region            drag a box on the image: only that part renders. Turn off for the whole image.
    Lock Geometry     IPR ignores geometry edits: only camera, lights and materials update (faster)
    Freeze Tess.      (comes with subdivision; nothing is tessellated yet)
    Denoise           show the denoised image (OptiX AI denoiser, for previews); off = raw
    Snapshot          keep a copy of the image in the strip at the bottom
    Snapshots         show/hide that strip. Click a picture to view it; right-click: set as A or B,
                      Save to Project (kept with the scene: comes back when the scene is opened again)
    A|B               wipe between A and B: drag the line in the image
    Post FX           side panel: the render passes recombined like a comp (blend, amount past 1,
                      blur, chroma), lens / glow effects and the denoiser picker, all live
    Bucket            Render renders bucket by bucket with adaptive sampling (Render Settings: Final
                      Rendering = Bucket); off = progressive. The buckets being worked on are outlined.
                      Bucket size and order (Horizontal / Spiral from the centre / Hilbert) are in
                      Render Settings > BrianVision > System. IPR is always progressive.

Drop image files (EXR, PNG, JPG, TIF...) on the window to add them to the snapshot strip, e.g.
Redshift's render of the same shot, and compare with A|B. An EXR is shown through the same view
transform and exposure as the render (at the moment it's dropped).

Snapshots saved to the project go to <project>/<images>/BrianVision_snapshots/<scene name>/ with a
snapshots.json list (names relative to that folder, so they follow the project when it moves). Opening
the scene loads them back; a file that's gone is dropped from the list.

Mouse: wheel zooms around the cursor, middle-drag (or Alt + left-drag) pans.
Keys (image under the mouse): F fit, 1 actual size.

How it works: the plugin renders on a background thread (Maya stays usable) and keeps the
latest image. This window asks for it ~10 times a second with the bvRenderView command, which
hands back an 8-bit copy already converted for display; the window reads that straight from
memory. With IPR on it also asks the plugin to apply scene changes (bvRenderView -update).
"""

import ctypes
import json
import os
import time

IMAGE_TYPES = (".exr", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".tga")
INDEX_FILE = "snapshots.json"
SNAPSHOT_FOLDER = "BrianVision_snapshots"


def project_snapshot_folder():
    """<project>/<images rule>/BrianVision_snapshots/<scene name>; None without a saved scene name."""
    scene = cmds.file(query=True, sceneName=True) or ""
    name = os.path.splitext(os.path.basename(scene))[0] or "untitled"
    root = cmds.workspace(query=True, rootDirectory=True) or ""
    images = cmds.workspace(fileRuleEntry="images") or "images"
    return os.path.normpath(os.path.join(root, images, SNAPSHOT_FOLDER, name))

import maya.cmds as cmds
from maya.app.general.mayaMixin import MayaQWidgetDockableMixin

from brianvision import layer_settings
from brianvision.post_fx_panel import PostFxPanel
from PySide6 import QtCore, QtGui, QtWidgets

WINDOW_NAME = "bvRenderViewWindow"
ACTIVE_VIEW = "(active viewport)"
CHANNELS = [("RGB", "rgb"), ("R", "r"), ("G", "g"), ("B", "b"), ("A", "a")]
ACCENT = "#1f7a70"
ERROR_STYLE = "<span style='color:#ff7b6b'>{}</span>"
# Every error the window sees is also written here (with the time), so it can be looked at later.
ERROR_LOG = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "BrianVision", "renderview.log")

_window = None
_last_report = ("", 0.0)


def report_error(message, detail=""):
    """Shows an error in the Script Editor (red) and appends it, with `detail`, to ERROR_LOG."""
    global _last_report
    now = time.time()
    if _last_report[0] == message and now - _last_report[1] < 10.0:
        return  # the same failure again (IPR retries ten times a second)
    _last_report = (message, now)
    try:
        import maya.api.OpenMaya as om
        om.MGlobal.displayError("BrianVision Render View: " + message)
    except Exception:  # noqa: BLE001 - never let reporting fail
        print("BrianVision Render View error: " + message)
    try:
        os.makedirs(os.path.dirname(ERROR_LOG), exist_ok=True)
        scene = cmds.file(query=True, sceneName=True) or "(unsaved scene)"
        with open(ERROR_LOG, "a", encoding="utf-8") as f:
            f.write("{}  {}\n  {}\n{}".format(time.strftime("%Y-%m-%d %H:%M:%S"), scene, message,
                                             (detail.rstrip() + "\n") if detail else ""))
    except Exception:  # noqa: BLE001
        pass


def icon_path(file_name):
    """Finds an icon on Maya's icon path (XBMLANGPATH; our module adds its icons folder)."""
    for folder in os.environ.get("XBMLANGPATH", "").split(os.pathsep):
        folder = folder.replace("%B", "").rstrip("/\\")
        path = os.path.join(folder, file_name)
        if folder and os.path.isfile(path):
            return path
    return ""


ICON_FOLDER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icons",
                                            "renderview"))


def tool_button(icon, tip, checkable=False, checked_color=ACCENT):
    """An icon button for the toolbar (icons: <module>/icons/renderview/<icon>.svg)."""
    b = QtWidgets.QToolButton()
    b.setIcon(QtGui.QIcon(os.path.join(ICON_FOLDER, icon + ".svg")))
    b.setIconSize(QtCore.QSize(20, 20))
    b.setToolTip(tip)
    b.setAutoRaise(True)
    b.setCheckable(checkable)
    b.setStyleSheet("QToolButton { padding: 3px; } QToolButton:checked { background: %s; border-radius: 3px; }"
                    % checked_color)
    return b


def toggle_button(text, tip):
    b = QtWidgets.QToolButton()
    b.setText(text)
    b.setToolTip(tip)
    b.setCheckable(True)
    b.setStyleSheet("QToolButton { padding: 3px 8px; } QToolButton:checked { background: %s; color: white; }" % ACCENT)
    return b


# --- the image area -------------------------------------------------------------------------

def format_seconds(seconds):
    """Render time as read on a clock: 12.3 s, 2 m 05 s, 1 h 02 m 05 s."""
    seconds = max(0.0, float(seconds))
    if seconds < 60.0:
        return "{:.1f} s".format(seconds)
    whole = int(seconds)
    if whole < 3600:
        return "{} m {:02d} s".format(whole // 60, whole % 60)
    return "{} h {:02d} m {:02d} s".format(whole // 3600, (whole % 3600) // 60, whole % 60)


class ImageView(QtWidgets.QWidget):
    """Draws the image (A), or A and B with a wipe line. Zooms, pans, draws render regions."""

    pixelHovered = QtCore.Signal(int, int)        # image x, y (top-left origin); -1, -1 outside
    regionDrawn = QtCore.Signal(int, int, int, int)  # x0, y0, x1, y1 in image pixels

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image = None          # A
        self.compare_image = None  # B (shown right of the wipe when compare is on)
        self.compare = False
        self.split = 0.5           # wipe position, 0..1 across the image
        self.labels = ("", "")
        self.region = None         # (x0, y0, x1, y1) in image pixels, drawn as a box
        self.buckets = []          # buckets being rendered, [x0, y0, x1, y1] each: corner marks
        self.region_tool = False   # left-drag draws a region
        self.pick_callback = None  # set: the next left click calls it with the image pixel (x, y)
        self.pick_sticky = False   # picking goes on click after click (callback(x, y, ctrl held)) until end_pick
        self.pick_ended = None     # called when sticky picking ends
        self.zoom = 1.0
        self.offset = QtCore.QPointF(0, 0)  # where the image's top-left corner is drawn
        self.auto_fit = True                # keep fitting until the user zooms or pans
        self._pan_from = None
        self._drag_region = None   # (start QPointF image coords, current)
        self._drag_split = False
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setMinimumSize(200, 150)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    # --- images ---

    def set_images(self, a, b=None, labels=("", "")):
        resized = a is not None and (self.image is None or a.size() != self.image.size())
        self.image = a
        self.compare_image = b
        self.labels = labels
        if resized and self.auto_fit:
            self.fit()
        self.update()

    def fit(self):
        self.auto_fit = True
        if self.image is None:
            return
        iw, ih = self.image.width(), self.image.height()
        self.zoom = max(min(1.0, (self.width() - 20) / max(iw, 1), (self.height() - 20) / max(ih, 1)), 0.01)
        self._center()
        self.update()

    def actual_size(self):
        self.auto_fit = False
        self.zoom = 1.0
        self._center()
        self.update()

    def _center(self):
        if self.image is None:
            return
        self.offset = QtCore.QPointF((self.width() - self.image.width() * self.zoom) / 2.0,
                                     (self.height() - self.image.height() * self.zoom) / 2.0)

    def to_image(self, widget_pos):
        return (QtCore.QPointF(widget_pos) - self.offset) / self.zoom

    def to_widget(self, x, y):
        return QtCore.QPointF(self.offset.x() + x * self.zoom, self.offset.y() + y * self.zoom)

    def _split_x(self):
        return self.offset.x() + self.split * self.image.width() * self.zoom

    # --- drawing ---

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(36, 36, 36))
        if self.image is None:
            p.setPen(QtGui.QColor(140, 140, 140))
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, "Press Render or IPR")
            return
        target = QtCore.QRectF(self.offset.x(), self.offset.y(),
                               self.image.width() * self.zoom, self.image.height() * self.zoom)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, self.zoom < 1.0)  # hard pixels when zoomed in
        p.drawImage(target, self.image)

        if self.compare and self.compare_image is not None:
            sx = self._split_x()
            right = QtCore.QRectF(sx, target.top(), target.right() - sx, target.height())
            p.save()
            p.setClipRect(right)
            p.drawImage(target, self.compare_image)
            p.restore()
            # The wipe line: dark under light, so it shows on bright and dark images alike.
            top, bottom = QtCore.QPointF(sx, target.top()), QtCore.QPointF(sx, target.bottom())
            p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 200), 4))
            p.drawLine(top, bottom)
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 1.5))
            p.drawLine(top, bottom)
            # Handle with arrows, to show it can be dragged.
            c = QtCore.QPointF(sx, target.center().y())
            p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 200), 1.5))
            p.setBrush(QtGui.QColor(255, 255, 255))
            p.drawEllipse(c, 11, 11)
            p.setBrush(QtGui.QColor(30, 30, 30))
            p.setPen(QtCore.Qt.NoPen)
            for d in (-1, 1):
                p.drawPolygon(QtGui.QPolygonF([c + QtCore.QPointF(d * 8, 0), c + QtCore.QPointF(d * 3, -4.5),
                                               c + QtCore.QPointF(d * 3, 4.5)]))
            self._badge(p, QtCore.QPointF(target.left() + 6, target.top() + 6), "A  " + self.labels[0], False)
            self._badge(p, QtCore.QPointF(target.right() - 6, target.top() + 6), "B  " + self.labels[1], True)

        region = self.region
        if self._drag_region is not None:
            a, b = self._drag_region
            region = (min(a.x(), b.x()), min(a.y(), b.y()), max(a.x(), b.x()), max(a.y(), b.y()))
        if region:
            tl = self.to_widget(region[0], region[1])
            br = self.to_widget(region[2], region[3])
            pen = QtGui.QPen(QtGui.QColor("#ffcc33"), 1.5, QtCore.Qt.DashLine)
            p.setPen(pen)
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawRect(QtCore.QRectF(tl, br))

        if self.buckets:
            self._draw_buckets(p)

        p.setPen(QtGui.QColor(70, 70, 70))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawRect(target.adjusted(-1, -1, 0, 0))

    def _draw_buckets(self, p):
        """Corner marks around each bucket being rendered (as Redshift's render view)."""
        p.setBrush(QtCore.Qt.NoBrush)
        for x0, y0, x1, y1 in self.buckets:
            tl, br = self.to_widget(x0, y0), self.to_widget(x1, y1)
            r = QtCore.QRectF(tl, br).adjusted(0.5, 0.5, -0.5, -0.5)
            arm = max(min(r.width(), r.height()) * 0.22, 3.0)
            lines = []
            for corner, dx, dy in ((r.topLeft(), 1, 1), (r.topRight(), -1, 1), (r.bottomLeft(), 1, -1),
                                   (r.bottomRight(), -1, -1)):
                lines.append(QtCore.QLineF(corner, corner + QtCore.QPointF(dx * arm, 0)))
                lines.append(QtCore.QLineF(corner, corner + QtCore.QPointF(0, dy * arm)))
            p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 170), 3.5))
            p.drawLines(lines)
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 235), 1.5))
            p.drawLines(lines)

    def _badge(self, p, pos, text, right_align):
        metrics = p.fontMetrics()
        w = metrics.horizontalAdvance(text) + 10
        h = metrics.height() + 4
        x = pos.x() - w if right_align else pos.x()
        rect = QtCore.QRectF(x, pos.y(), w, h)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(0, 0, 0, 160))
        p.drawRoundedRect(rect, 3, 3)
        p.setPen(QtGui.QColor(255, 255, 255))
        p.drawText(rect, QtCore.Qt.AlignCenter, text)

    # --- mouse and keys ---

    def resizeEvent(self, event):
        if self.auto_fit:
            self.fit()
        super().resizeEvent(event)

    def wheelEvent(self, event):
        if self.image is None:
            return
        factor = 1.25 ** (event.angleDelta().y() / 120.0)
        new_zoom = min(max(self.zoom * factor, 0.05), 32.0)
        cursor = QtCore.QPointF(event.position())
        self.offset = cursor - (cursor - self.offset) * (new_zoom / self.zoom)  # keep the point under the cursor
        self.zoom = new_zoom
        self.auto_fit = False
        self.update()

    def mousePressEvent(self, event):
        self.setFocus()
        pos = QtCore.QPointF(event.position())
        if event.button() == QtCore.Qt.MiddleButton or (
                event.button() == QtCore.Qt.LeftButton and event.modifiers() & QtCore.Qt.AltModifier):
            self._pan_from = pos
            self.setCursor(QtCore.Qt.ClosedHandCursor)
            return
        if event.button() != QtCore.Qt.LeftButton or self.image is None:
            return
        if self.pick_callback and self.pick_sticky:
            # Click after click (objects for a Post FX group); a click beside the image ends it.
            ip = self.to_image(pos)
            if 0 <= ip.x() < self.image.width() and 0 <= ip.y() < self.image.height():
                mods = event.modifiers()
                self.pick_callback(int(ip.x()), int(ip.y()), "remove" if mods & QtCore.Qt.ControlModifier else
                                   "add" if mods & QtCore.Qt.ShiftModifier else "only")
            else:
                self.end_pick()
            return
        if self.pick_callback:
            ip = self.to_image(pos)
            callback, self.pick_callback = self.pick_callback, None
            self.unsetCursor()
            if 0 <= ip.x() < self.image.width() and 0 <= ip.y() < self.image.height():
                callback(int(ip.x()), int(ip.y()))
            return
        if self.region_tool:
            start = self._clamp(self.to_image(pos))
            self._drag_region = (start, start)
            return
        if self.compare and self.compare_image is not None and abs(pos.x() - self._split_x()) < 12:
            self._drag_split = True
            self.setCursor(QtCore.Qt.SplitHCursor)

    def _clamp(self, p):
        return QtCore.QPointF(min(max(p.x(), 0.0), float(self.image.width())),
                              min(max(p.y(), 0.0), float(self.image.height())))

    def mouseMoveEvent(self, event):
        pos = QtCore.QPointF(event.position())
        if self._pan_from is not None:
            self.offset += pos - self._pan_from
            self._pan_from = pos
            self.auto_fit = False
            self.update()
            return
        if self._drag_region is not None:
            self._drag_region = (self._drag_region[0], self._clamp(self.to_image(pos)))
            self.update()
            return
        if self._drag_split:
            width = self.image.width() * self.zoom
            self.split = min(max((pos.x() - self.offset.x()) / max(width, 1.0), 0.0), 1.0)
            self.update()
            return
        if self.image is not None:
            ip = self.to_image(pos)
            x, y = int(ip.x()), int(ip.y())
            if ip.x() >= 0 and ip.y() >= 0 and x < self.image.width() and y < self.image.height():
                self.pixelHovered.emit(x, y)
                return
        self.pixelHovered.emit(-1, -1)

    def mouseReleaseEvent(self, event):
        if self._pan_from is not None:
            self._pan_from = None
            self.unsetCursor()
        if self._drag_split:
            self._drag_split = False
            self.unsetCursor()
        if self._drag_region is not None:
            a, b = self._drag_region
            self._drag_region = None
            x0, y0 = int(min(a.x(), b.x())), int(min(a.y(), b.y()))
            x1, y1 = int(round(max(a.x(), b.x()))), int(round(max(a.y(), b.y())))
            if x1 - x0 >= 4 and y1 - y0 >= 4:
                self.region = (x0, y0, x1, y1)
                self.regionDrawn.emit(x0, y0, x1, y1)
            self.update()

    def leaveEvent(self, event):
        self.pixelHovered.emit(-1, -1)

    def end_pick(self):
        """Stops picking in the image (Esc, a click elsewhere, or the panel's button)."""
        if not self.pick_callback:
            return
        ended, self.pick_callback, self.pick_sticky, self.pick_ended = self.pick_ended, None, False, None
        self.unsetCursor()
        if ended:
            ended()

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_Escape and self.pick_callback:
            self.end_pick()
        elif event.key() == QtCore.Qt.Key_F:
            self.fit()
        elif event.key() == QtCore.Qt.Key_1:
            self.actual_size()
        else:
            super().keyPressEvent(event)


class CameraBox(QtWidgets.QComboBox):
    """Camera list, refreshed each time it opens (cameras come and go)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.refresh()

    def refresh(self):
        current = self.currentText() or ACTIVE_VIEW
        self.blockSignals(True)
        self.clear()
        self.addItem(ACTIVE_VIEW)
        shapes = cmds.ls(type="camera") or []
        self.addItems(sorted({(cmds.listRelatives(s, parent=True) or [s])[0] for s in shapes}))
        index = self.findText(current)
        self.setCurrentIndex(index if index >= 0 else 0)
        self.blockSignals(False)

    def showPopup(self):
        self.refresh()
        super().showPopup()

    def camera(self):
        text = self.currentText()
        return "" if text == ACTIVE_VIEW else text


# --- snapshots ------------------------------------------------------------------------------

LIVE = "live"


class SnapshotStrip(QtWidgets.QListWidget):
    """The pictures along the bottom. The first is always the live render."""

    chosen = QtCore.Signal()  # A or B changed, or a picture was clicked

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setViewMode(QtWidgets.QListView.IconMode)
        self.setFlow(QtWidgets.QListView.LeftToRight)
        self.setWrapping(False)
        self.setMovement(QtWidgets.QListView.Static)
        self.setIconSize(QtCore.QSize(150, 90))
        self.setFixedHeight(140)
        self.setSpacing(4)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.itemClicked.connect(self._clicked)
        self.snapshots = {}  # id -> {"image": QImage, "label": str, "file": name in the project folder or None}
        self.project_folder = lambda: None  # set by the window: where "Save to Project" writes
        self.next_id = 1
        self.a = LIVE
        self.b = None
        live = QtWidgets.QListWidgetItem("Live")
        live.setData(QtCore.Qt.UserRole, LIVE)
        self.addItem(live)
        self._relabel()

    def add(self, image, label, project_file=None):
        sid = self.next_id
        self.next_id += 1
        self.snapshots[sid] = {"image": image, "label": label, "file": project_file}
        item = QtWidgets.QListWidgetItem(QtGui.QIcon(QtGui.QPixmap.fromImage(
            image.scaled(300, 180, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))), "")
        item.setData(QtCore.Qt.UserRole, sid)
        item.setToolTip(label)
        self.addItem(item)
        self.scrollToItem(item)
        if self.b is None:
            self.b = sid  # first snapshot: ready to compare against the live render
        self._relabel()
        return sid

    def set_live_icon(self, image):
        if image is not None:
            self.item(0).setIcon(QtGui.QIcon(QtGui.QPixmap.fromImage(
                image.scaled(300, 180, QtCore.Qt.KeepAspectRatio, QtCore.Qt.FastTransformation))))

    def image_of(self, sid, live_image):
        if sid == LIVE:
            return live_image
        snap = self.snapshots.get(sid)
        return snap["image"] if snap else None

    def label_of(self, sid):
        if sid == LIVE:
            return "Live"
        snap = self.snapshots.get(sid)
        return "#{} {}".format(sid, snap["label"]) if snap else ""

    def _relabel(self):
        for i in range(self.count()):
            item = self.item(i)
            sid = item.data(QtCore.Qt.UserRole)
            tags = ("A " if sid == self.a else "") + ("B " if sid == self.b else "")
            name = "Live" if sid == LIVE else "#{}".format(sid)
            snap = self.snapshots.get(sid)
            if snap and snap.get("file"):
                name += " (project)"
            item.setText((tags + "| " if tags else "") + name)
            if snap:
                item.setToolTip(snap["label"] + ("\nSaved in the project: " + snap["file"] if snap.get("file") else ""))

    def _clicked(self, item):
        self.a = item.data(QtCore.Qt.UserRole)
        self._relabel()
        self.chosen.emit()

    def _menu(self, pos):
        item = self.itemAt(pos)
        if item is None:
            return
        sid = item.data(QtCore.Qt.UserRole)
        menu = QtWidgets.QMenu(self)
        set_a = menu.addAction("Set as A (left)")
        set_b = menu.addAction("Set as B (right)")
        save = delete = keep = forget = None
        if sid != LIVE:
            menu.addSeparator()
            if self.snapshots[sid].get("file"):
                forget = menu.addAction("Remove from Project (deletes its file)")
            else:
                keep = menu.addAction("Save to Project (comes back when the scene is opened)")
            save = menu.addAction("Save as PNG...")
            menu.addSeparator()
            delete = menu.addAction("Delete" + (" (stays in the project)" if self.snapshots[sid].get("file") else ""))
        chosen = menu.exec(self.mapToGlobal(pos))
        if chosen is set_a:
            self.a = sid
        elif chosen is set_b:
            self.b = sid
        elif save is not None and chosen is save:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save Snapshot", "snapshot_%d.png" % sid,
                                                            "PNG (*.png)")
            if path:
                self.snapshots[sid]["image"].save(path)
        elif keep is not None and chosen is keep:
            self.save_to_project(sid)
        elif forget is not None and chosen is forget:
            self.remove_from_project(sid)
        elif delete is not None and chosen is delete:
            self.snapshots.pop(sid, None)
            self.takeItem(self.row(item))
            if self.a == sid:
                self.a = LIVE
            if self.b == sid:
                self.b = None
        self._relabel()
        self.chosen.emit()


    # --- snapshots kept with the project ---

    def _index(self, folder):
        try:
            with open(os.path.join(folder, INDEX_FILE), "r", encoding="utf-8") as f:
                entries = json.load(f)
            return [e for e in entries if isinstance(e, dict) and e.get("file")]
        except (OSError, ValueError):
            return []

    def _write_index(self, folder, entries):
        if not entries:
            try:
                os.remove(os.path.join(folder, INDEX_FILE))
            except OSError:
                pass
            return
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, INDEX_FILE), "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=1)

    def save_to_project(self, sid):
        folder = self.project_folder()
        snap = self.snapshots.get(sid)
        if not folder or not snap:
            return False
        os.makedirs(folder, exist_ok=True)
        name = "snapshot_%s_%d.png" % (time.strftime("%Y%m%d_%H%M%S"), sid)
        if not snap["image"].save(os.path.join(folder, name)):
            return False
        entries = self._index(folder)
        entries.append({"file": name, "label": snap["label"]})
        self._write_index(folder, entries)
        snap["file"] = name
        self._relabel()
        return True

    def remove_from_project(self, sid):
        folder = self.project_folder()
        snap = self.snapshots.get(sid)
        if not folder or not snap or not snap.get("file"):
            return
        try:
            os.remove(os.path.join(folder, snap["file"]))
        except OSError:
            pass
        self._write_index(folder, [e for e in self._index(folder) if e["file"] != snap["file"]])
        snap["file"] = None
        self._relabel()

    def load_project(self):
        """Replaces the project snapshots in the strip with the ones saved for the current scene.
        Files that are gone are dropped from the list. Returns how many were loaded."""
        for sid in [s for s, snap in self.snapshots.items() if snap.get("file")]:
            self._remove(sid)
        folder = self.project_folder()
        if not folder:
            return 0
        entries = self._index(folder)
        kept = []
        for entry in entries:
            image = QtGui.QImage(os.path.join(folder, entry["file"]))
            if image.isNull():
                continue  # missing (or unreadable): gone
            kept.append(entry)
            self.add(image.convertToFormat(QtGui.QImage.Format_RGB32), entry.get("label", entry["file"]),
                     entry["file"])
        if len(kept) != len(entries):
            self._write_index(folder, kept)
        self._relabel()
        return len(kept)

    def _remove(self, sid):
        self.snapshots.pop(sid, None)
        for i in range(self.count()):
            if self.item(i).data(QtCore.Qt.UserRole) == sid:
                self.takeItem(i)
                break
        if self.a == sid:
            self.a = LIVE
        if self.b == sid:
            self.b = None


# --- the window ----------------------------------------------------------------------------

class EscStops(QtCore.QObject):
    """Esc anywhere in Maya stops a running render or IPR (as Redshift's). Maya still gets the key."""

    def eventFilter(self, obj, event):
        if (event.type() == QtCore.QEvent.KeyPress and event.key() == QtCore.Qt.Key_Escape
                and not event.isAutoRepeat() and _window is not None):
            st = _window.status or {}
            if _window.view.pick_callback:
                QtCore.QTimer.singleShot(0, _window.view.end_pick)  # Esc ends picking first
            elif st.get("running") or st.get("ipr"):
                QtCore.QTimer.singleShot(0, _window.stop_render)
        elif (event.type() == QtCore.QEvent.MouseButtonPress and _window is not None and _window.view.pick_sticky
              and isinstance(obj, QtWidgets.QWidget) and obj is not _window.view
              and not obj.property("bvKeepsPicking")):
            # Picking objects in the image: a click anywhere else ends it.
            QtCore.QTimer.singleShot(0, _window.view.end_pick)
        return False


_esc_filter = None


def install_esc_filter():
    global _esc_filter
    app = QtWidgets.QApplication.instance()
    if app is not None and _esc_filter is None:
        _esc_filter = EscStops()
        app.installEventFilter(_esc_filter)


class RenderViewWindow(MayaQWidgetDockableMixin, QtWidgets.QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName(WINDOW_NAME)
        self.setWindowTitle("BrianVision Render View")
        icon = icon_path("brianVision.png")
        if icon:
            self.setWindowIcon(QtGui.QIcon(icon))
        self.resize(1100, 800)

        self.shown_version = -1
        self.channel = "rgb"
        self.status = {}
        self.live_image = None
        self.last_update = ""

        # --- toolbar (one row): rendering | camera | render options | view | snapshots | fit, save ---
        self.render_button = tool_button("render", "Render: render the scene once (Render Settings: samples, trace depth)")
        self.ipr_button = tool_button("ipr", "IPR: keep re-rendering as you change the camera, lights, materials or geometry",
                                      checkable=True, checked_color="#b8452f")
        self.stop_button = tool_button("stop", "Stop rendering and IPR (keeps the image). Esc does the same, anywhere in Maya.")
        self.camera_box = CameraBox()
        self.camera_box.setToolTip("Camera to render through")
        self.region_button = tool_button("region", "Region: render only part of the image (drag a box on it). "
                                                   "Turn off to render the whole image again.", checkable=True)
        self.lock_button = tool_button("lock", "Lock Geometry: IPR ignores geometry changes; only the camera, lights "
                                               "and materials update. Faster with heavy scenes.", checkable=True)
        self.freeze_button = tool_button("freeze", "Freeze Tessellation: comes with subdivision and displacement "
                                                   "(BrianVision does not tessellate yet)", checkable=True)
        self.freeze_button.setEnabled(False)
        self.denoise_button = tool_button("denoise", "Denoise: show the denoised image (Render Settings > Denoising > "
                                                     "Engine: OIDN or OptiX; guided by albedo and normals). Off: the "
                                                     "raw render.",
                                          checkable=True)
        self.snapshot_button = tool_button("snapshot", "Snapshot: keep a copy of the image (as shown) in the strip "
                                                       "at the bottom")
        self.strip_button = tool_button("strip", "Snapshots: show or hide the snapshot strip", checkable=True)
        self.compare_button = tool_button("compare", "A|B: wipe between A and B (right-click pictures in the snapshot "
                                                     "strip to choose them; drag the line in the image)", checkable=True)
        self.bucket_button = tool_button("bucket", "Bucket rendering: Render renders bucket by bucket with adaptive "
                                                   "sampling, as batch / farm renders (Render Settings: Final Rendering "
                                                   "= Bucket; size and order under System). Off: progressive. IPR is "
                                                   "always a progressive preview.", checkable=True)
        self.postfx_button = tool_button("postfx", "Post FX: passes as comp layers, Holy Diffusion, glow, fake lens "
                                                   "and motion blur, chroma, vignette; denoiser picker. Live.",
                                         checkable=True)
        fit_button = tool_button("fit", "Fit the image in the window (F)")
        one_button = tool_button("actual", "Actual pixels, 1:1 (1)")
        save_button = tool_button("save", "Save the image: EXR (linear, full float, with alpha; denoised if Denoise "
                                          "is on) or PNG/JPEG (as shown)")

        self.channel_group = QtWidgets.QButtonGroup(self)
        channels = QtWidgets.QHBoxLayout()
        channels.setSpacing(0)
        for label, key in CHANNELS:
            b = QtWidgets.QToolButton()
            b.setText(label)
            b.setCheckable(True)
            b.setMinimumWidth(28 if key != "rgb" else 36)
            b.setToolTip({"rgb": "The colour image", "a": "Alpha: where the camera sees objects"}.get(
                key, "The " + label + " channel"))
            b.setProperty("channel", key)
            b.setChecked(key == "rgb")
            b.setStyleSheet("QToolButton { padding: 2px 4px; } QToolButton:checked { background: %s; color: white; }"
                            % ACCENT)
            self.channel_group.addButton(b)
            channels.addWidget(b)
        self.exposure = QtWidgets.QDoubleSpinBox()
        self.exposure.setRange(-10.0, 10.0)
        self.exposure.setSingleStep(0.5)
        self.exposure.setDecimals(1)
        self.exposure.setPrefix("EV ")
        self.exposure.setFixedWidth(70)
        self.exposure.setToolTip("View exposure in stops (display only; the saved EXR is untouched)")
        self.srgb = QtWidgets.QCheckBox("View")
        self.srgb.setChecked(True)
        self.srgb.setToolTip("Show through the view transform (Maya's colour management, e.g. ACES 1.0 SDR-video; "
                             "off: raw linear values)")

        # AOV to show (filled from the render's AOVs: Render Settings > AOV).
        self.aov_box = QtWidgets.QComboBox()
        self.aov_box.addItem("Beauty", "beauty")
        self.aov_box.setToolTip("Which image to show: the beauty or an AOV. Turn AOVs on in Render Settings > "
                                "BrianVision > AOV, then render.")
        self.aov_box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.aov_keys = []

        def separator():
            line = QtWidgets.QFrame()
            line.setFrameShape(QtWidgets.QFrame.VLine)
            line.setStyleSheet("color: #5a5a5a;")
            return line

        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(4, 3, 4, 3)
        bar.setSpacing(2)
        for w in (self.render_button, self.ipr_button, self.stop_button, separator(), self.camera_box, separator(),
                  self.bucket_button, self.region_button, self.lock_button, self.freeze_button, self.denoise_button,
                  separator(), self.aov_box):
            bar.addWidget(w)
        bar.addLayout(channels)
        for w in (self.exposure, self.srgb, separator(), self.snapshot_button, self.strip_button,
                  self.compare_button, self.postfx_button):
            bar.addWidget(w)
        bar.addStretch(1)
        for w in (fit_button, one_button, save_button):
            bar.addWidget(w)

        self.view = ImageView()
        self.strip = SnapshotStrip()
        self.strip.setVisible(False)

        # --- status line ---
        self.progress = QtWidgets.QProgressBar()
        self.progress.setFixedWidth(140)
        self.progress.setFixedHeight(12)
        self.progress.setTextVisible(False)
        self.samples_label = QtWidgets.QLabel("")
        self.samples_label.setMinimumWidth(130)
        self.status_label = QtWidgets.QLabel("")
        self.pixel_label = QtWidgets.QLabel("")
        self.pixel_label.setStyleSheet("font-family: Consolas, monospace;")
        status = QtWidgets.QHBoxLayout()
        status.setContentsMargins(4, 2, 4, 4)
        status.addWidget(self.progress)
        status.addWidget(self.samples_label)
        status.addWidget(self.status_label, 1)
        status.addWidget(self.pixel_label)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(bar)
        self.postfx = PostFxPanel(self._apply_post, solo=self._solo_pass, pick_focus=self._pick_focus,
                                  camera=self._current_camera, on_denoise=self._show_denoised,
                                  set_denoise=self.denoise_button.setChecked, denoise_on=self.denoise_button.isChecked,
                                  rerender=lambda: self.start_render(), mark=self._mark_objects)
        self.postfx.setVisible(False)
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.splitter.addWidget(self.view)
        self.splitter.addWidget(self.postfx)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        layout.addWidget(self.splitter, 1)
        layout.addWidget(self.strip)
        layout.addLayout(status)

        self.render_button.clicked.connect(lambda: self.start_render())
        self.ipr_button.toggled.connect(self._ipr_toggled)
        self.stop_button.clicked.connect(self.stop_render)
        self.region_button.toggled.connect(self._region_toggled)
        self.lock_button.toggled.connect(lambda on: self._command(lockGeometry=on))
        self.bucket_button.toggled.connect(self._bucket_toggled)
        self.postfx_button.toggled.connect(self.postfx.setVisible)
        self.strip.project_folder = project_snapshot_folder
        self._scene_name = None
        self._check_scene()
        self.setAcceptDrops(True)
        self._sync_bucket_button()
        self.denoise_button.toggled.connect(self._denoise_toggled)
        self.snapshot_button.clicked.connect(self.take_snapshot)
        self.strip_button.toggled.connect(self.strip.setVisible)
        self.compare_button.toggled.connect(self._compare_toggled)
        self.strip.chosen.connect(self.refresh_view)
        self.channel_group.buttonClicked.connect(self._channel_changed)
        self.aov_box.activated.connect(self._aov_changed)
        self.exposure.valueChanged.connect(lambda *a: self.fetch_image(force=True))
        self.srgb.toggled.connect(lambda *a: self.fetch_image(force=True))
        fit_button.clicked.connect(self.view.fit)
        one_button.clicked.connect(self.view.actual_size)
        save_button.clicked.connect(self.save)
        self.view.pixelHovered.connect(self._show_pixel)
        self.view.regionDrawn.connect(self._region_drawn)

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.poll)
        self.timer.start()
        install_esc_filter()
        self.poll()

    # --- talking to the plugin ---

    def _command(self, **flags):
        try:
            return cmds.bvRenderView(**flags)
        except AttributeError:
            message = "the BrianVision plugin isn't loaded."
        except Exception as e:  # noqa: BLE001 - shown and logged, never silent
            import traceback
            # Python only gets a bare "kFailure" from a failed command; the plugin keeps the reason.
            message = ""
            try:
                message = json.loads(cmds.bvRenderView(status=True)).get("commandError", "")
            except Exception:  # noqa: BLE001
                pass
            message = message or str(e).strip() or type(e).__name__
            report_error(message, "  flags: {}\n{}".format(flags, traceback.format_exc()))
            self.status_label.setText(ERROR_STYLE.format(message))
            return None
        report_error(message)
        self.status_label.setText(ERROR_STYLE.format(message))
        return None

    def _camera_flags(self, camera=None):
        cam = camera or self.camera_box.camera()
        return {"camera": cam} if cam else {}

    def start_render(self, camera=None):
        if camera:
            index = self.camera_box.findText(camera)
            if index < 0:
                self.camera_box.refresh()
                index = self.camera_box.findText(camera)
            if index >= 0:
                self.camera_box.setCurrentIndex(index)
        flags = self._camera_flags(camera)
        if self.ipr_button.isChecked():
            flags["ipr"] = True
        used = self._command(start=True, **flags)
        if used is not None:
            self.status_label.setText("Rendering through " + str(used))
            self.shown_version = -1

    def stop_render(self):
        self._command(stop=True)
        self.ipr_button.blockSignals(True)
        self.ipr_button.setChecked(False)
        self.ipr_button.blockSignals(False)
        self.poll()

    def _ipr_toggled(self, on):
        if on:
            used = self._command(ipr=True, **self._camera_flags())
            if used is None and not self.status.get("ipr"):
                pass
            self.shown_version = -1
        else:
            self._command(ipr=False)

    def _region_toggled(self, on):
        self.view.region_tool = on
        if on:
            self.status_label.setText("Drag a box on the image to render just that part.")
        else:
            self.view.region = None
            self._command(region=(0, 0, 0, 0))
        self.view.update()

    def _region_drawn(self, x0, y0, x1, y1):
        self._command(region=(x0, y0, x1, y1))
        self.shown_version = -1

    def _denoise_toggled(self, on):
        self._command(denoise=on)
        self.fetch_image(force=True)
        if hasattr(self, "postfx"):
            self.postfx.set_denoise_checked(on)

    def poll(self):
        if self.ipr_button.isChecked():
            update = self._command(update=True)
            if update:
                self.last_update = update
        try:
            st = json.loads(cmds.bvRenderView(status=True))
        except (RuntimeError, ValueError, AttributeError):
            return  # plugin not loaded
        self.status = st
        if st.get("denoising") or st.get("preparing"):
            self.progress.setRange(0, 0)  # busy (moving bar): denoising or sending the scene to the GPU
        else:
            self.progress.setRange(0, max(st["total"], 1))
            self.progress.setValue(st["samples"])
        self.samples_label.setText("{} / {} samples".format(st["samples"], st["total"]) if st["total"] else "")
        self.stop_button.setEnabled(st["running"] or st["ipr"])
        if self.ipr_button.isChecked() != st["ipr"]:
            self.ipr_button.blockSignals(True)
            self.ipr_button.setChecked(st["ipr"])
            self.ipr_button.blockSignals(False)
        if st["error"] and st["error"] != getattr(self, "_reported_error", None):
            report_error("Render failed: " + st["error"])  # once per failure
        self._reported_error = st["error"]
        if st.get("commandError"):
            # The last Render / IPR start failed: keep saying why until one works.
            self.status_label.setText(ERROR_STYLE.format(st["commandError"]))
        elif st["error"]:
            self.status_label.setText(ERROR_STYLE.format("Render failed: " + st["error"]))
        elif st["version"] > 0 and st["width"]:
            if st.get("preparing"):
                state = "Preparing scene (textures, geometry)"
            elif st.get("denoising"):
                state = "Denoising..."
            elif st["running"]:
                state = "Rendering"
            elif st["samples"] >= st["total"]:
                state = "Done"
            else:
                state = "Stopped"
            extra = []
            if st["ipr"]:
                extra.append("IPR" + (" (geometry locked)" if st["lockGeometry"] else "") +
                             ("  last update: " + self.last_update if self.last_update else ""))
            if st["denoise"] and not st.get("denoising"):
                extra.append(("denoised" + (" (" + st["denoiser"] + ")" if st.get("denoiser") else ""))
                             if st["denoised"] else "denoising...")
            if st["region"][2] > st["region"][0]:
                extra.append("region")
            self.status_label.setText("{}   {}   {} x {}{}".format(
                state, format_seconds(st["seconds"]), st["width"], st["height"],
                ("   " + ", ".join(extra)) if extra else ""))
        self._update_aovs(st.get("aovs", []), st.get("aov", "beauty"))
        self.postfx.set_rendered([k for k, _ in st.get("aovs", [])], st.get("aovsEmpty", []), st.get("total", 0) > 0)
        view = st.get("view", "")
        label = "View: " + (view.split(" (")[0] if view else "sRGB")
        if self.srgb.text() != label:
            self.srgb.setText(label)
        region = st["region"]
        self.view.region = tuple(region) if region[2] > region[0] else None
        if self.postfx.isVisible():
            self.postfx.show_missing(st.get("postMissing", []))
        buckets = st.get("buckets", []) if st["running"] else []
        if buckets != self.view.buckets:
            self.view.buckets = buckets
            self.view.update()
        self._poll_count = getattr(self, "_poll_count", 0) + 1
        if self._poll_count % 10 == 0:
            self._sync_bucket_button()  # Render Settings may have changed it
            self._check_scene()
        if st["version"] != self.shown_version:
            self.fetch_image()

    def fetch_image(self, force=False):
        try:
            result = cmds.bvRenderView(frame=True, channel=self.channel, exposure=self.exposure.value(),
                                       srgb=self.srgb.isChecked(), since=-1 if force else self.shown_version)
        except (RuntimeError, AttributeError):
            return
        if not result:
            return
        info = json.loads(result)
        w, h = info["width"], info["height"]
        data = ctypes.string_at(info["address"], w * h * 4)
        self.live_image = QtGui.QImage(data, w, h, w * 4, QtGui.QImage.Format_RGB32).copy()
        self.shown_version = info["version"]
        self.strip.set_live_icon(self.live_image)
        self.refresh_view()

    def refresh_view(self):
        a = self.strip.image_of(self.strip.a, self.live_image) or self.live_image
        b = self.strip.image_of(self.strip.b, self.live_image) if self.strip.b is not None else None
        self.view.compare = self.compare_button.isChecked()
        self.view.set_images(a, b, (self.strip.label_of(self.strip.a), self.strip.label_of(self.strip.b)))

    # --- snapshots kept with the project ---

    def _check_scene(self):
        """A different scene (or project) open: load its saved snapshots."""
        try:
            key = (cmds.file(query=True, sceneName=True) or "", cmds.workspace(query=True, rootDirectory=True) or "")
        except RuntimeError:
            return
        # Another render layer: its own Post FX / AOV settings (or the shared ones) into the panel.
        layer = layer_settings.layer_name()
        if layer != getattr(self, "_layer_name", None):
            self._layer_name = layer
            if key == self._scene_name:
                self.postfx.load()
        if key == self._scene_name:
            return
        self._scene_name = key
        self.postfx.load()
        if self.strip.load_project() and not self.strip_button.isChecked():
            self.strip_button.setChecked(True)
        self.refresh_view()

    # --- post FX ---

    def _apply_post(self, text):
        self._command(postFx=text)
        self.fetch_image(force=True)

    def _show_denoised(self):
        """A denoiser was picked or changed: show the denoised image."""
        if not self.denoise_button.isChecked():
            self.denoise_button.setChecked(True)  # (turns Denoise on and denoises)
        else:
            self.fetch_image(force=True)

    def _solo_pass(self, key):
        """Shows one pass alone (Post FX panel's S buttons), or the beauty again."""
        self._command(aov=key or "beauty")
        index = self.aov_box.findData(key or "beauty")
        if index >= 0:
            self.aov_box.setCurrentIndex(index)
        self.fetch_image(force=True)

    def _pick_focus(self, callback, sticky=False, ended=None):
        """The next click in the image goes to callback(x, y). sticky: every click does
        (callback(x, y, ctrl)), until Esc or a click elsewhere, then ended(). callback None: stop."""
        self.view.end_pick()
        if callback is None:
            return
        self.view.pick_callback = callback
        self.view.pick_sticky = sticky
        self.view.pick_ended = ended
        self.view.setCursor(QtCore.Qt.CrossCursor)
        self.status_label.setText("Click an object in the image: the group is that object. Shift-click adds one, "
                                  "Ctrl-click takes one out. A click anywhere else ends." if sticky
                                  else "Click the point to focus on.")

    def _mark_objects(self, names, alone=False):
        """Post FX groups: these objects tinted in the view (picking), or shown alone (solo). [] = off."""
        text = " ".join(names)
        try:
            if alone:
                cmds.bvRenderView(aloneObjects=text)
            else:
                cmds.bvRenderView(markObjects=text)
        except RuntimeError:
            return
        self.fetch_image(force=True)

    def _current_camera(self):
        cam = self.camera_box.camera()
        if cam:
            return cam
        panel = cmds.getPanel(withFocus=True) or ""
        if cmds.getPanel(typeOf=panel) != "modelPanel":
            panels = cmds.getPanel(visiblePanels=True) or []
            panel = next((p for p in panels if cmds.getPanel(typeOf=p) == "modelPanel"), "")
        return cmds.modelPanel(panel, query=True, camera=True) if panel else ""

    # --- bucket rendering ---

    @staticmethod
    def _globals_node(create=False):
        nodes = cmds.ls(type="bvRenderGlobals") or []
        if nodes:
            return nodes[0]
        if create:
            try:
                return __import__("maya.mel", fromlist=["mel"]).eval("bvGlobalsNode()")
            except RuntimeError:
                return None
        return None

    def _sync_bucket_button(self):
        node = self._globals_node()
        on = False
        if node:
            try:
                on = cmds.getAttr(node + ".finalRenderingMode") == 2
            except (RuntimeError, ValueError):
                on = False
        if self.bucket_button.isChecked() != on:
            self.bucket_button.blockSignals(True)
            self.bucket_button.setChecked(on)
            self.bucket_button.blockSignals(False)

    def _bucket_toggled(self, on):
        node = self._globals_node(create=True)
        if not node:
            return
        cmds.setAttr(node + ".finalRenderingMode", 2 if on else 0)
        if self.ipr_button.isChecked() and on:
            self.status_label.setText("Bucket rendering is on for Render; IPR stays progressive.")
        else:
            self.status_label.setText("Bucket rendering " + ("on" if on else "off") + ": press Render.")

    # --- dropped images (e.g. Redshift's render, to compare) ---

    @staticmethod
    def _dropped_files(event):
        mime = event.mimeData()
        if not mime.hasUrls():
            return []
        return [u.toLocalFile() for u in mime.urls()
                if u.isLocalFile() and u.toLocalFile().lower().endswith(IMAGE_TYPES)]

    def dragEnterEvent(self, event):
        if self._dropped_files(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if self._dropped_files(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        files = self._dropped_files(event)
        if not files:
            return
        event.acceptProposedAction()
        added = None
        for path in files:
            image = self.load_image(path)
            if image is None:
                continue
            added = self.strip.add(image, os.path.basename(path))
        if added is None:
            return
        self.strip.b = added  # ready to compare: live render on the left, the dropped image on the right
        self.strip._relabel()
        if not self.strip_button.isChecked():
            self.strip_button.setChecked(True)
        if not self.compare_button.isChecked():
            self.compare_button.setChecked(True)
        self.refresh_view()

    def load_image(self, path):
        """An image file as a QImage, shown like the render (EXRs through the plugin's view transform)."""
        if path.lower().endswith(".exr"):
            try:
                result = cmds.bvRenderView(loadImage=path, channel=self.channel, exposure=self.exposure.value(),
                                           srgb=self.srgb.isChecked())
            except (RuntimeError, AttributeError) as e:
                self.status_label.setText(ERROR_STYLE.format(str(e).strip() or "Couldn't read " + path))
                return None
            info = json.loads(result)
            w, h = info["width"], info["height"]
            data = ctypes.string_at(info["address"], w * h * 4)
            image = QtGui.QImage(data, w, h, w * 4, QtGui.QImage.Format_RGB32).copy()
        else:
            image = QtGui.QImage(path)
            if image.isNull():
                self.status_label.setText(ERROR_STYLE.format("Couldn't read " + path))
                return None
            image = image.convertToFormat(QtGui.QImage.Format_RGB32)
        self.status_label.setText("Added " + os.path.basename(path) + " to the snapshots (B)")
        return image

    # --- snapshots and compare ---

    def take_snapshot(self):
        if self.live_image is None:
            return
        st = self.status
        label = "{}  {} spp  {}{}{}".format(time.strftime("%H:%M:%S"), st.get("samples", 0),
                                               format_seconds(st.get("seconds", 0.0)),
                                               "  denoised" if st.get("denoised") else "",
                                                 "  " + self.aov_box.currentText() if self.aov_box.currentIndex() else "")
        self.strip.add(self.live_image.copy(), label)
        if not self.strip_button.isChecked():
            self.strip_button.setChecked(True)
        self.refresh_view()

    def _compare_toggled(self, on):
        if on and self.strip.b is None:
            self.status_label.setText("Take a snapshot first (or right-click one: Set as B).")
        if on and not self.strip_button.isChecked():
            self.strip_button.setChecked(True)
        self.refresh_view()

    # --- view controls ---

    def _update_aovs(self, aovs, shown):
        """Keeps the AOV list in step with what the render makes."""
        keys = [k for k, _ in aovs]
        if keys != self.aov_keys:
            self.aov_keys = keys
            self.aov_box.blockSignals(True)
            self.aov_box.clear()
            self.aov_box.addItem("Beauty", "beauty")
            for key, label in aovs:
                self.aov_box.addItem(label, key)
            self.aov_box.blockSignals(False)
        index = self.aov_box.findData(shown)
        if index >= 0 and index != self.aov_box.currentIndex():
            self.aov_box.blockSignals(True)
            self.aov_box.setCurrentIndex(index)
            self.aov_box.blockSignals(False)

    def _aov_changed(self, index):
        self._command(aov=self.aov_box.itemData(index) or "beauty")
        self.fetch_image(force=True)

    def _channel_changed(self, button):
        self.channel = button.property("channel")
        self.fetch_image(force=True)

    def _show_pixel(self, x, y):
        if x < 0:
            self.pixel_label.setText("")
            return
        if str(self.aov_box.currentData()).startswith("crypto_"):
            # Cryptomatte shown: the names under the cursor, with how much of the pixel each covers.
            names = self._command(matteNames=(x, y)) or []
            self.pixel_label.setText("{:>5} {:>5}   {}".format(x, y, "   ".join(names) or "(nothing)"))
            return
        values = self._command(pixel=(x, y)) or []
        if len(values) == 4:
            self.pixel_label.setText("{:>5} {:>5}   R {:.4f}  G {:.4f}  B {:.4f}  A {:.3f}".format(x, y, *values))

    def save(self):
        if self.live_image is None:
            return
        folder = os.path.join(cmds.workspace(query=True, rootDirectory=True),
                              cmds.workspace(fileRuleEntry="images") or "images")
        scene = os.path.splitext(os.path.basename(cmds.file(query=True, sceneName=True) or "untitled"))[0]
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Render", os.path.join(folder, scene + ".exr"),
            "OpenEXR, linear float with alpha (*.exr);;PNG, as shown (*.png);;JPEG, as shown (*.jpg)")
        if not path:
            return
        if path.lower().endswith(".exr"):
            if self._command(save=path) is None:
                return
        elif not self.live_image.save(path):
            self.status_label.setText(ERROR_STYLE.format("Couldn't write " + path))
            return
        self.status_label.setText("Saved " + path)

    # --- closing ---

    def _closing(self):
        self.timer.stop()
        try:
            cmds.bvRenderView(stop=True)
        except (RuntimeError, AttributeError):
            pass

    def dockCloseEventTriggered(self):
        self._closing()

    def closeEvent(self, event):
        self._closing()
        super().closeEvent(event)

    def showEvent(self, event):
        if not self.timer.isActive():
            self.timer.start()
        super().showEvent(event)


def open_window():
    """Shows the window (making it if needed) and returns it."""
    global _window
    control = WINDOW_NAME + "WorkspaceControl"
    if _window is None or not cmds.workspaceControl(control, exists=True):
        if cmds.workspaceControl(control, exists=True):
            cmds.deleteUI(control)
        _window = RenderViewWindow()
        _window.show(dockable=True, floating=True, width=1100, height=800)
    else:
        cmds.workspaceControl(control, edit=True, visible=True, restore=True)
        _window.timer.start()
    return _window


def render(camera=""):
    """Shows the window and starts a render (through `camera`, or the active viewport's)."""
    window = open_window()
    window.start_render(camera or None)
    return window


def close_window():
    """Closes the window (plugin unloading)."""
    global _window
    control = WINDOW_NAME + "WorkspaceControl"
    if _window is not None:
        _window.timer.stop()
    if cmds.workspaceControl(control, exists=True):
        cmds.deleteUI(control)
    _window = None
