"""Turns the SVG icons in maya/icons/ into the PNG sizes Maya looks for.

Run with Maya's Python (it has Qt with SVG support):
    "C:\\Program Files\\Autodesk\\Maya2026\\bin\\mayapy.exe" tools\\make_icons.py

For each <name>.svg it writes, next to it:
    render_<name>.png     64 px  Hypershade, Create panels, node editor
    out_<name>.png        20 px  Outliner and lists (100% display scaling)
    out_<name>_150.png    30 px  (150% scaling)
    out_<name>_200.png    40 px  (200% scaling)
    <name>.png            32 px  menus, shelf, windows
The .svg itself is also used by Maya directly (Create panel tree).
Edit the SVGs, run this, commit both.
"""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

ICONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "maya", "icons")
SIZES = [("render_{}.png", 64), ("out_{}.png", 20), ("out_{}_150.png", 30), ("out_{}_200.png", 40), ("{}.png", 32)]


def render(svg_path, size, out_path):
    renderer = QSvgRenderer(svg_path)
    if not renderer.isValid():
        raise RuntimeError("Not a valid SVG: " + svg_path)
    # Draw at 4x and scale down smoothly: crisper small icons than drawing at size directly.
    big = QImage(size * 4, size * 4, QImage.Format_ARGB32_Premultiplied)
    big.fill(Qt.transparent)
    painter = QPainter(big)
    painter.setRenderHint(QPainter.Antialiasing)
    renderer.render(painter)
    painter.end()
    small = big.scaled(size, size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    if not small.save(out_path):
        raise RuntimeError("Can't write " + out_path)


def main():
    app = QGuiApplication.instance() or QGuiApplication(sys.argv)  # noqa: F841 (Qt needs one)
    names = sorted(f[:-4] for f in os.listdir(ICONS) if f.endswith(".svg"))
    for name in names:
        svg = os.path.join(ICONS, name + ".svg")
        for pattern, size in SIZES:
            render(svg, size, os.path.join(ICONS, pattern.format(name)))
        print("icons for", name)


if __name__ == "__main__":
    main()
