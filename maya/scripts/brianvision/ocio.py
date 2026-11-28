"""Colour management through OpenColorIO, the same library and config file Maya and Redshift use.

Maya ships OpenColorIO for Python (PyOpenColorIO). The renderer asks this module three things:

  rec709_matrix()        how to turn plain linear sRGB colours into the scene's rendering space
  input_transform(name)  how to turn a texture's colour space into the rendering space
  view_lut()             a table that turns rendered colours into what the screen shows (the
                         scene's display + view, e.g. "ACES 1.0 SDR-video" on "sRGB"); the Render
                         View looks every pixel up in it, so it shows what Maya's own view shows

Everything follows Maya's Colour Management preferences (Windows > Settings/Preferences >
Preferences > Color Management), which are saved with the scene.

The plugin's C++ calls these (maya/src/SceneTranslator.cpp); each returns plain numbers or text and
never raises: an empty answer means "couldn't, use the built-in approximation".
"""

import array
import hashlib
import os
import struct
import traceback

import maya.cmds as cmds

try:
    import PyOpenColorIO as ocio
except Exception:  # pragma: no cover - Maya without OpenColorIO for Python
    ocio = None

# The view table: SIZE points per side. Rendered values run from 0 to far above 1, so the table is
# spaced by brightness steps (log2), with an offset that keeps true black at the first point.
LUT_SIZE = 65
LUT_OFFSET = 1.0 / 256.0
LUT_MAX = 64.0

_config_cache = {}  # (path, date) -> config
_answers = {}       # (config key, question) -> answer
_said = set()


def _say(message):
    """Print a note once per Maya session."""
    if message not in _said:
        _said.add(message)
        print("BrianVision colour management: " + message)


def _prefs(**flag):
    try:
        return cmds.colorManagementPrefs(q=True, **flag)
    except Exception:
        return None


def enabled():
    return bool(ocio) and bool(_prefs(cmEnabled=True))


def config_path():
    """The OCIO config file the scene uses, with Maya's place-holders filled in."""
    path = _prefs(configFilePath=True) or ""
    resources = os.path.join(os.environ.get("MAYA_LOCATION", ""), "resources")
    path = path.replace("<MAYA_RESOURCES>", resources)
    path = os.path.normpath(os.path.expandvars(path)) if path else ""
    if path and not os.path.exists(path):
        # A scene saved on a PC with another Maya version points at that version's folder
        # (C:/Program Files/Autodesk/Maya2024/resources/...): use the same file of this Maya.
        tail = path.replace("\\", "/").split("/resources/", 1)
        if len(tail) == 2:
            here = os.path.normpath(os.path.join(resources, tail[1]))
            if os.path.exists(here):
                return here
    return path


def _config():
    """(config, key) for the scene's OCIO config; (None, "") when there is none."""
    if not enabled():
        return None, ""
    path = config_path()
    try:
        key = (path, os.path.getmtime(path))
    except OSError:
        _say("the OCIO config file '%s' can't be read; using the built-in conversions." % path)
        return None, ""
    if key not in _config_cache:
        _config_cache.clear()
        _answers.clear()
        _config_cache[key] = ocio.Config.CreateFromFile(path)
    return _config_cache[key], "%s|%s" % key


def rendering_space():
    return _prefs(renderingSpaceName=True) or ""


def display_and_view():
    """The scene's display and view names (Maya shows them as "view (display)")."""
    display, view = _prefs(displayName=True), _prefs(viewName=True)
    if display and view:
        return display, view
    name = _prefs(viewTransformName=True) or ""
    if name.endswith(")") and " (" in name:
        view, display = name[:-1].rsplit(" (", 1)
        return display, view
    return "", name


def _apply(cpu, values):
    """Run a flat list of r, g, b numbers through a processor."""
    data = array.array("f", values)
    cpu.applyRGB(data)
    return list(data)


def _inverse3(m):
    a, b, c, d, e, f, g, h, i = m
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-12:
        return None
    return [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det,
            (f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det,
            (d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]


def _srgb_decode(v):
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def rec709_matrix():
    """Nine numbers (rows) turning linear Rec.709 / sRGB colours into the rendering space.
    Empty when colour management is off or the config can't say."""
    config, key = _config()
    if not config:
        return []
    question = (key, "709", rendering_space())
    if question not in _answers:
        answer = []
        try:
            cpu = ocio.Config.GetProcessorFromBuiltinColorSpace(
                "lin_rec709_srgb", config, rendering_space()).getDefaultCPUProcessor()
            cols = _apply(cpu, [1, 0, 0, 0, 1, 0, 0, 0, 1])
            answer = [cols[0], cols[3], cols[6], cols[1], cols[4], cols[7], cols[2], cols[5], cols[8]]
        except Exception as error:
            _say("can't relate the rendering space '%s' to sRGB (%s)." % (rendering_space(), error))
        _answers[question] = answer
    return _answers[question]


def input_transform(name):
    """How a texture in colour space `name` becomes the rendering space.

    Returns [kind, 9 matrix numbers (rows), curve error, model error]:
      kind 0  data (Raw): never converted
      kind 1  linear values, then the matrix
      kind 2  sRGB-encoded values, then the matrix
      kind 3 / 4  as 1 / 2, but the space's real curve differs (curve error says how much, in
              0..1 values): the nearest of the two is used
      kind 5  the space can't be written as curve + matrix (a look-up style transform)
    Empty when colour management is off or the space isn't in the config."""
    config, key = _config()
    if not config or not name:
        return []
    question = (key, "in", name, rendering_space())
    if question in _answers:
        return _answers[question]
    answer = []
    try:
        space = config.getColorSpace(name)
        if space is None:
            _say("colour space '%s' isn't in the OCIO config." % name)
        elif space.isData():
            answer = [0.0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0]
        else:
            cpu = config.getProcessor(name, rendering_space()).getDefaultCPUProcessor()
            cols = _apply(cpu, [1, 0, 0, 0, 1, 0, 0, 0, 1])
            matrix = [cols[0], cols[3], cols[6], cols[1], cols[4], cols[7], cols[2], cols[5], cols[8]]
            inverse = _inverse3(matrix)
            if inverse is None:
                answer = [5.0] + matrix + [1.0, 1.0]
            else:
                # The curve: what a grey of value v becomes, undone by the matrix.
                steps = [k / 64.0 for k in range(65)]
                greys = _apply(cpu, [v for s in steps for v in (s, s, s)])
                curve = [inverse[0] * greys[3 * k] + inverse[1] * greys[3 * k + 1] + inverse[2] * greys[3 * k + 2]
                         for k in range(65)]
                err_linear = max(abs(curve[k] - steps[k]) for k in range(65))
                err_srgb = max(abs(curve[k] - _srgb_decode(steps[k])) for k in range(65))
                is_srgb = err_srgb < err_linear
                decode = _srgb_decode if is_srgb else (lambda v: v)
                curve_error = min(err_linear, err_srgb)
                # Does "curve, then matrix" reproduce the real transform on mixed colours?
                tests = [0.9, 0.1, 0.2, 0.1, 0.8, 0.3, 0.2, 0.3, 0.7, 0.5, 0.25, 0.75, 1.0, 0.6, 0.05, 0.3, 0.9, 0.9]
                real = _apply(cpu, tests)
                model_error = 0.0
                for t in range(0, len(tests), 3):
                    lin = [decode(v) for v in tests[t:t + 3]]
                    for row in range(3):
                        guess = sum(matrix[row * 3 + c] * lin[c] for c in range(3))
                        model_error = max(model_error, abs(guess - real[t + row]))
                if curve_error < 0.004:
                    kind = 2.0 if is_srgb else 1.0
                elif model_error > 0.02 and curve_error > 0.05:
                    kind = 5.0
                else:
                    kind = 4.0 if is_srgb else 3.0
                answer = [kind] + matrix + [curve_error, model_error]
    except Exception as error:
        _say("can't convert colour space '%s' (%s)." % (name, error))
    _answers[question] = answer
    return answer


def _cache_folder():
    folder = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "BrianVision", "ocio")
    os.makedirs(folder, exist_ok=True)
    return folder


def lut_position(index):
    """The scene value at table point `index` (0 .. LUT_SIZE - 1)."""
    import math
    lo, hi = math.log2(LUT_OFFSET), math.log2(LUT_MAX + LUT_OFFSET)
    return 2.0 ** (lo + (hi - lo) * index / (LUT_SIZE - 1)) - LUT_OFFSET


def _unclip(data, size):
    """The view clips each output channel to 0..1. Blending table points across that clip corner
    rounds it off (saturated greens showed red up to 27/255 too high). So, along each channel's own
    input axis, points that were clipped get the value the curve would have had, carried on in a
    straight line from the two nearest unclipped points; the Render View clips after blending.
    Measured against OCIO (ACES 1.0 SDR-video, 2000 random colours up to 8): 99% within 1.8/255,
    worst 14/255 on extreme colours (red 6x white with almost no blue). Neither this nor the
    linear storage helps alone (worst ~31/255 each)."""
    for c in range(3):
        # Table index of point (r, g, b) is ((b * size + g) * size + r); axis c has this stride:
        stride = (1, size, size * size)[c]
        others = [s for s in (1, size, size * size) if s != stride]
        for i in range(size):
            for j in range(size):
                start = i * others[0] + j * others[1]
                idx = [(start + k * stride) * 3 + c for k in range(size)]
                vals = [data[t] for t in idx]
                free = [k for k in range(size) if 0.0 < vals[k] < 1.0]
                if len(free) < 2:
                    continue
                a, b = free[0], free[1]
                slope = vals[b] - vals[a] if b == a + 1 else (vals[b] - vals[a]) / (b - a)
                for k in range(a):
                    if vals[k] <= 0.0 or vals[k] >= 1.0:
                        data[idx[k]] = vals[a] - slope * (a - k)
                a, b = free[-1], free[-2]
                slope = (vals[a] - vals[b]) / (a - b)
                for k in range(a + 1, size):
                    if vals[k] <= 0.0 or vals[k] >= 1.0:
                        data[idx[k]] = vals[a] + slope * (k - a)


def view_lut():
    """Bakes the scene's view transform (rendering space -> display + view) into a table file and
    returns its path; "" when colour management is off or it can't be made. Cached on disk.

    File: "BVLUT2\\0\\0", int size, float offset, float max, then size^3 x 3 floats (red changes
    fastest): the screen's values with the sRGB curve undone (display-linear). The Render View
    blends, clips to 0..1 and applies the sRGB curve. Clipped points are carried on (_unclip)."""
    config, key = _config()
    if not config:
        return ""
    display, view = display_and_view()
    space = rendering_space()
    question = (key, "view", space, display, view)
    if question in _answers and (not _answers[question] or os.path.exists(_answers[question])):
        return _answers[question]
    answer = ""
    try:
        name = hashlib.md5(repr(question + (LUT_SIZE, LUT_OFFSET, LUT_MAX, "BVLUT2")).encode("utf-8")).hexdigest() + ".bvlut"
        path = os.path.join(_cache_folder(), name)
        if not os.path.exists(path):
            transform = ocio.DisplayViewTransform(src=space, display=display, view=view)
            cpu = config.getProcessor(transform).getDefaultCPUProcessor()
            axis = [lut_position(i) for i in range(LUT_SIZE)]
            data = array.array("f", bytes(4 * 3 * LUT_SIZE ** 3))
            k = 0
            for b in axis:
                for g in axis:
                    for r in axis:
                        data[k] = r
                        data[k + 1] = g
                        data[k + 2] = b
                        k += 3
            cpu.applyRGB(data)
            # Stored linear (the screen's sRGB curve undone): blending encoded values overstated
            # channels near 0, where that curve is steep (up to 27/255 on saturated greens).
            for k in range(len(data)):
                data[k] = _srgb_decode(data[k]) if data[k] > 0.0 else 0.0
            _unclip(data, LUT_SIZE)
            with open(path + ".writing", "wb") as f:
                f.write(b"BVLUT2\0\0")
                f.write(struct.pack("<iff", LUT_SIZE, LUT_OFFSET, LUT_MAX))
                f.write(data.tobytes())
            os.replace(path + ".writing", path)
        answer = path
    except Exception as error:
        _say("can't build the view '%s' on display '%s' (%s); the Render View uses its built-in look."
             % (view, display, error))
        traceback.print_exc()
    _answers[question] = answer
    return answer


def summary():
    """One line for the Script Editor / tests: what the scene's colour management is."""
    if not enabled():
        return "colour management off"
    display, view = display_and_view()
    return "config %s | rendering space %s | display %s | view %s" % (config_path(), rendering_space(), display, view)
