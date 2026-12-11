# -*- coding: utf-8 -*-
"""
Helpers of the AUC Metashape plugin: Qt, progress window, settings, results folder, coordinate
systems, selected polygons, code reload.
"""
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import Metashape  # noqa: E402

DEPS = [("numpy", "numpy"), ("onnxruntime", "onnxruntime"), ("cv2", "opencv-python-headless")]
SETTINGS_ORG = "AUC"


# =====================================================================
#                         Qt, windows, settings
# =====================================================================
def _qt():
    try:
        from PySide2 import QtCore, QtWidgets
    except ImportError:
        from PySide6 import QtCore, QtWidgets
    return QtCore, QtWidgets


def main_window():
    _, QtWidgets = _qt()
    app = QtWidgets.QApplication.instance()
    return app.activeWindow() if app else None


def check_deps(title):
    """Message and False if numpy/onnxruntime/opencv are missing in Metashape's Python."""
    miss, errs = [], []
    for mod, pkg in DEPS:
        try:
            __import__(mod)
        except ImportError as e:
            miss.append(pkg)
            if getattr(e, "name", None) != mod:      # installed but does not load (a DLL missing, a broken copy)
                errs.append("%s: %s" % (mod, e))
        except Exception as e:
            miss.append(pkg)
            errs.append("%s: %s" % (mod, e))
    if miss:
        message(title, "Missing Python packages: %s.%s\nClose Metashape, run install_metashape.bat from\n%s\n"
                       "and start Metashape again." % (", ".join(miss), "".join("\n" + t for t in errs), REPO),
                warning=True)
        return False
    return True


def exec_dialog(dlg):
    run = dlg.exec_ if hasattr(dlg, "exec_") else dlg.exec
    return run()


def html_text(text):
    """Plain text -> HTML for text_box: escaped, line breaks kept."""
    from xml.sax.saxutils import escape
    return "<br>".join(escape(line) for line in str(text).split("\n"))


def text_box(title, html, buttons=(), warning=False):
    """Message window that always fits its text: the text wraps (long paths too) and the window grows
    up to 70% of the screen height, then scrolls. Returns the text of the pressed button (or None)."""
    QtCore, QtWidgets = _qt()
    dlg = QtWidgets.QDialog(main_window())
    dlg.setObjectName("auc_text_box")
    dlg.setWindowTitle(title)
    lay = QtWidgets.QVBoxLayout(dlg)
    lay.setContentsMargins(16, 14, 16, 12)
    tb = QtWidgets.QTextBrowser()
    tb.setOpenExternalLinks(False)
    tb.setFrameShape(QtWidgets.QFrame.NoFrame)
    tb.setStyleSheet("QTextBrowser { background: transparent; }")
    try:
        from PySide2.QtGui import QTextOption
    except ImportError:
        from PySide6.QtGui import QTextOption
    tb.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
    if warning:
        html = "<p style='color:#b04000'><b>Warning</b></p>" + html
    tb.setHtml(html)
    fm = tb.fontMetrics()
    width = max(560, min(fm.averageCharWidth() * 92, 900))
    tb.document().setTextWidth(width)
    try:
        screen_h = dlg.screen().availableGeometry().height()
    except Exception:
        screen_h = 900
    height = int(min(tb.document().size().height() + 2 * fm.lineSpacing(), screen_h * 0.7))
    tb.setMinimumWidth(width + 24)
    tb.setFixedHeight(height)          # QTextBrowser would otherwise take its default ~190 px for 2 lines
    lay.addWidget(tb)
    row = QtWidgets.QHBoxLayout()
    row.addStretch(1)
    pressed = {"b": None}
    for name in list(buttons) + ["Close"]:
        b = QtWidgets.QPushButton(name)
        b.setMinimumWidth(fm.horizontalAdvance(name) + 32 if hasattr(fm, "horizontalAdvance") else 110)

        def click(_=False, name=name):
            pressed["b"] = None if name == "Close" else name
            dlg.accept()
        b.clicked.connect(click)
        row.addWidget(b)
    lay.addLayout(row)
    exec_dialog(dlg)
    return pressed["b"]


def message(title, text, warning=False):
    try:
        text_box(title, html_text(text), warning=warning)
    except Exception:
        print("%s: %s" % (title, text))


def result_box(title, text, buttons=()):
    """Plain-text message with extra action buttons; returns the text of the pressed one (or None)."""
    return text_box(title, html_text(text), buttons)


def open_folder(path):
    try:
        if hasattr(os, "startfile"):
            os.startfile(path)
        else:
            import subprocess
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])
    except Exception as e:
        print("AUC: cannot open %s (%s)" % (path, e))


def show_results(title, html, folder):
    """Result window (HTML) + "Open results folder" (keeps the window open)."""
    while text_box(title, html, ["Open results folder"]) == "Open results folder":
        open_folder(folder)


def fmt_time(seconds):
    return "%d s" % round(seconds) if seconds < 90 else "%.1f min" % (seconds / 60.0)


def fallback_results_root():
    return os.path.join(os.path.expanduser("~"), "AUC_results")


def results_dir(stamp, doc_path=None):
    """New folder for one run: <project folder>/<project name>_auc/<YYYY-mm-dd_HH-MM-SS>/.
    doc_path: the project (default: the open one). Without a saved project, or when the project folder cannot be
    written (a read-only disk or network folder): <home>/AUC_results/<project name>/..."""
    doc_path = doc_path or Metashape.app.document.path or ""
    roots = [os.path.splitext(doc_path)[0] + "_auc"] if doc_path else []
    home = fallback_results_root()
    roots.append(os.path.join(home, os.path.splitext(os.path.basename(doc_path))[0]) if doc_path else home)
    err = None
    for root in roots:
        base = os.path.join(root, stamp.strftime("%Y-%m-%d_%H-%M-%S"))
        path, n = base, 1
        while os.path.exists(path):
            n += 1
            path = "%s_%d" % (base, n)
        try:
            os.makedirs(path)
        except OSError as e:
            err = e
            continue
        if err is not None:
            print("AUC: the results cannot be written next to the project (%s) - they are in %s" % (err, path))
        return path
    raise err


def write_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")


def load_opts(app_name, defaults):
    """Dialog values remembered between runs (QSettings), typed like the defaults."""
    QtCore, _ = _qt()
    st = QtCore.QSettings(SETTINGS_ORG, app_name)
    out = {}
    for k, v in defaults.items():
        val = st.value(k, v)
        try:
            out[k] = (str(val).lower() in ("1", "true")) if isinstance(v, bool) else type(v)(val)
        except Exception:
            out[k] = v
    return out


def save_opts(app_name, opts):
    QtCore, _ = _qt()
    st = QtCore.QSettings(SETTINGS_ORG, app_name)
    for k, v in opts.items():
        st.setValue(k, v)


def dspin(lo, hi, step, dec, val):
    _, QtWidgets = _qt()
    s = QtWidgets.QDoubleSpinBox(); s.setRange(lo, hi); s.setSingleStep(step); s.setDecimals(dec); s.setValue(val)
    return s


def reload_code():
    """Re-read the plugin files without restarting Metashape (Reload code button)."""
    import importlib
    for name in ("auc_core.geometry", "auc_core.readers", "auc_core.devices", "auc_core.pipeline", "auc_core.harems",
                 "auc_core.manual_check", "auc_core.hexagons", "auc_core", "auc_metashape.common", "auc_metashape.ortho",
                 "auc_metashape.hexagons_tool", "auc_metashape.plugin"):
        if name in sys.modules:
            importlib.reload(sys.modules[name])
    import auc_metashape
    auc_metashape.register()
    print("AUC: plugin code reloaded from", REPO)


def make_progress(parent, title="AUC"):
    """Progress window: text (3 lines), bar, Stop button."""
    QtCore, QtWidgets = _qt()

    class Progress(QtWidgets.QDialog):
        def __init__(self):
            super().__init__(parent)
            self.setWindowTitle(title)
            self.setModal(True)
            self.setMinimumWidth(max(600, self.fontMetrics().averageCharWidth() * 80))
            lay = QtWidgets.QVBoxLayout(self)
            lay.setContentsMargins(16, 14, 16, 14)
            lay.setSpacing(10)
            self.label = QtWidgets.QLabel("Starting...")
            self.label.setWordWrap(True)
            self.label.setMinimumHeight(self.label.fontMetrics().lineSpacing() * 4 + 4)   # counts of 4 classes may wrap
            self.label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
            self.bar = QtWidgets.QProgressBar()
            self.bar.setRange(0, 1000)
            self.btn = QtWidgets.QPushButton("Stop")
            self.btn.setMinimumWidth(90)
            self.btn.clicked.connect(self._cancel)
            row = QtWidgets.QHBoxLayout()
            row.addStretch(1)
            row.addWidget(self.btn)
            lay.addWidget(self.label)
            lay.addWidget(self.bar)
            lay.addLayout(row)
            self._canceled = False
            self.adjustSize()

        def _cancel(self):
            self._canceled = True
            self.btn.setEnabled(False)
            self.label.setText("Stopping after the current step...")

        def closeEvent(self, e):  # the window cross works like Stop
            self._cancel()
            e.ignore()

        def setValue(self, v):
            self.bar.setValue(int(v))

        def setLabelText(self, t):
            if not self._canceled:
                self.label.setText(t)

        def wasCanceled(self):
            return self._canceled

        def finish(self):
            self._canceled = True
            self.hide()
            self.deleteLater()

    return Progress()


# =====================================================================
#                  coordinate systems and selected polygons
# =====================================================================
def is_geographic(crs):
    try:
        return crs.wkt.strip().upper().startswith(("GEOGCS", "GEOGCRS", "GEOGRAPHICCRS"))
    except Exception:
        return False


def units_per_m(ortho):
    """CRS units per metre (x, y) at the orthomosaic."""
    if is_geographic(ortho.crs):
        lat = math.radians((ortho.top + ortho.bottom) / 2.0)
        return (1.0 / (111320.0 * max(0.05, math.cos(lat))), 1.0 / 110540.0)
    return (1.0, 1.0)


def raster_res_m(ortho):
    """Pixel size of the orthomosaic in metres. ortho.resolution is already in metres (the value Metashape
    shows, e.g. 6.36 mm/pix); resolution_x is in CRS units (degrees for WGS 84) - converted at the latitude."""
    rx = getattr(ortho, "resolution_x", None)
    if rx:
        return float(rx) / units_per_m(ortho)[0]
    return float(ortho.resolution)


def to_wgs84(pts, crs):
    """CRS coordinates -> [(lon, lat)], or None."""
    try:
        if crs is not None and crs.name.strip().upper() in ("WGS 84", "WGS84") and is_geographic(crs):
            return [(float(x), float(y)) for x, y in pts]
        wgs = Metashape.CoordinateSystem("EPSG::4326")
        out = []
        for x, y in pts:
            v = Metashape.CoordinateSystem.transform(Metashape.Vector([float(x), float(y), 0.0]), crs, wgs)
            out.append((v.x, v.y))
        return out
    except Exception:
        return None


def selected_polygons(chunk, crs):
    """Selected polygon shapes of the chunk as Nx2 arrays in `crs`."""
    return shape_polygons(chunk, crs, lambda sh: getattr(sh, "selected", False))


# names that mark a fur seal rookery (harems: bulls and females); label of the shape or of its layer
ROOKERY_WORDS = ("rook", "лежбищ", "гарем", "harem", "breeding")


def _is_rookery(sh):
    names = [getattr(sh, "label", "") or ""]
    try:
        if sh.group is not None:
            names.append(sh.group.label or "")
    except Exception:
        pass
    names = [n.lower() for n in names]
    if any(n.startswith("auc ") for n in names):
        return False
    return any(w in n for n in names for w in ROOKERY_WORDS)


def _is_polygon(sh):
    try:
        return "Polygon" in str(sh.geometry.type)
    except Exception:
        return False


def _shape_name(sh, n, with_layer=True):
    lab = (getattr(sh, "label", "") or "").strip()
    try:
        grp = sh.group.label.strip() if sh.group is not None else ""
    except Exception:
        grp = ""
    if not lab:
        lab = "polygon %d" % n
    return "%s  (layer: %s)" % (lab, grp) if with_layer and grp and grp != lab else lab


def polygon_choices(chunk, skip_layer=None):
    """Rookery choices for the dialog: [(id, text, looks_like_rookery)].
    id "s:<key>" - one polygon, "g:<key>" - all polygons of a layer (only for layers with several).
    skip_layer: the polygons of layers whose name starts with this are left out."""
    out, groups = [], {}
    if chunk.shapes is None:
        return out
    n = 0
    for sh in chunk.shapes:
        if not _is_polygon(sh):
            continue
        if skip_layer:
            try:
                if sh.group is not None and (sh.group.label or "").startswith(skip_layer):
                    continue
            except Exception:
                pass
        n += 1
        out.append(("s:%s" % sh.key, _shape_name(sh, n), _is_rookery(sh)))
        try:
            g = sh.group
            if g is not None:
                groups.setdefault(g.key, [g.label or "", 0, False])
                groups[g.key][1] += 1
                groups[g.key][2] |= _is_rookery(sh)
        except Exception:
            pass
    for key, (label, cnt, rk) in groups.items():
        if cnt > 1:
            out.append(("g:%s" % key, "All %d polygons of layer %s" % (cnt, label), rk))
    out.sort(key=lambda c: (not c[2], not c[0].startswith("g:"), c[1].lower()))   # rookery-like first
    return out


def chosen_polygons(chunk, crs, choice):
    """Polygons (Nx2 in `crs`) and their names for a polygon_choices id."""
    if not choice or ":" not in str(choice):
        return [], []
    kind, key = str(choice).split(":", 1)
    names = []

    def pick(sh):
        try:
            ok = str(sh.key) == key if kind == "s" else (sh.group is not None and str(sh.group.key) == key)
        except Exception:
            ok = False
        if ok:
            names.append(_shape_name(sh, len(names) + 1, with_layer=False))
        return ok
    return shape_polygons(chunk, crs, pick), names


def choice_desc(chunk, choice):
    """A polygon_choices id as names, to find the same choice in another project:
    ("g", layer label) or ("s", polygon label, layer label); None if not found."""
    if not choice or ":" not in str(choice) or chunk.shapes is None:
        return None
    kind, key = str(choice).split(":", 1)
    for sh in chunk.shapes:
        try:
            grp = sh.group.label if sh.group is not None else ""
            if kind == "g" and sh.group is not None and str(sh.group.key) == key:
                return ("g", grp or "")
            if kind == "s" and str(sh.key) == key:
                return ("s", sh.label or "", grp or "")
        except Exception:
            continue
    return None


def choice_find(chunk, desc):
    """The polygon_choices id in this chunk for a choice_desc; else the first rookery-like choice; else ""."""
    if desc and chunk.shapes is not None:
        for sh in chunk.shapes:
            try:
                if not _is_polygon(sh):
                    continue
                grp = sh.group.label if sh.group is not None else ""
                if desc[0] == "g" and sh.group is not None and (grp or "") == desc[1]:
                    return "g:%s" % sh.group.key
                if desc[0] == "s" and (sh.label or "") == desc[1] and (grp or "") == desc[2]:
                    return "s:%s" % sh.key
            except Exception:
                continue
    if desc:
        ch = [c for c in polygon_choices(chunk) if c[2]]
        if ch:
            return ch[0][0]
    return ""


# layers of the manual count: model hexagons (polygons) and the observer's points, one layer per category
HEXAGON_WORDS = ("hexagon", "гексагон")


def manual_count_shapes(chunk, crs):
    """Model hexagons and the observer's points of the chunk, in `crs`:
    ([(hexagon label, Nx2 array, species, layer label)], [(x, y, category, species or None)]).
    Hexagons: polygons of a layer whose name contains Hexagon (a sea lion one if it also has SSL / sea lion);
    points: point layers named like a category - "TF", or with the species, "SSL TF" / "NFS TF". A point layer
    without the species belongs to the species of the hexagon the point lies in (auc_core.manual_check)."""
    import numpy as np
    from auc_core.manual_check import hexagon_species, layer_code
    hexes, pts = [], []
    if chunk.shapes is None:
        return hexes, pts
    src = chunk.shapes.crs

    def xy(v):
        v2 = Metashape.Vector([v.x, v.y])
        if src is not None and crs is not None and src.wkt != crs.wkt:
            v2 = Metashape.CoordinateSystem.transform(v2, src, crs)
        return v2.x, v2.y
    for sh in chunk.shapes:
        try:
            grp = (sh.group.label or "").strip() if sh.group is not None else ""
            g = sh.geometry
            t = str(g.type)
        except Exception:
            continue
        gl = grp.lower()
        if gl.startswith("auc "):
            continue
        try:
            if "Polygon" in t and any(w in gl for w in HEXAGON_WORDS):
                ring = [xy(v) for v in g.coordinates[0]]
                if len(ring) >= 3:
                    hexes.append(((sh.label or "").strip() or str(len(hexes) + 1), np.array(ring, np.float64),
                                  hexagon_species(grp), grp))
            elif "Point" in t:
                lc = layer_code(grp)
                if lc:
                    c = g.coordinates
                    v = c if hasattr(c, "x") else c[0]
                    pts.append(xy(v) + (lc[1], lc[0]))
        except Exception:
            continue
    return hexes, pts


def survey_date(chunk, doc_path=None):
    """Date of the survey: (datetime.date, where it came from) or (None, "").
    From the photos (EXIF DateTimeOriginal of the first cameras), else from a YYYYMMDD in the project's file or
    folder name (the surveys are named like 20260620_121126)."""
    import datetime
    import re
    for cam in list(getattr(chunk, "cameras", []) or [])[:20]:
        try:
            meta = cam.photo.meta
            for key in ("Exif/DateTimeOriginal", "Exif/DateTime", "Xmp/DateTimeOriginal"):
                v = meta[key] if key in meta.keys() else None
                m = re.match(r"\s*(\d{4})[:\-](\d{2})[:\-](\d{2})", str(v or ""))
                if m:
                    return datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3))), "photos"
        except Exception:
            continue
    path = doc_path or getattr(getattr(chunk, "document", None), "path", "") or ""
    for part in reversed(os.path.normpath(path).split(os.sep)) if path else []:
        m = re.search(r"(20\d{2})(\d{2})(\d{2})", part)
        if m:
            try:
                return datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3))), "project name"
            except ValueError:
                continue
    return None, ""


def list_projects(work_dir):
    """Project folders of the working folder: [(folder name, .psx path)]. A folder holds one survey; its project
    is <folder>/<folder>.psx, else its only (or first) .psx."""
    out = []
    try:
        names = sorted(os.listdir(work_dir))
    except Exception:
        return out
    for name in names:
        d = os.path.join(work_dir, name)
        if not os.path.isdir(d):
            continue
        try:
            psx = sorted(f for f in os.listdir(d) if f.lower().endswith(".psx"))
        except Exception:
            continue
        if not psx:
            continue
        same = [f for f in psx if os.path.splitext(f)[0].lower() == name.lower()]
        out.append((name, os.path.join(d, (same or psx)[0])))
    return out


def same_path(a, b):
    try:
        return os.path.normcase(os.path.abspath(a or "")) == os.path.normcase(os.path.abspath(b or ""))
    except Exception:
        return False


def rookery_polygons(chunk, crs):
    """The first rookery-like choice (named like Rookery): polygons and names."""
    ch = [c for c in polygon_choices(chunk) if c[2]]
    return chosen_polygons(chunk, crs, ch[0][0]) if ch else ([], [])


def shape_polygons(chunk, crs, want):
    """Polygon shapes of the chunk for which want(shape) is true, as Nx2 arrays in `crs`."""
    import numpy as np
    polys = []
    if chunk.shapes is None:
        return polys
    src = chunk.shapes.crs
    for sh in chunk.shapes:
        try:
            if "Polygon" not in str(sh.geometry.type) or not want(sh):
                continue
        except Exception:
            continue
        try:
            g = sh.geometry
            if "Polygon" not in str(g.type):
                continue
            pts = []
            for v in g.coordinates[0]:
                v2 = Metashape.Vector([v.x, v.y])
                if src is not None and crs is not None and src.wkt != crs.wkt:
                    v2 = Metashape.CoordinateSystem.transform(v2, src, crs)
                pts.append([v2.x, v2.y])
            if len(pts) >= 3:
                polys.append(np.array(pts, np.float64))
        except Exception:
            continue
    return polys
