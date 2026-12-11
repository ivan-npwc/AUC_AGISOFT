# -*- coding: utf-8 -*-
"""
AUC - model hexagons and the layers of the observer's manual count, for checking the automatic count.

The chosen count object decides the layers:
    Northern fur seal   hexagons "Hexagons"       points TF, F, AN, Bch
    Steller sea lion    hexagons "Hexagons SSL"   points TF, F, AN, SA, P, J
Random hexagons (auc_core/hexagons.py) are put inside the survey area (default: the polygon or layer named
Predict), outside the excluded area (default: named Exclude) and away from the hexagons already in the chunk
(of both species, so a point layer such as TF can serve both: a point belongs to the species of its hexagon).
Point layers that already exist are kept as they are.

Menu: "AUC/Create hexagons and count layers..."
"""
import math

from auc_metashape.common import (Metashape, _qt, chosen_polygons, dspin, exec_dialog, is_geographic, load_opts,
                                  main_window, message, polygon_choices, save_opts, HEXAGON_WORDS)

MENU = "AUC/Create hexagons and count layers..."
APP = "Hexagons"
DEFAULTS = {"species": "nfs", "count": 30, "area_m2": 160.0, "gap_m": 0.0}
HEX_COLOR = (255, 220, 0)
CODE_COLORS = {"TF": (220, 30, 30), "F": (255, 120, 200), "AN": (40, 170, 60), "Bch": (150, 60, 230),
               "SA": (255, 150, 0), "P": (0, 200, 255), "J": (140, 90, 40)}


def species_layers(species):
    from auc_core.manual_check import SPECIES_LAYERS
    d = SPECIES_LAYERS[species]
    return d["hexagons"], list(d["codes"]), d["name"]


def _group_of(sh):
    try:
        return sh.group
    except Exception:
        return None


def _find_group(shapes, label):
    low = label.strip().lower()
    for g in shapes.groups:
        if (g.label or "").strip().lower() == low:
            return g
    return None


def _hexagon_shapes(chunk, crs):
    """[(shape, Nx2 array, layer label)] of all hexagon layers of the chunk, in `crs`."""
    import numpy as np
    out = []
    if chunk.shapes is None:
        return out
    src = chunk.shapes.crs
    for sh in chunk.shapes:
        g = _group_of(sh)
        lab = (g.label or "").strip() if g is not None else ""
        if not any(w in lab.lower() for w in HEXAGON_WORDS) or lab.lower().startswith("auc "):
            continue
        try:
            if "Polygon" not in str(sh.geometry.type):
                continue
            ring = []
            for v in sh.geometry.coordinates[0]:
                v2 = Metashape.Vector([v.x, v.y])
                if src is not None and crs is not None and src.wkt != crs.wkt:
                    v2 = Metashape.CoordinateSystem.transform(v2, src, crs)
                ring.append((v2.x, v2.y))
            if len(ring) >= 3:
                out.append((sh, np.array(ring, np.float64), lab))
        except Exception:
            continue
    return out


def _units_per_m(crs, polys):
    if crs is not None and is_geographic(crs):
        import numpy as np
        lat = math.radians(float(np.vstack(polys)[:, 1].mean()))
        return (1.0 / (111320.0 * max(0.05, math.cos(lat))), 1.0 / 110540.0)
    return (1.0, 1.0)


def _polygon_geom(ring):
    vs = [Metashape.Vector([float(x), float(y)]) for x, y in ring]
    vs.append(vs[0])                                  # closed ring
    try:
        return Metashape.Geometry.Polygon(vs)
    except Exception:
        return Metashape.Geometry.Polygon([vs])


def create_layers(chunk, species, count, area_m2, area_choice, exclude_choice="", gap_m=0.0, replace=False,
                  seed=None):
    """Make the hexagons and the point layers of one count object in the chunk. Returns a dict for the report."""
    from auc_core.hexagons import random_hexagons, side_from_area
    hex_label, codes, name = species_layers(species)
    if chunk.shapes is None:
        raise RuntimeError("The chunk has no shapes: draw the survey area polygon (e.g. Predict) first.")
    shapes = chunk.shapes
    crs = shapes.crs
    area, area_names = chosen_polygons(chunk, crs, area_choice)
    if not area:
        raise RuntimeError("The survey area polygon was not found.")
    excl, excl_names = chosen_polygons(chunk, crs, exclude_choice) if exclude_choice else ([], [])
    upm = _units_per_m(crs, area)
    target = _find_group(shapes, hex_label)
    tkey = target.key if target is not None else None
    old = _hexagon_shapes(chunk, crs)
    mine = [o for o in old if tkey is not None and _group_of(o[0]) is not None and _group_of(o[0]).key == tkey]
    avoid = [p for sh, p, _ in old if not (replace and any(sh is m[0] for m in mine))]
    hexes, n_fit = random_hexagons(area, int(count), float(area_m2), upm, excl, avoid, gap_m, seed)
    if not hexes:
        raise RuntimeError("No hexagon of %.0f m2 fits inside %s%s." % (
            area_m2, ", ".join(area_names[:3]), " outside " + ", ".join(excl_names[:3]) if excl_names else ""))
    removed = 0
    if replace and mine:
        try:
            shapes.remove([m[0] for m in mine])
        except Exception:
            for m in mine:
                shapes.remove(m[0])
        removed = len(mine)
        mine = []
    if target is None:
        target = shapes.addGroup()
        target.label = hex_label
        try:
            target.color = HEX_COLOR
        except Exception:
            pass
    try:
        target.show_labels = True
    except Exception:
        pass
    start = 0
    for sh, _, _ in mine:
        try:
            start = max(start, int(str(sh.label).strip()))
        except Exception:
            pass
    start = max(start, len(mine))
    for i, ring in enumerate(hexes, start + 1):
        sh = shapes.addShape()
        sh.group = target
        sh.label = str(i)
        sh.geometry = _polygon_geom(ring)
        try:
            sh.attributes["species"] = species
            sh.attributes["area_m2"] = "%.1f" % float(area_m2)
        except Exception:
            pass
    made, kept = [], []
    for c in codes:
        if _find_group(shapes, c) is not None:
            kept.append(c)
            continue
        g = shapes.addGroup()
        g.label = c
        try:
            g.color = CODE_COLORS.get(c, (255, 255, 255))
        except Exception:
            pass
        made.append(c)
    s = side_from_area(area_m2)
    return {"species": name, "layer": hex_label, "n": len(hexes), "wanted": int(count), "fit": n_fit,
            "first": start + 1, "removed": removed, "kept_old": len(mine), "area_m2": float(area_m2), "side_m": s,
            "across_m": math.sqrt(3.0) * s, "area_names": area_names, "excl_names": excl_names, "made": made,
            "kept": kept, "codes": codes}


def _report(r):
    lst = lambda v: ", ".join(v[:4]) + (" and %d more" % (len(v) - 4) if len(v) > 4 else "")
    lines = ["%s: %d hexagons of %.0f m2 (side %.2f m, %.1f m across) in layer %s, numbered %d-%d."
             % (r["species"], r["n"], r["area_m2"], r["side_m"], r["across_m"], r["layer"], r["first"],
                r["first"] + r["n"] - 1)]
    if r["n"] < r["wanted"]:
        lines.append("Only %d of the %d hexagons fit: make them smaller, the gap smaller, or the area larger."
                     % (r["n"], r["wanted"]))
    lines.append("Placed at random inside %s%s; %d grid cells fit there."
                 % (lst(r["area_names"]), " and outside " + lst(r["excl_names"]) if r["excl_names"] else "", r["fit"]))
    if r["removed"]:
        lines.append("The %d hexagons that were in the layer were deleted." % r["removed"])
    elif r["kept_old"]:
        lines.append("The %d hexagons already in the layer are kept; the new ones do not touch them." % r["kept_old"])
    lines.append("Point layers of the manual count: %s%s." % (
        ", ".join(r["codes"]), (" (new: %s; already there: %s)" % (", ".join(r["made"]) or "-", ", ".join(r["kept"])))
        if r["kept"] else ""))
    lines.append("Put every animal inside a hexagon as a point in the layer of its category. When the project is "
                 "counted (AUC/Count sea lions and fur seals), the automatic count is checked against these points.")
    lines.append("Save the project to keep the new layers.")
    return "\n".join(lines)


def show_dialog():
    QtCore, QtWidgets = _qt()
    title = "AUC hexagons"
    chunk = Metashape.app.document.chunk
    if chunk is None:
        message(title, "No active chunk.", warning=True)
        return
    choices = polygon_choices(chunk)
    if not choices:
        message(title, "The chunk has no polygons. Draw the survey area polygon (e.g. Predict) first.", warning=True)
        return
    o = load_opts(APP, DEFAULTS)
    dlg = QtWidgets.QDialog(main_window())
    dlg.setWindowTitle("AUC: model hexagons and manual count layers")
    dlg.setMinimumWidth(max(560, dlg.fontMetrics().averageCharWidth() * 80))
    top = QtWidgets.QVBoxLayout(dlg)
    form = QtWidgets.QFormLayout()
    top.addLayout(form)
    cmb_sp = QtWidgets.QComboBox()
    cmb_sp.addItem("Northern fur seal", "nfs")
    cmb_sp.addItem("Steller sea lion", "ssl")
    cmb_sp.setCurrentIndex(1 if o["species"] == "ssl" else 0)
    form.addRow("Count object:", cmb_sp)
    lb_layers = QtWidgets.QLabel(); lb_layers.setWordWrap(True)
    form.addRow("Layers:", lb_layers)
    sp_n = QtWidgets.QSpinBox(); sp_n.setRange(1, 1000); sp_n.setValue(int(o["count"]))
    form.addRow("Number of hexagons:", sp_n)
    sp_a = dspin(5.0, 10000.0, 10.0, 1, float(o["area_m2"])); sp_a.setSuffix(" m2")
    lb_a = QtWidgets.QLabel()
    row_a = QtWidgets.QHBoxLayout(); row_a.addWidget(sp_a); row_a.addWidget(lb_a, 1)
    form.addRow("Hexagon area:", row_a)
    sp_gap = dspin(0.0, 500.0, 1.0, 1, float(o["gap_m"])); sp_gap.setSuffix(" m")
    sp_gap.setSpecialValueText("0 - hexagons may touch")
    form.addRow("Minimum gap between hexagons:", sp_gap)
    cmb_area = QtWidgets.QComboBox()
    for cid, text, _ in choices:
        cmb_area.addItem(text, cid)
    cmb_ex = QtWidgets.QComboBox()
    cmb_ex.addItem("None", "")
    for cid, text, _ in choices:
        cmb_ex.addItem(text, cid)

    def pick(cmb, word, offset):
        hits = [i for i, (cid, text, _) in enumerate(choices) if word in text.lower()]
        hits.sort(key=lambda i: not choices[i][0].startswith("g:"))    # a whole layer first
        if hits:
            cmb.setCurrentIndex(hits[0] + offset)
    pick(cmb_area, "predict", 0)
    pick(cmb_ex, "exclude", 1)
    form.addRow("Place inside:", cmb_area)
    form.addRow("Keep out of:", cmb_ex)
    cb_rep = QtWidgets.QCheckBox()
    form.addRow(cb_rep)
    lb = QtWidgets.QLabel(); lb.setWordWrap(True)
    top.addWidget(lb)
    bottom = QtWidgets.QHBoxLayout()
    bt_ok = QtWidgets.QPushButton("Create"); bt_ok.setDefault(True)
    bt_close = QtWidgets.QPushButton("Close")
    bottom.addStretch(1); bottom.addWidget(bt_ok); bottom.addWidget(bt_close)
    top.addLayout(bottom)

    state = {"n_old": 0}

    def refresh(*_):
        from auc_core.hexagons import side_from_area
        sp = cmb_sp.currentData()
        hex_label, codes, _ = species_layers(sp)
        shapes = chunk.shapes
        have = [c for c in codes if shapes is not None and _find_group(shapes, c) is not None]
        lb_layers.setText("hexagons <b>%s</b>; points <b>%s</b>%s" % (
            hex_label, ", ".join(codes), " (already there: %s - kept)" % ", ".join(have) if have else ""))
        s = side_from_area(sp_a.value())
        lb_a.setText("side %.2f m, %.1f m across" % (s, math.sqrt(3.0) * s))
        n_old = 0
        g = _find_group(shapes, hex_label) if shapes is not None else None
        if g is not None:
            n_old = sum(1 for sh in shapes if _group_of(sh) is not None and _group_of(sh).key == g.key)
        state["n_old"] = n_old
        cb_rep.setVisible(n_old > 0)
        cb_rep.setText("Delete the %d hexagons already in layer %s (else the new ones are added to them)"
                       % (n_old, hex_label))
        warn = "<span style='color:#b04000'>%s</span>"
        if not cmb_area.currentData():
            lb.setText(warn % "Choose the survey area polygon.")
        elif cmb_ex.currentData() and cmb_ex.currentData() == cmb_area.currentData():
            lb.setText(warn % "The area to keep out of is the survey area itself.")
        else:
            lb.setText("Hexagons are cells of a regular grid at a random offset, chosen at random among those wholly "
                       "inside the area; they do not touch the excluded area or other hexagons (of either species).")
        bt_ok.setEnabled(bool(cmb_area.currentData()) and cmb_ex.currentData() != cmb_area.currentData())
    for w in (cmb_sp, cmb_area, cmb_ex):
        w.currentIndexChanged.connect(refresh)
    sp_a.valueChanged.connect(refresh)
    bt_ok.clicked.connect(dlg.accept)
    bt_close.clicked.connect(dlg.reject)
    refresh()
    if not exec_dialog(dlg):
        return
    o.update(species=cmb_sp.currentData(), count=sp_n.value(), area_m2=sp_a.value(), gap_m=sp_gap.value())
    save_opts(APP, o)
    try:
        r = create_layers(chunk, o["species"], o["count"], o["area_m2"], cmb_area.currentData(),
                          cmb_ex.currentData() or "", o["gap_m"], state["n_old"] > 0 and cb_rep.isChecked())
    except Exception as e:
        import traceback
        traceback.print_exc()
        message(title, str(e), warning=True)
        return
    r["area_names"] = [cmb_area.currentText()]                   # names with their layer, as in the window
    r["excl_names"] = [cmb_ex.currentText()] if cmb_ex.currentData() else []
    txt = _report(r)
    print(txt)
    message(title, txt, warning=r["n"] < r["wanted"])
