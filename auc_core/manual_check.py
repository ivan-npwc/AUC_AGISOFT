# -*- coding: utf-8 -*-
"""Check of the automatic count against the observer's manual count in the model hexagons.

The manual count is a set of points, one per animal, in point layers named by the observer's categories.
It covers only the model hexagons, so the check uses only the animals inside them. Each species has its
own hexagons and layers (create_layers in the plugin makes them):

  Northern fur seal   hexagons "Hexagons"       points TF, F, AN, Bch (older projects also TN)
  Steller sea lion    hexagons "Hexagons SSL"   points TF, F, AN, SA, P, J (also TN)

A hexagon layer is a sea lion one if its name has SSL / sea lion / сивуч in it. A point belongs to the species
of the hexagon it lies in, so one layer TF serves both; a layer may also name its species ("SSL TF", "NFS TF").
The tool keeps the hexagons of the two species apart. Each count object is checked on its own (OBJECTS): fur
seal adults, sea lion adults and juveniles, sea lion pups:

  * numbers: manual and automatic count in every hexagon and in all of them;
  * points: an automatic point and a manual one closer than the match radius are the same animal (each
    point is used once, the closest pairs first). Unmatched manual points were missed; unmatched
    automatic points are extra (false finds, or animals the observer did not mark);
  * categories: for the matched animals, the observer's category against the automatic class.
"""
import numpy as np

from .geometry import point_in_polys
from .pipeline import GROUPS, SSL_GROUPS

# layers the hexagon tool creates for each species: hexagon layer, point layer prefix, categories
SPECIES_LAYERS = {
    "nfs": {"name": "Northern fur seal", "hexagons": "Hexagons", "prefix": "", "codes": ("TF", "F", "AN", "Bch")},
    "ssl": {"name": "Steller sea lion", "hexagons": "Hexagons SSL", "prefix": "SSL ",
            "codes": ("TF", "F", "AN", "SA", "P", "J")},
}
READ_CODES = {"nfs": ("TF", "TN", "AN", "F", "Bch", "P"), "ssl": ("TF", "TN", "F", "AN", "SA", "P", "J")}
SSL_WORDS = ("ssl", "sea lion", "сивуч")

# count objects: key, species, title, manual categories, automatic classes
OBJECTS = [
    ("nfs_adult", "nfs", "adult fur seals", ("TF", "TN", "AN", "F", "Bch"),
     ("nfs_adult", "nfs_bull", "nfs_female", "nfs_bachelor", "nfs_juvenile")),
    ("ssl_adult", "ssl", "sea lion adults and juveniles", ("TF", "TN", "F", "AN", "SA", "J"),
     ("ssl_adult", "ssl_harem_bull", "ssl_territorial", "ssl_female", "ssl_bull", "ssl_subadult", "ssl_juvenile")),
    ("ssl_pup", "ssl", "sea lion pups", ("P",), ("ssl_pup",)),
    ("nfs_pup", "nfs", "fur seal pups", ("P",), ("nfs_pup",)),
]
MANUAL_CODES = OBJECTS[0][3]                          # fur seal adults (kept for older callers)
FUR_KEYS = OBJECTS[0][4]
SHORT = {"nfs_adult": "adult", "ssl_adult": "adult"}       # column names: the observer's codes of the groups
SHORT.update({g[0]: g[3] for g in GROUPS + SSL_GROUPS})
SHORT["ssl_pup"] = "P"
RADIUS_MIN_M, RADIUS_MAX_M = 0.5, 1.2


def hexagon_species(label):
    """Species of a hexagon layer (its name contains Hexagon)."""
    low = (label or "").lower()
    return "ssl" if any(w in low for w in SSL_WORDS) else "nfs"


def layer_code(label):
    """Point layer name -> (species, category) or None: "SSL TF" -> ("ssl", "TF"), "NFS TF" -> ("nfs", "TF"),
    "TF" -> (None, "TF") - the species of the hexagon the point lies in."""
    low = (label or "").strip().lower()
    for sp, pre in (("ssl", "ssl "), ("nfs", "nfs ")):
        if low.startswith(pre):
            rest = low[len(pre):].strip()
            for c in READ_CODES[sp]:
                if c.lower() == rest:
                    return sp, c
            return None
    for c in READ_CODES["nfs"] + READ_CODES["ssl"]:
        if c.lower() == low:
            return None, c
    return None


# codes only one species uses: they tell whose a whole count without the species in the layer names is
# (P - pups - both species have)
ONLY_SSL, ONLY_NFS = ("SA", "J"), ("Bch",)
# per-class rows of the check: (code, the observer's codes, automatic classes)
CLASS_ROWS = {
    "nfs_adult": [("TF", ("TF", "TN"), ("nfs_bull",)), ("F", ("F",), ("nfs_female",)),
                  ("AN", ("AN",), ("nfs_bachelor",)), ("Bch", ("Bch",), ("nfs_juvenile",))],
    "ssl_adult": [("TF", ("TF",), ("ssl_harem_bull",)), ("TN", ("TN",), ("ssl_territorial",)),
                  ("F", ("F",), ("ssl_female",)), ("AN", ("AN",), ("ssl_bull",)), ("SA", ("SA",), ("ssl_subadult",)),
                  ("J", ("J",), ("ssl_juvenile",))],
    "ssl_pup": [("P", ("P",), ("ssl_pup",))],
    "nfs_pup": [("P", ("P",), ("nfs_pup",))],
}


def path_species(path):
    """Species named in a project path (H:\\SSL_DB\\... or H:\\NFS_DB\\...), or None if none or both."""
    low = (path or "").lower().replace("\\", "/")
    ssl = any(w in low for w in ("ssl", "sea_lion", "sea lion", "сивуч"))
    nfs = any(w in low for w in ("nfs", "fur_seal", "fur seal", "котик"))
    return ("ssl" if ssl else "nfs") if ssl != nfs else None


def whole_species(manual, hexes, hint=None):
    """Manual points outside every hexagon - a whole count: whose is it? Layers named with the species ("SSL TF")
    say it; plain codes ("TF") - by the codes that only one species has (SA, J - sea lion; Bch - fur seal), else by
    hint (the species in the project path). Returns ({species: [(x, y, code)]}, note or "")."""
    polys = [p for _, p, _, _ in hexes]
    out = [m for m in manual if not polys or not point_in_polys(m[0], m[1], polys)]
    res = {}
    for x, y, c, s in out:
        if s:
            res.setdefault(s, []).append((x, y, c))
    plain = [(x, y, c) for x, y, c, s in out if not s]
    if not plain:
        return res, ""
    codes = set(c for _, _, c in plain)
    ssl, nfs = bool(codes & set(ONLY_SSL)), bool(codes & set(ONLY_NFS))
    if ssl != nfs:
        sp = "ssl" if ssl else "nfs"
    elif not ssl and hint in ("ssl", "nfs"):
        sp = hint
    else:
        return res, ("The manual points outside the hexagons (layers %s) are not checked: whose they are - sea lion "
                     "or fur seal - is not clear from the codes%s. Name the layers with the species, like SSL TF or "
                     "NFS P." % (", ".join(sorted(codes)), " (both species' codes are there)" if ssl else
                                 " or the project path"))
    res.setdefault(sp, []).extend(plain)
    return res, ""


def check_all(hexes, manual, animals, keys, upm=(1.0, 1.0), region_polys=None, notes=None, path=None):
    """Every count object whose model ran (keys: model keys) and whose hexagons hold manual points; with no
    hexagons of a species, its whole count (the manual points outside the hexagons, the counted area only).
    hexes, manual: as common.manual_count_shapes gives them; path: the project path (its species, if the codes do
    not tell). Returns [compare() dicts with "layer"]; notes (a list) gets the reasons a whole count was left out."""
    out = []
    whole, note = whole_species(manual, hexes, path_species(path))
    for obj in OBJECTS:
        if obj[0] not in keys:
            continue
        sp = obj[1]
        hx = [(n, p) for n, p, s, _ in hexes if s == sp]
        layers = sorted(set(l for _, _, s, l in hexes if s == sp))
        if hx:
            mp = [(x, y, c) for x, y, c, s in manual if s in (sp, None)]
            mc = compare(hx, mp, animals, upm, region_polys=region_polys, obj=obj) if mp else None
            if mc:
                mc["layer"] = ", ".join(layers)
        elif whole.get(sp):
            mc = compare([("whole count", None)], whole[sp], animals, upm, region_polys=region_polys, obj=obj)
            if mc:
                mc["layer"] = "the whole count, layers %s" % ", ".join(
                    c for c in obj[3] if c in mc["manual_by_category"])
        else:
            mc = None
        if mc:
            out.append(mc)
    if note and notes is not None:
        notes.append(note)
    return out


def match_radius_m(animals, keys=FUR_KEYS):
    """The median body length of the automatic animals of these classes (box length if the body was not
    measured), 0.5-1.2 m. On 20260620_085126 (fur seals) the number of matches is the same for any radius
    from 0.6 to 1.0 m."""
    v = [a.get("body_len_m") or a.get("len_m") for a in animals if a["cls"] in keys]
    v = [x for x in v if x]
    r = float(np.median(v)) if v else 0.8
    return float(min(RADIUS_MAX_M, max(RADIUS_MIN_M, r)))


def _pairs_within(m_m, a_m, r):
    """All (i, j, d) with |m_m[i] - a_m[j]| <= r (points in metres), by a grid of r-sized cells."""
    ka = np.floor(a_m / r).astype(np.int64)
    grid = {}
    for j, c in enumerate(map(tuple, ka)):
        grid.setdefault(c, []).append(j)
    ii, jj = [], []
    for i, (cx, cy) in enumerate(np.floor(m_m / r).astype(np.int64)):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                js = grid.get((cx + dx, cy + dy))
                if js:
                    ii.extend([i] * len(js)); jj.extend(js)
    ii, jj = np.array(ii, np.int64), np.array(jj, np.int64)
    if not len(ii):
        return ii, jj, np.zeros(0)
    d = np.hypot(m_m[ii, 0] - a_m[jj, 0], m_m[ii, 1] - a_m[jj, 1])
    k = d <= r
    return ii[k], jj[k], d[k]


def _match(m_xy, a_xy, upm, radius_m):
    """Greedy one-to-one matching, closest pairs first. Returns [(i_manual, j_auto, dist_m)]."""
    if not len(m_xy) or not len(a_xy):
        return []
    s = np.array([1.0 / upm[0], 1.0 / upm[1]])
    ii, jj, d = _pairs_within(np.asarray(m_xy, np.float64) * s, np.asarray(a_xy, np.float64) * s, radius_m)
    order = np.argsort(d, kind="stable")
    used_m, used_a, out = set(), set(), []
    for k in order:
        i, j = int(ii[k]), int(jj[k])
        if i in used_m or j in used_a:
            continue
        used_m.add(i); used_a.add(j)
        out.append((i, j, float(d[k])))
    return out


def compare(hexagons, manual, animals, upm=(1.0, 1.0), radius_m=None, region_polys=None, obj=None):
    """hexagons: [(name, Nx2 array)]; manual: [(x, y, category)]; animals: result animals (cls, x, y, ...);
    all in the orthomosaic CRS; upm: CRS units per metre (x, y). obj: one of OBJECTS (default fur seal adults):
    only its categories and automatic classes are compared.
    region_polys: counted area (only inside selected polygons) - hexagons with the centre outside are left out.
    A hexagon polygon None is the whole count: all the points (inside region_polys if given).
    Returns a dict, or None if no hexagon holds a manual point of this object."""
    obj = obj or OBJECTS[0]
    codes, keys = obj[3], obj[4]
    manual = [m for m in manual if m[2] in codes]
    if radius_m is None:
        radius_m = match_radius_m(animals, keys)
    whole = any(p is None for _, p in hexagons)
    if region_polys:
        hexagons = [(n, p) for n, p in hexagons if p is None or point_in_polys(*p.mean(0), region_polys)]
    auto = [a for a in animals if a["cls"] in keys]
    rows = []
    taken_m, taken_a = set(), set()
    conf = {}
    dists = []
    for name, poly in hexagons:
        if poly is None:
            def inside(x, y):
                return not region_polys or point_in_polys(x, y, region_polys)
        else:
            def inside(x, y, poly=poly):
                return point_in_polys(x, y, [poly])
        mi = [i for i, (x, y, _) in enumerate(manual) if i not in taken_m and inside(x, y)]
        ai = [j for j, a in enumerate(auto) if j not in taken_a and inside(a["x"], a["y"])]
        taken_m.update(mi); taken_a.update(ai)            # a point on a shared edge counts in one hexagon
        m_xy = np.array([manual[i][:2] for i in mi], np.float64).reshape(-1, 2)
        a_xy = np.array([(auto[j]["x"], auto[j]["y"]) for j in ai], np.float64).reshape(-1, 2)
        pairs = _match(m_xy, a_xy, upm, radius_m)
        for i, j, dm in pairs:
            code, cls = manual[mi[i]][2], auto[ai[j]]["cls"]
            conf.setdefault(code, {}).setdefault(cls, 0)
            conf[code][cls] += 1
            dists.append(dm)
        mcat, acls = {}, {}
        for i in mi:
            mcat[manual[i][2]] = mcat.get(manual[i][2], 0) + 1
        for j in ai:
            acls[auto[j]["cls"]] = acls.get(auto[j]["cls"], 0) + 1
        rows.append({"hexagon": name, "manual": len(mi), "auto": len(ai), "matched": len(pairs),
                     "missed": len(mi) - len(pairs), "extra": len(ai) - len(pairs),
                     "manual_by_category": mcat, "auto_by_class": acls})
    with_manual = [r for r in rows if r["manual"]]
    if not with_manual:
        return None
    nm = sum(r["manual"] for r in rows)
    na = sum(r["auto"] for r in rows)
    tp = sum(r["matched"] for r in rows)
    err = [r["auto"] - r["manual"] for r in rows]
    rel = [abs(e) / r["manual"] for e, r in zip(err, rows) if r["manual"]]
    prec = tp / na if na else None
    rec = tp / nm if nm else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else None
    mcat, acls = {}, {}
    for r in rows:
        for k, v in r["manual_by_category"].items():
            mcat[k] = mcat.get(k, 0) + v
        for k, v in r["auto_by_class"].items():
            acls[k] = acls.get(k, 0) + v
    classes = []
    rows_def = CLASS_ROWS.get(obj[0], [])
    split = any(k in acls for _, _, akeys in rows_def for k in akeys)   # no group made (no split): only the total
    for code, mcodes, akeys in (rows_def if split else []):
        m = sum(mcat.get(c, 0) for c in mcodes)
        a = sum(acls.get(k, 0) for k in akeys)
        if not m and not a:
            continue
        same = sum(conf.get(c, {}).get(k, 0) for c in mcodes for k in akeys)
        r_, p_ = (same / m if m else None), (same / a if a else None)
        classes.append({"code": code, "manual": m, "auto": a, "difference": a - m,
                        "difference_pct": round(100.0 * (a - m) / m, 1) if m else None, "same": same,
                        "recall": round(r_, 3) if r_ is not None else None,
                        "precision": round(p_, 3) if p_ is not None else None,
                        "f1": round(2 * r_ * p_ / (r_ + p_), 3) if r_ and p_ else None})
    return {"object": obj[0], "title": obj[2], "codes": list(codes), "keys": list(keys), "whole": whole,
            "classes": classes,
            "hexagons": len(rows), "hexagons_with_manual": len(with_manual), "radius_m": round(radius_m, 2),
            "manual": nm, "auto": na, "difference": na - nm,
            "difference_pct": round(100.0 * (na - nm) / nm, 1) if nm else None,
            "mae_per_hexagon": round(float(np.mean(np.abs(err))), 2),
            "mape_per_hexagon_pct": round(100.0 * float(np.mean(rel)), 1) if rel else None,
            "matched": tp, "missed": nm - tp, "extra": na - tp,
            "recall": round(rec, 3) if rec is not None else None,
            "precision": round(prec, 3) if prec is not None else None,
            "f1": round(f1, 3) if f1 is not None else None,
            "median_match_dist_m": round(float(np.median(dists)), 2) if dists else None,
            "manual_by_category": mcat, "auto_by_class": acls, "confusion": conf, "rows": rows}


def _pct(v):
    return "%.1f%%" % (100.0 * v) if v is not None else "-"


def ordered_codes(mc):
    codes = mc.get("codes") or MANUAL_CODES
    return [c for c in codes if c in mc["manual_by_category"]] + \
        sorted(c for c in mc["manual_by_category"] if c not in codes)


def summary_text(mc, labels=None, layer="Hexagons"):
    """Plain-text block for the results window and summary.txt."""
    cats = ordered_codes(mc)
    allk = mc.get("keys") or FUR_KEYS
    keys = [k for k in allk if k in mc["auto_by_class"] or any(k in v for v in mc["confusion"].values())]
    if mc.get("whole"):
        lines = ["Check against the manual count of %s: %s" % (mc.get("title", "adult fur seals"), layer)]
    else:
        lines = ["Check against the manual count of %s: %d hexagons (layer %s), %d with manual points"
                 % (mc.get("title", "adult fur seals"), mc["hexagons"], layer, mc["hexagons_with_manual"])]
    lines.append("  Manual %d, automatic %d: %+d (%+.1f%%)" % (mc["manual"], mc["auto"], mc["difference"],
                                                              mc["difference_pct"] or 0.0))
    if not mc.get("whole"):
        lines.append("  Per hexagon: mean error %.1f animals%s" % (mc["mae_per_hexagon"], (
            " (%.0f%% of the manual count)" % mc["mape_per_hexagon_pct"])
            if mc["mape_per_hexagon_pct"] is not None else ""))
    lines += ["  Same animal (points closer than %.2f m): %d - found %s of the manual animals, %s of the automatic "
              "points are manual animals; F1 %s" % (mc["radius_m"], mc["matched"], _pct(mc["recall"]),
                                                   _pct(mc["precision"]),
                                                   "%.3f" % mc["f1"] if mc["f1"] is not None else "-"),
              "  Missed (manual point without an automatic one): %d; extra (automatic point without a manual "
              "one): %d" % (mc["missed"], mc["extra"])]
    cl = mc.get("classes") or []
    if len(cl) > 1:
        lines.append("  Per class: manual, automatic, error; same class at the same animal - found of the manual, "
                     "right of the automatic, F1:")
        for r in cl:
            lines.append("    %-4s %7d %7d %+7d %8s   %6s %6s  %s" % (
                r["code"], r["manual"], r["auto"], r["difference"],
                "(%+.1f%%)" % r["difference_pct"] if r["difference_pct"] is not None else "",
                _pct(r["recall"]), _pct(r["precision"]), "%.2f" % r["f1"] if r["f1"] is not None else "-"))
    if cats and keys and len(keys) + len(cats) > 2:
        w = max(9, max(len(SHORT.get(k, k)) for k in keys) + 2)
        lines.append("  Matched animals, manual category (rows) vs automatic class (columns):")
        lines.append("    %-6s" % "" + "".join(("%" + str(w) + "s") % SHORT.get(k, k) for k in keys)
                     + ("%" + str(w) + "s") % "missed")
        for c in cats:
            row = mc["confusion"].get(c, {})
            matched = sum(row.values())
            lines.append("    %-6s" % c + "".join(("%" + str(w) + "d") % row.get(k, 0) for k in keys)
                         + ("%" + str(w) + "d") % (mc["manual_by_category"].get(c, 0) - matched))
        extra = [mc["auto_by_class"].get(k, 0) - sum(v.get(k, 0) for v in mc["confusion"].values()) for k in keys]
        lines.append("    %-6s" % "extra" + "".join(("%" + str(w) + "d") % e for e in extra))
    return "\n".join(lines)
