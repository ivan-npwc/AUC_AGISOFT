# -*- coding: utf-8 -*-
"""
AUC: counting Steller sea lions and northern fur seals (adults and pups) on an orthomosaic.

Four single-class YOLO26-seg models (ONNX, end-to-end head), one per class:
    ssl_adult_seg.onnx  Steller sea lion, adults
    ssl_pup_seg.onnx    Steller sea lion, pups
    nfs_adult_seg.onnx  northern fur seal, adults
    nfs_pup_seg.onnx    northern fur seal, pups
Each model has a .json next to it (train_imgsz, infer_imgsz, label length in tile px, max_det).

Scale. The training tiles are 1024 px at tile_gsd (m/px); a model was trained on tiles shrunk to
train_imgsz, so it sees the ground at  r_model = tile_gsd * 1024 / train_imgsz  m per input pixel.
The orthomosaic is resampled to r_model for every model (its ONNX window is infer_imgsz px).

Device: "auto" (CUDA -> DirectML -> OpenVINO -> CPU), "cuda", "dml", "openvino" or "cpu". The GPU needs
one onnxruntime build in place of the plain onnxruntime: onnxruntime-gpu (NVIDIA, CUDA from pip packages),
onnxruntime-directml (any DirectX 12 GPU on Windows: AMD, Intel, NVIDIA) or onnxruntime-openvino with the
openvino runtime (Intel: integrated or Arc GPU, NPU, CPU); without them everything runs on the CPU.
gpu_id: the CUDA GPU or the DirectX adapter, -1 = auto (CUDA GPU 0; the adapter with the most own memory,
i.e. the discrete GPU of a laptop). ov_device: the OpenVINO device (CPU, GPU, GPU.0, GPU.1, NPU), "" = auto
(an Intel GPU, else the CPU).

Image source: read(xmin, ymax, w, h, rx, ry) -> (h, w, 4) uint8 RGBA (auc_core.readers.ImageReader
for plain images, auc_metashape.ortho.MetashapeOrthoReader for a Metashape orthomosaic).
"""
import json
import math
import os
import sys
import time

import numpy as np

SPECIES = [  # key, model file, label, layer colour (RGB)
    ("ssl_adult", "ssl_adult_seg.onnx", "Steller sea lion adult", (230, 60, 40)),
    ("ssl_pup", "ssl_pup_seg.onnx", "Steller sea lion pup", (255, 170, 0)),
    ("nfs_adult", "nfs_adult_seg.onnx", "Northern fur seal adult", (40, 120, 255)),
    ("nfs_pup", "nfs_pup_seg.onnx", "Northern fur seal pup", (0, 210, 210)),
]
SPECIES_KEYS = [s[0] for s in SPECIES]
LABEL = {s[0]: s[2] for s in SPECIES}
COLOR = {s[0]: s[3] for s in SPECIES}
MODEL_FILE = {s[0]: s[1] for s in SPECIES}

# Fur seal adults split by a rookery polygon (split_fur_seals): inside - bulls and females by body size,
# outside - bachelors and juveniles. These keys replace "nfs_adult" in the results after the split.
GROUPS = [  # key, label, layer colour (RGB), observer's code
    ("nfs_bull", "NFS bull (harem / territorial)", (20, 40, 170), "TF"),
    ("nfs_female", "NFS female (rookery)", (70, 150, 255), "F"),
    ("nfs_bachelor", "NFS bachelor (outside rookery)", (150, 60, 230), "AN"),
    ("nfs_juvenile", "NFS juvenile (outside rookery)", (230, 140, 230), "Bch"),
]
# Sea lion adults split by the pups (split_sea_lions): an adult near pups is in a harem - harem bulls, females
# and juveniles by body size; a large lone adult holds a territory without females; the rest - non-harem bulls,
# subadult males and juveniles by size. These keys replace "ssl_adult".
SSL_GROUPS = [  # key, label, layer colour (RGB), observer's code
    ("ssl_harem_bull", "SSL harem bull", (140, 10, 10), "TF"),
    ("ssl_territorial", "SSL territorial bull, no females", (200, 60, 0), "TN"),
    ("ssl_female", "SSL female", (240, 100, 80), "F"),
    ("ssl_bull", "SSL non-harem bull", (160, 60, 130), "AN"),
    ("ssl_subadult", "SSL subadult male", (120, 120, 200), "SA"),
    ("ssl_juvenile", "SSL juvenile", (250, 175, 150), "J"),
]
LABEL.update({g[0]: g[1] for g in GROUPS + SSL_GROUPS})
COLOR.update({g[0]: g[2] for g in GROUPS + SSL_GROUPS})
# layer names of the predictions: species abbreviation and the observer's code
CODE = {"ssl_adult": "SSL adult", "ssl_pup": "SSL P", "nfs_adult": "NFS adult", "nfs_pup": "NFS P"}
CODE.update({g[0]: "%s %s" % (g[0][:3].upper(), g[3]) for g in GROUPS + SSL_GROUPS})
SPLIT_KEYS = [g[0] for g in GROUPS]
SSL_SPLIT_KEYS = [g[0] for g in SSL_GROUPS]
OUTPUT_KEYS = ["ssl_adult"] + SSL_SPLIT_KEYS + ["ssl_pup", "nfs_adult"] + SPLIT_KEYS + ["nfs_pup"]


def _seg_dist(P, A, B):
    """Distance from every point P (n,2) to every segment A-B (m,2 each): (n, m)."""
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    t = np.clip(((P[:, None, :] - A[None]) * AB[None]).sum(2) / L2[None], 0.0, 1.0)
    Q = A[None] + t[..., None] * AB[None]
    return np.hypot(P[:, None, 0] - Q[..., 0], P[:, None, 1] - Q[..., 1])


def _inside(P, Q):
    """Which points P (n,2) are inside the polygon Q (m,2): ray casting, (n,) bool."""
    A, B = Q, np.roll(Q, -1, 0)
    py = P[:, 1:2]
    cross = (A[None, :, 1] > py) != (B[None, :, 1] > py)
    dy = np.where(B[:, 1] == A[:, 1], 1e-12, B[:, 1] - A[:, 1])
    xs = A[None, :, 0] + (py - A[None, :, 1]) * (B[None, :, 0] - A[None, :, 0]) / dy[None]
    return ((cross & (P[:, 0:1] < xs)).sum(1) % 2) == 1


def _outline_gap_m(p, q, ux=1.0, uy=1.0):
    """Shortest gap (m) between two mask outlines (M,2 CRS units); 0 if they overlap."""
    P, Q = np.asarray(p, np.float64) / (ux, uy), np.asarray(q, np.float64) / (ux, uy)
    o = P.mean(0)                                     # near the origin: no loss of precision in degrees
    P, Q = P - o, Q - o
    if _inside(P, Q).any() or _inside(Q, P).any():
        return 0.0
    return float(min(_seg_dist(P, Q, np.roll(Q, -1, 0)).min(), _seg_dist(Q, P, np.roll(P, -1, 0)).min()))


def _nearest_m(points_m, targets_m, limit_m, skip_self=False):
    """Distance (m) from every point to its nearest target, or inf if none is within limit_m. Points and targets:
    lists of (x, y) in metres; skip_self: the two lists are the same, a point is not its own target."""
    cell = max(float(limit_m), 1e-6)
    grid = {}
    for k, (x, y) in enumerate(targets_m):
        grid.setdefault((int(math.floor(x / cell)), int(math.floor(y / cell))), []).append((k, x, y))
    out = []
    for n, (x, y) in enumerate(points_m):
        cx, cy = int(math.floor(x / cell)), int(math.floor(y / cell))
        best = math.inf
        for i in (cx - 1, cx, cx + 1):
            for j in (cy - 1, cy, cy + 1):
                for k, px, py in grid.get((i, j), ()):
                    if skip_self and k == n:
                        continue
                    d = math.hypot(px - x, py - y)
                    if d < best:
                        best = d
        out.append(best if best <= limit_m else math.inf)
    return out


def _count_within_m(points_m, targets_m, r_m):
    """Number of targets closer than r_m (m) to every point."""
    cell = max(float(r_m), 1e-6)
    grid = {}
    for x, y in targets_m:
        grid.setdefault((int(math.floor(x / cell)), int(math.floor(y / cell))), []).append((x, y))
    out = []
    for x, y in points_m:
        cx, cy = int(math.floor(x / cell)), int(math.floor(y / cell))
        out.append(sum(1 for i in (cx - 1, cx, cx + 1) for j in (cy - 1, cy, cy + 1)
                       for px, py in grid.get((i, j), ()) if math.hypot(px - x, py - y) <= r_m))
    return out


def outline_shape(poly_m):
    """Morphometry of a body outline, (n,2) in metres: {"L" length along the body, "Wmax" largest width,
    "Wmean" area / L, "Wmid" width in the middle fifth, "taper" largest width of the wider half / of the other half,
    "ends" mean width of the wider end fifth / of the other end, "solidity" area / convex hull area, "compact"
    4 pi area / perimeter^2, "elong" L / Wmax} (m, or ratios), or None if the outline is degenerate.
    The outline is turned along the long side of its smallest rotated rectangle and drawn at 1 cm."""
    import cv2
    P = np.asarray(poly_m, np.float64)
    if len(P) < 3:
        return None
    c = P.mean(0)
    Q = (P - c).astype(np.float32)
    (_, _), (rw, rh), ang = cv2.minAreaRect(Q)
    a_poly = abs(cv2.contourArea(Q))
    per = cv2.arcLength(Q, True)
    a_hull = abs(cv2.contourArea(cv2.convexHull(Q)))
    t = np.radians(ang if rw >= rh else ang + 90.0)
    R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    Z = (P - c) @ R.T
    Z -= Z.min(0)
    pts = np.round(Z * 100.0).astype(np.int32)
    w_px, h_px = int(pts[:, 0].max()) + 2, int(pts[:, 1].max()) + 2
    if w_px < 3 or h_px < 2 or w_px * h_px > 4e6:
        return None
    img = np.zeros((h_px, w_px), np.uint8)
    cv2.fillPoly(img, [pts.reshape(-1, 1, 2)], 1)
    col = img.sum(0).astype(np.float64) / 100.0          # width (m) along the body
    col = col[col > 0]
    n = len(col)
    if n < 4:
        return None
    L = n / 100.0
    h1, h2 = col[: n // 2].max(), col[n // 2:].max()
    q = max(1, n // 5)
    e1, e2 = col[:q].mean(), col[-q:].mean()
    return {"L": L, "Wmax": col.max(), "Wmean": a_poly / L, "Wmid": col[n // 2 - q // 2: n // 2 + q // 2 + 1].mean(),
            "taper": max(h1, h2) / max(min(h1, h2), 1e-3), "ends": max(e1, e2) / max(min(e1, e2), 1e-3),
            "solidity": a_poly / max(a_hull, 1e-9), "compact": 4 * np.pi * a_poly / max(per ** 2, 1e-9),
            "elong": L / max(col.max(), 1e-3)}


def _near(P, Q, radii=(), skip_self=False, cap=200.0, qval=None, med_r=None):
    """From every point P (n,2, m) to the points Q: nearest distance (capped), the numbers of Q closer than each
    radius, and (med_r) the median of qval over Q closer than med_r (nan if none)."""
    n = len(P)
    dmin = np.full(n, cap)
    cnt = {r: np.zeros(n, np.int32) for r in radii}
    med = np.full(n, np.nan)
    if not n or not len(Q):
        return dmin, cnt, med
    for s in range(0, n, 1500):
        d = np.hypot(P[s:s + 1500, None, 0] - Q[None, :, 0], P[s:s + 1500, None, 1] - Q[None, :, 1])
        if skip_self:
            i = np.arange(s, min(s + 1500, n))
            d[i - s, i] = np.inf
        dmin[s:s + 1500] = np.minimum(d.min(1), cap)
        for r in radii:
            cnt[r][s:s + 1500] = (d < r).sum(1)
        if med_r:
            v = np.where(d < med_r, np.asarray(qval, float)[None, :], np.nan)
            ok = np.isfinite(v).any(1)
            if ok.any():
                med[s:s + 1500][ok] = np.nanmedian(v[ok], 1)
    return dmin, cnt, med


MORPH_FEATURES = ["lA", "lL", "lW", "lWm", "lWmid", "lel", "ltap", "lend", "sol", "cmp", "lA2", "lW2"]
SSL_MORPH_FEATURES = MORPH_FEATURES + ["np5", "np10", "ldp", "lda", "na3", "na6", "na10", "lloc", "lgap", "ldh",
                                       "harem", "harem_lA", "harem_lW"]
NFS_MORPH_FEATURES = MORPH_FEATURES + ["rook", "rook_lA", "rook_lW", "rook_lel", "ldr", "lda", "na3",
                                       "out_lA", "out_ldr", "out_lda"]


def _morph_table(adults, ref, units_per_m=(1.0, 1.0)):
    """The body outline features of MORPH_FEATURES for every animal: logs of the area, length and widths relative
    to the medians over the animals where `ref` is true, and the shape ratios (nan where not measured)."""
    ux, uy = float(units_per_m[0]), float(units_per_m[1])
    n = len(adults)
    area = np.array([a["area_m2"] if a.get("area_m2") is not None else np.nan for a in adults], np.float64)
    shp = {k: np.full(n, np.nan) for k in ("L", "Wmax", "Wmean", "Wmid", "taper", "ends", "solidity", "compact",
                                           "elong")}
    for i, a in enumerate(adults):
        o = a.get("outline")
        f = outline_shape(np.asarray(o, np.float64) / (ux, uy)) if o is not None else None
        if f:
            for k in shp:
                shp[k][i] = f[k]
    ref = np.asarray(ref, bool)

    def rel(v):
        m = v[ref & np.isfinite(v)]
        return v / np.median(m) if len(m) else np.full(n, np.nan)
    with np.errstate(all="ignore"):
        lg = lambda v: np.log(np.maximum(v, 1e-3))
        X = {"lA": lg(rel(area)), "lL": lg(rel(shp["L"])), "lW": lg(rel(shp["Wmax"])), "lWm": lg(rel(shp["Wmean"])),
             "lWmid": lg(rel(shp["Wmid"])), "lel": lg(shp["elong"]), "ltap": lg(shp["taper"]),
             "lend": lg(shp["ends"]), "sol": shp["solidity"], "cmp": shp["compact"]}
        X["lA2"], X["lW2"] = X["lA"] ** 2, X["lW"] ** 2
    return X, area


def nfs_group_features(adults, rookery_polys, units_per_m=(1.0, 1.0)):
    """Features of every fur seal adult for the morphometry groups (NFS_MORPH_FEATURES): the body outline relative
    to the fur seals inside the rookery polygons (all, if none is inside), whether it lies inside, the distance
    from outside to the rookery edge and the nearest other fur seal adult.
    Returns (dict name -> (n,) array, inside (n,) bool)."""
    from .geometry import points_in_polys
    ux, uy = float(units_per_m[0]), float(units_per_m[1])
    n = len(adults)
    inside = points_in_polys([(a["x"], a["y"]) for a in adults], rookery_polys) if rookery_polys \
        else np.zeros(n, bool)
    meas = np.array([a.get("area_m2") is not None for a in adults], bool)
    X, area = _morph_table(adults, inside if (inside & meas).any() else np.ones(n, bool), units_per_m)
    XA = np.array([(a["x"] / ux, a["y"] / uy) for a in adults], np.float64).reshape(-1, 2)
    c0 = XA.mean(0) if n else np.zeros(2)
    XA -= c0
    d_rook = np.full(n, 60.0)                   # outside: to the nearest rookery edge (m); inside: 0
    polys = [np.asarray(p, np.float64) / (ux, uy) - c0 for p in (rookery_polys or []) if len(p) >= 3]
    out = np.nonzero(~inside)[0]
    if polys and len(out):
        A = np.concatenate(polys)
        B = np.concatenate([np.roll(p, -1, 0) for p in polys])
        for k in range(0, len(out), 400):
            d_rook[out[k:k + 400]] = np.minimum(_seg_dist(XA[out[k:k + 400]], A, B).min(1), 60.0)
    d_rook[inside] = 0.0
    d_ad, n_ad, _ = _near(XA, XA, (3,), skip_self=True)
    with np.errstate(all="ignore"):
        lg = lambda v: np.log(np.maximum(v, 1e-3))
        X["rook"] = inside.astype(float)
        X["rook_lA"], X["rook_lW"], X["rook_lel"] = X["rook"] * X["lA"], X["rook"] * X["lW"], X["rook"] * X["lel"]
        X["ldr"] = lg(d_rook + 0.5)
        X["lda"] = lg(np.minimum(d_ad, 30) + 0.1)
        X["na3"] = n_ad[3].astype(float)
        o = 1.0 - X["rook"]
        X["out_lA"], X["out_ldr"], X["out_lda"] = o * X["lA"], o * X["ldr"], o * X["lda"]
    X["d_rook"], X["d_ad"] = d_rook, d_ad
    return X, inside


def ssl_group_features(adults, pups, units_per_m=(1.0, 1.0)):
    """Features of every sea lion adult for the morphometry groups (SSL_MORPH_FEATURES): the body outline relative
    to the survey (medians of the adults closer than 5 m to a pup) and the placement around pups and adults.
    adults, pups: animals of a run result (x, y, area_m2, outline in CRS units). Returns (dict name -> (n,)
    array, nan where not measured; n_pup5 the pups closer than 5 m)."""
    ux, uy = float(units_per_m[0]), float(units_per_m[1])
    n = len(adults)
    XA = np.array([(a["x"] / ux, a["y"] / uy) for a in adults], np.float64).reshape(-1, 2)
    XP = np.array([(a["x"] / ux, a["y"] / uy) for a in pups], np.float64).reshape(-1, 2)
    c0 = XA.mean(0) if n else np.zeros(2)
    XA, XP = XA - c0, XP - c0
    d_pup, n_pup, _ = _near(XA, XP, (5, 10))
    X, area = _morph_table(adults, d_pup <= 5, (ux, uy))
    d_ad, n_ad, med8 = _near(XA, XA, (3, 6, 10), skip_self=True, qval=area, med_r=8.0)
    with np.errstate(all="ignore"):
        lg = lambda v: np.log(np.maximum(v, 1e-3))
        # the gap between the outline of the adult and the nearest pup outline (pups closer than 3 m)
        gap = np.full(n, np.inf)
        po = [np.asarray(p["outline"], np.float64) if p.get("outline") is not None else None for p in pups]
        for i, a in enumerate(adults):
            if a.get("outline") is None or not len(XP):
                continue
            for j in np.nonzero(np.hypot(XP[:, 0] - XA[i, 0], XP[:, 1] - XA[i, 1]) <= 3.0)[0]:
                if po[j] is not None:
                    gap[i] = min(gap[i], _outline_gap_m(a["outline"], po[j], ux, uy))
                    if gap[i] == 0:
                        break
        harem = n_pup[5] >= 2
        d_h = np.full(n, 500.0)
        if harem.any():
            hi = np.nonzero(harem)[0]
            d_h = _near(XA, XA[hi], cap=500.0)[0]
            d_h[hi] = _near(XA[hi], XA[hi], skip_self=True, cap=500.0)[0]
        X.update({"np5": np.log1p(n_pup[5]), "np10": np.log1p(n_pup[10]), "ldp": lg(np.minimum(d_pup, 30) + 0.1),
                  "lda": lg(np.minimum(d_ad, 30) + 0.1), "na3": n_ad[3].astype(float), "na6": np.log1p(n_ad[6]),
                  "na10": np.log1p(n_ad[10]), "lloc": lg(area / np.where(np.isfinite(med8), med8, area)),
                  "lgap": lg(np.minimum(gap, 3) + 0.02), "ldh": lg(np.minimum(d_h, 30) + 0.1),
                  "harem": harem.astype(float)})
        X["harem_lA"], X["harem_lW"] = X["harem"] * X["lA"], X["harem"] * X["lW"]
    return X, n_pup[5], gap


def group_scores(X, model):
    """Class scores (rows x model["classes"]) without the class biases: the standardized features (a feature not
    measured counts as the training mean) times the softmax weights."""
    keys = model["features"]
    Z = np.column_stack([(np.asarray(X[k], np.float64) - m) / s
                         for k, m, s in zip(keys, model["mu"], model["sd"])]) if keys else np.zeros((0, 0))
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    return Z @ np.asarray(model["W"], np.float64)


def group_softmax(X, model):
    """Class index (into model["classes"]) of every row: the softmax class with the highest score."""
    return np.argmax(group_scores(X, model) + np.asarray(model["b"], np.float64), 1)


def ssl_season(day, breakup="07-01", no_split="08-01"):
    """Sea lion season of a survey date (datetime.date or None) for the age groups: "harems" before `breakup`
    (MM-DD), "breakup" from it (harems break up, pups scatter: the groups are not exact), "late" from `no_split`
    (no groups), None if the date is unknown."""
    if day is None:
        return None
    md = "%02d-%02d" % (day.month, day.day)
    if md >= str(no_split):
        return "late"
    if md >= str(breakup):
        return "breakup"
    return "harems"


def split_sea_lions(res, harem_m=5.0, bull_factor=1.6, outside_factor=1.7, juvenile_factor=0.7,
                    units_per_m=(1.0, 1.0), territory_m=5.5, territory_pup_m=0.0, harem_pups=2,
                    territory_factor=2.3, subadult_factor=0.75, female_m=4.5, pup_touch_m=0.05):
    """Sea lion adults of a run result, by the pups and body (mask) area. An adult with at least harem_pups pups
    closer than harem_m is in a harem; the harem females are its adults below the bull size and above the juvenile
    size. Then:
      a bull-sized adult outside the harems (area >= outside_factor x M) closer than female_m to a harem female
        -> ssl_harem_bull (TF; female_m 0 = off);
      else a large adult (area >= territory_factor x M) with no other sea lion but pups closer than territory_m,
        and a pup within territory_pup_m (0 = anywhere) -> ssl_territorial (TN, a territory without females;
        territory_m 0 = off);
      else harem   -> ssl_harem_bull if area >= bull_factor x M, ssl_juvenile if area < juvenile_factor x M
                      (0 = off), else ssl_female;
           outside -> ssl_bull (AN, non-harem bull) if area >= outside_factor x M, ssl_subadult (SA, subadult
                      male) if area >= subadult_factor x M (0 = off), else ssl_juvenile;
      a juvenile whose mask outline is closer than pup_touch_m to the outline of a pup (touching it) ->
        ssl_female (0 = off; needs the outlines: pups and adults measured).
    M = median area of the adults with a pup closer than harem_m (females are the vast majority there).
    Defaults fitted on the observer's full counts of 15 surveys of SSL_DB/2026_138_OPP (16 June - 22 July 2026)
    for group F1 and group counts together, and checked on 7 other surveys of the same season. Two pups, not one:
    the pup model finds some false pups among the bachelors, and a single one pulled them into a harem.
    The observer's groups (median): F lie 0.9 m from a pup and 1.2 m from the nearest adult, J 1.5 m / 0.8 m
    (0.66 x M), TF 2.1 m / 1.9 m (2.2 x M), TN 6.5 m / 5.9 m (2.3 x M), AN 18 m / 3.0 m (2.2 x M), SA 17 m / 1.2 m
    (1.1 x M); in July AN, SA and TN lie closer to the pups. SA apart from J: outside the harems by size alone
    (0.75 x M); the distance to the pups added nothing, and SA in the harems cannot be told from females.
    The observer's TF lie 1.9 m from the nearest F (median), 94% closer than 4.5 m; TN 7.0 m and AN 16 m, 94%
    farther than 4.5 m. A juvenile touching a pup (the user's rule): of the model juveniles whose outline is within
    0.05 m of a pup outline the observer marked 103 J and 68 F; the step is neutral on the counts at 0.05 m and
    worse beyond, so it is kept that short.
    Needs the pups counted and body sizes (measure="ssl_adult"). Changes res in place; returns
    {"median_m2", "harem_bull_m2", "harem_juvenile_m2", "outside_bull_m2", "subadult_m2", "territorial_m2",
     "harem_m", "harem_pups", "territory_m", "female_m", "pup_touch_m", "pups", "bulls_near_females",
     "juveniles_touching_pups"} or None if not split (no pups, or no adult measured next to a pup)."""
    if "ssl_adult" not in res["counts"]:
        return None
    ux, uy = float(units_per_m[0]), float(units_per_m[1])
    pups = [(a["x"] / ux, a["y"] / uy) for a in res["animals"] if a["cls"] == "ssl_pup"]
    adults = [a for a in res["animals"] if a["cls"] == "ssl_adult"]
    if not pups or not adults:
        return None
    am = [(a["x"] / ux, a["y"] / uy) for a in adults]
    pup_lim = max(float(harem_m), float(territory_pup_m))
    d_pup = _nearest_m(am, pups, pup_lim if pup_lim > 0 else float(harem_m))
    near = [a for a, d in zip(adults, d_pup) if d <= harem_m]
    areas = [a["area_m2"] for a in near if a.get("area_m2") is not None]
    if not areas:
        return None
    hk = max(1, int(harem_pups))
    in_harem = ([d <= harem_m for d in d_pup] if hk == 1 else
                [n >= hk for n in _count_within_m(am, pups, float(harem_m))])
    med = float(np.median(areas))
    thr = {"median_m2": med, "harem_bull_m2": med * float(bull_factor),
           "harem_juvenile_m2": med * float(juvenile_factor), "outside_bull_m2": med * float(outside_factor),
           "subadult_m2": med * float(subadult_factor) if subadult_factor > 0 else None,
           "territorial_m2": med * float(territory_factor), "harem_m": float(harem_m), "harem_pups": hk,
           "territory_m": float(territory_m), "female_m": float(female_m), "pup_touch_m": float(pup_touch_m),
           "pups": len(pups)}

    def big(a, t):
        return a.get("area_m2") is not None and a["area_m2"] >= t

    def small(a, t):
        return t > 0 and a.get("area_m2") is not None and a["area_m2"] < t
    lone = [False] * len(adults)
    if territory_m > 0:
        d_other = _nearest_m(am, am, float(territory_m), skip_self=True)
        lone = [math.isinf(d) and (territory_pup_m <= 0 or dp <= territory_pup_m) for d, dp in zip(d_other, d_pup)]
    # bulls next to the harem females (TF): a bull-sized adult outside the harems closer than female_m to one
    near_fem = [False] * len(adults)
    if female_m > 0:
        fem = [p for p, a, h in zip(am, adults, in_harem) if h and a.get("area_m2") is not None
               and not big(a, thr["harem_bull_m2"]) and not small(a, thr["harem_juvenile_m2"])]
        cand = [i for i, (a, h) in enumerate(zip(adults, in_harem)) if not h and big(a, thr["outside_bull_m2"])]
        if fem and cand:
            d_fem = _nearest_m([am[i] for i in cand], fem, float(female_m))
            for i, d in zip(cand, d_fem):
                near_fem[i] = d <= female_m
    n_touch = 0
    for a, h, alone, nf in zip(adults, in_harem, lone, near_fem):
        if nf:
            a["cls"] = "ssl_harem_bull"
        elif alone and big(a, thr["territorial_m2"]):
            a["cls"] = "ssl_territorial"
        elif h:
            a["cls"] = ("ssl_harem_bull" if big(a, thr["harem_bull_m2"]) else
                        "ssl_juvenile" if small(a, thr["harem_juvenile_m2"]) else "ssl_female")
        else:
            a["cls"] = ("ssl_bull" if big(a, thr["outside_bull_m2"]) else
                        "ssl_subadult" if thr["subadult_m2"] and big(a, thr["subadult_m2"]) else "ssl_juvenile")
    # a juvenile touching a pup: the gap between their mask outlines (no outline: not checked)
    if pup_touch_m > 0:
        pa = [a for a in res["animals"] if a["cls"] == "ssl_pup" and a.get("outline") is not None]
        pxy = np.array([(a["x"] / ux, a["y"] / uy) for a in pa]).reshape(-1, 2)
        for a, p in zip(adults, am):
            if a["cls"] != "ssl_juvenile" or a.get("outline") is None or not len(pxy):
                continue
            near_p = np.nonzero(np.hypot(pxy[:, 0] - p[0], pxy[:, 1] - p[1]) <= 3.0)[0]
            if any(_outline_gap_m(a["outline"], pa[i]["outline"], ux, uy) <= pup_touch_m for i in near_p):
                a["cls"] = "ssl_female"
                n_touch += 1
    thr["bulls_near_females"] = sum(near_fem)
    thr["juveniles_touching_pups"] = n_touch
    counts = res["counts"]
    del counts["ssl_adult"]
    for k in SSL_SPLIT_KEYS:
        counts[k] = sum(1 for a in res["animals"] if a["cls"] == k)
    res["stats"].update({"ssl_" + k: round(v, 3) for k, v in thr.items() if v is not None})
    return thr


def _touch_pairs(OA, OP, lo, res, W, H, tpx):
    """Pairs (i, j) of animals whose mask outlines are closer than tpx pixels: adults 0..n-1, pups n..n+m-1."""
    import cv2
    n = len(OA)
    lab = np.zeros((H, W), np.float32)
    for j, o in enumerate(OP):
        if o is not None and len(o) >= 3:
            cv2.fillPoly(lab, [np.round((np.asarray(o, np.float64) - lo) / res).astype(np.int32).reshape(-1, 1, 2)],
                         float(n + j + 1))
    for i, o in enumerate(OA):
        if o is not None and len(o) >= 3:
            cv2.fillPoly(lab, [np.round((np.asarray(o, np.float64) - lo) / res).astype(np.int32).reshape(-1, 1, 2)],
                         float(i + 1))
    ker = np.ones((2 * tpx + 1, 2 * tpx + 1), np.uint8)
    body = lab > 0
    a = lab[body].astype(np.int64)
    dmax = cv2.dilate(lab, ker)[body].astype(np.int64)
    big = np.float32(1e8)
    lab[~body] = big
    dmin = cv2.erode(lab, ker)[body]
    dmin = np.where(dmin >= big, 0, dmin).astype(np.int64)
    E = [np.stack([a[k], d[k]], 1) for d in (dmax, dmin) for k in [(d > 0) & (d != a)]]
    return np.unique(np.vstack(E), axis=0) - 1


def harem_outlines(XA, XP, OA, OP, fem, link=3.0, close=1.5, min_pups=2, res=0.1, touch_m=0.0, touch_steps=1,
                   buffer_m=0.0):
    """Sea lion harems: the pups and the females around them (the user: a harem is females with pups - find the
    pups, outline the harem by the females). XA (n, 2) adult centres and XP (m, 2) pup centres in metres; OA, OP their
    mask outlines in metres (or None); fem: which adults are females. The pups and females closer than `link` (centres)
    are one cluster; a cluster with at least `min_pups` pups is a harem. The harem grows by the bodies touching it
    (the user): an adult whose mask outline is closer than `touch_m` to the outline of a harem animal joins, for
    `touch_steps` steps (-1 = a chain; touch_m 0 = off). The outline is the union of the mask outlines of the harem
    animals, closed by `close` m (the gaps between them filled), holes filled.
    Returns ((n,) distance of every adult centre to the harem outline in m, + inside a harem, - outside; list of the
    harem outlines (k, 2) in metres; list of the outlines of the buffer of buffer_m m around them, or [])."""
    import cv2
    n = len(XA)
    fem = np.asarray(fem, bool)
    if not len(XP) or not fem.any():
        return np.full(n, -1e3), [], []
    fa = np.nonzero(fem)[0]
    pad = link + close + 2.0
    allp = np.vstack([XA, XP])
    lo, hi = allp.min(0) - pad, allp.max(0) + pad
    while (hi - lo).prod() / res ** 2 > 40e6:
        res *= 1.25
    W, H = int(np.ceil((hi[0] - lo[0]) / res)) + 1, int(np.ceil((hi[1] - lo[1]) / res)) + 1
    px = lambda P: np.clip(np.round((np.asarray(P, np.float64).reshape(-1, 2) - lo) / res).astype(np.int32), 0,
                           [W - 1, H - 1])
    # clusters: discs of radius link / 2 around the pups and the females
    img = np.zeros((H, W), np.uint8)
    r = max(1, int(round(link / 2 / res)))
    for x, y in px(np.vstack([XP, XA[fa]])):
        cv2.circle(img, (int(x), int(y)), r, 1, -1)
    nc, lab = cv2.connectedComponents(img, connectivity=8)
    pp, pf = px(XP), px(XA[fa])
    lp, lf = lab[pp[:, 1], pp[:, 0]], lab[pf[:, 1], pf[:, 0]]
    del lab
    keep = np.bincount(lp, minlength=nc) >= int(min_pups)
    keep[0] = False
    mem = np.zeros(n + len(XP), bool)            # harem animals: adults 0..n-1, pups n..
    mem[fa[keep[lf]]] = True
    mem[n + np.nonzero(keep[lp])[0]] = True
    # the harem grows by the adults touching it
    if touch_m and touch_m > 0 and touch_steps:
        E = _touch_pairs(OA, OP, lo, res, W, H, max(1, int(round(float(touch_m) / res))))
        front = mem.copy()
        for _ in range(int(touch_steps) if touch_steps > 0 else 10000):
            hit = front[E[:, 0]] & ~mem[E[:, 1]] & (E[:, 1] < n)
            new = np.zeros_like(mem)
            new[E[hit, 1]] = True
            if not new.any():
                break
            mem |= new
            front = new
    # the outline: mask outlines of the harem animals, closed, holes filled
    img[:] = 0
    polys, dots = [], []
    for i in np.nonzero(mem)[0]:
        o, c = (OA[i], XA[i]) if i < n else (OP[i - n], XP[i - n])
        if o is not None and len(o) >= 3:
            polys.append(np.round((np.asarray(o, np.float64) - lo) / res).astype(np.int32).reshape(-1, 1, 2))
        else:
            dots.append(c)
    if polys:
        cv2.fillPoly(img, polys, 1)
    for x, y in (px(dots) if dots else []):
        cv2.circle(img, (int(x), int(y)), max(1, int(round(0.4 / res))), 1, -1)
    k = 2 * max(1, int(round(close / res))) + 1
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cs = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    img[:] = 0
    cv2.drawContours(img, cs, -1, 1, -1)
    pa = px(XA)
    inside = img[pa[:, 1], pa[:, 0]] > 0
    d_in = cv2.distanceTransform(img, cv2.DIST_L2, 5)[pa[:, 1], pa[:, 0]] * res
    dist_out = cv2.distanceTransform(1 - img, cv2.DIST_L2, 5)
    d_out = dist_out[pa[:, 1], pa[:, 0]] * res
    ring = lambda c: cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).astype(np.float64) * res + lo
    rings = [ring(c) for c in cs if len(c) >= 3]
    brings = []
    if buffer_m and buffer_m > 0:
        bm = (dist_out * res <= float(buffer_m)).astype(np.uint8)
        brings = [ring(c) for c in cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
                  if len(c) >= 3]
    return np.where(inside, d_in, -d_out), rings, brings


def load_group_model(models_dir, name):
    """A group model fitted on the observer's counts (models/<name>.json), or None."""
    path = os.path.join(models_dir or "", name + ".json")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def split_sea_lions_morph(res, model, units_per_m=(1.0, 1.0), female_m=4.5, pup_touch_m=0.05, harem_period=False,
                          harem_touch_m=None, harem_buffer_m=None):
    """Sea lion adults of a run result by the body outline morphometry and the placement around pups and adults
    (ssl_group_features), with the softmax of `model` (models/ssl_groups_morph.json, fitted on the observer's points
    lying inside the model outlines of 15 surveys). In the harem period (harem_period, and the model has
    "harem_outline"): the harems are outlined (harem_outlines: the pups and the females around them, grown by the
    adults whose outline is closer than harem_touch_m to a harem animal); an adult inside a harem is TF, F or J,
    outside no F, but an SA closer than harem_buffer_m to a harem is F (None: the values of the model file; 0 = off).
    Then the user's rules: a TN or AN closer than female_m to a harem female (an F of a harem or its buffer; without
    the outline an F with at least 2 pups closer than 5 m) -> TF; a J whose outline is closer than pup_touch_m to a
    pup outline (in a harem, when outlined) -> F. Needs the pups and the outlines of every class (measure). Changes
    res in place; returns {"median_m2", "pups", "female_m", "pup_touch_m", "bulls_near_females",
    "juveniles_touching_pups", "harems", "harem_touch_m", "harem_buffer_m", "subadults_in_buffer", "harem_rings",
    "harem_buffer_rings" (CRS units)} or None if not split (no pups, or no adult measured next to a pup)."""
    if "ssl_adult" not in res["counts"] or not model:
        return None
    ux, uy = float(units_per_m[0]), float(units_per_m[1])
    pups = [a for a in res["animals"] if a["cls"] == "ssl_pup"]
    adults = [a for a in res["animals"] if a["cls"] == "ssl_adult"]
    if not pups or not adults:
        return None
    X, n5, gap = ssl_group_features(adults, pups, (ux, uy))
    if not np.isfinite(X["lA"]).any():
        return None
    code = list(model["classes"])
    L = group_scores(X, model)
    pr = np.argmax(L + np.asarray(model["b"], np.float64), 1)
    iF, iJ, iTF = code.index("F"), code.index("J"), code.index("TF")
    XA = np.array([(a["x"] / ux, a["y"] / uy) for a in adults])
    c0 = XA.mean(0)
    XA -= c0
    XP = np.array([(a["x"] / ux, a["y"] / uy) for a in pups]) - c0
    # the harem period: outline the harems (pups + the females around them); inside them only TF / F / J, outside
    # them no F (the user: no SA in the harems, no females outside them)
    ho = model.get("harem_outline") if harem_period else None
    f_ok, in_h, rings, brings, n_sa = None, None, [], [], 0
    if ho:
        tm = float(ho.get("touch_m", 0.0) if harem_touch_m is None else harem_touch_m)
        bm = float(ho.get("buffer_m", 0.0) if harem_buffer_m is None else harem_buffer_m)
        conv = lambda o: None if o is None or len(o) < 3 else np.asarray(o, np.float64) / [ux, uy] - c0
        dist, rings, brings = harem_outlines(XA, XP, [conv(a.get("outline")) for a in adults],
                                             [conv(a.get("outline")) for a in pups],
                                             np.isin(pr, [code.index(c) for c in ho["female"]]),
                                             float(ho["link_m"]), float(ho["close_m"]), int(ho["min_pups"]),
                                             touch_m=tm, touch_steps=int(ho.get("touch_steps", 1)), buffer_m=bm)
        in_h = dist > 0
        Zm = L + np.asarray(ho.get("b", model["b"]), np.float64)
        for c in ("TN", "AN", "SA"):
            Zm[in_h, code.index(c)] = -np.inf
        Zm[~in_h, iF] = -np.inf
        pr = np.argmax(Zm, 1)
        # the buffer around the harems (the user): an SA closer than bm to a harem outline is F
        sa = (pr == code.index("SA")) & ~in_h & (dist >= -bm) if bm > 0 else np.zeros(len(adults), bool)
        pr[sa] = iF
        n_sa = int(sa.sum())
        f_ok = in_h | sa
    nf = nt = 0
    if female_m > 0:
        fem = (pr == iF) & (f_ok if f_ok is not None else n5 >= 2)
        cand = np.isin(pr, [code.index("TN"), code.index("AN")])
        if fem.any() and cand.any():
            d = _near(XA[cand], XA[fem], cap=500.0)[0]
            ci = np.nonzero(cand)[0][d <= female_m]
            pr[ci] = iTF
            nf = len(ci)
    if pup_touch_m > 0:
        j = (pr == iJ) & (gap <= pup_touch_m)
        if in_h is not None:
            j &= in_h
        pr[j] = iF
        nt = int(j.sum())
    key = {g[3]: g[0] for g in SSL_GROUPS}
    for a, k in zip(adults, pr):
        a["cls"] = key[code[k]]
    d_pup = _near(XA, XP)[0]
    ar = np.array([a["area_m2"] if a.get("area_m2") is not None else np.nan for a in adults], float)
    ok = (d_pup <= 5) & np.isfinite(ar)
    thr = {"median_m2": float(np.median(ar[ok])) if ok.any() else None, "pups": len(pups),
           "female_m": float(female_m), "pup_touch_m": float(pup_touch_m), "bulls_near_females": nf,
           "juveniles_touching_pups": nt, "harems": len(rings) if ho else None,
           "harem_touch_m": tm if ho else None, "harem_buffer_m": bm if ho else None,
           "subadults_in_buffer": n_sa if ho else None}
    counts = res["counts"]
    del counts["ssl_adult"]
    for k in SSL_SPLIT_KEYS:
        counts[k] = sum(1 for a in res["animals"] if a["cls"] == k)
    res["stats"].update({"ssl_" + k: round(v, 3) for k, v in thr.items() if v is not None})
    res["stats"]["ssl_groups"] = "morphometry"
    thr["harem_rings"] = [((r + c0) * [ux, uy]).tolist() for r in rings]
    thr["harem_buffer_rings"] = [((r + c0) * [ux, uy]).tolist() for r in brings]
    return thr


def split_fur_seals_morph(res, rookery_polys, model, units_per_m=(1.0, 1.0), edge_m=None, alone_m=None):
    """Fur seal adults of a run result by the body outline morphometry and the placement (nfs_group_features), by
    the rule of `model` (models/nfs_groups_morph.json, fitted on the observer's points lying inside the model
    outlines of 9 surveys):
      size = (length / median)^0.8 x (largest width / median)^1.2 - the medians of the fur seals inside the rookery;
      inside the rookery -> TF (bull) if size >= bull_inside, else F (female);
      outside -> a bull-sized one (size >= bull_outside) is TF (a territorial bull without females, the observer's
        TN) if the rookery edge is closer than edge_m and no other fur seal is closer than alone_m, else AN;
        the smaller ones are Bch.
    edge_m / alone_m: None = the model's values; edge_m 0 = no territorial bulls outside. A model of kind "softmax"
    gives the groups by its weights instead. Needs the outlines (measure="nfs_adult"). Changes res in place;
    returns {"median_m2", "inside", "bulls_outside", "bull_inside", "bull_outside", "edge_m", "alone_m"} or None
    if not split."""
    if "nfs_adult" not in res["counts"] or not rookery_polys or not model:
        return None
    adults = [a for a in res["animals"] if a["cls"] == "nfs_adult"]
    if not adults:
        return None
    X, inside = nfs_group_features(adults, rookery_polys, units_per_m)
    if not np.isfinite(X["lA"]).any():
        return None
    code = list(model["classes"])
    iTF = code.index("TF")
    edge_m = float(model.get("territory_edge_m", 0) if edge_m is None else edge_m)
    alone_m = float(model.get("territory_alone_m", 0) if alone_m is None else alone_m)
    if model.get("kind", "softmax") == "rule":
        w = model.get("size", {"lL": 0.8, "lW": 1.2})
        with np.errstate(all="ignore"):
            size = np.exp(sum(float(v) * X[k] for k, v in w.items()))
            size = np.where(np.isfinite(size), size, np.exp(X["lA"]))
        size = np.where(np.isfinite(size), size, 1.0)
        kb, kh = float(model["bull_inside"]), float(model["bull_outside"])
        terr = ~inside & (size >= kh) & (edge_m > 0) & (X["d_rook"] <= edge_m) & (X["d_ad"] >= alone_m)
        pr = np.where(inside, np.where(size >= kb, iTF, code.index("F")),
                      np.where(terr, iTF, np.where(size >= kh, code.index("AN"), code.index("Bch"))))
    else:
        kb = kh = None
        pr = group_softmax(X, model)
    key = {g[3]: g[0] for g in GROUPS}
    for a, k in zip(adults, pr):
        a["cls"] = key[code[k]]
    ar = np.array([a["area_m2"] if a.get("area_m2") is not None else np.nan for a in adults], float)
    ok = inside & np.isfinite(ar)
    thr = {"median_m2": float(np.median(ar[ok])) if ok.any() else None, "inside": int(inside.sum()),
           "bulls_outside": int(np.sum((pr == iTF) & ~inside)), "bull_inside": kb, "bull_outside": kh,
           "edge_m": edge_m, "alone_m": alone_m}
    counts = res["counts"]
    del counts["nfs_adult"]
    for k in SPLIT_KEYS:
        counts[k] = sum(1 for a in res["animals"] if a["cls"] == k)
    res["stats"].update({"nfs_" + k: round(v, 3) for k, v in thr.items() if v is not None})
    res["stats"]["nfs_groups"] = "morphometry"
    return thr


def split_fur_seals(res, rookery_polys, bull_factor=2.0, bachelor_factor=2.0):
    """Fur seal adults of a run result, by a rookery polygon and body (mask) area:
      inside  -> nfs_bull if area >= bull_factor x M, else nfs_female;
      outside -> nfs_bachelor if area >= bachelor_factor x M, else nfs_juvenile;
    M = median area of the fur seals inside the rookery (females are the vast majority there). Bulls are
    2.5-4 times larger than females; outside, one group is female-sized (~1-1.4 M) and one bull-sized (~3 M).
    A relative threshold does not depend on how exactly the orthomosaic scale and the masks match the real size.
    Needs body sizes: run with measure="nfs_adult". Changes res in place; returns
    {"median_m2", "bull_m2", "bachelor_m2"} (None values if nothing was measured) or None if not split."""
    from .geometry import points_in_polys
    if "nfs_adult" not in res["counts"] or not rookery_polys:
        return None
    adults = [a for a in res["animals"] if a["cls"] == "nfs_adult"]
    flags = points_in_polys([(a["x"], a["y"]) for a in adults], rookery_polys)
    inside = [a for a, f in zip(adults, flags) if f]
    outside = [a for a, f in zip(adults, flags) if not f]
    areas = [a["area_m2"] for a in inside if a.get("area_m2") is not None]
    med = float(np.median(areas)) if areas else None
    thr = {"median_m2": med, "bull_m2": med * float(bull_factor) if med else None,
           "bachelor_m2": med * float(bachelor_factor) if med else None}

    def big(a, t):
        return t is not None and a.get("area_m2") is not None and a["area_m2"] >= t
    for a in inside:
        a["cls"] = "nfs_bull" if big(a, thr["bull_m2"]) else "nfs_female"
    for a in outside:
        # no females measured in the rookery to compare with: all outside are bachelors / juveniles together
        a["cls"] = "nfs_bachelor" if (med is None or big(a, thr["bachelor_m2"])) else "nfs_juvenile"
    counts = res["counts"]
    del counts["nfs_adult"]
    for k in SPLIT_KEYS:
        counts[k] = sum(1 for a in res["animals"] if a["cls"] == k)
    res["stats"].update({k: round(v, 3) if v is not None else None for k, v in thr.items()})
    return thr

# metadata used when a model has no .json (NFS pup: training settings of train_nfs_pup_gpu.r)
FALLBACK_META = {
    "ssl_adult": {"train_imgsz": 640, "infer_imgsz": 1280, "seal_len_px_train_tile_max": 356},
    "ssl_pup": {"train_imgsz": 640, "infer_imgsz": 1280, "seal_len_px_train_tile_max": 135},
    "nfs_adult": {"train_imgsz": 800, "infer_imgsz": 1600, "seal_len_px_train_tile_max": 229},
    "nfs_pup": {"train_imgsz": 1024, "infer_imgsz": 2048, "seal_len_px_train_tile_max": 40},
}

DEFAULTS = {
    "classes": ",".join(SPECIES_KEYS),   # classes to count (comma separated)
    "tile_gsd_mm": 12.0,       # GSD of the AUC training tiles, mm/px (a model .json "tile_gsd_mm" wins)
    "conf_ssl_adult": 0.35,    # confidence thresholds per class
    "conf_ssl_pup": 0.35,
    "conf_nfs_adult": 0.35,
    "conf_nfs_pup": 0.35,
    "dup_iou": 0.5,            # box IoU above which detections from overlapping windows are one animal
    "cross_iou": 0.6,          # one animal taken by two models (e.g. sea lion pup / fur seal): box IoU above
                               # this keeps only the more confident class (0 = off; a pup next to its mother
                               # overlaps much less)
    "pup_same_pct": 30,        # a fur seal pup whose outline overlaps a sea lion pup by more than this % of the
                               # smaller one is that sea lion pup again: dropped (0 = off)
    "pup_ssl_near_m": 1.0,     # a fur seal pup whose nearest adult is a sea lion this close is a sea lion pup
                               # (the user's rule; 0 = off)
    "one_animal_pct": 50,      # one animal - one point (the user's rule): two points whose outlines overlap by
                               # more than this % of the smaller one are one animal, one point dropped (0 = off)
    "self_iou": 0.7,           # one class: two boxes of one animal (also from the same window)
    "nest_iom": 0.8,           # one class: a box lying mostly inside another (part of an animal, or one box
                               # over two animals) - intersection / smaller area above this; 0 = off
    "window_pct": 100,         # prediction window, % of the model input (the rest is padded): fewer animals
                               # per window in dense colonies, where a full window can exceed max_det; slower
    "measure": "",             # classes with body length from the mask (set by the rookery split)
    "device": "auto",          # auto / cuda / dml / openvino / cpu
    "gpu_id": -1,              # CUDA GPU / DirectX adapter; -1 = auto (the discrete GPU)
    "ov_device": "",           # OpenVINO device (CPU, GPU, GPU.0, GPU.1, NPU); "" = auto (an Intel GPU, else CPU)
    "threads": 0,              # CPU threads (0 = all)
    "block_px": 6000,          # read block (core) size, px at the finest model scale
}


class Cancelled(Exception):
    pass


# =====================================================================
#                ONNX Runtime: CPU / CUDA / DirectML / OpenVINO
# =====================================================================
_DLLS_PRELOADED = [False]
PROVIDER = {"cuda": "CUDAExecutionProvider", "dml": "DmlExecutionProvider", "openvino": "OpenVINOExecutionProvider"}
GPU_DEVICES = tuple(PROVIDER)
DEVICE_OF = {v: k for k, v in PROVIDER.items()}


def ort_info():
    """(onnxruntime version, available providers) or (None, []) if onnxruntime is missing."""
    try:
        from . import devices
        devices.openvino_libs()          # the OpenVINO build of onnxruntime needs the openvino DLLs on the path
        import onnxruntime as ort
        return ort.__version__, list(ort.get_available_providers())
    except Exception:
        return None, []


def _nvidia_dll_dirs():
    """bin folders of the nvidia-* pip packages in every site-packages folder (pip may have put some of them
    into the user site, %APPDATA%\\Python\\PythonXY\\site-packages, when it could not write to Program Files)."""
    import site
    roots = [p for p in sys.path if p and os.path.isdir(os.path.join(p, "nvidia"))]
    try:
        us = site.getusersitepackages()
        if os.path.isdir(os.path.join(us, "nvidia")) and us not in roots:
            roots.append(us)
    except Exception:
        pass
    dirs = []
    for r in roots:
        for dp, dn, fn in os.walk(os.path.join(r, "nvidia")):
            if any(f.lower().endswith(".dll") for f in fn) and dp not in dirs:
                dirs.append(dp)
    return dirs


def _preload_cuda():
    """CUDA/cuDNN DLLs installed as pip packages (nvidia-*) for onnxruntime-gpu: >= 1.21 loads them with its
    preload_dlls, older ones (1.19 on Python 3.8 / 3.9) find them loaded here."""
    if _DLLS_PRELOADED[0]:
        return
    _DLLS_PRELOADED[0] = True
    import ctypes
    dirs = _nvidia_dll_dirs()
    for d in dirs:
        try:
            os.add_dll_directory(d)
        except Exception:
            pass
    os.environ["PATH"] = os.pathsep.join(dirs + [os.environ.get("PATH", "")])
    # the CUDA runtime first: onnxruntime's own preload looks only next to itself
    for d in dirs:
        for f in sorted(os.listdir(d)):
            if f.lower().startswith("cudart64_") and f.lower().endswith(".dll"):
                try:
                    ctypes.WinDLL(os.path.join(d, f))
                except Exception:
                    pass
    import onnxruntime as ort
    fn = getattr(ort, "preload_dlls", None)
    if fn is None:
        # onnxruntime < 1.21 (1.19 is the newest for Python 3.8 / 3.9) has no preload_dlls: the CUDA libraries its
        # CUDA provider imports are loaded here by full path, so that Windows finds them already in memory
        for pre in ("cublaslt64_", "cublas64_", "cufft64_", "curand64_", "nvrtc64_", "cudnn64_"):
            for d in dirs:
                for f in sorted(os.listdir(d)):
                    if f.lower().startswith(pre) and f.lower().endswith(".dll"):
                        try:
                            ctypes.WinDLL(os.path.join(d, f))
                        except Exception as e:
                            print("AUC: %s not loaded (%s)" % (f, e))
    else:
        try:
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):   # "Failed to load ..." for DLLs found above
                fn()
        except Exception as e:
            print("AUC: onnxruntime.preload_dlls failed (%s)" % e)


_GPUS = []


def cuda_gpus():
    """NVIDIA GPUs as CUDA numbers them: [(index, name)] (from nvidia-smi; [] if there is none)."""
    if _GPUS:
        return _GPUS[0]
    out = []
    try:
        import subprocess
        flags = 0x08000000 if os.name == "nt" else 0          # CREATE_NO_WINDOW
        txt = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10, creationflags=flags).stdout
        for line in txt.splitlines():
            i, _, name = line.partition(",")
            if i.strip().isdigit():
                out.append((int(i), name.strip()))
    except Exception:
        pass
    _GPUS.append(out)
    return out


def resolve_device(device):
    """What 'auto' means on this machine: 'cuda', 'dml', 'openvino' or 'cpu'."""
    _, prov = ort_info()
    device = (device or "auto").lower()
    if device == "auto":
        for dev in GPU_DEVICES:
            if PROVIDER[dev] in prov:
                return dev
        return "cpu"
    return device


def device_target(p):
    """The GPU argument of AucModel / make_session from the parameters: the OpenVINO device name for
    OpenVINO, else the CUDA GPU / DirectX adapter number (-1 = auto)."""
    if resolve_device(p.get("device")) == "openvino":
        return str(p.get("ov_device") or "")
    try:
        return int(p.get("gpu_id", -1))
    except (TypeError, ValueError):
        return -1


def _session_options(ort, threads):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = int(threads) if threads else (os.cpu_count() or 4)
    so.inter_op_num_threads = 1
    # several sessions run one after another: idle threads of one model must not spin and steal the CPU
    # from the next (with spinning, 3 models on 24 threads ran ~5x slower than one by one)
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return so


def _gpu_number(gpu_id):
    try:
        return int(gpu_id)
    except (TypeError, ValueError):
        return -1


def make_session(path, device="auto", gpu_id=-1, threads=0, info=None):
    """InferenceSession on the requested device; falls back to CPU. Returns (session, used device).
    gpu_id: CUDA GPU / DirectX adapter number (-1 = auto), or the OpenVINO device name ("" = auto).
    info (a dict) gets "target": which GPU or OpenVINO device the session was made for."""
    from . import devices
    import onnxruntime as ort
    try:  # onnxruntime 1.3x warns about "plugin EP devices" on every CUDA session: errors only
        ort.set_default_logger_severity(3)
    except Exception:
        pass
    dev = resolve_device(device)
    prov = ort.get_available_providers()
    so = _session_options(ort, threads)
    target = ""
    if dev == "cuda" and PROVIDER["cuda"] in prov:
        _preload_cuda()
        gpus = cuda_gpus()
        n = _gpu_number(gpu_id)
        if n < 0:
            n = gpus[0][0] if gpus else 0
        elif gpus and n not in [g[0] for g in gpus]:
            # e.g. 1 taken from the Windows Task Manager, where an integrated GPU is 0: CUDA counts NVIDIA only
            print("AUC: no CUDA GPU %d (CUDA GPUs: %s) - using GPU %d"
                  % (n, ", ".join("%d %s" % g for g in gpus), gpus[0][0]))
            n = gpus[0][0]
        target = "GPU %d %s" % (n, dict(gpus).get(n, ""))
        providers = [(PROVIDER["cuda"], {"device_id": n, "cudnn_conv_algo_search": "HEURISTIC"}),
                     "CPUExecutionProvider"]
    elif dev == "dml" and PROVIDER["dml"] in prov:
        so.enable_mem_pattern = False          # required by DirectML
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        ads = devices.dml_adapters()
        n = _gpu_number(gpu_id)
        if n < 0:
            n = devices.best_dml_adapter()
        elif ads and n not in [a[0] for a in ads]:
            print("AUC: no DirectX adapter %d (adapters: %s) - using %d"
                  % (n, ", ".join("%d %s" % a[:2] for a in ads), devices.best_dml_adapter()))
            n = devices.best_dml_adapter()
        target = "adapter %d %s" % (n, next((a[1] for a in ads if a[0] == n), ""))
        providers = [(PROVIDER["dml"], {"device_id": n}), "CPUExecutionProvider"]
    elif dev == "openvino" and PROVIDER["openvino"] in prov:
        names = [d[0] for d in devices.openvino_devices()]
        ovd = str(gpu_id) if isinstance(gpu_id, str) and gpu_id.strip() else devices.best_openvino_device()
        if names and ovd not in names and ovd.split(".")[0] not in names:
            print("AUC: no OpenVINO device %s (devices: %s) - using %s"
                  % (ovd, ", ".join(names), devices.best_openvino_device()))
            ovd = devices.best_openvino_device()
        target = "%s %s" % (ovd, dict(devices.openvino_devices()).get(ovd, ""))
        opts = {"device_type": ovd}
        cache = devices.openvino_cache_dir()
        if cache and ovd != "CPU":       # a GPU / NPU compiles a model for seconds: kept for the next sessions
            opts["cache_dir"] = cache
        providers = [(PROVIDER["openvino"], opts), "CPUExecutionProvider"]
    else:
        if dev in GPU_DEVICES:
            print("AUC: %s requested but onnxruntime has only %s - running on CPU" % (dev.upper(), prov))
        providers = ["CPUExecutionProvider"]
    try:
        sess = ort.InferenceSession(path, sess_options=so, providers=providers)
    except Exception as e:
        if providers == ["CPUExecutionProvider"]:
            raise
        print("AUC: GPU session failed (%s) - running on CPU" % e)
        sess = ort.InferenceSession(path, sess_options=_session_options(ort, threads), providers=["CPUExecutionProvider"])
    used = DEVICE_OF.get(sess.get_providers()[0], "cpu")
    if used == "cpu" and providers != ["CPUExecutionProvider"]:
        # onnxruntime may drop a GPU provider it cannot load (e.g. an openvino runtime of another version)
        print("AUC: %s could not be used for %s - running on CPU (see the messages above)"
              % (dev.upper(), os.path.basename(path)))
    if info is not None:
        info["target"] = " ".join(target.split()) if used != "cpu" else ""
    return sess, used


# =====================================================================
#                              one model
# =====================================================================
def load_meta(onnx_path, key=None):
    jp = os.path.splitext(onnx_path)[0] + ".json"
    meta = dict(FALLBACK_META.get(key, {}))
    if os.path.exists(jp):
        with open(jp, encoding="utf-8") as f:
            meta.update(json.load(f))
    return meta


def model_status(models_dir, key):
    """Short description of one model file for the dialog."""
    p = os.path.join(models_dir, MODEL_FILE[key])
    if not os.path.exists(p):
        return None, "no %s" % MODEL_FILE[key]
    m = load_meta(p, key)
    s = "mask mAP50 %.3f" % m["val_mask_mAP50"] if "val_mask_mAP50" in m else "no metrics"
    if m.get("draft"):
        s += ", DRAFT"
    return m, s


def group_map50(meta, bull_factor, bachelor_factor):
    """Mask mAP50 of each rookery split group at the chosen factors, from the table tools/eval_groups.py wrote
    into the model .json: {"nfs_bull": .., "nfs_female": .., "nfs_bachelor": .., "nfs_juvenile": ..} or {}."""
    t = (meta or {}).get("size_groups_mask_mAP50")
    if not t or not t.get("factors"):
        return {}
    f = np.array(t["factors"], np.float64)

    def at(name, k):
        v = t[name][int(np.abs(f - float(k)).argmin())]
        return float(v) if v is not None else None
    return {"nfs_bull": at("large", bull_factor), "nfs_female": at("small", bull_factor),
            "nfs_bachelor": at("large", bachelor_factor), "nfs_juvenile": at("small", bachelor_factor)}


def _nchw(rgb):
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def _nms(boxes, scores, thr):
    order = scores.argsort()[::-1]
    x1, y1, x2, y2 = boxes.T
    area = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) <= thr]
    return np.array(keep, dtype=np.int64)


class AucModel(object):
    """One YOLO-seg model. detect(rgb) -> boxes (N,4 xyxy window px), scores (N,)."""

    def __init__(self, key, path, device="auto", gpu_id=-1, threads=0, tile_gsd_m=0.012):
        self.key, self.path, self.threads = key, path, threads
        self.meta = load_meta(path, key)
        self.requested = resolve_device(device)
        self.gpu_error = None          # why the GPU stopped while counting (the model then runs on the CPU)
        self.info = {}                 # "target": the GPU / OpenVINO device
        self.sess, self.device = make_session(path, device, gpu_id, threads, self.info)
        inp = self.sess.get_inputs()[0]
        self.inp = inp.name
        size = inp.shape[2] if isinstance(inp.shape[2], int) else None
        self.size = int(size or self.meta.get("infer_imgsz") or 1280)
        m = self.meta
        self.tile_gsd = float(m["tile_gsd_mm"]) / 1000.0 if m.get("tile_gsd_mm") else float(tile_gsd_m)
        # infer_zoom: the animals this many times larger on the window than in training (finer mm/px)
        zoom = float(m.get("infer_zoom") or 1.0)
        self.res = self.tile_gsd * float(m.get("train_tile_px", 1024)) / float(m.get("train_imgsz", 640)) / zoom
        k = float(m.get("train_imgsz", 640)) / float(m.get("train_tile_px", 1024))
        self.max_len_px = float(m.get("seal_len_px_train_tile_max", 300)) * k * zoom   # in model input px
        self.max_det = int(m.get("max_det", 300))

    def describe(self):
        return "%s: %s, window %d px at %.1f mm/px, %s%s" % (
            LABEL.get(self.key, self.key), os.path.basename(self.path), self.size, self.res * 1000, self.device_text(),
            " (draft)" if self.meta.get("draft") else "")

    def device_text(self):
        """CUDA (GPU 0 NVIDIA ...), DML (adapter 1 AMD Radeon ...), OPENVINO (GPU Intel ...) or CPU."""
        t = self.info.get("target") if self.device != "cpu" else ""
        return "%s (%s)" % (self.device.upper(), t) if t else self.device.upper()

    def _run(self, x):
        """One window through the model. A GPU session can be made and still fail on a window: out of GPU memory
        (a 2048 px window on a small GPU), a GPU too old for this CUDA build, a driver error. Then the model goes
        on on the CPU (gpu_error says why) instead of stopping the count."""
        try:
            return self.sess.run(None, {self.inp: x})
        except Exception as e:
            if self.device == "cpu":
                raise
            msg = " ".join(str(e).split())[:300] or type(e).__name__
            print("AUC: %s on %s failed (%s) - running on the CPU" % (os.path.basename(self.path),
                                                                    self.device.upper(), msg))
            self.gpu_error = "%s: %s" % (self.device.upper(), msg)
            self.sess = None
            import gc
            gc.collect()                       # free the GPU session before the CPU one is made
            self.sess, self.device = make_session(self.path, "cpu", -1, self.threads, self.info)
            return self.sess.run(None, {self.inp: x})

    def detect(self, rgb, conf=0.35, measure=False):
        """Boxes (N,4) and confidences (N,); with measure=True also body sizes (N,2): length along the body
        (long side of the rotated rectangle around the mask) and mask area, in window px / px^2, and the mask
        outlines: [(M,2) window px, or None]."""
        outs = self._run(_nchw(rgb))
        pred = [o for o in outs if o.ndim == 3][0][0]
        protos = [o for o in outs if o.ndim == 4]
        protos = protos[0][0] if protos else None
        nm = protos.shape[0] if protos is not None else 32
        if pred.shape[0] < pred.shape[1]:            # classic head (4+nc+nm, N): needs NMS
            p = pred.T
            nc = p.shape[1] - 4 - nm
            score = p[:, 4:4 + nc].max(1)
            sel = score > conf
            p, score = p[sel], score[sel]
            cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
            boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
            coef = p[:, 4 + nc:]
            k = _nms(boxes, score, 0.6) if len(score) else np.zeros(0, np.int64)
            self.last_full = len(k) > self.max_det
            k = k[:self.max_det]
            boxes, score, coef = boxes[k], score[k], coef[k]
        else:                                        # end-to-end head (N, 6+nm): x1 y1 x2 y2 score cls coef
            # the head returns its max_det best: if even the last one passes the threshold, animals were cut off
            self.last_full = len(pred) > 0 and bool((pred[:, 4] > conf).all())
            p = pred[pred[:, 4] > conf]
            boxes, score, coef = p[:, :4], p[:, 4], p[:, 6:]
        boxes = np.clip(boxes, 0, self.size).astype(np.float64)
        ok = (boxes[:, 2] - boxes[:, 0] >= 2) & (boxes[:, 3] - boxes[:, 1] >= 2)
        boxes, score, coef = boxes[ok], score[ok].astype(np.float64), coef[ok]
        self.last_coef, self.last_protos = coef, protos     # for instance masks (tools/eval_groups.py)
        if not measure:
            return boxes, score
        meas = [self._body_size(protos, coef[i], boxes[i]) for i in range(len(boxes))]
        sizes = np.array([m[:2] for m in meas], np.float64).reshape(-1, 2)
        return boxes, score, sizes, [m[2] for m in meas]

    def _body_size(self, protos, coef, box):
        """(length, area, outline) of the instance mask inside the box, window px; outline (M,2) - the largest
        outer contour, simplified to about a mask pixel. Falls back to the box (outline None)."""
        import cv2
        x1, y1, x2, y2 = box
        fallback = (max(x2 - x1, y2 - y1), (x2 - x1) * (y2 - y1) * 0.6, None)
        if protos is None:
            return fallback
        nm, hp, wp = protos.shape
        s = wp / float(self.size)                      # proto px per window px
        px1, py1 = max(0, int(math.floor(x1 * s))), max(0, int(math.floor(y1 * s)))
        px2, py2 = min(wp, int(math.ceil(x2 * s))), min(hp, int(math.ceil(y2 * s)))
        if px2 - px1 < 2 or py2 - py1 < 2:
            return fallback
        crop = (coef @ protos[:, py1:py2, px1:px2].reshape(nm, -1)).reshape(py2 - py1, px2 - px1)
        k = 2                                          # upsample x2 for a smoother outline
        up = cv2.resize(crop.astype(np.float32), ((px2 - px1) * k, (py2 - py1) * k),
                        interpolation=cv2.INTER_LINEAR) > 0
        ys, xs = np.nonzero(up)
        if len(xs) < 6:
            return fallback
        pts = np.stack([xs, ys], 1).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        f = 1.0 / (s * k)                              # mask px -> window px
        outline = None
        cs = cv2.findContours(up.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cs = cs[0] if len(cs) == 2 else cs[1]          # OpenCV 4 / 3
        if cs:
            c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.0, True).reshape(-1, 2).astype(np.float64)
            if len(c) >= 3:
                outline = ((c + 0.5) / k + (px1, py1)) / s    # mask px -> proto px -> window px
        return max(rw, rh) * f, len(xs) * f * f, outline


# =====================================================================
#                              pipeline
# =====================================================================
def _box_iou(a, B):
    xx1 = np.maximum(a[0], B[:, 0]); yy1 = np.maximum(a[1], B[:, 1])
    xx2 = np.minimum(a[2], B[:, 2]); yy2 = np.minimum(a[3], B[:, 3])
    inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / (aa + ab - inter + 1e-12)


PUP_SAME_IOM = 0.3     # fur seal pup and sea lion pup outlines overlapping more (of the smaller): one animal


def _nearest_within(q, ref, r):
    """For each point of q (N, 2) the distance to the nearest point of ref (M, 2) and its index, if closer than r
    (else inf, -1). A grid of cells of r, so that large colonies stay fast."""
    n = len(q)
    dist, idx = np.full(n, np.inf), np.full(n, -1, np.int64)
    if n == 0 or len(ref) == 0 or r <= 0:
        return dist, idx
    cells = {}
    for j, (cx, cy) in enumerate(np.floor(ref / r).astype(np.int64)):
        cells.setdefault((cx, cy), []).append(j)
    for i, (cx, cy) in enumerate(np.floor(q / r).astype(np.int64)):
        cand = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in cells.get((cx + dx, cy + dy), ())]
        if cand:
            d = np.hypot(ref[cand, 0] - q[i, 0], ref[cand, 1] - q[i, 1])
            k = int(d.argmin())
            if d[k] <= r:
                dist[i], idx[i] = d[k], cand[k]
    return dist, idx


def _outline_inter(p, q, px=0.01):
    """(intersection, area of p, area of q) of two outlines (metres), rasterised at 1 cm, in px."""
    import cv2
    lo = np.minimum(p.min(0), q.min(0))
    hi = np.maximum(p.max(0), q.max(0))
    w, h = (np.ceil((hi - lo) / px) + 2).astype(int)
    if w * h > 4e6:
        return 0.0, 1.0, 1.0
    a = np.zeros((h, w), np.uint8)
    b = np.zeros((h, w), np.uint8)
    cv2.fillPoly(a, [np.round((p - lo) / px).astype(np.int32)], 1)
    cv2.fillPoly(b, [np.round((q - lo) / px).astype(np.int32)], 1)
    return float((a & b).sum()), max(1.0, float(a.sum())), max(1.0, float(b.sum()))


def _outline_overlap(p, q, px=0.01):
    """Intersection / the smaller area of two outlines (metres), rasterised at 1 cm."""
    i, sa, sb = _outline_inter(p, q, px)
    return i / min(sa, sb)


PUP_TOO_BIG = 1.8      # a pup outline larger than this x the median pup outline of the count is not a pup
WEAK_ADULT = 0.5       # an adult point less confident than this x the pup point on it is not an adult under the pup


def one_point(animals, counts, units_per_m=(1.0, 1.0), same_iom=0.5, pup_big=PUP_TOO_BIG):
    """The user's rule: one animal - one point. After all the other merges (box overlaps, block seams, pups of the
    two species), two points whose mask outlines overlap by more than same_iom of the smaller outline (0 = off)
    are one animal:
    - a pup and an adult: if the pup covers no more than same_iom of the adult outline and the adult point is at
      least WEAK_ADULT x as confident as the pup point, the pup lies on an adult - two animals, both kept (a weaker
      adult point there is the adult model's second take of the pup, often an outline a bit wider than the pup).
      Otherwise one animal: a pup if the pup outline is pup-sized (at most pup_big x the median outline of that pup
      class in this count), so the adult point is dropped; else a young seal that the pup model took too, so the
      pup point is dropped;
    - any other two points, of one class or two: the less confident one is dropped.
    On the 24 July 2026 count (all four classes, fur seal adults from confidence 0.05, observer's 31 540 fur seal
    pups) 1 588 of 48 339 points were dropped: 1 050 pup points on young fur seals in the surf and on the beach
    (pup outlines 0.12-0.33 m2; the pups the observer marked are 0.04-0.11 m2), 330 second points of one fur seal
    from the adult model, 169 adult points on fur seal pups; 4 dropped pup points lay on an observer's pup, the pup
    precision rose from 0.889 to 0.919 at the same recall (0.900). 42 pairs stay as pups lying on adults. On the
    observer's adult counts in hexagons (25 and 20 June, confidence 0.05) the fur seal adult F1 rose from 0.935 to
    0.945 and stayed 0.965-0.966.
    Changes animals and counts in place; returns {"one_animal_dropped": n, "one_animal": {what: n}}."""
    import cv2
    out = {"one_animal_dropped": 0, "one_animal": {}}
    if same_iom <= 0 or len(animals) < 2:
        return out
    s = np.array([float(units_per_m[0]), float(units_per_m[1])])
    idx, polys = [], []
    for i, a in enumerate(animals):
        o = a.get("outline")
        if o is not None and len(o) >= 3:
            idx.append(i)
            polys.append(np.asarray(o, float) / s)
    if len(idx) < 2:
        return out
    lo = np.array([p.min(0) for p in polys])
    hi = np.array([p.max(0) for p in polys])
    # m2; shifted to the outline's corner first: float32 of absolute coordinates (degrees / m) is too coarse
    area = np.array([abs(float(cv2.contourArea((p - lo[k]).astype(np.float32)))) for k, p in enumerate(polys)])
    med = {}
    for c in ("nfs_pup", "ssl_pup"):
        v = [area[k] for k, i in enumerate(idx) if animals[i]["cls"] == c]
        if len(v) >= 10:
            med[c] = float(np.median(v))
    G = 2.0
    cells = {}
    for k, c in enumerate(np.floor((lo + hi) / 2 / G).astype(np.int64)):
        cells.setdefault((c[0], c[1]), []).append(k)
    pairs = []
    for k, c in enumerate(np.floor((lo + hi) / 2 / G).astype(np.int64)):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in cells.get((c[0] + dx, c[1] + dy), ()):
                    if j <= k or (lo[k] >= hi[j]).any() or (lo[j] >= hi[k]).any():
                        continue
                    inter, sa, sb = _outline_inter(polys[k], polys[j])
                    if inter > same_iom * min(sa, sb):
                        pairs.append((inter / min(sa, sb), k, j, inter, sa, sb))
    pairs.sort(key=lambda t: -t[0])
    drop, why = set(), {}
    for _, k, j, inter, sa, sb in pairs:
        if k in drop or j in drop:
            continue
        ck, cj = animals[idx[k]]["cls"], animals[idx[j]]["cls"]
        pk, pj = ck.endswith("pup"), cj.endswith("pup")
        if pk != pj:
            pu, ad, s_pu, s_ad = (k, j, sa, sb) if pk else (j, k, sb, sa)
            cp = animals[idx[pu]]["cls"]
            if inter <= same_iom * s_ad and animals[idx[ad]]["conf"] >= WEAK_ADULT * animals[idx[pu]]["conf"]:
                continue                                  # a pup lying on an adult: two animals
            if cp in med and area[pu] > pup_big * med[cp]:
                d, w = pu, "%s point on a young seal (%s too)" % (cp, animals[idx[ad]]["cls"])
            else:
                d, w = ad, "%s point on a %s" % (animals[idx[ad]]["cls"], cp)
        else:
            d = k if animals[idx[k]]["conf"] < animals[idx[j]]["conf"] else j
            w = "%s twice" % ck if ck == cj else "%s and %s" % tuple(sorted((ck, cj)))
        drop.add(d)
        why[w] = why.get(w, 0) + 1
    if drop:
        gone = set(idx[d] for d in drop)
        for i in gone:
            counts[animals[i]["cls"]] -= 1
        animals[:] = [a for i, a in enumerate(animals) if i not in gone]
    out["one_animal_dropped"] = len(drop)
    out["one_animal"] = dict(sorted(why.items(), key=lambda t: -t[1]))
    return out


def pup_species(animals, counts, units_per_m=(1.0, 1.0), near_m=1.0, same_iom=PUP_SAME_IOM):
    """The user's rule: a pup next to sea lions is a sea lion pup. On the counted animals (before the age groups):
    - a fur seal pup whose mask outline overlaps a sea lion pup's by more than same_iom of the smaller one (0 = off)
      is that sea lion pup found again by the fur seal pup model: dropped. On the observer's 2026 counts 389 of 399 such
      pups were the observer's sea lion pups, and none of 126 on the fur seal pup count was a fur seal pup;
    - a fur seal pup whose nearest adult is a sea lion closer than near_m (centres; 0 = off) is a sea lion pup.
      At 1 m: 40 % of the observer's sea lion pups taken by the fur seal pup model alone, and 0.5 % of the
      observer's fur seal pups.
    Needs the sea lion pups counted. Changes animals and counts in place; returns {"pups_dropped", "pups_to_ssl"}."""
    out = {"pups_dropped": 0, "pups_to_ssl": 0}
    if "nfs_pup" not in counts or "ssl_pup" not in counts:
        return out
    ux, uy = units_per_m
    m = lambda a: np.array([a["x"] / ux, a["y"] / uy])
    ip = [i for i, a in enumerate(animals) if a["cls"] == "nfs_pup"]
    isp = [i for i, a in enumerate(animals) if a["cls"] == "ssl_pup"]
    if not ip:
        return out
    q = np.array([m(animals[i]) for i in ip])
    drop = set()
    if isp and same_iom > 0:
        d, j = _nearest_within(q, np.array([m(animals[i]) for i in isp]), 1.5)
        for k, (dk, jk) in enumerate(zip(d, j)):
            if jk < 0:
                continue
            a, b = animals[ip[k]], animals[isp[jk]]
            if a.get("outline") is not None and b.get("outline") is not None:
                s = np.array([ux, uy])
                same = _outline_overlap(np.asarray(a["outline"]) / s, np.asarray(b["outline"]) / s) > same_iom
            else:
                same = dk < 0.25
            if same:
                drop.add(ip[k])
    if near_m > 0:
        sa = np.array([m(a) for a in animals if a["cls"] == "ssl_adult"]).reshape(-1, 2)
        na = np.array([m(a) for a in animals if a["cls"] == "nfs_adult"]).reshape(-1, 2)
        ds, _ = _nearest_within(q, sa, near_m)
        dn, _ = _nearest_within(q, na, near_m)
        for k in range(len(ip)):
            if ip[k] not in drop and ds[k] <= near_m and ds[k] < dn[k]:
                animals[ip[k]]["cls"] = "ssl_pup"
                out["pups_to_ssl"] += 1
    if drop:
        animals[:] = [a for i, a in enumerate(animals) if i not in drop]
    out["pups_dropped"] = len(drop)
    counts["nfs_pup"] -= out["pups_dropped"] + out["pups_to_ssl"]
    counts["ssl_pup"] += out["pups_to_ssl"]
    return out


def merge_windows(boxes, scores, wins, iou_thr):
    """Same animal found in several overlapping windows: keep the most confident one.
    Detections of one window are never merged (the end-to-end head already separated them)."""
    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    order = scores.argsort()[::-1]
    removed = np.zeros(len(boxes), bool)
    keep = []
    for i in order:
        if removed[i]:
            continue
        keep.append(i)
        iou = _box_iou(boxes[i], boxes)
        removed |= (iou > iou_thr) & (wins != wins[i])
    return np.array(keep, np.int64)


def suppress_nested(boxes, scores, iou_thr, iom_thr):
    """One class, all windows together: drop a detection that repeats a more confident one -
    box IoU above iou_thr (a double from the same window) or lying mostly inside it / containing it
    (intersection / smaller box area above iom_thr: a part of an animal, or one box over two animals).
    Returns the indices kept."""
    n = len(boxes)
    if n == 0:
        return np.zeros(0, np.int64)
    order = scores.argsort()[::-1]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    removed = np.zeros(n, bool)
    keep = []
    for i in order:
        if removed[i]:
            continue
        keep.append(i)
        b = boxes[i]
        xx1 = np.maximum(b[0], boxes[:, 0]); yy1 = np.maximum(b[1], boxes[:, 1])
        xx2 = np.minimum(b[2], boxes[:, 2]); yy2 = np.minimum(b[3], boxes[:, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (area[i] + area - inter + 1e-12)
        iom = inter / (np.minimum(area[i], area) + 1e-12)
        dup = (iou > iou_thr) | (iom > iom_thr)
        dup[i] = False
        removed |= dup
    return np.array(keep, np.int64)


def window_starts(n, win, stride):
    if n <= win:
        return [0]
    xs = list(range(0, n - win, stride))
    xs.append(n - win)
    return xs


class AucPipeline(object):
    def __init__(self, models_dir, params=None, log=print):
        self.p = dict(DEFAULTS)
        self.p.update(params or {})
        self.log = log
        p = self.p
        self.window_pct = max(25, min(100, int(round(float(p.get("window_pct", 100))))))
        want = [k.strip() for k in str(p["classes"]).split(",") if k.strip() in SPECIES_KEYS]
        self.models, self.missing = [], []
        for key in want:
            path = os.path.join(models_dir, MODEL_FILE[key])
            if not os.path.exists(path):
                self.missing.append(key)
                continue
            self.models.append(AucModel(key, path, p["device"], device_target(p), p["threads"],
                                        p["tile_gsd_mm"] / 1000.0))
        if not self.models:
            raise FileNotFoundError("No AUC models for %s in %s" % (", ".join(want) or "-", models_dir))
        # classes whose body length is measured from the mask (fur seal bulls / females split)
        self.measure = set(k.strip() for k in str(p.get("measure", "")).split(",") if k.strip())
        self.r_min = min(m.res for m in self.models)
        # block padding: the largest animal of any model fits entirely into the padding
        self.pad_m = max(m.max_len_px * m.res for m in self.models) * 1.2 + 32 * self.r_min

    def describe(self):
        lines = [m.describe() for m in self.models]
        lines += ["%s: model file missing - not counted" % LABEL[k] for k in self.missing]
        return "\n".join(lines)

    def devices(self):
        return sorted(set(m.device for m in self.models))

    def gpu_fallback(self):
        """Text if a GPU was requested but some models run on the CPU, else ''."""
        bad = [m for m in self.models + [getattr(self, "harem_model", None)]
               if m is not None and m.requested in GPU_DEVICES and m.device == "cpu"]
        if not bad:
            return ""
        names = ", ".join(LABEL.get(m.key, m.key) for m in bad)
        err = next((m.gpu_error for m in bad if m.gpu_error), None)
        other = {"cuda": "the device GPU (DirectML)", "dml": "another GPU",
                 "openvino": "another OpenVINO device (GPU / CPU)"}.get(bad[0].requested, "another device")
        if err:
            return ("%s ran on the CPU: the GPU failed while counting (%s). Usually the GPU memory is too small for "
                    "the model window, or the GPU or its driver is too old for this onnxruntime build. Try %s or a "
                    "smaller Prediction window (tab Settings), or update the GPU driver." % (names, err, other))
        return ("%s was requested, but %s ran on the CPU: the GPU session could not be created (see the Metashape "
                "console). Check the device and GPU in the dialog, update the GPU driver, or run "
                "install_metashape.bat again (it checks the GPU and offers another build when this one does not "
                "work)." % (bad[0].requested.upper(), names))

    # ------------------------------------------------------------------
    def run(self, read, extent, units_per_m=(1.0, 1.0), region_polys=None, progress=None):
        """extent = (left, top, right, bottom) in CRS units; units_per_m = CRS units per metre (x, y);
        region_polys - polygons (Nx2, CRS units): count only animals with the centre inside;
        progress(stage, done, total, counts) -> False to stop.
        Returns {"animals": [{"cls", "x", "y", "conf", "len_m", "body_len_m", "area_m2", "outline"}], "counts",
        "stats"}; x, y = box centre (CRS); body sizes and the mask outline ((M,2) CRS units) for the measured
        classes only."""
        import cv2
        from .geometry import point_in_polys
        t0 = time.time()
        p = self.p
        left, top, right, bottom = extent
        if region_polys:
            allp = np.vstack(region_polys)
            left, right = max(left, allp[:, 0].min()), min(right, allp[:, 0].max())
            bottom, top = max(bottom, allp[:, 1].min()), min(top, allp[:, 1].max())
        if right <= left or top <= bottom:
            raise ValueError("Empty processing area")
        ux, uy = units_per_m
        r0 = self.r_min
        rx0, ry0 = r0 * ux, r0 * uy
        W0, H0 = int(math.ceil((right - left) / rx0)), int(math.ceil((top - bottom) / ry0))   # area in r0 px
        B = int(p["block_px"])
        pad = int(math.ceil(self.pad_m / r0))
        nbx, nby = max(1, int(math.ceil(W0 / float(B)))), max(1, int(math.ceil(H0 / float(B))))
        counts = {m.key: 0 for m in self.models}
        stats = {"blocks": nbx * nby, "blocks_read": 0, "windows_run": {m.key: 0 for m in self.models},
                 "r_mm": {m.key: round(m.res * 1000, 2) for m in self.models},
                 "devices": {m.key: m.device for m in self.models}, "t_infer_s": 0.0, "t_read_s": 0.0,
                 "gpu_fallback": self.gpu_fallback()}
        animals = []
        total = nbx * nby

        def prog(done):
            if progress is not None and progress("count", done, total, dict(counts)) is False:
                raise Cancelled()

        def block_touches_region(x0, y0, x1, y1):
            if not region_polys:
                return True
            return any(q[:, 0].max() >= x0 and q[:, 0].min() <= x1 and q[:, 1].max() >= y1 and q[:, 1].min() <= y0
                       for q in region_polys)

        done = 0
        for bj in range(nby):
            for bi in range(nbx):
                # block core in r0 px of the area, and in CRS units
                c0x, c0y = bi * B, bj * B
                c1x, c1y = min(W0, c0x + B), min(H0, c0y + B)
                core = (left + c0x * rx0, top - c0y * ry0, left + c1x * rx0, top - c1y * ry0)  # xmin ymax xmax ymin
                if not block_touches_region(*core):
                    done += 1
                    prog(done)
                    continue
                gx0, gy0 = c0x - pad, c0y - pad
                bw, bh = (c1x - c0x) + 2 * pad, (c1y - c0y) + 2 * pad
                bxmin, bymax = left + gx0 * rx0, top - gy0 * ry0
                t = time.time()
                img0 = read(bxmin, bymax, bw, bh, rx0, ry0)
                stats["t_read_s"] += time.time() - t
                stats["blocks_read"] += 1
                if (img0[:, :, 3] > 0).mean() < 1e-4:
                    done += 1
                    prog(done)
                    continue
                block_animals = []
                for m in self.models:
                    f = r0 / m.res                    # <= 1: model pixels per r0 pixel
                    if abs(f - 1.0) < 1e-3:
                        img = img0
                    else:
                        img = cv2.resize(img0, (max(1, int(round(bw * f))), max(1, int(round(bh * f)))),
                                         interpolation=cv2.INTER_AREA)
                    sx, sy = bw / float(img.shape[1]), bh / float(img.shape[0])   # r0 px per model px
                    found = self._run_model(m, img, stats, lambda: prog(done))
                    if found is None:
                        continue
                    boxes, scores, sizes, outlines = found
                    for k in range(len(boxes)):
                        x1, y1, x2, y2 = boxes[k]
                        cxp, cyp = 0.5 * (x1 + x2) * sx, 0.5 * (y1 + y2) * sy      # r0 px within the block
                        cx, cy = bxmin + cxp * rx0, bymax - cyp * ry0
                        if not (core[0] <= cx < core[2] and core[3] < cy <= core[1]):
                            continue                  # centre outside the block core: counted in a neighbour
                        if region_polys and not point_in_polys(cx, cy, region_polys):
                            continue
                        a = {"cls": m.key, "x": cx, "y": cy, "conf": float(scores[k]),
                             "len_m": max(x2 - x1, y2 - y1) * m.res,
                             "body_len_m": float(sizes[k][0]) * m.res if m.key in self.measure else None,
                             "area_m2": float(sizes[k][1]) * m.res ** 2 if m.key in self.measure else None,
                             "bpx": np.array([x1 * sx, y1 * sy, x2 * sx, y2 * sy])}
                        if outlines[k] is not None:   # mask outline, CRS units
                            o = outlines[k]
                            a["outline"] = np.stack([bxmin + o[:, 0] * sx * rx0, bymax - o[:, 1] * sy * ry0], 1)
                        block_animals.append(a)
                if len(self.models) > 1 and p["cross_iou"] > 0 and block_animals:
                    n0 = len(block_animals)
                    # a fur seal pup on a sea lion pup: left to pup_species (the sea lion pup stays), not to the
                    # confidence - the same id never suppresses
                    cls_id = np.array([SPECIES_KEYS.index("ssl_pup" if a["cls"] == "nfs_pup" else a["cls"])
                                       for a in block_animals])
                    keep = merge_windows(np.array([a["bpx"] for a in block_animals]),
                                         np.array([a["conf"] for a in block_animals]), cls_id, float(p["cross_iou"]))
                    block_animals = [block_animals[i] for i in sorted(keep)]
                    stats["cross_class_removed"] = stats.get("cross_class_removed", 0) + n0 - len(block_animals)
                for a in block_animals:
                    q = a.pop("bpx")
                    # box in CRS units (y flipped so that y1 < y2); near a block seam: checked again below
                    a["_box"] = (bxmin + q[0] * rx0, q[1] * ry0 - bymax, bxmin + q[2] * rx0, q[3] * ry0 - bymax)
                    a["_seam"] = total > 1 and (min(a["x"] - core[0], core[2] - a["x"]) < pad * rx0 or
                                                min(core[1] - a["y"], a["y"] - core[3]) < pad * ry0)
                    animals.append(a)
                    counts[a["cls"]] += 1
                done += 1
                prog(done)
        animals = self._merge_seams(animals, counts, stats)
        stats.update(pup_species(animals, counts, units_per_m, float(p.get("pup_ssl_near_m", 0) or 0),
                                 float(p.get("pup_same_pct", 0) or 0) / 100.0))
        stats.update(one_point(animals, counts, units_per_m, float(p.get("one_animal_pct", 0) or 0) / 100.0))
        stats["devices"] = {m.key: m.device for m in self.models}    # a GPU may have failed while counting
        stats["gpu_fallback"] = self.gpu_fallback()
        stats["t_total_s"] = time.time() - t0
        stats["t_infer_s"] = round(stats["t_infer_s"], 1)
        stats["t_read_s"] = round(stats["t_read_s"], 1)
        return {"animals": animals, "counts": counts, "stats": stats, "describe": self.describe()}

    def _merge_seams(self, animals, counts, stats):
        """Two neighbouring blocks see an animal on their seam slightly differently (resampling), so both may
        put its centre into their own core. Same class near seams: duplicates removed as within a block."""
        p = self.p
        drop = set()
        for key in counts:
            idx = [i for i, a in enumerate(animals) if a["_seam"] and a["cls"] == key]
            if len(idx) < 2:
                continue
            boxes = np.array([animals[i]["_box"] for i in idx], np.float64)
            scores = np.array([animals[i]["conf"] for i in idx])
            iom = float(p.get("nest_iom", 0)) or 1.01
            keep = set(suppress_nested(boxes, scores, min(float(p["dup_iou"]), float(p["self_iou"])), iom))
            drop.update(idx[k] for k in range(len(idx)) if k not in keep)
        out = []
        for i, a in enumerate(animals):
            if i in drop:
                counts[a["cls"]] -= 1
                continue
            del a["_box"], a["_seam"]
            out.append(a)
        if drop:
            stats["seam_removed"] = len(drop)
        return out

    def _run_model(self, m, img, stats, tick):
        """All windows of one model over one block image -> merged (boxes, scores) in image px.
        The window (S px of the image) may be smaller than the model input (W px, fixed in the ONNX): then the
        rest of the input is padded grey, as in training letterbox - fewer animals per window, same scale."""
        W = m.size
        S = max(256, min(W, int(round(W * self.window_pct / 100.0 / 32.0)) * 32))
        H_, W_ = img.shape[:2]
        overlap = min(int(math.ceil(m.max_len_px * 1.15)) + 8, S // 2)
        stride = S - overlap
        xs, ys = window_starts(W_, S, stride), window_starts(H_, S, stride)
        conf = float(self.p.get("conf_" + m.key, 0.35))
        measure = m.key in self.measure
        all_b, all_s, all_w, all_z, all_o = [], [], [], [], []
        margin = 3
        nwin = 0
        stats.setdefault("window_px", {})[m.key] = S
        stats.setdefault("windows_full", {}).setdefault(m.key, 0)
        for j, y0 in enumerate(ys):
            for i, x0 in enumerate(xs):
                tile = img[y0:y0 + S, x0:x0 + S]
                if tile.shape[0] != W or tile.shape[1] != W:
                    t2 = np.zeros((W, W, 4), np.uint8)
                    t2[:tile.shape[0], :tile.shape[1]] = tile
                    tile = t2
                v = tile[:S, :S, 3] > 0
                if v.mean() < 0.002:
                    continue
                v = tile[:, :, 3] > 0
                rgb = tile[:, :, :3].copy()
                rgb[~v] = 114
                t = time.time()
                if measure:
                    boxes, scores, sizes, outs = m.detect(rgb, conf, measure=True)
                else:
                    boxes, scores = m.detect(rgb, conf)
                    sizes, outs = np.zeros((len(boxes), 2)), [None] * len(boxes)
                stats["t_infer_s"] += time.time() - t
                stats["windows_run"][m.key] += 1
                if getattr(m, "last_full", False):
                    stats["windows_full"][m.key] += 1
                nwin += 1
                if nwin % 4 == 0:
                    tick()
                for k in range(len(boxes)):
                    x1, y1, x2, y2 = boxes[k]
                    # cut by a window edge that has a neighbouring window: complete in the neighbour
                    if (i > 0 and x1 <= margin) or (j > 0 and y1 <= margin) or \
                       (i < len(xs) - 1 and x2 >= S - 1 - margin) or (j < len(ys) - 1 and y2 >= S - 1 - margin):
                        continue
                    if x1 >= S or y1 >= S:              # in the grey padding (should not happen)
                        continue
                    all_b.append(boxes[k] + [x0, y0, x0, y0])
                    all_s.append(scores[k])
                    all_w.append(j * len(xs) + i)
                    all_z.append(sizes[k])
                    all_o.append(outs[k] + (x0, y0) if outs[k] is not None else None)
        if not all_b:
            return None
        boxes, scores, wins, sizes = np.array(all_b), np.array(all_s), np.array(all_w), np.array(all_z)
        keep = merge_windows(boxes, scores, wins, float(self.p["dup_iou"]))
        boxes, scores, sizes, all_o = boxes[keep], scores[keep], sizes[keep], [all_o[i] for i in keep]
        if float(self.p.get("nest_iom", 0)) > 0:
            keep = suppress_nested(boxes, scores, float(self.p["self_iou"]), float(self.p["nest_iom"]))
            stats["nested_removed"] = stats.get("nested_removed", 0) + len(boxes) - len(keep)
            boxes, scores, sizes, all_o = boxes[keep], scores[keep], sizes[keep], [all_o[i] for i in keep]
        return boxes, scores, sizes, all_o
