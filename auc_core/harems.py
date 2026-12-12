# -*- coding: utf-8 -*-
"""
Fur seal harem spots: the model nfs_harem_seg (YOLO26n-seg, one class) outlines the harems on the whole
orthomosaic at 10 cm/px, eight times coarser than the counting models: a harem spot is metres to hundreds of
metres across. The spots stand in for the hand-drawn rookery polygon of the fur seal split.

The model was trained on the plugin's own counts (tools/nfs_harem_export.py, tools/nfs_harem_build.py): the
females and bulls inside the operator's Rookery polygons, joined and grown to twice their area, on surveys before
1 August. Fur seal harems last until then (harem_period).
"""
import math
import os
import time

import numpy as np

HAREM_MODEL = "nfs_harem_seg"      # models/<this>.onnx + .json
HAREM_KEY = "nfs_harem"
HAREM_GSD_M = 0.1                  # the model scale (m/px) unless its .json gives tile_gsd_mm
READ_GSD_M = 0.05                  # read at 5 cm/px and averaged to the model scale, as the training tiles were
GREY = 114                         # no data, as in the training tiles
MIN_SPOT_M2 = 0.25                 # smaller pieces are dropped
BLOCK_PX = 2560                    # the orthomosaic is read in blocks of this many model pixels


def harem_model_path(models_dir):
    return os.path.join(models_dir or "", HAREM_MODEL + ".onnx")


def harem_model_meta(models_dir):
    """The .json of the harem model, or None if there is no model file."""
    from .pipeline import load_meta
    p = harem_model_path(models_dir)
    return load_meta(p) if os.path.exists(p) else None


def harem_period(day, until="08-01"):
    """True if the survey day (datetime.date) is before `until` (MM-DD) - the harems in place; False from it;
    None if the date is unknown."""
    if day is None:
        return None
    mm, dd = (int(v) for v in str(until).split("-"))
    return (day.month, day.day) < (mm, dd)


def load_harem_model(models_dir, device="auto", gpu_id=-1, threads=0):
    """AucModel of the harem spots, or None if there is no model file."""
    from .pipeline import AucModel
    p = harem_model_path(models_dir)
    if not os.path.exists(p):
        return None
    return AucModel(HAREM_KEY, p, device, gpu_id, threads, tile_gsd_m=HAREM_GSD_M)


def read_area(read, extent, units_per_m=(1.0, 1.0), res_m=HAREM_GSD_M, progress=None):
    """The area extent = (left, top, right, bottom; CRS units) at res_m m/px.
    read(xmin, ymax, w, h, rx, ry) -> (h, w, 4) RGBA; the area is read in blocks at READ_GSD_M and averaged down.
    progress(done, total) -> False to stop. Returns (rgb (H, W, 3) uint8, GREY where there is no data,
    data (H, W) bool)."""
    import cv2
    from .pipeline import Cancelled
    left, top, right, bottom = extent
    rx, ry = res_m * units_per_m[0], res_m * units_per_m[1]
    W, H = int(math.ceil((right - left) / rx)), int(math.ceil((top - bottom) / ry))
    f = max(1, int(round(res_m / READ_GSD_M)))
    rgb = np.full((H, W, 3), GREY, np.uint8)
    data = np.zeros((H, W), bool)
    blocks = [(x0, y0) for y0 in range(0, H, BLOCK_PX) for x0 in range(0, W, BLOCK_PX)]
    for i, (x0, y0) in enumerate(blocks):
        w, h = min(BLOCK_PX, W - x0), min(BLOCK_PX, H - y0)
        img = read(left + x0 * rx, top - y0 * ry, w * f, h * f, rx / f, ry / f)
        if f > 1:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        ok = img[:, :, 3] > 127
        rgb[y0:y0 + h, x0:x0 + w][ok] = img[:, :, :3][ok]
        data[y0:y0 + h, x0:x0 + w] = ok
        if progress is not None and progress(i + 1, len(blocks)) is False:
            raise Cancelled()
    return rgb, data


def spot_mask(model, rgb, data, conf=0.05, min_m2=MIN_SPOT_M2, progress=None):
    """Harem spot mask (H, W) uint8 0/1 of an RGB image at the model scale (rgb GREY and data False where the
    orthomosaic has no data): the masks of all spots above conf joined (spot_scores); pieces under min_m2 dropped.
    progress(done, total) -> False to stop. Returns (mask, windows run)."""
    sc, nwin = spot_scores(model, rgb, data, conf, progress)
    return drop_small((sc >= np.float16(conf)).astype(np.uint8), model.res, min_m2), nwin


def spot_scores(model, rgb, data, conf=0.05, progress=None):
    """Per pixel the highest confidence of the spots above conf that cover it (float16; 0 = none), so that a
    higher threshold can be applied later. Windows of the model size overlap by 1/8 of the window on each side
    and only their central part is kept. Returns (scores, windows run)."""
    import cv2
    from .pipeline import Cancelled
    H, W = data.shape
    S = model.size
    M = S // 8
    step = S - 2 * M
    out = np.zeros((H, W), np.float16)
    wins = [(cy, cx) for cy in range(0, H, step) for cx in range(0, W, step)
            if data[cy:min(H, cy + step), cx:min(W, cx + step)].mean() >= 0.005]
    for n, (cy, cx) in enumerate(wins):
        y0, x0 = cy - M, cx - M
        ya, yb, xa, xb = max(0, y0), min(H, y0 + S), max(0, x0), min(W, x0 + S)
        win = np.full((S, S, 3), GREY, np.uint8)
        win[ya - y0:yb - y0, xa - x0:xb - x0] = rgb[ya:yb, xa:xb]
        boxes, scores = model.detect(win, conf)
        coef, protos = model.last_coef, model.last_protos
        wm = np.zeros((S, S), np.float16)
        if protos is not None and len(boxes):
            nm, hp, wp = protos.shape
            s = wp / float(S)
            for b, cf, sc in zip(boxes, coef, scores):
                px1, py1 = max(0, int(np.floor(b[0] * s))), max(0, int(np.floor(b[1] * s)))
                px2, py2 = min(wp, int(np.ceil(b[2] * s))), min(hp, int(np.ceil(b[3] * s)))
                if px2 - px1 < 1 or py2 - py1 < 1:
                    continue
                lg = (cf @ protos[:, py1:py2, px1:px2].reshape(nm, -1)).reshape(py2 - py1, px2 - px1)
                X1, Y1 = int(round(px1 / s)), int(round(py1 / s))
                X2, Y2 = min(S, int(round(px2 / s))), min(S, int(round(py2 / s)))
                if X2 <= X1 or Y2 <= Y1:
                    continue
                up = cv2.resize(lg.astype(np.float32), (X2 - X1, Y2 - Y1), interpolation=cv2.INTER_LINEAR) > 0
                part = wm[Y1:Y2, X1:X2]
                part[up] = np.maximum(part[up], np.float16(sc))
        ca, cb = cy, min(H, cy + step)          # the central part of the window
        da, db = cx, min(W, cx + step)
        out[ca:cb, da:db] = wm[ca - y0:cb - y0, da - x0:db - x0]
        if progress is not None and progress(n + 1, len(wins)) is False:
            raise Cancelled()
    out[~data] = 0
    return out, len(wins)


def drop_small(mask, res_m, min_m2=MIN_SPOT_M2):
    import cv2
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    small = st[:, cv2.CC_STAT_AREA] * res_m ** 2 < min_m2
    small[0] = True
    mask = mask.copy()
    mask[small[lab]] = 0
    return mask


def grow_mask(mask, res_m, grow_m):
    """The spots grown outwards by grow_m metres (0 = as they are)."""
    import cv2
    if grow_m <= 0:
        return mask
    r = max(1, int(round(grow_m / res_m)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask, k)


def mask_rings(mask, left, top, rx, ry, eps_px=1.0):
    """Outer outlines of the spots in CRS units: [(N, 2) float64] through the pixel centres; holes are not kept."""
    import cv2
    cs = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    out = []
    for c in cs:
        q = cv2.approxPolyDP(c, eps_px, True).reshape(-1, 2).astype(np.float64)
        if len(q) >= 3:
            out.append(np.column_stack([left + (q[:, 0] + 0.5) * rx, top - (q[:, 1] + 0.5) * ry]))
    return out


def find_harem_spots(model, read, extent, units_per_m=(1.0, 1.0), conf=0.05, grow_m=0.0, progress=None):
    """Harem spots on the orthomosaic area extent = (left, top, right, bottom; CRS units).
    progress(stage, done, total) -> False to stop; stages "read" (blocks) and "find" (model windows).
    Returns {"rings": [(N, 2) CRS], "spots", "area_m2", "windows", "t_read_s", "t_find_s", "res_m", "conf",
    "grow_m"}."""
    t0 = time.time()
    res = model.res
    pr = (lambda st: (lambda d, t: progress(st, d, t))) if progress is not None else (lambda st: None)
    rgb, data = read_area(read, extent, units_per_m, res, pr("read"))
    t1 = time.time()
    mask, nwin = spot_mask(model, rgb, data, conf, progress=pr("find"))
    del rgb
    mask = grow_mask(mask, res, grow_m)
    mask[~data] = 0
    grid = (extent[0], extent[1], res * units_per_m[0], res * units_per_m[1])
    rings = mask_rings(mask, *grid)
    return {"rings": rings, "spots": len(rings), "area_m2": round(float(mask.sum()) * res * res, 1),
            "windows": nwin, "t_read_s": round(t1 - t0, 1), "t_find_s": round(time.time() - t1, 1),
            "res_m": res, "conf": conf, "grow_m": grow_m, "mask": mask, "grid": grid}


IN_SSL_HAREM = 0.5                 # a spot with more than this share of its area inside the sea lion harems is in them


def filter_spots(h, ssl_harem_rings=(), animals_xy=(), min_animals=2, in_ssl=IN_SSL_HAREM):
    """The user's rules on the spots of find_harem_spots (h, changed in place and returned):
    - no fur seal harem inside a sea lion harem, though the two may overlap: a spot with more than in_ssl (share,
      0 = off) of its area inside ssl_harem_rings ((N, 2) CRS outlines of the sea lion harems) is dropped, one that
      only overlaps them is kept whole;
    - a fur seal harem is not one animal: a spot with fewer than min_animals of animals_xy ((N, 2) CRS: the fur
      seal adults, as fur seal harems may have no pups) inside it is dropped.
    Adds "spots_in_ssl_harems", "spots_few_animals" (spots dropped), "in_ssl" and "min_animals"."""
    import cv2
    mask, grid = h.get("mask"), h.get("grid")
    if mask is None or grid is None:
        return h
    left, top, rx, ry = grid
    res = h["res_m"]
    mask = mask.copy()
    h["spots_in_ssl_harems"] = 0
    h["in_ssl"] = float(in_ssl)
    rings = [np.asarray(r, np.float64) for r in ssl_harem_rings or () if len(r) >= 3]
    if rings and in_ssl > 0:
        ssl = np.zeros_like(mask)
        cv2.fillPoly(ssl, [np.round(np.column_stack([(r[:, 0] - left) / rx - 0.5, (top - r[:, 1]) / ry - 0.5])
                                    ).astype(np.int32) for r in rings], 1)
        n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        area = np.bincount(lab.ravel(), minlength=n)
        inside = np.bincount(lab.ravel(), weights=(ssl > 0).ravel().astype(np.float64), minlength=n)
        drop = inside > in_ssl * np.maximum(area, 1)
        drop[0] = False
        h["spots_in_ssl_harems"] = int(drop.sum())
        mask[drop[lab]] = 0
    h["spots_few_animals"] = 0
    h["min_animals"] = int(min_animals)
    if min_animals > 0:
        n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        xy = np.asarray(animals_xy, np.float64).reshape(-1, 2)
        c = np.floor((xy[:, 0] - left) / rx).astype(np.int64), np.floor((top - xy[:, 1]) / ry).astype(np.int64)
        ok = (c[0] >= 0) & (c[0] < mask.shape[1]) & (c[1] >= 0) & (c[1] < mask.shape[0])
        per = np.bincount(lab[c[1][ok], c[0][ok]], minlength=n)
        few = per < min_animals
        few[0] = False
        h["spots_few_animals"] = int(few.sum())
        mask[few[lab]] = 0
    h["mask"] = mask
    h["rings"] = mask_rings(mask, left, top, rx, ry)
    h["spots"] = len(h["rings"])
    h["area_m2"] = round(float(mask.sum()) * res * res, 1)
    return h
