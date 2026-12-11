# -*- coding: utf-8 -*-
"""
Step 3 of the fur seal harem spots: the trained model (nfs_harem_seg.onnx) on whole orthomosaics exported by
tools/nfs_harem_export.py, against the labels and the observer's points.

  python tools/nfs_harem_check.py <model.onnx> <export folder> <out folder> [--surveys SURVEY ...]
                                  [--set <set folder>] [--conf 0.3] [--device auto]

- The 5 cm orthomosaic is resampled to the model scale (10 cm/px) and read in windows of the ONNX size
  (1/8 of the window on each side overlaps the next window); only the central part of a window is kept. The masks of all
  spots above --conf are joined; pieces under 0.25 m2 are dropped (auc_core.harems.spot_mask, as in the plugin).
- Surveys with the automated count: the label spots are built as in tools/nfs_harem_build.py (the settings of
  --set/dataset.json); scores: IoU, the share of the predicted area inside the labels (precision) and of the
  label area found (recall), label spots found (>= 30 % of the spot covered) and predicted spots that are false
  (< 30 % in labels); the same against the Rookery polygons.
- The observer's points (points.json): the share of each category inside the predicted spots and within 1 m.
- Writes <out>/<survey>_spots.json (outlines in the orthomosaic CRS), <out>/<survey>.jpg (the orthomosaic at
  0.4 m/px: predicted spots magenta, Rookery polygons cyan), report.json and report.txt.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
GREY, MIN_M2, VIEW_M = 114, 0.25, 0.4
CATS = ("TF", "F", "TN", "AN", "Bch", "P", "DP")


def predict(model, rgb, data, conf):
    """Spot mask (H x W uint8) of an RGB image at the model scale: the plugin's own code (auc_core.harems)."""
    from auc_core.harems import spot_mask
    return spot_mask(model, rgb, data, conf, MIN_M2)


def comp_scores(pred, lab_mask):
    """Spots found / false at the 30 % rule."""
    def share(a, b):
        n, lab, st, _ = cv2.connectedComponentsWithStats(a, connectivity=8)
        if n <= 1:
            return 0, 0
        hit = np.bincount(lab[b > 0], minlength=n)
        r = hit[1:] / np.maximum(st[1:, cv2.CC_STAT_AREA], 1)
        return int((r >= 0.3).sum()), n - 1
    f, nl = share(lab_mask, pred)
    t, npd = share(pred, lab_mask)
    return {"label_spots": nl, "label_spots_found": f, "pred_spots": npd, "pred_spots_false": npd - t}


def pix_scores(pred, ref):
    a, b = pred > 0, ref > 0
    i, u = int((a & b).sum()), int((a | b).sum())
    return {"iou": round(i / max(u, 1), 3), "precision": round(i / max(a.sum(), 1), 3),
            "recall": round(i / max(b.sum(), 1), 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--surveys", nargs="*", default=[])
    ap.add_argument("--set", default="")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    from auc_core.pipeline import AucModel
    from nfs_harem_build import spot_mask
    model = AucModel("nfs_harem", a.model, a.device, tile_gsd_m=0.1)
    res = model.res
    ds = json.load(open(os.path.join(a.set, "dataset.json"), encoding="utf-8")) if a.set else {}
    lab_cfg = (ds.get("close_m", 1.0), ds.get("min_animals", 2), ds.get("grow_area_pct", 100.0))
    split = {t: v.get("split") for t, v in ds.get("surveys", {}).items()}
    os.makedirs(a.dst, exist_ok=True)
    tags = a.surveys or sorted(os.path.basename(os.path.dirname(p))
                               for p in glob.glob(os.path.join(a.src, "*", "ortho_5cm.json")))
    rep = {"model": a.model, "conf": a.conf, "res_m": res, "device": model.device, "label_settings": lab_cfg,
           "surveys": {}}
    lines = ["model %s, %.2f m/px, window %d px, conf %.2f, %s" % (os.path.basename(a.model), res, model.size,
                                                                    a.conf, model.device)]
    print(lines[0], flush=True)
    for t in tags:
        d = os.path.join(a.src, t)
        t0 = time.time()
        oj = json.load(open(os.path.join(d, "ortho_5cm.json")))
        sh = json.load(open(os.path.join(d, "shapes.json"), encoding="utf-8"))
        img = cv2.imdecode(np.fromfile(os.path.join(d, "ortho_5cm.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        f = oj["gsd_m"] / res
        W, H = int(round(img.shape[1] * f)), int(round(img.shape[0] * f))
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        data = img[:, :, 3] > 127
        rgb = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2RGB)
        rgb[~data] = GREY
        pred, nwin = predict(model, rgb, data, a.conf)
        ux, uy = sh["units_per_m"]
        to_px = lambda r: np.round(np.column_stack([(np.asarray(r, float).reshape(-1, 2)[:, 0] - oj["left"]) / ux / res,
                                                    (oj["top"] - np.asarray(r, float).reshape(-1, 2)[:, 1]) / uy / res])
                                   ).astype(np.int32)
        R = [to_px(r).reshape(-1, 1, 2) for r in sh.get("rookery", []) if len(r) >= 3]
        rook = np.zeros((H, W), np.uint8)
        cv2.fillPoly(rook, R, 1)
        r = {"split": split.get(t, "not in the set"), "windows": nwin, "pred_m2": round(pred.sum() * res * res),
             "rookery_m2": round(rook.sum() * res * res)}
        if R:
            r["vs_rookery"] = dict(pix_scores(pred, rook), **comp_scores(pred, rook))
        if os.path.exists(os.path.join(d, "animals.csv")) and R:
            lm = spot_mask(d, oj, sh, W, H, res, *lab_cfg)[0]
            lm[~data] = 0
            r["label_m2"] = round(lm.sum() * res * res)
            r["vs_labels"] = dict(pix_scores(pred, lm), **comp_scores(pred, lm))
        pj = os.path.join(d, "points.json")
        if os.path.exists(pj):
            pts = json.load(open(pj, encoding="utf-8"))["points"]
            dist = cv2.distanceTransform((pred == 0).astype(np.uint8), cv2.DIST_L2, 5) * res
            r["points"] = {}
            for c in CATS:
                q = [p for p in pts if p[2] == c and p[3] in (None, "nfs", "NFS")]
                if not q:
                    continue
                P = to_px([(p[0], p[1]) for p in q])
                ok = (P[:, 0] >= 0) & (P[:, 0] < W) & (P[:, 1] >= 0) & (P[:, 1] < H)
                dd = dist[P[ok, 1], P[ok, 0]]
                r["points"][c] = {"n": int(ok.sum()), "inside": round(float(np.mean(dd == 0)), 3) if ok.any() else None,
                                  "within_1m": round(float(np.mean(dd <= 1.0)), 3) if ok.any() else None}
        cs = cv2.findContours(pred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        rings = []
        for c in cs:
            q = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(np.float64)
            if len(q) >= 3:
                rings.append([[oj["left"] + (x + 0.5) * res * ux, oj["top"] - (y + 0.5) * res * uy] for x, y in q])
        json.dump({"crs_wkt": sh.get("crs_wkt"), "spots": rings}, open(os.path.join(a.dst, t + "_spots.json"), "w"))
        r["spots"] = len(rings)
        # picture
        k = res / VIEW_M
        v = cv2.resize(img[:, :, :3], (int(W * k), int(H * k)), interpolation=cv2.INTER_AREA)
        v[cv2.resize(data.astype(np.uint8), (v.shape[1], v.shape[0]), interpolation=cv2.INTER_NEAREST) == 0] = (60, 60, 60)
        pm = cv2.resize(pred, (v.shape[1], v.shape[0]), interpolation=cv2.INTER_NEAREST)
        ov = v.copy()
        ov[pm > 0] = (230, 40, 230)
        v = cv2.addWeighted(v, 0.55, ov, 0.45, 0)
        cv2.drawContours(v, [np.round(c * k).astype(np.int32) for c in cs], -1, (230, 40, 230), 1, cv2.LINE_AA)
        cv2.drawContours(v, [np.round(c * k).astype(np.int32) for c in R], -1, (255, 230, 0), 1, cv2.LINE_AA)
        ys, xs = np.nonzero(cv2.resize(data.astype(np.uint8), (v.shape[1], v.shape[0])) > 0)
        if len(xs):
            v = v[max(0, ys.min() - 5):ys.max() + 5, max(0, xs.min() - 5):xs.max() + 5]
        cv2.putText(v, "%s %s" % (t[:8], r["split"]), (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(os.path.join(a.dst, t + ".jpg"))
        rep["surveys"][t] = r
        s = "%s %-14s spots %4d, %6.0f m2" % (t, r["split"], len(rings), r["pred_m2"])
        if "vs_labels" in r:
            L = r["vs_labels"]
            s += "; vs labels (%.0f m2): IoU %.2f, precision %.2f, recall %.2f, spots found %d/%d, false %d/%d" % (
                r["label_m2"], L["iou"], L["precision"], L["recall"], L["label_spots_found"], L["label_spots"],
                L["pred_spots_false"], L["pred_spots"])
        if "vs_rookery" in r:
            s += "; vs Rookery: IoU %.2f, in Rookery %.2f, Rookery covered %.2f" % (
                r["vs_rookery"]["iou"], r["vs_rookery"]["precision"], r["vs_rookery"]["recall"])
        if r.get("points"):
            s += "; observer inside: " + ", ".join("%s %.2f (1 m %.2f, n %d)" % (c, p["inside"], p["within_1m"], p["n"])
                                                   for c, p in r["points"].items() if p["n"])
        s += " [%.0f s]" % (time.time() - t0)
        print(s, flush=True)
        lines.append(s)
    json.dump(rep, open(os.path.join(a.dst, "report.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(a.dst, "report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
