# -*- coding: utf-8 -*-
"""
Mask mAP50 of the fur seal adult model for each size group used by the rookery split
(bull / female inside the rookery, bachelor / juvenile outside).

The labels have one class. Every labelled polygon gets a group by the same rule as the plugin: large if its area
is >= factor x the median area, else small. Every predicted mask gets its group the same way (by its own area and
the median of the predicted masks). A prediction is a true positive only if its mask overlaps a still free label
of the SAME group with IoU >= 0.5 - as a model with these classes would be scored. AP: 101 points, as Ultralytics.

  python tools/eval_groups.py <YOLO-seg dataset folder> [--split val] [--model nfs_adult] [--models models]
                              [--device auto] [--limit N] [--write]

--write stores the table (groups x factors) in models/<model>.json; the plugin dialog then shows mask mAP50 of
each group for the chosen factors. Run it again after the model is retrained.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FACTORS = [round(1.0 + 0.1 * i, 1) for i in range(41)]          # 1.0 .. 5.0
IOU = 0.5


def read_labels(path, w, h):
    """YOLO-seg polygons -> list of (polygon Nx2 in tile px, area px2)."""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            v = line.split()
            if len(v) < 7:
                continue
            xy = np.array(v[1:1 + (len(v) - 1) // 2 * 2], np.float64).reshape(-1, 2) * [w, h]
            area = 0.5 * abs(np.dot(xy[:, 0], np.roll(xy[:, 1], 1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], 1)))
            if area > 0:
                out.append((xy, area))
    return out


def pred_masks(m, boxes, k=4):
    """Instance masks (bool crops at k x proto resolution = input px for k=4) inside each box:
    [(x0, y0, mask)] in input px."""
    import cv2
    coef, protos = m.last_coef, m.last_protos
    nm, hp, wp = protos.shape
    s = wp / float(m.size)
    out = []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        px1, py1 = max(0, int(np.floor(x1 * s))), max(0, int(np.floor(y1 * s)))
        px2, py2 = min(wp, int(np.ceil(x2 * s))), min(hp, int(np.ceil(y2 * s)))
        if px2 - px1 < 1 or py2 - py1 < 1:
            out.append((0, 0, np.zeros((1, 1), bool)))
            continue
        crop = (coef[i] @ protos[:, py1:py2, px1:px2].reshape(nm, -1)).reshape(py2 - py1, px2 - px1)
        up = cv2.resize(crop.astype(np.float32), ((px2 - px1) * k, (py2 - py1) * k),
                        interpolation=cv2.INTER_LINEAR) > 0
        X0, Y0 = px1 * k, py1 * k                       # input px (k = 1 / s)
        # keep only the part inside the box, as the mask of an instance
        bx1, by1 = int(round(x1)) - X0, int(round(y1)) - Y0
        bx2, by2 = int(round(x2)) - X0, int(round(y2)) - Y0
        keep = np.zeros_like(up)
        keep[max(0, by1):max(0, by2), max(0, bx1):max(0, bx2)] = True
        out.append((X0, Y0, up & keep))
    return out


def gt_masks(polys, scale):
    """Label polygons -> [(x0, y0, mask)] in input px."""
    import cv2
    out = []
    for xy, _ in polys:
        p = xy * scale
        x0, y0 = int(np.floor(p[:, 0].min())), int(np.floor(p[:, 1].min()))
        x1, y1 = int(np.ceil(p[:, 0].max())) + 1, int(np.ceil(p[:, 1].max())) + 1
        mk = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mk, [np.round(p - [x0, y0]).astype(np.int32)], 1)
        out.append((x0, y0, mk.astype(bool)))
    return out


def mask_iou(a, b):
    ax, ay, am = a
    bx, by, bm = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + am.shape[1], bx + bm.shape[1]), min(ay + am.shape[0], by + bm.shape[0])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = np.count_nonzero(am[y0 - ay:y1 - ay, x0 - ax:x1 - ax] & bm[y0 - by:y1 - by, x0 - bx:x1 - bx])
    u = np.count_nonzero(am) + np.count_nonzero(bm) - inter
    return inter / u if u else 0.0


def ap101(conf, tp, n_gt):
    if n_gt == 0:
        return None
    o = np.argsort(-conf)
    tpc = np.cumsum(tp[o])
    fpc = np.cumsum(~tp[o])
    rec = tpc / n_gt
    prec = tpc / np.maximum(1, tpc + fpc)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[1.0], prec, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    y = np.interp(x, mrec, mpre)
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--split", default="val")
    ap.add_argument("--model", default="nfs_adult")
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    import cv2
    import auc_core as auc
    path = os.path.join(a.models, auc.MODEL_FILE[a.model])
    m = auc.AucModel(a.model, path, a.device)
    meta = m.meta
    tile_px, imgsz = int(meta.get("train_tile_px", 1024)), int(meta.get("train_imgsz", 640))
    gsd = m.tile_gsd
    print(m.describe())
    imgs = sorted(glob.glob(os.path.join(a.dataset, "images", a.split, "*.*")))
    imgs = [f for f in imgs if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff"))]
    if a.limit:
        imgs = imgs[::max(1, len(imgs) // a.limit)][:a.limit]
    print("%d images in %s/%s" % (len(imgs), a.dataset, a.split))

    # per prediction: conf, area m2, iou with each candidate label (index into G); per label: area m2
    P_conf, P_area, P_cand = [], [], []
    G_area = []
    odd = 0
    t0 = time.time()
    for n, f in enumerate(imgs):
        img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        if max(w, h) != tile_px:
            odd += 1
        scale = imgsz / float(tile_px)            # tile px (at the tile GSD) -> input px, as the plugin does
        nw, nh = min(m.size, int(round(w * scale))), min(m.size, int(round(h * scale)))
        canvas = np.full((m.size, m.size, 3), 114, np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        boxes, scores = m.detect(canvas, a.conf)
        px_m2 = (tile_px / float(imgsz) * gsd) ** 2             # one input px, m2
        pm = pred_masks(m, boxes)
        lab = os.path.join(a.dataset, "labels", a.split, os.path.splitext(os.path.basename(f))[0] + ".txt")
        polys = read_labels(lab, w, h)
        gm = gt_masks(polys, scale)
        g0 = len(G_area)
        G_area.extend(ar * gsd ** 2 for _, ar in polys)
        gb = np.array([[x, y, x + mk.shape[1], y + mk.shape[0]] for x, y, mk in gm], np.float64).reshape(-1, 4)
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes[i]
            cand = {}
            if len(gb):
                ov = np.nonzero((gb[:, 0] < x2) & (gb[:, 2] > x1) & (gb[:, 1] < y2) & (gb[:, 3] > y1))[0]
                for j in ov:
                    iou = mask_iou(pm[i], gm[j])
                    if iou >= IOU:
                        cand[g0 + int(j)] = iou
            P_conf.append(float(scores[i]))
            P_area.append(np.count_nonzero(pm[i][2]) * px_m2)
            P_cand.append(cand)
        if (n + 1) % 200 == 0:
            print("  %d / %d images, %.0f s" % (n + 1, len(imgs), time.time() - t0))
    P_conf, P_area, G_area = np.array(P_conf), np.array(P_area), np.array(G_area)
    print("labels %d, predictions %d (conf >= %g), %.0f s%s" % (
        len(G_area), len(P_conf), a.conf, time.time() - t0,
        ", %d images not %d px" % (odd, tile_px) if odd else ""))

    # medians as in the plugin: of the animals found (conf >= the plugin threshold) and of the labels
    conf_plugin = float(auc.DEFAULTS.get("conf_" + a.model, 0.35))
    Mp = float(np.median(P_area[P_conf >= conf_plugin]))
    Mg = float(np.median(G_area))
    print("median area: labels %.3f m2, predicted masks %.3f m2 (x%.2f)" % (Mg, Mp, Mp / Mg))

    order = np.argsort(-P_conf)

    def score(factor):
        gl = G_area >= factor * Mg                 # label group: True = large
        pl = P_area >= factor * Mp
        used = np.zeros(len(G_area), bool)
        tp = np.zeros(len(P_conf), bool)
        for i in order:
            best, bi = None, 0.0
            for j, iou in P_cand[i].items():
                if not used[j] and gl[j] == pl[i] and iou > bi:
                    best, bi = j, iou
            if best is not None:
                used[best] = True
                tp[i] = True
        res = {}
        for name, want in (("small", False), ("large", True)):
            sel = pl == want
            res[name] = ap101(P_conf[sel], tp[sel], int(np.count_nonzero(gl == want)))
            res["n_" + name] = int(np.count_nonzero(gl == want))
        tp_all = np.zeros(len(P_conf), bool)                  # one class, groups ignored
        used[:] = False
        for i in order:
            best, bi = None, 0.0
            for j, iou in P_cand[i].items():
                if not used[j] and iou > bi:
                    best, bi = j, iou
            if best is not None:
                used[best] = True
                tp_all[i] = True
        res["all"] = ap101(P_conf, tp_all, len(G_area))
        return res

    table = {"factors": [], "small": [], "large": [], "n_small": [], "n_large": []}
    print("\nfactor  labels small/large   mask mAP50 small  large")
    all_ap = None
    for k in FACTORS:
        r = score(k)
        all_ap = r["all"]
        table["factors"].append(k)
        for key in ("small", "large", "n_small", "n_large"):
            v = r[key]
            table[key].append(round(v, 4) if isinstance(v, float) else v)
        if abs(k * 10 % 5) < 1e-6:
            print("  %.1f   %7d / %-6d       %.3f            %s" % (
                k, r["n_small"], r["n_large"], r["small"], "%.3f" % r["large"] if r["large"] is not None else "-"))
    print("one class (no groups): mask mAP50 %.3f" % all_ap)
    out = {"dataset": os.path.basename(os.path.normpath(os.path.abspath(a.dataset))), "split": a.split, "images": len(imgs), "labels": int(len(G_area)),
           "median_label_m2": round(Mg, 4), "median_mask_m2": round(Mp, 4), "mask_mAP50_one_class": round(all_ap, 4),
           "rule": "group by area >= factor x median; TP if mask IoU >= 0.5 with a label of the same group",
           "date": time.strftime("%Y-%m-%d")}
    out.update(table)
    if a.write:
        jp = os.path.splitext(path)[0] + ".json"
        with open(jp, encoding="utf-8") as f:
            meta_file = json.load(f)
        meta_file["size_groups_mask_mAP50"] = out
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(meta_file, f, indent=1, ensure_ascii=False)
        print("written to", jp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
