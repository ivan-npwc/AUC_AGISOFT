#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AUC counting on plain images, without Metashape: sea lions and fur seals, adults and pups.
For checking the models, the GPU and the parameters.

The pixel size of the image must be known:
  --tile            image is an AUC training tile (1024 px at --tile-gsd-mm)
  --res-mm 8        image is 8 mm/px

Examples:
  python tools/predict.py tile.jpg --tile --classes nfs_adult
  python tools/predict.py ortho_crop.tif --res-mm 10 --device cuda --out results
  python tools/predict.py C:\\tiles\\*.jpg --tile --classes ssl_pup --labels   # compare with YOLO .txt

Output (in --out, default next to the image): <name>_auc.jpg (a dot per animal: red sea lion, orange its pup,
blue fur seal, cyan its pup), <name>_auc.csv; with --labels a table predicted / annotated.
"""
import argparse
import csv
import glob
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
for _s in (sys.stdout, sys.stderr):      # output redirected to a file: no crash on a path with non-Latin letters
    try:
        _s.reconfigure(errors="replace")
    except Exception:
        pass


def imread(path):
    import cv2
    import numpy as np
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit("Cannot read %s" % path)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(img[:, :, 2::-1])


def label_count(img_path):
    p = os.path.splitext(img_path)[0] + ".txt"
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8", errors="replace") as f:
        return sum(1 for line in f if line.strip())


def main():
    import auc_core as auc
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="image files or wildcards")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--res-mm", type=float, help="image pixel size, mm")
    g.add_argument("--tile", action="store_true", help="image is an AUC training tile (at --tile-gsd-mm)")
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--classes", default=auc.DEFAULTS["classes"],
                    help="comma separated: " + ", ".join(auc.SPECIES_KEYS))
    ap.add_argument("--tile-gsd-mm", type=float, default=auc.DEFAULTS["tile_gsd_mm"])
    ap.add_argument("--conf", type=float, default=0.35, help="confidence threshold (all classes)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "dml", "cpu"])
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--cross-iou", type=float, default=auc.DEFAULTS["cross_iou"],
                    help="one animal found by two models: keep the more confident class above this box IoU (0 = off)")
    ap.add_argument("--labels", action="store_true", help="compare with YOLO labels (<image>.txt)")
    ap.add_argument("--no-picture", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import cv2
    import numpy as np
    from auc_core.readers import ImageReader

    files = []
    for a in args.images:
        files += sorted(glob.glob(a)) if any(c in a for c in "*?[") else [a]
    params = {"classes": args.classes, "tile_gsd_mm": args.tile_gsd_mm, "device": args.device,
              "gpu_id": args.gpu_id, "threads": args.threads, "cross_iou": args.cross_iou}
    params.update({"conf_" + k: args.conf for k in auc.SPECIES_KEYS})
    t = time.time()
    pipe = auc.AucPipeline(args.models, params)
    print("onnxruntime %s, providers %s" % auc.ort_info())
    print(pipe.describe())
    print("Models loaded in %.1f s" % (time.time() - t))
    res_m = args.tile_gsd_mm / 1000.0 if args.tile else args.res_mm / 1000.0
    rows, cmp_rows = [], []
    t_all = time.time()
    for path in files:
        rgb = imread(path)
        reader = ImageReader(rgb, res_m)
        t = time.time()
        res = pipe.run(reader, reader.extent)
        dt = time.time() - t
        cnt = res["counts"]
        line = ", ".join("%s %d" % (k, v) for k, v in cnt.items())
        n_lab = label_count(path) if args.labels else None
        xr = res["stats"].get("cross_class_removed", 0)
        print("%s: %s  (%.2f s%s%s)" % (os.path.basename(path), line, dt,
                                        "; same animal in 2 classes: %d removed" % xr if xr else "",
                                        "" if n_lab is None else "; annotated %d" % n_lab))
        if n_lab is not None:
            cmp_rows.append((os.path.basename(path), sum(cnt.values()), n_lab))
        for n, a in enumerate(res["animals"], 1):
            rows.append([os.path.basename(path), n, a["cls"], round(a["x"] / res_m, 1), round(-a["y"] / res_m, 1),
                         round(a["conf"], 3)])
        if args.no_picture:
            continue
        vis = rgb[:, :, ::-1].copy()
        rad = max(4, int(round(min(rgb.shape[:2]) / 160)))
        for a in res["animals"]:
            r, g_, b = auc.COLOR[a["cls"]]
            c = (int(round(a["x"] / res_m)), int(round(-a["y"] / res_m)))
            cv2.circle(vis, c, rad + 2, (0, 0, 0), -1, cv2.LINE_AA)       # dark rim: visible on any ground
            cv2.circle(vis, c, rad, (b, g_, r), -1, cv2.LINE_AA)
        out_dir = args.out or os.path.dirname(os.path.abspath(path))
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + "_auc")
        cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(base + ".jpg")
    out_dir = args.out or os.path.dirname(os.path.abspath(files[0]))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "auc_detections.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["image", "id", "class", "x_px", "y_px", "conf"])
        wr.writerows(rows)
    print("Total %.1f s for %d images; devices: %s" % (time.time() - t_all, len(files), ", ".join(pipe.devices())))
    if cmp_rows:
        pred = sum(r[1] for r in cmp_rows); lab = sum(r[2] for r in cmp_rows)
        mae = sum(abs(r[1] - r[2]) for r in cmp_rows) / float(len(cmp_rows))
        print("Predicted %d, annotated %d (%.1f%%), mean abs error per image %.1f"
              % (pred, lab, 100.0 * pred / max(1, lab), mae))


if __name__ == "__main__":
    main()
