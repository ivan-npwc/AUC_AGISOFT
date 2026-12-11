# -*- coding: utf-8 -*-
"""
Step 2 of the fur seal harem spot set: YOLO-seg tiles, one class nfs_harem, from tools/nfs_harem_export.py output.

  python tools/nfs_harem_build.py <export folder> <set folder> [--gsd 0.1] [--tile 1024] [--close 1.0]
                                  [--min-animals 2] [--grow 100] [--skip SURVEY ...] [--harems-until 0801]
                                  [--spots-only]

- Fur seal harems last until 1 August: surveys dated from --harems-until (MMDD, from the survey name
  YYYYMMDD_...) on are left out.
- Harem spots are made of the FEMALES AND BULLS INSIDE THE ROOKERY POLYGONS, not of the polygons themselves:
  the adults of the automated count that the plugin calls nfs_female or nfs_bull and whose centre lies in a
  Rookery polygon. Their body outlines (a 0.4 m disc where there is none) are drawn at --gsd, joined by a closing
  of --close m (animals closer than 2 x close m make one spot), holes filled. A spot needs at least
  --min-animals animals, one of them a female. Then every spot is grown outwards until its area is --grow %
  larger (100: twice the area); grown spots that meet are joined.
- The 5 cm orthomosaic is resampled to --gsd m/px and cut into --tile px tiles. A tile is kept when at least 20 %
  of it has orthomosaic data. No-data pixels are grey 114, as in the plugin. One outline per spot in a tile;
  pieces under 0.25 m2 (cut by the tile edge) are dropped.
- Validation: every third survey by date (2nd, 5th, ...). Training tiles overlap by half, on a grid shifted per
  survey; validation tiles do not overlap.
- Writes images/{train,val}/*.jpg, labels/{train,val}/*.txt, data.yaml, dataset.json (counts per survey) and
  preview/ (a few tiles: spots magenta, Rookery polygons cyan). --spots-only writes only dataset.json and the
  previews, to compare settings.
"""
import argparse
import csv
import glob
import hashlib
import json
import os

import numpy as np
import cv2

MIN_DATA, MIN_SPOT_M2, GREY, DISC_M = 0.2, 0.25, 114, 0.4


def fill_holes(m):
    cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    out = np.zeros_like(m)
    cv2.drawContours(out, cs, -1, 1, -1)
    return out


def grow_spots(m, grow_pct):
    """Every spot (connected component) of m grown outwards until its area is (1 + grow_pct / 100) times larger:
    the pixels closest to the spot are added. Grown spots that meet are joined; holes filled."""
    if grow_pct <= 0:
        return m.copy()
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = m.copy()
    H, W = m.shape
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        pad = int(np.ceil(max(w, h) * (np.sqrt(1 + grow_pct / 100.0) - 1) * 0.75)) + 3
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        comp = (lab[y0:y1, x0:x1] == i)
        dist = cv2.distanceTransform((~comp).astype(np.uint8), cv2.DIST_L2, 5)
        extra = int(round(a * grow_pct / 100.0))
        dv = np.sort(dist[~comp])
        if not len(dv):
            continue
        d = dv[min(extra, len(dv)) - 1] if extra > 0 else 0
        out[y0:y1, x0:x1] |= (dist <= d).astype(np.uint8)
    return fill_holes(out)


def spot_mask(d, oj, sh, W, H, gsd, close_m, min_animals, grow_pct):
    """Harem spots of one survey at gsd m/px: (mask uint8 H x W, Rookery mask, stats). The animals: the females
    (nfs_female) and bulls (nfs_bull) of the automated count whose centre is inside a Rookery polygon."""
    ux, uy = sh["units_per_m"]
    px = lambda r: np.round(np.column_stack([(np.asarray(r, float).reshape(-1, 2)[:, 0] - oj["left"]) / ux / gsd,
                                             (oj["top"] - np.asarray(r, float).reshape(-1, 2)[:, 1]) / uy / gsd])
                            ).astype(np.int32)
    rook = np.zeros((H, W), np.uint8)
    cv2.fillPoly(rook, [px(r).reshape(-1, 1, 2) for r in sh.get("rookery", []) if len(r) >= 3], 1)
    an = list(csv.DictReader(open(os.path.join(d, "animals.csv"), encoding="utf-8-sig"), delimiter=";"))
    outl = {r[0]: r[2] for r in json.load(open(os.path.join(d, "outlines.json"), encoding="utf-8"))["animals"]}
    sel = [a for a in an if a["class"] in ("nfs_female", "nfs_bull")]
    c = px([(float(a["x"]), float(a["y"])) for a in sel]) if sel else np.zeros((0, 2), np.int32)
    ok = (c[:, 0] >= 0) & (c[:, 0] < W) & (c[:, 1] >= 0) & (c[:, 1] < H)
    ok[ok] = rook[c[ok, 1], c[ok, 0]] > 0
    sel, c = [a for a, k in zip(sel, ok) if k], c[ok]
    isf = np.array([a["class"] == "nfs_female" for a in sel], bool)
    body = np.zeros((H, W), np.uint8)
    cv2.fillPoly(body, [px(outl[a["id"]]).reshape(-1, 1, 2) for a in sel if len(outl.get(a["id"]) or []) >= 3], 1)
    for a, (x, y) in zip(sel, c):
        if len(outl.get(a["id"]) or []) < 3:
            cv2.circle(body, (int(x), int(y)), max(1, int(round(DISC_M / gsd))), 1, -1)
    k = 2 * max(1, int(round(close_m / gsd))) + 1
    m = fill_holes(cv2.morphologyEx(body, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))))
    n, lab = cv2.connectedComponents(m, connectivity=8)
    na = np.bincount(lab[c[:, 1], c[:, 0]], minlength=n) if len(c) else np.zeros(n, int)
    nf = np.bincount(lab[c[isf, 1], c[isf, 0]], minlength=n) if isf.any() else np.zeros(n, int)
    keep = (na >= min_animals) & (nf >= 1)          # a harem: at least one female
    keep[0] = False
    m0 = keep[lab].astype(np.uint8)
    m = grow_spots(m0, grow_pct)
    inter, uni = int(np.sum((m > 0) & (rook > 0))), int(np.sum((m > 0) | (rook > 0)))
    st = {"females": int(isf.sum()), "bulls": int((~isf).sum()),
          "females_all": sum(1 for a in an if a["class"] == "nfs_female"),
          "spots": int(keep.sum()), "animals_in_kept_spots": int(na[keep].sum()),
          "spot_m2_before_growing": round(m0.sum() * gsd * gsd), "spot_m2": round(m.sum() * gsd * gsd),
          "rookery_m2": round(rook.sum() * gsd * gsd), "iou_rookery": round(inter / max(uni, 1), 3),
          "spots_in_rookery": round(inter / max(m.sum(), 1), 3), "rookery_covered": round(inter / max(rook.sum(), 1), 3)}
    return m, rook, st


def build(src, dst, gsd, T, close_m, min_animals, grow_pct, skip, until="0801", spots_only=False):
    tags = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(src, "*", "ortho_5cm.json"))
                  if os.path.exists(os.path.join(os.path.dirname(p), "animals.csv")))
    late = [t for t in tags if t[4:8] >= until]
    skip = dict({t: "given with --skip" for t in skip}, **{t: "after the harem period (from %s)" % until for t in late})
    use = [t for t in tags if t not in skip]
    val = {t for i, t in enumerate(use) if i % 3 == 1}
    for sub in ("images/train", "images/val", "labels/train", "labels/val", "preview"):
        if not spots_only or sub == "preview":
            os.makedirs(os.path.join(dst, sub), exist_ok=True)
    info = {"class": "nfs_harem", "gsd_m": gsd, "tile_px": T, "tile_m": T * gsd, "min_data": MIN_DATA,
            "min_spot_m2": MIN_SPOT_M2, "nodata_grey": GREY, "close_m": close_m, "min_animals": min_animals,
            "grow_area_pct": grow_pct,
            "harems_until": until, "skipped": skip, "surveys": {},
            "source": "harem spots from the females and bulls of the automated count (plugin nfs_female, "
                      "nfs_bull) inside the Rookery polygons, exported by tools/nfs_harem_export.py"}
    tot = {"train": [0, 0, 0], "val": [0, 0, 0]}
    for t in use:
        split = "val" if t in val else "train"
        d = os.path.join(src, t)
        oj = json.load(open(os.path.join(d, "ortho_5cm.json")))
        sh = json.load(open(os.path.join(d, "shapes.json"), encoding="utf-8"))
        img = cv2.imdecode(np.fromfile(os.path.join(d, "ortho_5cm.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        f = oj["gsd_m"] / gsd
        W, H = int(round(img.shape[1] * f)), int(round(img.shape[0] * f))
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        data = img[:, :, 3] > 127
        rgb = img[:, :, :3].copy()
        rgb[~data] = GREY
        del img
        mask, rook, st = spot_mask(d, oj, sh, W, H, gsd, close_m, min_animals, grow_pct)
        mask[~data] = 0
        step = T // 2 if split == "train" else T
        off = int(hashlib.md5(t.encode()).hexdigest(), 16) % step if split == "train" else 0
        n, npv = [0, 0, 0], 0
        for y0 in range(-off, H - T // 4, step):
            for x0 in range(-off, W - T // 4, step):
                ya, yb, xa, xb = max(0, y0), min(H, y0 + T), max(0, x0), min(W, x0 + T)
                if data[ya:yb, xa:xb].sum() < MIN_DATA * T * T:
                    continue
                tile = np.full((T, T, 3), GREY, np.uint8)
                tile[ya - y0:yb - y0, xa - x0:xb - x0] = rgb[ya:yb, xa:xb]
                mk = np.zeros((T, T), np.uint8)
                mk[ya - y0:yb - y0, xa - x0:xb - x0] = mask[ya:yb, xa:xb]
                lines = []
                for c in cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
                    if cv2.contourArea(c) * gsd * gsd < MIN_SPOT_M2:
                        continue
                    q = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)
                    if len(q) >= 3:
                        lines.append("0 " + " ".join("%.5f %.5f" % (min(max(x / T, 0), 1), min(max(y / T, 0), 1))
                                                     for x, y in q))
                name = "%s_%05d_%05d" % (t, y0 + off, x0 + off)
                if not spots_only:
                    cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(
                        os.path.join(dst, "images", split, name + ".jpg"))
                    with open(os.path.join(dst, "labels", split, name + ".txt"), "w") as fo:
                        fo.write("\n".join(lines) + ("\n" if lines else ""))
                n[0] += 1
                n[1] += bool(lines)
                n[2] += len(lines)
                if lines and npv < 2 and n[1] % 7 == 3:
                    pv = tile.copy()
                    rk = np.zeros((T, T), np.uint8)
                    rk[ya - y0:yb - y0, xa - x0:xb - x0] = rook[ya:yb, xa:xb]
                    cv2.drawContours(pv, cv2.findContours(rk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2], -1,
                                     (255, 230, 0), 1, cv2.LINE_AA)
                    for ln in lines:
                        v = np.round(np.array(ln.split()[1:], float).reshape(-1, 2) * T).astype(np.int32)
                        cv2.polylines(pv, [v.reshape(-1, 1, 2)], True, (230, 40, 230), 2, cv2.LINE_AA)
                    cv2.imencode(".jpg", pv, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(
                        os.path.join(dst, "preview", name + ".jpg"))
                    npv += 1
        st.update({"split": split, "tiles": n[0], "tiles_with_spots": n[1], "spot_outlines": n[2],
                   "ortho_res_mm": round(oj["ortho_res_mm"], 2)})
        info["surveys"][t] = st
        for k in range(3):
            tot[split][k] += n[k]
        print("%s %-5s tiles %3d (with spots %3d), outlines %4d; in Rookery females %5d of %5d, bulls %4d; "
              "spots %4d (%5d animals), %5.0f m2 (before growing %5.0f) vs Rookery %5.0f m2, IoU %.2f, spots in "
              "Rookery %.2f, Rookery covered %.2f" % (
                  t, split, n[0], n[1], n[2], st["females"], st["females_all"], st["bulls"], st["spots"],
                  st["animals_in_kept_spots"], st["spot_m2"], st["spot_m2_before_growing"], st["rookery_m2"],
                  st["iou_rookery"], st["spots_in_rookery"], st["rookery_covered"]), flush=True)
    info["totals"] = {k: {"tiles": v[0], "tiles_with_spots": v[1], "spot_outlines": v[2]} for k, v in tot.items()}
    json.dump(info, open(os.path.join(dst, "dataset.json"), "w", encoding="utf-8"), indent=1)
    if not spots_only:
        with open(os.path.join(dst, "data.yaml"), "w") as fo:
            fo.write("# fur seal harem spots, %g m/px, %d px tiles (%g m)\npath: .\ntrain: images/train\n"
                     "val: images/val\nnames:\n  0: nfs_harem\n" % (gsd, T, T * gsd))
    print("totals", info["totals"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--gsd", type=float, default=0.1)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--close", type=float, default=1.0)
    ap.add_argument("--min-animals", type=int, default=2)
    ap.add_argument("--grow", type=float, default=100.0)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--harems-until", default="0801")
    ap.add_argument("--spots-only", action="store_true")
    a = ap.parse_args()
    build(a.src, a.dst, a.gsd, a.tile, a.close, a.min_animals, a.grow, a.skip, a.harems_until, a.spots_only)
