# -*- coding: utf-8 -*-
"""
Step 1 of the fur seal harem spot set: export from the automated-count projects. Run inside Metashape:

  metashape.exe -r tools\\nfs_harem_export.py <projects folder> <export folder> [survey ...]

<projects folder>\\<survey>\\<survey>.psx (or the first .psx in the survey folder) are opened READ-ONLY (never
saved). Without a survey list every project with a "Rookery" shape group is taken; the surveys listed are exported
even without one (then no count). For each survey <export folder>\\<survey>\\ gets:
  ortho_5cm.png   the orthomosaic at 5 cm/px, BGRA (alpha 0 = no data);
  ortho_5cm.json  its left / top corner and pixel size in the orthomosaic CRS;
  shapes.json     the Rookery, Predict and Exclude polygons in the orthomosaic CRS, and the number of shapes in
                  every group;
  points.json     the observer's count points (TF, F, AN, Bch, TN, P, DP, ...: auc_metashape.common.
                  manual_count_shapes) as [x, y, category, species];
  hexagons.json   the model hexagons of the manual count as [name, ring, species, layer];
  animals.csv, outlines.json, ...  the plugin's automated count of the fur seal adults on the whole orthomosaic,
                  split with the Rookery polygons as the rookery (nfs_female = a female inside the rookery), with
                  the body outlines.
A step already done for a survey is skipped. Log: <export folder>\\export_log.txt. Metashape quits at the end.
Step 2: tools/nfs_harem_build.py.
"""
import glob
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
GSD = 0.05
GROUPS = ("Rookery", "Predict", "Exclude")


def export_survey(psx, out, log, need_rookery=True):
    import Metashape
    import numpy as np
    import cv2
    from auc_metashape.common import units_per_m, chosen_polygons, manual_count_shapes
    from auc_metashape.ortho import MetashapeOrthoReader
    t0 = time.time()
    doc = Metashape.Document()
    doc.open(psx, read_only=True, ignore_lock=True)
    chunks = [c for c in doc.chunks if c.orthomosaic is not None]
    if not chunks:
        log("%s: no orthomosaic" % psx)
        return
    ch = chunks[0]
    o = ch.orthomosaic
    crs = o.crs
    upm = units_per_m(o)
    shp = {"crs_wkt": crs.wkt, "units_per_m": list(upm), "groups": {}}
    keys = {}
    for sh in (ch.shapes or []):
        if sh.group is not None:
            lab = (sh.group.label or "").strip()
            keys.setdefault(lab, sh.group.key)
            gt = "%s:%s" % (lab, str(sh.geometry.type).split(".")[-1])
            shp["groups"][gt] = shp["groups"].get(gt, 0) + 1
    if "Rookery" not in keys and need_rookery:
        log("%s: no Rookery group, skipped" % psx)
        return
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(os.path.join(out, "hexagons.json")):
        hexes, pts = manual_count_shapes(ch, crs)
        json.dump({"points": [[float(p[0]), float(p[1]), p[2], p[3]] for p in pts]},
                  open(os.path.join(out, "points.json"), "w", encoding="utf-8"))
        json.dump({"hexagons": [[n, [[float(a), float(b)] for a, b in p], s, l] for n, p, s, l in hexes]},
                  open(os.path.join(out, "hexagons.json"), "w", encoding="utf-8"))
    if "Rookery" in keys and not os.path.exists(os.path.join(out, "animals.csv")):
        from auc_metashape import plugin
        import auc_core as auc
        params = dict(auc.DEFAULTS, classes="nfs_adult")
        ui = dict(plugin.UI_DEFAULTS, models_dir=os.path.join(ROOT, "models"), only_selected=False,
                  rookery="g:%s" % keys["Rookery"])
        pipe = plugin.make_pipeline(params, ui, log=lambda *a: None)
        res = plugin.run_on_chunk(ch, pipe, params, ui, None, log=lambda *a: None, folder=out, doc_path=psx)
        log("%s: count %s, %.0f s" % (os.path.basename(out), res["counts"], time.time() - t0))
    if os.path.exists(os.path.join(out, "ortho_5cm.json")):
        return
    for name in GROUPS:
        k = keys.get(name)
        polys = chosen_polygons(ch, crs, "g:%s" % k)[0] if k is not None else []
        shp[name.lower()] = [[[float(a), float(b)] for a, b in r] for r in polys]
    tmp = tempfile.mkdtemp(prefix="auc_harem_")
    try:
        rd = MetashapeOrthoReader(ch, tmp, upm)
        rx, ry = GSD * upm[0], GSD * upm[1]
        w, h = int(np.ceil((o.right - o.left) / rx)), int(np.ceil((o.top - o.bottom) / ry))
        img = rd(o.left, o.top, w, h, rx, ry)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # imencode + tofile: cv2.imwrite cannot write to a path with non-Latin letters on Windows
    cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA))[1].tofile(os.path.join(out, "ortho_5cm.png"))
    json.dump(shp, open(os.path.join(out, "shapes.json"), "w", encoding="utf-8"))
    json.dump({"left": o.left, "top": o.top, "rx": rx, "ry": ry, "w": w, "h": h, "gsd_m": GSD,
               "ortho_res_mm": float(o.resolution) * 1000, "project": psx, "rookery": len(shp["rookery"])},
              open(os.path.join(out, "ortho_5cm.json"), "w"))   # written last: marks the survey as done
    log("%s: ortho %d x %d px, Rookery %d, Predict %d, Exclude %d polygons, %.0f s" % (
        os.path.basename(out), w, h, len(shp["rookery"]), len(shp["predict"]), len(shp["exclude"]), time.time() - t0))


def main(argv):
    src, dst = argv[0], argv[1]
    os.makedirs(dst, exist_ok=True)
    tags = argv[2:] or sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(src, "*", "*.psx"))
                              if os.path.basename(p)[:-4] == os.path.basename(os.path.dirname(p)))
    with open(os.path.join(dst, "export_log.txt"), "a", encoding="utf-8") as f:
        log = lambda s: print(time.strftime("%H:%M:%S"), s, file=f, flush=True)
        for t in tags:
            out = os.path.join(dst, t)
            oj = os.path.join(out, "ortho_5cm.json")
            if (os.path.exists(oj) and os.path.exists(os.path.join(out, "hexagons.json"))
                    and (os.path.exists(os.path.join(out, "animals.csv")) or json.load(open(oj)).get("rookery") == 0)):
                continue
            psx = os.path.join(src, t, t + ".psx")
            if not os.path.exists(psx):
                psx = (sorted(glob.glob(os.path.join(src, t, "*.psx"))) or [psx])[0]
            try:
                export_survey(psx, out, log, need_rookery=not argv[2:])
            except Exception:
                log("%s: FAILED\n%s" % (t, traceback.format_exc()))
        log("finished")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    finally:
        try:
            import Metashape
            Metashape.app.quit()
        except Exception:
            pass
