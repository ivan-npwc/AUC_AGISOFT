# -*- coding: utf-8 -*-
"""
AUC - Agisoft Metashape Professional plugin: counting Steller sea lions and northern fur seals on the
orthomosaic, adults and pups (4 classes), on the GPU (CUDA / DirectML) or the CPU.

Models (models folder): ssl_adult_seg, ssl_pup_seg, nfs_adult_seg, nfs_pup_seg (.onnx + .json),
see auc_core/pipeline.py.

Output: one point layer per class "AUC <class> <time> (n=...)" and a results folder next to the project, <project>_auc/<time>/: counts.csv (numbers per class),
animals.csv (every animal: class, x, y, lon, lat, conf), animals.kml, run.json, summary.txt.
Sea lion adults are split by the pups: next to a pup - harem (harem bulls, females), else non-harem bulls and
juveniles (auc_core.pipeline.split_sea_lions).
If the chunk has model hexagons (layer Hexagons / Hexagons SSL) and the observer's points (fur seals TF, TN, AN, F,
Bch; sea lions TF, F, AN, SA, P, J), the automatic count is checked against them (auc_core/manual_check.py):
manual_check_<object>.csv + summary. "AUC/Create hexagons and count layers..." (hexagons_tool.py) makes them.
"Also count in other projects of the working folder": the ticked projects are opened in the background, counted
with the same settings and saved; AUC_projects_<time>.csv in the working folder lists them all.

Menu: "AUC/Count sea lions and fur seals..." (the device - GPU or CPU - is chosen in the dialog)
"""
import csv
import datetime
import json
import os
import shutil
import sys
import tempfile
import time

from auc_metashape.common import (REPO, Metashape, _qt, check_deps, choice_desc, choice_find, dspin, exec_dialog,
                                  list_projects, load_opts, main_window, manual_count_shapes, same_path, survey_date,
                                  fmt_time, make_progress, message, raster_res_m, reload_code, result_box, results_dir,
                                  chosen_polygons, polygon_choices, save_opts, selected_polygons, show_results, to_wgs84, units_per_m, write_text)

MENU = "AUC/Count sea lions and fur seals..."
APP = "Count"
UI_DEFAULTS = {"models_dir": os.path.join(REPO, "models"), "only_selected": False,
               "bull_factor": 2.0, "bachelor_factor": 2.0,    # the rookery polygon is chosen anew every time (default: named Rookery)
               "work_dir": "",                                 # projects folder; "" = the folder above the open project's folder
               "ssl_split": True, "ssl_harem_m": 5.0, "ssl_harem_pups": 2,   # sea lion adults: harems = by pups
               "ssl_bull_factor": 1.6, "ssl_outside_factor": 1.7, "ssl_juvenile_factor": 0.7,
               "ssl_territory_factor": 2.3, "ssl_territory_m": 5.5,         # territorial bull without females (TN)
               "ssl_territory_pup_m": 0.0, "ssl_subadult_factor": 0.75,     # subadult males (SA) outside harems
               "ssl_female_m": 4.5,          # a bull this close to a harem female is a harem bull (TF)
               "ssl_pup_touch_m": 0.05,      # a juvenile touching a pup (mask outlines this close) is a female
               "ssl_harem_touch_m": 0.1,     # harem period: a seal whose outline is this close to a harem joins it
               "ssl_harem_buffer_m": 2.0,    # harem period: an SA this close to a harem outline is a female
               "ssl_breakup_from": "07-01", "ssl_nosplit_from": "08-01",   # season: harems break up / no groups
               "ssl_method": "morph",        # groups by the outline morphometry model, or "area" thresholds
               "nfs_method": "morph",        # fur seal groups: the same choice
               "nfs_tn_edge_m": 7.5,         # a lone bull-sized fur seal this close to the rookery edge is TF (TN)
               "nfs_tn_alone_m": 2.0,        # ... with no other fur seal closer than this
               "nfs_harem_conf": 0.05,       # harem spots of the model: confidence threshold
               "nfs_harem_grow_m": 0.0,      # ... grown outwards by this
               "nfs_harem_min_adults": 2,    # ... a spot with fewer fur seal adults inside is not a harem (user)
               "nfs_harem_in_ssl_pct": 50,   # ... a spot with more than this % of its area in sea lion harems is
                                             # inside them: dropped (user: no fur seal harem inside a sea lion one)
               "nfs_harem_until": "08-01",   # fur seal harems last until this day: no spots searched later
               "check_conditions": True,     # shadows and fog / haze near the animals: warning and layers
               "ssl_rule": 5}     # version of the sea lion defaults: older remembered values are replaced
SSL_RULE_KEYS = ("ssl_harem_m", "ssl_harem_pups", "ssl_bull_factor", "ssl_outside_factor", "ssl_juvenile_factor",
                 "ssl_territory_factor", "ssl_territory_m", "ssl_territory_pup_m", "ssl_subadult_factor",
                 "ssl_female_m", "ssl_pup_touch_m", "ssl_method")
SSL_MORPH_MODEL = "ssl_groups_morph"     # models/<this>.json: sea lion groups by the outline morphometry
NFS_MORPH_MODEL = "nfs_groups_morph"     # models/<this>.json: fur seal groups by the outline morphometry
HAREM_CHOICE = "model"                   # rookery choice: the fur seal harem spots found by the model
HAREM_LAYER = "AUC NFS harem spots"      # the layer of the spots found (its name starts with this)
HAREM_LAYER_DESC = ("harem layer",)      # other projects: their newest harem spots layer, else the model
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")


def _md_text(mmdd):
    """"07-01" -> "1 July"."""
    try:
        mm, dd = (int(v) for v in str(mmdd).split("-"))
        return "%d %s" % (dd, MONTHS[mm - 1])
    except Exception:
        return str(mmdd)


def _season_note(season, day, breakup, no_split):
    """Warning about the sea lion age groups for a survey date, or "" when the harems are in place."""
    if season is None:
        return ("Survey date not found: the photos have no date (EXIF) and the project name has none, so the season "
                "is not checked (from %s the sea lion age groups are not exact, from %s they are not made). Rename "
                "the project so that its name starts with the survey date as YYYYMMDD, like 20260620_121126.psx (or "
                "its folder, like 20260620_121126\\), and open it again."
                % (_md_text(breakup), _md_text(no_split)))
    if season == "breakup":
        return ("Survey of %s: from about %s the sea lion harems break up and the pups scatter, so the age groups "
                "(harem bulls, females, juveniles...) are not exact." % (day.isoformat(), _md_text(breakup)))
    if season == "late":
        return ("Survey of %s: from %s the sea lion harems are gone and the model cannot tell the age groups; sea "
                "lion adults are counted as one class." % (day.isoformat(), _md_text(no_split)))
    return ""
DEVICES = [("auto", "Auto (GPU if available)"), ("cuda", "NVIDIA GPU (CUDA)"),
           ("dml", "AMD / Intel / NVIDIA GPU (DirectML)"), ("openvino", "Intel GPU / NPU / CPU (OpenVINO)"),
           ("cpu", "CPU")]


# =====================================================================
#                               run
# =====================================================================
def make_pipeline(params, ui_opts, log=print):
    from auc_core import AucPipeline
    pipe = AucPipeline(ui_opts["models_dir"], params, log=log)
    log(pipe.describe())
    return pipe


def run_on_chunk(chunk, pipe, params, ui_opts, progress=None, log=print, folder=None, doc_path=None):
    """Count in one chunk, write layers and files. Returns the result dict.
    doc_path: the project of the chunk when it is not the open one (results folder and run.json)."""
    from auc_metashape.ortho import MetashapeOrthoReader
    ortho = chunk.orthomosaic
    if ortho is None:
        raise RuntimeError("Chunk %s has no orthomosaic." % chunk.label)
    crs = ortho.crs
    upm = units_per_m(ortho)
    region = selected_polygons(chunk, crs) if ui_opts.get("only_selected") else None
    if ui_opts.get("only_selected") and not region:
        raise RuntimeError("No polygons selected.")
    # fur seals: rookery polygon -> bulls / females by size inside, bachelors / juveniles outside; the rookery is
    # a polygon or a layer of polygons (also a harem spots layer saved by an earlier count and maybe edited by
    # hand), or the harem spots that the model finds now
    rookery, rookery_names = [], []
    choice = ui_opts.get("rookery", "")
    split = bool(choice) and any(m.key == "nfs_adult" for m in pipe.models)
    use_model = split and choice == HAREM_CHOICE
    harem_layer = None
    if split and not use_model:
        rookery, rookery_names = chosen_polygons(chunk, crs, choice)
        harem_layer = next((lab for cid, lab, _ in harem_layers(chunk) if cid == choice), None)
    # sea lions: adults next to pups are in harems -> harem bulls / females by size, the rest non-harem bulls /
    # juveniles; needs both sea lion models
    keys = {m.key for m in pipe.models}
    ssl_split = bool(ui_opts.get("ssl_split")) and {"ssl_adult", "ssl_pup"} <= keys
    # the season decides: harems in place -> groups; harems breaking up -> groups with a warning; later -> none
    from auc_core import ssl_season
    brk, late = ui_opts.get("ssl_breakup_from", "07-01"), ui_opts.get("ssl_nosplit_from", "08-01")
    day, day_src = survey_date(chunk, doc_path or Metashape.app.document.path or "")   # its photos, else its name
    season = ssl_season(day, brk, late)
    season_note = _season_note(season, day, brk, late)
    if ssl_split and season == "late":
        ssl_split = False
    pipe.measure = set(keys)        # every class: body length, area and the mask outline (outlines.json)
    tmp = tempfile.mkdtemp(prefix="auc_")
    try:
        reader = MetashapeOrthoReader(chunk, tmp, upm)
        res = pipe.run(reader, (ortho.left, ortho.top, ortho.right, ortho.bottom), upm, region, progress)
        harem = _harem_spots(pipe, reader, ortho, upm, region, ui_opts, day, progress) if use_model else None
        cond = None
        if ui_opts.get("check_conditions", UI_DEFAULTS["check_conditions"]):
            try:
                cond = _conditions(reader, ortho, upm, region, res, progress)
            except Exception as e:
                log("AUC: survey conditions not checked: %s" % e)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if cond is not None:
        _conditions_result(res, cond)
    res["stats"].update(exports=reader.n_exports, t_export_s=round(reader.t_export, 1),
                        ortho_res_mm=round(raster_res_m(ortho) * 1000, 2),
                        gpu_fallback=pipe.gpu_fallback())     # the harem model too
    if harem and getattr(pipe, "harem_model", None) is not None:
        res["stats"]["devices"]["nfs_harem"] = pipe.harem_model.device
    st0 = res["stats"]
    if st0.get("pups_dropped") or st0.get("pups_to_ssl"):
        same, near = float(params.get("pup_same_pct", 0) or 0), float(params.get("pup_ssl_near_m", 0) or 0)
        res["pup_note"] = "A pup next to sea lions is a sea lion pup: " + "; ".join(
            ["%d fur seal pup points lying on a sea lion pup (outlines overlapping more than %.0f%% of the smaller: "
             "one animal, two points) dropped" % (st0.get("pups_dropped", 0), same) if same > 0 else
             "fur seal pup points lying on a sea lion pup are not dropped (setting off), so such a pup may be counted "
             "twice"] +
            (["%d fur seal pups whose nearest adult is a sea lion closer than %.2f m counted as sea lion pups"
              % (st0.get("pups_to_ssl", 0), near)] if near > 0 else [])) + "."
    if st0.get("one_animal_dropped"):
        nm = {"ssl_adult": "sea lion adult", "ssl_pup": "sea lion pup", "nfs_adult": "fur seal adult",
              "nfs_pup": "fur seal pup"}
        what = []
        for w, n in st0.get("one_animal", {}).items():
            for k, v in nm.items():
                w = w.replace(k, v)
            what.append("%s %d" % (w, n))
        res["one_note"] = ("One animal - one point: %d points dropped, where the mask outlines of two points overlapped "
                           "by more than %.0f%% of the smaller (%s)."
                           % (st0["one_animal_dropped"], float(params.get("one_animal_pct", 0) or 0), "; ".join(what)))
    res["survey_date"] = day.isoformat() if day else None
    res["survey_date_from"] = day_src
    res["ssl_season"] = season
    smodel = None
    if ssl_split and ui_opts.get("ssl_method", "morph") == "morph":
        from auc_core import load_group_model, split_sea_lions_morph
        smodel = load_group_model(ui_opts.get("models_dir"), SSL_MORPH_MODEL)
    if ssl_split and smodel:
        fm = float(ui_opts.get("ssl_female_m", UI_DEFAULTS["ssl_female_m"]))
        pt = float(ui_opts.get("ssl_pup_touch_m", UI_DEFAULTS["ssl_pup_touch_m"]))
        ht = float(ui_opts.get("ssl_harem_touch_m", UI_DEFAULTS["ssl_harem_touch_m"]))
        hb = float(ui_opts.get("ssl_harem_buffer_m", UI_DEFAULTS["ssl_harem_buffer_m"]))
        # the harem period (also when the date is unknown): harems outlined, no SA in them, no F outside them, but
        # an SA in the buffer around a harem is F
        t = split_sea_lions_morph(res, smodel, upm, fm, pt, harem_period=season in ("harems", None),
                                  harem_touch_m=ht, harem_buffer_m=hb)
        if t:
            v = smodel.get("validation") or {}
            ho = smodel.get("harem_outline") or {}
            res["ssl_harem_rings"] = t.get("harem_rings") or []
            res["ssl_harem_buffer_rings"] = t.get("harem_buffer_rings") or []
            hv = ho.get("validation") or {}
            harem_txt = ("; harem period: the harems outlined - the pups and the females and juveniles around them, "
                         "closer than %.0f m%s (%d outlines, layer AUC SSL harems); inside them only TF, F and J, "
                         "outside them no F%s (on other surveys before 1 July: macro-F1 %s, count error %s)"
                         % (float(ho.get("link_m", 0)),
                            ", and the seals whose outline is closer than %.2f m to them" % ht if ht > 0 else "",
                            t["harems"],
                            ", but an SA closer than %.1f m to a harem - F (%d; layer AUC SSL harem buffer)" % (
                                hb, t.get("subadults_in_buffer") or 0) if hb > 0 else "",
                            hv.get("macro_f1", "-"), hv.get("count_error", "-"))
                         if t.get("harems") is not None else "")
            res["ssl_split_note"] = (
                "Sea lion adults split by the body outline morphometry (length, widths, shape; relative to the "
                "adults next to the %d pups, median area %s m2) and the placement around pups and adults - the "
                "model %s.json fitted on the observer's counts (on other surveys: macro-F1 %s, count error %s)%s%s%s."
                % (t["pups"], "%.2f" % t["median_m2"] if t["median_m2"] else "-", SSL_MORPH_MODEL,
                   v.get("macro_f1", "-"), v.get("count_error", "-"), harem_txt,
                   "; TN / AN closer than %.1f m to a harem female - TF (%d)" % (fm, t["bulls_near_females"])
                   if fm > 0 else "",
                   "; a J touching a pup (mask outlines closer than %.2f m) - F (%d)" % (
                       pt, t["juveniles_touching_pups"]) if pt > 0 else ""))
        else:
            res["ssl_split_note"] = ("No sea lion pups found (or no adult next to one): sea lion adults are not "
                                     "split into age groups.")
        if season_note:
            res["ssl_split_note"] = season_note + " " + res["ssl_split_note"]
    elif ssl_split:
        from auc_core import split_sea_lions
        d = UI_DEFAULTS
        hm, hk = float(ui_opts.get("ssl_harem_m", d["ssl_harem_m"])), int(ui_opts.get("ssl_harem_pups", d["ssl_harem_pups"]))
        sb = float(ui_opts.get("ssl_bull_factor", d["ssl_bull_factor"]))
        so = float(ui_opts.get("ssl_outside_factor", d["ssl_outside_factor"]))
        sj = float(ui_opts.get("ssl_juvenile_factor", d["ssl_juvenile_factor"]))
        st = float(ui_opts.get("ssl_territory_factor", d["ssl_territory_factor"]))
        tm = float(ui_opts.get("ssl_territory_m", d["ssl_territory_m"]))
        tp = float(ui_opts.get("ssl_territory_pup_m", d["ssl_territory_pup_m"]))
        sa = float(ui_opts.get("ssl_subadult_factor", d["ssl_subadult_factor"]))
        fm = float(ui_opts.get("ssl_female_m", d["ssl_female_m"]))
        pt = float(ui_opts.get("ssl_pup_touch_m", d["ssl_pup_touch_m"]))
        t = split_sea_lions(res, hm, sb, so, sj, upm, tm, tp, hk, st, sa, fm, pt)
        if t:
            res["ssl_split_note"] = (
                "Sea lion adults split by the %d pups: at least %d pup%s closer than %.1f m - harem. Body area vs the "
                "median M of the adults next to pups (%.2f m2): %s%sin harems - TF (harem bulls) from %.2f x (%.2f m2), "
                "%sthe rest F (females); outside - AN (non-harem bulls) from %.2f x (%.2f m2), %sthe rest J%s."
                % (t["pups"], hk, "s" if hk > 1 else "", hm, t["median_m2"],
                   "bulls outside the harems closer than %.1f m to a harem female - TF (%d); " % (
                       fm, t["bulls_near_females"]) if fm > 0 else "",
                   "TN (territorial bulls without females) - from %.2f x (%.2f m2) with no other sea lion (pups "
                   "aside) closer than %.1f m%s; " % (st, t["territorial_m2"], tm,
                                                     " and a pup within %.0f m" % tp if tp > 0 else "")
                   if tm > 0 else "",
                   sb, t["harem_bull_m2"],
                   "J (juveniles) below %.2f x (%.2f m2), " % (sj, t["harem_juvenile_m2"]) if sj > 0 else "",
                   so, t["outside_bull_m2"],
                   "SA (subadult males) from %.2f x (%.2f m2), " % (sa, t["subadult_m2"]) if t["subadult_m2"]
                   else "",
                   "; a J touching a pup (mask outlines closer than %.2f m) - F (%d)" % (
                       pt, t["juveniles_touching_pups"])
                   if pt > 0 else ""))
        else:
            res["ssl_split_note"] = ("No sea lion pups found (or no adult next to one): sea lion adults are not "
                                     "split into age groups.")
        if season_note:
            res["ssl_split_note"] = season_note + " " + res["ssl_split_note"]
    elif season == "late" and bool(ui_opts.get("ssl_split")) and {"ssl_adult", "ssl_pup"} <= keys:
        res["ssl_split_note"] = season_note
    elif bool(ui_opts.get("ssl_split")) and "ssl_adult" in keys and "ssl_pup" not in keys:
        res["ssl_split_note"] = ("Sea lion pups were not counted, so sea lion adults are not split into age groups "
                                 "(TF, TN, F, AN, SA, J): the groups are made around the pups. Tick Steller sea lion "
                                 "pup too.")
    if ssl_split and not smodel and ui_opts.get("ssl_method", "morph") == "morph" and res.get("ssl_split_note"):
        res["ssl_split_note"] = ("The model %s.json is not in the models folder: body area thresholds used. "
                                 % SSL_MORPH_MODEL) + res["ssl_split_note"]
    # fur seal harem spots of the model, by the user's rules: no fur seal harem inside a sea lion harem (overlapping
    # one is fine), and a harem is not one animal (fewer than nfs_harem_min_adults fur seal adults -> not a harem)
    if harem and harem.get("rings"):
        from auc_core.harems import filter_spots
        filter_spots(harem, res.get("ssl_harem_rings") or [],
                     [(a["x"], a["y"]) for a in res["animals"] if a["cls"] == "nfs_adult"],
                     int(ui_opts.get("nfs_harem_min_adults", UI_DEFAULTS["nfs_harem_min_adults"])),
                     float(ui_opts.get("nfs_harem_in_ssl_pct", UI_DEFAULTS["nfs_harem_in_ssl_pct"])) / 100.0)
    if harem:
        res["nfs_harem"] = {k: v for k, v in harem.items() if k not in ("rings", "mask", "grid")}
        if harem.get("rings"):
            rookery = harem["rings"]
            res["nfs_harem_rings"] = rookery
    from auc_core import group_map50, split_fur_seals
    kb, kh = float(ui_opts.get("bull_factor", 2.0)), float(ui_opts.get("bachelor_factor", 2.0))
    # mask mAP50 of every output class: of the model, and for the rookery split groups - measured by
    # tools/eval_groups.py on the labelled polygons grouped by area at the chosen factors
    meta = {m.key: m.meta for m in pipe.models}
    res["map50"] = {k: mt.get("val_mask_mAP50") for k, mt in meta.items()}
    nmodel = None
    if rookery and ui_opts.get("nfs_method", "morph") == "morph":
        from auc_core import load_group_model, split_fur_seals_morph
        nmodel = load_group_model(ui_opts.get("models_dir"), NFS_MORPH_MODEL)
    names = ", ".join(rookery_names[:5]) + (" and %d more" % (len(rookery_names) - 5)
                                            if len(rookery_names) > 5 else "")
    n_rk = "%d polygon%s" % (len(rookery), "" if len(rookery) == 1 else "s")
    if use_model:
        from auc_core.harems import HAREM_MODEL
        h = res.get("nfs_harem") or {}
        where = ("the %d harem spots that the model %s found (%.0f m2 at confidence from %.2f%s%s%s; layer AUC NFS "
                 "harem spots, which can be edited by hand and chosen as the rookery next time)"
                 % (len(rookery), HAREM_MODEL, h.get("area_m2", 0), h.get("conf", 0),
                    ", grown by %.1f m" % h["grow_m"] if h.get("grow_m") else "",
                    "; %d spots with more than %.0f%% of the area inside the sea lion harems dropped"
                    % (h["spots_in_ssl_harems"], 100 * h.get("in_ssl", 0)) if h.get("spots_in_ssl_harems") else "",
                    "; %d spots with fewer than %d fur seal adults dropped" % (h["spots_few_animals"],
                                                                               h["min_animals"])
                    if h.get("spots_few_animals") else ""))
    elif harem_layer:
        where = "the harem spots of layer %s (%s)" % (harem_layer, n_rk)
    else:
        where = "%s (%s)" % (names, n_rk)
    f = lambda v: "%.2f" % v if v is not None else "-"
    if rookery and nmodel:
        em = float(ui_opts.get("nfs_tn_edge_m", UI_DEFAULTS["nfs_tn_edge_m"]))
        al = float(ui_opts.get("nfs_tn_alone_m", UI_DEFAULTS["nfs_tn_alone_m"]))
        thr = split_fur_seals_morph(res, rookery, nmodel, upm, em, al)
        v = nmodel.get("leave_one_survey_out") or {}
        if thr and thr["bull_inside"] is not None:
            res["split_note"] = (
                "Fur seals split by %s by the body outline morphometry: size = length^0.8 x largest "
                "width^1.2, relative to the fur seals in the rookery (median area %s m2). Inside - TF (bulls) from "
                "%.2f x, the rest F (females); outside - bull-sized from %.2f x: TF (territorial bulls, the "
                "observer's TN) if the rookery edge is closer than %.1f m and no fur seal closer than %.1f m (%d), "
                "else AN; the smaller ones Bch. The rule %s.json was fitted on the observer's counts (each survey "
                "predicted by the others: macro-F1 %s, count error %s)."
                % (where, f(thr["median_m2"]), thr["bull_inside"],
                   thr["bull_outside"], em, al, thr["bulls_outside"], NFS_MORPH_MODEL, v.get("macro_f1", "-"),
                   v.get("count_error", "-")))
        elif thr:
            res["split_note"] = ("Fur seals split by %s by the body outline morphometry and the placement - the model "
                                 "%s.json: TF, F, AN, Bch." % (where, NFS_MORPH_MODEL))
        else:
            res["split_note"] = "No fur seal adult measured: fur seal adults are not split."
    elif rookery:
        res["map50"].update(group_map50(meta.get("nfs_adult"), kb, kh))
        thr = split_fur_seals(res, rookery, kb, kh)
        res["split_note"] = ("Fur seals split by %s, body area vs the median in the rookery "
                             "(%s m2): inside - bulls from %.1f x (%s m2), the rest females; outside - bachelors "
                             "from %.1f x (%s m2), the rest juveniles."
                             % (where, f(thr["median_m2"]),
                                kb, f(thr["bull_m2"]), kh, f(thr["bachelor_m2"])))
        if ui_opts.get("nfs_method", "morph") == "morph":
            res["split_note"] = ("The model %s.json is not in the models folder: body area thresholds used. "
                                 % NFS_MORPH_MODEL) + res["split_note"]
    elif use_model:
        res["split_note"] = (res.get("nfs_harem") or {}).get("note") or (
            "The harem model found no fur seal harem spots: fur seal adults are not split into bulls / females / "
            "bachelors.")
    elif split:
        res["split_note"] = ("The chosen rookery polygon was not found in the chunk: fur seal adults are not "
                             "split into bulls / females / bachelors.")
    if use_model and rookery and (res.get("nfs_harem") or {}).get("note") and res.get("split_note"):
        res["split_note"] = res["nfs_harem"]["note"] + " " + res["split_note"]
    # observer's manual count in the model hexagons, or a whole count -> accuracy of the automatic count, per
    # count object (fur seal adults; sea lion adults and juveniles; sea lion pups) and per class
    res["manual_checks"], res["manual_notes"] = [], []
    from auc_core import manual_check as mck
    try:
        hexes, manual = manual_count_shapes(chunk, crs)
        if manual:
            res["manual_checks"] = mck.check_all(hexes, manual, res["animals"], keys, upm, region,
                                                 notes=res["manual_notes"],
                                                 path=doc_path or Metashape.app.document.path or "")
    except Exception as e:
        log("AUC: check against the manual count failed: %s" % e)
    res["crs"] = crs
    _write_results(chunk, crs, res, params, ui_opts, folder, doc_path)
    return res


def _harem_spots(pipe, reader, ortho, upm, region, ui_opts, day, progress=None):
    """Fur seal harem spots found by the model (auc_core.harems) on the orthomosaic, or around the selected polygons:
    {"rings": [(N, 2) CRS], "spots", "area_m2", "conf", "grow_m", ..., "note"}; without "rings" if not searched (the
    note says why)."""
    import numpy as np
    from auc_core import harems as hm
    from auc_core.pipeline import device_target
    until = ui_opts.get("nfs_harem_until", UI_DEFAULTS["nfs_harem_until"])
    period = hm.harem_period(day, until)
    if period is False:
        return {"note": "Survey of %s: fur seal harems last until %s, so the harem spots are not searched and fur "
                        "seal adults are not split into groups." % (day.isoformat(), _md_text(until))}
    model = getattr(pipe, "harem_model", None)
    if model is None:
        p = pipe.p
        model = hm.load_harem_model(ui_opts.get("models_dir"), p["device"], device_target(p), p["threads"])
        if model is None:
            return {"note": "The harem model %s.onnx is not in the models folder: fur seal adults are not split."
                            % hm.HAREM_MODEL}
        pipe.harem_model = model           # kept for the other projects of a batch
    ext = (ortho.left, ortho.top, ortho.right, ortho.bottom)
    if region:                              # the selected polygons and 110 m around them (a training tile)
        a = np.vstack(region)
        mx, my = 110.0 * upm[0], 110.0 * upm[1]
        ext = (max(ext[0], a[:, 0].min() - mx), min(ext[1], a[:, 1].max() + my),
               min(ext[2], a[:, 0].max() + mx), max(ext[3], a[:, 1].min() - my))
    pr = (lambda st, d, t: progress("harem " + st, d, t, {})) if progress is not None else None
    h = hm.find_harem_spots(model, reader, ext, upm, float(ui_opts.get("nfs_harem_conf", 0.05)),
                            float(ui_opts.get("nfs_harem_grow_m", 0.0)), pr)
    h["device"] = model.device
    h["model"] = os.path.basename(model.path)
    if period is None:
        h["note"] = ("Survey date not found: the harem spots were searched anyway (fur seal harems last until %s)."
                     % _md_text(until))
    return h


def _conditions(reader, ortho, upm, region, res, progress=None):
    """Shadows and fog / haze near the animals found (auc_core.conditions), on an overview of the orthomosaic
    (or of the selected polygons and 20 m around them). Returns the assess() dict with "origin" (left, top, rx, ry
    of the overview in CRS units), or None without animals."""
    import math
    import numpy as np
    from auc_core import conditions as cd
    if not res["animals"]:
        return None
    if progress is not None:
        progress("survey conditions", 0, 1, {})
    ext = [ortho.left, ortho.top, ortho.right, ortho.bottom]
    if region:
        a = np.vstack(region)
        mx, my = 20.0 * upm[0], 20.0 * upm[1]
        ext = [max(ext[0], a[:, 0].min() - mx), min(ext[1], a[:, 1].max() + my),
               min(ext[2], a[:, 0].max() + mx), max(ext[3], a[:, 1].min() - my)]
    wm, hm = (ext[2] - ext[0]) / upm[0], (ext[1] - ext[3]) / upm[1]
    px = cd.overview_px_m(wm, hm)
    rx, ry = px * upm[0], px * upm[1]
    img = reader._export_region(ext[0], ext[1], int(math.ceil(wm / px)), int(math.ceil(hm / px)), rx, ry)
    pts = np.array([[(a["x"] - ext[0]) / rx, (ext[1] - a["y"]) / ry] for a in res["animals"]])
    out = cd.assess(img[:, :, :3], img[:, :, 3] > 0, px, pts)
    out["origin"] = (ext[0], ext[1], rx, ry)
    return out


def _conditions_result(res, cond):
    """Survey conditions into the result: res["conditions"] (numbers, run.json), res["conditions_note"] (warning
    or a short all-clear), res["conditions_rings"] (polygons of the layers, CRS) and every animal's "light"
    ("shadow", "haze" or "")."""
    from auc_core import conditions as cd
    for a, s_, h_ in zip(res["animals"], cond["animals_shadow"], cond["animals_haze"]):
        a["light"] = "shadow" if s_ else ("haze" if h_ else "")
    s = cd.summary(cond)
    warn = cd.warnings(s, sea_lions=any(a["cls"].startswith("ssl") for a in res["animals"]))
    s["warnings"] = [k for k, _ in warn]
    res["conditions"] = s
    if warn:
        res["conditions_note"] = "Survey conditions: " + " ".join(t for _, t in warn)
    else:
        res["conditions_note"] = ("Survey conditions checked: shadows %.1f%% of the area with animals, fog / haze "
                                  "%.0f%% of the cells with animals - fine." % (100 * s["shadow_share"],
                                                                                100 * s["haze_share"]))
    left, top, rx, ry = cond["origin"]
    rings = {}
    for kind in s["warnings"]:       # a layer only for what the warning is about
        rings[kind] = [[(left + u * rx, top - v * ry) for u, v in r] for r in cd.mask_rings(cond[kind], cond["cell_px"])]
    res["conditions_rings"] = rings


def harem_layers(chunk):
    """The harem spots layers that earlier counts saved (maybe edited by hand since), newest first:
    [(choice id "g:<key>", label, number of polygons)]."""
    out = {}
    if chunk.shapes is None:
        return []
    for sh in chunk.shapes:
        try:
            g = sh.group
            if g is None or not (g.label or "").startswith(HAREM_LAYER) or "Polygon" not in str(sh.geometry.type):
                continue
        except Exception:
            continue
        out.setdefault(g.key, [g.label, 0])[1] += 1
    return [("g:%s" % k, lab, n) for k, (lab, n) in sorted(out.items(), key=lambda kv: (kv[1][0], kv[0]),
                                                            reverse=True)]


def _add_shapes(chunk, crs, res, ui_opts, stamp):
    from auc_core import CODE, COLOR, OUTPUT_KEYS
    if chunk.shapes is None:
        chunk.shapes = Metashape.Shapes()
        chunk.shapes.crs = chunk.crs if chunk.crs is not None else crs
    shapes = chunk.shapes
    scrs = shapes.crs
    same = scrs is None or crs is None or scrs.wkt == crs.wkt

    def conv(pts):
        if same:
            return [[float(x), float(y)] for x, y in pts]
        out = []
        for x, y in pts:
            v = Metashape.CoordinateSystem.transform(Metashape.Vector([float(x), float(y)]), crs, scrs)
            out.append([v.x, v.y])
        return out

    def point_geom(xy):
        try:
            return Metashape.Geometry.Point(xy)
        except Exception:
            return Metashape.Geometry.Point(Metashape.Vector(xy))

    layers = {}
    t = stamp.strftime("%Y-%m-%d %H:%M")
    for key in OUTPUT_KEYS:
        if key not in res["counts"]:
            continue
        items = [a for a in res["animals"] if a["cls"] == key]
        g = shapes.addGroup()
        g.label = "AUC %s %s (n=%d)" % (CODE[key], t, len(items))
        try:
            g.color = COLOR[key]
        except Exception:
            pass
        xy = conv([(a["x"], a["y"]) for a in items])
        for a, p in zip(items, xy):
            sh = shapes.addShape()
            sh.group = g
            sh.label = CODE[key]
            sh.geometry = point_geom(p)
            try:
                sh.attributes["class"] = key
                sh.attributes["conf"] = "%.3f" % a["conf"]
                if a.get("area_m2") is not None:
                    sh.attributes["body_len_m"] = "%.2f" % a["body_len_m"]
                    sh.attributes["area_m2"] = "%.2f" % a["area_m2"]
            except Exception:
                pass
        layers[key] = g.label
    # sea lion harems of the harem period: the pups and the females around them, outlined; the buffer around them
    for rkey, name, lab, color in (("ssl_harem_rings", "AUC SSL harems", "harem", (230, 120, 170)),
                                   ("ssl_harem_buffer_rings", "AUC SSL harem buffer", "buffer", (250, 190, 120)),
                                   ("nfs_harem_rings", HAREM_LAYER, "spot", (200, 70, 230))):
        rings = res.get(rkey) or []
        if not rings:
            continue
        g = shapes.addGroup()
        g.label = "%s %s (n=%d)" % (name, t, len(rings))
        try:
            g.color = color
        except Exception:
            pass
        for i, ring in enumerate(rings, 1):
            vs = [Metashape.Vector(v) for v in conv(ring)]
            vs.append(vs[0])
            sh = shapes.addShape()
            sh.group = g
            sh.label = "%s %d" % (lab, i)
            try:
                sh.geometry = Metashape.Geometry.Polygon(vs)
            except Exception:
                sh.geometry = Metashape.Geometry.Polygon([vs])
        layers[rkey.replace("_rings", "s")] = g.label
    # survey conditions: shadows and fog / haze near the animals, where the models miss animals
    for kind, name, lab, color in (("shadow", "AUC shadows", "shadow", (90, 60, 255)),
                                   ("haze", "AUC fog - haze", "fog / haze", (255, 210, 0))):
        rings = (res.get("conditions_rings") or {}).get(kind) or []
        if not rings:
            continue
        g = shapes.addGroup()
        g.label = "%s %s (n=%d)" % (name, t, len(rings))
        try:
            g.color = color
        except Exception:
            pass
        for i, ring in enumerate(rings, 1):
            vs = [Metashape.Vector(v) for v in conv(ring)]
            vs.append(vs[0])
            sh = shapes.addShape()
            sh.group = g
            sh.label = "%s %d" % (lab, i)
            try:
                sh.geometry = Metashape.Geometry.Polygon(vs)
            except Exception:
                sh.geometry = Metashape.Geometry.Polygon([vs])
        layers["conditions_" + kind] = g.label
    return layers


def _write_kml(path, res, ll, title, names):
    from xml.sax.saxutils import escape
    from auc_core import CODE, COLOR, OUTPUT_KEYS
    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>',
           "<name>%s</name>" % escape(title)]
    for k in OUTPUT_KEYS:
        r, g, b = COLOR[k]
        out.append('<Style id="%s"><IconStyle><color>ff%02x%02x%02x</color><scale>0.5</scale>'
                   '<Icon><href>http://maps.google.com/mapfiles/kml/shapes/shaded_dot.png</href></Icon>'
                   '</IconStyle><LabelStyle><scale>0</scale></LabelStyle></Style>' % (k, b, g, r))
    for k in OUTPUT_KEYS:
        idx = [i for i, a in enumerate(res["animals"]) if a["cls"] == k]
        if not idx:
            continue
        out.append("<Folder><name>%s (%d)</name>" % (escape(CODE[k]), len(idx)))
        for i in idx:
            a = res["animals"][i]
            out.append("<Placemark><name>%s</name><styleUrl>#%s</styleUrl><ExtendedData>"
                       '<Data name="id"><value>%s</value></Data><Data name="conf"><value>%.3f</value></Data>'
                       "</ExtendedData><Point><coordinates>%.9f,%.9f,0</coordinates></Point></Placemark>"
                       % (escape(CODE[k]), k, names[i], a["conf"], ll[i][0], ll[i][1]))
        out.append("</Folder>")
    out.append("</Document></kml>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def _write_tables(folder, res, crs, title):
    from auc_core import CODE, LABEL, OUTPUT_KEYS
    ll = to_wgs84([(a["x"], a["y"]) for a in res["animals"]], crs) if (crs is not None and res["animals"]) else None
    names, num = [], {}
    for a in res["animals"]:
        num[a["cls"]] = num.get(a["cls"], 0) + 1
        names.append("%s_%d" % (a["cls"], num[a["cls"]]))
    with open(os.path.join(folder, "counts.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["class", "code", "label", "count", "mask_mAP50"])
        mp = res.get("map50") or {}
        for k in OUTPUT_KEYS:
            if k in res["counts"]:
                wr.writerow([k, CODE[k], LABEL[k], res["counts"][k],
                             "%.3f" % mp[k] if mp.get(k) is not None else ""])
        wr.writerow(["total", "", "", sum(res["counts"].values()), ""])
    with open(os.path.join(folder, "animals.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["id", "class", "code", "x", "y", "lon", "lat", "conf", "box_len_m", "body_len_m",
                     "body_area_m2", "conditions"])
        for i, a in enumerate(res["animals"]):
            measured = a.get("area_m2") is not None
            wr.writerow([names[i], a["cls"], CODE[a["cls"]], "%.6f" % a["x"], "%.6f" % a["y"],
                         "%.9f" % ll[i][0] if ll else "", "%.9f" % ll[i][1] if ll else "",
                         "%.3f" % a["conf"], "%.3f" % a["len_m"],
                         "%.2f" % a["body_len_m"] if measured else "", "%.3f" % a["area_m2"] if measured else "",
                         {"shadow": "shadow", "haze": "fog / haze"}.get(a.get("light"), "")])
    with open(os.path.join(folder, "outlines.json"), "w", encoding="utf-8") as f:   # mask outlines, CRS units
        json.dump({"crs": crs.name if crs is not None else None, "crs_wkt": crs.wkt if crs is not None else None,
                   "animals": [[names[i], a["cls"], [[round(float(x), 9), round(float(y), 9)] for x, y in a["outline"]]]
                               for i, a in enumerate(res["animals"]) if a.get("outline") is not None],
                   "ssl_harems": [[[round(float(x), 9), round(float(y), 9)] for x, y in r]
                                  for r in res.get("ssl_harem_rings") or []],
                   "ssl_harem_buffers": [[[round(float(x), 9), round(float(y), 9)] for x, y in r]
                                         for r in res.get("ssl_harem_buffer_rings") or []],
                   "nfs_harem_spots": [[[round(float(x), 9), round(float(y), 9)] for x, y in r]
                                       for r in res.get("nfs_harem_rings") or []]},
                  f, separators=(",", ":"))
    if not ll:
        return None
    kml = os.path.join(folder, "animals.kml")
    _write_kml(kml, res, ll, title, names)
    return kml


def _check_file(mc):
    return "manual_check_%s.csv" % mc.get("object", "nfs_adult")


def _write_manual_check(folder, mc):
    """manual_check_<object>.csv: one row per hexagon and a total row."""
    from auc_core import manual_check as mck
    cats = mck.ordered_codes(mc)
    keys = [k for k in (mc.get("keys") or mck.FUR_KEYS) if k in mc["auto_by_class"]]
    path = os.path.join(folder, _check_file(mc))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["hexagon", "manual"] + ["manual_" + c for c in cats] + ["auto"] + ["auto_" + k for k in keys]
                    + ["difference", "matched", "missed", "extra"])
        for r in mc["rows"] + [dict(hexagon="total", manual=mc["manual"], auto=mc["auto"], matched=mc["matched"],
                                    missed=mc["missed"], extra=mc["extra"], manual_by_category=mc["manual_by_category"],
                                    auto_by_class=mc["auto_by_class"])]:
            wr.writerow([r["hexagon"], r["manual"]] + [r["manual_by_category"].get(c, 0) for c in cats] + [r["auto"]]
                        + [r["auto_by_class"].get(k, 0) for k in keys]
                        + [r["auto"] - r["manual"], r["matched"], r["missed"], r["extra"]])
        if mc.get("classes"):                          # per class: the observer's code against the automatic group
            wr.writerow([])
            cols = ["code", "manual", "auto", "difference", "difference_pct", "same", "recall", "precision", "f1"]
            wr.writerow(cols)
            for r in mc["classes"]:
                wr.writerow([r[c] if r[c] is not None else "" for c in cols])
    return path


def _write_results(chunk, crs, res, params, ui_opts, folder=None, doc_path=None):
    stamp = datetime.datetime.now()
    res["layers"] = _add_shapes(chunk, crs, res, ui_opts, stamp)
    if folder:
        os.makedirs(folder, exist_ok=True)
    else:
        folder = results_dir(stamp, doc_path)
    res["folder"] = folder
    res["kml"] = _write_tables(folder, res, crs, "AUC %s" % chunk.label)
    for mc in res.get("manual_checks") or []:
        _write_manual_check(folder, mc)
    with open(os.path.join(folder, "run.json"), "w", encoding="utf-8") as f:
        json.dump({"tool": "AUC count", "time": stamp.isoformat(timespec="seconds"),
                   "project": doc_path or Metashape.app.document.path or "", "chunk": chunk.label,
                   "crs": crs.name if crs is not None else None, "layers": res["layers"], "counts": res["counts"],
                   "mask_mAP50": res.get("map50"), "params": params, "ui": ui_opts, "rookery_split": res.get("split_note"),
                   "nfs_harem_spots": res.get("nfs_harem"),
                   "pups": res.get("pup_note"), "one_animal": res.get("one_note"), "sea_lion_split": res.get("ssl_split_note"), "survey_date": res.get("survey_date"),
                   "conditions": dict(res.get("conditions") or {}, note=res.get("conditions_note")) if res.get("conditions") else None,
                   "survey_date_from": res.get("survey_date_from"), "sea_lion_season": res.get("ssl_season"),
                   "manual_check": [{k: v for k, v in mc.items() if k != "rows"}
                                    for mc in res.get("manual_checks") or []],
                   "models": res["describe"], "stats": res["stats"]},
                  f, ensure_ascii=False, indent=1, default=str)


# =====================================================================
#                              dialog
# =====================================================================
def _map_txt(v):
    return "mask mAP50 %.3f" % v if v is not None else ""


def _counts_text(counts, map50=None):
    from auc_core import CODE, LABEL, OUTPUT_KEYS
    mp = map50 or {}
    lines = ["  %-9s %-32s %7d   %s" % (CODE[k], LABEL[k], counts[k], _map_txt(mp.get(k)))
             for k in OUTPUT_KEYS if k in counts]
    lines.append("  %-42s %7d" % ("Total", sum(counts.values())))
    return "\n".join(l.rstrip() for l in lines)


def _manual_text(res):
    from auc_core import manual_check as mck
    return "\n\n".join([mck.summary_text(mc, layer=mc.get("layer") or "Hexagons")
                        for mc in res.get("manual_checks") or []] + list(res.get("manual_notes") or []))


FILES_TXT = ("counts.csv - numbers, animals.csv - every animal (x, y, lon, lat, conf, body size), "
             "animals.kml - points (WGS 84), outlines.json - mask outlines (CRS units), run.json - parameters")


def _finish(res, dev_txt):
    """Texts of one counted chunk; writes summary.txt. Returns (plain text, html)."""
    import auc_core as auc
    st = res["stats"]
    xr = st.get("cross_class_removed", 0)
    time_txt = "%s on %s (inference %s, orthomosaic reading %s)" % (
        fmt_time(st["t_total_s"]), dev_txt, fmt_time(st["t_infer_s"]), fmt_time(st.get("t_read_s", 0)))
    checks = res.get("manual_checks") or []
    files_txt = FILES_TXT + (", %s - manual and automatic count per hexagon (or the whole count) and per class"
                             % ", ".join(_check_file(mc) for mc in checks) if checks else "")
    note = "\n\n".join(n for n in (res.get("conditions_note"), res.get("one_note"), res.get("pup_note"), res.get("ssl_split_note"), res.get("split_note")) if n)
    if st.get("gpu_fallback"):
        time_txt += ". " + st["gpu_fallback"]
    full = {k: n for k, n in (st.get("windows_full") or {}).items() if n}
    if full:
        time_txt += (". Windows that hit the model limit of animals per window (animals were lost there): %s - "
                     "move the Prediction window slider lower and count again."
                     % ", ".join("%s %d of %d" % (auc.LABEL[k], n, st["windows_run"][k]) for k, n in full.items()))
    mtxt = _manual_text(res)
    msg = ("%s%s%s\n\nLayers:\n  %s\n\nResults folder:\n%s\n  %s\n\nTime: %s%s"
           % (_counts_text(res["counts"], res.get("map50")), "\n\n" + note if note else "",
              "\n\n" + mtxt if mtxt else "", "\n  ".join(res["layers"].values()),
              res["folder"], files_txt, time_txt,
              "\nSame animal found by two models: %d resolved to one class" % xr if xr else ""))
    print(msg)
    write_text(os.path.join(res["folder"], "summary.txt"), msg)
    return msg, _result_html(res, files_txt, time_txt, xr)


def _result_html(res, files_txt, time_txt, xr):
    """Result window: counts table, layers, folder, time. Long lines (paths) wrap inside the window."""
    from xml.sax.saxutils import escape
    from auc_core import CODE, COLOR, LABEL, OUTPUT_KEYS
    counts = res["counts"]
    mp = res.get("map50") or {}
    rows = "".join(
        "<tr><td><span style='color:rgb(%d,%d,%d)'>&#9679;</span> <b>%s</b>&nbsp;&nbsp;<span style='color:#777'>%s"
        "</span></td><td align='right'>&nbsp;&nbsp;<b>%d</b></td><td style='color:#777'>&nbsp;&nbsp;&nbsp;%s</td></tr>"
        % (tuple(COLOR[k]) + (escape(CODE[k]), escape(LABEL[k]), counts[k], _map_txt(mp.get(k))))
        for k in OUTPUT_KEYS if k in counts)
    rows += "<tr><td><b>Total</b></td><td align='right'>&nbsp;&nbsp;<b>%d</b></td></tr>" % sum(counts.values())
    for note in (res.get("conditions_note"), res.get("one_note"), res.get("pup_note"), res.get("ssl_split_note"), res.get("split_note")):
        if note:
            warn = any(w in note for w in ("not found", "No sea lion pups", "not exact", "cannot tell", "unknown",
                                           "not searched", "found no", "not in the models folder")) or (
                note is res.get("conditions_note") and bool((res.get("conditions") or {}).get("warnings")))
            rows += "</table><p style='color:%s'>%s</p><table>" % ("#b04000" if warn else "#555", escape(note))
    mtxt = _manual_text(res)
    if mtxt:
        rows += "</table><pre style='font-size:small'>%s</pre><table>" % escape(mtxt)
    return ("<table cellspacing='0' cellpadding='3'>%s</table>"
            "<p><b>Layers</b><br>%s</p>"
            "<p><b>Results folder</b><br>%s<br><span style='color:#666'>%s</span></p>"
            "<p><b>Time</b>: %s%s</p>"
            % (rows, "<br>".join(escape(v) for v in res["layers"].values()),
               escape(res["folder"]), escape(files_txt), escape(time_txt),
               "<br>Same animal found by two models: %d resolved to one class" % xr if xr else ""))


def _check_resolution(chunk, pipe, title):
    """Warn if the orthomosaic is much coarser than the training tiles. True to go on."""
    r = raster_res_m(chunk.orthomosaic)
    worst = [m for m in pipe.models if r > m.tile_gsd * 1.6]   # augmentation covers ~x1.5 of detail loss
    if not worst:
        return True
    txt = ("The orthomosaic (%.1f mm/px) is coarser than the training tiles of the models (%.1f mm/px):\n"
           "small animals (pups) may be missed." % (r * 1000, worst[0].tile_gsd * 1000))
    return result_box(title, txt, ["Count anyway"]) == "Count anyway"


def show_dialog():
    QtCore, QtWidgets = _qt()
    title = "AUC"
    if not check_deps(title):
        return
    import auc_core as auc
    parent = main_window()
    chunk = Metashape.app.document.chunk
    if chunk is None or chunk.orthomosaic is None:
        message(title, "The active chunk has no orthomosaic. Build it first (Workflow > Build Orthomosaic).",
                warning=True)
        return
    o = load_opts(APP, dict(auc.DEFAULTS, **dict(UI_DEFAULTS, ssl_rule=0)))
    if not os.path.isdir(o["models_dir"]):
        o["models_dir"] = UI_DEFAULTS["models_dir"]
    if o["ssl_rule"] < UI_DEFAULTS["ssl_rule"]:      # sea lion values remembered from an older rule: the new defaults
        o.update({k: UI_DEFAULTS[k] for k in SSL_RULE_KEYS}, ssl_rule=UI_DEFAULTS["ssl_rule"])
    action = {"do": None}

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("AUC: count sea lions and fur seals")
    dlg.setMinimumWidth(max(720, dlg.fontMetrics().averageCharWidth() * 110))
    outer = QtWidgets.QVBoxLayout(dlg)
    tabs = QtWidgets.QTabWidget()
    outer.addWidget(tabs)
    tab_main = QtWidgets.QWidget()
    top = QtWidgets.QVBoxLayout(tab_main)            # tab "Count": what, where and on which device
    tabs.addTab(tab_main, "Count")
    tab_set = QtWidgets.QWidget()
    st = QtWidgets.QVBoxLayout(tab_set)               # tab "Settings": every threshold and factor, per species
    scroll = QtWidgets.QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
    scroll.setWidget(tab_set)
    tabs.addTab(scroll, "Settings")
    g_snfs = QtWidgets.QGroupBox("Northern fur seal")
    f_snfs = QtWidgets.QFormLayout(g_snfs)
    g_sssl = QtWidgets.QGroupBox("Steller sea lion")
    f_sssl = QtWidgets.QFormLayout(g_sssl)
    g_sall = QtWidgets.QGroupBox("All classes")
    f_sall = QtWidgets.QFormLayout(g_sall)
    for g in (g_snfs, g_sssl, g_sall):
        st.addWidget(g)
    sp_conf = {}
    for k, fl in (("nfs_adult", f_snfs), ("nfs_pup", f_snfs), ("ssl_adult", f_sssl), ("ssl_pup", f_sssl)):
        sp_conf[k] = dspin(0.05, 0.95, 0.05, 2, o["conf_" + k])
        sp_conf[k].setToolTip("A find of the model counts if its confidence is at least this.")
        fl.addRow("%s - confidence threshold:" % ("Adults" if k.endswith("adult") else "Pups"), sp_conf[k])

    form = QtWidgets.QFormLayout()
    top.addLayout(form)
    ed_dir = QtWidgets.QLineEdit(o["models_dir"]); bt_dir = QtWidgets.QPushButton("…")
    row = QtWidgets.QHBoxLayout(); row.addWidget(ed_dir); row.addWidget(bt_dir)
    form.addRow("Models folder:", row)

    g_cls = QtWidgets.QGroupBox("Classes (thresholds, factors and sea lion age groups: tab Settings)")
    grid = QtWidgets.QGridLayout(g_cls)
    chosen = set(k.strip() for k in str(o["classes"]).split(","))
    cb_cls, lb_model = {}, {}
    for i, k in enumerate(auc.SPECIES_KEYS):
        cb = QtWidgets.QCheckBox(auc.LABEL[k])
        cb.setChecked(k in chosen)
        lb_m = QtWidgets.QLabel()
        lb_m.setWordWrap(True)
        grid.addWidget(cb, i, 0); grid.addWidget(lb_m, i, 1)
        cb_cls[k], lb_model[k] = cb, lb_m
    # sea lion age groups are made around the pups: said here, where the classes are ticked
    lb_cls_ssl = QtWidgets.QLabel(); lb_cls_ssl.setWordWrap(True); lb_cls_ssl.setVisible(False)
    grid.addWidget(lb_cls_ssl, len(auc.SPECIES_KEYS), 0, 1, 2)
    grid.setColumnStretch(1, 1)
    top.addWidget(g_cls)

    def date_edit(mmdd):
        d = QtWidgets.QDateEdit()
        d.setLocale(QtCore.QLocale(QtCore.QLocale.English, QtCore.QLocale.UnitedStates))   # month names in English
        d.setDisplayFormat("d MMMM")
        mm, dd = (int(v) for v in str(mmdd).split("-"))
        d.setDate(QtCore.QDate(2026, mm, dd))
        return d

    from auc_core.harems import HAREM_MODEL, harem_model_meta, harem_period
    g_rk = QtWidgets.QGroupBox("Fur seal adults: rookery (where the harems are)")
    f_rk = QtWidgets.QFormLayout(g_rk)
    cmb_rk = QtWidgets.QComboBox()
    cmb_rk.setToolTip(
        "Where the harems are. Inside, fur seal adults are split into bulls and females; outside, into bachelors\n"
        "and juveniles (tab Settings).\n"
        "Find the harem spots with the model: the model %s outlines the harems on the orthomosaic (10 cm/px)\n"
        "and saves them as the layer %s. Edit the spots by hand if needed (move vertices, delete or\n"
        "draw polygons in that layer) and choose the layer here next time: then the model does not run again.\n"
        "Or a polygon or layer drawn by hand, like Rookery.\n"
        "Chosen by default: the newest harem spots layer, else a polygon named Rookery, else the model."
        % (HAREM_MODEL, HAREM_LAYER))
    cmb_rk.addItem("None - do not split fur seal adults", "")
    cmb_rk.addItem("Find the harem spots with the model (%s)" % HAREM_MODEL, HAREM_CHOICE)
    hlayers = harem_layers(chunk)
    for cid, lab, n in hlayers:
        cmb_rk.addItem("Harem spots layer: %s - %d polygon%s, as edited" % (lab, n, "" if n == 1 else "s"), cid)
    choices = polygon_choices(chunk, skip_layer=HAREM_LAYER)
    for cid, text, _ in choices:
        cmb_rk.addItem(text, cid)
    rk_default = [c for c in choices if c[2]]
    if hlayers:
        cmb_rk.setCurrentIndex(cmb_rk.findData(hlayers[0][0]))
    elif rk_default:
        cmb_rk.setCurrentIndex(cmb_rk.findData(rk_default[0][0]))
    elif harem_model_meta(o["models_dir"]):
        cmb_rk.setCurrentIndex(1)
    f_rk.addRow("Rookery:", cmb_rk)
    sp_hc = dspin(0.01, 0.9, 0.01, 2, o["nfs_harem_conf"])
    sp_hc.setToolTip("A spot of the harem model counts if its confidence is at least this. Large July spots get a\n"
                     "low confidence: at 0.3 half of their area was lost; 0.05 matched the training spots best.")
    f_snfs.addRow("Harem spots (model) - confidence threshold:", sp_hc)
    sp_hg = dspin(0.0, 20.0, 0.5, 1, o["nfs_harem_grow_m"])
    sp_hg.setSuffix(" m")
    sp_hg.setSpecialValueText("off")
    sp_hg.setToolTip("The spots found by the model are grown outwards by this before the split (0 = as found).")
    f_snfs.addRow("Harem spots (model) - grow outwards by:", sp_hg)
    sp_hn = QtWidgets.QSpinBox()
    sp_hn.setRange(0, 20)
    sp_hn.setValue(int(o["nfs_harem_min_adults"]))
    sp_hn.setSpecialValueText("off")
    sp_hn.setToolTip("A harem is not one animal: a spot of the model with fewer fur seal adults inside (by their\n"
                     "centres) is dropped. Fur seal harems may have no pups, so only adults count.")
    f_snfs.addRow("Harem spots (model) - at least this many fur seal adults:", sp_hn)
    sp_hi = QtWidgets.QSpinBox()
    sp_hi.setRange(0, 100)
    sp_hi.setSingleStep(5)
    sp_hi.setSuffix(" % of its area")
    sp_hi.setValue(int(o["nfs_harem_in_ssl_pct"]))
    sp_hi.setSpecialValueText("off")
    sp_hi.setToolTip("No fur seal harem inside a sea lion harem, though the two may overlap: a spot of the model\n"
                     "with more than this share of its area inside the sea lion harems (layer AUC SSL harems) is\n"
                     "dropped; one that overlaps them less is kept whole. The sea lion harems are outlined when\n"
                     "the sea lion adults and pups are counted and split, before the harems break up.")
    f_snfs.addRow("Harem spots (model) - dropped if inside sea lion harems more than:", sp_hi)
    ed_hu = date_edit(o["nfs_harem_until"])
    ed_hu.setToolTip("Fur seal harems last until this day: on later surveys the model does not look for harem\n"
                     "spots and fur seal adults are not split (a polygon or layer chosen by hand is still used).")
    f_snfs.addRow("Harem spots (model) - fur seal harems until:", ed_hu)
    cmb_nm = QtWidgets.QComboBox()
    nmodel = auc.load_group_model(o["models_dir"], NFS_MORPH_MODEL)
    nv = (nmodel or {}).get("leave_one_survey_out") or {}
    nn = (nmodel or {}).get("now") or {}
    cmb_nm.addItem("Body outline morphometry and placement (model fitted on the observer's counts)", "morph")
    cmb_nm.addItem("Body area thresholds (below)", "area")
    cmb_nm.setCurrentIndex(1 if o.get("nfs_method") == "area" or not nmodel else 0)
    cmb_nm.model().item(0).setEnabled(bool(nmodel))
    cmb_nm.setToolTip(
        "Morphometry: size = length^0.8 x largest width^1.2 of the body outline, relative to the fur seals in the\n"
        "rookery: inside - TF bulls from %s x, the rest F; outside - bull-sized from %s x are TF (territorial bulls,\n"
        "the observer's TN) when alone by the rookery edge (the two rows below), else AN; the smaller ones Bch.\n"
        "Fitted on the observer's points lying inside the model outlines of 9 surveys (models/%s.json); each\n"
        "survey predicted by a rule fitted on the others: macro-F1 %s, count error %s; the area thresholds %s and %s.\n"
        "Area thresholds: bulls / females inside the rookery, bachelors / juveniles outside, by body area."
        % ((nmodel or {}).get("bull_inside", "-"), (nmodel or {}).get("bull_outside", "-"), NFS_MORPH_MODEL,
           nv.get("macro_f1", "-"), nv.get("count_error", "-"), nn.get("macro_f1", "-"), nn.get("count_error", "-")))
    f_snfs.addRow("Groups by:", cmb_nm)
    sp_te = dspin(0.0, 50.0, 0.5, 1, o["nfs_tn_edge_m"])
    sp_te.setSuffix(" m")
    sp_te.setSpecialValueText("off")
    sp_te.setToolTip("A bull-sized fur seal outside the rookery is a territorial bull (TF; the observer's TN) if the\n"
                     "rookery edge is closer than this and nobody lies next to it (below). The observer's TN lie 4.1 m\n"
                     "from the edge (median), AN 21 m and Bch 31 m. 0 = off: all bull-sized ones outside are AN.")
    f_snfs.addRow("Morphometry: bull outside is TF if the rookery edge is closer than:", sp_te)
    sp_ta = dspin(0.0, 10.0, 0.5, 1, o["nfs_tn_alone_m"])
    sp_ta.setSuffix(" m")
    sp_ta.setToolTip("... and no other fur seal adult lies closer than this. The observer's TN have the nearest\n"
                     "fur seal 3.1 m away (median), AN 1.2 m, Bch 0.7 m.")
    f_snfs.addRow("Morphometry: ... and no fur seal closer than:", sp_ta)
    sp_bull = dspin(1.2, 5.0, 0.1, 1, o["bull_factor"])
    sp_bull.setSuffix(" x median")
    sp_bull.setToolTip("Body area seen from above (from the model mask), compared with the median area of the\n"
                       "fur seals inside the rookery polygon (mostly females). Bulls are 2.5-4 times larger.\n"
                       "The threshold in m2 is shown in the results; every point keeps body_len_m and area_m2.")
    f_snfs.addRow("Inside the rookery - bull if body area from:", sp_bull)
    sp_bach = dspin(1.0, 5.0, 0.1, 1, o["bachelor_factor"])
    sp_bach.setSuffix(" x median")
    sp_bach.setToolTip("Outside the rookery: bachelor if the body area is at least this many times the median in the\n"
                       "rookery, otherwise juvenile. Outside there are usually two groups: female-sized animals\n"
                       "(~1-1.4 x) and bull-sized ones (~3 x).")
    f_snfs.addRow("Outside - bachelor if body area from:", sp_bach)
    lb_rk = QtWidgets.QLabel(); lb_rk.setWordWrap(True)
    f_rk.addRow(lb_rk)
    top.addWidget(g_rk)

    # sea lion age groups: in tab Settings, group Steller sea lion (after the confidence thresholds)
    f_ssl = f_sssl
    cb_ssl = QtWidgets.QCheckBox("Split adults into age groups: TF harem bulls, TN territorial bulls without "
                                 "females, F females, AN non-harem bulls, SA subadult males, J juveniles "
                                 "(only when the pups are counted too)")
    cb_ssl.setChecked(o["ssl_split"])
    cb_ssl.setToolTip("Harems are where the pups are: a sea lion adult close to found pups is in a harem. The body\n"
                      "outline (from the model mask) is compared with the adults next to pups (mostly females).\n"
                      "Needs both sea lion classes, adult and pup, ticked in tab Count.\n"
                      "Fitted on the observer's full counts of 15 surveys of 2026 and checked on 7 others.")
    f_ssl.addRow(cb_ssl)
    cmb_sm = QtWidgets.QComboBox()
    smodel = auc.load_group_model(o["models_dir"], SSL_MORPH_MODEL)
    sv = (smodel or {}).get("validation") or {}
    cmb_sm.addItem("Body outline morphometry and placement (model fitted on the observer's counts)", "morph")
    cmb_sm.addItem("Body area thresholds (below)", "area")
    cmb_sm.setCurrentIndex(1 if o.get("ssl_method") == "area" or not smodel else 0)
    cmb_sm.model().item(0).setEnabled(bool(smodel))
    cmb_sm.setToolTip(
        "Morphometry: length, widths and shape of the body outline relative to the adults next to the pups, and the\n"
        "placement around pups and adults; a softmax fitted on the observer's points lying inside the model outlines\n"
        "of 15 surveys (models/%s.json). On 7 other surveys: macro-F1 %s, count error %s; the area thresholds\n"
        "0.666 and 0.170. Then the two rules below: TF next to the harem females, a J touching a pup is F.\n"
        "Area thresholds: harems by the pups and the body area vs the median, with the values below."
        % (SSL_MORPH_MODEL, sv.get("macro_f1", "-"), sv.get("count_error", "-")))
    f_ssl.addRow("Groups by:", cmb_sm)
    # the survey date (season) comes from the project itself: its photos, else its name; nothing to choose here
    day0, day_src = survey_date(chunk, Metashape.app.document.path or "")
    lb_ssl = QtWidgets.QLabel(); lb_ssl.setWordWrap(True)
    f_ssl.addRow(lb_ssl)
    sp_hk = QtWidgets.QSpinBox()
    sp_hk.setRange(1, 20)
    sp_hk.setValue(int(o["ssl_harem_pups"]))
    sp_hk.setToolTip("An adult is in a harem if at least this many pups lie closer than the distance below.\n"
                     "2 is better than 1: the pup model finds some false pups among the bachelors.")
    sp_hm = dspin(1.0, 30.0, 0.5, 1, o["ssl_harem_m"])
    sp_hm.setSuffix(" m")
    sp_hm.setToolTip("The observer's females lie 0.9 m from the nearest pup (median), juveniles 1.5 m, harem bulls\n"
                     "2.1 m; non-harem bulls and subadult males about 18 m in June, 10 m in July.\n"
                     "The median body area M is taken over the adults with a pup closer than this.")
    def row_visible(form, field, on):
        """Show or hide a row of a form: its label and its field (a widget, or a layout of widgets)."""
        lab = form.labelForField(field)
        if lab is not None:
            lab.setVisible(on)
        if isinstance(field, QtWidgets.QLayout):
            for i in range(field.count()):
                w = field.itemAt(i).widget()
                if w is not None:
                    w.setVisible(on)
        else:
            field.setVisible(on)
    area_rows = []      # the rows of the area thresholds: at the end of the group, shown only for that rule
    row_hk = QtWidgets.QHBoxLayout()
    row_hk.addWidget(sp_hk); row_hk.addWidget(QtWidgets.QLabel("pups closer than")); row_hk.addWidget(sp_hm)
    row_hk.addStretch(1)
    area_rows.append(("Harem - at least:", row_hk))
    sp_sb = dspin(1.1, 5.0, 0.05, 2, o["ssl_bull_factor"])
    sp_sb.setSuffix(" x median")
    sp_sb.setToolTip("Harem bulls: body area at least this many times the median M (the observer's TF 1.6-3.0 x,\n"
                     "females 0.8-1.3 x).")
    area_rows.append(("In harems - bull if body area from:", sp_sb))
    sp_sj = dspin(0.0, 1.0, 0.05, 2, o["ssl_juvenile_factor"])
    sp_sj.setSuffix(" x median")
    sp_sj.setSpecialValueText("off - all females")
    sp_sj.setToolTip("Juveniles lie next to their mothers in the harems; they are smaller than the females\n"
                     "(body area about 0.5-0.8 x the median, females 0.8-1.2 x). 0 = all the small ones are females.")
    area_rows.append(("In harems - juvenile if body area below:", sp_sj))
    sp_so = dspin(1.0, 5.0, 0.05, 2, o["ssl_outside_factor"])
    sp_so.setSuffix(" x median")
    sp_so.setToolTip("Outside the harems: non-harem bulls AN (the observer's AN 1.4-2.8 x the median), subadult\n"
                     "males SA (0.8-1.7 x) and juveniles J.")
    area_rows.append(("Outside harems - bull (AN) if body area from:", sp_so))
    sp_sa = dspin(0.0, 3.0, 0.05, 2, o["ssl_subadult_factor"])
    sp_sa.setSuffix(" x median")
    sp_sa.setSpecialValueText("off - all juveniles")
    sp_sa.setToolTip("Outside the harems a sea lion smaller than a bull is a subadult male (SA) if its body area is at\n"
                     "least this, else a juvenile (J). The observer's SA 1.1-1.2 x the median, J 0.66-0.69 x; 0.75 x\n"
                     "fits their counts best (the distance to the pups adds nothing). In the harems SA cannot be\n"
                     "told from females. 0 = no SA, all juveniles.")
    area_rows.append(("Outside harems - subadult male (SA) if body area from:", sp_sa))
    sp_fm = dspin(0.0, 30.0, 0.5, 1, o["ssl_female_m"])
    sp_fm.setSuffix(" m")
    sp_fm.setSpecialValueText("off")
    sp_fm.setToolTip("A bull outside the harems (TN or AN; by area: from the AN size of the area rule) is a harem bull (TF) if a\n"
                     "harem female lies closer than this. The observer's TF lie 1.9 m from the nearest F (median),\n"
                     "94% closer than 4.5 m; TN and AN (7 and 16 m) 94% farther. 0 = off.")
    f_sssl.addRow("Bull outside harems is TF if a harem female is closer than:", sp_fm)
    sp_pt = dspin(0.0, 1.0, 0.01, 2, o["ssl_pup_touch_m"])
    sp_pt.setSuffix(" m")
    sp_pt.setSpecialValueText("off")
    sp_pt.setToolTip("A juvenile (J) touching a pup is its mother - a female (F): the gap between their mask outlines\n"
                     "is at most this. 0.05 m is about one mask pixel - touching. On the 22 surveys of 2026 the\n"
                     "observer marked more of such animals J than F (103 / 68), and more so with a wider gap:\n"
                     "keep it short. 0 = off.")
    f_sssl.addRow("Juvenile touching a pup is F - mask outlines closer than:", sp_pt)
    # the harem period (morphometry only): the harem outline grows by the touching seals; the buffer around it
    sp_ht = dspin(0.0, 1.0, 0.05, 2, o["ssl_harem_touch_m"])
    sp_ht.setSuffix(" m")
    sp_ht.setSpecialValueText("off")
    sp_ht.setToolTip("Harem period (before 'Harems break up from'): a harem is the pups and the females and juveniles\n"
                     "around them. A seal whose mask outline is closer than this to the outline of a harem animal joins\n"
                     "the harem (one step): inside a harem only TF, F and J. On the 12 surveys of June 2026 0.1 m\n"
                     "joined 665 adults and changed the scores little (validation macro-F1 0.716 against 0.717).\n"
                     "0 = off.")
    f_sssl.addRow("Harem period - a seal touching a harem joins it - outlines closer than:", sp_ht)
    sp_hb = dspin(0.0, 10.0, 0.5, 1, o["ssl_harem_buffer_m"])
    sp_hb.setSuffix(" m")
    sp_hb.setSpecialValueText("off")
    sp_hb.setToolTip("Harem period: outside the harems there are no females, but a subadult male (SA) closer than this\n"
                     "to a harem outline is a female (F) - the buffer around the harem (layer AUC SSL harem buffer).\n"
                     "On the 12 surveys of June 2026, 2 m made 613 SA females; the observer called 336 of them SA and\n"
                     "239 F, and the validation scores fell (macro-F1 0.705 against 0.716, count error 0.171 against\n"
                     "0.154; SA 1526 against the observer's 1862). 0 = off.")
    f_sssl.addRow("Harem period - SA closer than this to a harem is F (buffer):", sp_hb)
    sp_st = dspin(1.1, 5.0, 0.05, 2, o["ssl_territory_factor"])
    sp_st.setSuffix(" x median")
    sp_st.setToolTip("A territorial bull without females (TN) is a large sea lion: body area at least this many times\n"
                     "the median (the observer's TN 1.5-3.0 x, 2.3-2.45 x median).")
    area_rows.append(("Territorial bull - body area from:", sp_st))
    sp_tm = dspin(0.0, 20.0, 0.5, 1, o["ssl_territory_m"])
    sp_tm.setSuffix(" m")
    sp_tm.setSpecialValueText("off")
    sp_tm.setToolTip("A territorial bull without females (TN) has no other sea lion (pups aside) closer than this -\n"
                     "its territory. The observer's TN have the nearest other adult at 5.7-5.9 m (median), the\n"
                     "other groups at 0.8-3.2 m. 0 = off.")
    area_rows.append(("Territorial bull - nobody (but pups) closer than:", sp_tm))
    sp_tp = dspin(0.0, 100.0, 1.0, 0, o["ssl_territory_pup_m"])
    sp_tp.setSuffix(" m")
    sp_tp.setSpecialValueText("anywhere")
    sp_tp.setToolTip("A lone large sea lion counts as territorial only if a pup is closer than this. 0 = anywhere\n"
                     "(the best fit to the observer's counts).")
    area_rows.append(("Territorial bull - a pup closer than:", sp_tp))

    ed_brk = date_edit(o["ssl_breakup_from"])
    ed_brk.setToolTip("From this day the harems break up and the pups scatter: the age groups are made, with a\n"
                      "warning that they are not exact.")
    f_sssl.addRow("Harems break up from:", ed_brk)
    ed_late = date_edit(o["ssl_nosplit_from"])
    ed_late.setToolTip("From this day sea lion adults are counted as one class: the model cannot tell the age\n"
                       "groups once the harems are gone.")
    f_sssl.addRow("No age groups from:", ed_late)
    for lab_, w_ in area_rows:
        f_sssl.addRow(lab_, w_)

    form2 = QtWidgets.QFormLayout()
    top.addLayout(form2)
    sp_gsd = dspin(1, 100, 0.5, 1, o["tile_gsd_mm"])
    sp_gsd.setToolTip("Pixel size of the AUC training tiles (1024 x 1024). The orthomosaic is resampled so that\n"
                      "the animals have the size the models were trained on. A model .json with \"tile_gsd_mm\"\n"
                      "overrides this value for that model.")
    f_sall.addRow("Training tiles GSD, mm/px:", sp_gsd)
    sp_cross = dspin(0, 0.95, 0.05, 2, o["cross_iou"])
    sp_cross.setSpecialValueText("off")
    sp_cross.setToolTip("Every class has its own model, so one animal can be found by two of them (e.g. a sea lion\n"
                        "pup and a fur seal). Above this box overlap (IoU) only the more confident class is kept.\n"
                        "A pup lying next to its mother overlaps much less. 0 = off.")
    f_sall.addRow("Same animal in two classes, IoU:", sp_cross)
    sp_pn = dspin(0.0, 5.0, 0.25, 2, o["pup_ssl_near_m"])
    sp_pn.setSuffix(" m")
    sp_pn.setSpecialValueText("off")
    sp_pn.setToolTip("A pup next to sea lions is a sea lion pup: a fur seal pup whose nearest adult is a sea lion\n"
                     "closer than this is counted as a sea lion pup. On the observer's 2026 counts, at 1 m: 40 % of\n"
                     "the sea lion pups taken only by the fur seal pup model, and 0.5 % of the fur seal pups;\n"
                     "at 1.5 m: 49 % and 1.3 %. Needs both pup classes ticked.")
    f_sall.addRow("Fur seal pup next to a sea lion is a sea lion pup, within:", sp_pn)
    sp_po = QtWidgets.QSpinBox()
    sp_po.setRange(0, 100)
    sp_po.setSingleStep(5)
    sp_po.setSuffix(" % of the smaller")
    sp_po.setValue(int(o["pup_same_pct"]))
    sp_po.setSpecialValueText("off")
    sp_po.setToolTip("A fur seal pup whose mask outline overlaps a found sea lion pup by more than this is the\n"
                     "same animal with two points: the fur seal pup point is dropped. On the observer's 2026 counts\n"
                     "389 of 399 such pups were sea lion pups and none of 126 on the fur seal pup count was a fur\n"
                     "seal pup; almost no pair overlapped by 5-30 %. Needs both pup classes ticked. Off: such a pup\n"
                     "may be counted twice (the one-point rule below still takes the pairs above its share).")
    f_sall.addRow("Fur seal pup on a sea lion pup is dropped, outlines overlapping more than:", sp_po)
    sp_oa = QtWidgets.QSpinBox()
    sp_oa.setRange(0, 100)
    sp_oa.setSingleStep(5)
    sp_oa.setSuffix(" % of the smaller")
    sp_oa.setValue(int(o["one_animal_pct"]))
    sp_oa.setSpecialValueText("off")
    sp_oa.setToolTip("One animal - one point. After all the other merges, two points of any classes whose mask\n"
                     "outlines overlap by more than this are one animal:\n"
                     "- a pup and an adult: a pup lying on an adult (covering no more than this of the adult outline,\n"
                     "  the adult point at least half as confident as the pup point) keeps both points; otherwise a\n"
                     "  pup-sized pup outline (up to %.1f x the median pup of the count) keeps the pup point, a larger\n"
                     "  one (a young seal the pup model took too) keeps the adult point;\n"
                     "- any other two: the more confident point is kept.\n"
                     "On the 24 July 2026 count: 1588 of 48339 points dropped, the fur seal pup precision against\n"
                     "the observer rose from 0.889 to 0.919 at the same recall; on the June adult counts in hexagons\n"
                     "the fur seal adult F1 rose from 0.935 to 0.945." % auc.PUP_TOO_BIG)
    f_sall.addRow("One animal - one point: two points are one animal, outlines overlapping more than:", sp_oa)
    sl_win = QtWidgets.QSlider(QtCore.Qt.Horizontal)
    sl_win.setRange(25, 100)
    sl_win.setSingleStep(5)
    sl_win.setPageStep(10)
    sl_win.setTickInterval(25)
    sl_win.setTickPosition(QtWidgets.QSlider.TicksBelow)
    sl_win.setValue(int(o["window_pct"]))
    sl_win.setToolTip("Part of the model input filled with the orthomosaic; the rest is padded grey.\n"
                      "A model returns at most 1000 (fur seals) / 500 (sea lions) animals per window: in very dense\n"
                      "colonies a full window can hold more, and the extra animals are lost. A smaller window\n"
                      "holds fewer animals; the scale is the same, but counting is slower (about (100/%)^2 times).")
    lb_win = QtWidgets.QLabel(); lb_win.setWordWrap(True)
    w_row = QtWidgets.QVBoxLayout(); w_row.addWidget(sl_win); w_row.addWidget(lb_win)
    f_sall.addRow("Prediction window:", w_row)
    cmb_dev = QtWidgets.QComboBox()
    ver, prov = auc.ort_info()
    has = dict({k: v in prov for k, v in auc.pipeline.PROVIDER.items()}, auto=True, cpu=True)
    devs = [d for d in DEVICES if d[0] != "openvino" or has["openvino"]]    # install_metashape.bat does not
    for key, text in devs:                                                  # offer OpenVINO (not checked yet)
        cmb_dev.addItem(text + ("" if has[key] else "  - not installed"), key)
    keys = [d[0] for d in devs]
    cmb_dev.setCurrentIndex(keys.index(o["device"]) if o["device"] in keys else 0)
    form2.addRow("Device:", cmb_dev)
    lb_dev = QtWidgets.QLabel(); lb_dev.setWordWrap(True)
    form2.addRow(lb_dev)
    cmb_gpu = QtWidgets.QComboBox()
    cmb_gpu.setToolTip("CUDA numbers only the NVIDIA GPUs: on a laptop the NVIDIA GPU is 0 here, although the\n"
                       "Windows Task Manager shows it as GPU 1 (GPU 0 there is the integrated one).\n"
                       "DirectML numbers every DirectX GPU; Auto takes the one with the most own memory\n"
                       "(the discrete GPU of a laptop, not the integrated one).\n"
                       "OpenVINO: GPU = the Intel GPU (GPU.0 integrated, GPU.1 a discrete Arc), NPU = the AI\n"
                       "accelerator of Core Ultra processors (not faster here than the CPU), CPU.")
    form2.addRow("GPU:", cmb_gpu)
    try:
        gpu_sel = {"id": int(o["gpu_id"]), "ov": str(o["ov_device"] or "")}
    except (TypeError, ValueError):
        gpu_sel = {"id": -1, "ov": ""}
    cuda_list = auc.cuda_gpus() if has["cuda"] else []
    dml_list = auc.devices.dml_adapters() if has["dml"] else []
    ov_list = auc.devices.openvino_devices() if has["openvino"] else []

    def gpu_device(dev):
        dev = auc.resolve_device(dev)
        return dev if has.get(dev) else "cpu"

    def fill_gpus(dev):
        dev = gpu_device(dev)
        cmb_gpu.blockSignals(True)
        cmb_gpu.clear()
        if dev == "cuda":
            gl = cuda_list or [(0, "NVIDIA GPU")]
            cmb_gpu.addItem("Auto - %d %s" % gl[0], -1)
            for i, name in gl:
                cmb_gpu.addItem("%d - %s" % (i, name), i)
            want = gpu_sel["id"]
        elif dev == "dml":
            best = auc.devices.best_dml_adapter()
            names = {a[0]: auc.devices.adapter_text(a) for a in dml_list}
            cmb_gpu.addItem("Auto - %s" % names.get(best, "adapter %d" % best), -1)
            for a in dml_list or [(0, "DirectX adapter 0", 0, "")]:
                cmb_gpu.addItem("%d - %s" % (a[0], names.get(a[0], a[1])), a[0])
            want = gpu_sel["id"]
        elif dev == "openvino":
            best = auc.devices.best_openvino_device()
            full = dict(ov_list)
            cmb_gpu.addItem("Auto - %s %s" % (best, full.get(best, "")), "")
            for name, fn in ov_list:
                cmb_gpu.addItem("%s - %s" % (name, fn), name)
            want = gpu_sel["ov"]
        else:
            cmb_gpu.addItem("- (CPU)", None)
            want = None
        ids = [cmb_gpu.itemData(i) for i in range(cmb_gpu.count())]
        cmb_gpu.setCurrentIndex(ids.index(want) if want in ids else 0)
        cmb_gpu.setEnabled(cmb_gpu.count() > 2)
        cmb_gpu.blockSignals(False)

    def gpu_changed(*_):
        d, dev = cmb_gpu.currentData(), gpu_device(cmb_dev.currentData())
        if dev == "openvino":
            gpu_sel["ov"] = str(d or "")
        elif dev in ("cuda", "dml"):
            gpu_sel["id"] = int(d if d is not None else -1)
    cmb_gpu.currentIndexChanged.connect(gpu_changed)
    sp_thr = QtWidgets.QSpinBox(); sp_thr.setRange(0, 256); sp_thr.setValue(o["threads"])
    sp_thr.setSpecialValueText("all cores")
    f_sall.addRow("CPU threads:", sp_thr)
    bt_def = QtWidgets.QPushButton("Restore defaults")
    bt_def.setToolTip("Every value of this tab back to the plugin's default")
    row_def = QtWidgets.QHBoxLayout(); row_def.addStretch(1); row_def.addWidget(bt_def)
    st.addLayout(row_def)
    st.addStretch(1)
    cb_sel = QtWidgets.QCheckBox("only inside selected polygons"); cb_sel.setChecked(o["only_selected"])
    form2.addRow(cb_sel)
    cb_cond = QtWidgets.QCheckBox("check the survey conditions: shadows, fog / haze")
    cb_cond.setChecked(bool(o.get("check_conditions", True)))
    cb_cond.setToolTip("After the count, an overview of the orthomosaic (20 cm/px, one more export) is measured in 4 m\n"
                       "cells near the animals found. Shadow: a cell darker than 0.8 of the median of the cells with\n"
                       "animals and bluer (water left out). Fog / haze: a cell with animals whose brightness contrast\n"
                       "is below 0.08. On the 2026 surveys with the observer's counts AUC found 21% of the sea lion\n"
                       "pups and 73% of the adults in shadows (71% and 97% elsewhere; fur seals not fewer), and in\n"
                       "fog / haze about 10 points fewer pups and fur seal adults. Warning: 5% of the animals found in\n"
                       "shadows (only when sea lions are counted) or fog / haze in 20% of the cells with animals; the\n"
                       "result says so and the layers AUC shadows / AUC fog - haze outline those places. Every animal\n"
                       "gets its conditions in animals.csv.")
    form2.addRow(cb_cond)

    # other projects of the working folder, counted with the same settings
    cur_psx = Metashape.app.document.path or ""
    work_dir = o["work_dir"] or (os.path.dirname(os.path.dirname(cur_psx)) if cur_psx else "")
    cb_batch = QtWidgets.QCheckBox("Also count in other projects of the working folder")
    cb_batch.setToolTip("Every ticked project is opened in the background, counted with these settings (classes,\n"
                        "thresholds, rookery, device) and saved with the new layers; results go to its own\n"
                        "<project>_auc folder. The rookery polygon is found by the same name in every project\n"
                        "(else the polygon or layer named like Rookery); a harem spots layer - the project's own\n"
                        "newest one, else the model finds the spots there. \"Only inside selected polygons\" applies\n"
                        "to the open project only. The open project is not saved, as before.")
    top.addWidget(cb_batch)
    g_batch = QtWidgets.QGroupBox("Projects")
    vb = QtWidgets.QVBoxLayout(g_batch)
    ed_work = QtWidgets.QLineEdit(work_dir); bt_work = QtWidgets.QPushButton("…")
    row_w = QtWidgets.QHBoxLayout()
    row_w.addWidget(QtWidgets.QLabel("Working folder:")); row_w.addWidget(ed_work, 1); row_w.addWidget(bt_work)
    vb.addLayout(row_w)
    lst = QtWidgets.QListWidget()
    lst.setMinimumHeight(lst.fontMetrics().lineSpacing() * 12)
    vb.addWidget(lst)
    row_b = QtWidgets.QHBoxLayout()
    bt_all = QtWidgets.QPushButton("Select all"); bt_none = QtWidgets.QPushButton("Select none")
    lb_n = QtWidgets.QLabel()
    row_b.addWidget(bt_all); row_b.addWidget(bt_none); row_b.addStretch(1); row_b.addWidget(lb_n)
    vb.addLayout(row_b)
    g_batch.setVisible(False)
    top.addWidget(g_batch)
    lb = QtWidgets.QLabel(); lb.setWordWrap(True)
    top.addWidget(lb)
    top.addStretch(1)                                  # spare height below, not between the rows
    bottom = QtWidgets.QHBoxLayout()
    bt_reload = QtWidgets.QPushButton("Reload code")
    bt_reload.setToolTip("Re-read the plugin files after an update, without restarting Metashape")
    bt_hex = QtWidgets.QPushButton("Hexagons and count layers...")
    bt_hex.setToolTip("Random model hexagons and the point layers of the observer's manual count, for checking the\n"
                      "automatic count (the same as AUC/Create hexagons and count layers...)")
    bt_run = QtWidgets.QPushButton("Count")
    bt_run.setDefault(True)
    bt_close = QtWidgets.QPushButton("Close")
    bottom.addWidget(bt_reload); bottom.addWidget(bt_hex); bottom.addStretch(1)
    bottom.addWidget(bt_run); bottom.addWidget(bt_close)
    outer.addLayout(bottom)

    def qmd(ed):
        q = ed.date()
        return "%02d-%02d" % (q.month(), q.day())

    def nfs_adults():
        return cb_cls["nfs_adult"].isChecked() and cb_cls["nfs_adult"].isEnabled()

    def refresh(*_):
        d = ed_dir.text()
        try:
            ores = raster_res_m(chunk.orthomosaic)
        except Exception:
            ores = None
        for k in auc.SPECIES_KEYS:
            m, s = auc.model_status(d, k)
            if m is None:
                lb_model[k].setText("<span style='color:#b00'>%s</span>" % s)
                cb_cls[k].setChecked(False)        # no model: shown unticked, not counted
                cb_cls[k].setEnabled(False)
                continue
            cb_cls[k].setEnabled(True)
            gsd = float(m["tile_gsd_mm"]) if m.get("tile_gsd_mm") else sp_gsd.value()
            r = gsd * float(m.get("train_tile_px", 1024)) / float(m.get("train_imgsz", 640)) / float(
                m.get("infer_zoom") or 1.0)
            lb_model[k].setText("%s; at %.1f mm/px%s" % (s, r, " (ortho x%.2f)" % (r / (ores * 1000)) if ores else ""))
        pct = sl_win.value()
        parts = []
        for k in auc.SPECIES_KEYS:
            m, _ = auc.model_status(d, k)
            if m is None or not cb_cls[k].isChecked():
                continue
            gsd = float(m["tile_gsd_mm"]) if m.get("tile_gsd_mm") else sp_gsd.value()
            r = gsd * float(m.get("train_tile_px", 1024)) / float(m.get("train_imgsz", 640)) / 1000.0 / float(
                m.get("infer_zoom") or 1.0)
            W = int(m.get("infer_imgsz", 1280))
            S = max(256, min(W, int(round(W * pct / 100.0 / 32.0)) * 32))
            parts.append("%s %d px = %.1f m" % (auc.LABEL[k], S, S * r))
        slow = (100.0 / pct) ** 2
        lb_win.setText("%d%%: %s%s" % (pct, "; ".join(parts) or "-",
                                       "" if pct >= 100 else " - about %.1f times slower" % slow))
        dev = cmb_dev.currentData()
        lb_dev.setText("onnxruntime %s: %s.%s" % (
            ver or "not installed", ", ".join(p.replace("ExecutionProvider", "") for p in prov) or "-",
            "" if has.get(dev, True) else "\nThis GPU runtime is not installed: close Metashape, run "
                                          "install_metashape.bat and choose it. Until then - CPU."))
        fill_gpus(dev)
        lb.setText("Orthomosaic %.1f mm/px (chunk %s)." % (ores * 1000, chunk.label) if ores else "")
        both = all(cb_cls[k].isChecked() and cb_cls[k].isEnabled() for k in ("ssl_adult", "ssl_pup"))
        cb_ssl.setEnabled(both)
        cmb_sm.setEnabled(both and cb_ssl.isChecked())
        # only the rows of the chosen way of making the groups are shown
        for w in (sp_bull, sp_bach):
            row_visible(f_snfs, w, cmb_nm.currentData() == "area")
        for w in (sp_te, sp_ta):
            row_visible(f_snfs, w, cmb_nm.currentData() == "morph")
        area_rule = cmb_sm.currentData() == "area"
        for w in (row_hk, sp_sb, sp_sj, sp_so, sp_sa, sp_st, sp_tm, sp_tp):
            row_visible(f_sssl, w, area_rule)
        for w in (sp_ht, sp_hb):            # the harem outlines: morphometry only
            row_visible(f_sssl, w, not area_rule)
        warn ="<span style='color:#b04000'>%s</span>"
        adults_only = (cb_cls["ssl_adult"].isChecked() and cb_cls["ssl_adult"].isEnabled()
                       and not (cb_cls["ssl_pup"].isChecked() and cb_cls["ssl_pup"].isEnabled()))
        lb_cls_ssl.setVisible(adults_only and cb_ssl.isChecked())
        lb_cls_ssl.setText(warn % ("Sea lion age groups (TF, TN, F, AN, SA, J) are made around the pups: without %s "
                                   "the sea lion adults are counted as one class, not split into groups."
                                   % ("Steller sea lion pup ticked" if cb_cls["ssl_pup"].isEnabled()
                                      else "the sea lion pup model")))
        if not both:
            miss = ["%s (%s)" % (auc.LABEL[k], "no model file" if not cb_cls[k].isEnabled() else "not ticked")
                    for k in ("ssl_adult", "ssl_pup") if not (cb_cls[k].isChecked() and cb_cls[k].isEnabled())]
            lb_ssl.setText("<span style='color:#777'>Needs both sea lion classes ticked in tab Count, adult and "
                           "pup. Missing: %s.</span>" % ", ".join(miss))
        elif not cb_ssl.isChecked():
            lb_ssl.setText("Sea lion adults will not be split.")
        else:
            note = _season_note(auc.ssl_season(day0, qmd(ed_brk), qmd(ed_late)), day0, qmd(ed_brk), qmd(ed_late))
            lb_ssl.setText(warn % note if note else
                           "Survey of %s (date from the %s): the harems are in place (before %s), the age groups are "
                           "made. %s"
                           % (day0.isoformat(), day_src, _md_text(qmd(ed_brk)),
                              "The thresholds in m2 are shown in the results." if area_rule else
                              "The groups come from the model %s.json; the harems are outlined by the pups and "
                              "the females around them (no SA in them, no F outside them). Only the two rules "
                              "below can be changed." % SSL_MORPH_MODEL))
        # the rookery polygon is only for fur seal adults: not shown (and not needed) when they are not counted
        g_rk.setVisible(nfs_adults())
        hmeta = harem_model_meta(d)
        cmb_rk.model().item(1).setEnabled(bool(hmeta))
        for w in (sp_hc, sp_hg, sp_hn, sp_hi, ed_hu):
            w.setEnabled(cmb_rk.currentData() == HAREM_CHOICE)
        how = ("by the body outline morphometry and the placement (tab Settings): TF bulls - in the rookery, and the "
               "lone ones by its edge (TN), F females, AN, Bch" if cmb_nm.currentData() == "morph" else
               "by body area (tab Settings): inside bulls and females, outside bachelors and juveniles")
        if not nfs_adults():
            lb_rk.setText("")
        elif cmb_rk.currentData() == HAREM_CHOICE:
            hp = harem_period(day0, qmd(ed_hu))
            chk = (hmeta or {}).get("whole_ortho_check") or {}
            if not hmeta:
                lb_rk.setText("<span style='color:#b00'>No %s.onnx in the models folder: choose a polygon.</span>"
                              % HAREM_MODEL)
            elif hp is False:
                lb_rk.setText("<span style='color:#b04000'>Survey of %s: fur seal harems last until %s (tab "
                              "Settings), so the model will not look for harem spots and fur seal adults will not "
                              "be split. Choose a polygon to split them anyway.</span>"
                              % (day0.isoformat(), _md_text(qmd(ed_hu))))
            else:
                lb_rk.setText(
                    "The model finds the harem spots on the orthomosaic at 10 cm/px (confidence from %.2f%s; on "
                    "other surveys it found %s%% of the spots' area, %s%% of what it found was right) and saves them "
                    "as the layer %s. Edit the spots by hand if needed and choose that layer here next time.%s%s "
                    "Fur seal adults are split against the spots %s.%s"
                    % (sp_hc.value(), ", grown by %.1f m" % sp_hg.value() if sp_hg.value() else "",
                       int(round(100 * chk.get("recall", 0))) if chk else "-",
                       int(round(100 * chk.get("precision", 0))) if chk else "-", HAREM_LAYER,
                       " No fur seal harem inside a sea lion harem (they may overlap): a spot with more than %d%% "
                       "of its area inside one is dropped." % sp_hi.value() if sp_hi.value() else "",
                       " A spot with fewer than %d fur seal adults is not a harem." % sp_hn.value()
                       if sp_hn.value() else "", how,
                       "" if hp else " <span style='color:#b04000'>Survey date not found: the spots are searched "
                                     "anyway.</span>"))
        elif cmb_rk.currentData() in [c[0] for c in hlayers]:
            lb_rk.setText("Fur seal adults split against the harem spots of this layer as they are now (found by the "
                          "model earlier, maybe edited by hand); the model does not run again. Split %s." % how)
        elif cmb_rk.currentData() and cmb_nm.currentData() == "morph":
            lb_rk.setText("Fur seal adults split by the body outline morphometry and the placement against this "
                          "polygon (tab Settings): TF bulls - in the rookery, and the lone ones by its edge (TN), F "
                          "females, AN, Bch.")
        elif cmb_rk.currentData():
            m, _ = auc.model_status(d, "nfs_adult")
            gm = auc.group_map50(m, sp_bull.value(), sp_bach.value())
            if gm:
                mtxt = ("<br>Mask mAP50 at these thresholds: bull %s, female %s; bachelor %s, juvenile %s."
                        % tuple("%.3f" % gm[k] if gm[k] is not None else "-"
                                for k in ("nfs_bull", "nfs_female", "nfs_bachelor", "nfs_juvenile")))
            else:
                mtxt = "<br>Mask mAP50 by group: not measured for this model (tools/eval_groups.py)."
            lb_rk.setText("Inside the polygon: bulls and females; outside: bachelors and juveniles - by body area "
                          "compared with the median of the fur seals in the rookery." + mtxt)
        else:
            lb_rk.setText("Fur seal adults will not be split.")

    def browse():
        dd = QtWidgets.QFileDialog.getExistingDirectory(dlg, "Models folder", ed_dir.text())
        if dd:
            ed_dir.setText(dd); refresh()

    def close_with(what):
        action["do"] = what
        dlg.accept() if what == "count" else dlg.reject()

    def project_items():
        return [lst.item(i) for i in range(lst.count()) if lst.item(i).flags() & QtCore.Qt.ItemIsUserCheckable]

    def checked_projects():
        return [(it.data(QtCore.Qt.UserRole + 1), it.data(QtCore.Qt.UserRole))
                for it in project_items() if it.checkState() == QtCore.Qt.Checked]

    def batch_count(*_):
        n = len(checked_projects())
        lb_n.setText("%d of %d projects selected" % (n, len(project_items())))
        bt_run.setText("Count in %d project%s" % (n, "" if n == 1 else "s") if cb_batch.isChecked() else "Count")

    def fill_projects(*_):
        lst.blockSignals(True)
        lst.clear()
        for name, psx in list_projects(ed_work.text().strip()):
            here = bool(cur_psx) and same_path(psx, cur_psx)
            base = os.path.basename(psx)
            other = os.path.splitext(base)[0].lower() != name.lower()
            it = QtWidgets.QListWidgetItem(name + ("   (%s)" % base if other else "") + ("   - open now" if here else ""))
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Unchecked)
            it.setData(QtCore.Qt.UserRole, psx)
            it.setData(QtCore.Qt.UserRole + 1, name)
            it.setToolTip(psx)
            lst.addItem(it)
        if not lst.count():
            it = QtWidgets.QListWidgetItem("No project folders (folders with a .psx) here")
            it.setFlags(QtCore.Qt.NoItemFlags)
            lst.addItem(it)
        lst.blockSignals(False)
        batch_count()

    def check_all(state):
        lst.blockSignals(True)
        for it in project_items():
            it.setCheckState(state)
        lst.blockSignals(False)
        batch_count()

    def toggle_batch(on):
        g_batch.setVisible(on)
        if on and not lst.count():
            fill_projects()
        batch_count()
        dlg.adjustSize()

    def browse_work():
        dd = QtWidgets.QFileDialog.getExistingDirectory(dlg, "Working folder", ed_work.text())
        if dd:
            ed_work.setText(dd)
            fill_projects()
    cb_batch.toggled.connect(toggle_batch)
    bt_work.clicked.connect(browse_work)
    ed_work.editingFinished.connect(fill_projects)
    lst.itemChanged.connect(batch_count)
    bt_all.clicked.connect(lambda: check_all(QtCore.Qt.Checked))
    bt_none.clicked.connect(lambda: check_all(QtCore.Qt.Unchecked))
    bt_dir.clicked.connect(browse)
    ed_dir.editingFinished.connect(refresh)
    sp_gsd.valueChanged.connect(refresh)
    cmb_dev.currentIndexChanged.connect(refresh)
    cmb_rk.currentIndexChanged.connect(refresh)
    sl_win.valueChanged.connect(refresh)
    sp_bull.valueChanged.connect(refresh)
    sp_bach.valueChanged.connect(refresh)
    cb_ssl.toggled.connect(refresh)
    cmb_sm.currentIndexChanged.connect(refresh)
    cmb_nm.currentIndexChanged.connect(refresh)
    for w in (ed_brk, ed_late, ed_hu):
        w.dateChanged.connect(refresh)
    sp_hc.valueChanged.connect(refresh)
    sp_hg.valueChanged.connect(refresh)
    sp_hn.valueChanged.connect(refresh)
    sp_hi.valueChanged.connect(refresh)
    for k in auc.SPECIES_KEYS:
        cb_cls[k].toggled.connect(refresh)

    def restore_defaults():
        d = dict(auc.DEFAULTS, **UI_DEFAULTS)
        for k in sp_conf:
            sp_conf[k].setValue(d["conf_" + k])
        for w, k in ((sp_bull, "bull_factor"), (sp_bach, "bachelor_factor"), (sp_hm, "ssl_harem_m"),
                     (sp_hk, "ssl_harem_pups"), (sp_st, "ssl_territory_factor"),
                     (sp_sb, "ssl_bull_factor"), (sp_sj, "ssl_juvenile_factor"), (sp_so, "ssl_outside_factor"),
                     (sp_sa, "ssl_subadult_factor"), (sp_fm, "ssl_female_m"), (sp_pt, "ssl_pup_touch_m"),
                     (sp_ht, "ssl_harem_touch_m"), (sp_hb, "ssl_harem_buffer_m"),
                     (sp_tm, "ssl_territory_m"), (sp_tp, "ssl_territory_pup_m"), (sp_gsd, "tile_gsd_mm"),
                     (sp_cross, "cross_iou"), (sp_pn, "pup_ssl_near_m"), (sp_po, "pup_same_pct"), (sp_oa, "one_animal_pct"), (sp_thr, "threads"), (sp_te, "nfs_tn_edge_m"),
                     (sp_ta, "nfs_tn_alone_m"), (sp_hc, "nfs_harem_conf"), (sp_hg, "nfs_harem_grow_m"),
                     (sp_hn, "nfs_harem_min_adults"), (sp_hi, "nfs_harem_in_ssl_pct")):
            w.setValue(d[k])
        sl_win.setValue(int(d["window_pct"]))
        cb_ssl.setChecked(bool(d["ssl_split"]))
        cmb_sm.setCurrentIndex(0 if d["ssl_method"] == "morph" and smodel else 1)
        cmb_nm.setCurrentIndex(0 if d["nfs_method"] == "morph" and nmodel else 1)
        for w, k in ((ed_brk, "ssl_breakup_from"), (ed_late, "ssl_nosplit_from"), (ed_hu, "nfs_harem_until")):
            mm, dd = (int(v) for v in d[k].split("-"))
            w.setDate(QtCore.QDate(2026, mm, dd))
    bt_def.clicked.connect(restore_defaults)
    bt_reload.clicked.connect(lambda: close_with("reload"))
    bt_hex.clicked.connect(lambda: close_with("hexagons"))
    bt_run.clicked.connect(lambda: close_with("count"))
    bt_close.clicked.connect(dlg.reject)
    refresh()
    exec_dialog(dlg)
    if action["do"] == "reload":
        reload_code()
        sys.modules[__name__].show_dialog()
        return
    if action["do"] == "hexagons":
        from auc_metashape import hexagons_tool
        sys.modules[hexagons_tool.__name__].show_dialog()
        return
    if action["do"] != "count":
        return
    classes = [k for k in auc.SPECIES_KEYS if cb_cls[k].isChecked() and cb_cls[k].isEnabled()]
    o.update(models_dir=ed_dir.text(), classes=",".join(classes), tile_gsd_mm=sp_gsd.value(),
             cross_iou=sp_cross.value(), pup_ssl_near_m=sp_pn.value(), pup_same_pct=sp_po.value(), one_animal_pct=sp_oa.value(), device=cmb_dev.currentData(), gpu_id=gpu_sel["id"], ov_device=gpu_sel["ov"],
             threads=sp_thr.value(), only_selected=cb_sel.isChecked(), check_conditions=cb_cond.isChecked(),
             bull_factor=sp_bull.value(), bachelor_factor=sp_bach.value(), window_pct=sl_win.value(),
             work_dir=ed_work.text().strip(), ssl_split=cb_ssl.isChecked(), ssl_harem_m=sp_hm.value(),
             ssl_bull_factor=sp_sb.value(), ssl_outside_factor=sp_so.value(), ssl_juvenile_factor=sp_sj.value(),
             ssl_territory_m=sp_tm.value(), ssl_territory_pup_m=sp_tp.value(), ssl_breakup_from=qmd(ed_brk),
             ssl_harem_pups=sp_hk.value(), ssl_territory_factor=sp_st.value(), ssl_subadult_factor=sp_sa.value(),
             ssl_female_m=sp_fm.value(), ssl_pup_touch_m=sp_pt.value(), ssl_nosplit_from=qmd(ed_late),
             ssl_harem_touch_m=sp_ht.value(), ssl_harem_buffer_m=sp_hb.value(),
             ssl_method=cmb_sm.currentData(), nfs_method=cmb_nm.currentData(), nfs_tn_edge_m=sp_te.value(),
             nfs_tn_alone_m=sp_ta.value(), nfs_harem_conf=sp_hc.value(), nfs_harem_grow_m=sp_hg.value(),
             nfs_harem_min_adults=sp_hn.value(), nfs_harem_in_ssl_pct=sp_hi.value(), nfs_harem_until=qmd(ed_hu))
    o["rookery"] = (cmb_rk.currentData() or "") if nfs_adults() else ""    # not saved: chosen anew each time
    for k in auc.SPECIES_KEYS:
        o["conf_" + k] = sp_conf[k].value()
    save_opts(APP, o)
    if not classes:
        message(title, "No class selected (or no model files in the folder).", warning=True)
        return
    # what to count: the open chunk, or the ticked projects of the working folder (None = the open project)
    batch = cb_batch.isChecked()
    if batch:
        jobs = [(name, None if (cur_psx and same_path(psx, cur_psx)) else psx) for name, psx in checked_projects()]
        if not jobs:
            message(title, "No project is ticked in the list.", warning=True)
            return
    else:
        jobs = [(chunk.label, None)]
    params = {k: o[k] for k in auc.DEFAULTS}
    ui_opts = {k: o[k] for k in o if k not in auc.DEFAULTS}
    try:
        pipe = make_pipeline(params, ui_opts)
    except Exception as e:
        import traceback
        traceback.print_exc()
        message(title, "Models not loaded: %s" % e, warning=True)
        return
    if any(p is None for _, p in jobs) and not _check_resolution(chunk, pipe, title):
        return
    fb = pipe.gpu_fallback()
    if fb and result_box(title, fb, ["Count on the CPU"]) != "Count on the CPU":
        return

    prog = make_progress(parent, title)
    prog.show()
    QtWidgets.QApplication.processEvents()
    dev_txt = "/".join(sorted(set(m.device_text() for m in pipe.models)))
    rk = ui_opts.get("rookery")
    rk_desc = (HAREM_CHOICE if rk == HAREM_CHOICE else HAREM_LAYER_DESC if rk in [c[0] for c in hlayers]
               else choice_desc(chunk, rk))
    cur = {"t0": time.time(), "head": ""}

    def progress(stage, done, total, counts):
        val = done / float(max(1, total))
        prog.setValue(int(val * 1000))
        el = time.time() - cur["t0"]
        if stage.startswith("harem"):
            prog.setLabelText("%sFur seal harem spots (%s): %s %d of %d.\nElapsed %d min."
                              % (cur["head"], dev_txt, "orthomosaic block" if stage.endswith("read") else
                                 "model window", done, total, el / 60))
            QtWidgets.QApplication.processEvents()
            return not prog.wasCanceled()
        eta = el / val - el if val > 0.02 else 0
        prog.setLabelText("%sCounting on %s: block %d of %d.\n%s\nElapsed %d min, remaining ~%d min."
                          % (cur["head"], dev_txt, done, total,
                             ", ".join("%s %d" % (auc.LABEL[c], n) for c, n in counts.items()),
                             el / 60, eta / 60))
        QtWidgets.QApplication.processEvents()
        return not prog.wasCanceled()

    done, html1, stopped = [], None, False       # done: [(name, project, res or None, error)]
    for n, (name, psx) in enumerate(jobs, 1):
        cur["t0"] = time.time()
        cur["head"] = "Project %d of %d: %s\n" % (n, len(jobs), name) if batch else ""
        prog.setValue(0)
        prog.setLabelText(cur["head"] + ("Opening the project..." if psx else "Starting..."))
        QtWidgets.QApplication.processEvents()
        try:
            res = (run_on_chunk(chunk, pipe, params, ui_opts, progress) if psx is None
                   else _run_project(psx, pipe, params, ui_opts, rk_desc, progress))
            _, html1 = _finish(res, dev_txt)
            done.append((name, psx or cur_psx, res, ""))
        except Exception as e:
            if isinstance(e, auc.Cancelled):
                stopped = True
                break
            import traceback
            traceback.print_exc()
            done.append((name, psx or cur_psx, None, str(e)))
        if prog.wasCanceled():
            stopped = True
            break
    prog.finish()
    if not batch:
        if stopped or not done or done[0][2] is None:
            message(title, "Stopped." if stopped else "Error: %s" % (done[0][3] if done else "?"), warning=True)
            return
        show_results(title, html1, done[0][2]["folder"])
        return
    folder = ed_work.text().strip()
    table = _write_projects_table(folder, done)
    show_results(title, _projects_html(done, table, stopped, len(jobs)), folder)


# =====================================================================
#                  other projects of the working folder
# =====================================================================
def _run_project(psx, pipe, params, ui_opts, rk_desc, progress, log=print):
    """Open another project in the background, count in its active chunk (or the first one with an
    orthomosaic) with the same settings and save it with the new layers."""
    doc = Metashape.Document()
    doc.open(psx, read_only=False)
    chunk = doc.chunk if (doc.chunk is not None and doc.chunk.orthomosaic is not None) else \
        next((c for c in doc.chunks if c.orthomosaic is not None), None)
    if chunk is None:
        raise RuntimeError("the project has no orthomosaic")
    if rk_desc == HAREM_CHOICE:
        rookery = HAREM_CHOICE
    elif rk_desc == HAREM_LAYER_DESC:          # its own newest harem spots layer, else the model finds them
        hl = harem_layers(chunk)
        rookery = hl[0][0] if hl else HAREM_CHOICE
    else:
        rookery = choice_find(chunk, rk_desc) if rk_desc else ""
    opts = dict(ui_opts, rookery=rookery, only_selected=False)
    res = run_on_chunk(chunk, pipe, params, opts, progress, log=log, doc_path=psx)
    doc.save()
    return res


CHECK_COLS = ("hexagons", "manual", "auto", "difference", "difference_pct", "mae_per_hexagon", "matched", "missed",
              "extra", "recall", "precision", "f1")


def _checked_objects(done):
    """Count objects with a manual check in any of the counted projects, in OBJECTS order."""
    from auc_core import manual_check as mck
    have = set(mc["object"] for _, _, r, _ in done if r for mc in r.get("manual_checks") or [])
    return [o for o in mck.OBJECTS if o[0] in have]


def _check_of(res, obj_key):
    return next((mc for mc in res.get("manual_checks") or [] if mc["object"] == obj_key), None)


def _projects_rows(done):
    from auc_core import OUTPUT_KEYS
    keys = [k for k in OUTPUT_KEYS if any(r and k in r["counts"] for _, _, r, _ in done)]
    objs = _checked_objects(done)
    head = (["project", "status", "minutes", "survey_date"] + keys + ["total", "shadow_pct", "animals_in_shadow",
                                                                  "fog_haze_pct", "animals_in_fog_haze"]
            + ["%s_%s" % (o[0], c.replace("auto", "auto_in_hexagons")) for o in objs for c in CHECK_COLS]
            + ["results_folder", "project_file"])
    rows = []
    for name, psx, res, err in done:
        if res is None:
            rows.append([name, "error: " + err] + [""] * (len(head) - 3) + [psx])
            continue
        row = ([name, "done", "%.1f" % (res["stats"]["t_total_s"] / 60.0), res.get("survey_date") or ""]
               + [res["counts"].get(k, "") for k in keys] + [sum(res["counts"].values())])
        cd_ = res.get("conditions")
        row += (["%.1f" % (100 * cd_["shadow_share"]), cd_["animals_in_shadow"], "%.1f" % (100 * cd_["haze_share"]),
                 cd_["animals_in_haze"]] if cd_ else ["", "", "", ""])
        for o in objs:
            mc = _check_of(res, o[0]) or {}
            row += [mc[c] if mc.get(c) is not None else "" for c in CHECK_COLS]
        rows.append(row + [res["folder"], psx])
    return head, rows


def _write_projects_table(folder, done):
    head, rows = _projects_rows(done)
    path = os.path.join(folder, "AUC_projects_%s.csv" % datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    try:
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.writer(f, delimiter=";")
            wr.writerow(head)
            wr.writerows(rows)
        return path
    except Exception as e:
        print("AUC: cannot write %s (%s)" % (path, e))
        return None


def _projects_html(done, table, stopped, n_jobs):
    from xml.sax.saxutils import escape
    pct = lambda v: "%.1f%%" % (100.0 * v) if v is not None else "-"
    objs = _checked_objects(done)
    tot = {o[0]: [0, 0, 0] for o in objs}            # manual, auto, matched
    rows = []
    for name, psx, res, err in done:
        if res is None:
            rows.append("<tr><td>%s</td><td colspan='%d' style='color:#b00'>%s</td></tr>"
                        % (escape(name), 1 + 4 * len(objs), escape(err)))
            continue
        cells = ""
        for o in objs:
            mc = _check_of(res, o[0])
            if mc:
                t = tot[o[0]]
                t[0] += mc["manual"]; t[1] += mc["auto"]; t[2] += mc["matched"]
                cells += ("<td align='right'>%d / %d</td><td align='right'>%+.1f%%</td><td align='right'>%s</td>"
                          "<td align='right'>%s</td>" % (mc["manual"], mc["auto"], mc["difference_pct"] or 0.0,
                                                         pct(mc["recall"]), pct(mc["precision"])))
            else:
                cells += "<td colspan='4' style='color:#777' align='center'>no manual count</td>"
        season = {"breakup": " - harems break up, sea lion groups not exact",
                  "late": " - no sea lion groups"}.get(res.get("ssl_season"), "")
        cd_ = res.get("conditions") or {}
        season += "".join({"shadow": " - shadows %.0f%%" % (100 * cd_.get("shadow_share", 0)),
                           "haze": " - fog / haze %.0f%%" % (100 * cd_.get("haze_share", 0))}[k]
                          for k in cd_.get("warnings") or [])
        day = ("<br><span style='color:%s'>%s%s</span>" % ("#b04000" if season else "#777",
                                                           res.get("survey_date") or "date unknown", season))
        rows.append("<tr><td>%s%s</td><td align='right'>%d</td>%s</tr>"
                    % (escape(name), day, sum(res["counts"].values()), cells))
    if any(t[0] for t in tot.values()):
        cells = ""
        for o in objs:
            m, a, tp = tot[o[0]]
            cells += ("<td align='right'><b>%d / %d</b></td><td align='right'><b>%+.1f%%</b></td>"
                      "<td align='right'><b>%s</b></td><td align='right'><b>%s</b></td>"
                      % (m, a, 100.0 * (a - m) / m, pct(tp / float(m)), pct(tp / float(a) if a else None))
                      if m else "<td colspan='4'></td>")
        rows.append("<tr><td><b>All hexagons</b></td><td></td>%s</tr>" % cells)
    ok = sum(1 for d in done if d[2] is not None)
    head = ("<p><b>%d of %d projects counted</b>%s. Every project has its layers saved and its own results "
            "folder (&lt;project&gt;_auc).</p>" % (ok, n_jobs, " - stopped" if stopped else ""))
    h1 = "".join("<th colspan='4'>Manual count: %s</th>" % escape(o[2]) for o in objs)
    h2 = "<th>Manual / auto<br>in hexagons</th><th>Error</th><th>Found</th><th>Correct</th>" * len(objs)
    return (head + "<table cellspacing='0' cellpadding='3'><tr><th align='left' rowspan='2'>Project</th>"
            "<th rowspan='2'>All animals</th>%s</tr><tr>%s</tr>%s</table>" % (h1, h2, "".join(rows))
            + ("<p style='color:#555'>Found: share of the manual animals with an automatic point; correct: share of "
               "the automatic points in the hexagons that are manual animals.</p>" if objs else
               "<p style='color:#777'>No project has a manual count in model hexagons.</p>")
            + "<p><b>Table</b><br>%s</p>" % escape(table or "not written"))
