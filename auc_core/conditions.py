# -*- coding: utf-8 -*-
"""Survey conditions where the models find fewer animals: shadows and fog / haze / dim light.

Measured on an overview of the orthomosaic (OVERVIEW_M per pixel) in CELL_M cells, near the animals found: the
cells with found animals and NEAR_CELLS cells around them (an animal lost in a shadow leaves its cell empty).

  shadow        a cell darker than SHADOW_L of the median brightness of the cells with animals and bluer than
                their median blue share by SHADOW_BLUE (shade is lit by the blue sky only). Water is left out:
                a cell much greener than red (WATER_GREEN of R+G+B, or WATER_GREEN_LOW and not much bluer
                than green) is sea, not shade;
  fog / haze    a cell with animals (not water) whose brightness contrast (std / mean at the overview pixel) is below
                HAZE_CONTRAST: fog, haze or dim light wash out the animals against the ground.

Study of 22 sea lion surveys with the observer's whole counts and 9 fur seal surveys with hexagon counts (2026,
320 000 points, the observer's point found when an AUC point of its class lies within 1.2 m, pups 0.65 m):
  shadow cells: AUC found 21 % of the observer's sea lion pups (576) against 71 % elsewhere, and 73 % of the sea
  lion adults (827) against 97 %; fur seal adults 91 % against 91 % (245 - the dark fur seals keep their contrast, but
  few hexagons lay in shadows);
  fog / haze cells: sea lion pups 60 % against 71 %, fur seal adults 78 % against 92 %, sea lion adults 96 % against
  97 % (within the same surveys: 10, 9 and 3 points fewer).
Precision barely changes in fog / haze (pups 0.96 against 0.98), in shadows pups 0.85 against 0.98: mostly the
models miss animals there. In the fog of 18 June 2026 (77 % of the cells with animals) AUC found 71 % of the sea
lion pups, two days later in clear light 86 %.
Against the other days of the same series (96 surveys, within 3 days, on the common area, no observer needed):
on the 16 surveys with a shadow warning AUC found 0.60 of the sea lion pups and 0.88 of the adults of the
nearest days (0.27 on 17 July 2026), on the surveys without a warning 1.05 and 1.00; in the shadow cells
themselves about half of the pups of the sunlit days; fur seal adults not fewer. Between days the sea lion pup
count follows the share of the animals in shadow (rank r = -0.71 on the morning fur seal surveys). Fog / haze in
10-20 % of the cells did not lower the count of a survey; in 20 % and more, 4 of 5 surveys with the observer's
count lost 8-17 points (sea lion pups, fur seal adults). Hence the warning levels below.
"""
import numpy as np

CELL_M = 4.0
OVERVIEW_M = 0.2
MAX_OVERVIEW_PX = 60e6
NEAR_CELLS = 2
SHADOW_L = 0.8
SHADOW_BLUE = 0.015
WATER_GREEN = 0.11
WATER_GREEN_LOW = 0.08
WATER_BLUE_PER_GREEN = 1.6
HAZE_CONTRAST = 0.08
WARN_SHADOW_ANIMALS = 0.05     # warn when this share of the animals found lies in shadow cells (or ...)
WARN_SHADOW_AREA = 0.10        # ... shadow covers this share of the area near the animals
WARN_HAZE_AREA = 0.20          # warn when fog / haze covers this share of the cells with animals
STRONG_HAZE_AREA = 0.5         # most of the survey


def overview_px_m(width_m, height_m):
    """Overview pixel (m): OVERVIEW_M, coarser for very large orthomosaics (at most MAX_OVERVIEW_PX pixels)."""
    return max(OVERVIEW_M, float(np.sqrt(max(width_m * height_m, 1.0) / MAX_OVERVIEW_PX)))


def cell_measures(rgb, alpha, cell_px):
    """Per cell of cell_px x cell_px pixels: dict of (Hc, Wc) arrays - full (enough valid pixels), L (mean
    brightness), contrast (std / mean of brightness), blue (blue share of R+G+B), green_red and blue_red ((G - R)
    and (B - R) / (R+G+B)), dark (mean dark channel / brightness). rgb (H, W, 3) uint8, alpha (H, W) bool."""
    import cv2
    H, W = alpha.shape
    Hc, Wc = int(np.ceil(H / float(cell_px))), int(np.ceil(W / float(cell_px)))
    f = rgb.astype(np.float32)
    L = f @ np.array([0.299, 0.587, 0.114], np.float32)
    s = f.sum(2) + 1.0
    blue = f[:, :, 2] / s
    gr = (f[:, :, 1] - f[:, :, 0]) / s
    br = (f[:, :, 2] - f[:, :, 0]) / s
    dark = cv2.erode(f.min(2), np.ones((3, 3), np.uint8))
    a = alpha.astype(np.float32)

    def csum(x):
        p = np.zeros((Hc * cell_px, Wc * cell_px), np.float64)
        p[:H, :W] = x * a
        return p.reshape(Hc, cell_px, Wc, cell_px).sum((1, 3))

    n = csum(np.ones_like(L))
    nn = np.maximum(n, 1)
    mL = csum(L) / nn
    sd = np.sqrt(np.maximum(csum(L * L) / nn - mL * mL, 0))
    return {"n": n, "full": n >= 0.9 * cell_px * cell_px, "L": mL, "contrast": sd / (mL + 1.0),
            "blue": csum(blue) / nn, "green_red": csum(gr) / nn, "blue_red": csum(br) / nn,
            "dark": csum(dark) / nn / (mL + 1.0)}


def assess(rgb, alpha, px_m, animals_px, cell_m=CELL_M, near_cells=NEAR_CELLS):
    """Shadow cells near the animals found and fog / haze cells among the cells with animals.
    rgb, alpha: overview of the orthomosaic (px_m metres per pixel); animals_px: (N, 2) animal points in overview
    pixels (x right, y down). Returns dict: cell_px, shape, near / shadow / haze (Hc, Wc) bool masks, *_m2 areas,
    animals_shadow / animals_haze (N,) bool, medians."""
    import cv2
    cell_px = max(2, int(round(cell_m / px_m)))
    c = cell_measures(rgb, alpha, cell_px)
    Hc, Wc = c["L"].shape
    pts = np.asarray(animals_px, float).reshape(-1, 2)
    ci = np.clip((pts[:, 0] // cell_px).astype(int), 0, Wc - 1)
    cj = np.clip((pts[:, 1] // cell_px).astype(int), 0, Hc - 1)
    has = np.zeros((Hc, Wc), np.uint8)
    has[cj, ci] = 1
    full = c["full"]
    k = 2 * near_cells + 1
    near = (cv2.dilate(has, np.ones((k, k), np.uint8)) > 0) & full
    base = (has > 0) & full
    out = {"cell_px": cell_px, "cell_m": cell_px * px_m, "shape": (Hc, Wc), "near": near, "base": base,
           "animals": len(pts), "cells_with_animals": int(base.sum())}
    if not base.any():
        z = np.zeros((Hc, Wc), bool)
        out.update(shadow=z, haze=z, near_m2=0.0, base_m2=0.0, shadow_m2=0.0, haze_m2=0.0,
                   animals_shadow=np.zeros(len(pts), bool), animals_haze=np.zeros(len(pts), bool))
        return out
    mL, mB = float(np.median(c["L"][base])), float(np.median(c["blue"][base]))
    g, b = c["green_red"], c["blue_red"]
    water = (g > WATER_GREEN) | ((g > WATER_GREEN_LOW) & (b < WATER_BLUE_PER_GREEN * g))
    shadow = near & ~water & (c["L"] < SHADOW_L * mL) & (c["blue"] - mB > SHADOW_BLUE)
    haze = base & ~water & (c["contrast"] < HAZE_CONTRAST)
    cm2 = (cell_px * px_m) ** 2
    out.update(shadow=shadow, haze=haze, near_m2=float(near.sum() * cm2), base_m2=float(base.sum() * cm2),
               shadow_m2=float(shadow.sum() * cm2),
               haze_m2=float(haze.sum() * cm2), animals_shadow=shadow[cj, ci], animals_haze=haze[cj, ci],
               median_L=mL, median_blue=mB, median_dark=float(np.median(c["dark"][base])),
               median_contrast=float(np.median(c["contrast"][base])))
    return out


def mask_rings(mask, cell_px, min_cells=2):
    """Outlines of the patches of a cell mask in overview pixels: [(N, 2) float] (x right, y down)."""
    import cv2
    m = np.ascontiguousarray(mask.astype(np.uint8))
    if not m.any():
        return []
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, np.uint8)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_cells
    m = keep[lab]
    if not m.any():
        return []
    k = 4                                # cells drawn 4 x 4 px: the outline runs along the cell edges
    big = np.kron(m, np.ones((k, k), np.uint8))
    cs, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [(c[:, 0, :].astype(float) + 0.5) * (cell_px / float(k)) for c in cs if len(c) >= 3]


def summary(a):
    """Plain numbers of an assess() result for run.json."""
    keys = ("cell_m", "animals", "cells_with_animals", "near_m2", "base_m2", "shadow_m2", "haze_m2", "median_L", "median_blue",
            "median_dark", "median_contrast")
    s = {k: (round(float(a[k]), 4) if isinstance(a.get(k), float) else a.get(k)) for k in keys if k in a}
    s["animals_in_shadow"] = int(np.sum(a.get("animals_shadow", [])))
    s["animals_in_haze"] = int(np.sum(a.get("animals_haze", [])))
    near = a.get("near_m2") or 0.0
    s["shadow_share"] = round(a["shadow_m2"] / near, 4) if near else 0.0
    base = a.get("base_m2") or 0.0
    s["haze_share"] = round(a["haze_m2"] / base, 4) if base else 0.0
    s["rules"] = {"shadow_L": SHADOW_L, "shadow_blue": SHADOW_BLUE, "water_green": WATER_GREEN,
                  "haze_contrast": HAZE_CONTRAST, "near_cells": NEAR_CELLS, "cell_m": CELL_M}
    return s


def warnings(s, sea_lions=True):
    """Warning texts from summary(): [(kind, text)], kind 'shadow' or 'haze'; empty when the conditions are fine.
    sea_lions: sea lions were counted (shadows lower only their count: without them no shadow warning)."""
    out = []
    n = s.get("animals") or 0
    if n and sea_lions and (s["animals_in_shadow"] >= max(20, WARN_SHADOW_ANIMALS * n)
                            or s["shadow_share"] >= WARN_SHADOW_AREA):
        out.append(("shadow", (
            "Shadows cover %.1f%% of the area with animals (%.0f m2); %d of the animals found (%.0f%%) lie in them. "
            "Shadows hide sea lions: on other surveys AUC found there 21%% of the observer's pups and 73%% of the "
            "adults (71%% and 97%% elsewhere), and with such shadows about 40%% fewer sea lion pups and 10%% fewer "
            "adults than on the nearest days (fur seals are not lost in shadows). Look through the places of layer "
            "AUC shadows and count the sea lions there by hand; a flight in overcast light or with the sun higher "
            "avoids them."
            % (100 * s["shadow_share"], s["shadow_m2"], s["animals_in_shadow"], 100.0 * s["animals_in_shadow"] / n))))
    if n and s["haze_share"] >= WARN_HAZE_AREA:
        strong = s["haze_share"] >= STRONG_HAZE_AREA
        out.append(("haze", (
            "%s: low contrast in %.0f%% of the cells with animals; %d of the animals found lie there. There AUC "
            "finds about 10 points fewer pups and fur seal adults than in clear light (on other surveys: sea lion "
            "pups 60%% against 71%%, fur seal adults 78%% against 92%%)%s. Look through the places of layer AUC fog - "
            "haze."
            % ("Fog or haze" if strong else "Haze or dim light", 100 * s["haze_share"], s["animals_in_haze"],
               "; in the fog of 18 June 2026 AUC found 71% of the sea lion pups, two days later 86%" if strong
               else ""))))
    return out
