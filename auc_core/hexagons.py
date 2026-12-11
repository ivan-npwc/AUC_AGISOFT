# -*- coding: utf-8 -*-
"""Random model hexagons for the observer's manual count.

The hexagons are cells of a regular hexagon grid in metres (pointy top: a vertex points north), with a random
offset of the grid, chosen at random among the cells that lie wholly inside the survey area (e.g. the Predict
polygon) and do not touch the excluded areas (e.g. Exclude) or the hexagons already there. Cells of one grid
never overlap; a minimum gap keeps the chosen ones apart.

All coordinates are in the CRS of the polygons; units_per_m converts them to metres (degrees for WGS 84).
"""
import math

import numpy as np


def side_from_area(area_m2):
    """Side (= circumradius) of a regular hexagon of this area, m."""
    return math.sqrt(2.0 * float(area_m2) / (3.0 * math.sqrt(3.0)))


def hexagon_m(cx, cy, side):
    """6 x 2 vertices in metres, counter-clockwise from the east-north-east one; a vertex points north."""
    a = np.radians(np.arange(6) * 60.0 + 30.0)
    return np.stack([cx + side * np.cos(a), cy + side * np.sin(a)], 1)


def points_in_poly(pts, poly):
    """Even-odd test of many points (N x 2) against one polygon ring (M x 2). Returns a bool array (N,)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    p = np.asarray(poly, np.float64)
    x1, y1 = p[:, 0][None, :], p[:, 1][None, :]
    x2, y2 = np.roll(p[:, 0], -1)[None, :], np.roll(p[:, 1], -1)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return (np.count_nonzero(cross, axis=1) % 2) == 1


def _in_any(pts, polys):
    out = np.zeros(len(pts), bool)
    for p in polys:
        out |= points_in_poly(pts, p)
    return out


def _probe(hexv):
    """Points that must lie inside the area: the vertices, the edge midpoints and the centre."""
    mids = (hexv + np.roll(hexv, -1, 0)) / 2.0
    return np.vstack([hexv, mids, hexv.mean(0, keepdims=True)])


def random_hexagons(area_polys, n, area_m2, units_per_m=(1.0, 1.0), exclude_polys=(), avoid_polys=(),
                    gap_m=0.0, seed=None):
    """n random hexagons of area_m2 inside area_polys (a union of rings, Nx2 in CRS units), not touching
    exclude_polys nor avoid_polys (hexagons already there), at least gap_m apart from each other and from the
    avoid_polys. Returns (list of 6 x 2 arrays in CRS units, numbered north to south, west to east;
    number of grid cells that fit)."""
    area_polys = [np.asarray(p, np.float64) for p in area_polys if len(p) >= 3]
    if not area_polys or n <= 0:
        return [], 0
    rng = np.random.default_rng(seed)
    ux, uy = float(units_per_m[0]), float(units_per_m[1])
    allp = np.vstack(area_polys)
    x0, y0 = allp.min(0)

    def to_m(p):
        p = np.asarray(p, np.float64)
        return np.column_stack(((p[:, 0] - x0) / ux, (p[:, 1] - y0) / uy))
    A = [to_m(p) for p in area_polys]
    E = [to_m(p) for p in list(exclude_polys) + list(avoid_polys) if len(p) >= 3]
    V = [to_m(p).mean(0) for p in avoid_polys if len(p) >= 3]
    s = side_from_area(area_m2)
    w, dy = math.sqrt(3.0) * s, 1.5 * s          # centre spacing in a row; between rows
    xmax = max(p[:, 0].max() for p in A)
    ymax = max(p[:, 1].max() for p in A)
    ox, oy = rng.uniform(0.0, w), rng.uniform(0.0, 2.0 * dy)
    gap = max(0.0, float(gap_m))
    ebox = [(p.min(0), p.max(0)) for p in E]
    cells = []
    r = -2
    while True:
        cy = oy + r * dy - 2.0 * dy
        if cy - s > ymax:
            break
        c = -2
        while True:
            cx = ox + (w / 2.0 if r % 2 else 0.0) + c * w - 2.0 * w
            if cx - w > xmax:
                break
            c += 1
            if cx + w < 0 or cy + s < 0:
                continue
            hv = hexagon_m(cx, cy, s)
            pr = _probe(hv)
            if not _in_any(pr, A).all():
                continue
            lo, hi = hv.min(0) - gap, hv.max(0) + gap
            bad = False
            for (elo, ehi), p in zip(ebox, E):
                if (elo > hi).any() or (ehi < lo).any():
                    continue                                 # bounding boxes apart
                if _in_any(pr, [p]).any() or points_in_poly(p, hv).any():
                    bad = True
                    break
            if bad:
                continue
            if V and gap > 0 and min(math.hypot(cx - v[0], cy - v[1]) for v in V) < w + gap - 1e-6:
                continue
            cells.append((cx, cy))
        r += 1
    n_fit = len(cells)
    order = rng.permutation(n_fit)
    chosen = []
    for i in order:
        cx, cy = cells[i]
        if gap > 0 and any(math.hypot(cx - a, cy - b) < w + gap - 1e-6 for a, b in chosen):
            continue
        chosen.append((cx, cy))
        if len(chosen) >= n:
            break
    chosen.sort(key=lambda c: (-round(c[1] / dy), c[0]))     # rows north to south, west to east
    out = []
    for cx, cy in chosen:
        hv = hexagon_m(cx, cy, s)
        out.append(np.column_stack((x0 + hv[:, 0] * ux, y0 + hv[:, 1] * uy)))
    return out, n_fit
