# -*- coding: utf-8 -*-
"""Point in polygons (any coordinates, float64)."""
import numpy as np


def point_in_polys(x, y, polys):
    import cv2
    for p in polys:
        o = p.mean(0)
        if cv2.pointPolygonTest((p - o).astype(np.float32), (float(x - o[0]), float(y - o[1])), False) >= 0:
            return True
    return False


def points_in_polys(xy, polys):
    """Which points (N, 2) lie in any of the polygons: (N,) bool, the same test as point_in_polys; fast for many
    points and polygons (each polygon tests only the points inside its bounding box)."""
    import cv2
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    out = np.zeros(len(xy), bool)
    for p in polys:
        p = np.asarray(p, np.float64)
        if not len(p) or not len(xy):
            continue
        lo, hi = p.min(0), p.max(0)
        cand = np.nonzero(~out & (xy[:, 0] >= lo[0]) & (xy[:, 0] <= hi[0]) &
                          (xy[:, 1] >= lo[1]) & (xy[:, 1] <= hi[1]))[0]
        if not len(cand):
            continue
        o = p.mean(0)
        q = (p - o).astype(np.float32)
        for i in cand:
            if cv2.pointPolygonTest(q, (float(xy[i, 0] - o[0]), float(xy[i, 1] - o[1])), False) >= 0:
                out[i] = True
    return out
