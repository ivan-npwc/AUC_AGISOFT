# -*- coding: utf-8 -*-
"""Reading the chunk orthomosaic in blocks: Metashape does not expose its pixels to Python, so
regions are exported to a temp folder (exportRaster), read and deleted."""
import os
import time

from auc_metashape.common import Metashape


def _read_world_file(img_path):
    base = os.path.splitext(img_path)[0]
    for ext in (".tfw", ".tifw", ".tiffw", ".wld"):
        if os.path.exists(base + ext):
            with open(base + ext, encoding="ascii", errors="ignore") as f:
                return [float(x) for x in f.read().split()[:6]]  # A, D, B, E, C, F
    return None

class MetashapeOrthoReader(object):
    """read(xmin, ymax, w, h, rx, ry) -> (h, w, 4) uint8 RGBA from the chunk orthomosaic.

    Every exportRaster call makes Metashape flash its own progress window (it cannot be
    hidden from Python), so exports are kept to a minimum:
      * fine requests (seals, contours) are served from large native-resolution tiles
        (tile_px x tile_px), exported once and kept in memory (up to cache_mb);
      * strongly downsampled requests (water model) are exported directly, one per block.
    """

    def __init__(self, chunk, tmpdir, units_per_m=(1.0, 1.0), tile_px=6144, cache_mb=1500):
        import math
        from collections import OrderedDict
        self.chunk, self.ortho, self.tmpdir = chunk, chunk.orthomosaic, tmpdir
        o = self.ortho
        # native pixel in CRS units (resolution_x/_y); ortho.resolution itself is in metres
        rx, ry = getattr(o, "resolution_x", None), getattr(o, "resolution_y", None)
        if rx and ry:
            self.rx0, self.ry0 = float(rx), float(ry)
        else:
            self.rx0, self.ry0 = o.resolution * units_per_m[0], o.resolution * units_per_m[1]
        self.left, self.top = o.left, o.top
        self.W0 = int(math.ceil((o.right - o.left) / self.rx0))
        self.H0 = int(math.ceil((o.top - o.bottom) / self.ry0))
        self.tile = int(tile_px)
        self.cache, self.cache_bytes, self.cache_max = OrderedDict(), 0, cache_mb * 1024 * 1024
        self.n_exports, self.t_export = 0, 0.0

    def _export(self, path, xmin, ymin, xmax, ymax, rx, ry):
        region = Metashape.BBox()
        region.min = Metashape.Vector([xmin, ymin])
        region.max = Metashape.Vector([xmax, ymax])
        src = getattr(Metashape, "OrthomosaicData", None)
        if src is None:                         # Metashape 1.x
            src = Metashape.DataSource.OrthomosaicData
        kw = dict(path=path, source_data=src, save_world=True, save_alpha=True,
                  white_background=False, region=region, resolution_x=rx, resolution_y=ry)
        fmt = getattr(getattr(Metashape, "ImageFormat", Metashape), "ImageFormatTIFF", None)
        if fmt is not None:
            kw["image_format"] = fmt
        try:
            kw["projection"] = self.ortho.projection
        except Exception:
            pass
        try:
            comp = Metashape.ImageCompression()
            comp.tiff_compression = Metashape.ImageCompression.TiffCompressionNone
            comp.tiff_big = False
            kw["image_compression"] = comp
        except Exception:
            pass
        try:
            self.chunk.exportRaster(**kw)
        except TypeError:
            for k in ("image_compression", "projection"):
                kw.pop(k, None)
            self.chunk.exportRaster(**kw)

    def _export_region(self, xmin, ymax, w, h, rx, ry):
        """One exportRaster call: region at pixel size rx, ry -> (h, w, 4) RGBA."""
        import cv2
        import numpy as np
        w, h = int(w), int(h)
        out = np.zeros((h, w, 4), np.uint8)
        o = self.ortho
        xmax, ymin = xmin + w * rx, ymax - h * ry
        cx0, cx1 = max(xmin, o.left), min(xmax, o.right)   # empty outside the orthomosaic
        cy0, cy1 = max(ymin, o.bottom), min(ymax, o.top)
        if cx1 <= cx0 or cy1 <= cy0:
            return out
        self.n_exports += 1
        path = os.path.join(self.tmpdir, "blk_%05d.tif" % self.n_exports)
        t = time.time()
        try:
            self._export(path, cx0, cy0, cx1, cy1, rx, ry)
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            wf = _read_world_file(path)
            if img is None or wf is None:
                return out
            if img.dtype != np.uint8:
                img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            alpha = img[:, :, 3] if img.shape[2] == 4 else np.full(img.shape[:2], 255, np.uint8)
            rgba = np.dstack([img[:, :, 2], img[:, :, 1], img[:, :, 0], alpha])
            A, D, B, E, C, F = wf
            if abs(abs(A) - rx) > 0.01 * rx or abs(abs(E) - ry) > 0.01 * ry:  # different pixel size
                sx, sy = abs(A) / rx, abs(E) / ry
                rgba = cv2.resize(rgba, (max(1, int(round(rgba.shape[1] * sx))), max(1, int(round(rgba.shape[0] * sy)))),
                                  interpolation=cv2.INTER_LINEAR)
                A, E = rx, -ry
            X0, Y0 = C - A / 2.0, F - E / 2.0
            u0, v0 = int(round((xmin - X0) / A)), int(round((ymax - Y0) / E))
            sx0, sy0, dx0, dy0 = max(0, u0), max(0, v0), max(0, -u0), max(0, -v0)
            cw, ch = min(rgba.shape[1] - sx0, w - dx0), min(rgba.shape[0] - sy0, h - dy0)
            if cw > 0 and ch > 0:
                out[dy0:dy0 + ch, dx0:dx0 + cw] = rgba[sy0:sy0 + ch, sx0:sx0 + cw]
        except Exception as e:
            print("AUC: block not read (%s)" % e)
        finally:
            self.t_export += time.time() - t
            for f in os.listdir(self.tmpdir):
                try:
                    os.remove(os.path.join(self.tmpdir, f))
                except Exception:
                    pass
        return out

    def _get_tile(self, i, j):
        key = (i, j)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        T = self.tile
        w, h = min(T, self.W0 - i * T), min(T, self.H0 - j * T)
        arr = self._export_region(self.left + i * T * self.rx0, self.top - j * T * self.ry0, w, h, self.rx0, self.ry0)
        self.cache[key] = arr
        self.cache_bytes += arr.nbytes
        while self.cache_bytes > self.cache_max and len(self.cache) > 1:
            _, old = self.cache.popitem(last=False)
            self.cache_bytes -= old.nbytes
        return arr

    def __call__(self, xmin, ymax, w, h, rx, ry):
        import math
        import cv2
        import numpy as np
        w, h = int(w), int(h)
        sx, sy = rx / self.rx0, ry / self.ry0
        if min(sx, sy) >= 2.0:  # strong downsampling (water): direct export at the requested pixel size
            return self._export_region(xmin, ymax, w, h, rx, ry)
        u0, v0 = (xmin - self.left) / self.rx0, (self.top - ymax) / self.ry0   # request corner, native px
        a0, b0 = int(math.floor(u0)) - 1, int(math.floor(v0)) - 1
        a1, b1 = int(math.ceil(u0 + w * sx)) + 1, int(math.ceil(v0 + h * sy)) + 1
        buf = np.zeros((b1 - b0, a1 - a0, 4), np.uint8)
        T = self.tile
        for j in range(max(0, b0 // T), min((self.H0 - 1) // T, (b1 - 1) // T) + 1):
            for i in range(max(0, a0 // T), min((self.W0 - 1) // T, (a1 - 1) // T) + 1):
                t = self._get_tile(i, j)
                tx0, ty0 = i * T, j * T
                xa, xb = max(a0, tx0), min(a1, tx0 + t.shape[1])
                ya, yb = max(b0, ty0), min(b1, ty0 + t.shape[0])
                if xb > xa and yb > ya:
                    buf[ya - b0:yb - b0, xa - a0:xb - a0] = t[ya - ty0:yb - ty0, xa - tx0:xb - tx0]
        M = np.float32([[sx, 0, (u0 - a0) + 0.5 * sx - 0.5], [0, sy, (v0 - b0) + 0.5 * sy - 0.5]])
        return cv2.warpAffine(buf, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
