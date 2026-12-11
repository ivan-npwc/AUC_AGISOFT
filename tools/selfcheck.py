# -*- coding: utf-8 -*-
"""
AUC plugin check: onnxruntime build and devices, the models (one window each on the GPU and the CPU), the group
rules, the plugin loader of this Windows user. No Metashape and no data needed:
  python tools/selfcheck.py [models_folder]
Exit code: 0 all OK; 2 the models run, but the GPU fell back to the CPU; 1 errors.
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
for _s in (sys.stdout, sys.stderr):      # output redirected to a file uses the ANSI code page: no crash on a path
    try:                                 # with letters it lacks
        _s.reconfigure(errors="replace")
    except Exception:
        pass


def user_site_copies():
    """onnxruntime / numpy / opencv in the user folder (%APPDATA%\\Python\\...): Python may load them before
    Metashape's own."""
    try:
        import site
        us = site.getusersitepackages()
        return us, sorted(n for n in os.listdir(us) if n.lower().startswith(("onnxruntime", "numpy", "cv2", "opencv")))
    except Exception:
        return None, []


def main():
    print("Python %s: %s" % (sys.version.split()[0], sys.executable))
    try:
        import numpy as np
        import auc_core as auc
        from auc_core.harems import HAREM_KEY, HAREM_MODEL
    except Exception as e:
        print("Missing packages (%s) - run install_metashape.bat" % e)
        return 1
    ver, prov = auc.ort_info()
    if ver is None:
        print("onnxruntime is not installed - run install_metashape.bat")
        return 1
    print("onnxruntime %s, devices: %s" % (ver, ", ".join(p.replace("ExecutionProvider", "") for p in prov)))
    us, copies = user_site_copies()
    if copies:
        print("WARNING: %s holds %s: if the plugin fails, delete them (Metashape's own copies are used then)."
              % (us, ", ".join(copies)))
    gpu = auc.resolve_device("auto")
    if gpu == "cuda":
        g = auc.cuda_gpus()
        print("Device 'auto' = CUDA%s" % (": " + ", ".join("%d %s" % x for x in g) if g else ""))
    elif gpu == "dml":
        a = auc.devices.dml_adapters()
        print("Device 'auto' = DirectML, adapter %d; adapters: %s" % (
            auc.devices.best_dml_adapter(), "; ".join("%d %s" % (x[0], auc.devices.adapter_text(x)) for x in a) or "?"))
    else:
        print("Device 'auto' = %s" % gpu.upper())
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "models")
    print("Models: %s" % d)
    rng = np.random.default_rng(0)
    errors, fallback, n = False, False, 0
    items = [(k, auc.MODEL_FILE[k], auc.LABEL[k]) for k in auc.SPECIES_KEYS]
    items.append((HAREM_KEY, HAREM_MODEL + ".onnx", "fur seal harem spots"))
    for key, fname, label in items:
        p = os.path.join(d, fname)
        if not os.path.exists(p):
            print("  %-20s file not found - %s is not counted" % (fname, label))
            continue
        n += 1
        for dev in ([gpu] if gpu == "cpu" else [gpu, "cpu"]):
            try:
                m = auc.AucModel(key, p, dev, tile_gsd_m=0.1 if key == HAREM_KEY else 0.012)
                img = rng.integers(0, 255, (m.size, m.size, 3), dtype=np.uint8)
                m.detect(img)                         # warm-up (on the GPU: memory, kernels)
                t = time.time()
                m.detect(img)
                dt = time.time() - t
                print("  %-20s %-4s OK, %.2f s per %d px window%s" % (
                    fname, m.device.upper(), dt, m.size, " (DRAFT)" if m.meta.get("draft") else ""))
                if m.device != dev:
                    why = m.gpu_error or "the GPU session could not be created"
                    print("  %-20s requested %s, ran on %s: %s" % ("", dev.upper(), m.device.upper(), why))
                    fallback = True
            except Exception as e:
                print("  %-20s %-4s ERROR: %s" % (fname, dev.upper(), e))
                errors = True
    for name in ("ssl_groups_morph", "nfs_groups_morph"):
        p = os.path.join(d, name + ".json")
        try:
            with open(p, encoding="utf-8") as f:
                json.load(f)
            print("  %-20s OK" % (name + ".json"))
        except FileNotFoundError:
            print("  %-20s not found - the age groups use the body area thresholds" % (name + ".json"))
        except Exception as e:
            print("  %-20s ERROR: %s" % (name + ".json", e))
            errors = True
    try:
        from auc_metashape.install_plugin import loader_path, loader_repo
        lp = loader_path()
        rp = loader_repo(lp)
        if rp is None:
            print("Plugin loader: %s - missing: run install_metashape.bat" % lp)
        elif os.path.normcase(os.path.abspath(rp)) != os.path.normcase(ROOT):
            print("Plugin loader: %s - loads the plugin from another folder: %s" % (lp, rp))
        else:
            print("Plugin loader: %s" % lp)
    except Exception as e:
        print("Plugin loader: not checked (%s)" % e)
    errors = errors or n == 0
    print("There are errors" if errors else "All OK, but the GPU fell back to the CPU" if fallback else "All OK")
    return 1 if errors else 2 if fallback else 0


if __name__ == "__main__":
    sys.exit(main())
