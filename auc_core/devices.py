# -*- coding: utf-8 -*-
"""
GPUs and other devices the onnxruntime builds can use on Windows, without numpy or onnxruntime (the installer
loads this file before they are installed):
  - DirectML (onnxruntime-directml, any DirectX 12 GPU: AMD, Intel, NVIDIA): the DirectX adapters in the order
    DirectML numbers them (device_id). On a laptop adapter 0 is often the integrated GPU, so the default is the
    adapter with the most own memory (the discrete GPU);
  - OpenVINO (onnxruntime-openvino with the openvino runtime, Intel): its devices CPU, GPU (GPU.0 the integrated,
    GPU.1 a discrete Intel Arc), NPU.
"""
import os
import sys

VENDORS = {0x10DE: "NVIDIA", 0x1002: "AMD", 0x1022: "AMD", 0x8086: "Intel", 0x1414: "Microsoft"}
_CACHE = {}


def dml_adapters():
    """DirectX adapters as DirectML numbers them: [(index, name, own memory in MB, vendor)]; the software adapter
    (Microsoft Basic Render Driver) left out. [] if DXGI cannot be asked."""
    if "dml" in _CACHE:
        return _CACHE["dml"]
    out = []
    try:
        import ctypes
        from ctypes import wintypes

        class GUID(ctypes.Structure):
            _fields_ = [("Data1", ctypes.c_ulong), ("Data2", ctypes.c_ushort), ("Data3", ctypes.c_ushort),
                        ("Data4", ctypes.c_ubyte * 8)]

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

        class DESC1(ctypes.Structure):
            _fields_ = [("Description", wintypes.WCHAR * 128), ("VendorId", wintypes.UINT),
                        ("DeviceId", wintypes.UINT), ("SubSysId", wintypes.UINT), ("Revision", wintypes.UINT),
                        ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                        ("SharedSystemMemory", ctypes.c_size_t), ("AdapterLuid", LUID), ("Flags", wintypes.UINT)]

        def method(obj, index, *argtypes):
            vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[index])

        iid = GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
        dxgi = ctypes.WinDLL("dxgi")
        dxgi.CreateDXGIFactory1.argtypes = [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
        factory = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) == 0 and factory.value:
            enum = method(factory, 12, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))   # IDXGIFactory1::EnumAdapters1
            i = 0
            while i < 16:
                ad = ctypes.c_void_p()
                if enum(factory, i, ctypes.byref(ad)) != 0 or not ad.value:   # DXGI_ERROR_NOT_FOUND: no more
                    break
                d = DESC1()
                if method(ad, 10, ctypes.POINTER(DESC1))(ad, ctypes.byref(d)) == 0 and not d.Flags & 2:  # GetDesc1
                    out.append((i, d.Description.strip(), int(d.DedicatedVideoMemory // 2 ** 20),
                                VENDORS.get(d.VendorId, "0x%04X" % d.VendorId)))
                method(ad, 2)(ad)                                              # Release
                i += 1
            method(factory, 2)(factory)
    except Exception:
        pass
    _CACHE["dml"] = out
    return out


def best_dml_adapter():
    """The DirectML device_id of the adapter with the most own memory (a discrete GPU before an integrated one)."""
    a = dml_adapters()
    return max(a, key=lambda t: (t[2], -t[0]))[0] if a else 0


def adapter_text(a):
    return "%s (%s)" % (a[1], "%.0f GB" % (a[2] / 1024.0) if a[2] >= 1024 else "%d MB" % a[2])


def openvino_libs():
    """Puts the DLLs of the openvino package (openvino/libs) on the DLL search path: the OpenVINO build of
    onnxruntime loads them from there. Returns the folder, or None if openvino is not installed."""
    if "ov_libs" in _CACHE:
        return _CACHE["ov_libs"]
    libs = None
    try:
        import importlib.util
        spec = importlib.util.find_spec("openvino")
        if spec is not None and spec.origin:
            d = os.path.join(os.path.dirname(spec.origin), "libs")
            if os.path.isdir(d):
                libs = d
                try:
                    os.add_dll_directory(d)
                except Exception:
                    pass
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass
    _CACHE["ov_libs"] = libs
    return libs


def openvino_devices():
    """OpenVINO devices: [(name: CPU / GPU / GPU.0 / GPU.1 / NPU, full name)]; [] if OpenVINO is missing."""
    if "ov" in _CACHE:
        return _CACHE["ov"]
    out = []
    if openvino_libs():
        try:
            import openvino as ov
            core = ov.Core()
            for dname in core.available_devices:
                try:
                    full = str(core.get_property(dname, "FULL_DEVICE_NAME"))
                except Exception:
                    full = dname
                out.append((dname, full))
        except Exception as e:
            print("AUC: OpenVINO devices not listed (%s)" % e, file=sys.stderr)
    _CACHE["ov"] = out
    return out


def best_openvino_device():
    """An Intel GPU (a discrete Arc before the integrated one), else the CPU. Never the NPU by itself: on the
    Core Ultra NPU the models ran no faster than on the CPU and one of them failed."""
    gpus = [d for d in openvino_devices() if d[0].startswith("GPU") and "intel" in d[1].lower()]
    gpus.sort(key=lambda d: ("dgpu" not in d[1].lower(), d[0]))
    return gpus[0][0] if gpus else "CPU"


def openvino_cache_dir():
    """Folder for the compiled models of OpenVINO (a GPU compiles a model for seconds; then it is read from here),
    or None. An ASCII path only: OpenVINO may not open others."""
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    d = os.path.join(base, "AUC", "openvino_cache")
    try:
        d.encode("ascii")
        os.makedirs(d, exist_ok=True)
        return d
    except Exception:
        return None
