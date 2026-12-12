# -*- coding: utf-8 -*-
"""
Installer of the AUC plugin; install_metashape.bat runs it with Metashape's own python.exe.

1. Registers the plugin for this Windows user: the loader auc_loader.py in
   %LOCALAPPDATA%\\Agisoft\\Metashape Pro\\scripts, pointing to this folder.
2. Installs into Metashape's Python one onnxruntime build, and numpy and opencv-python-headless if missing:
     1 - NVIDIA GPU (CUDA): onnxruntime-gpu with CUDA and cuDNN as pip packages (about 1.5 GB; no CUDA Toolkit;
         on Python 3.8 / 3.9 onnxruntime-gpu 1.19, and its CUDA 12 packages by name: CUDA12_PKGS)
     2 - any DirectX 12 GPU (DirectML): onnxruntime-directml
     3 - CPU only: onnxruntime
   Metashape is usually in Program Files: then Windows asks for administrator rights for this step only, so the
   loader stays with the user who started the installer. Offline: the wheel files in the folder "wheels" next
   to install_metashape.bat are used instead of the internet (README, Installation).
3. Checks the models (tools/selfcheck.py). If CUDA does not run on this computer, offers DirectML.

    python install.py [1|2|3|0|check] [--yes] [--reinstall] [--dry-run]
      0        keep the installed onnxruntime: only register the plugin and check
      check    only check, change nothing
      --yes    no questions: the recommended build (or the one given), DirectML if CUDA fails
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
for _s in (sys.stdout, sys.stderr):      # output redirected to a file uses the ANSI code page: no crash on a path
    try:                                 # with letters it lacks
        _s.reconfigure(errors="replace")
    except Exception:
        pass

BUILDS = {"1": ("onnxruntime-gpu[cuda,cudnn]", "onnxruntime-gpu", "NVIDIA GPU (CUDA)"),
          "2": ("onnxruntime-directml", "onnxruntime-directml", "any DirectX 12 GPU (DirectML)"),
          "3": ("onnxruntime", "onnxruntime", "CPU only")}
ORT_DISTS = ("onnxruntime", "onnxruntime-gpu", "onnxruntime-directml")
# onnxruntime-gpu >= 1.21 brings the CUDA and cuDNN DLLs as pip packages through the extras [cuda,cudnn]. The newest
# one for Python 3.8 / 3.9 (Metashape 2.0 - 2.2) is 1.19.2, a CUDA 12 build without these extras: pip installs it
# without the DLLs and its CUDA provider does not load (LoadLibrary error 126). Then the same packages go by name.
CUDA12_PKGS = ["nvidia-cuda-nvrtc-cu12~=12.0", "nvidia-cuda-runtime-cu12~=12.0", "nvidia-cufft-cu12~=11.0",
               "nvidia-curand-cu12~=10.0", "nvidia-cudnn-cu12~=9.0"]
NO_WINDOW = 0x08000000


def say(*a):
    print(*a, flush=True)


def ask(prompt, default=""):
    try:
        v = input(prompt).strip()
    except EOFError:
        return default
    return v or default


def _out(cmd, timeout=60):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW,
                              errors="replace").stdout
    except Exception:
        return ""


def pip_env():
    # packages in the user folder (%APPDATA%\Python\...) would count as installed and be skipped
    return dict(os.environ, PYTHONNOUSERSITE="1", PIP_DISABLE_PIP_VERSION_CHECK="1")


STATE_CODE = r"""
import json, importlib.metadata as md
r = {"dists": {}}
for d in ("onnxruntime", "onnxruntime-gpu", "onnxruntime-directml", "numpy", "opencv-python-headless",
          "opencv-python", "opencv-contrib-python", "opencv-contrib-python-headless"):
    try:
        r["dists"][d] = md.version(d)
    except Exception:
        pass
for mod in ("numpy", "cv2", "onnxruntime"):
    try:
        m = __import__(mod)
        r[mod] = getattr(m, "__version__", "?")
        if mod == "onnxruntime":
            r["providers"] = m.get_available_providers()
    except Exception as e:
        r[mod + "_error"] = "%s: %s" % (type(e).__name__, e)
print(json.dumps(r))
"""


def state():
    """What Metashape's Python has now (a fresh process, without the user folder)."""
    try:
        txt = subprocess.run([sys.executable, "-I", "-c", STATE_CODE], capture_output=True, text=True, timeout=120,
                             env=pip_env(), errors="replace").stdout
        return json.loads(txt.strip().splitlines()[-1])
    except Exception as e:
        return {"dists": {}, "error": str(e)}


def state_text(st):
    d = st.get("dists", {})
    ort = [("%s %s" % (k, d[k])) for k in ORT_DISTS if k in d]
    lines = ["  onnxruntime: %s" % (", ".join(ort) or "not installed")]
    if st.get("providers"):
        lines.append("  devices of onnxruntime: %s" % ", ".join(p.replace("ExecutionProvider", "")
                                                            for p in st["providers"]))
    for mod in ("onnxruntime", "numpy", "cv2"):
        if st.get(mod + "_error"):
            lines.append("  %s does not load: %s" % (mod, st[mod + "_error"]))
    lines.append("  numpy: %s, opencv: %s" % (st.get("numpy", "not installed"), st.get("cv2", "not installed")))
    if len(ort) > 1:
        lines.append("  WARNING: several onnxruntime builds are installed - they overwrite each other's files. "
                     "Choose a build to install it alone.")
    return "\n".join(lines)


def gpus():
    """([(NVIDIA name, driver)], [other display adapters])."""
    nv = []
    for line in _out(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], 20).splitlines():
        if "," in line:
            name, drv = line.rsplit(",", 1)
            nv.append((name.strip(), drv.strip()))
    other = []
    txt = _out(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }"], 30)
    for line in txt.splitlines():
        n = line.strip()
        if n and "nvidia" not in n.lower() and not any(w in n.lower() for w in ("basic", "remote", "virtual")):
            other.append(n)
    return nv, other


def recommend(nv, other):
    if nv:
        return "1"
    if any(w in n.lower() for n in other for w in ("radeon", "amd", "arc")):
        return "2"
    return "3"


def site_dir():
    import sysconfig
    return sysconfig.get_paths()["purelib"]


def can_write(d):
    # not tempfile.mkstemp: on Windows it retries "access denied" up to 2^31 times in a folder it cannot write
    p = os.path.join(d, "auc_write_test_%d_%s.tmp" % (os.getpid(), os.urandom(4).hex()))
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except OSError:
        return False
    os.close(fd)
    try:
        os.remove(p)
    except OSError:
        pass
    return True


def is_admin():
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def metashape_running():
    return "metashape.exe" in _out(["tasklist", "/FI", "IMAGENAME eq metashape.exe", "/NH"], 30).lower()


def wheels_dir():
    d = os.path.join(ROOT, "wheels")
    return d if os.path.isdir(d) and any(f.lower().endswith(".whl") for f in os.listdir(d)) else None


def pip_src():
    return ["--no-index", "--find-links", wheels_dir()] if wheels_dir() else []


def pe_imports(path):
    """The DLLs a Windows DLL imports (its import table and delay-load table), lower case. Not the strings in
    it: onnxruntime 1.3x names DLLs of other CUDA versions too, for its own search."""
    import struct
    with open(path, "rb") as f:
        b = f.read()
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    if b[pe:pe + 4] != b"PE\0\0":
        return []
    nsec, opt_size = struct.unpack_from("<H", b, pe + 6)[0], struct.unpack_from("<H", b, pe + 20)[0]
    opt = pe + 24
    dd = opt + (112 if struct.unpack_from("<H", b, opt)[0] == 0x20B else 96)   # data directories, PE32+ / PE32
    secs = [struct.unpack_from("<IIII", b, opt + opt_size + 40 * i + 8) for i in range(nsec)]

    def off(rva):                                    # RVA -> file offset
        for vsize, va, rsize, raw in secs:
            if va <= rva < va + max(vsize, rsize):
                return rva - va + raw
        return None

    out = []
    for idx, size, name_at in ((1, 20, 12), (13, 32, 4)):      # import descriptors, delay-load descriptors
        rva = struct.unpack_from("<I", b, dd + 8 * idx)[0]
        o = off(rva) if rva else None
        while o is not None and o + size <= len(b) and any(b[o:o + size]):
            n = off(struct.unpack_from("<I", b, o + name_at)[0])
            if n is not None:
                out.append(b[n:b.index(b"\0", n)].decode("ascii", "replace").lower())
            o += size
    return out


def ort_gpu_has_cuda_extra():
    """True if the installed onnxruntime-gpu brings its CUDA DLLs through the extras [cuda,cudnn] (>= 1.21)."""
    import glob
    for meta in glob.glob(os.path.join(site_dir(), "onnxruntime_gpu-*.dist-info", "METADATA")):
        with open(meta, encoding="utf-8", errors="replace") as f:
            if any(line.strip().lower() == "provides-extra: cuda" for line in f):
                return True
    return False


def cuda_libs_missing():
    """(CUDA major version, [the DLLs the CUDA provider of the installed onnxruntime-gpu imports that are nowhere:
    not in the nvidia pip packages, CUDA_PATH or PATH]); (None, []) without onnxruntime-gpu."""
    import re
    dll = os.path.join(site_dir(), "onnxruntime", "capi", "onnxruntime_providers_cuda.dll")
    try:
        imports = pe_imports(dll)
    except Exception:
        return None, []
    pat = re.compile(r"(cudart64|cublaslt64|cublas64|cudnn64|cufft64|curand64)_(\d+)\.dll$")
    names = sorted(set(n for n in imports if pat.match(n)))
    # the CUDA version: from the runtime or cuBLAS, whose DLL number is the CUDA major version (cudart64_110 = 11)
    major = next((pat.match(n).group(2)[:2] for k in ("cudart64", "cublas64", "cublaslt64") for n in names
                  if n.startswith(k + "_")), None)
    dirs = [os.path.dirname(dll)]
    for dp, _, fn in os.walk(os.path.join(site_dir(), "nvidia")):
        if any(f.lower().endswith(".dll") for f in fn):
            dirs.append(dp)
    if os.environ.get("CUDA_PATH"):
        dirs.append(os.path.join(os.environ["CUDA_PATH"], "bin"))
    dirs += [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    have = set()
    for d in dirs:
        try:
            have.update(f.lower() for f in os.listdir(d))
        except OSError:
            pass
    return major, [n for n in names if n not in have]


def add_cuda_libs(env, dry=False):
    """The CUDA and cuDNN DLLs of the installed onnxruntime-gpu, as pip packages, if they are missing (see
    CUDA12_PKGS). Returns 0 if they are there now. Not for onnxruntime-gpu >= 1.21: its extras bring them."""
    if ort_gpu_has_cuda_extra():
        return 0
    major, miss = cuda_libs_missing()
    if not miss:
        return 0
    say("The CUDA provider of onnxruntime needs %s - not installed." % ", ".join(miss))
    if major != "12":
        say("These are CUDA %s libraries: install the CUDA Toolkit and cuDNN of that version from nvidia.com, or\n"
            "choose DirectML (2)." % (major or "?"))
        return 1
    cmd = [sys.executable, "-I", "-m", "pip", "install", "--no-warn-script-location"] + pip_src() + CUDA12_PKGS
    say("Installing them (about 1.5 GB):\n> " + subprocess.list2cmdline(cmd))
    if dry:
        return 0
    rc = subprocess.call(cmd, env=env)
    if rc != 0:
        say("\npip failed (exit code %d)." % rc)
        return rc
    _, miss = cuda_libs_missing()
    if miss:
        say("Still missing: %s." % ", ".join(miss))
        return 1
    return 0


def pip_commands(choice, st, reinstall=False):
    """The pip commands that install the build `choice` ([] if it is installed and works)."""
    spec, dist, _ = BUILDS[choice]
    d = st.get("dists", {})
    ort_ok = (dist in d and "providers" in st and not reinstall
              and not [k for k in ORT_DISTS if k in d and k != dist])
    pkgs = [] if ort_ok else [spec]
    if "numpy" not in st:
        pkgs.append("numpy")
    if "cv2" not in st and not any(k.startswith("opencv") for k in d):
        pkgs.append("opencv-python-headless")    # an opencv already there is kept: two opencv packages clash
    if not pkgs:
        return []
    py = [sys.executable, "-I", "-m", "pip"]
    src = pip_src()
    cmds = []
    rm = [k for k in ORT_DISTS if k in d]
    if rm and not ort_ok:                        # only one onnxruntime build at a time: they share files
        cmds.append(py + ["uninstall", "-y"] + rm)
    cmds.append(py + ["install", "--no-warn-script-location"] + src + pkgs)
    return cmds


def install_packages(choice, reinstall=False, dry=False):
    """Runs pip in this process (it must be able to write to Metashape's Python). Returns 0 if all went well."""
    env = pip_env()
    if not dry and subprocess.call([sys.executable, "-I", "-m", "pip", "--version"], env=env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0:
        say("pip is missing in Metashape's Python: installing it (ensurepip)")
        subprocess.call([sys.executable, "-I", "-m", "ensurepip", "--upgrade"], env=env)
    st = state()
    cmds = pip_commands(choice, st, reinstall)
    if not cmds:
        say("%s is installed already (install_metashape.bat %s --reinstall installs it again)."
            % (BUILDS[choice][1], choice))
        return add_cuda_libs(env, dry) if choice == "1" else 0
    if wheels_dir():
        say("Offline: the packages come from %s" % wheels_dir())
    for cmd in cmds:
        say("> " + subprocess.list2cmdline(cmd))
        if dry:
            continue
        rc = subprocess.call(cmd, env=env)
        if rc != 0 and "install" in cmd:
            say("\npip failed (exit code %d). Without the internet put the packages into the folder wheels next to "
                "install_metashape.bat (README, Installation)." % rc)
            return rc
    if choice == "1" and not dry:
        rc = add_cuda_libs(env)
        if rc != 0:
            return rc
    if dry:
        return 0
    st = state()
    if BUILDS[choice][1] not in st.get("dists", {}) or "providers" not in st:
        say(state_text(st))
        say("onnxruntime does not load after the installation.")
        return 1
    return 0


def run_elevated(args, verb="runas"):
    """This Python with `args`, as administrator (Windows asks): waits, returns the exit code, or None if the
    rights were not given."""
    import ctypes
    from ctypes import wintypes

    class SEI(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("fMask", ctypes.c_ulong), ("hwnd", wintypes.HWND),
                    ("lpVerb", wintypes.LPCWSTR), ("lpFile", wintypes.LPCWSTR), ("lpParameters", wintypes.LPCWSTR),
                    ("lpDirectory", wintypes.LPCWSTR), ("nShow", ctypes.c_int), ("hInstApp", wintypes.HINSTANCE),
                    ("lpIDList", ctypes.c_void_p), ("lpClass", wintypes.LPCWSTR), ("hkeyClass", wintypes.HKEY),
                    ("dwHotKey", wintypes.DWORD), ("hIconOrMonitor", wintypes.HANDLE), ("hProcess", wintypes.HANDLE)]
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    shell32.ShellExecuteExW.argtypes = [ctypes.POINTER(SEI)]
    shell32.ShellExecuteExW.restype = wintypes.BOOL
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    sei = SEI()
    sei.cbSize = ctypes.sizeof(SEI)
    sei.fMask = 0x40                                   # SEE_MASK_NOCLOSEPROCESS
    sei.lpVerb = verb
    sei.lpFile = sys.executable
    sei.lpParameters = subprocess.list2cmdline(args)
    sei.lpDirectory = ROOT
    sei.nShow = 1
    if not shell32.ShellExecuteExW(ctypes.byref(sei)):
        say("Administrator rights were not given (error %d)." % ctypes.get_last_error())
        return None
    kernel32.WaitForSingleObject(sei.hProcess, 0xFFFFFFFF)
    code = wintypes.DWORD()
    kernel32.GetExitCodeProcess(sei.hProcess, ctypes.byref(code))
    kernel32.CloseHandle(sei.hProcess)
    return int(code.value)


def install(choice, reinstall=False, dry=False):
    """The packages of the build `choice`, as administrator if Metashape's Python is not writable."""
    if metashape_running() and not dry:
        say("\nMetashape is running: close it first (its Python keeps the onnxruntime files open).")
        while metashape_running():
            if ask("Close Metashape and press Enter (q - stop): ", "q").lower() == "q":
                return 1
    if can_write(site_dir()) or dry:
        return install_packages(choice, reinstall, dry)
    say("\nMetashape's Python is in a protected folder (%s): Windows now asks for administrator rights; the\n"
        "packages are installed in a second window." % site_dir())
    args = ["-I", os.path.abspath(__file__), "--pip", choice] + (["--reinstall"] if reinstall else [])
    rc = run_elevated(args)
    if rc is None:
        say("The packages were not installed. Run install_metashape.bat again and allow the changes, or ask an "
            "administrator to run it.")
        return 1
    if rc != 0:
        say("The installation as administrator failed (exit code %d): see its window." % rc)
    return rc


def selfcheck():
    """0 all OK, 2 the GPU fell back to the CPU, 1 errors."""
    return subprocess.call([sys.executable, "-I", os.path.join(ROOT, "tools", "selfcheck.py")], env=pip_env())


def main(argv):
    flags = {a for a in argv if a.startswith("--")}
    pos = [a for a in argv if not a.startswith("--")]
    reinstall, dry, yes = "--reinstall" in flags, "--dry-run" in flags, "--yes" in flags
    if "--pip" in flags:                       # the second window, as administrator
        choice = pos[0] if pos else ""
        rc = install_packages(choice, reinstall) if choice in BUILDS else 1
        say("\nDone." if rc == 0 else "\nFailed (exit code %d)." % rc)
        if rc != 0:
            ask("Press Enter to close this window.")
        return rc
    choice = pos[0].lower() if pos else None
    if choice not in (None, "0", "check") and choice not in BUILDS:
        say("Unknown choice %r: 1, 2, 3, 0 or check." % choice)
        return 1
    from auc_metashape.install_plugin import loader_path, loader_repo, write_loader
    say("AUC plugin: %s" % ROOT)
    say("Metashape's Python: %s (Python %s)" % (sys.executable, sys.version.split()[0]))
    sd = site_dir()
    say("Its packages: %s (%s)" % (sd, "writable" if can_write(sd) else "needs administrator rights"))
    st = state()
    say("Now:\n" + state_text(st))
    nv, other = gpus()
    say("GPUs: %s" % ("; ".join(["%s (NVIDIA driver %s)" % g for g in nv] + other) or "none found"))
    if choice == "check":
        lp = loader_path()
        say("Plugin loader: %s" % (lp if loader_repo(lp) else "%s - missing" % lp))
        return selfcheck()

    # 1. the plugin for this Windows user
    if dry:
        say("Would write the loader %s" % loader_path())
    else:
        say("\nPlugin loader for the Windows user %s: %s" % (os.environ.get("USERNAME", "?"), write_loader()))
    if is_admin() and not dry:
        say("(The installer runs as administrator: the loader went to the profile of this account. If you log in\n"
            " to Windows as another user, run install_metashape.bat there too, by a plain double click.)")

    # 2. the onnxruntime build
    rec = recommend(nv, other)
    if choice is None:
        have = [k for k in ORT_DISTS if k in st.get("dists", {})]
        say("\nWhich onnxruntime build:")
        for k, (_, dist, text) in BUILDS.items():
            say("  %s - %s%s" % (k, text, "   [recommended here]" if k == rec else ""))
        if have:
            say("  0 - keep the installed one (%s): only register the plugin and check" % ", ".join(have))
        choice = rec if yes else ask("Choice [%s]: " % rec, rec)
        while choice not in BUILDS and not (choice == "0" and have):
            choice = ask("Choice 1, 2, 3%s: " % (" or 0" if have else ""), rec)
    if choice != "0":
        rc = install(choice, reinstall, dry)
        if rc != 0:
            return rc
    if dry:
        return 0

    # 3. the check; CUDA that does not work -> DirectML
    say("\nChecking the models (tools/selfcheck.py)...")
    rc = selfcheck()
    st = state()
    if rc == 2 and "onnxruntime-gpu" in st.get("dists", {}):
        _, miss = cuda_libs_missing()
        if miss:
            say("\nCUDA does not run on this computer: the CUDA libraries %s are missing (see above).\n"
                "Run install_metashape.bat 1 again with the internet. The DirectML build runs on any DirectX 12 GPU."
                % ", ".join(miss))
        else:
            say("\nCUDA does not run on this computer (see above). Usually the NVIDIA driver is too old (update it "
                "from\nnvidia.com) or the GPU is too old for this CUDA version. The DirectML build runs on any "
                "DirectX 12 GPU.")
        if (yes or ask("Install the DirectML build instead? [Y/n]: ", "y").lower().startswith("y")) \
                and install("2", False, False) == 0:
            say("\nChecking the models again...")
            rc = selfcheck()
    if rc == 0:
        say("\nAll done. Start Metashape: menu AUC > Count sea lions and fur seals...")
    elif rc == 2:
        say("\nThe plugin works, but on the CPU only (slower).")
        rc = 0
    else:
        say("\nThere are errors (above).")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
