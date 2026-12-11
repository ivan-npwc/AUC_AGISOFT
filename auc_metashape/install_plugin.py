# -*- coding: utf-8 -*-
"""
Creates a small loader in Metashape's autostart scripts folder of this Windows user that loads the AUC plugin
straight from this folder. The code stays here: after editing files use "Reload code" in the plugin window
(or restart Metashape). install_metashape.bat runs this through tools/install.py.

Usage: python install_plugin.py [scripts_folder]
Default folder: %LOCALAPPDATA%\\Agisoft\\Metashape Pro\\scripts
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOADER_NAME = "auc_loader.py"

LOADER = '''# -*- coding: utf-8 -*-
# Loader of the AUC plugin (sea lions and fur seals). Created by install_metashape.bat - delete this file to disable.
import os
import sys
REPO = {repo!r}
if not os.path.isdir(os.path.join(REPO, "auc_metashape")):
    print("AUC plugin folder not found: %s - run install_metashape.bat from the plugin's new folder." % REPO)
else:
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    try:
        import auc_metashape  # noqa: F401  (adds the "AUC" menu)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("AUC plugin failed to load:", e)
'''


def scripts_dir():
    """Metashape Professional's autostart scripts folder of this Windows user."""
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    return os.path.join(base, "Agisoft", "Metashape Pro", "scripts")


def loader_path(dst=None):
    return os.path.join(dst or scripts_dir(), LOADER_NAME)


def loader_repo(path=None):
    """The plugin folder an existing loader points to, or None."""
    path = path or loader_path()
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("REPO = "):
                    import ast
                    return ast.literal_eval(line[len("REPO = "):].strip())
    except Exception:
        pass
    return None


def write_loader(dst=None):
    dst = dst or scripts_dir()
    os.makedirs(dst, exist_ok=True)
    path = loader_path(dst)
    with open(path, "w", encoding="utf-8") as f:
        f.write(LOADER.format(repo=REPO))
    return path


def main():
    try:                                 # output redirected to a file: no crash on a path with non-Latin letters
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    path = write_loader(sys.argv[1] if len(sys.argv) > 1 else None)
    print("Plugin loader:", path)
    print("Plugin code:", REPO)


if __name__ == "__main__":
    main()
