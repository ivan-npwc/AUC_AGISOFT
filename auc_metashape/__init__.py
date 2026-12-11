# -*- coding: utf-8 -*-
"""
AUC - Agisoft Metashape Professional plugin: counting Steller sea lions and northern fur seals,
adults and pups, on the orthomosaic (GPU or CPU). Importing this package inside Metashape adds
the menu "AUC".
"""
import sys


def register():
    import Metashape
    from auc_metashape import hexagons_tool, plugin
    for mod in (plugin, hexagons_tool):
        try:
            Metashape.app.removeMenuItem(mod.MENU)
        except Exception:
            pass
    # the dialog is looked up at click time, so "Reload code" takes effect without re-adding the menu
    Metashape.app.addMenuItem(plugin.MENU, lambda: sys.modules["auc_metashape.plugin"].show_dialog())
    Metashape.app.addMenuItem(hexagons_tool.MENU, lambda: sys.modules["auc_metashape.hexagons_tool"].show_dialog())


try:
    import Metashape as _ms  # noqa: F401  (only present inside Metashape)
    _IN_METASHAPE = True
except ImportError:
    _IN_METASHAPE = False

if _IN_METASHAPE:
    try:
        register()
        from auc_metashape.common import REPO
        print("AUC plugin (sea lions and fur seals) loaded from", REPO)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("AUC plugin failed to load:", e)
