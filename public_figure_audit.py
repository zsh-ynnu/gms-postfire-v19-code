"""Run the optional external panel-layout audit if GMS_PANEL_AUDIT_DIR is set."""
from pathlib import Path
import importlib.util
import os


def require_matplotlib_panel_alignment(*args, **kwargs):
    folder = os.environ.get("GMS_PANEL_AUDIT_DIR")
    if not folder:
        return None
    path = Path(folder) / "audit_panel_alignment.py"
    spec = importlib.util.spec_from_file_location("audit_panel_alignment", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load panel audit from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.require_matplotlib_panel_alignment(*args, **kwargs)
