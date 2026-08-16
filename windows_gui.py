"""Double-clickable launcher for the Windows CST desktop control panel."""

import os
import shutil
import sys
from pathlib import Path

from windows_cst_runner.gui import launch


def default_config_path() -> Path:
    if not getattr(sys, "frozen", False):
        return Path(__file__).resolve().parent / "configs" / "antenna1_smoke.json"
    bundle_root = Path(getattr(sys, "_MEIPASS"))
    bundled = bundle_root / "configs" / "antenna1_smoke.json"
    user_root = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "MFSNN-Antenna"
    user_root.mkdir(parents=True, exist_ok=True)
    target = user_root / "antenna1_smoke.json"
    if not target.exists():
        shutil.copy2(bundled, target)
    return target


if __name__ == "__main__":
    launch(default_config_path())
