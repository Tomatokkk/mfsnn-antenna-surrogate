"""Double-clickable launcher for the Windows CST desktop control panel."""

import sys
from pathlib import Path

from windows_cst_runner.gui import launch


def default_config_path() -> Path:
    if not getattr(sys, "frozen", False):
        return Path(__file__).resolve().parent / "configs" / "antenna1_fgsa_pca.json"
    bundle_root = Path(getattr(sys, "_MEIPASS"))
    # The bundled template is read-only.  The first save materializes both the
    # experiment and its recipe under the user-selected external workspace.
    return bundle_root / "configs" / "antenna1_fgsa_pca.json"


if __name__ == "__main__":
    launch(default_config_path(), prompt_on_start=True)
