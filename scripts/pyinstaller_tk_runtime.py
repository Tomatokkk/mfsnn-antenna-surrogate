"""Point a frozen executable at the Tcl/Tk data bundled by PyInstaller."""

import os
import sys
from pathlib import Path


bundle = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
os.environ["TCL_LIBRARY"] = str(bundle / "_tcl_data")
os.environ["TK_LIBRARY"] = str(bundle / "_tk_data")
