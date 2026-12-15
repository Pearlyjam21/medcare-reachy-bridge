"""Where 小慈's robot app is, the one copy of the medicine flow. Importing this makes `medcare_reachy` importable."""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]   # on GitHub this folder is kebbi/ inside the robot app's repository
ROBOT_APP = Path(os.environ.get("MEDCARE_ROBOT_APP")
                 or (REPO if (REPO / "medcare_reachy").is_dir() else "C:/medcareai/medcare-reachy-current"))
sys.path.insert(0, str(ROBOT_APP))
