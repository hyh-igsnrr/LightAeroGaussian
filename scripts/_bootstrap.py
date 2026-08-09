import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PIPELINE_ROOT.parent
LIGHTAERO_ROOT = WORKSPACE_ROOT / "LightAeroGaussian"


def add_workspace_to_path():
    path = str(PIPELINE_ROOT)
    if path not in sys.path:
        sys.path.insert(0, path)


def add_lightaero_to_path():
    path = str(LIGHTAERO_ROOT)
    if path not in sys.path:
        sys.path.insert(0, path)


def lightaero_script(relative_path):
    return LIGHTAERO_ROOT / relative_path



