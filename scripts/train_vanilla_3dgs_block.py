import argparse
import subprocess
import sys
from pathlib import Path

from _bootstrap import add_workspace_to_path

add_workspace_to_path()

from core.config import load_config


def _list_arg(values):
    return [str(value) for value in values]


def main():
    parser = argparse.ArgumentParser(description="Run one vanilla 3DGS block training job.")
    parser.add_argument("--config", "-c", required=True, help="Path to train_vanilla_3dgs_smoke.yaml.")
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    args = parser.parse_args()

    config = load_config(args.config, paths_path=args.paths)

    train_root = Path(config["gaussian_splatting_root"])
    command = [
        sys.executable,
        "train.py",
        "-s",
        config["source_path"],
        "-m",
        config["model_path"],
        "--iterations",
        str(config.get("iterations", 100)),
        "--test_iterations",
        *_list_arg(config.get("test_iterations", [100])),
        "--save_iterations",
        *_list_arg(config.get("save_iterations", [100])),
        "--checkpoint_iterations",
        *_list_arg(config.get("checkpoint_iterations", [100])),
    ]
    if config.get("eval", False):
        command.append("--eval")
    if config.get("disable_viewer", True):
        command.append("--disable_viewer")

    subprocess.run(command, cwd=train_root, check=True)


if __name__ == "__main__":
    main()



