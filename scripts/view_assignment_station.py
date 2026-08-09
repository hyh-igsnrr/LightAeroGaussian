import argparse

from _bootstrap import add_workspace_to_path

add_workspace_to_path()

from core.config import load_config
from core.station_view_assignment import run_station_view_assignment


def main():
    parser = argparse.ArgumentParser(description="Convert station partition blocks to train blocks.")
    parser.add_argument(
        "--config",
        "-c",
        required=True,
        help="Path to view_assignment_station_matrixcity_big_high.yaml.",
    )
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    args = parser.parse_args()

    config = load_config(args.config, paths_path=args.paths)
    run_station_view_assignment(config)


if __name__ == "__main__":
    main()

