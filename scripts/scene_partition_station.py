import argparse

from _bootstrap import add_workspace_to_path

add_workspace_to_path()

from core.config import load_config
from core.station_partition import run_station_partition


def main():
    parser = argparse.ArgumentParser(description="Station-aware MatrixCity scene partition.")
    parser.add_argument(
        "--config",
        "-c",
        required=True,
        help="Path to scene_partition_station_matrixcity_big_high.yaml.",
    )
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    args = parser.parse_args()

    config = load_config(args.config, paths_path=args.paths)
    run_station_partition(config)


if __name__ == "__main__":
    main()

