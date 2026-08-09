import argparse
import subprocess
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from core.config import load_config
from core.station_partition import run_station_partition
from core.station_view_assignment import run_station_view_assignment
from core.clip_blocks import run_clip_blocks
from core.inspect_clipped_blocks import run_inspect_clipped_blocks
from core.importance_scoring import run_importance_scoring
from core.build_lod import run_build_lod
from core.render_video import RENDER_MODES, run_render_video_mode
from scripts.train_vanilla_3dgs_batch import run_batch


def prepared_root(config):
    return Path(config["paths"]["prepared_root"])


def input_roots(config):
    train_root = Path(config["paths"]["original_train_root"])
    return [str(train_root / block) for block in config["matrixcity"]["blocks"]]


def run_python_module(args, cwd=None):
    subprocess.run([sys.executable, *args], cwd=cwd, check=True)


def step_prepare(config):
    args = [
        "-m",
        "core.prepare_matrixcity",
        "--input-roots",
        *input_roots(config),
        "--image-root",
        config["paths"]["existing_image_root"],
        "--output-root",
        config["paths"]["prepared_root"],
        "--test-stride",
        str(config["matrixcity"]["test_stride"]),
        "--downsample-factor",
        str(config["matrixcity"]["downsample_factor"]),
    ]
    run_python_module(args)


def step_visualize_flight_paths(config):
    vis = config["flight_path_vis"]
    args = [
        "-m",
        "core.visualize_flight_paths",
        "--json",
        str(prepared_root(config) / "transforms_train.json"),
        "--output",
        str(prepared_root(config) / "flight_path_vis"),
        "--sample-stride",
        str(vis["sample_stride"]),
        "--arrow-stride",
        str(vis["arrow_stride"]),
    ]
    if vis.get("plot_overview", False):
        args.append("--plot-overview")
    run_python_module(args)


def build_partition_config(config):
    root = prepared_root(config)
    partition = config["partition"]
    return {
        "root": str(root),
        "json_file_path": str(root / "transforms_train.json"),
        "partition_output_dir": str(root / partition["output_dir_name"]),
        "pointcloud_path": config["paths"]["source_pointcloud"],
        **partition,
    }


def step_partition(config):
    run_station_partition(build_partition_config(config))


def step_visualize_block_ranges(config):
    partition_dir = prepared_root(config) / config["partition"]["output_dir_name"]
    args = [
        "-m",
        "core.visualize_block_ranges",
        "--summary",
        str(partition_dir / "partition_station_summary.json"),
    ]
    run_python_module(args)


def build_view_assignment_config(config):
    root = prepared_root(config)
    view = config["view_assignment"]
    return {
        "partition_root": str(root / config["partition"]["output_dir_name"]),
        "output_root": str(root / view["output_dir_name"]),
        **view,
    }


def step_view_assignment(config):
    run_station_view_assignment(build_view_assignment_config(config))


def step_check_train_blocks(config):
    root = prepared_root(config) / config["view_assignment"]["output_dir_name"]
    args = [
        "-m",
        "core.check_train_blocks",
        "--root",
        str(root),
        "--output",
        str(root / "check_report.json"),
    ]
    run_python_module(args)


def step_train_smoke(config):
    smoke = config["train_smoke"]
    source_path = prepared_root(config) / config["view_assignment"]["output_dir_name"] / smoke["block_name"]
    model_path = prepared_root(config) / smoke["output_dir_name"] / f"{smoke['block_name']}_test"
    args = [
        sys.executable,
        "train.py",
        "-s",
        str(source_path),
        "-m",
        str(model_path),
        "--iterations",
        str(smoke["iterations"]),
        "--test_iterations",
        *[str(v) for v in smoke["test_iterations"]],
        "--save_iterations",
        *[str(v) for v in smoke["save_iterations"]],
        "--checkpoint_iterations",
        *[str(v) for v in smoke["checkpoint_iterations"]],
    ]
    if smoke.get("eval", False):
        args.append("--eval")
    if smoke.get("disable_viewer", True):
        args.append("--disable_viewer")
    subprocess.run(args, cwd=config["paths"]["gaussian_splatting_root"], check=True)


def step_train_batch(config, limit=None, dry_run=None, force=None):
    run_batch(config, limit=limit, dry_run=dry_run, force=force)


def step_clip_blocks(config):
    run_clip_blocks(config["clip_blocks"] if "clip_blocks" in config else config)


def step_inspect_clipped_blocks(config):
    run_inspect_clipped_blocks(
        config["inspect_clipped_blocks"]
        if "inspect_clipped_blocks" in config
        else config
    )


def step_importance_scoring(config):
    run_importance_scoring(
        config["importance_scoring"] if "importance_scoring" in config else config
    )


def step_build_lod(config):
    run_build_lod(config["build_lod"] if "build_lod" in config else config)


def step_render_video(config, mode=None, run_dir_name=None):
    render_config = config["render_video"] if "render_video" in config else config
    if run_dir_name:
        render_config = {**render_config, "run_dir_name": run_dir_name}
    run_render_video_mode(render_config, mode=mode)


STEPS = {
    "prepare": step_prepare,
    "visualize-flight-paths": step_visualize_flight_paths,
    "partition": step_partition,
    "visualize-block-ranges": step_visualize_block_ranges,
    "view-assignment": step_view_assignment,
    "check-train-blocks": step_check_train_blocks,
    "train-smoke": step_train_smoke,
    "train-batch": step_train_batch,
    "clip-blocks": step_clip_blocks,
    "inspect-clipped-blocks": step_inspect_clipped_blocks,
    "importance-scoring": step_importance_scoring,
    "build-lod": step_build_lod,
    "render-video": step_render_video,
}


def main():
    parser = argparse.ArgumentParser(description="Run one MatrixCity pipeline step.")
    parser.add_argument("--config", "-c", required=True, help="Unified MatrixCity pipeline YAML.")
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    parser.add_argument("--step", required=True, choices=sorted(STEPS), help="Pipeline step to run.")
    parser.add_argument("--limit", type=int, default=None, help="Limit blocks for train-batch.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=None,
        help="Override YAML dry_run to true for train-batch.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=None,
        help="Override YAML force to true for train-batch.",
    )
    parser.add_argument(
        "--mode",
        choices=RENDER_MODES,
        help=(
            "Override render_video.mode; valid only with --step render-video."
        ),
    )
    parser.add_argument(
        "--run-dir-name",
        help="Render-video output run directory override.",
    )
    args = parser.parse_args()

    config = load_config(args.config, paths_path=args.paths)
    if args.step == "train-batch":
        STEPS[args.step](config, limit=args.limit, dry_run=args.dry_run, force=args.force)
    elif args.step == "render-video":
        STEPS[args.step](
            config,
            mode=args.mode,
            run_dir_name=args.run_dir_name,
        )
    else:
        if args.mode or args.run_dir_name:
            parser.error("--mode/--run-dir-name are only valid for render-video.")
        STEPS[args.step](config)


if __name__ == "__main__":
    main()


