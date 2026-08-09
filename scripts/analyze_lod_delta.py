import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from core.config import load_config, read_yaml


PERCENTILES = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]


def percentile_summary(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {}
    result = {
        f"p{percentile:g}": float(np.percentile(values, percentile))
        for percentile in PERCENTILES
    }
    result["mean"] = float(np.mean(values))
    result["std"] = float(np.std(values))
    return result


def rounded_summary(values, digits=6):
    return {key: round(value, digits) for key, value in values.items()}


def resolve_lod_root(args):
    if args.lod_root:
        return Path(args.lod_root)
    if not args.config:
        raise ValueError("Either --lod-root or --config is required.")

    paths_path = args.paths
    if paths_path is None:
        raw_config = read_yaml(args.config)
        selected = raw_config.get("paths_config")
        if selected:
            candidate = PIPELINE_ROOT / selected
            if candidate.name == "paths.yaml":
                local_candidate = candidate.with_name("paths_local.yaml")
                if local_candidate.exists():
                    candidate = local_candidate
            if candidate.exists():
                paths_path = str(candidate)

    config = load_config(args.config, paths_path=paths_path)
    render_config = config.get("render_video", config)
    if "lod_root" not in render_config:
        raise KeyError(f"Config does not contain render_video.lod_root: {args.config}")
    return Path(render_config["lod_root"])


def load_lod_info(lod_root, lod_info_name):
    path = lod_root / lod_info_name
    if not path.exists():
        raise FileNotFoundError(f"LoD info file not found: {path}")
    return torch.load(path, map_location="cpu")


def load_block_xy_area(lod_root):
    path = lod_root / "boxs_vertex.npy"
    if not path.exists():
        raise FileNotFoundError(f"Block box file not found: {path}")
    boxes = np.load(path)
    mins = boxes.min(axis=1)
    maxs = boxes.max(axis=1)
    xy_extents = np.maximum(maxs[:, :2] - mins[:, :2], 1e-6)
    xy_area = xy_extents[:, 0] * xy_extents[:, 1]
    return xy_area, xy_extents


def analyze_lod_delta(lod_root, lod_info_name, geometric_error_scale):
    lod_dict = load_lod_info(lod_root, lod_info_name)
    length_list = lod_dict["length_list"]
    xy_area, xy_extents = load_block_xy_area(lod_root)
    block_count = int(xy_area.shape[0])

    levels = [
        key
        for key, lengths in length_list.items()
        if str(key).startswith("lod") and len(lengths) > 0
    ]
    levels = sorted(levels, key=lambda name: int(str(name)[3:]))

    per_level = {}
    for level in levels:
        counts = np.asarray(length_list[level], dtype=np.float64)
        if counts.shape[0] != block_count:
            raise ValueError(
                f"{level} has {counts.shape[0]} blocks, but boxs_vertex has "
                f"{block_count} blocks."
            )
        safe_counts = np.maximum(counts, 1.0)
        delta = np.sqrt(xy_area / safe_counts) * float(geometric_error_scale)
        per_level[level] = {
            "block_count": int(counts.shape[0]),
            "total_gaussians": int(np.sum(counts)),
            "count_per_block": percentile_summary(counts),
            "delta_l": percentile_summary(delta),
        }

    return {
        "lod_root": str(lod_root),
        "lod_info_name": lod_info_name,
        "geometric_error_source": "block_xy_spacing",
        "geometric_error_scale": float(geometric_error_scale),
        "block_count": block_count,
        "block_xy_extent_x": percentile_summary(xy_extents[:, 0]),
        "block_xy_extent_y": percentile_summary(xy_extents[:, 1]),
        "block_xy_area": percentile_summary(xy_area),
        "levels": per_level,
    }


def print_table(summary):
    print(f"LoD root: {summary['lod_root']}")
    print(f"LoD info: {summary['lod_info_name']}")
    print(
        "delta_l = sqrt(block_xy_area / lod_gaussian_count) "
        f"* {summary['geometric_error_scale']}"
    )
    print(f"blocks: {summary['block_count']}")
    area = rounded_summary(summary["block_xy_area"], digits=4)
    print(
        "block_xy_area: "
        f"p50={area['p50']}, p90={area['p90']}, "
        f"p95={area['p95']}, max={area['p100']}"
    )
    print()
    print(
        "level  total_gaussians  count_p50  count_p90  count_p95  "
        "delta_p50  delta_p90  delta_p95  delta_p99  delta_max"
    )
    print("-" * 104)
    for level, item in summary["levels"].items():
        counts = item["count_per_block"]
        delta = item["delta_l"]
        print(
            f"{level:<6}"
            f"{item['total_gaussians']:>16}"
            f"{counts['p50']:>11.0f}"
            f"{counts['p90']:>11.0f}"
            f"{counts['p95']:>11.0f}"
            f"{delta['p50']:>11.6f}"
            f"{delta['p90']:>11.6f}"
            f"{delta['p95']:>11.6f}"
            f"{delta['p99']:>11.6f}"
            f"{delta['p100']:>11.6f}"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Analyze block_xy_spacing delta_l distributions for analytical_sse."
        )
    )
    parser.add_argument("--lod-root", help="LoD scene root directory.")
    parser.add_argument(
        "--lod-info-name",
        default="lod_info.pt",
        help="LoD info filename under lod_root.",
    )
    parser.add_argument(
        "--config",
        "-c",
        help="Optional render_video YAML. Used to resolve render_video.lod_root.",
    )
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    parser.add_argument(
        "--geometric-error-scale",
        type=float,
        default=1.0,
        help="Scale applied to delta_l. Match render_video.geometric_error_scale.",
    )
    parser.add_argument("--output-json", help="Optional path for full JSON summary.")
    return parser.parse_args()


def main():
    args = parse_args()
    lod_root = resolve_lod_root(args)
    summary = analyze_lod_delta(
        lod_root,
        args.lod_info_name,
        args.geometric_error_scale,
    )
    print_table(summary)

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\nSaved JSON summary to {output_path}")


if __name__ == "__main__":
    main()
