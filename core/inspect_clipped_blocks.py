import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from plyfile import PlyData, PlyElement

from core.config import load_config


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_ply(path):
    ply = PlyData.read(path)
    vertex = ply["vertex"].data
    xyz = np.vstack([vertex["x"], vertex["y"], vertex["z"]]).T.astype(np.float64)
    return ply, vertex, xyz


def write_merged_ply(block_vertices, output_path):
    if not block_vertices:
        raise ValueError("no PLY vertices to merge")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged = np.concatenate(block_vertices)
    PlyData([PlyElement.describe(merged, "vertex")], text=False).write(output_path)


def list_block_dirs(root, block_glob, only=None, limit=None):
    block_dirs = sorted(path for path in root.glob(block_glob) if path.is_dir())
    if only:
        allowed = set(only)
        block_dirs = [path for path in block_dirs if path.name in allowed]
    if limit is not None:
        block_dirs = block_dirs[: int(limit)]
    return block_dirs


def xy_inside_range(xyz, xy_range):
    x_min, x_max, y_min, y_max = xy_range
    return (
        (xyz[:, 0] >= x_min)
        & (xyz[:, 0] <= x_max)
        & (xyz[:, 1] >= y_min)
        & (xyz[:, 1] <= y_max)
    )


def block_statistics(train_block_dir, clipped_block_dir, clipped_ply_name):
    block_info_path = train_block_dir / "block_info.json"
    clipped_ply_path = clipped_block_dir / clipped_ply_name
    if not block_info_path.exists():
        raise FileNotFoundError(f"missing block_info.json: {block_info_path}")
    if not clipped_ply_path.exists():
        raise FileNotFoundError(f"missing clipped ply: {clipped_ply_path}")

    block_info = read_json(block_info_path)
    ply, vertex, xyz = read_ply(clipped_ply_path)
    point_count = int(len(xyz))
    core_range = block_info.get("core_block_range")
    expanded_range = block_info.get("expanded_block_range")
    pointcloud_range = block_info.get("pointcloud_range")

    inside_core_count = None
    outside_core_count = None
    inside_core_ratio = None
    if core_range and point_count:
        inside_core = xy_inside_range(xyz, core_range)
        inside_core_count = int(inside_core.sum())
        outside_core_count = int(point_count - inside_core_count)
        inside_core_ratio = inside_core_count / point_count

    return {
        "block_name": train_block_dir.name,
        "train_block_dir": str(train_block_dir),
        "clipped_block_dir": str(clipped_block_dir),
        "clipped_ply": str(clipped_ply_path),
        "exists": True,
        "points": point_count,
        "xyz_min": xyz.min(axis=0).tolist() if point_count else None,
        "xyz_max": xyz.max(axis=0).tolist() if point_count else None,
        "core_block_range": core_range,
        "expanded_block_range": expanded_range,
        "pointcloud_range": pointcloud_range,
        "inside_core_xy_count": inside_core_count,
        "outside_core_xy_count": outside_core_count,
        "inside_core_xy_ratio": inside_core_ratio,
    }, vertex, xyz


def draw_rect(axis, xy_range, color, linewidth, label=None):
    if not xy_range:
        return
    x_min, x_max, y_min, y_max = xy_range
    axis.plot(
        [x_min, x_max, x_max, x_min, x_min],
        [y_min, y_min, y_max, y_max, y_min],
        color=color,
        linewidth=linewidth,
        label=label,
    )


def plot_block_boxes(block_infos, sampled_points, output_path, config):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=tuple(config.get("figsize", [12, 10])))

    if sampled_points:
        points = np.vstack(sampled_points)
        axis.scatter(
            points[:, 0],
            points[:, 1],
            s=float(config.get("point_size", 0.15)),
            c="black",
            alpha=float(config.get("point_alpha", 0.12)),
            linewidths=0,
            label="clipped gaussians",
        )

    labels_used = set()
    for block_name, info in block_infos.items():
        core_label = "core block" if "core block" not in labels_used else None
        expanded_label = (
            "expanded block" if "expanded block" not in labels_used else None
        )
        draw_rect(axis, info.get("expanded_block_range"), "tab:blue", 1.0, expanded_label)
        draw_rect(axis, info.get("core_block_range"), "tab:red", 1.5, core_label)
        labels_used.update(label for label in (core_label, expanded_label) if label)

        core = info.get("core_block_range")
        if core and config.get("label_blocks", True):
            x = 0.5 * (core[0] + core[1])
            y = 0.5 * (core[2] + core[3])
            axis.text(x, y, block_name.split("_")[1], fontsize=7, ha="center", va="center")

    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_title(config.get("title", "Clipped Blocks Inspection"))
    axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=int(config.get("dpi", 180)))
    plt.close(fig)


def sample_points(xyz, max_points):
    if max_points is None or len(xyz) <= max_points:
        return xyz
    indices = np.linspace(0, len(xyz) - 1, int(max_points), dtype=np.int64)
    return xyz[indices]


def run_inspect_clipped_blocks(config):
    train_blocks_root = Path(config["train_blocks_root"])
    clipped_root = Path(config["clipped_root"])
    output_root = Path(config["output_root"])
    block_glob = config.get("block_glob", "block_*")
    clipped_ply_name = config.get("clipped_ply_name", "split_by_box.ply")
    output_root.mkdir(parents=True, exist_ok=True)

    block_dirs = list_block_dirs(
        train_blocks_root,
        block_glob,
        only=config.get("only"),
        limit=config.get("limit"),
    )
    if not block_dirs:
        raise FileNotFoundError(f"no block directories found in {train_blocks_root}")

    merge_config = config.get("merge_ply", {})
    boxes_config = config.get("block_boxes", {})
    logs_config = config.get("logs", {})
    sample_per_block = boxes_config.get("sample_points_per_block", 5000)

    summary = {
        "train_blocks_root": str(train_blocks_root),
        "clipped_root": str(clipped_root),
        "output_root": str(output_root),
        "block_count": len(block_dirs),
        "clipped_ply_name": clipped_ply_name,
        "blocks": {},
    }

    block_vertices = []
    sampled_points = []
    total_points = 0
    total_inside_core = 0
    total_outside_core = 0

    for index, train_block_dir in enumerate(block_dirs, start=1):
        block_name = train_block_dir.name
        print(f"[{index}/{len(block_dirs)}] inspect {block_name}")
        info, vertex, xyz = block_statistics(
            train_block_dir,
            clipped_root / block_name,
            clipped_ply_name,
        )
        summary["blocks"][block_name] = info
        total_points += info["points"]
        total_inside_core += info["inside_core_xy_count"] or 0
        total_outside_core += info["outside_core_xy_count"] or 0
        block_vertices.append(vertex)
        if boxes_config.get("enabled", True):
            sampled_points.append(sample_points(xyz, sample_per_block))

        per_block_name = logs_config.get("per_block_name")
        if per_block_name:
            write_json(output_root / block_name / per_block_name, info)

    summary["total_points"] = total_points
    summary["total_inside_core_xy_count"] = total_inside_core
    summary["total_outside_core_xy_count"] = total_outside_core
    summary["total_inside_core_xy_ratio"] = (
        total_inside_core / total_points if total_points else 0.0
    )

    if merge_config.get("enabled", False):
        merge_output = output_root / merge_config.get("output_name", "merged_clipped.ply")
        write_merged_ply(block_vertices, merge_output)
        summary["merged_ply"] = str(merge_output)

    if boxes_config.get("enabled", True):
        boxes_output = output_root / boxes_config.get("output_name", "block_boxes.png")
        plot_block_boxes(summary["blocks"], sampled_points, boxes_output, boxes_config)
        summary["block_boxes_png"] = str(boxes_output)

    summary_path = output_root / logs_config.get(
        "summary_name", "inspect_clipped_blocks_summary.json"
    )
    write_json(summary_path, summary)
    print(f"Saved inspection summary to {summary_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Inspect clipped 3DGS block outputs.")
    parser.add_argument("--config", "-c", required=True, help="Inspection YAML config.")
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    args = parser.parse_args()

    config = load_config(args.config, paths_path=args.paths)
    run_inspect_clipped_blocks(
        config["inspect_clipped_blocks"]
        if "inspect_clipped_blocks" in config
        else config
    )


if __name__ == "__main__":
    main()


