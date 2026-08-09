import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.path import Path as PolygonPath
from plyfile import PlyData, PlyElement

from core.config import load_config


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_ply_vertices(path):
    ply = PlyData.read(path)
    vertex = ply["vertex"].data
    xyz = np.vstack([vertex["x"], vertex["y"], vertex["z"]]).T.astype(np.float64)
    return ply, vertex, xyz


def write_masked_ply(src_ply, vertex, mask, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    elements = []
    for element in src_ply.elements:
        if element.name == "vertex":
            elements.append(PlyElement.describe(vertex[mask], "vertex"))
        else:
            elements.append(element)
    PlyData(elements, text=src_ply.text).write(output_path)


def find_reference_ply(train_block_dir):
    candidates = [
        train_block_dir / "points3d.ply",
        train_block_dir / "points3D.ply",
        train_block_dir / "sparse" / "0" / "points3D.ply",
        train_block_dir / "sparse" / "0" / "points3d.ply",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no reference points3D ply found in {train_block_dir}")


def gaussian_ply_path(train_output_block_dir, iteration):
    return (
        train_output_block_dir
        / "point_cloud"
        / f"iteration_{iteration}"
        / "point_cloud.ply"
    )


def aabb_mask(reference_xyz, gaussian_xyz, padding=0.0):
    min_bound = reference_xyz.min(axis=0) - padding
    max_bound = reference_xyz.max(axis=0) + padding
    return np.all((gaussian_xyz >= min_bound) & (gaussian_xyz <= max_bound), axis=1)


def convex_hull(points):
    unique_points = sorted({(float(x), float(y)) for x, y in points})
    if len(unique_points) <= 1:
        return np.asarray(unique_points, dtype=np.float64)

    def cross(origin, left, right):
        return (left[0] - origin[0]) * (right[1] - origin[1]) - (
            left[1] - origin[1]
        ) * (right[0] - origin[0])

    lower = []
    for point in unique_points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)

    upper = []
    for point in reversed(unique_points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)

    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def polygon_mask(reference_xyz, gaussian_xyz, mode="xy_poly", padding=0.0):
    axes_by_mode = {
        "xy_poly": (0, 1, 2),
        "xz_poly": (0, 2, 1),
        "yz_poly": (1, 2, 0),
    }
    if mode not in axes_by_mode:
        raise ValueError(f"unknown polygon clip mode: {mode}")

    axis_a, axis_b, depth_axis = axes_by_mode[mode]
    hull = convex_hull(reference_xyz[:, [axis_a, axis_b]])
    if len(hull) < 3:
        return aabb_mask(reference_xyz, gaussian_xyz, padding=padding)

    polygon = PolygonPath(hull)
    inside_2d = polygon.contains_points(gaussian_xyz[:, [axis_a, axis_b]])
    min_depth = reference_xyz[:, depth_axis].min() - padding
    max_depth = reference_xyz[:, depth_axis].max() + padding
    inside_depth = (gaussian_xyz[:, depth_axis] >= min_depth) & (
        gaussian_xyz[:, depth_axis] <= max_depth
    )
    return inside_2d & inside_depth


def alphashape_mask(reference_xyz, gaussian_xyz, mode="xy_poly", alpha=0.5, padding=0.0):
    try:
        import alphashape
    except ImportError as exc:
        raise ImportError(
            "clip_type='ply_concave_hull' requires the alphashape package. "
            "Use clip_type='ply_convex_hull' or install alphashape."
        ) from exc

    axes_by_mode = {
        "xy_poly": (0, 1, 2),
        "xz_poly": (0, 2, 1),
        "yz_poly": (1, 2, 0),
    }
    if mode not in axes_by_mode:
        raise ValueError(f"unknown polygon clip mode: {mode}")

    axis_a, axis_b, depth_axis = axes_by_mode[mode]
    reference_2d = reference_xyz[:, [axis_a, axis_b]]
    gaussian_2d = gaussian_xyz[:, [axis_a, axis_b]]
    hull_poly = alphashape.alphashape(reference_2d, alpha)

    inside_2d = np.zeros(len(gaussian_xyz), dtype=bool)
    if hull_poly.geom_type == "Polygon":
        inside_2d |= PolygonPath(np.asarray(hull_poly.exterior.coords)).contains_points(
            gaussian_2d
        )
    elif hull_poly.geom_type == "MultiPolygon":
        for polygon in hull_poly.geoms:
            inside_2d |= PolygonPath(np.asarray(polygon.exterior.coords)).contains_points(
                gaussian_2d
            )
    else:
        return polygon_mask(reference_xyz, gaussian_xyz, mode=mode, padding=padding)

    min_depth = reference_xyz[:, depth_axis].min() - padding
    max_depth = reference_xyz[:, depth_axis].max() + padding
    inside_depth = (gaussian_xyz[:, depth_axis] >= min_depth) & (
        gaussian_xyz[:, depth_axis] <= max_depth
    )
    return inside_2d & inside_depth


def block_core_box_mask(block_info, gaussian_xyz, padding=0.0):
    if "core_block_range" not in block_info:
        raise KeyError("block_info.json is missing core_block_range")
    x_min, x_max, y_min, y_max = [float(value) for value in block_info["core_block_range"]]
    padding = float(padding)
    x_min -= padding
    x_max += padding
    y_min -= padding
    y_max += padding
    return (
        (gaussian_xyz[:, 0] >= x_min)
        & (gaussian_xyz[:, 0] <= x_max)
        & (gaussian_xyz[:, 1] >= y_min)
        & (gaussian_xyz[:, 1] <= y_max)
    )


def build_clip_mask(reference_xyz, gaussian_xyz, config, block_info=None):
    clip_type = config.get("clip_type", "ply_convex_hull")
    padding = float(config.get("padding", 0.0))
    if clip_type == "block_core_box":
        if block_info is None:
            raise ValueError("clip_type='block_core_box' requires block_info.json")
        return block_core_box_mask(block_info, gaussian_xyz, padding=padding)
    if clip_type == "ply_aabb":
        return aabb_mask(reference_xyz, gaussian_xyz, padding=padding)
    if clip_type == "ply_convex_hull":
        return polygon_mask(
            reference_xyz,
            gaussian_xyz,
            mode=config.get("mode", "xy_poly"),
            padding=padding,
        )
    if clip_type == "ply_concave_hull":
        return alphashape_mask(
            reference_xyz,
            gaussian_xyz,
            mode=config.get("mode", "xy_poly"),
            alpha=float(config.get("alpha", 0.5)),
            padding=padding,
        )
    raise ValueError(f"unknown clip_type: {clip_type}")


def clip_block(block_name, config):
    train_blocks_root = Path(config["train_blocks_root"])
    train_outputs_root = Path(config["train_outputs_root"])
    output_root = Path(config["output_root"])
    iteration = int(config["iteration"])
    result_name = config.get("result_name", "split_by_box.ply")

    train_block_dir = train_blocks_root / block_name
    output_block_dir = train_outputs_root / block_name
    reference_ply = find_reference_ply(train_block_dir)
    block_info_path = train_block_dir / "block_info.json"
    block_info = read_json(block_info_path) if block_info_path.exists() else None
    gs_ply = gaussian_ply_path(output_block_dir, iteration)
    if not gs_ply.exists():
        raise FileNotFoundError(f"missing trained Gaussian ply: {gs_ply}")

    _, _, reference_xyz = read_ply_vertices(reference_ply)
    gs_ply_data, gs_vertex, gaussian_xyz = read_ply_vertices(gs_ply)
    mask = build_clip_mask(reference_xyz, gaussian_xyz, config, block_info=block_info)

    output_path = output_root / block_name / result_name
    write_masked_ply(gs_ply_data, gs_vertex, mask, output_path)

    before_count = int(len(gaussian_xyz))
    after_count = int(mask.sum())
    return {
        "block_name": block_name,
        "train_block_dir": str(train_block_dir),
        "train_output_dir": str(output_block_dir),
        "reference_ply": str(reference_ply),
        "block_info": str(block_info_path) if block_info_path.exists() else None,
        "core_block_range": (
            block_info.get("core_block_range") if block_info is not None else None
        ),
        "gaussian_ply": str(gs_ply),
        "output_ply": str(output_path),
        "points_before_clip": before_count,
        "points_after_clip": after_count,
        "points_filtered": before_count - after_count,
        "kept_ratio": after_count / before_count if before_count else 0.0,
    }


def list_block_names(config):
    train_blocks_root = Path(config["train_blocks_root"])
    block_glob = config.get("block_glob", "block_*")
    block_names = sorted(path.name for path in train_blocks_root.glob(block_glob) if path.is_dir())
    only = config.get("only")
    if only:
        allowed = set(only)
        block_names = [name for name in block_names if name in allowed]
    limit = config.get("limit")
    if limit is not None:
        block_names = block_names[: int(limit)]
    return block_names


def run_clip_blocks(config):
    output_root = Path(config["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    block_names = list_block_names(config)
    if not block_names:
        raise FileNotFoundError(f"no block directories found in {config['train_blocks_root']}")

    dry_run = bool(config.get("dry_run", False))
    summary = {
        "train_blocks_root": config["train_blocks_root"],
        "train_outputs_root": config["train_outputs_root"],
        "output_root": config["output_root"],
        "iteration": int(config["iteration"]),
        "clip_type": config.get("clip_type", "ply_convex_hull"),
        "mode": config.get("mode", "xy_poly"),
        "alpha": config.get("alpha"),
        "padding": float(config.get("padding", 0.0)),
        "block_count": len(block_names),
        "dry_run": dry_run,
        "blocks": {},
    }

    for index, block_name in enumerate(block_names, start=1):
        print(f"[{index}/{len(block_names)}] clip {block_name}")
        if dry_run:
            summary["blocks"][block_name] = {"block_name": block_name, "dry_run": True}
            continue
        info = clip_block(block_name, config)
        summary["blocks"][block_name] = info
        print(
            f"  kept {info['points_after_clip']}/{info['points_before_clip']} "
            f"({info['kept_ratio']:.3f}) -> {info['output_ply']}"
        )

    summary_path = output_root / config.get("summary_name", "clip_blocks_summary.json")
    write_json(summary_path, summary)
    print(f"Saved clip summary to {summary_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Clip trained 3DGS blocks.")
    parser.add_argument("--config", "-c", required=True, help="Clip YAML config.")
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    args = parser.parse_args()

    config = load_config(args.config, paths_path=args.paths)
    run_clip_blocks(config["clip_blocks"] if "clip_blocks" in config else config)


if __name__ == "__main__":
    main()


