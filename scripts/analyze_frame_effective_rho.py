import argparse
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from core.camera_paths import load_transforms_json
from core.config import load_config, read_yaml
from realtime.camera import CameraState, frame_c2w
from realtime.lod_selector import LodSelector
from scripts.analyze_lod_delta import load_block_xy_area, load_lod_info
from scripts.analyze_lod_rho import (
    compute_content_weights,
    compute_delta_by_level,
    content_weight_config,
    select_lods_from_rho,
    valid_lod_levels,
)


def resolve_paths_config(config_path, paths_path=None):
    if paths_path is not None:
        return paths_path
    raw_config = read_yaml(config_path)
    selected = raw_config.get("paths_config")
    if not selected:
        return None
    candidate = PIPELINE_ROOT / selected
    if candidate.name == "paths.yaml":
        local_candidate = candidate.with_name("paths_local.yaml")
        if local_candidate.exists():
            candidate = local_candidate
    return str(candidate) if candidate.exists() else None


def read_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def load_render_config(config_path, paths_path=None):
    paths_path = resolve_paths_config(config_path, paths_path)
    config = load_config(config_path, paths_path=paths_path)
    return config.get("render_video", config)


def camera_fov(camera_info, width, lod_fov_override=None):
    if lod_fov_override is not None:
        return float(lod_fov_override)
    if camera_info.get("camera_angle_x") is not None:
        return float(camera_info["camera_angle_x"])
    return 2.0 * math.atan(float(width) / (2.0 * float(camera_info["fl_x"])))


def build_scene_stub(lod_root, lod_info_name):
    lod_dict = load_lod_info(lod_root, lod_info_name)
    length_list = lod_dict["length_list"]
    return SimpleNamespace(
        length_list=length_list,
        boxs_vertex=np.load(lod_root / "boxs_vertex.npy"),
        box_centers=read_json(lod_root / "centers.json"),
        valid_lod_levels=valid_lod_levels(length_list),
    )


def estimate_selected_lods(levels, rho_by_level, tau, block_weights):
    return select_lods_from_rho(
        levels,
        rho_by_level,
        float(tau),
        block_weights=block_weights,
    )


def analyze_frame(
    config,
    route_path,
    frame_index,
    tau,
    content_alpha=None,
    content_min_weight=None,
    content_max_weight=None,
):
    lod_root = Path(config["lod_root"])
    lod_info_name = config.get("lod_info_name", "lod_info.pt")
    geometric_error_source = config.get("geometric_error_source", "block_xy_spacing")
    if geometric_error_source != "block_xy_spacing":
        raise ValueError(
            "This frame effective-rho analyzer currently supports "
            f"block_xy_spacing only, got {geometric_error_source!r}."
        )

    scene = build_scene_stub(lod_root, lod_info_name)
    length_list = scene.length_list
    levels = scene.valid_lod_levels
    xy_area, _xy_extents = load_block_xy_area(lod_root)
    centers = np.asarray(scene.box_centers, dtype=np.float64)
    delta_by_level = compute_delta_by_level(
        length_list,
        xy_area,
        levels,
        float(config.get("geometric_error_scale", 1.0)),
    )
    content_config = content_weight_config(
        config,
        enabled_override=True,
        alpha=content_alpha,
        min_weight=content_min_weight,
    )
    if content_max_weight is not None:
        content_config["max_weight"] = float(content_max_weight)
    content_weights = compute_content_weights(length_list, content_config)

    route = load_transforms_json(route_path)
    if frame_index < 0 or frame_index >= len(route.frames):
        raise IndexError(
            f"frame_index={frame_index} is outside 0..{len(route.frames) - 1}."
        )
    frame = route.frames[frame_index]
    width = int(route.camera_info["w"])
    height = int(route.camera_info["h"])
    fov = camera_fov(route.camera_info, width, config.get("lod_fov_override"))
    c2w = frame_c2w(frame)
    camera_state = CameraState(c2w, width, height, route.camera_info)

    selector = LodSelector(
        scene,
        fixed_lod_level=None,
        frustum_far_margin=float(config.get("frustum_far_margin", 1.0)),
        lod_mode="analytical_sse_content_weighted",
        geometric_error_scale=float(config.get("geometric_error_scale", 1.0)),
        sse_tau_pixels=float(tau),
        geometric_error_source=geometric_error_source,
        lod_fov_override=config.get("lod_fov_override"),
        force_block_ids=config.get("force_block_ids"),
        sort_visible_by_distance=bool(config.get("sort_visible_by_distance", False)),
        selection_fov_margin=float(config.get("selection_fov_margin", 1.0)),
        content_weighted_sse=content_config,
        sat_use_gpu=False,
    )
    selection = selector.select(camera_state, (width, height))
    block_ids = np.asarray(selection.block_ids, dtype=np.int64)
    position = np.asarray(camera_state.position, dtype=np.float64)
    distances = np.linalg.norm(centers[block_ids] - position[None, :], axis=1)
    distances = np.maximum(distances, 1e-6)
    denominator = 2.0 * distances * math.tan(fov * 0.5)
    block_weights = content_weights[block_ids]
    rho_by_level = {
        level: delta_by_level[level][block_ids] * float(height) / denominator
        for level in levels
    }
    selected_lods = estimate_selected_lods(
        levels,
        rho_by_level,
        tau,
        block_weights,
    )

    rows = []
    for local_index, block_id in enumerate(block_ids):
        block_id = int(block_id)
        selected_lod = selected_lods[local_index]
        for level in sorted(levels, key=lambda name: int(name[3:]), reverse=True):
            count = int(length_list[level][block_id])
            delta = float(delta_by_level[level][block_id])
            rho = float(rho_by_level[level][local_index])
            weight = float(block_weights[local_index])
            effective_rho = rho * weight
            rows.append(
                {
                    "frame_index": int(frame_index),
                    "camera_file_path": frame.get("file_path"),
                    "block_id": block_id,
                    "lod_level": level,
                    "lod_number": int(level[3:]),
                    "selected_lod": selected_lod,
                    "is_selected_lod": level == selected_lod,
                    "passes_tau": effective_rho <= float(tau),
                    "tau": float(tau),
                    "lod_count": count,
                    "lod0_count": int(length_list["lod0"][block_id])
                    if "lod0" in length_list
                    else None,
                    "block_xy_area": float(xy_area[block_id]),
                    "delta": delta,
                    "image_height": int(height),
                    "fov": float(fov),
                    "distance": float(distances[local_index]),
                    "denominator": float(denominator[local_index]),
                    "rho": rho,
                    "content_weight": weight,
                    "effective_rho": effective_rho,
                    "camera_x": float(position[0]),
                    "camera_y": float(position[1]),
                    "camera_z": float(position[2]),
                    "center_x": float(centers[block_id, 0]),
                    "center_y": float(centers[block_id, 1]),
                    "center_z": float(centers[block_id, 2]),
                }
            )

    return {
        "lod_root": str(lod_root),
        "route_path": str(route_path),
        "frame_index": int(frame_index),
        "camera_file_path": frame.get("file_path"),
        "camera_position": position.astype(float).tolist(),
        "image_size": [width, height],
        "fov": float(fov),
        "tau": float(tau),
        "content_weighted_sse": content_config,
        "visible_block_count": int(len(block_ids)),
        "selected_lod_counts": {
            level: selected_lods.count(level) for level in levels
        },
        "rows": rows,
    }


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summary, top_k):
    print(
        f"Frame {summary['frame_index']} ({summary['camera_file_path']}), "
        f"tau={summary['tau']}"
    )
    cfg = summary["content_weighted_sse"]
    print(
        "content weighted: "
        f"reference={cfg['reference_lod_level']} "
        f"q={cfg['reference_count_quantile']} "
        f"alpha={cfg['alpha']} "
        f"min={cfg['min_weight']} max={cfg['max_weight']}"
    )
    print(
        f"visible_blocks={summary['visible_block_count']} "
        f"selected_lod_counts={summary['selected_lod_counts']}"
    )
    selected_rows = [row for row in summary["rows"] if row["is_selected_lod"]]
    print()
    print(f"Top {top_k} selected blocks by effective_rho:")
    for row in sorted(selected_rows, key=lambda item: item["effective_rho"], reverse=True)[:top_k]:
        print(
            f"  block={row['block_id']:>3} selected={row['selected_lod']} "
            f"count={row['lod_count']:>8} "
            f"delta={row['delta']:.6g} rho={row['rho']:.6g} "
            f"weight={row['content_weight']:.6g} "
            f"eff={row['effective_rho']:.6g} "
            f"d={row['distance']:.3f}"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Output per-block, per-LoD effective_rho details for one route frame."
        )
    )
    parser.add_argument("--config", "-c", required=True, help="Render-video YAML.")
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    parser.add_argument(
        "--route",
        required=True,
        help="Transforms JSON route file.",
    )
    parser.add_argument("--frame-index", type=int, required=True)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--min-weight", type=float, default=None)
    parser.add_argument("--max-weight", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_render_config(args.config, args.paths)
    tau = float(config.get("sse_tau_pixels", 1.2) if args.tau is None else args.tau)
    summary = analyze_frame(
        config,
        route_path=args.route,
        frame_index=args.frame_index,
        tau=tau,
        content_alpha=args.alpha,
        content_min_weight=args.min_weight,
        content_max_weight=args.max_weight,
    )
    print_summary(summary, args.top_k)
    write_csv(args.output_csv, summary["rows"])
    print(f"\nSaved CSV to {args.output_csv}")
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"Saved JSON to {output_path}")


if __name__ == "__main__":
    main()
