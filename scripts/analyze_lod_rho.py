import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from core.camera_paths import load_camera_routes
from core.config import load_config, read_yaml
from realtime.camera import CameraState, frame_c2w
from realtime.lod_selector import LodSelector
from scripts.analyze_lod_delta import load_block_xy_area, load_lod_info, percentile_summary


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


def valid_lod_levels(length_list):
    levels = [
        str(name)
        for name, lengths in length_list.items()
        if str(name).startswith("lod") and len(lengths) > 0
    ]
    return sorted(levels, key=lambda name: int(name[3:]))


def lod_level_counts(lod_levels):
    counts = {}
    for level in lod_levels:
        counts[level] = counts.get(level, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: int(item[0][3:])))


def estimate_gaussian_count(length_list, block_ids, lod_levels):
    total = 0
    by_level = {}
    for block_id, level in zip(block_ids, lod_levels):
        count = int(length_list[level][int(block_id)])
        total += count
        by_level[level] = by_level.get(level, 0) + count
    return total, dict(sorted(by_level.items(), key=lambda item: int(item[0][3:])))


def select_lods_from_rho(levels, rho_by_level, tau, block_weights=None):
    coarsest_to_finest = sorted(levels, key=lambda name: int(name[3:]), reverse=True)
    finest = sorted(levels, key=lambda name: int(name[3:]))[0]
    selected = []
    block_count = len(next(iter(rho_by_level.values()))) if rho_by_level else 0
    if block_weights is None:
        block_weights = np.ones(block_count, dtype=np.float64)
    for index in range(block_count):
        chosen = finest
        for level in coarsest_to_finest:
            if rho_by_level[level][index] * block_weights[index] <= tau:
                chosen = level
                break
        selected.append(chosen)
    return selected


def camera_fov(camera_info, width, lod_fov_override=None):
    if lod_fov_override is not None:
        return float(lod_fov_override)
    if camera_info.get("camera_angle_x") is not None:
        return float(camera_info["camera_angle_x"])
    return 2.0 * math.atan(float(width) / (2.0 * float(camera_info["fl_x"])))


def build_analysis_scene(lod_root, lod_info_name):
    lod_dict = load_lod_info(lod_root, lod_info_name)
    length_list = lod_dict["length_list"]
    boxes = np.load(lod_root / "boxs_vertex.npy")
    centers = read_json(lod_root / "centers.json")
    return SimpleNamespace(
        length_list=length_list,
        boxs_vertex=boxes,
        box_centers=centers,
        valid_lod_levels=valid_lod_levels(length_list),
    )


def compute_delta_by_level(length_list, xy_area, levels, geometric_error_scale):
    result = {}
    for level in levels:
        counts = np.asarray(length_list[level], dtype=np.float64)
        result[level] = (
            np.sqrt(xy_area / np.maximum(counts, 1.0)) * float(geometric_error_scale)
        )
    return result


def content_weight_config(config, enabled_override=None, alpha=None, min_weight=None):
    value = dict(config.get("content_weighted_sse") or {})
    if enabled_override is not None:
        value["enabled"] = bool(enabled_override)
    else:
        value.setdefault(
            "enabled",
            config.get("lod_mode") == "analytical_sse_content_weighted",
        )
    if alpha is not None:
        value["alpha"] = float(alpha)
    if min_weight is not None:
        value["min_weight"] = float(min_weight)
    value.setdefault("reference_lod_level", "lod0")
    value.setdefault("reference_count_quantile", 0.5)
    value.setdefault("alpha", 0.5)
    value.setdefault("min_weight", 0.1)
    value.setdefault("max_weight", 1.0)
    quantile = float(value["reference_count_quantile"])
    if quantile > 1.0:
        quantile /= 100.0
    value["reference_count_quantile"] = max(0.0, min(1.0, quantile))
    return value


def compute_content_weights(length_list, config):
    if not config.get("enabled", False):
        return None
    reference_lod = str(config.get("reference_lod_level", "lod0"))
    counts = np.asarray(length_list[reference_lod], dtype=np.float64)
    positive_counts = counts[counts > 0]
    if positive_counts.size == 0:
        return np.ones_like(counts, dtype=np.float64)
    reference_count = float(
        np.quantile(positive_counts, float(config["reference_count_quantile"]))
    )
    reference_count = max(reference_count, 1.0)
    weights = (np.maximum(counts, 1.0) / reference_count) ** float(config["alpha"])
    return np.clip(
        weights,
        float(config["min_weight"]),
        float(config["max_weight"]),
    )


def analyze_route(
    config,
    tau_values,
    max_frames=None,
    content_weighted=None,
    content_alpha=None,
    content_min_weight=None,
):
    lod_root = Path(config["lod_root"])
    lod_info_name = config.get("lod_info_name", "lod_info.pt")
    geometric_error_source = config.get("geometric_error_source", "block_xy_spacing")
    if geometric_error_source != "block_xy_spacing":
        raise ValueError(
            "This rho analyzer currently implements block_xy_spacing only, got "
            f"{geometric_error_source!r}."
        )

    scene = build_analysis_scene(lod_root, lod_info_name)
    xy_area, _xy_extents = load_block_xy_area(lod_root)
    centers = np.asarray(scene.box_centers, dtype=np.float64)
    levels = scene.valid_lod_levels
    delta_by_level = compute_delta_by_level(
        scene.length_list,
        xy_area,
        levels,
        float(config.get("geometric_error_scale", 1.0)),
    )
    content_config = content_weight_config(
        config,
        enabled_override=content_weighted,
        alpha=content_alpha,
        min_weight=content_min_weight,
    )
    content_weights = compute_content_weights(scene.length_list, content_config)

    selector = LodSelector(
        scene,
        fixed_lod_level=None,
        frustum_far_margin=float(config.get("frustum_far_margin", 1.0)),
        lod_mode="analytical_sse",
        geometric_error_scale=float(config.get("geometric_error_scale", 1.0)),
        sse_tau_pixels=float(config.get("sse_tau_pixels", 1.2)),
        geometric_error_source=geometric_error_source,
        lod_fov_override=config.get("lod_fov_override"),
        force_block_ids=config.get("force_block_ids"),
        sort_visible_by_distance=bool(config.get("sort_visible_by_distance", False)),
        selection_fov_margin=float(config.get("selection_fov_margin", 1.0)),
        sat_use_gpu=False,
    )

    routes = load_camera_routes(config["camera"])
    if max_frames == "all":
        frame_limit = None
    elif max_frames is None:
        frame_limit = config.get("max_frames")
    else:
        frame_limit = max_frames
    frame_limit = None if frame_limit is None else int(frame_limit)
    frames = []
    global_index = 0
    total_blocks = int(len(centers))
    for route in routes:
        camera_info = route.camera_info
        width = int(camera_info["w"])
        height = int(camera_info["h"])
        route_frames = route.frames[:frame_limit] if frame_limit is not None else route.frames
        fov = camera_fov(camera_info, width, config.get("lod_fov_override"))
        for route_frame_index, frame in enumerate(route_frames):
            c2w = frame_c2w(frame)
            camera_state = CameraState(c2w, width, height, camera_info)
            selection = selector.select(camera_state, (width, height))
            block_ids = selection.block_ids
            block_index = np.asarray(block_ids, dtype=np.int64)
            position = np.asarray(camera_state.position, dtype=np.float64)
            distances = np.linalg.norm(centers[block_index] - position[None, :], axis=1)
            distances = np.maximum(distances, 1e-6)
            denominator = 2.0 * distances * math.tan(fov * 0.5)

            rho_by_level = {}
            rho_summary = {}
            for level in levels:
                rho = delta_by_level[level][block_index] * float(height) / denominator
                rho_by_level[level] = rho
                rho_summary[level] = percentile_summary(rho)
            block_weights = None
            effective_rho_summary = None
            if content_weights is not None:
                block_weights = content_weights[block_index]
                effective_rho_summary = {
                    level: percentile_summary(rho_by_level[level] * block_weights)
                    for level in levels
                }

            selected_by_tau = {}
            for tau in tau_values:
                lods = select_lods_from_rho(
                    levels,
                    rho_by_level,
                    float(tau),
                    block_weights=block_weights,
                )
                gaussian_count, gaussian_by_lod = estimate_gaussian_count(
                    scene.length_list,
                    block_ids,
                    lods,
                )
                selected_by_tau[str(tau)] = {
                    "lod_counts": lod_level_counts(lods),
                    "estimated_gaussian_count": gaussian_count,
                    "estimated_gaussians_by_lod": gaussian_by_lod,
                }

            frames.append(
                {
                    "frame_index": global_index,
                    "route_name": route.name,
                    "route_frame_index": route_frame_index,
                    "camera_file_path": frame.get("file_path"),
                    "camera_position": position.astype(float).tolist(),
                    "image_size": [width, height],
                    "fov": float(fov),
                    "visible_block_count": int(len(block_ids)),
                    "visible_block_ratio": float(len(block_ids) / max(total_blocks, 1)),
                    "frustum_far": float(selection.frustum_far),
                    "distance": percentile_summary(distances),
                    "rho": rho_summary,
                    "effective_rho": effective_rho_summary,
                    "content_weight": (
                        None
                        if block_weights is None
                        else percentile_summary(block_weights)
                    ),
                    "selected_by_tau": selected_by_tau,
                }
            )
            global_index += 1

    return {
        "lod_root": str(lod_root),
        "lod_info_name": lod_info_name,
        "geometric_error_source": geometric_error_source,
        "geometric_error_scale": float(config.get("geometric_error_scale", 1.0)),
        "content_weighted": content_weights is not None,
        "content_weighted_sse": content_config,
        "tau_values": [float(value) for value in tau_values],
        "total_blocks": total_blocks,
        "levels": levels,
        "frame_count": len(frames),
        "frames": frames,
    }


def aggregate_tau(summary):
    result = {}
    frames = summary["frames"]
    if not frames:
        return result
    for tau in summary["tau_values"]:
        key = str(tau)
        lod_sums = {level: 0 for level in summary["levels"]}
        gaussian_counts = []
        for frame in frames:
            tau_item = frame["selected_by_tau"][key]
            gaussian_counts.append(tau_item["estimated_gaussian_count"])
            for level, count in tau_item["lod_counts"].items():
                lod_sums[level] += int(count)
        result[key] = {
            "avg_lod_counts": {
                level: lod_sums[level] / len(frames) for level in summary["levels"]
            },
            "gaussian_count": percentile_summary(gaussian_counts),
        }
    return result


def print_summary(summary, sample_frames):
    print(f"LoD root: {summary['lod_root']}")
    print(f"frames analyzed: {summary['frame_count']}")
    print(f"levels: {', '.join(summary['levels'])}")
    print(f"tau values: {', '.join(str(v) for v in summary['tau_values'])}")
    if summary.get("content_weighted"):
        cfg = summary["content_weighted_sse"]
        print(
            "content weighted: "
            f"reference={cfg['reference_lod_level']}, "
            f"q={cfg['reference_count_quantile']}, "
            f"alpha={cfg['alpha']}, "
            f"min={cfg['min_weight']}, max={cfg['max_weight']}"
        )
    print()
    print("Per-tau average selected block counts:")
    for tau, item in aggregate_tau(summary).items():
        counts = item["avg_lod_counts"]
        count_text = ", ".join(
            f"{level}={counts[level]:.1f}" for level in summary["levels"]
        )
        g = item["gaussian_count"]
        print(
            f"  tau={tau}: {count_text}; "
            f"gaussians p50={g['p50']:.0f}, p95={g['p95']:.0f}"
        )

    print()
    print("Sample frame rho summaries:")
    for frame in summary["frames"][:sample_frames]:
        lod5 = frame["rho"].get("lod5", {})
        lod4 = frame["rho"].get("lod4", {})
        effective = frame.get("effective_rho")
        effective_lod5 = (effective or {}).get("lod5", {})
        current_tau = str(summary["tau_values"][0])
        selected = frame["selected_by_tau"][current_tau]["lod_counts"]
        effective_text = ""
        if effective_lod5:
            effective_text = (
                f"lod5_eff_p95={effective_lod5.get('p95', 0):.3f} "
            )
        print(
            f"  frame={frame['frame_index']:04d} "
            f"z={frame['camera_position'][2]:.2f} "
            f"visible={frame['visible_block_count']}/{summary['total_blocks']} "
            f"d_p50={frame['distance']['p50']:.2f} "
            f"lod5_rho p50/p90/p95/max="
            f"{lod5.get('p50', 0):.3f}/"
            f"{lod5.get('p90', 0):.3f}/"
            f"{lod5.get('p95', 0):.3f}/"
            f"{lod5.get('p100', 0):.3f} "
            f"lod4_p95={lod4.get('p95', 0):.3f} "
            f"{effective_text}"
            f"tau{current_tau}_counts={selected}"
        )


def parse_tau_values(text, config_tau):
    if text:
        values = [float(item.strip()) for item in text.split(",") if item.strip()]
    else:
        values = [float(config_tau), 2.0, 3.0, 4.0, 6.0, 8.0]
    deduped = []
    for value in values:
        if value not in deduped:
            deduped.append(value)
    return deduped


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze per-frame analytical_sse rho_l distributions."
    )
    parser.add_argument("--config", "-c", required=True, help="Render-video YAML.")
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    parser.add_argument(
        "--tau-values",
        help="Comma-separated tau values to simulate. Defaults include config tau.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Override config max_frames for this analysis.",
    )
    parser.add_argument(
        "--all-frames",
        action="store_true",
        help="Ignore config max_frames and analyze the full route.",
    )
    parser.add_argument(
        "--sample-frames",
        type=int,
        default=10,
        help="Number of frame rows to print.",
    )
    parser.add_argument(
        "--content-weighted",
        action="store_true",
        help="Simulate analytical_sse_content_weighted.",
    )
    parser.add_argument(
        "--content-alpha",
        type=float,
        default=None,
        help="Override content_weighted_sse.alpha for analysis.",
    )
    parser.add_argument(
        "--content-min-weight",
        type=float,
        default=None,
        help="Override content_weighted_sse.min_weight for analysis.",
    )
    parser.add_argument("--output-json", help="Optional path for full JSON summary.")
    return parser.parse_args()


def main():
    args = parse_args()
    paths_path = resolve_paths_config(args.config, args.paths)
    config = load_config(args.config, paths_path=paths_path)
    render_config = config.get("render_video", config)
    tau_values = parse_tau_values(args.tau_values, render_config.get("sse_tau_pixels", 1.2))
    max_frames = "all" if args.all_frames else args.max_frames
    summary = analyze_route(
        render_config,
        tau_values,
        max_frames=max_frames,
        content_weighted=True if args.content_weighted else None,
        content_alpha=args.content_alpha,
        content_min_weight=args.content_min_weight,
    )
    print_summary(summary, args.sample_frames)

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\nSaved JSON summary to {output_path}")


if __name__ == "__main__":
    main()
