import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from core.camera_paths import load_camera_routes
from realtime import CameraState, LodSelector, camera_intrinsics, frame_c2w


def read_json(path):
    with open(path, "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def percentile_summary(values):
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {}
    return {
        "min": float(np.min(array)),
        "p50": float(np.percentile(array, 50)),
        "p75": float(np.percentile(array, 75)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
    }


def lod_number(lod_level):
    return int(str(lod_level)[3:])


class LightweightLodScene:
    def __init__(self, lod_root, lod_info_name):
        self.lod_root = Path(lod_root)
        self.lod_info_name = lod_info_name
        self.lod_dict = torch.load(self.lod_root / lod_info_name, map_location="cpu")
        self.length_list = self.lod_dict["length_list"]
        self.valid_lod_levels = [
            key for key, value in self.length_list.items() if len(value) > 0
        ]
        self.boxs_vertex = np.load(self.lod_root / "boxs_vertex.npy").astype(np.float32)
        self.box_centers = read_json(self.lod_root / "centers.json")

    def selector_scene(self):
        return SimpleNamespace(
            length_list=self.length_list,
            valid_lod_levels=self.valid_lod_levels,
            boxs_vertex=self.boxs_vertex,
            box_centers=self.box_centers,
        )

    def lod_gaussian_count(self, block_id, lod_level):
        lengths = self.length_list.get(lod_level)
        if lengths is None or block_id >= len(lengths):
            return 0
        return int(lengths[block_id])

    def available_level_numbers(self):
        return sorted(lod_number(level) for level in self.valid_lod_levels)


def make_selector(scene, summary):
    return LodSelector(
        scene.selector_scene(),
        fixed_lod_level=summary.get("fixed_lod_level"),
        frustum_far_margin=float(summary.get("frustum_far_margin", 1.0)),
        lod_mode=summary.get("lod_mode", "analytical_sse"),
        geometric_error_scale=float(summary.get("geometric_error_scale", 1.0)),
        sse_tau_pixels=float(summary.get("sse_tau_pixels", 2.0)),
        geometric_error_source=summary.get("geometric_error_source", "block_xy_spacing"),
        lod_fov_override=summary.get("lod_fov_override"),
        force_block_ids=summary.get("force_block_ids"),
        sort_visible_by_distance=bool(summary.get("sort_visible_by_distance", False)),
        selection_fov_margin=float(summary.get("selection_fov_margin", 1.0)),
        content_weighted_sse=summary.get("content_weighted_sse"),
        sat_use_gpu=False,
    )


def load_summary_routes(summary):
    routes = []
    for route_meta in summary.get("routes") or []:
        source_path = route_meta.get("source_path")
        if source_path:
            routes.extend(load_camera_routes({"path": source_path, "name": route_meta.get("name")}))
    return routes


def camera_state_for_frame(routes, frame_log):
    matching = [
        route
        for route in routes
        if route.name == frame_log["route_name"]
        or str(route.source_path) == str(frame_log.get("camera_source"))
    ]
    route = matching[0] if matching else routes[0]
    width, height, _k = camera_intrinsics(route.camera_info)
    route_frame = route.frames[int(frame_log["route_frame_index"])]
    return CameraState(frame_c2w(route_frame), width, height, route.camera_info)


def delta_units_for_key(scene, block_id, lod_level):
    levels = scene.available_level_numbers()
    selected = lod_number(lod_level)
    coarsest = max(levels)
    units = []
    base_level = f"lod{coarsest}"
    units.append(((int(block_id), "base", coarsest), scene.lod_gaussian_count(block_id, base_level)))
    previous_count = scene.lod_gaussian_count(block_id, base_level)
    for level in range(coarsest - 1, selected - 1, -1):
        current_level = f"lod{level}"
        current_count = scene.lod_gaussian_count(block_id, current_level)
        delta_count = max(0, current_count - previous_count)
        units.append(((int(block_id), "delta", level), delta_count))
        previous_count = current_count
    return units


def simulate(selections, scene):
    full_cache = set()
    delta_cache = set()
    rows = []
    for frame in selections:
        full_loaded = 0
        delta_loaded = 0
        selected_gaussians = 0
        full_misses = []
        delta_misses = []
        lod_counts = {}
        for block_id, lod_level in frame["keys"]:
            count = scene.lod_gaussian_count(block_id, lod_level)
            selected_gaussians += count
            lod_counts[lod_level] = lod_counts.get(lod_level, 0) + 1
            full_key = (int(block_id), str(lod_level))
            if full_key not in full_cache:
                full_cache.add(full_key)
                full_loaded += count
                full_misses.append({"block_id": int(block_id), "lod": str(lod_level), "gaussians": int(count)})
            for unit_key, unit_count in delta_units_for_key(scene, block_id, lod_level):
                if unit_key not in delta_cache:
                    delta_cache.add(unit_key)
                    delta_loaded += unit_count
                    delta_misses.append(
                        {
                            "block_id": int(unit_key[0]),
                            "unit": unit_key[1],
                            "level": int(unit_key[2]),
                            "gaussians": int(unit_count),
                        }
                    )
        rows.append(
            {
                "frame_index": int(frame["frame_index"]),
                "route_frame_index": int(frame["route_frame_index"]),
                "selected_blocks": int(len(frame["keys"])),
                "lod_counts": dict(sorted(lod_counts.items())),
                "selected_gaussians": int(selected_gaussians),
                "full_loaded_gaussians": int(full_loaded),
                "delta_loaded_gaussians": int(delta_loaded),
                "saved_loaded_gaussians": int(full_loaded - delta_loaded),
                "full_miss_count": int(len(full_misses)),
                "delta_miss_count": int(len(delta_misses)),
                "full_misses": full_misses,
                "delta_misses": delta_misses,
            }
        )
    return rows


def restore_selections(summary, scene):
    selector = make_selector(scene, summary)
    routes = load_summary_routes(summary)
    selections = []
    mismatches = []
    for frame in summary["frames"]:
        if frame.get("status") != "rendered":
            continue
        camera_state = camera_state_for_frame(routes, frame)
        selection = selector.select(camera_state, (camera_state.width, camera_state.height))
        estimate = int(selection.estimated_gaussian_count)
        original = int(frame.get("gaussian_count", 0))
        if estimate != original:
            mismatches.append(
                {
                    "frame_index": int(frame["frame_index"]),
                    "estimated": estimate,
                    "summary_gaussian_count": original,
                }
            )
        selections.append(
            {
                "frame_index": int(frame["frame_index"]),
                "route_frame_index": int(frame["route_frame_index"]),
                "keys": [
                    (int(block_id), str(lod_level))
                    for block_id, lod_level in zip(selection.block_ids, selection.lod_levels)
                ],
            }
        )
    return selections, mismatches


def analyze(summary_path, output_path):
    summary_path = Path(summary_path)
    summary = read_json(summary_path)
    scene = LightweightLodScene(summary["lod_root"], summary.get("lod_info_name", "lod_info.pt"))
    selections, mismatches = restore_selections(summary, scene)
    rows = simulate(selections, scene)
    full_loaded = [row["full_loaded_gaussians"] for row in rows]
    delta_loaded = [row["delta_loaded_gaussians"] for row in rows]
    selected = [row["selected_gaussians"] for row in rows]
    total_full = int(sum(full_loaded))
    total_delta = int(sum(delta_loaded))
    result = {
        "summary_path": str(summary_path),
        "lod_root": summary["lod_root"],
        "sse_tau_pixels": summary.get("sse_tau_pixels"),
        "frame_count": int(len(rows)),
        "selection_mismatch_count": int(len(mismatches)),
        "selection_mismatches_sample": mismatches[:20],
        "total_full_loaded_gaussians": total_full,
        "total_delta_loaded_gaussians": total_delta,
        "total_saved_loaded_gaussians": int(total_full - total_delta),
        "total_saved_ratio": float((total_full - total_delta) / total_full) if total_full else 0.0,
        "selected_gaussians": percentile_summary(selected),
        "full_loaded_gaussians": percentile_summary(full_loaded),
        "delta_loaded_gaussians": percentile_summary(delta_loaded),
        "top_saved_frames": sorted(rows, key=lambda row: row["saved_loaded_gaussians"], reverse=True)[:10],
        "frames": rows,
    }
    if output_path:
        write_json(Path(output_path), result)
    return result


def format_millions(value):
    return f"{float(value) / 1_000_000.0:.3f}M"


def main():
    parser = argparse.ArgumentParser(description="Estimate whether delta LoD runtime caching is worthwhile.")
    parser.add_argument("--summary", required=True, help="render_video_summary.json from a baseline whole-block run.")
    parser.add_argument("--output", help="Optional JSON output path.")
    args = parser.parse_args()
    result = analyze(args.summary, args.output)
    print(f"summary={result['summary_path']}")
    print(f"frames={result['frame_count']} tau={result['sse_tau_pixels']}")
    print(f"selection_mismatch_count={result['selection_mismatch_count']}")
    print(
        "total loaded: "
        f"full={format_millions(result['total_full_loaded_gaussians'])} "
        f"delta={format_millions(result['total_delta_loaded_gaussians'])} "
        f"saved={format_millions(result['total_saved_loaded_gaussians'])} "
        f"({result['total_saved_ratio'] * 100.0:.1f}%)"
    )
    print(
        "p50 loaded/frame: "
        f"full={format_millions(result['full_loaded_gaussians'].get('p50', 0))} "
        f"delta={format_millions(result['delta_loaded_gaussians'].get('p50', 0))}"
    )
    print("top saved frames:")
    for row in result["top_saved_frames"][:5]:
        print(
            f"  frame={row['route_frame_index']} "
            f"selected={format_millions(row['selected_gaussians'])} "
            f"full_load={format_millions(row['full_loaded_gaussians'])} "
            f"delta_load={format_millions(row['delta_loaded_gaussians'])} "
            f"saved={format_millions(row['saved_loaded_gaussians'])} "
            f"lod_counts={row['lod_counts']}"
        )


if __name__ == "__main__":
    main()
