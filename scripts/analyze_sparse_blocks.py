import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from core.camera_paths import load_camera_routes
from core.config import load_config
from realtime.camera import CameraState, frame_c2w
from realtime.lod_selector import LodSelector
from scripts.analyze_lod_delta import load_block_xy_area, load_lod_info, percentile_summary
from scripts.analyze_lod_rho import (
    build_analysis_scene,
    camera_fov,
    compute_delta_by_level,
    resolve_paths_config,
    select_lods_from_rho,
)


def read_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def load_block_names(lod_root):
    summary_path = lod_root / "build_lod_summary.json"
    if not summary_path.exists():
        return []
    summary = read_json(summary_path)
    return list(summary.get("blocks", {}).keys())


def box_extents(boxes):
    mins = boxes.min(axis=1)
    maxs = boxes.max(axis=1)
    return mins, maxs, maxs - mins


def level_rank_map(values, descending=True):
    order = np.argsort(values)
    if descending:
        order = order[::-1]
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def threshold_flags(values_by_level, quantile):
    flags = {}
    thresholds = {}
    for level, values in values_by_level.items():
        threshold = float(np.percentile(values, quantile))
        thresholds[level] = threshold
        flags[level] = values >= threshold
    return flags, thresholds


def make_map_data(
    centers,
    mins,
    maxs,
    levels,
    delta_flags,
    block_names,
    visible_records,
    top_by_lod5_rho,
    fine_lod_max_number=1,
):
    visible_ids = {record["block_id"] for record in visible_records}
    top_rho_ids = {record["block_id"] for record in top_by_lod5_rho}
    fine_ids = {
        record["block_id"]
        for record in visible_records
        if record["selected_lod_number"] <= fine_lod_max_number
    }
    sparse_any_ids = {
        int(index)
        for index in range(len(centers))
        if any(bool(delta_flags[level][index]) for level in levels)
    }
    sparse_lod5_ids = {
        int(index)
        for index in range(len(centers))
        if "lod5" in delta_flags and bool(delta_flags["lod5"][index])
    }
    records_by_id = {record["block_id"]: record for record in visible_records}
    blocks = []
    for block_id in range(len(centers)):
        record = records_by_id.get(block_id)
        blocks.append(
            {
                "block_id": int(block_id),
                "block_name": block_names[block_id] if block_id < len(block_names) else None,
                "center": centers[block_id].astype(float).tolist(),
                "bbox_min": mins[block_id].astype(float).tolist(),
                "bbox_max": maxs[block_id].astype(float).tolist(),
                "visible": block_id in visible_ids,
                "sparse_any_level": block_id in sparse_any_ids,
                "sparse_lod5": block_id in sparse_lod5_ids,
                "selected_lod": None if record is None else record["selected_lod"],
                "fine_selected": block_id in fine_ids,
                "top_lod5_rho": block_id in top_rho_ids,
            }
        )
    return {
        "fine_lod_max_number": int(fine_lod_max_number),
        "sparse_any_count": int(len(sparse_any_ids)),
        "sparse_lod5_count": int(len(sparse_lod5_ids)),
        "fine_selected_count": int(len(fine_ids)),
        "top_lod5_rho_count": int(len(top_rho_ids)),
        "blocks": blocks,
    }


def analyze_frame(config, frame_index, tau, sparse_quantile, top_k):
    lod_root = Path(config["lod_root"])
    lod_info_name = config.get("lod_info_name", "lod_info.pt")
    geometric_error_source = config.get("geometric_error_source", "block_xy_spacing")
    if geometric_error_source != "block_xy_spacing":
        raise ValueError(
            "This sparse-block analyzer currently implements block_xy_spacing only, "
            f"got {geometric_error_source!r}."
        )

    scene = build_analysis_scene(lod_root, lod_info_name)
    lod_dict = load_lod_info(lod_root, lod_info_name)
    length_list = lod_dict["length_list"]
    boxes = np.asarray(scene.boxs_vertex, dtype=np.float64)
    mins, maxs, extents = box_extents(boxes)
    centers = np.asarray(scene.box_centers, dtype=np.float64)
    block_names = load_block_names(lod_root)
    xy_area, _xy_extents = load_block_xy_area(lod_root)
    levels = scene.valid_lod_levels
    delta_by_level = compute_delta_by_level(
        length_list,
        xy_area,
        levels,
        float(config.get("geometric_error_scale", 1.0)),
    )
    count_by_level = {
        level: np.asarray(length_list[level], dtype=np.float64) for level in levels
    }
    delta_flags, delta_thresholds = threshold_flags(delta_by_level, sparse_quantile)

    routes = load_camera_routes(config["camera"])
    flat_frames = []
    for route in routes:
        for local_index, frame in enumerate(route.frames):
            flat_frames.append((route, local_index, frame))
    if frame_index < 0 or frame_index >= len(flat_frames):
        raise IndexError(f"frame_index={frame_index} is outside 0..{len(flat_frames) - 1}.")
    route, route_frame_index, frame = flat_frames[frame_index]
    camera_info = route.camera_info
    width = int(camera_info["w"])
    height = int(camera_info["h"])
    fov = camera_fov(camera_info, width, config.get("lod_fov_override"))
    c2w = frame_c2w(frame)
    camera_state = CameraState(c2w, width, height, camera_info)

    selector = LodSelector(
        scene,
        fixed_lod_level=None,
        frustum_far_margin=float(config.get("frustum_far_margin", 1.0)),
        lod_mode="analytical_sse",
        geometric_error_scale=float(config.get("geometric_error_scale", 1.0)),
        sse_tau_pixels=float(tau),
        geometric_error_source=geometric_error_source,
        lod_fov_override=config.get("lod_fov_override"),
        force_block_ids=config.get("force_block_ids"),
        sort_visible_by_distance=bool(config.get("sort_visible_by_distance", False)),
        selection_fov_margin=float(config.get("selection_fov_margin", 1.0)),
        sat_use_gpu=False,
    )
    selection = selector.select(camera_state, (width, height))
    block_ids = np.asarray(selection.block_ids, dtype=np.int64)
    position = np.asarray(camera_state.position, dtype=np.float64)
    distances = np.linalg.norm(centers[block_ids] - position[None, :], axis=1)
    distances = np.maximum(distances, 1e-6)
    denominator = 2.0 * distances * math.tan(fov * 0.5)

    rho_by_level = {
        level: delta_by_level[level][block_ids] * float(height) / denominator
        for level in levels
    }
    selected_levels = select_lods_from_rho(levels, rho_by_level, float(tau))

    delta_rank_by_level = {
        level: level_rank_map(delta_by_level[level], descending=True) for level in levels
    }
    records = []
    for local_index, block_id in enumerate(block_ids):
        selected_level = selected_levels[local_index]
        sparse_levels = [
            level for level in levels if bool(delta_flags[level][int(block_id)])
        ]
        record = {
            "block_id": int(block_id),
            "block_name": block_names[int(block_id)] if int(block_id) < len(block_names) else None,
            "selected_lod": selected_level,
            "selected_lod_number": int(selected_level[3:]),
            "distance": float(distances[local_index]),
            "center": centers[int(block_id)].astype(float).tolist(),
            "bbox_min": mins[int(block_id)].astype(float).tolist(),
            "bbox_max": maxs[int(block_id)].astype(float).tolist(),
            "bbox_extent": extents[int(block_id)].astype(float).tolist(),
            "xy_area": float(xy_area[int(block_id)]),
            "sparse_delta_levels": sparse_levels,
            "sparse_delta_level_count": len(sparse_levels),
            "per_level": {},
        }
        for level in levels:
            record["per_level"][level] = {
                "count": int(count_by_level[level][int(block_id)]),
                "delta": float(delta_by_level[level][int(block_id)]),
                "delta_rank_desc": int(delta_rank_by_level[level][int(block_id)]),
                "delta_ge_quantile": bool(delta_flags[level][int(block_id)]),
                "rho": float(rho_by_level[level][local_index]),
            }
        records.append(record)

    by_lod5_delta = sorted(
        records,
        key=lambda item: item["per_level"].get("lod5", item["per_level"][levels[-1]])["delta"],
        reverse=True,
    )[:top_k]
    by_lod5_rho = sorted(
        records,
        key=lambda item: item["per_level"].get("lod5", item["per_level"][levels[-1]])["rho"],
        reverse=True,
    )[:top_k]
    by_selected_fine = sorted(
        records,
        key=lambda item: (
            item["selected_lod_number"],
            -item["per_level"].get("lod5", item["per_level"][levels[-1]])["rho"],
        ),
    )[:top_k]

    map_data = make_map_data(
        centers,
        mins,
        maxs,
        levels,
        delta_flags,
        block_names,
        records,
        by_lod5_rho,
    )

    return {
        "lod_root": str(lod_root),
        "lod_info_name": lod_info_name,
        "frame_index": int(frame_index),
        "route_name": route.name,
        "route_frame_index": int(route_frame_index),
        "camera_file_path": frame.get("file_path"),
        "camera_position": position.astype(float).tolist(),
        "image_size": [width, height],
        "fov": float(fov),
        "tau": float(tau),
        "sparse_quantile": float(sparse_quantile),
        "total_blocks": int(len(centers)),
        "visible_block_count": int(len(block_ids)),
        "visible_block_ratio": float(len(block_ids) / max(len(centers), 1)),
        "levels": levels,
        "delta_thresholds": delta_thresholds,
        "distance": percentile_summary(distances),
        "rho_summary": {
            level: percentile_summary(values) for level, values in rho_by_level.items()
        },
        "selected_lod_counts": {
            level: selected_levels.count(level) for level in levels
        },
        "top_by_lod5_delta": by_lod5_delta,
        "top_by_lod5_rho": by_lod5_rho,
        "top_by_selected_fine": by_selected_fine,
        "map_data": map_data,
        "visible_records": records,
    }


def compact_record(record, levels):
    coarse = "lod5" if "lod5" in record["per_level"] else levels[-1]
    selected = record["selected_lod"]
    per_coarse = record["per_level"][coarse]
    per_selected = record["per_level"][selected]
    return (
        f"id={record['block_id']:>3} "
        f"name={record['block_name']} "
        f"sel={selected:<4} "
        f"d={record['distance']:.2f} "
        f"{coarse}_count={per_coarse['count']} "
        f"{coarse}_delta={per_coarse['delta']:.4f} "
        f"{coarse}_rho={per_coarse['rho']:.2f} "
        f"sel_delta={per_selected['delta']:.4f} "
        f"sel_rho={per_selected['rho']:.2f} "
        f"sparse={','.join(record['sparse_delta_levels']) or '-'}"
    )


def print_summary(summary, top_k):
    print(
        f"Frame {summary['frame_index']} "
        f"({summary['camera_file_path']}), tau={summary['tau']}"
    )
    print(
        f"camera z={summary['camera_position'][2]:.2f}, "
        f"visible={summary['visible_block_count']}/{summary['total_blocks']}, "
        f"d_p50={summary['distance']['p50']:.2f}"
    )
    print(f"selected_lod_counts={summary['selected_lod_counts']}")
    print(
        "map flags: "
        f"sparse_any={summary['map_data']['sparse_any_count']}, "
        f"sparse_lod5={summary['map_data']['sparse_lod5_count']}, "
        f"fine_selected(lod0/lod1)={summary['map_data']['fine_selected_count']}, "
        f"top_lod5_rho={summary['map_data']['top_lod5_rho_count']}"
    )
    print()
    print(
        f"Delta thresholds at p{summary['sparse_quantile']:g}: "
        + ", ".join(
            f"{level}={summary['delta_thresholds'][level]:.4f}"
            for level in summary["levels"]
        )
    )
    print()
    print(f"Top {top_k} visible blocks by lod5_delta:")
    for record in summary["top_by_lod5_delta"][:top_k]:
        print("  " + compact_record(record, summary["levels"]))
    print()
    print(f"Top {top_k} visible blocks by lod5_rho:")
    for record in summary["top_by_lod5_rho"][:top_k]:
        print("  " + compact_record(record, summary["levels"]))
    print()
    print(f"Top {top_k} finest selected visible blocks:")
    for record in summary["top_by_selected_fine"][:top_k]:
        print("  " + compact_record(record, summary["levels"]))


def draw_block_map(summary, output_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    blocks = summary["map_data"]["blocks"]
    fig, ax = plt.subplots(figsize=(11, 9), dpi=180)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(
        f"Sparse block map, frame {summary['frame_index']}, tau={summary['tau']}"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    for block in blocks:
        x0, y0 = block["bbox_min"][0], block["bbox_min"][1]
        x1, y1 = block["bbox_max"][0], block["bbox_max"][1]
        width = x1 - x0
        height = y1 - y0
        face = "#f4f4f4"
        edge = "#c8c8c8"
        linewidth = 0.5
        alpha = 0.85
        zorder = 1

        if block["visible"]:
            face = "#e8f0fe"
            edge = "#8da9d6"
            zorder = 2
        if block["sparse_lod5"]:
            face = "#f8c471"
            edge = "#b9770e"
            linewidth = 1.1
            zorder = 3
        if block["fine_selected"]:
            face = "#e74c3c"
            edge = "#922b21"
            linewidth = 1.3
            zorder = 4
        if block["top_lod5_rho"]:
            edge = "#2c3e50"
            linewidth = 2.0
            zorder = 5

        rect = Rectangle(
            (x0, y0),
            width,
            height,
            facecolor=face,
            edgecolor=edge,
            linewidth=linewidth,
            alpha=alpha,
            zorder=zorder,
        )
        ax.add_patch(rect)
        if block["sparse_lod5"] or block["fine_selected"] or block["top_lod5_rho"]:
            cx, cy = block["center"][0], block["center"][1]
            ax.text(
                cx,
                cy,
                str(block["block_id"]),
                ha="center",
                va="center",
                fontsize=6,
                color="#111111",
                zorder=6,
            )

    camera = summary["camera_position"]
    ax.scatter(
        [camera[0]],
        [camera[1]],
        marker="*",
        s=180,
        c="#1f77b4",
        edgecolors="#ffffff",
        linewidths=0.8,
        label="camera xy",
        zorder=7,
    )

    legend_items = [
        Rectangle((0, 0), 1, 1, facecolor="#f4f4f4", edgecolor="#c8c8c8", label="all blocks"),
        Rectangle((0, 0), 1, 1, facecolor="#e8f0fe", edgecolor="#8da9d6", label="visible"),
        Rectangle((0, 0), 1, 1, facecolor="#f8c471", edgecolor="#b9770e", label="lod5 delta >= p95"),
        Rectangle((0, 0), 1, 1, facecolor="#e74c3c", edgecolor="#922b21", label="selected lod0/lod1"),
        Rectangle((0, 0), 1, 1, facecolor="none", edgecolor="#2c3e50", linewidth=2.0, label="top lod5 rho"),
    ]
    ax.legend(handles=legend_items, loc="best", fontsize=8)
    ax.grid(True, linewidth=0.3, alpha=0.35)
    ax.autoscale()
    ax.margins(0.04)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def draw_sparse_heatmap(summary, output_path, metric_level="lod5"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import Rectangle

    blocks = summary["map_data"]["blocks"]
    records_by_id = {
        record["block_id"]: record for record in summary["visible_records"]
    }
    metric_values = []
    for record in summary["visible_records"]:
        level_values = record["per_level"].get(metric_level)
        if level_values is not None:
            metric_values.append(level_values["delta"])
    if not metric_values:
        raise ValueError(f"No delta values found for metric_level={metric_level!r}.")

    all_values = np.asarray(metric_values, dtype=np.float64)
    # Use percentile bins instead of a continuous scale. The delta distribution
    # has a long sparse tail, and continuous normalization makes most interior
    # blocks collapse into one dark color.
    percentile_bins = [0, 50, 75, 90, 95, 99, 100]
    boundaries = [
        float(np.percentile(all_values, percentile))
        for percentile in percentile_bins
    ]
    boundaries = np.maximum.accumulate(boundaries)
    for index in range(1, len(boundaries)):
        if boundaries[index] <= boundaries[index - 1]:
            boundaries[index] = boundaries[index - 1] + 1e-9
    cmap = ListedColormap(
        [
            "#edf8fb",
            "#b2e2e2",
            "#66c2a4",
            "#2ca25f",
            "#fdae61",
            "#d7191c",
        ]
    )
    norm = BoundaryNorm(boundaries, cmap.N, clip=True)

    fig, ax = plt.subplots(figsize=(11, 9), dpi=180)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(
        f"Sparse degree heatmap ({metric_level}_delta), frame {summary['frame_index']}"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    for block in blocks:
        x0, y0 = block["bbox_min"][0], block["bbox_min"][1]
        x1, y1 = block["bbox_max"][0], block["bbox_max"][1]
        width = x1 - x0
        height = y1 - y0
        record = records_by_id.get(block["block_id"])
        if record is None:
            face = "#eeeeee"
            edge = "#d0d0d0"
            value = None
        else:
            value = record["per_level"][metric_level]["delta"]
            face = cmap(norm(value))
            edge = "#6f6f6f"
        rect = Rectangle(
            (x0, y0),
            width,
            height,
            facecolor=face,
            edgecolor=edge,
            linewidth=0.45,
            alpha=1.0,
        )
        ax.add_patch(rect)
        if value is not None:
            cx, cy = block["center"][0], block["center"][1]
            text_color = "#111111" if norm(value) < 4 else "#ffffff"
            ax.text(
                cx,
                cy,
                f"{block['block_id']}\n{value:.3f}",
                ha="center",
                va="center",
                fontsize=4.6,
                color=text_color,
            )

    camera = summary["camera_position"]
    ax.scatter(
        [camera[0]],
        [camera[1]],
        marker="*",
        s=180,
        c="#ffffff",
        edgecolors="#111111",
        linewidths=0.8,
        zorder=7,
    )

    scalar = ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    cbar = fig.colorbar(scalar, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label(
        f"{metric_level}_delta = sqrt(block_xy_area / {metric_level}_count)"
    )
    cbar.set_ticks(boundaries)
    cbar.set_ticklabels([f"{value:.3g}" for value in boundaries])
    ax.grid(True, linewidth=0.3, alpha=0.3)
    ax.autoscale()
    ax.margins(0.04)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inspect sparse blocks and their rho/selected LoD for one frame."
    )
    parser.add_argument("--config", "-c", required=True, help="Render-video YAML.")
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    parser.add_argument("--frame-index", type=int, default=0, help="Global frame index.")
    parser.add_argument(
        "--tau",
        type=float,
        default=None,
        help="Tau to simulate. Defaults to config sse_tau_pixels.",
    )
    parser.add_argument(
        "--sparse-quantile",
        type=float,
        default=95.0,
        help="Mark blocks with delta_l >= this per-level percentile as sparse.",
    )
    parser.add_argument("--top-k", type=int, default=20, help="Rows to print per ranking.")
    parser.add_argument("--output-json", help="Optional path for full JSON summary.")
    parser.add_argument("--output-map", help="Optional PNG path for XY sparse-block map.")
    parser.add_argument(
        "--output-sparse-heatmap",
        help="Optional PNG path for all-block sparse-degree heatmap.",
    )
    parser.add_argument(
        "--heatmap-level",
        default="lod5",
        help="LoD level whose delta_l is used for sparse heatmap.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    paths_path = resolve_paths_config(args.config, args.paths)
    config = load_config(args.config, paths_path=paths_path)
    render_config = config.get("render_video", config)
    tau = float(render_config.get("sse_tau_pixels", 1.2) if args.tau is None else args.tau)
    summary = analyze_frame(
        render_config,
        frame_index=args.frame_index,
        tau=tau,
        sparse_quantile=args.sparse_quantile,
        top_k=args.top_k,
    )
    print_summary(summary, args.top_k)

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\nSaved JSON summary to {output_path}")

    if args.output_map:
        map_path = draw_block_map(summary, args.output_map)
        print(f"Saved block map to {map_path}")

    if args.output_sparse_heatmap:
        heatmap_path = draw_sparse_heatmap(
            summary,
            args.output_sparse_heatmap,
            metric_level=args.heatmap_level,
        )
        print(f"Saved sparse heatmap to {heatmap_path}")


if __name__ == "__main__":
    main()
