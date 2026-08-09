import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_positions(json_path):
    """Load image-frame camera positions grouped by rounded height."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    groups = defaultdict(list)
    for frame in data["frames"]:
        matrix = np.asarray(frame["transform_matrix"], dtype=float)
        x, y, z = matrix[:3, 3]
        groups[round(float(z), 3)].append(
            {
                "x": float(x),
                "y": float(y),
                "z": float(z),
                "source_block": frame.get("source_block", ""),
                "source_frame_index": frame.get("source_frame_index", frame.get("frame_index", 0)),
                "file_path": frame.get("file_path", ""),
            }
        )
    return groups


def build_stations(points):
    """Merge image frames that share the same xyz camera center into stations."""
    stations_by_position = {}
    for point in points:
        # A station is a unique camera center. MatrixCity often has multiple
        # images with different viewing directions captured at the same station.
        key = (round(point["x"], 6), round(point["y"], 6), round(point["z"], 6))
        if key not in stations_by_position:
            stations_by_position[key] = {
                "x": point["x"],
                "y": point["y"],
                "z": point["z"],
                "images": [],
                "source_blocks": set(),
            }
        stations_by_position[key]["images"].append(point)
        stations_by_position[key]["source_blocks"].add(point["source_block"])

    stations = list(stations_by_position.values())
    for station in stations:
        station["image_count"] = len(station["images"])
        station["source_blocks"] = sorted(station["source_blocks"])
    return stations


def assign_strips(stations, primary_axis="x", secondary_axis="y", strip_tolerance=0.05):
    """Assign station-level strip ids by grouping close primary-axis coordinates."""
    axis_index = {"x": 0, "y": 1, "z": 2}
    if primary_axis not in axis_index or secondary_axis not in axis_index:
        raise ValueError("primary_axis and secondary_axis must be one of: x, y, z")

    def coord(station, axis):
        return station[axis]

    sorted_by_primary = sorted(stations, key=lambda s: coord(s, primary_axis))
    if not sorted_by_primary:
        return []

    strips = []
    current_strip = [sorted_by_primary[0]]
    for station in sorted_by_primary[1:]:
        prev_station = current_strip[-1]
        # Stations with nearly identical primary-axis coordinates are treated
        # as one flight strip; gaps start a new strip.
        if abs(coord(station, primary_axis) - coord(prev_station, primary_axis)) > strip_tolerance:
            strips.append(current_strip)
            current_strip = [station]
        else:
            current_strip.append(station)
    strips.append(current_strip)

    indexed_stations = []
    for strip_idx, strip_stations in enumerate(strips):
        # Within one strip, station order follows the dominant flight direction.
        strip_stations = sorted(strip_stations, key=lambda s: coord(s, secondary_axis))
        for station_idx, station in enumerate(strip_stations):
            indexed_station = dict(station)
            indexed_station["strip_idx"] = strip_idx
            indexed_station["station_idx_in_strip"] = station_idx
            indexed_stations.append(indexed_station)
    return indexed_stations


def summarize_height(points):
    """Summarize image frames, stations, and dominant frame-to-frame movement."""
    xs = np.asarray([p["x"] for p in points], dtype=float)
    ys = np.asarray([p["y"] for p in points], dtype=float)
    stations = build_stations(points)
    image_count_distribution = Counter(station["image_count"] for station in stations)
    by_block = defaultdict(list)
    for point in points:
        by_block[point["source_block"]].append(point)

    move_axes = Counter()
    move_signs = Counter()
    for block_points in by_block.values():
        # Source frame indices are only meaningful inside each source block,
        # so movement direction is measured per source block, then aggregated.
        block_points.sort(key=lambda p: p["source_frame_index"])
        for prev, curr in zip(block_points, block_points[1:]):
            dx = curr["x"] - prev["x"]
            dy = curr["y"] - prev["y"]
            if abs(dx) > abs(dy):
                move_axes["x"] += 1
                move_signs["x+" if dx > 0 else "x-"] += 1
            elif abs(dy) > 0:
                move_axes["y"] += 1
                move_signs["y+" if dy > 0 else "y-"] += 1

    dominant_axis = move_axes.most_common(1)[0][0] if move_axes else None
    if dominant_axis == "y":
        recommended_primary_secondary_axis = ["x", "y"]
    elif dominant_axis == "x":
        recommended_primary_secondary_axis = ["y", "x"]
    else:
        recommended_primary_secondary_axis = None

    return {
        "frame_count": len(points),
        "station_count": len(stations),
        "images_per_station_distribution": dict(sorted(image_count_distribution.items())),
        "x_range": [float(xs.min()), float(xs.max())],
        "y_range": [float(ys.min()), float(ys.max())],
        "x_unique_count": int(len(np.unique(np.round(xs, 3)))),
        "y_unique_count": int(len(np.unique(np.round(ys, 3)))),
        "dominant_sequence_move_axis": dominant_axis,
        "move_axes": dict(move_axes),
        "move_signs": dict(move_signs),
        "recommended_primary_secondary_axis": recommended_primary_secondary_axis,
    }


def summarize_strips(indexed_stations):
    """Summarize strip-level station counts."""
    strip_sizes = Counter(station["strip_idx"] for station in indexed_stations)
    return {
        "strip_count": len(strip_sizes),
        "station_count_per_strip": {
            str(strip_idx): int(count) for strip_idx, count in sorted(strip_sizes.items())
        },
    }


def infer_primary_secondary_axis(height_summary):
    """Infer strip grouping and station ordering axes from movement direction."""
    secondary_axis = height_summary["dominant_sequence_move_axis"]
    # The dominant movement axis is the within-strip ordering axis.
    # The other horizontal axis separates neighboring strips.
    if secondary_axis == "y":
        return ["x", "y"]
    if secondary_axis == "x":
        return ["y", "x"]
    return ["x", "y"]


def group_by_source_block(points):
    """Group points by source block and sort each path by frame index."""
    by_block = defaultdict(list)
    for point in points:
        by_block[point["source_block"]].append(point)
    for block_points in by_block.values():
        block_points.sort(key=lambda p: p["source_frame_index"])
    return by_block


def group_stations_by_strip(indexed_stations):
    """Group indexed stations by strip id."""
    by_strip = defaultdict(list)
    for station in indexed_stations:
        by_strip[station["strip_idx"]].append(station)
    for stations in by_strip.values():
        stations.sort(key=lambda s: s["station_idx_in_strip"])
    return by_strip


def draw_path(ax, block_name, block_points, color, sample_stride, arrow_stride, linestyle="-", marker="o"):
    """Draw sampled points, connected path segments, and direction arrows."""
    sampled = block_points[::sample_stride]
    xs = np.asarray([p["x"] for p in sampled], dtype=float)
    ys = np.asarray([p["y"] for p in sampled], dtype=float)
    if len(xs) == 0:
        return

    ax.plot(xs, ys, color=color, linewidth=0.9, alpha=0.7, linestyle=linestyle, label=block_name)
    ax.scatter(xs, ys, color=color, s=6, alpha=0.85, marker=marker)
    ax.scatter(xs[0], ys[0], color=color, s=45, marker="o", edgecolors="black", linewidths=0.5)
    ax.scatter(xs[-1], ys[-1], color=color, s=65, marker="x", linewidths=1.4)

    if len(xs) > 1:
        for idx in range(0, len(xs) - 1, arrow_stride):
            dx = xs[idx + 1] - xs[idx]
            dy = ys[idx + 1] - ys[idx]
            if dx == 0 and dy == 0:
                continue
            ax.annotate(
                "",
                xy=(xs[idx + 1], ys[idx + 1]),
                xytext=(xs[idx], ys[idx]),
                arrowprops={
                    "arrowstyle": "->",
                    "color": color,
                    "lw": 1.0,
                    "alpha": 0.75,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
            )


def draw_station_strip(ax, stations, color, station_sample_stride, arrow_stride):
    """Draw one station-level strip path with station indices."""
    sampled = stations[::station_sample_stride]
    xs = np.asarray([s["x"] for s in sampled], dtype=float)
    ys = np.asarray([s["y"] for s in sampled], dtype=float)
    if len(xs) == 0:
        return

    ax.plot(xs, ys, color=color, linewidth=0.55, alpha=0.45)
    # Point size hints how many image frames belong to the station.
    sizes = [5 + 1.5 * min(s["image_count"], 8) for s in sampled]
    ax.scatter(xs, ys, color=color, s=sizes, alpha=0.65)
    ax.scatter(xs[0], ys[0], color=color, s=28, marker="o", edgecolors="black", linewidths=0.35)
    ax.scatter(xs[-1], ys[-1], color=color, s=36, marker="x", linewidths=0.9)

    if len(xs) > 1:
        for idx in range(0, len(xs) - 1, arrow_stride):
            dx = xs[idx + 1] - xs[idx]
            dy = ys[idx + 1] - ys[idx]
            if dx == 0 and dy == 0:
                continue
            ax.annotate(
                "",
                xy=(xs[idx + 1], ys[idx + 1]),
                xytext=(xs[idx], ys[idx]),
                arrowprops={
                    "arrowstyle": "->",
                    "color": color,
                    "lw": 1.0,
                    "alpha": 0.75,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
            )


def finish_plot(ax, title, show_legend=True):
    """Apply shared XY plot styling."""
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title(title)
    plt.axis("equal")
    plt.grid(True, linestyle="--", alpha=0.3)
    if show_legend:
        ax.legend(loc="best", fontsize=8)
    plt.tight_layout()


def plot_source_frame_order(height, points, output_dir, sample_stride, arrow_stride):
    """Save a source-frame-order debug plot for one height layer."""
    by_block = group_by_source_block(points)
    color_map = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(12, 10))
    for idx, (block_name, block_points) in enumerate(sorted(by_block.items())):
        color = color_map(idx % 10)
        draw_path(ax, block_name, block_points, color, sample_stride, arrow_stride)

    finish_plot(
        ax,
        f"Source frame order at height {height} (sample_stride={sample_stride}, arrows every {arrow_stride} samples)",
    )
    output_path = output_dir / f"height_{str(height).replace('.', '_')}_source_frame_order.png"
    plt.savefig(output_path, dpi=180)
    plt.close()
    return str(output_path.resolve())


def plot_height_strips(height, indexed_stations, output_dir, station_sample_stride, arrow_stride):
    """Save a station/strip plot for one height layer."""
    by_strip = group_stations_by_strip(indexed_stations)
    color_map = plt.get_cmap("turbo")
    fig, ax = plt.subplots(figsize=(12, 10))
    strip_count = max(len(by_strip), 1)

    for strip_idx, stations in sorted(by_strip.items()):
        color = color_map(strip_idx / max(strip_count - 1, 1))
        draw_station_strip(
            ax,
            stations,
            color,
            station_sample_stride,
            arrow_stride,
        )

    # A colorbar is more readable than a legend when a height layer has many strips.
    sm = plt.cm.ScalarMappable(
        cmap=color_map,
        norm=plt.Normalize(vmin=0, vmax=max(strip_count - 1, 1)),
    )
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("strip_idx")

    finish_plot(
        ax,
        f"Station strips at height {height}: {strip_count} strips, {len(indexed_stations)} stations",
        show_legend=False,
    )
    output_path = output_dir / f"height_{str(height).replace('.', '_')}_station_strips.png"
    plt.savefig(output_path, dpi=180)
    plt.close()
    return str(output_path.resolve())


def plot_height_blocks(height, points, output_dir, sample_stride, arrow_stride):
    """Save one directional plot per source block for a height layer."""
    by_block = group_by_source_block(points)
    block_output_paths = {}
    for block_name, block_points in sorted(by_block.items()):
        fig, ax = plt.subplots(figsize=(12, 10))
        draw_path(ax, block_name, block_points, "tab:blue", sample_stride, arrow_stride)
        finish_plot(ax, f"Flight path at height {height}: {block_name}")
        output_path = output_dir / f"height_{str(height).replace('.', '_')}_{block_name}_path.png"
        plt.savefig(output_path, dpi=180)
        plt.close()
        block_output_paths[block_name] = str(output_path.resolve())
    return block_output_paths


def plot_overview(groups, output_dir, sample_stride, arrow_stride):
    """Save one directional XY path plot containing all height layers."""
    height_colors = {
        250.0: "#1f77b4",
        300.0: "#d62728",
        350.0: "#2ca02c",
        550.0: "#9467bd",
    }
    fallback_colors = plt.get_cmap("Dark2")
    linestyles = ["-", "--", "-.", ":"]
    markers = ["o", "s", "^", "D", "P", "X"]
    fig, ax = plt.subplots(figsize=(14, 12))
    fallback_idx = 0

    for height, points in sorted(groups.items()):
        # Overview keeps the source-frame-order paths for a quick coverage check.
        # Use station-strip plots for the actual strip interpretation.
        by_block = group_by_source_block(points)
        color = height_colors.get(height)
        if color is None:
            color = fallback_colors(fallback_idx % fallback_colors.N)
            fallback_idx += 1
        for block_idx, (block_name, block_points) in enumerate(sorted(by_block.items())):
            label = f"z={height}, {block_name}"
            draw_path(
                ax,
                label,
                block_points,
                color,
                sample_stride,
                arrow_stride,
                linestyle=linestyles[block_idx % len(linestyles)],
                marker=markers[block_idx % len(markers)],
            )

    finish_plot(ax, f"All flight paths (sample_stride={sample_stride}, arrows every {arrow_stride} samples)")
    output_path = output_dir / "all_heights_xy.png"
    plt.savefig(output_path, dpi=180)
    plt.close()
    return str(output_path.resolve())


def main():
    parser = argparse.ArgumentParser(description="Visualize MatrixCity/LightAeroGaussian camera flight paths by height.")
    parser.add_argument("--json", required=True, help="Path to transforms_train.json.")
    parser.add_argument("--output", required=True, help="Output directory for PNGs and summary JSON.")
    parser.add_argument("--sample-stride", type=int, default=20, help="Plot every Nth frame per height layer.")
    parser.add_argument("--arrow-stride", type=int, default=12, help="Draw one arrow every N sampled path segments.")
    parser.add_argument("--plot-overview", action="store_true", help="Also save one overview plot containing all height layers.")
    parser.add_argument("--plot-source-frame-order", action="store_true", help="Also save debug plots connected in original source frame order.")
    parser.add_argument("--strip-tolerance", type=float, default=0.05, help="Primary-axis tolerance for grouping stations into one strip.")
    parser.add_argument("--station-sample-stride", type=int, default=1, help="Plot every Nth station in station/strip plots.")
    args = parser.parse_args()

    if args.sample_stride <= 0:
        raise ValueError("--sample-stride must be greater than 0")
    if args.arrow_stride <= 0:
        raise ValueError("--arrow-stride must be greater than 0")
    if args.station_sample_stride <= 0:
        raise ValueError("--station-sample-stride must be greater than 0")

    json_path = Path(args.json)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    groups = load_positions(json_path)
    summary = {
        "json_path": str(json_path.resolve()),
        "sample_stride": args.sample_stride,
        "arrow_stride": args.arrow_stride,
        "plot_source_frame_order": args.plot_source_frame_order,
        "strip_tolerance": args.strip_tolerance,
        "station_sample_stride": args.station_sample_stride,
        "heights": {},
    }

    if args.plot_overview:
        summary["overview_plot_path"] = plot_overview(groups, output_dir, args.sample_stride, args.arrow_stride)

    for height, points in sorted(groups.items()):
        # Per-height output is centered on station/strip concepts used by scene partition.
        stations = build_stations(points)
        height_summary = summarize_height(points)
        primary_axis, secondary_axis = infer_primary_secondary_axis(height_summary)
        indexed_stations = assign_strips(
            stations,
            primary_axis=primary_axis,
            secondary_axis=secondary_axis,
            strip_tolerance=args.strip_tolerance,
        )
        height_summary["auto_primary_secondary_axis"] = [primary_axis, secondary_axis]
        height_summary["axis_source"] = "auto"
        height_summary.update(summarize_strips(indexed_stations))
        height_summary["station_strip_plot_path"] = plot_height_strips(
            height,
            indexed_stations,
            output_dir,
            args.station_sample_stride,
            args.arrow_stride,
        )
        if args.plot_source_frame_order:
            # This optional debug plot follows raw source frame order and may include
            # inter-strip jump lines; it is not the canonical strip visualization.
            height_summary["source_frame_order_plot_path"] = plot_source_frame_order(
                height, points, output_dir, args.sample_stride, args.arrow_stride
            )
            height_summary["source_block_plot_paths"] = plot_height_blocks(
                height, points, output_dir, args.sample_stride, args.arrow_stride
            )
        summary["heights"][str(height)] = height_summary
        print(
            f"height {height}: frames={height_summary['frame_count']}, "
            f"stations={height_summary['station_count']}, strips={height_summary['strip_count']}, "
            f"move_axis={height_summary['dominant_sequence_move_axis']}, "
            f"auto_axis={height_summary['auto_primary_secondary_axis']}"
        )

    summary_path = output_dir / "flight_path_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()


