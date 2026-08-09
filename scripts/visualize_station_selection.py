import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def add_rect(axis, bounds, color, label, linewidth):
    x_min, x_max, y_min, y_max = bounds
    axis.add_patch(
        Rectangle(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            fill=False,
            edgecolor=color,
            linewidth=linewidth,
            label=label,
        )
    )


def station_key(frame):
    matrix = np.asarray(frame["transform_matrix"], dtype=float)
    return (
        round(float(matrix[0, 3]), 6),
        round(float(matrix[1, 3]), 6),
        round(float(matrix[2, 3]), 6),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Visualize how view filtering keeps images per station."
    )
    parser.add_argument("--partition-block", required=True, help="Partition block folder.")
    parser.add_argument("--train-block", required=True, help="Train block folder.")
    parser.add_argument("--output", required=True, help="Output PNG path.")
    args = parser.parse_args()

    partition_block = Path(args.partition_block)
    train_block = Path(args.train_block)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    block_info = read_json(partition_block / "block_info.json")
    transforms = read_json(partition_block / "transforms_train.json")
    view_log = read_json(train_block / "view_filter_log.json")
    metrics_by_frame = {metric["frame_index"]: metric for metric in view_log["metrics"]}

    stations = {}
    for frame in transforms["frames"]:
        key = station_key(frame)
        metric = metrics_by_frame.get(frame["frame_index"])
        stations.setdefault(key, {"x": key[0], "y": key[1], "frames": []})[
            "frames"
        ].append(metric)

    core_range = block_info["core_block_range"]
    expanded_range = block_info["expanded_block_range"]
    pointcloud_range = block_info["pointcloud_range"]

    xs = []
    ys = []
    kept_counts = []
    core_flags = []
    for station in stations.values():
        x = station["x"]
        y = station["y"]
        kept_count = sum(
            1 for metric in station["frames"] if metric and metric.get("selected")
        )
        xs.append(x)
        ys.append(y)
        kept_counts.append(kept_count)
        core_flags.append(
            core_range[0] <= x <= core_range[1] and core_range[2] <= y <= core_range[3]
        )

    xs = np.asarray(xs)
    ys = np.asarray(ys)
    kept_counts = np.asarray(kept_counts)
    core_flags = np.asarray(core_flags)

    fig, (axis_map, axis_hist) = plt.subplots(
        1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    scatter = axis_map.scatter(
        xs,
        ys,
        c=kept_counts,
        cmap="viridis",
        vmin=0,
        vmax=4,
        s=np.where(core_flags, 70, 38),
        edgecolors=np.where(core_flags, "black", "none"),
        linewidths=np.where(core_flags, 0.8, 0.0),
    )
    add_rect(axis_map, core_range, "red", "core block", 2.4)
    add_rect(axis_map, expanded_range, "dodgerblue", "expanded station range", 2.0)
    add_rect(axis_map, pointcloud_range, "gray", "pointcloud crop", 1.2)
    axis_map.set_title(f"{partition_block.name}: selected views per station")
    axis_map.set_xlabel("x")
    axis_map.set_ylabel("y")
    axis_map.set_aspect("equal", adjustable="box")
    axis_map.legend(loc="upper right")
    colorbar = fig.colorbar(scatter, ax=axis_map, fraction=0.046, pad=0.03)
    colorbar.set_label("selected images per station")
    colorbar.set_ticks([0, 1, 2, 3, 4])

    labels = [str(index) for index in range(5)]
    core_hist = [int(((kept_counts == index) & core_flags).sum()) for index in range(5)]
    expanded_hist = [
        int(((kept_counts == index) & ~core_flags).sum()) for index in range(5)
    ]
    x_positions = np.arange(len(labels))
    bar_width = 0.38
    axis_hist.bar(x_positions - bar_width / 2, core_hist, bar_width, label="core")
    axis_hist.bar(
        x_positions + bar_width / 2, expanded_hist, bar_width, label="expanded-only"
    )
    axis_hist.set_title("Station count by kept images")
    axis_hist.set_xlabel("kept images at station")
    axis_hist.set_ylabel("station count")
    axis_hist.set_xticks(x_positions, labels)
    axis_hist.legend()

    summary = (
        f"candidate frames: {view_log['frame_count_before_filter']}\n"
        f"kept frames: {view_log['frame_count_after_filter']}\n"
        f"filtered frames: {view_log['frame_count_filtered']}\n"
        f"core stations: {block_info['core_station_count']}\n"
        f"expanded stations: {block_info['expanded_station_count']}"
    )
    axis_hist.text(
        0.02,
        0.98,
        summary,
        transform=axis_hist.transAxes,
        va="top",
        ha="left",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "lightgray"},
    )

    fig.tight_layout()
    fig.savefig(output, dpi=180)
    print(output)
    print(f"core_hist={core_hist}")
    print(f"expanded_hist={expanded_hist}")


if __name__ == "__main__":
    main()


