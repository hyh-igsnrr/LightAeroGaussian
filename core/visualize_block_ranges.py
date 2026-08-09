import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import colormaps, cm, colors
from matplotlib.patches import Rectangle


def _add_rect(ax, xy_range, edgecolor, linewidth, linestyle, alpha, label=None):
    x_min, x_max, y_min, y_max = xy_range
    rect = Rectangle(
        (x_min, y_min),
        x_max - x_min,
        y_max - y_min,
        fill=False,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        alpha=alpha,
        label=label,
    )
    ax.add_patch(rect)


def _range_center(xy_range):
    x_min, x_max, y_min, y_max = xy_range
    return (x_min + x_max) * 0.5, (y_min + y_max) * 0.5


def _collect_global_range(blocks, range_key):
    ranges = [block[range_key] for block in blocks if range_key in block]
    x_min = min(r[0] for r in ranges)
    x_max = max(r[1] for r in ranges)
    y_min = min(r[2] for r in ranges)
    y_max = max(r[3] for r in ranges)
    return [x_min, x_max, y_min, y_max]


def _selected_station_range(block):
    return block.get("selected_station_range", block.get("expanded_camera_range"))


def _expanded_block_range(block):
    return block.get("expanded_block_range", _selected_station_range(block))


def _set_axis_limits(ax, xy_range, margin_ratio=0.04):
    x_min, x_max, y_min, y_max = xy_range
    x_pad = (x_max - x_min) * margin_ratio
    y_pad = (y_max - y_min) * margin_ratio
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)


def plot_all_blocks(summary, output_dir, show_labels=True):
    blocks = list(summary["blocks"].values())
    global_range = _collect_global_range(blocks, "pointcloud_range")

    fig, ax = plt.subplots(figsize=(16, 14))
    for block in blocks:
        _add_rect(
            ax,
            block["pointcloud_range"],
            edgecolor="#f59e0b",
            linewidth=0.8,
            linestyle=":",
            alpha=0.55,
        )
        _add_rect(
            ax,
            block["core_block_range"],
            edgecolor="#111827",
            linewidth=1.0,
            linestyle="-",
            alpha=0.9,
        )

        if show_labels:
            cx, cy = _range_center(block["core_block_range"])
            ax.text(
                cx,
                cy,
                f"r{block['block_row']}\nc{block['block_col']}",
                ha="center",
                va="center",
                fontsize=6,
                color="#111827",
            )

    _add_rect(ax, blocks[0]["core_block_range"], "#111827", 1.4, "-", 1.0, "core block")
    _add_rect(ax, blocks[0]["pointcloud_range"], "#f59e0b", 1.4, ":", 1.0, "point cloud crop")

    _set_axis_limits(ax, global_range)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(
        f"Station partition block ranges: {len(blocks)} blocks "
        f"({summary['x_blocks']} x {summary['y_blocks']})"
    )
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()

    output_path = output_dir / "all_block_ranges.png"
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_expansion_heatmap(summary, output_dir, show_labels=True):
    blocks = list(summary["blocks"].values())
    global_range = _collect_global_range(blocks, "pointcloud_range")
    ratios = [
        block["expanded_station_count"] / max(block["core_station_count"], 1)
        for block in blocks
    ]
    norm = colors.Normalize(vmin=min(ratios), vmax=max(ratios))
    cmap = colormaps["viridis"]

    fig, ax = plt.subplots(figsize=(16, 14))
    for block, ratio in zip(blocks, ratios):
        x_min, x_max, y_min, y_max = block["core_block_range"]
        rect = Rectangle(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            facecolor=cmap(norm(ratio)),
            edgecolor="#111827",
            linewidth=0.65,
            alpha=0.85,
        )
        ax.add_patch(rect)
        if show_labels:
            cx, cy = _range_center(block["core_block_range"])
            ax.text(
                cx,
                cy,
                f"{ratio:.1f}x",
                ha="center",
                va="center",
                fontsize=6,
                color="#0f172a",
            )

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("expanded_station_count / core_station_count")

    _set_axis_limits(ax, global_range)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("Station expansion ratio by core block")
    ax.grid(True, linestyle="--", alpha=0.15)
    fig.tight_layout()

    output_path = output_dir / "block_expansion_ratio.png"
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Visualize station partition block ranges.")
    parser.add_argument(
        "--summary",
        required=True,
        help="Path to partition_station_summary.json.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output directory. Default: <summary_dir>/block_range_vis.",
    )
    parser.add_argument(
        "--no-labels",
        action="store_true",
        help="Hide row/column labels in the overview plot.",
    )
    args = parser.parse_args()

    summary_path = Path(args.summary)
    output_dir = Path(args.output) if args.output else summary_path.parent / "block_range_vis"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    overview_path = plot_all_blocks(summary, output_dir, show_labels=not args.no_labels)
    print(f"Saved overview to {overview_path}")
    heatmap_path = plot_expansion_heatmap(summary, output_dir, show_labels=not args.no_labels)
    print(f"Saved expansion heatmap to {heatmap_path}")


if __name__ == "__main__":
    main()


