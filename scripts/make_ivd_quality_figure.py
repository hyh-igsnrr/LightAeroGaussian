"""Build the controlled multi-scale qualitative comparison for Section IV-D.

The figure uses one camera XY location at three heights and applies the same
normalized crop to every row. Source RGB values are displayed without tone,
contrast, sharpness, or colour adjustments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image


# The two settings adjacent to the default expose local sensitivity, while 2.0
# serves as an intentionally aggressive endpoint.  The remaining sweep values
# are reported quantitatively and are omitted here to keep the crops legible.
TAUS = ("0.4", "1.0", "1.2", "1.4", "2.0")
HEIGHT_SPECS = (
    {"height": 1200, "frame": 284},
    {"height": 600, "frame": 704},
    {"height": 260, "frame": 1124},
)
IMAGE_STEM = "ivd_controlled_multiscale_topdown_plateaus"
DEFAULT_ROI = (0.34, 0.275, 0.32, 0.45)  # x, y, width, height fractions
RASTER_EXPORT_DEFAULTS = {"dpi": 600}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create the IV-D multi-scale local quality comparison."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        required=True,
        help="Directory containing route1-SH3TauX result folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper_figures/ivd_quality_comparison"),
        help="Directory for SVG/PDF/PNG/TIFF outputs and traceability metadata.",
    )
    parser.add_argument(
        "--roi",
        type=float,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
        default=DEFAULT_ROI,
        help="Normalized crop rectangle shared by all rows (default: %(default)s).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=RASTER_EXPORT_DEFAULTS["dpi"],
        help="Raster export resolution (default: 600).",
    )
    return parser.parse_args()


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.5,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "savefig.facecolor": "white",
        }
    )


def source_image_path(root: Path, tau: str, frame: int) -> Path:
    name = f"{IMAGE_STEM}_{frame:06d}_{frame:06d}.png"
    return root / f"route1-SH3Tau{tau}" / "images" / name


def read_rgb(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing source image: {path}")
    with Image.open(path) as image:
        if image.mode != "RGB":
            image = image.convert("RGB")
        return np.asarray(image)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def roi_pixels(
    shape: tuple[int, ...], roi: tuple[float, float, float, float]
) -> tuple[int, int, int, int]:
    height, width = shape[:2]
    x_frac, y_frac, w_frac, h_frac = roi
    if not (
        0 <= x_frac < 1
        and 0 <= y_frac < 1
        and 0 < w_frac <= 1
        and 0 < h_frac <= 1
        and x_frac + w_frac <= 1
        and y_frac + h_frac <= 1
    ):
        raise ValueError(f"ROI must lie inside [0, 1] x [0, 1], received {roi}")
    x0 = int(round(x_frac * width))
    y0 = int(round(y_frac * height))
    x1 = int(round((x_frac + w_frac) * width))
    y1 = int(round((y_frac + h_frac) * height))
    return x0, y0, x1, y1


def load_camera_positions(root: Path) -> dict[int, list[float]]:
    summary_path = root / "route1-SH3Tau0.4" / "render_video_summary.json"
    if not summary_path.is_file():
        return {}
    with summary_path.open("r", encoding="utf-8") as stream:
        summary = json.load(stream)
    requested = {int(spec["frame"]) for spec in HEIGHT_SPECS}
    positions: dict[int, list[float]] = {}
    for frame in summary.get("frames", []):
        index = int(frame.get("route_frame_index", -1))
        if index in requested:
            positions[index] = [float(value) for value in frame["camera_position"]]
    return positions


def verify_camera_positions(
    positions: dict[int, list[float]], tolerance: float = 1e-3
) -> None:
    expected_frames = {int(spec["frame"]) for spec in HEIGHT_SPECS}
    missing_frames = expected_frames.difference(positions)
    if missing_frames:
        raise ValueError(
            "Missing camera positions for selected frames: "
            f"{sorted(missing_frames)}"
        )

    xy = np.asarray([positions[int(spec["frame"])][:2] for spec in HEIGHT_SPECS])
    if not np.allclose(xy, xy[0], atol=tolerance, rtol=0):
        raise ValueError(f"Selected frames do not share the same camera XY: {xy.tolist()}")

    for spec in HEIGHT_SPECS:
        frame = int(spec["frame"])
        expected_height = float(spec["height"])
        observed_height = float(positions[frame][2])
        if not np.isclose(observed_height, expected_height, atol=tolerance, rtol=0):
            raise ValueError(
                f"Frame {frame} has camera height {observed_height}, "
                f"expected {expected_height}."
            )


def add_border(ax: plt.Axes, color: str, linewidth: float = 0.8) -> None:
    ax.add_patch(
        Rectangle(
            (0, 0),
            1,
            1,
            transform=ax.transAxes,
            fill=False,
            edgecolor=color,
            linewidth=linewidth,
            clip_on=False,
            zorder=5,
        )
    )


def build_figure(
    input_root: Path,
    output_dir: Path,
    roi: tuple[float, float, float, float],
    dpi=600,
) -> list[Path]:
    configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)

    images: dict[tuple[int, str], np.ndarray] = {}
    sources: list[dict[str, Any]] = []
    source_shape: tuple[int, ...] | None = None
    for spec in HEIGHT_SPECS:
        frame = int(spec["frame"])
        for tau in TAUS:
            path = source_image_path(input_root, tau, frame)
            rgb = read_rgb(path)
            if source_shape is None:
                source_shape = rgb.shape
            elif rgb.shape != source_shape:
                raise ValueError(
                    f"All images must have the same dimensions: {path} has {rgb.shape}, "
                    f"expected {source_shape}."
                )
            images[(frame, tau)] = rgb
            sources.append(
                {
                    "height": int(spec["height"]),
                    "frame": frame,
                    "tau": tau,
                    "relative_source": str(path.relative_to(input_root)),
                    "sha256": sha256(path),
                }
            )

    expected_image_count = len(HEIGHT_SPECS) * len(TAUS)
    if len(images) != expected_image_count or len(sources) != expected_image_count:
        raise ValueError(
            f"Expected {expected_image_count} unique source images, "
            f"loaded {len(images)} images and {len(sources)} source records."
        )

    assert source_shape is not None
    crop_box = roi_pixels(source_shape, roi)
    x0, y0, x1, y1 = crop_box

    camera_positions = load_camera_positions(input_root)
    verify_camera_positions(camera_positions)

    fig = plt.figure(figsize=(7.2, 3.85), facecolor="white")
    grid = fig.add_gridspec(
        3,
        6,
        left=0.065,
        right=0.995,
        bottom=0.02,
        top=0.90,
        width_ratios=(1.22, 1.0, 1.0, 1.0, 1.0, 1.0),
        hspace=0.045,
        wspace=0.025,
    )

    column_titles = (
        r"Full view ($\tau=0.4$)",
        "$\\tau=0.4$\n(reference)",
        r"$\tau=1.0$",
        r"$\tau=1.2$",
        r"$\tau=1.4$",
        r"$\tau=2.0$",
    )
    crop_border_color = "#202020"
    roi_color = "#FFD54F"

    for row, spec in enumerate(HEIGHT_SPECS):
        frame = int(spec["frame"])
        context = images[(frame, "0.4")]

        ax_context = fig.add_subplot(grid[row, 0])
        ax_context.imshow(context, interpolation="nearest", resample=False)
        ax_context.set_axis_off()
        ax_context.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor="black",
                linewidth=2.2,
                zorder=4,
            )
        )
        ax_context.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor=roi_color,
                linewidth=1.15,
                zorder=5,
            )
        )
        ax_context.text(
            -0.19,
            0.50,
            rf"$h={int(spec['height'])}$",
            transform=ax_context.transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=8,
            color="black",
        )

        if row == 0:
            ax_context.set_title(column_titles[0], fontsize=7.8, pad=5)

        for column, tau in enumerate(TAUS, start=1):
            ax_crop = fig.add_subplot(grid[row, column])
            crop = images[(frame, tau)][y0:y1, x0:x1]
            ax_crop.imshow(crop, interpolation="nearest", resample=False)
            ax_crop.set_axis_off()
            add_border(ax_crop, crop_border_color, linewidth=0.7)
            if row == 0:
                ax_crop.set_title(
                    column_titles[column],
                    fontsize=7.8,
                    pad=4,
                    color="black",
                )

    base = output_dir / "fig_ivd_multiscale_quality_crops"
    outputs = [
        base.with_suffix(".svg"),
        base.with_suffix(".pdf"),
        base.with_suffix(".png"),
        base.with_suffix(".tiff"),
    ]
    fig.savefig(outputs[0], bbox_inches="tight", pad_inches=0.02)
    fig.savefig(outputs[1], bbox_inches="tight", pad_inches=0.02)
    fig.savefig(outputs[2], dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(
        outputs[3],
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.02,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)

    metadata = {
        "figure": "IV-D controlled multi-scale local quality comparison",
        "source_dimensions": {"width": source_shape[1], "height": source_shape[0]},
        "normalized_roi": {"x": roi[0], "y": roi[1], "width": roi[2], "height": roi[3]},
        "pixel_roi_xyxy": {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
        "camera_positions": {str(key): value for key, value in camera_positions.items()},
        "shared_xy_verified": len(camera_positions) == len(HEIGHT_SPECS),
        "image_adjustments": "none",
        "interpolation": "nearest",
        "displayed_thresholds": list(TAUS),
        "column_roles": {
            "0.4": "conservative dynamic-LoD reference",
            "1.0": "lower adjacent setting",
            "1.2": "default setting",
            "1.4": "higher adjacent setting",
            "2.0": "aggressive stress-test endpoint",
        },
        "sources": sources,
    }
    metadata_path = base.with_name(f"{base.name}_metadata.json")
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    outputs.append(metadata_path)
    return outputs


def main() -> None:
    args = parse_args()
    outputs = build_figure(
        input_root=args.input_root.resolve(),
        output_dir=args.output_dir.resolve(),
        roi=tuple(args.roi),
        dpi=args.dpi,
    )
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
