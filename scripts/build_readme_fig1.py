"""Assemble README Fig. 1 using the layout stored in the paper DOCX."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "assets" / "figures"

# Display extents read from the paper DOCX, in English Metric Units (EMU).
TOP_EXTENT = (6_509_857, 2_371_416)
BOTTOM_LEFT_EXTENT = (3_236_818, 1_596_493)
BOTTOM_RIGHT_EXTENT = (2_997_424, 1_573_804)
TABLE_GRID = (5_261, 5_107)
FINAL_WIDTH_MM = 180.8
OUTPUT_DPI = 300

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7.2,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def add_panel(fig, image, x, y, width, height, canvas_width, canvas_height):
    axis = fig.add_axes(
        [
            x / canvas_width,
            y / canvas_height,
            width / canvas_width,
            height / canvas_height,
        ]
    )
    axis.imshow(image, aspect="auto", interpolation="lanczos")
    axis.set_axis_off()


def main():
    panel_a = Image.open(FIGURE_DIR / "fig1a_overview.png").convert("RGB")
    panel_b = Image.open(FIGURE_DIR / "fig1b_local_detail.png").convert("RGB")
    panel_c = Image.open(FIGURE_DIR / "fig1c_vram_scalability.png").convert("RGB")

    # Use panel (a) as the layout-unit reference. All lower-panel dimensions
    # and table-column widths come from the corresponding DOCX values.
    canvas_width = panel_a.width
    pixels_per_emu = canvas_width / TOP_EXTENT[0]
    top_height = round(TOP_EXTENT[1] * pixels_per_emu)
    left_width = round(BOTTOM_LEFT_EXTENT[0] * pixels_per_emu)
    left_height = round(BOTTOM_LEFT_EXTENT[1] * pixels_per_emu)
    right_width = round(BOTTOM_RIGHT_EXTENT[0] * pixels_per_emu)
    right_height = round(BOTTOM_RIGHT_EXTENT[1] * pixels_per_emu)
    left_cell_width = round(canvas_width * TABLE_GRID[0] / sum(TABLE_GRID))
    right_cell_width = canvas_width - left_cell_width
    label_height = 52
    lower_height = max(left_height, right_height)
    canvas_height = top_height + label_height + lower_height + label_height

    width_inches = FINAL_WIDTH_MM / 25.4
    height_inches = width_inches * canvas_height / canvas_width
    fig = plt.figure(figsize=(width_inches, height_inches), facecolor="white")

    # Matplotlib positions from the lower-left; the DOCX table orders rows from
    # the top, so the two label rows are accounted for explicitly here.
    lower_label_y = 0
    lower_panel_y = label_height
    top_label_y = label_height + lower_height
    top_panel_y = top_label_y + label_height
    left_x = (left_cell_width - left_width) / 2
    right_x = left_cell_width + (right_cell_width - right_width) / 2

    add_panel(
        fig,
        panel_a,
        0,
        top_panel_y,
        canvas_width,
        top_height,
        canvas_width,
        canvas_height,
    )
    add_panel(
        fig,
        panel_b,
        left_x,
        lower_panel_y,
        left_width,
        left_height,
        canvas_width,
        canvas_height,
    )
    add_panel(
        fig,
        panel_c,
        right_x,
        lower_panel_y + lower_height - right_height,
        right_width,
        right_height,
        canvas_width,
        canvas_height,
    )

    fig.text(
        0.5,
        (top_label_y + label_height / 2) / canvas_height,
        "a) Ultra-large-scale aerial scene (~25 km²)",
        ha="center",
        va="center",
    )
    fig.text(
        (left_cell_width / 2) / canvas_width,
        (lower_label_y + label_height / 2) / canvas_height,
        "b) Local detail",
        ha="center",
        va="center",
    )
    fig.text(
        (left_cell_width + right_cell_width / 2) / canvas_width,
        (lower_label_y + label_height / 2) / canvas_height,
        "c) VRAM scalability",
        ha="center",
        va="center",
    )

    output = FIGURE_DIR / "fig1"
    fig.savefig(output.with_suffix(".png"), dpi=OUTPUT_DPI, facecolor="white")
    fig.savefig(output.with_suffix(".svg"), facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(output.with_suffix(".png"))


if __name__ == "__main__":
    main()
