import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from core.camera_paths import load_transforms_json
from realtime.camera import CameraState, frame_c2w
from realtime.lod_selector import LodSelector


class SelectionScene:
    """Minimal scene metadata required by LodSelector."""

    def __init__(self, lod_root, lod_info_name):
        lod_root = Path(lod_root)
        lod_info = torch.load(lod_root / lod_info_name, map_location="cpu")
        self.length_list = lod_info["length_list"]
        self.valid_lod_levels = [
            name for name, lengths in self.length_list.items() if len(lengths) > 0
        ]
        self.boxs_vertex = np.load(lod_root / "boxs_vertex.npy")
        with (lod_root / "centers.json").open("r", encoding="utf-8-sig") as file:
            self.box_centers = json.load(file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--route", required=True)
    parser.add_argument("--lod-root", required=True)
    parser.add_argument("--lod-info-name", default="lod_info.pt")
    parser.add_argument("--tau", type=float, default=0.4)
    parser.add_argument("--frame-stride", type=int, default=10)
    parser.add_argument(
        "--override-heights",
        type=float,
        nargs="*",
        help="Evaluate the same route XY poses at one or more fixed Z heights.",
    )
    args = parser.parse_args()

    route = load_transforms_json(args.route)
    scene = SelectionScene(args.lod_root, args.lod_info_name)
    selector = LodSelector(
        scene,
        fixed_lod_level=None,
        frustum_far_margin=1.0,
        lod_mode="analytical_sse_content_weighted",
        geometric_error_scale=1.0,
        sse_tau_pixels=args.tau,
        geometric_error_source="block_xy_spacing",
        sort_visible_by_distance=False,
        selection_fov_margin=1.0,
        content_weighted_sse={
            "enabled": True,
            "reference_lod_level": "lod0",
            "reference_count_quantile": 0.5,
            "alpha": 0.5,
            "min_weight": 0.01,
            "max_weight": 1.0,
        },
        sat_use_gpu=False,
    )

    sampled_frames = route.frames[:: args.frame_stride]
    heights = args.override_heights or [None]
    for height in heights:
        lod_counts = Counter()
        visible_block_counts = []
        active_gaussian_counts = []
        for frame in sampled_frames:
            c2w = frame_c2w(frame)
            if height is not None:
                c2w[2, 3] = height
            state = CameraState(
                c2w,
                route.camera_info["w"],
                route.camera_info["h"],
                route.camera_info,
            )
            selection = selector.select(
                state,
                (route.camera_info["w"], route.camera_info["h"]),
            )
            lod_counts.update(selection.lod_levels)
            visible_block_counts.append(len(selection.block_ids))
            active_gaussian_counts.append(selection.estimated_gaussian_count)

        total_assignments = sum(lod_counts.values())
        percentages = {
            name: 100.0 * count / max(total_assignments, 1)
            for name, count in sorted(lod_counts.items())
        }
        dominant_lod = max(lod_counts, key=lod_counts.get) if lod_counts else None
        print(f"route={route.name}")
        print(f"height={'route' if height is None else height}")
        print(f"sampled_frames={len(sampled_frames)} stride={args.frame_stride}")
        print(f"tau={args.tau}")
        print(f"lod_counts={dict(sorted(lod_counts.items()))}")
        print(f"lod_percentages={percentages}")
        print(f"dominant_lod={dominant_lod}")
        print(f"avg_visible_blocks={np.mean(visible_block_counts):.3f}")
        print(f"avg_estimated_gaussians={np.mean(active_gaussian_counts):.0f}")
        print()


if __name__ == "__main__":
    main()
