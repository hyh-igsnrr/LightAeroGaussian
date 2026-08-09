import argparse
import json
import math
from pathlib import Path

import numpy as np


INTRINSICS = {
    "camera_angle_x": 0.7853981852531433,
    "fl_x": 1158.8224741214817,
    "fl_y": 1158.8224741214817,
    "cx": 480.0,
    "cy": 270.0,
    "w": 960,
    "h": 540,
}

# All seven routes use this horizontal path. Later fixed-height routes must call
# shared_xy_position() unchanged so height remains the only route variable.
XY_START = np.array([-1450.0, 700.0], dtype=np.float64)
XY_END = np.array([1050.0, 1900.0], dtype=np.float64)
LATERAL_SWAY = 80.0


def shared_xy_position(u):
    """Return the common dense-city horizontal path at normalized time u."""

    xy = XY_START * (1.0 - u) + XY_END * u
    xy[1] += LATERAL_SWAY * math.sin(2.0 * math.pi * u)
    return xy


def smoothstep(u):
    return u * u * (3.0 - 2.0 * u)


def log_height_interpolation(height_start, height_end, u):
    s = smoothstep(float(np.clip(u, 0.0, 1.0)))
    return math.exp(
        (1.0 - s) * math.log(float(height_start))
        + s * math.log(float(height_end))
    )


def topdown_c2w(position):
    """Create a fixed-yaw, vertically downward NeRF-style camera transform."""

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 3] = np.asarray(position, dtype=np.float64)
    return c2w


ROUTE_SPECS = [
    {
        "route_id": "r1",
        "scale_name": "very_low_altitude",
        "height": 260.0,
        "expected_lod_distribution": {"lod0": 63.6, "lod1": 35.8, "lod2": 0.6},
        "expected_avg_visible_blocks": 2.608,
        "expected_avg_active_gaussians": 3880649,
    },
    {
        "route_id": "r2",
        "scale_name": "low_altitude",
        "height": 400.0,
        "expected_lod_distribution": {"lod1": 64.6, "lod2": 35.4},
        "expected_avg_visible_blocks": 3.558,
        "expected_avg_active_gaussians": 2675700,
    },
    {
        "route_id": "r3",
        "scale_name": "medium_low_altitude",
        "height": 600.0,
        "expected_lod_distribution": {"lod2": 57.8, "lod3": 42.2},
        "expected_avg_visible_blocks": 5.192,
        "expected_avg_active_gaussians": 1863999,
    },
    {
        "route_id": "r4",
        "scale_name": "mid_altitude",
        "height": 850.0,
        "expected_lod_distribution": {"lod3": 66.1, "lod4": 33.9},
        "expected_avg_visible_blocks": 7.775,
        "expected_avg_active_gaussians": 1462560,
    },
    {
        "route_id": "r5",
        "scale_name": "high_altitude",
        "height": 1200.0,
        "expected_lod_distribution": {"lod4": 72.4, "lod5": 27.6},
        "expected_avg_visible_blocks": 12.067,
        "expected_avg_active_gaussians": 1173086,
    },
    {
        "route_id": "r6",
        "scale_name": "very_high_altitude",
        "height": 9000.0,
        "expected_lod_distribution": {"lod5": 100.0},
        "expected_avg_visible_blocks": 177.592,
        "expected_avg_active_gaussians": 7807913,
    },
]

IVD_HEIGHTS = [9000.0, 1200.0, 850.0, 600.0, 400.0, 260.0]


def generate_fixed_height_route(name, height, num_frames, route_spec):
    frames = []
    for index in range(num_frames):
        u = index / max(num_frames - 1, 1)
        x, y = shared_xy_position(u)
        position = np.array([x, y, height], dtype=np.float64)
        frames.append(
            {
                "file_path": f"{name}/{index:06d}",
                "transform_matrix": topdown_c2w(position).tolist(),
                "route_segment": "fixed_height_topdown",
            }
        )

    return {
        **INTRINSICS,
        "frames": frames,
        "route_design": {
            "name": name,
            "evaluation_family": "multiscale_fixed_height_topdown",
            "description": (
                f"{route_spec['route_id'].upper()} fixed-height top-down route "
                f"for {route_spec['scale_name'].replace('_', ' ')} viewing. "
                "All fixed-height routes share exactly the same XY path, camera "
                "orientation, intrinsics, and frame count. LoD levels are selected "
                "online and are not forced by the route."
            ),
            "route_id": route_spec["route_id"].upper(),
            "viewing_scale": route_spec["scale_name"],
            "fixed_height": float(height),
            "calibration_tau_pixels": 1.2,
            "lod_is_forced": False,
            "expected_block_assignment_percent_at_tau_1_2": route_spec[
                "expected_lod_distribution"
            ],
            "expected_avg_visible_blocks_at_tau_1_2": route_spec[
                "expected_avg_visible_blocks"
            ],
            "expected_avg_active_gaussians_at_tau_1_2": route_spec[
                "expected_avg_active_gaussians"
            ],
            "shared_xy_path": {
                "start": XY_START.tolist(),
                "end": XY_END.tolist(),
                "lateral_sway": LATERAL_SWAY,
                "formula": (
                    "xy(u)=start*(1-u)+end*u; "
                    "y(u)+=lateral_sway*sin(2*pi*u)"
                ),
            },
            "camera_policy": {
                "orientation": "fixed vertical top-down",
                "fixed_yaw": True,
                "intrinsics_shared_across_routes": True,
                "frame_count_shared_across_routes": True,
            },
            "safety_check": {
                "near_path_geometry_z_max": 208.7,
                "minimum_vertical_clearance": float(height - 208.7),
                "checked_xy_radius": 300.0,
            },
        },
    }


def transition_height(frame_index, num_frames):
    """R7 high-to-low schedule with endpoint dwell and five equal transitions."""

    if num_frames < 12:
        raise ValueError("R7 requires at least 12 frames.")

    # The canonical 1200-frame schedule is:
    #   [0, 99]       dwell at 9000
    #   [100, 299]    9000 -> 1200
    #   [300, 499]    1200 -> 850
    #   [500, 699]    850 -> 600
    #   [700, 899]    600 -> 400
    #   [900, 1099]   400 -> 260
    #   [1100, 1199]  dwell at 260
    normalized_index = frame_index * 1200.0 / float(num_frames)
    if normalized_index < 100.0:
        return 9000.0, "very_high_dwell"
    if normalized_index < 300.0:
        u = (normalized_index - 100.0) / 199.0
        return log_height_interpolation(9000.0, 1200.0, u), "lod5_to_lod4"
    if normalized_index < 500.0:
        u = (normalized_index - 300.0) / 199.0
        return log_height_interpolation(1200.0, 850.0, u), "lod4_to_lod3"
    if normalized_index < 700.0:
        u = (normalized_index - 500.0) / 199.0
        return log_height_interpolation(850.0, 600.0, u), "lod3_to_lod2"
    if normalized_index < 900.0:
        u = (normalized_index - 700.0) / 199.0
        return log_height_interpolation(600.0, 400.0, u), "lod2_to_lod1"
    if normalized_index < 1100.0:
        u = (normalized_index - 900.0) / 199.0
        return log_height_interpolation(400.0, 260.0, u), "lod1_to_lod0"
    return 260.0, "very_low_dwell"


def generate_altitude_transition_route(name, num_frames):
    frames = []
    for index in range(num_frames):
        u = index / max(num_frames - 1, 1)
        x, y = shared_xy_position(u)
        height, segment = transition_height(index, num_frames)
        position = np.array([x, y, height], dtype=np.float64)
        frames.append(
            {
                "file_path": f"{name}/{index:06d}",
                "transform_matrix": topdown_c2w(position).tolist(),
                "route_segment": segment,
            }
        )

    return {
        **INTRINSICS,
        "frames": frames,
        "route_design": {
            "name": name,
            "evaluation_family": "multiscale_continuous_altitude_transition",
            "description": (
                "R7 continuous global-to-local descent on the same dense-city "
                "XY path, camera orientation, intrinsics, and frame count as "
                "R1-R6. Height changes from 9000 to 260 through five log-space "
                "smoothstep transitions. LoD levels are selected online and are "
                "not forced by the route."
            ),
            "route_id": "R7",
            "viewing_scale": "continuous_altitude_descent",
            "height_start": 9000.0,
            "height_end": 260.0,
            "calibration_tau_pixels": 1.2,
            "lod_is_forced": False,
            "height_schedule_1200_frames": [
                {"frames": [0, 99], "height": 9000.0},
                {"frames": [100, 299], "height": [9000.0, 1200.0]},
                {"frames": [300, 499], "height": [1200.0, 850.0]},
                {"frames": [500, 699], "height": [850.0, 600.0]},
                {"frames": [700, 899], "height": [600.0, 400.0]},
                {"frames": [900, 1099], "height": [400.0, 260.0]},
                {"frames": [1100, 1199], "height": 260.0},
            ],
            "height_interpolation": "log-space interpolation with smoothstep",
            "shared_xy_path": {
                "start": XY_START.tolist(),
                "end": XY_END.tolist(),
                "lateral_sway": LATERAL_SWAY,
                "formula": (
                    "xy(u)=start*(1-u)+end*u; "
                    "y(u)+=lateral_sway*sin(2*pi*u)"
                ),
            },
            "camera_policy": {
                "orientation": "fixed vertical top-down",
                "fixed_yaw": True,
                "intrinsics_shared_across_routes": True,
                "frame_count_shared_across_routes": True,
            },
            "safety_check": {
                "near_path_geometry_z_max": 208.7,
                "minimum_vertical_clearance": 51.3,
                "checked_xy_radius": 300.0,
            },
        },
    }


def generate_ivd_controlled_multiscale_route(
    name,
    plateau_frames=150,
    transition_frames=60,
):
    """Create balanced fixed-height samples joined by continuous descents.

    Every plateau traverses the same XY samples. Directions alternate so that
    adjacent plateaus can be connected at a shared endpoint without a camera
    jump. Transition frames hold that endpoint and change only the height.
    """

    if plateau_frames < 2:
        raise ValueError("IV-D plateaus require at least two frames.")
    if transition_frames < 1:
        raise ValueError("IV-D transitions require at least one frame.")

    frames = []
    schedule = []

    for plateau_index, height in enumerate(IVD_HEIGHTS):
        direction = "forward" if plateau_index % 2 == 0 else "reverse"
        plateau_start = len(frames)
        for local_index in range(plateau_frames):
            u = local_index / float(plateau_frames - 1)
            if direction == "reverse":
                u = 1.0 - u
            x, y = shared_xy_position(u)
            frame_index = len(frames)
            frames.append(
                {
                    "file_path": f"{name}/{frame_index:06d}",
                    "transform_matrix": topdown_c2w([x, y, height]).tolist(),
                    "route_segment": f"plateau_h{int(height)}",
                    "quality_evaluation": True,
                    "target_height": float(height),
                    "horizontal_direction": direction,
                }
            )
        schedule.append(
            {
                "type": "fixed_height_plateau",
                "frames": [plateau_start, len(frames) - 1],
                "height": float(height),
                "num_frames": int(plateau_frames),
                "horizontal_direction": direction,
                "include_in_scale_quality_metrics": True,
            }
        )

        if plateau_index == len(IVD_HEIGHTS) - 1:
            continue

        next_height = IVD_HEIGHTS[plateau_index + 1]
        endpoint_u = 1.0 if direction == "forward" else 0.0
        x, y = shared_xy_position(endpoint_u)
        transition_start = len(frames)
        for local_index in range(transition_frames):
            # Exclude both endpoints to avoid duplicate plateau frames while
            # preserving a small, smooth displacement at each boundary.
            u = (local_index + 1) / float(transition_frames + 1)
            height_t = log_height_interpolation(height, next_height, u)
            frame_index = len(frames)
            frames.append(
                {
                    "file_path": f"{name}/{frame_index:06d}",
                    "transform_matrix": topdown_c2w([x, y, height_t]).tolist(),
                    "route_segment": (
                        f"transition_h{int(height)}_to_h{int(next_height)}"
                    ),
                    "quality_evaluation": False,
                    "height_start": float(height),
                    "height_end": float(next_height),
                }
            )
        schedule.append(
            {
                "type": "height_transition",
                "frames": [transition_start, len(frames) - 1],
                "height": [float(height), float(next_height)],
                "num_frames": int(transition_frames),
                "horizontal_position": "held at the shared plateau endpoint",
                "interpolation": "log-space interpolation with smoothstep",
                "include_in_scale_quality_metrics": False,
            }
        )

    expected_frames = (
        len(IVD_HEIGHTS) * plateau_frames
        + (len(IVD_HEIGHTS) - 1) * transition_frames
    )
    if len(frames) != expected_frames:
        raise RuntimeError(
            f"Generated {len(frames)} frames, expected {expected_frames}."
        )

    return {
        **INTRINSICS,
        "frames": frames,
        "route_design": {
            "name": name,
            "evaluation_family": "ivd_controlled_multiscale_topdown",
            "description": (
                "Controlled IV-D top-down trajectory with six balanced "
                "fixed-height plateaus and five smooth altitude transitions. "
                "Each plateau uses the same XY samples, fixed camera orientation, "
                "and shared intrinsics; traversal directions alternate to avoid "
                "horizontal camera jumps. Only plateau frames are intended for "
                "scale-stratified quality metrics."
            ),
            "purpose": (
                "Quality-efficiency evaluation of dynamic LoD rendering across "
                "controlled aerial viewing scales."
            ),
            "heights": IVD_HEIGHTS,
            "plateau_frames_per_height": int(plateau_frames),
            "transition_frames_per_pair": int(transition_frames),
            "total_plateau_frames": int(len(IVD_HEIGHTS) * plateau_frames),
            "total_transition_frames": int(
                (len(IVD_HEIGHTS) - 1) * transition_frames
            ),
            "total_frames": int(expected_frames),
            "height_schedule": schedule,
            "lod_is_forced": False,
            "quality_reference_policy": (
                "Render every camera frame with the same tau settings; use the "
                "most conservative tau as the approximation-fidelity reference."
            ),
            "shared_xy_path": {
                "start": XY_START.tolist(),
                "end": XY_END.tolist(),
                "lateral_sway": LATERAL_SWAY,
                "formula": (
                    "xy(u)=start*(1-u)+end*u; "
                    "y(u)+=lateral_sway*sin(2*pi*u)"
                ),
                "sampling_policy": (
                    "identical samples on every plateau, with alternating "
                    "forward and reverse traversal"
                ),
            },
            "camera_policy": {
                "orientation": "fixed vertical top-down",
                "fixed_yaw": True,
                "intrinsics_shared_across_segments": True,
                "fov_shared_across_segments": True,
            },
            "metric_policy": {
                "scale_stratified_quality": "plateau frames only",
                "transition_continuity": "transition frames only",
            },
            "safety_check": {
                "near_path_geometry_z_max": 208.7,
                "minimum_vertical_clearance": 51.3,
                "checked_xy_radius": 300.0,
            },
        },
    }


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default="configs/camera_routes",
    )
    parser.add_argument("--num-frames", type=int, default=1200)
    parser.add_argument(
        "--routes",
        nargs="*",
        choices=[spec["route_id"] for spec in ROUTE_SPECS] + ["r7", "ivd"],
        help="Routes to generate. Omit to generate R1-R7.",
    )
    parser.add_argument("--ivd-plateau-frames", type=int, default=150)
    parser.add_argument("--ivd-transition-frames", type=int, default=60)
    args = parser.parse_args()

    requested_routes = set(
        args.routes or [spec["route_id"] for spec in ROUTE_SPECS] + ["r7"]
    )
    for spec in ROUTE_SPECS:
        if spec["route_id"] not in requested_routes:
            continue
        name = (
            f"multiscale_{spec['route_id']}_{spec['scale_name']}_"
            "fixed_height_topdown"
        )
        route = generate_fixed_height_route(
            name=name,
            height=spec["height"],
            num_frames=args.num_frames,
            route_spec=spec,
        )
        output_path = Path(args.output_dir) / f"transforms_{name}.json"
        write_json(output_path, route)
        print(
            f"{output_path} frames={len(route['frames'])} "
            f"height={spec['height']:.1f}"
        )

    if "r7" in requested_routes:
        name = "multiscale_r7_continuous_altitude_descent_topdown"
        route = generate_altitude_transition_route(name, args.num_frames)
        output_path = Path(args.output_dir) / f"transforms_{name}.json"
        write_json(output_path, route)
        print(
            f"{output_path} frames={len(route['frames'])} "
            "height=9000.0->260.0"
        )

    if "ivd" in requested_routes:
        name = "ivd_controlled_multiscale_topdown_plateaus"
        route = generate_ivd_controlled_multiscale_route(
            name=name,
            plateau_frames=args.ivd_plateau_frames,
            transition_frames=args.ivd_transition_frames,
        )
        output_path = Path(args.output_dir) / f"transforms_{name}.json"
        write_json(output_path, route)
        print(
            f"{output_path} frames={len(route['frames'])} "
            f"plateaus={len(IVD_HEIGHTS)} "
            f"plateau_frames={args.ivd_plateau_frames} "
            f"transition_frames={args.ivd_transition_frames}"
        )


if __name__ == "__main__":
    main()
