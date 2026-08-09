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


SCENE_CENTER = np.array([-120.0, 1613.0, 0.0], dtype=np.float64)
CITY_X_MIN = -2300.0
CITY_X_MAX = 1885.7
CITY_Y_MIN = -1000.0
CITY_Y_MAX = 3980.0


def smoothstep(t):
    return t * t * (3.0 - 2.0 * t)


def normalize(v):
    n = np.linalg.norm(v)
    if n < 1e-8:
        return v
    return v / n


def look_at_c2w(position, target, roll_rad=0.0):
    position = np.asarray(position, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    back = normalize(position - target)
    right = normalize(np.cross(world_up, back))
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    up = normalize(np.cross(back, right))

    if abs(roll_rad) > 1e-8:
        c = math.cos(roll_rad)
        s = math.sin(roll_rad)
        right, up = c * right + s * up, -s * right + c * up

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = back
    c2w[:3, 3] = position
    return c2w


def make_frame(name, index, position, target, segment=None):
    frame = {
        "file_path": f"{name}/{index:06d}",
        "transform_matrix": look_at_c2w(position, target).tolist(),
    }
    if segment:
        frame["route_segment"] = segment
    return frame


def write_route(output_dir, name, frames, description):
    data = {
        **INTRINSICS,
        "frames": frames,
        "route_design": {
            "name": name,
            "description": description,
            "scene_bbox_xyz": {
                "min": [CITY_X_MIN, CITY_Y_MIN, 250.0],
                "max": [CITY_X_MAX, CITY_Y_MAX, 550.0],
            },
            "notes": (
                "Generated for Table 2 route-wise runtime evaluation. "
                "Camera matrices follow the same 960x540 intrinsics as the current MatrixCity Big render runs."
            ),
        },
    }
    path = output_dir / f"transforms_{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


def route_r1_high_overview(num_frames=1200):
    name = "table2_r1_high_altitude_overview"
    frames = []
    center = np.array([-120.0, 1600.0, 250.0], dtype=np.float64)
    radius_x = 3100.0
    radius_y = 3600.0
    z = 3600.0
    for i in range(num_frames):
        theta = 2.0 * math.pi * i / num_frames
        pos = np.array(
            [
                center[0] + radius_x * math.cos(theta),
                center[1] + radius_y * math.sin(theta),
                z + 250.0 * math.sin(theta + 0.7),
            ],
            dtype=np.float64,
        )
        target = center + np.array([250.0 * math.cos(theta + math.pi), 180.0 * math.sin(theta), 0.0])
        frames.append(make_frame(name, i, pos, target, "high_overview_orbit"))
    return name, frames, "High-altitude global overview route with a large orbit around the full city extent."


def route_r2_mid_cruise(num_frames=1200):
    name = "table2_r2_mid_altitude_cruise"
    frames = []
    # The far north-east corner of the bounding box is sparsely covered in the
    # current c14/r15 reconstruction. Keep the cruise inside the dense aerial
    # capture corridor so late frames remain useful for runtime evaluation.
    x0, x1 = -1600.0, 900.0
    y0, y1 = -350.0, 2850.0
    for i in range(num_frames):
        u = i / (num_frames - 1)
        x = x0 * (1.0 - u) + x1 * u
        y = y0 * (1.0 - u) + y1 * u
        lateral_sway = 120.0 * math.sin(2.0 * math.pi * u)
        pos = np.array([x + lateral_sway, y, 900.0 + 70.0 * math.sin(2.0 * math.pi * u)], dtype=np.float64)
        look_ahead = np.array([220.0, 300.0, -650.0], dtype=np.float64)
        target = pos + look_ahead
        frames.append(make_frame(name, i, pos, target, "mid_altitude_diagonal_cruise"))
    return name, frames, "Mid-altitude smooth cruise along the dense diagonal aerial capture corridor."


def route_r3_close_inspection(num_frames=1200):
    name = "table2_r3_close_range_inspection"
    frames = []
    center = np.array([520.0, 1760.0, 280.0], dtype=np.float64)
    radius_x = 520.0
    radius_y = 360.0
    for i in range(num_frames):
        u = i / (num_frames - 1)
        theta = math.radians(-35.0) + math.radians(250.0) * u
        pos = np.array(
            [
                center[0] + radius_x * math.cos(theta),
                center[1] + radius_y * math.sin(theta),
                520.0 + 45.0 * math.sin(4.0 * math.pi * u),
            ],
            dtype=np.float64,
        )
        target = center + np.array([90.0 * math.sin(2.0 * math.pi * u), 60.0 * math.cos(2.0 * math.pi * u), 0.0])
        frames.append(make_frame(name, i, pos, target, "close_range_arc_inspection"))
    return name, frames, "Low-altitude close inspection route around a dense urban region."


def route_r4_altitude_transition(num_frames=1200):
    name = "table2_r4_altitude_transition"
    frames = []
    start = np.array([3300.0, -350.0, 3100.0], dtype=np.float64)
    mid = np.array([1050.0, 1050.0, 900.0], dtype=np.float64)
    end = np.array([420.0, 1760.0, 520.0], dtype=np.float64)
    target_start = np.array([-120.0, 1600.0, 260.0], dtype=np.float64)
    target_end = np.array([520.0, 1760.0, 280.0], dtype=np.float64)
    for i in range(num_frames):
        u = i / (num_frames - 1)
        s = smoothstep(u)
        if s < 0.55:
            v = s / 0.55
            pos = start * (1.0 - v) + mid * v
            segment = "overview_to_mid_descent"
        else:
            v = (s - 0.55) / 0.45
            pos = mid * (1.0 - v) + end * v
            segment = "mid_to_close_descent"
        target = target_start * (1.0 - s) + target_end * s
        frames.append(make_frame(name, i, pos, target, segment))
    return name, frames, "Continuous high-to-low altitude transition for testing dynamic LoD switching."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default="configs/camera_routes",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    routes = [
        route_r1_high_overview(),
        route_r2_mid_cruise(),
        route_r3_close_inspection(),
        route_r4_altitude_transition(),
    ]
    for name, frames, description in routes:
        path = write_route(output_dir, name, frames, description)
        print(f"{path} frames={len(frames)}")


if __name__ == "__main__":
    main()
