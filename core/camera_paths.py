import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


CAMERA_KEYS = ("camera_angle_x", "fl_x", "fl_y", "cx", "cy", "w", "h")


@dataclass
class CameraRoute:
    name: str
    camera_info: dict
    frames: list
    source_path: str | None = None


def read_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def route_name_from_path(path):
    return Path(path).stem.replace("transforms_", "") or Path(path).stem


def validate_camera_info(camera_info, source="<camera>"):
    missing = [key for key in ("w", "h", "frames") if key not in camera_info]
    if missing:
        raise ValueError(f"{source} missing required keys: {missing}")
    if "fl_x" not in camera_info and "camera_angle_x" not in camera_info:
        raise ValueError(f"{source} must contain fl_x/fl_y or camera_angle_x.")
    for index, frame in enumerate(camera_info["frames"]):
        if "transform_matrix" not in frame:
            raise ValueError(f"{source} frame {index} missing transform_matrix.")
        matrix = np.asarray(frame["transform_matrix"], dtype=np.float32)
        if matrix.shape != (4, 4):
            raise ValueError(f"{source} frame {index} transform_matrix must be 4x4.")


def camera_header(camera_info):
    return {key: camera_info[key] for key in CAMERA_KEYS if key in camera_info}


def load_transforms_json(path, name=None):
    path = Path(path)
    camera_info = read_json(path)
    validate_camera_info(camera_info, str(path))
    return CameraRoute(
        name=name or route_name_from_path(path),
        camera_info=camera_info,
        frames=list(camera_info["frames"]),
        source_path=str(path),
    )


def load_transforms_dir(path):
    routes = []
    for json_path in sorted(Path(path).glob("*.json")):
        routes.append(load_transforms_json(json_path))
    if not routes:
        raise ValueError(f"No camera JSON files found in {path}")
    return routes


def load_transforms_paths(paths, names=None):
    if isinstance(paths, (str, Path)):
        return [load_transforms_json(paths, name=names)]
    if not isinstance(paths, (list, tuple)):
        raise TypeError(
            "camera.path must be a string path or a list of string paths "
            "when camera.source_type is transforms_json."
        )
    if not paths:
        raise ValueError("camera.path list must contain at least one transforms JSON path.")
    if names is not None and not isinstance(names, (str, list, tuple)):
        raise TypeError("camera.name must be a string or a list of strings.")
    if isinstance(names, str):
        raise TypeError("camera.name must be a list when camera.path contains multiple paths.")
    if isinstance(names, (list, tuple)) and len(names) != len(paths):
        raise ValueError("camera.name list length must match camera.path list length.")

    routes = []
    for index, path in enumerate(paths):
        name = names[index] if isinstance(names, (list, tuple)) else None
        routes.append(load_transforms_json(path, name=name))
    return routes


def load_camera_routes(config):
    source_type = config.get("source_type", "transforms_json")
    if source_type == "transforms_json":
        return load_transforms_paths(config["path"], names=config.get("name"))
    if source_type == "transforms_json_dir":
        return load_transforms_dir(config["path"])
    if source_type == "orbit":
        route = generate_orbit_route(config)
    elif source_type in ("line", "topdown_line"):
        route = generate_line_route(config)
    else:
        raise ValueError(f"Unsupported camera.source_type: {source_type}")

    output_path = config.get("output_path")
    if output_path:
        write_json(output_path, route_to_json(route),)
        route.source_path = str(output_path)
    return [route]


def route_to_json(route):
    return {**camera_header(route.camera_info), "frames": route.frames}


def intrinsics_from_config(config):
    intrinsics = dict(config.get("intrinsics", {}))
    intrinsics.setdefault("camera_angle_x", 0.7853981852531433)
    intrinsics.setdefault("w", 1920)
    intrinsics.setdefault("h", 1080)
    width = float(intrinsics["w"])
    height = float(intrinsics["h"])
    if "fl_x" not in intrinsics:
        intrinsics["fl_x"] = 0.5 * width / math.tan(0.5 * float(intrinsics["camera_angle_x"]))
    if "fl_y" not in intrinsics:
        intrinsics["fl_y"] = intrinsics["fl_x"]
    intrinsics.setdefault("cx", width * 0.5)
    intrinsics.setdefault("cy", height * 0.5)
    return intrinsics


def c2w_from_yaw_position(position, yaw_rad, pitch_rad=math.pi):
    yaw = np.array(
        [
            [math.cos(yaw_rad), -math.sin(yaw_rad), 0.0],
            [math.sin(yaw_rad), math.cos(yaw_rad), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    pitch = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(pitch_rad), -math.sin(pitch_rad)],
            [0.0, math.sin(pitch_rad), math.cos(pitch_rad)],
        ],
        dtype=np.float32,
    )
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = pitch @ yaw
    c2w[:3, 3] = np.asarray(position, dtype=np.float32)
    c2w[:3, 1:3] *= -1
    return c2w


def generate_orbit_route(config):
    name = config.get("name", "orbit")
    center = np.asarray(config.get("center", [0.0, 0.0, 0.0]), dtype=np.float32)
    radius = float(config.get("radius", 0.0))
    height_offset = float(config.get("height_offset", 0.0))
    num_frames = int(config.get("num_frames", 360))
    yaw_start = math.radians(float(config.get("yaw_start_deg", 0.0)))
    yaw_end = math.radians(float(config.get("yaw_end_deg", 360.0)))
    yaws = np.linspace(yaw_start, yaw_end, num_frames)
    camera_info = {**intrinsics_from_config(config), "frames": []}
    frames = []
    for index, yaw in enumerate(yaws):
        position = center + np.array([radius * math.cos(yaw), radius * math.sin(yaw), height_offset])
        frames.append(
            {
                "file_path": f"{name}/{index:06d}",
                "transform_matrix": c2w_from_yaw_position(position, yaw).tolist(),
            }
        )
    camera_info["frames"] = frames
    return CameraRoute(name=name, camera_info=camera_info, frames=frames)


def fixed_rotation_matrix(config):
    if "rotation_matrix" in config:
        matrix = np.asarray(config["rotation_matrix"], dtype=np.float32)
        if matrix.shape != (3, 3):
            raise ValueError("camera.rotation_matrix must be 3x3.")
        return matrix
    yaw_rad = math.radians(float(config.get("yaw_deg", 0.0)))
    pitch_rad = math.radians(float(config.get("pitch_deg", 180.0)))
    return c2w_from_yaw_position([0.0, 0.0, 0.0], yaw_rad, pitch_rad)[:3, :3]


def generate_line_route(config):
    name = config.get("name", "line")
    start = np.asarray(config["start"], dtype=np.float32)
    end = np.asarray(config["end"], dtype=np.float32)
    num_frames = int(config.get("num_frames", 300))
    rotation = fixed_rotation_matrix(config)
    camera_info = {**intrinsics_from_config(config), "frames": []}
    frames = []
    for index, position in enumerate(np.linspace(start, end, num_frames)):
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = rotation
        c2w[:3, 3] = position
        frames.append(
            {
                "file_path": f"{name}/{index:06d}",
                "transform_matrix": c2w.tolist(),
            }
        )
    camera_info["frames"] = frames
    return CameraRoute(name=name, camera_info=camera_info, frames=frames)
