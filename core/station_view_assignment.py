import copy
import json
import os
import shutil
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


IMAGE_EXTENSIONS = ("", ".png", ".jpg", ".jpeg")

DEFAULT_VIEW_FILTER = {
    "enabled": True,
    "min_point_ratio": 0.15,
    "min_cover_rate": 0.15,
    "min_rectangle_rate": 0.15,
    "min_depth": 0.0,
    "metrics_cache": True,
    "metrics_cache_name": "view_metrics.json",
    "recompute_metrics": False,
}

def normalize_view_filter_config(config):
    source_config = config or {}
    normalized = dict(DEFAULT_VIEW_FILTER)
    normalized.update(source_config)
    return normalized


def rotmat_to_qvec(rotation):
    """Convert a rotation matrix to COLMAP qvec order: qw, qx, qy, qz."""
    rxx, ryx, rzx, rxy, ryy, rzy, rxz, ryz, rzz = rotation.flat
    k_matrix = np.array(
        [
            [rxx - ryy - rzz, 0, 0, 0],
            [ryx + rxy, ryy - rxx - rzz, 0, 0],
            [rzx + rxz, rzy + ryz, rzz - rxx - ryy, 0],
            [ryz - rzy, rzx - rxz, rxy - ryx, rxx + ryy + rzz],
        ]
    ) / 3.0
    eigvals, eigvecs = np.linalg.eigh(k_matrix)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


def qvec_to_rotmat(qvec):
    qw, qx, qy, qz = qvec
    return np.array(
        [
            [
                1 - 2 * qy * qy - 2 * qz * qz,
                2 * qx * qy - 2 * qw * qz,
                2 * qz * qx + 2 * qw * qy,
            ],
            [
                2 * qx * qy + 2 * qw * qz,
                1 - 2 * qx * qx - 2 * qz * qz,
                2 * qy * qz - 2 * qw * qx,
            ],
            [
                2 * qz * qx - 2 * qw * qy,
                2 * qy * qz + 2 * qw * qx,
                1 - 2 * qx * qx - 2 * qy * qy,
            ],
        ],
        dtype=np.float64,
    )


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_block_transforms(path, meta, frames):
    output = copy.deepcopy(meta)
    output["frames"] = frames
    output.setdefault("partition_metadata", {})
    output["partition_metadata"]["view_filter_frame_count"] = len(frames)
    write_json(path, output)


def infer_intrinsics(meta):
    width = int(meta["w"])
    height = int(meta["h"])
    if "fl_x" in meta and "fl_y" in meta:
        fx = float(meta["fl_x"])
        fy = float(meta["fl_y"])
    elif "camera_angle_x" in meta:
        fx = 0.5 * width / np.tan(0.5 * float(meta["camera_angle_x"]))
        fy = fx
    else:
        raise ValueError("transforms JSON needs fl_x/fl_y or camera_angle_x")
    cx = float(meta.get("cx", width * 0.5))
    cy = float(meta.get("cy", height * 0.5))
    return width, height, fx, fy, cx, cy


def resolve_image_path(file_path):
    path = Path(file_path)
    for suffix in IMAGE_EXTENSIONS:
        candidate = path if suffix == "" else Path(str(path) + suffix)
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"image file not found for frame path: {file_path}")


def make_unique_image_name(frame, used_names):
    source = frame.get("source_block") or Path(frame["file_path"]).parent.name
    stem = Path(frame["file_path"]).name
    suffix = resolve_image_path(frame["file_path"]).suffix or ".png"
    base_name = f"{source}_{stem}{suffix}"

    name = base_name
    duplicate_idx = 1
    while name in used_names:
        name = f"{Path(base_name).stem}_{duplicate_idx}{suffix}"
        duplicate_idx += 1
    used_names.add(name)
    return name


def _try_hardlink_or_raise(src_path, dst_path):
    try:
        os.link(src_path, dst_path)
    except OSError as exc:
        raise OSError(
            f"failed to create hardlink from {src_path} to {dst_path}. "
            "Use image_mode: copy if duplicated image files are acceptable."
        ) from exc


def link_or_copy_image(src_path, dst_path, image_mode):
    if dst_path.exists():
        return
    if image_mode == "none":
        return
    if image_mode == "copy":
        shutil.copy2(src_path, dst_path)
        return
    if image_mode == "hardlink":
        _try_hardlink_or_raise(src_path, dst_path)
        return
    if image_mode == "symlink":
        try:
            os.symlink(src_path, dst_path)
        except OSError as exc:
            try:
                _try_hardlink_or_raise(src_path, dst_path)
            except OSError as hardlink_exc:
                raise OSError(
                    f"failed to create symlink or hardlink from {src_path} to {dst_path}. "
                    "Use image_mode: copy if duplicated image files are acceptable."
                ) from hardlink_exc
        return
    if image_mode == "copy_on_fail":
        try:
            os.symlink(src_path, dst_path)
        except OSError:
            shutil.copy2(src_path, dst_path)
        return
    raise ValueError(f"unknown image_mode: {image_mode}")


def write_cameras_txt(path, width, height, fx, fy, cx, cy):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write("# Number of cameras: 1\n")
        f.write(f"1 PINHOLE {width} {height} {fx} {fy} {cx} {cy}\n")


def frame_to_colmap_pose(frame):
    c2w = np.asarray(frame["transform_matrix"], dtype=np.float64).copy()
    rotation_scaled = c2w[:3, :3]
    column_norms = np.linalg.norm(rotation_scaled, axis=0)
    scale = float(np.mean(column_norms))
    if scale <= 0:
        raise ValueError("invalid transform scale")
    if not np.allclose(column_norms, scale, rtol=1e-4, atol=1e-8):
        raise ValueError(f"non-uniform transform scale: {column_norms.tolist()}")
    c2w[:3, :3] = rotation_scaled / scale

    axis_fix = np.diag([1, -1, -1, 1])
    c2w = c2w @ axis_fix
    w2c = np.linalg.inv(c2w)
    qvec = rotmat_to_qvec(w2c[:3, :3])
    tvec = w2c[:3, 3]
    return qvec, tvec


def write_images_txt(path, frames, image_names):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(frames)}, mean observations per image: 0\n")
        for image_id, (frame, image_name) in enumerate(zip(frames, image_names), start=1):
            qvec, tvec = frame_to_colmap_pose(frame)
            line = [
                image_id,
                *qvec.tolist(),
                *tvec.tolist(),
                1,
                image_name,
            ]
            f.write(" ".join(map(str, line)) + "\n")
            f.write("\n")


def read_ply_points(path):
    plydata = PlyData.read(path)
    vertex = plydata["vertex"]
    return np.vstack([vertex["x"], vertex["y"], vertex["z"]]).T.astype(np.float64)


def polygon_area(points):
    if len(points) < 3:
        return 0.0
    x = points[:, 0]
    y = points[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) * 0.5)


def convex_hull_area(points):
    if len(points) < 3:
        return 0.0
    unique_points = sorted({(float(x), float(y)) for x, y in points})
    if len(unique_points) < 3:
        return 0.0

    def cross(origin, left, right):
        return (left[0] - origin[0]) * (right[1] - origin[1]) - (
            left[1] - origin[1]
        ) * (right[0] - origin[0])

    lower = []
    for point in unique_points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)

    upper = []
    for point in reversed(unique_points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)

    hull = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    return polygon_area(hull)


def project_points_to_image(frame, points, width, height, fx, fy, cx, cy, min_depth=0.0):
    qvec, tvec = frame_to_colmap_pose(frame)
    rotation = qvec_to_rotmat(qvec)
    points_camera = (rotation @ points.T).T + tvec
    depths = points_camera[:, 2]
    valid_depth = depths > min_depth
    if not np.any(valid_depth):
        return np.empty((0, 2), dtype=np.float64), points_camera, np.zeros(
            len(points), dtype=bool
        )

    projected = np.empty((int(valid_depth.sum()), 2), dtype=np.float64)
    valid_points = points_camera[valid_depth]
    projected[:, 0] = fx * valid_points[:, 0] / valid_points[:, 2] + cx
    projected[:, 1] = fy * valid_points[:, 1] / valid_points[:, 2] + cy
    in_image_local = (
        (projected[:, 0] >= 0)
        & (projected[:, 0] < width)
        & (projected[:, 1] >= 0)
        & (projected[:, 1] < height)
    )
    in_image = np.zeros(len(points), dtype=bool)
    in_image[np.where(valid_depth)[0][in_image_local]] = True
    return projected[in_image_local], points_camera, in_image


def view_metrics(frame, points, width, height, fx, fy, cx, cy, min_depth):
    points_in_image, points_camera, in_image = project_points_to_image(
        frame,
        points,
        width,
        height,
        fx,
        fy,
        cx,
        cy,
        min_depth=min_depth,
    )
    total_points = len(points)
    image_area = width * height
    in_image_count = int(points_in_image.shape[0])
    point_ratio = in_image_count / max(total_points, 1)

    if in_image_count >= 3:
        cover_rate = convex_hull_area(points_in_image) / image_area
        span = points_in_image.max(axis=0) - points_in_image.min(axis=0)
        rectangle_rate = float((span[0] * span[1]) / image_area)
    else:
        cover_rate = 0.0
        rectangle_rate = 0.0

    depths = points_camera[:, 2]
    return {
        "point_count": total_points,
        "in_image_count": in_image_count,
        "point_ratio": point_ratio,
        "cover_rate": cover_rate,
        "rectangle_rate": rectangle_rate,
        "front_count": int((depths > min_depth).sum()),
        "behind_or_near_count": int((depths <= min_depth).sum()),
        "depth_min": float(depths.min()) if len(depths) else None,
        "depth_max": float(depths.max()) if len(depths) else None,
    }


def metric_cache_metadata(frames, points, width, height, fx, fy, cx, cy, min_depth):
    return {
        "version": 1,
        "frame_count": len(frames),
        "point_count": len(points),
        "width": int(width),
        "height": int(height),
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "min_depth": float(min_depth),
    }


def metric_cache_is_compatible(cache, expected_metadata):
    metadata = cache.get("metadata", {})
    return all(metadata.get(key) == value for key, value in expected_metadata.items())


def compute_view_metrics(frames, points, width, height, fx, fy, cx, cy, min_depth):
    metrics = []
    for index, frame in enumerate(frames):
        metric = view_metrics(frame, points, width, height, fx, fy, cx, cy, min_depth)
        metrics.append(
            {
                "frame_index": frame.get("frame_index", index),
                "source_block": frame.get("source_block"),
                "source_frame_index": frame.get("source_frame_index"),
                "file_path": frame.get("file_path"),
                **metric,
            }
        )
    return metrics


def load_or_compute_view_metrics(
    cache_path,
    frames,
    points,
    width,
    height,
    fx,
    fy,
    cx,
    cy,
    config,
):
    min_depth = float(config.get("min_depth", 0.0))
    expected_metadata = metric_cache_metadata(
        frames, points, width, height, fx, fy, cx, cy, min_depth
    )
    use_cache = bool(config.get("metrics_cache", True))
    recompute = bool(config.get("recompute_metrics", False))

    if use_cache and cache_path.exists() and not recompute:
        cache = read_json(cache_path)
        if metric_cache_is_compatible(cache, expected_metadata):
            return cache["metrics"], "cache"

    metrics = compute_view_metrics(frames, points, width, height, fx, fy, cx, cy, min_depth)
    if use_cache:
        write_json(cache_path, {"metadata": expected_metadata, "metrics": metrics})
    return metrics, "computed"


def select_frames_by_metrics(frames, metrics, config):
    if len(frames) != len(metrics):
        raise ValueError(
            f"frame count and metrics count differ: {len(frames)} vs {len(metrics)}"
        )

    if not config.get("enabled", True):
        metrics_log = []
        for metric in metrics:
            metrics_log.append(
                {
                    **metric,
                    "selected": True,
                    "reason": "view_filter_disabled",
                    "failed_metrics": [],
                }
            )
        return list(frames), metrics_log

    min_point_ratio = float(config["min_point_ratio"])
    min_cover_rate = float(config["min_cover_rate"])
    min_rectangle_rate = float(config["min_rectangle_rate"])

    selected_frames = []
    metrics_log = []
    for frame, metric in zip(frames, metrics):
        failed_metrics = []
        if metric["point_ratio"] < min_point_ratio:
            failed_metrics.append("point_ratio")
        if metric["cover_rate"] < min_cover_rate:
            failed_metrics.append("cover_rate")
        if metric["rectangle_rate"] <= min_rectangle_rate:
            failed_metrics.append("rectangle_rate")
        selected = not failed_metrics
        if selected:
            selected_frames.append(frame)
        metrics_log.append(
            {
                **metric,
                "selected": selected,
                "reason": "selected" if selected else "below_visibility_threshold",
                "failed_metrics": failed_metrics,
            }
        )

    if not selected_frames:
        raise ValueError(
            "view filter selected 0 frames; lower min_point_ratio/min_cover_rate/"
            "min_rectangle_rate "
            "or disable the view filter"
        )
    return selected_frames, metrics_log


def _ply_colors(vertex):
    if "red" in vertex and "green" in vertex and "blue" in vertex:
        return vertex["red"], vertex["green"], vertex["blue"]
    if "r" in vertex and "g" in vertex and "b" in vertex:
        return vertex["r"], vertex["g"], vertex["b"]
    count = len(vertex["x"])
    return (
        np.full(count, 128, dtype=np.uint8),
        np.full(count, 128, dtype=np.uint8),
        np.full(count, 128, dtype=np.uint8),
    )


def write_ply_with_normals(src_ply_path, dst_ply_path):
    plydata = PlyData.read(src_ply_path)
    vertex = plydata["vertex"]
    red, green, blue = _ply_colors(vertex)
    count = len(vertex["x"])
    data = np.empty(
        count,
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("nx", "f4"),
            ("ny", "f4"),
            ("nz", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    data["x"] = vertex["x"]
    data["y"] = vertex["y"]
    data["z"] = vertex["z"]
    if all(name in vertex.data.dtype.names for name in ("nx", "ny", "nz")):
        data["nx"] = vertex["nx"]
        data["ny"] = vertex["ny"]
        data["nz"] = vertex["nz"]
    else:
        data["nx"] = 0
        data["ny"] = 0
        data["nz"] = 0
    data["red"] = red
    data["green"] = green
    data["blue"] = blue
    PlyData([PlyElement.describe(data, "vertex")]).write(dst_ply_path)


def write_points3d_txt_from_ply(ply_path, txt_path):
    plydata = PlyData.read(ply_path)
    vertex = plydata["vertex"]
    red, green, blue = _ply_colors(vertex)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {len(vertex['x'])}, mean track length: 0\n")
        for idx, (x, y, z, r, g, b) in enumerate(
            zip(vertex["x"], vertex["y"], vertex["z"], red, green, blue), start=1
        ):
            f.write(f"{idx} {x} {y} {z} {int(r)} {int(g)} {int(b)} 0.0\n")


def prepare_block_images(frames, images_dir, image_mode):
    images_dir.mkdir(parents=True, exist_ok=True)
    image_names = []
    used_names = set()
    for frame in frames:
        image_path = resolve_image_path(frame["file_path"])
        image_name = make_unique_image_name(frame, used_names)
        link_or_copy_image(image_path, images_dir / image_name, image_mode)
        image_names.append(image_name)
    return image_names


def convert_block(
    block_dir,
    output_dir,
    image_mode="symlink",
    view_filter=None,
):
    transforms_path = block_dir / "transforms_train.json"
    points_path = block_dir / "points3d.ply"
    block_info_path = block_dir / "block_info.json"
    if not transforms_path.exists() or not points_path.exists():
        raise FileNotFoundError(f"missing transforms_train.json or points3d.ply in {block_dir}")

    meta = read_json(transforms_path)
    frames = meta["frames"]
    width, height, fx, fy, cx, cy = infer_intrinsics(meta)
    block_info = read_json(block_info_path) if block_info_path.exists() else {}
    block_info_for_log = copy.deepcopy(block_info)

    filter_config = normalize_view_filter_config(view_filter)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_cache_path = output_dir / filter_config.get(
        "metrics_cache_name", "view_metrics.json"
    )
    points = read_ply_points(points_path)
    view_metrics, metrics_source = load_or_compute_view_metrics(
        metrics_cache_path,
        frames,
        points,
        width,
        height,
        fx,
        fy,
        cx,
        cy,
        filter_config,
    )
    selected_frames, view_metrics_log = select_frames_by_metrics(
        frames,
        view_metrics,
        filter_config,
    )

    sparse_dir = output_dir / "sparse" / "0"
    images_dir = output_dir / "images"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    image_names = prepare_block_images(selected_frames, images_dir, image_mode)
    write_cameras_txt(sparse_dir / "cameras.txt", width, height, fx, fy, cx, cy)
    write_images_txt(sparse_dir / "images.txt", selected_frames, image_names)
    write_ply_with_normals(points_path, sparse_dir / "points3D.ply")
    write_points3d_txt_from_ply(points_path, sparse_dir / "points3D.txt")

    write_block_transforms(output_dir / "transforms_train.json", meta, selected_frames)
    test_path = block_dir / "transforms_test.json"
    if test_path.exists():
        shutil.copy2(test_path, output_dir / "transforms_test.json")

    block_info = copy.deepcopy(block_info)
    block_info["view_assignment"] = {
        "source_block_dir": str(block_dir),
        "image_mode": image_mode,
        "num_views_before_filter": len(frames),
        "num_views": len(selected_frames),
        "num_views_filtered": len(frames) - len(selected_frames),
        "sparse_dir": str(sparse_dir),
        "view_filter": filter_config,
        "view_metrics_path": str(metrics_cache_path),
        "view_metrics_source": metrics_source,
    }
    write_json(output_dir / "block_info.json", block_info)

    view_filter_log = {
        "block_name": block_dir.name,
        "source_block_dir": str(block_dir),
        "output_dir": str(output_dir),
        "station_count": meta.get("partition_metadata", {}).get("station_count"),
        "frame_count_before_filter": len(frames),
        "frame_count_after_filter": len(selected_frames),
        "frame_count_filtered": len(frames) - len(selected_frames),
        "core_station_count": block_info_for_log.get("core_station_count"),
        "expanded_station_count": block_info_for_log.get("expanded_station_count"),
        "heights": block_info_for_log.get("heights", []),
        "strips_by_height": block_info_for_log.get("strips_by_height", {}),
        "filter": filter_config,
        "metrics_cache_path": str(metrics_cache_path),
        "metrics_source": metrics_source,
        "metrics": view_metrics_log,
    }
    write_json(output_dir / "view_filter_log.json", view_filter_log)

    return {
        "block_name": block_dir.name,
        "output_dir": str(output_dir),
        "station_count": meta.get("partition_metadata", {}).get("station_count"),
        "core_station_count": block_info_for_log.get("core_station_count"),
        "expanded_station_count": block_info_for_log.get("expanded_station_count"),
        "num_views_before_filter": len(frames),
        "num_views": len(selected_frames),
        "num_views_filtered": len(frames) - len(selected_frames),
        "image_mode": image_mode,
        "view_metrics_path": str(metrics_cache_path),
        "view_metrics_source": metrics_source,
        "view_filter_log": str(output_dir / "view_filter_log.json"),
    }


def summarize_view_counts(blocks):
    if not blocks:
        return {}

    block_items = list(blocks.items())
    max_item = max(block_items, key=lambda item: item[1]["num_views"])
    min_item = min(block_items, key=lambda item: item[1]["num_views"])
    max_station_item = max(
        block_items,
        key=lambda item: item[1].get("station_count") or 0,
    )
    min_station_item = min(
        block_items,
        key=lambda item: item[1].get("station_count") or 0,
    )
    total_before = sum(info["num_views_before_filter"] for _, info in block_items)
    total_after = sum(info["num_views"] for _, info in block_items)
    total_filtered = sum(info["num_views_filtered"] for _, info in block_items)

    def block_summary(item):
        name, info = item
        return {
            "block_name": name,
            "num_views": info["num_views"],
            "num_views_before_filter": info["num_views_before_filter"],
            "num_views_filtered": info["num_views_filtered"],
        }

    def station_summary(item):
        name, info = item
        return {
            "block_name": name,
            "station_count": info.get("station_count"),
            "core_station_count": info.get("core_station_count"),
            "expanded_station_count": info.get("expanded_station_count"),
            "num_views": info["num_views"],
        }

    return {
        "total_views_before_filter": total_before,
        "total_views_after_filter": total_after,
        "total_views_filtered": total_filtered,
        "max_images_block": block_summary(max_item),
        "min_images_block": block_summary(min_item),
        "max_stations_block": station_summary(max_station_item),
        "min_stations_block": station_summary(min_station_item),
    }


def run_station_view_assignment(config):
    partition_root = Path(config["partition_root"])
    output_root = Path(config["output_root"])
    image_mode = config.get("image_mode", "symlink")
    block_glob = config.get("block_glob", "block_*")
    view_filter = config.get("view_filter", DEFAULT_VIEW_FILTER)

    output_root.mkdir(parents=True, exist_ok=True)
    block_dirs = sorted(
        path
        for path in partition_root.glob(block_glob)
        if path.is_dir() and (path / "transforms_train.json").exists()
    )
    if not block_dirs:
        raise FileNotFoundError(f"no block directories found in {partition_root}")

    summary = {
        "partition_root": str(partition_root),
        "output_root": str(output_root),
        "image_mode": image_mode,
        "block_count": 0,
        "total_views": 0,
        "blocks": {},
    }
    for block_dir in block_dirs:
        block_output_dir = output_root / block_dir.name
        info = convert_block(
            block_dir,
            block_output_dir,
            image_mode=image_mode,
            view_filter=view_filter,
        )
        summary["blocks"][block_dir.name] = info
        summary["block_count"] += 1
        summary["total_views"] += info["num_views"]
        print(
            f"{block_dir.name}: selected {info['num_views']}/{info['num_views_before_filter']} "
            f"views, filtered {info['num_views_filtered']}, wrote to {block_output_dir}"
        )

    summary["view_count_stats"] = summarize_view_counts(summary["blocks"])

    summary_path = output_root / "view_assignment_station_summary.json"
    write_json(summary_path, summary)
    print(f"Saved station view assignment summary to {summary_path}")
    return summary


