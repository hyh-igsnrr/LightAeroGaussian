import copy
import json
import os
import shutil
from collections import Counter, defaultdict

import numpy as np

from .split_by_position import calculate_block_ranges, split_ply_point_cloud_by_range


AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def _position_from_frame(frame):
    matrix = np.asarray(frame["transform_matrix"], dtype=float)
    return float(matrix[0, 3]), float(matrix[1, 3]), float(matrix[2, 3])


def _station_key(position, precision=6):
    return tuple(round(v, precision) for v in position)


def _copy_frame_for_output(frame, strip_image_extension=True):
    output_frame = copy.deepcopy(frame)
    if strip_image_extension and "file_path" in output_frame:
        output_frame["file_path"] = os.path.splitext(output_frame["file_path"])[0]
    return output_frame


def load_frames_and_stations(json_file_path, station_precision=6):
    """Load image frames and merge frames with the same camera center into stations."""
    with open(json_file_path, "r", encoding="utf-8") as f:
        scene_json = json.load(f)

    frames = scene_json.get("frames", [])
    stations_by_key = {}
    ordered_stations = []

    for frame_idx, frame in enumerate(frames):
        position = _position_from_frame(frame)
        key = _station_key(position, station_precision)
        if key not in stations_by_key:
            station = {
                "station_id": len(ordered_stations),
                "key": key,
                "position": position,
                "x": position[0],
                "y": position[1],
                "z": position[2],
                "frame_indices": [],
                "source_blocks": set(),
            }
            stations_by_key[key] = station
            ordered_stations.append(station)

        station = stations_by_key[key]
        station["frame_indices"].append(frame_idx)
        station["source_blocks"].add(frame.get("source_block", ""))

    for station in ordered_stations:
        station["image_count"] = len(station["frame_indices"])
        station["source_blocks"] = sorted(station["source_blocks"])

    base_json = {key: value for key, value in scene_json.items() if key != "frames"}
    return base_json, frames, ordered_stations


def group_stations_by_height(stations, height_axis="z", tolerance=0.1):
    """Group stations by height layer; the layer key is used only for strip analysis."""
    axis_idx = AXIS_INDEX[height_axis]
    height_groups = {}

    for station in sorted(stations, key=lambda s: s["position"][axis_idx]):
        height_value = station["position"][axis_idx]
        matched_height = None
        for existing_height in height_groups:
            if abs(existing_height - height_value) <= tolerance:
                matched_height = existing_height
                break
        if matched_height is None:
            matched_height = height_value
            height_groups[matched_height] = []
        height_groups[matched_height].append(station)

    return height_groups


def summarize_frame_movement(frames, frame_indices):
    """Estimate the dominant flight direction from source-frame order."""
    by_block = defaultdict(list)
    for frame_idx in frame_indices:
        frame = frames[frame_idx]
        source_block = frame.get("source_block", "")
        source_frame_index = frame.get("source_frame_index", frame.get("frame_index", frame_idx))
        by_block[source_block].append((source_frame_index, frame))

    move_axes = Counter()
    move_signs = Counter()
    for block_frames in by_block.values():
        block_frames.sort(key=lambda item: item[0])
        for (_, prev_frame), (_, curr_frame) in zip(block_frames, block_frames[1:]):
            px, py, _ = _position_from_frame(prev_frame)
            cx, cy, _ = _position_from_frame(curr_frame)
            dx = cx - px
            dy = cy - py
            if abs(dx) > abs(dy):
                move_axes["x"] += 1
                move_signs["x+" if dx > 0 else "x-"] += 1
            elif abs(dy) > 0:
                move_axes["y"] += 1
                move_signs["y+" if dy > 0 else "y-"] += 1

    dominant_axis = move_axes.most_common(1)[0][0] if move_axes else None
    return dominant_axis, dict(move_axes), dict(move_signs)


def infer_axis_pair(stations, frames):
    """Infer [strip-separation axis, within-strip axis] from movement and grid shape."""
    frame_indices = [idx for station in stations for idx in station["frame_indices"]]
    dominant_axis, move_axes, move_signs = summarize_frame_movement(frames, frame_indices)

    if dominant_axis == "x":
        axis_pair = ["y", "x"]
    elif dominant_axis == "y":
        axis_pair = ["x", "y"]
    else:
        xs = np.asarray([station["x"] for station in stations], dtype=float)
        ys = np.asarray([station["y"] for station in stations], dtype=float)
        x_unique = len(np.unique(np.round(xs, 3)))
        y_unique = len(np.unique(np.round(ys, 3)))
        axis_pair = ["y", "x"] if x_unique >= y_unique else ["x", "y"]

    return axis_pair, {
        "dominant_sequence_move_axis": dominant_axis,
        "move_axes": move_axes,
        "move_signs": move_signs,
    }


def choose_axis_pair(height, stations, frames, config):
    """Use automatic axis inference by default, with an optional config override."""
    axis_mode = config.get("axis_mode", "auto")
    if axis_mode == "config":
        axis_map = config.get("primary_secondary_axis", {})
        axis_pair = axis_map.get(
            height,
            axis_map.get(str(height), ["x", "y"]),
        )
        return axis_pair, {"axis_source": "config"}

    axis_pair, axis_summary = infer_axis_pair(stations, frames)
    axis_summary["axis_source"] = "auto"
    return axis_pair, axis_summary


def assign_station_strips(height_groups, frames, config):
    """Add height, strip, and in-strip station indices to each station."""
    strip_tolerance = config.get("strip_tolerance", 0.05)
    indexed_by_height = {}
    station_index = {}
    height_summaries = {}

    for height, stations in sorted(height_groups.items()):
        axis_pair, axis_summary = choose_axis_pair(height, stations, frames, config)
        primary_axis, secondary_axis = axis_pair
        sorted_by_primary = sorted(stations, key=lambda s: s[primary_axis])

        strips = []
        current_strip = []
        for station in sorted_by_primary:
            if not current_strip:
                current_strip = [station]
                continue
            if abs(station[primary_axis] - current_strip[-1][primary_axis]) > strip_tolerance:
                strips.append(current_strip)
                current_strip = [station]
            else:
                current_strip.append(station)
        if current_strip:
            strips.append(current_strip)

        indexed_stations = []
        for strip_idx, strip_stations in enumerate(strips):
            strip_stations = sorted(strip_stations, key=lambda s: s[secondary_axis])
            for station_idx, station in enumerate(strip_stations):
                station = dict(station)
                station["height"] = height
                station["strip_idx"] = strip_idx
                station["station_idx_in_strip"] = station_idx
                station["primary_axis"] = primary_axis
                station["secondary_axis"] = secondary_axis
                indexed_stations.append(station)
                station_index[station["station_id"]] = station

        strip_sizes = Counter(station["strip_idx"] for station in indexed_stations)
        height_summaries[str(height)] = {
            "station_count": len(indexed_stations),
            "strip_count": len(strip_sizes),
            "primary_secondary_axis": [primary_axis, secondary_axis],
            "strip_tolerance": strip_tolerance,
            "station_count_per_strip": {
                str(strip_idx): int(count) for strip_idx, count in sorted(strip_sizes.items())
            },
            **axis_summary,
        }
        indexed_by_height[height] = indexed_stations

    return indexed_by_height, station_index, height_summaries


def _stations_in_xy_range(stations, block_range):
    x_min, x_max, y_min, y_max = block_range
    return [
        station
        for station in stations
        if x_min <= station["x"] <= x_max and y_min <= station["y"] <= y_max
    ]


def _range_from_stations(stations):
    xs = np.asarray([station["x"] for station in stations], dtype=float)
    ys = np.asarray([station["y"] for station in stations], dtype=float)
    return [float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())]


def _expand_range(block_range, expand_ratio):
    if not expand_ratio:
        return [float(v) for v in block_range]
    x_min, x_max, y_min, y_max = block_range
    x_pad = (x_max - x_min) * expand_ratio * 0.5
    y_pad = (y_max - y_min) * expand_ratio * 0.5
    return [
        float(x_min - x_pad),
        float(x_max + x_pad),
        float(y_min - y_pad),
        float(y_max + y_pad),
    ]


def _union_xy_ranges(*ranges):
    return [
        float(min(xy_range[0] for xy_range in ranges)),
        float(max(xy_range[1] for xy_range in ranges)),
        float(min(xy_range[2] for xy_range in ranges)),
        float(max(xy_range[3] for xy_range in ranges)),
    ]


def expand_block_stations(core_stations, indexed_by_height, station_expand, strip_expand):
    """Expand core block stations along strips and into neighboring strips."""
    expanded_ids = {station["station_id"] for station in core_stations}

    core_by_height = defaultdict(list)
    for station in core_stations:
        core_by_height[station["height"]].append(station)

    for height, selected_stations in core_by_height.items():
        all_stations = indexed_by_height[height]
        by_strip = defaultdict(list)
        for station in all_stations:
            by_strip[station["strip_idx"]].append(station)
        for strip_stations in by_strip.values():
            strip_stations.sort(key=lambda s: s["station_idx_in_strip"])

        selected_by_strip = defaultdict(list)
        for station in selected_stations:
            selected_by_strip[station["strip_idx"]].append(station)

        for strip_idx, strip_selected in selected_by_strip.items():
            secondary_axis = strip_selected[0]["secondary_axis"]
            min_idx = min(s["station_idx_in_strip"] for s in strip_selected)
            max_idx = max(s["station_idx_in_strip"] for s in strip_selected)
            expanded_min_idx = max(0, min_idx - station_expand)
            expanded_max_idx = max_idx + station_expand

            same_strip = [
                s
                for s in by_strip[strip_idx]
                if expanded_min_idx <= s["station_idx_in_strip"] <= expanded_max_idx
            ]
            for station in same_strip:
                expanded_ids.add(station["station_id"])

            sec_values = [s[secondary_axis] for s in same_strip] or [
                s[secondary_axis] for s in strip_selected
            ]
            sec_min = min(sec_values)
            sec_max = max(sec_values)

            for offset in range(1, strip_expand + 1):
                for target_strip_idx in (strip_idx - offset, strip_idx + offset):
                    if target_strip_idx not in by_strip:
                        continue
                    for station in by_strip[target_strip_idx]:
                        if sec_min <= station[secondary_axis] <= sec_max:
                            expanded_ids.add(station["station_id"])

    return expanded_ids


def build_station_npy_dict(stations):
    """Build the legacy-like nested station coordinate dict for inspection."""
    result = {}
    for station in stations:
        height = station["height"]
        strip_idx = station["strip_idx"]
        station_idx = station["station_idx_in_strip"]
        result.setdefault(height, {}).setdefault(strip_idx, {})[station_idx] = list(station["position"])
    return result


def write_block_json(base_json, frames, stations, output_path, strip_image_extension=True):
    """Write all image frames belonging to the selected stations."""
    frame_indices = sorted({idx for station in stations for idx in station["frame_indices"]})
    output_json = copy.deepcopy(base_json)
    output_json["frames"] = [
        _copy_frame_for_output(frames[idx], strip_image_extension=strip_image_extension)
        for idx in frame_indices
    ]
    output_json["partition_metadata"] = {
        "station_count": len(stations),
        "frame_count": len(frame_indices),
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_json, f, ensure_ascii=False, indent=2)
    return len(frame_indices)


def write_block_info(output_path, info):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)


def run_station_partition(config):
    root = config["root"]
    json_file_path = config["json_file_path"]
    output_root = config.get("partition_output_dir", os.path.join(root, "partition_station"))
    os.makedirs(output_root, exist_ok=True)

    station_expand = config.get("station_expand", config.get("images_index_expend", 0))
    strip_expand = config.get("strip_expand", config.get("flight_path_expend", 0))
    height_axis = config.get("height_axis", "z")
    height_tolerance = config.get("height_tolerance", 0.1)
    range_expand_ratio = config.get("range_expand_ratio", 0.0)
    pointcloud_expand_ratio = config.get("pointcloud_expand_ratio", range_expand_ratio)
    pointcloud_path = config.get("pointcloud_path", os.path.join(root, "points3d.ply"))
    pointcloud_coord_scale = config.get("pointcloud_coord_scale", 1.0)
    clip_pointcloud = config.get("clip_pointcloud", os.path.exists(pointcloud_path))
    strip_image_extension = config.get("strip_image_extension", True)

    base_json, frames, stations = load_frames_and_stations(json_file_path)
    height_groups = group_stations_by_height(stations, height_axis=height_axis, tolerance=height_tolerance)
    indexed_by_height, station_index, height_summaries = assign_station_strips(
        height_groups, frames, config
    )
    indexed_stations = list(station_index.values())
    xy_array = np.asarray([[station["x"], station["y"]] for station in indexed_stations], dtype=float)
    block_ranges = calculate_block_ranges(
        xy_array,
        config["x_blocks"],
        config["y_blocks"],
        expand_ratio=range_expand_ratio,
    )

    summary = {
        "root": root,
        "json_file_path": json_file_path,
        "output_root": output_root,
        "station_count": len(indexed_stations),
        "frame_count": len(frames),
        "x_blocks": config["x_blocks"],
        "y_blocks": config["y_blocks"],
        "station_expand": station_expand,
        "strip_expand": strip_expand,
        "range_expand_ratio": range_expand_ratio,
        "pointcloud_expand_ratio": pointcloud_expand_ratio,
        "height_layers": height_summaries,
        "blocks": {},
    }

    for block_idx, core_range in enumerate(block_ranges):
        block_col = block_idx // config["y_blocks"]
        block_row = block_idx % config["y_blocks"]
        core_stations = _stations_in_xy_range(indexed_stations, core_range)
        if not core_stations:
            print(
                f"block {block_idx} (row={block_row}, col={block_col}): "
                "skip empty core station block"
            )
            continue

        expanded_ids = expand_block_stations(
            core_stations,
            indexed_by_height,
            station_expand=station_expand,
            strip_expand=strip_expand,
        )
        expanded_stations = [station_index[station_id] for station_id in sorted(expanded_ids)]
        selected_station_range = _range_from_stations(expanded_stations)
        expanded_block_range = _union_xy_ranges(core_range, selected_station_range)
        pointcloud_range = _expand_range(expanded_block_range, pointcloud_expand_ratio)

        block_name = f"block_{block_idx:03d}_r{block_row:03d}_c{block_col:03d}"
        block_dir = os.path.join(output_root, block_name)
        os.makedirs(block_dir, exist_ok=True)

        train_json_path = os.path.join(block_dir, "transforms_train.json")
        frame_count = write_block_json(
            base_json,
            frames,
            expanded_stations,
            train_json_path,
            strip_image_extension=strip_image_extension,
        )

        test_json_path = os.path.join(root, "transforms_test.json")
        if os.path.exists(test_json_path):
            shutil.copy(test_json_path, os.path.join(block_dir, "transforms_test.json"))

        npy_path = os.path.join(block_dir, "stations.npy")
        np.save(npy_path, build_station_npy_dict(expanded_stations))

        if clip_pointcloud and pointcloud_path and os.path.exists(pointcloud_path):
            ply_path = split_ply_point_cloud_by_range(
                ply_file_path=pointcloud_path,
                block_range=pointcloud_range,
                output_dir=block_dir,
                block_idx=block_idx,
                expand_ratio=0.0,
                pointcloud_coord_scale=pointcloud_coord_scale,
            )
            if ply_path:
                points3d_path = os.path.join(block_dir, "points3d.ply")
                if os.path.abspath(ply_path) != os.path.abspath(points3d_path):
                    shutil.move(ply_path, points3d_path)
        elif pointcloud_path and os.path.exists(pointcloud_path):
            shutil.copy(pointcloud_path, os.path.join(block_dir, "points3d.ply"))

        block_info = {
            "block_index": block_idx,
            "block_row": block_row,
            "block_col": block_col,
            "block_name": block_name,
            "core_block_range": [float(v) for v in core_range],
            "selected_station_range": selected_station_range,
            "expanded_block_range": expanded_block_range,
            "pointcloud_range": pointcloud_range,
            "core_station_count": len(core_stations),
            "expanded_station_count": len(expanded_stations),
            "frame_count": frame_count,
            "npy_path": npy_path,
            "heights": sorted({str(station["height"]) for station in expanded_stations}),
            "strips_by_height": {
                str(height): sorted(
                    {
                        int(station["strip_idx"])
                        for station in expanded_stations
                        if station["height"] == height
                    }
                )
                for height in sorted({station["height"] for station in expanded_stations})
            },
        }
        write_block_info(os.path.join(block_dir, "block_info.json"), block_info)
        summary["blocks"][block_name] = block_info
        print(
            f"{block_name}: core_stations={len(core_stations)}, "
            f"expanded_stations={len(expanded_stations)}, frames={frame_count}"
        )

    summary_path = os.path.join(output_root, "partition_station_summary.json")
    write_block_info(summary_path, summary)
    print(f"Saved station partition summary to {summary_path}")
    return summary


