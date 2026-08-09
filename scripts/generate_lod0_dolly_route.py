import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


CAMERA_KEYS = ("camera_angle_x", "fl_x", "fl_y", "cx", "cy", "w", "h")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate the 1273-frame panorama/close/panorama route with a "
            "local forward dolly and more time assigned to its LoD0 close pass."
        )
    )
    parser.add_argument("--source", required=True, help="Source transforms JSON.")
    parser.add_argument("--output", required=True, help="Output transforms JSON.")
    parser.add_argument(
        "--route-name",
        default="panorama_mid_to_close_dolly400_arc60_then_panorama_c14_r15_train_intrinsics_960x540",
        help="file_path prefix stored in output frames.",
    )
    parser.add_argument("--dolly-distance", type=float, default=400.0)
    parser.add_argument("--arc-amplitude", type=float, default=60.0)
    return parser.parse_args()


def read_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def smootherstep(value):
    value = float(np.clip(value, 0.0, 1.0))
    # Quintic smootherstep has zero first and second derivatives at both ends.
    return value**3 * (value * (value * 6.0 - 15.0) + 10.0)


def dolly_distance_for_frame(frame_index, maximum):
    # Keep the endpoints at their original positions and use a C2-continuous
    # ramp so the regenerated route joins the untouched route without a jump.
    if frame_index < 509 or frame_index > 825:
        return 0.0
    if frame_index <= 597:
        return float(maximum) * smootherstep((frame_index - 509) / (597 - 509))
    if frame_index <= 716:
        return float(maximum)
    return float(maximum) * (
        1.0 - smootherstep((frame_index - 717) / (825 - 717))
    )


def normalized(vector, label):
    length = float(np.linalg.norm(vector))
    if length <= 1e-9:
        raise ValueError(f"Cannot normalize near-zero {label} vector.")
    return np.asarray(vector, dtype=np.float64) / length


def apply_dolly(source_matrices, maximum):
    output = np.asarray(source_matrices, dtype=np.float64).copy()
    for frame_index, matrix in enumerate(output):
        # The transforms JSON uses the NeRF/OpenGL convention: the camera looks
        # along -R[:, 2]. Translation is shared with the renderer convention.
        forward = normalized(-matrix[:3, 2], "camera forward")
        matrix[:3, 3] += dolly_distance_for_frame(frame_index, maximum) * forward
    return output


def hermite_source_indices(source_start, source_end, output_count):
    """Map output samples to source frames while preserving unit endpoint speed."""
    if output_count < 2:
        raise ValueError("output_count must be >= 2.")
    u = np.linspace(0.0, 1.0, int(output_count), dtype=np.float64)
    h00 = 2.0 * u**3 - 3.0 * u**2 + 1.0
    h10 = u**3 - 2.0 * u**2 + u
    h01 = -2.0 * u**3 + 3.0 * u**2
    h11 = u**3 - u**2
    # dx/d(output_frame)=1 at both joins. Since u advances by
    # 1/(output_count-1), the Hermite tangent with respect to u is M-1.
    tangent = float(output_count - 1)
    indices = (
        h00 * float(source_start)
        + h10 * tangent
        + h01 * float(source_end)
        + h11 * tangent
    )
    if np.any(np.diff(indices) <= 0.0):
        raise ValueError(
            "Endpoint-speed-preserving Hermite map is not strictly monotonic for "
            f"source [{source_start}, {source_end}] -> {output_count} frames."
        )
    return indices


def resample_matrices(matrices, source_start, source_end, output_count):
    if source_end < source_start:
        raise ValueError("source_end must be >= source_start.")
    source_indices = np.arange(source_start, source_end + 1, dtype=np.float64)
    target_indices = hermite_source_indices(source_start, source_end, output_count)
    source = matrices[source_start : source_end + 1]
    positions = np.column_stack(
        [np.interp(target_indices, source_indices, source[:, axis, 3]) for axis in range(3)]
    )
    rotations = Rotation.from_matrix(source[:, :3, :3])
    sampled_rotations = Slerp(source_indices, rotations)(target_indices).as_matrix()
    sampled = np.repeat(np.eye(4, dtype=np.float64)[None, ...], output_count, axis=0)
    sampled[:, :3, :3] = sampled_rotations
    sampled[:, :3, 3] = positions
    return sampled, target_indices


def apply_close_arc(matrices, amplitude):
    output = np.asarray(matrices, dtype=np.float64).copy()
    count = len(output)
    if count <= 1 or float(amplitude) == 0.0:
        return output
    for index, matrix in enumerate(output):
        u = index / (count - 1)
        # 64*u^3*(1-u)^3 peaks at one and has zero value, velocity, and
        # acceleration at both ends. Keep the SLERP rotation unchanged so the
        # lateral motion produces useful parallax without a rotation seam.
        offset = float(amplitude) * 64.0 * u**3 * (1.0 - u) ** 3
        right = normalized(matrix[:3, 0], "camera right")
        matrix[:3, 3] += offset * right
    return output


def nearest_frame_metadata(source_frames, source_index):
    source_index_int = int(np.clip(round(float(source_index)), 0, len(source_frames) - 1))
    metadata = copy.deepcopy(source_frames[source_index_int])
    metadata.pop("file_path", None)
    metadata.pop("transform_matrix", None)
    return metadata


def append_segment(
    output_frames,
    source_frames,
    route_name,
    matrices,
    source_indices,
    segment_name,
):
    for matrix, source_index in zip(matrices, source_indices):
        metadata = nearest_frame_metadata(source_frames, source_index)
        frame_index = len(output_frames)
        metadata.update(
            {
                "file_path": f"{route_name}/{frame_index:06d}",
                "transform_matrix": matrix.astype(float).tolist(),
                "regenerated_from_route_frame_index": int(np.floor(source_index)),
                "regenerated_from_route_frame_position": float(source_index),
                "regenerated_from_route_frame_alpha": float(
                    source_index - np.floor(source_index)
                ),
                "regenerated_segment": segment_name,
            }
        )
        output_frames.append(metadata)


def validate_matrices(matrices):
    rotations = matrices[:, :3, :3]
    identity = np.eye(3, dtype=np.float64)
    orthogonality_error = float(
        np.max(np.abs(np.matmul(np.transpose(rotations, (0, 2, 1)), rotations) - identity))
    )
    determinants = np.linalg.det(rotations)
    if orthogonality_error > 1e-5:
        raise ValueError(f"Rotation orthogonality error is too large: {orthogonality_error}")
    if float(np.min(determinants)) < 0.99999 or float(np.max(determinants)) > 1.00001:
        raise ValueError(
            "Rotation determinant left the valid range: "
            f"[{float(np.min(determinants))}, {float(np.max(determinants))}]"
        )
    positions = matrices[:, :3, 3]
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    rotation_steps = (
        Rotation.from_matrix(rotations[:-1]).inv() * Rotation.from_matrix(rotations[1:])
    ).magnitude()
    return {
        "orthogonality_max_abs": orthogonality_error,
        "determinant_min": float(np.min(determinants)),
        "determinant_max": float(np.max(determinants)),
        "translation_step_max": float(np.max(steps)),
        "translation_step_p99": float(np.quantile(steps, 0.99)),
        "rotation_step_max_degrees": float(np.degrees(np.max(rotation_steps))),
        "rotation_step_p99_degrees": float(np.degrees(np.quantile(rotation_steps, 0.99))),
    }


def build_route(source, source_path, route_name, dolly_distance, arc_amplitude):
    source_frames = source["frames"]
    if len(source_frames) != 1273:
        raise ValueError(
            "This route design expects exactly 1273 source frames, got "
            f"{len(source_frames)}."
        )
    source_matrices = np.asarray(
        [frame["transform_matrix"] for frame in source_frames],
        dtype=np.float64,
    )
    if source_matrices.shape != (1273, 4, 4):
        raise ValueError(f"Unexpected transform shape: {source_matrices.shape}")
    dolly_matrices = apply_dolly(source_matrices, dolly_distance)

    # Keep total duration fixed at 1273 frames:
    # - compress intro by 80 frames (300 -> 220),
    # - expand the maximum-dolly plateau by 160 frames (119 -> 279),
    # - compress return by 80 frames (299 -> 219).
    segment_specs = [
        ("panorama_intro_retimed", 0, 299, 220, False),
        ("focus_and_dolly_ramp_in", 300, 597, 298, False),
        ("lod0_dolly_plateau_arc_retimed", 598, 716, 279, True),
        ("dolly_ramp_out_and_focus", 717, 973, 257, False),
        ("panorama_return_retimed", 974, 1272, 219, False),
    ]
    output_frames = []
    output_segments = []
    for segment_name, source_start, source_end, output_count, add_arc in segment_specs:
        segment_matrices, source_indices = resample_matrices(
            dolly_matrices,
            source_start,
            source_end,
            output_count,
        )
        if add_arc:
            segment_matrices = apply_close_arc(
                segment_matrices,
                amplitude=arc_amplitude,
            )
        output_start = len(output_frames)
        append_segment(
            output_frames,
            source_frames,
            route_name,
            segment_matrices,
            source_indices,
            segment_name,
        )
        output_segments.append(
            {
                "name": segment_name,
                "source_frame_range_inclusive": [source_start, source_end],
                "source_frame_count": source_end - source_start + 1,
                "output_frame_range_inclusive": [
                    output_start,
                    output_start + output_count - 1,
                ],
                "output_frame_count": output_count,
                "adds_lateral_arc": bool(add_arc),
            }
        )

    if len(output_frames) != 1273:
        raise AssertionError(f"Expected 1273 output frames, got {len(output_frames)}")
    output_matrices = np.asarray(
        [frame["transform_matrix"] for frame in output_frames],
        dtype=np.float64,
    )
    validation = validate_matrices(output_matrices)

    result = {
        key: copy.deepcopy(value)
        for key, value in source.items()
        if key not in {"frames", "route_design", "merged_route", "smoothing"}
    }
    result["parent_route_metadata"] = {
        "route_design": copy.deepcopy(source.get("route_design")),
        "merged_route": copy.deepcopy(source.get("merged_route")),
        "smoothing": copy.deepcopy(source.get("smoothing")),
    }
    result["smoothing"] = {
        "method": (
            "piecewise_linear_translation_slerp_rotation_with_hermite_time_map_"
            "and_quintic_smootherstep_dolly"
        ),
        "total_frames": 1273,
        "video_fps_assumption": 40,
        "estimated_seconds_at_40fps": 1273 / 40.0,
    }
    result["route_design"] = {
        "description": (
            "Training-intrinsics route regenerated to increase useful LoD0 time "
            "without increasing the 8.5M-Gaussian frame peak."
        ),
        "regenerated_from": str(Path(source_path).resolve()),
        "regenerated_from_sha256": sha256_file(source_path),
        "intrinsics_preserved": {key: source.get(key) for key in CAMERA_KEYS},
        "dolly": {
            "direction": "raw transforms JSON camera forward, -R[:,2]",
            "distance_scene_units": float(dolly_distance),
            "ramp_in_source_frames_inclusive": [509, 597],
            "hold_source_frames_inclusive": [598, 716],
            "ramp_out_source_frames_inclusive": [717, 825],
            "ramp_function": "smootherstep(t)=6t^5-15t^4+10t^3",
        },
        "close_inspection_arc": {
            "source_frame_range_inclusive": [598, 716],
            "lateral_amplitude_scene_units": float(arc_amplitude),
            "offset_profile": "amplitude*64*u^3*(1-u)^3 along raw R[:,0]",
            "rotation_policy": "preserve source SLERP rotation",
        },
        "retiming": {
            "description": (
                "Compress panorama intro/return by 80 frames each and assign "
                "the released 160 frames to the maximum-dolly close inspection."
            ),
            "source_time_map": (
                "monotonic cubic Hermite with one source-frame/output-frame "
                "speed at every segment endpoint"
            ),
            "segments": output_segments,
        },
        "validation": validation,
    }
    result["merged_route"] = {
        "description": (
            "Retimed panorama intro, LoD0-focused dolly/arc inspection, and "
            "retimed panorama return."
        ),
        "total_frames": 1273,
        "video_fps_assumption": 40,
        "estimated_seconds_at_40fps": 1273 / 40.0,
        "segments": output_segments,
    }
    result["frames"] = output_frames
    return result, validation


def main():
    args = parse_args()
    source_path = Path(args.source)
    output_path = Path(args.output)
    source = read_json(source_path)
    result, validation = build_route(
        source,
        source_path=source_path,
        route_name=args.route_name,
        dolly_distance=args.dolly_distance,
        arc_amplitude=args.arc_amplitude,
    )
    write_json(output_path, result)
    print(f"Wrote {len(result['frames'])} frames to {output_path.resolve()}")
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
