"""Copy a transforms route while replacing only its route-level camera intrinsics."""

import argparse
import json
import math
import os
import tempfile
from pathlib import Path


INTRINSIC_KEYS = ("camera_angle_x", "fl_x", "fl_y", "cx", "cy", "w", "h")


def read_json(path):
    with open(path, "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def validate_intrinsics(camera_info, source):
    missing = [key for key in INTRINSIC_KEYS if key not in camera_info]
    if missing:
        raise ValueError(f"{source} is missing camera intrinsic keys: {missing}")

    width = int(camera_info["w"])
    height = int(camera_info["h"])
    focal_x = float(camera_info["fl_x"])
    focal_y = float(camera_info["fl_y"])
    if width <= 0 or height <= 0 or focal_x <= 0.0 or focal_y <= 0.0:
        raise ValueError(
            f"{source} must have positive w/h/fl_x/fl_y, got "
            f"{width}x{height}, fl_x={focal_x}, fl_y={focal_y}."
        )

    expected_fov_x = 2.0 * math.atan(width / (2.0 * focal_x))
    actual_fov_x = float(camera_info["camera_angle_x"])
    if not math.isclose(actual_fov_x, expected_fov_x, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(
            f"{source} has inconsistent camera_angle_x={actual_fov_x} and "
            f"w/fl_x-derived FOV={expected_fov_x}."
        )


def rewrite_route_intrinsics(source_path, intrinsics_path, output_path, overwrite=False):
    source_path = Path(source_path)
    intrinsics_path = Path(intrinsics_path)
    output_path = Path(output_path)

    if source_path.resolve() == output_path.resolve():
        raise ValueError("Output must be a new file; refusing to overwrite the source route.")
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Pass --overwrite to replace it."
        )

    route = read_json(source_path)
    target_camera = read_json(intrinsics_path)
    if not isinstance(route.get("frames"), list) or not route["frames"]:
        raise ValueError(f"{source_path} has no non-empty frames list.")
    validate_intrinsics(target_camera, intrinsics_path)

    updated = dict(route)
    for key in INTRINSIC_KEYS:
        updated[key] = target_camera[key]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(updated, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return {
        "source": str(source_path),
        "intrinsics_source": str(intrinsics_path),
        "output": str(output_path),
        "frame_count": len(updated["frames"]),
        "intrinsics": {key: updated[key] for key in INTRINSIC_KEYS},
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Copy a transforms JSON route and replace only w/h/FOV/focal/principal-point "
            "fields from another transforms JSON."
        )
    )
    parser.add_argument("--source", required=True, help="Existing transforms route JSON.")
    parser.add_argument(
        "--intrinsics-from",
        required=True,
        help="Transforms JSON whose route-level camera intrinsics should be copied.",
    )
    parser.add_argument("--output", required=True, help="New transforms route JSON.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing output file. The source still cannot be overwritten.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    summary = rewrite_route_intrinsics(
        args.source,
        args.intrinsics_from,
        args.output,
        overwrite=args.overwrite,
    )
    print(f"Saved route: {summary['output']}")
    print(f"Frames preserved: {summary['frame_count']}")
    print(f"Camera intrinsics: {summary['intrinsics']}")


if __name__ == "__main__":
    main()
