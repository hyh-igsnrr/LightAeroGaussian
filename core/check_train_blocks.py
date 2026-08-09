import argparse
import json
from pathlib import Path

from plyfile import PlyData


def parse_cameras_txt(path):
    cameras = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            cameras.append(
                {
                    "camera_id": int(parts[0]),
                    "model": parts[1],
                    "width": int(parts[2]),
                    "height": int(parts[3]),
                    "params": [float(v) for v in parts[4:]],
                }
            )
    return cameras


def parse_images_txt(path):
    images = []
    with open(path, "r", encoding="utf-8") as f:
        data_lines = [
            line.strip()
            for line in f
            if line.strip() and not line.lstrip().startswith("#")
        ]

    for line in data_lines[0::2]:
        parts = line.split()
        images.append(
            {
                "image_id": int(parts[0]),
                "camera_id": int(parts[8]),
                "name": parts[9],
            }
        )
    return images


def read_ply_point_count(path):
    ply = PlyData.read(path)
    return len(ply["vertex"])


def has_ply_normals(path):
    ply = PlyData.read(path)
    names = ply["vertex"].data.dtype.names
    return all(name in names for name in ("nx", "ny", "nz"))


def check_block(block_dir):
    sparse_dir = block_dir / "sparse" / "0"
    images_dir = block_dir / "images"
    required_files = {
        "cameras_txt": sparse_dir / "cameras.txt",
        "images_txt": sparse_dir / "images.txt",
        "points3d_ply": sparse_dir / "points3D.ply",
        "points3d_txt": sparse_dir / "points3D.txt",
        "block_info": block_dir / "block_info.json",
    }

    errors = []
    warnings = []
    for name, path in required_files.items():
        if not path.exists():
            errors.append(f"missing {name}: {path}")

    if not images_dir.exists():
        errors.append(f"missing images dir: {images_dir}")

    result = {
        "block_name": block_dir.name,
        "path": str(block_dir),
        "ok": False,
        "errors": errors,
        "warnings": warnings,
        "camera_count": 0,
        "image_count": 0,
        "missing_image_count": 0,
        "point_count": 0,
    }
    if errors:
        return result

    try:
        cameras = parse_cameras_txt(required_files["cameras_txt"])
        result["camera_count"] = len(cameras)
        if len(cameras) != 1:
            warnings.append(f"expected 1 camera, found {len(cameras)}")
        for camera in cameras:
            if camera["model"] != "PINHOLE":
                errors.append(f"unsupported camera model: {camera['model']}")
            if len(camera["params"]) != 4:
                errors.append(f"PINHOLE camera should have 4 params, got {len(camera['params'])}")
    except Exception as exc:
        errors.append(f"failed to parse cameras.txt: {exc}")

    try:
        images = parse_images_txt(required_files["images_txt"])
        result["image_count"] = len(images)
        missing_images = [
            image["name"]
            for image in images
            if not (images_dir / Path(image["name"]).name).exists()
        ]
        result["missing_image_count"] = len(missing_images)
        if missing_images:
            errors.append(
                f"images.txt references {len(missing_images)} missing images; "
                f"first missing: {missing_images[0]}"
            )
    except Exception as exc:
        errors.append(f"failed to parse images.txt: {exc}")

    try:
        result["point_count"] = read_ply_point_count(required_files["points3d_ply"])
        if result["point_count"] == 0:
            warnings.append("points3D.ply has 0 vertices")
        if not has_ply_normals(required_files["points3d_ply"]):
            errors.append("points3D.ply is missing nx/ny/nz normal fields")
    except Exception as exc:
        errors.append(f"failed to read points3D.ply: {exc}")

    result["ok"] = len(errors) == 0
    return result


def main():
    parser = argparse.ArgumentParser(description="Check station train block outputs.")
    parser.add_argument(
        "--root",
        required=True,
        help="Path to train_blocks output directory.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON report path.",
    )
    parser.add_argument(
        "--max-errors",
        type=int,
        default=20,
        help="Maximum number of block errors to print.",
    )
    args = parser.parse_args()

    root = Path(args.root)
    block_dirs = sorted(
        path
        for path in root.glob("block_*")
        if path.is_dir()
    )
    if not block_dirs:
        raise FileNotFoundError(f"no block directories found under {root}")

    results = [check_block(block_dir) for block_dir in block_dirs]
    ok_blocks = [item for item in results if item["ok"]]
    bad_blocks = [item for item in results if not item["ok"]]

    summary = {
        "root": str(root),
        "block_count": len(results),
        "ok_block_count": len(ok_blocks),
        "bad_block_count": len(bad_blocks),
        "total_images": sum(item["image_count"] for item in results),
        "total_points": sum(item["point_count"] for item in results),
        "blocks": results,
    }

    print(f"blocks: {summary['block_count']}")
    print(f"ok: {summary['ok_block_count']}, bad: {summary['bad_block_count']}")
    print(f"total images referenced: {summary['total_images']}")
    print(f"total points across blocks: {summary['total_points']}")

    for item in bad_blocks[: args.max_errors]:
        print(f"\n[{item['block_name']}]")
        for error in item["errors"]:
            print(f"  error: {error}")
        for warning in item["warnings"]:
            print(f"  warning: {warning}")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"saved report to {output_path}")


if __name__ == "__main__":
    main()


