import argparse
import json
import math
from pathlib import Path

from PIL import Image

"""
Prepare MatrixCity aerial blocks for LightAeroGaussian scene partition.

Input:
- Original MatrixCity block folders, each containing transforms.json and images.
- Optional image downsampling controlled by --process-images and --downsample-factor.
- Optional existing image root controlled by --image-root and --downsample-factor.

Output:
- transforms_train.json / transforms_test.json in LightAeroGaussian format.
- intrinsic.json for the images referenced by the output transforms.
- intrinsic_original.json inferred from original MatrixCity images.
- matrixcity_prepare_summary.json with conversion statistics.
"""


def _load_json(path):
    """Load a UTF-8 JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _image_path(block_dir, frame_index):
    """Return the absolute image path for a MatrixCity frame index."""
    block_name = block_dir.name
    png_path = block_dir / block_name / f"{frame_index:04d}.png"
    if not png_path.exists():
        raise FileNotFoundError(f"Image not found: {png_path}")
    return str(png_path.resolve())


def _infer_original_intrinsic(first_block_dir):
    """Infer shared original intrinsics from transforms.json and the first image."""
    source = _load_json(first_block_dir / "transforms.json")
    camera_angle_x = source["camera_angle_x"]

    first_frame_index = int(source["frames"][0]["frame_index"])
    first_image_path = Path(_image_path(first_block_dir, first_frame_index))
    with Image.open(first_image_path) as image:
        width, height = image.size

    # MatrixCity stores horizontal FOV; focal length follows the pinhole camera model.
    fl_x = 0.5 * width / math.tan(0.5 * camera_angle_x)

    return {
        "camera_angle_x": camera_angle_x,
        "fl_x": fl_x,
        "fl_y": fl_x,
        "cx": width / 2.0,
        "cy": height / 2.0,
        "w": width,
        "h": height,
        "source": {
            "camera_angle_x": str((first_block_dir / "transforms.json").resolve()),
            "image_size": str(first_image_path.resolve()),
            "method": "fl_x = 0.5 * w / tan(0.5 * camera_angle_x); fl_y = fl_x; cx = w / 2; cy = h / 2",
        },
    }


def _scale_intrinsic(intrinsic, downsample_factor):
    """Scale intrinsics for downsampled images."""
    scaled = dict(intrinsic)
    scaled["fl_x"] = intrinsic["fl_x"] / downsample_factor
    scaled["fl_y"] = intrinsic["fl_y"] / downsample_factor
    scaled["cx"] = intrinsic["cx"] / downsample_factor
    scaled["cy"] = intrinsic["cy"] / downsample_factor
    scaled["w"] = int(round(intrinsic["w"] / downsample_factor))
    scaled["h"] = int(round(intrinsic["h"] / downsample_factor))
    scaled["downsample_factor"] = downsample_factor
    return scaled


def _existing_image_path(image_root, block_name, image_name):
    """Return an existing image path under image_root/block_name."""
    image_path = image_root / block_name / image_name
    if not image_path.exists():
        raise FileNotFoundError(f"Existing image not found: {image_path}")
    return str(image_path.resolve())


def _prepare_image(source_path, block_name, output_root, process_images, downsample_factor):
    """Return the image path used by transforms, optionally writing a downsampled image."""
    if not process_images:
        return str(source_path.resolve())

    target_path = output_root / "images" / block_name / source_path.name
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists():
        return str(target_path.resolve())

    with Image.open(source_path) as image:
        target_size = (
            int(round(image.width / downsample_factor)),
            int(round(image.height / downsample_factor)),
        )
        resized = image.resize(target_size, Image.Resampling.LANCZOS)
    resized.save(target_path)
    return str(target_path.resolve())


def convert_blocks(input_roots, output_root, test_stride=0, downsample_factor=1.0,
                   process_images=False, image_root=None):
    """Merge MatrixCity blocks and write LightAeroGaussian-compatible JSON files."""
    original_intrinsic = _infer_original_intrinsic(input_roots[0])
    use_scaled_intrinsic = process_images or image_root is not None
    intrinsic = _scale_intrinsic(original_intrinsic, downsample_factor) if use_scaled_intrinsic else dict(original_intrinsic)
    intrinsic["processed_images"] = process_images
    intrinsic["image_root"] = str(image_root.resolve()) if image_root else None
    output_root.mkdir(parents=True, exist_ok=True)

    train_frames = []
    test_frames = []
    global_index = 0

    for block_dir in input_roots:
        source_json = block_dir / "transforms.json"
        source = _load_json(source_json)
        for frame in source["frames"]:
            frame_index = int(frame["frame_index"])
            source_image_path = Path(_image_path(block_dir, frame_index))
            if image_root is not None:
                output_image_path = _existing_image_path(image_root, block_dir.name, source_image_path.name)
            else:
                output_image_path = _prepare_image(
                    source_image_path,
                    block_dir.name,
                    output_root,
                    process_images,
                    downsample_factor,
                )
            converted = {
                "file_path": output_image_path,
                "frame_index": global_index,
                "source_block": block_dir.name,
                "source_frame_index": frame_index,
                "transform_matrix": frame["rot_mat"],
            }
            if test_stride and global_index % test_stride == 0:
                test_frames.append(converted)
            else:
                train_frames.append(converted)
            global_index += 1

    base = {
        "camera_angle_x": intrinsic["camera_angle_x"],
        "fl_x": intrinsic["fl_x"],
        "fl_y": intrinsic["fl_y"],
        "cx": intrinsic["cx"],
        "cy": intrinsic["cy"],
        "w": intrinsic["w"],
        "h": intrinsic["h"],
    }

    train_json = dict(base)
    train_json["frames"] = train_frames
    test_json = dict(base)
    test_json["frames"] = test_frames

    with open(output_root / "transforms_train.json", "w", encoding="utf-8") as f:
        json.dump(train_json, f, indent=2)
    with open(output_root / "transforms_test.json", "w", encoding="utf-8") as f:
        json.dump(test_json, f, indent=2)
    with open(output_root / "intrinsic.json", "w", encoding="utf-8") as f:
        json.dump(intrinsic, f, indent=2)
    with open(output_root / "intrinsic_original.json", "w", encoding="utf-8") as f:
        json.dump(original_intrinsic, f, indent=2)

    summary = {
        "input_blocks": [str(p) for p in input_roots],
        "train_frames": len(train_frames),
        "test_frames": len(test_frames),
        "test_stride": test_stride,
        "downsample_factor": downsample_factor,
        "process_images": process_images,
        "image_root": str(image_root.resolve()) if image_root else None,
        "intrinsic_file": str((output_root / "intrinsic.json").resolve()),
        "original_intrinsic_file": str((output_root / "intrinsic_original.json").resolve()),
    }
    with open(output_root / "matrixcity_prepare_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote {len(train_frames)} train frames and {len(test_frames)} test frames to {output_root}")


def main():
    """Parse command line arguments and run conversion."""
    parser = argparse.ArgumentParser(description="Prepare MatrixCity big aerial blocks for LightAeroGaussian.")
    parser.add_argument("--input-roots", nargs="+", required=True, help="MatrixCity block folders.")
    parser.add_argument("--output-root", required=True, help="Output scene root.")
    parser.add_argument("--image-root", help="Existing image root with block subfolders. No images are written when set.")
    parser.add_argument("--test-stride", type=int, default=0, help="Put every Nth frame into test set. 0 keeps all frames in train.")
    parser.add_argument(
        "--downsample-factor",
        type=float,
        default=1.0,
        help="Downsample factor used when --process-images is set, e.g. 2 for half-resolution images.",
    )
    parser.add_argument("--process-images", action="store_true", help="Write downsampled images and point transforms to them.")
    args = parser.parse_args()

    if args.downsample_factor <= 0:
        raise ValueError("--downsample-factor must be greater than 0")
    if args.process_images and args.image_root:
        raise ValueError("--process-images and --image-root are mutually exclusive")

    input_roots = [Path(p) for p in args.input_roots]
    for path in input_roots:
        if not path.is_dir():
            raise NotADirectoryError(path)
    image_root = Path(args.image_root) if args.image_root else None
    if image_root is not None and not image_root.is_dir():
        raise NotADirectoryError(image_root)

    convert_blocks(
        input_roots,
        Path(args.output_root),
        args.test_stride,
        args.downsample_factor,
        args.process_images,
        image_root,
    )


if __name__ == "__main__":
    main()


