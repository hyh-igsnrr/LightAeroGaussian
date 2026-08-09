import argparse
import json
from pathlib import Path


CAMERA_KEYS = ("camera_angle_x", "fl_x", "fl_y", "cx", "cy", "w", "h")


def clean_route(input_path, output_path, route_name=None):
    input_path = Path(input_path)
    output_path = Path(output_path)
    with input_path.open("r", encoding="utf-8-sig") as f:
        source = json.load(f)

    route_name = route_name or input_path.stem.replace("transforms_", "")
    cleaned = {key: source[key] for key in CAMERA_KEYS if key in source}
    cleaned["frames"] = []
    for index, frame in enumerate(source["frames"]):
        cleaned["frames"].append(
            {
                "file_path": f"{route_name}/{index:06d}",
                "transform_matrix": frame["transform_matrix"],
            }
        )
    cleaned["route_design"] = {
        "name": route_name,
        "description": "Cleaned camera route with only intrinsics and frame transforms.",
        "source_frame_count": len(source["frames"]),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)
    return output_path, len(cleaned["frames"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--route-name")
    args = parser.parse_args()
    output_path, frame_count = clean_route(args.input, args.output, args.route_name)
    print(f"{output_path} frames={frame_count}")


if __name__ == "__main__":
    main()
