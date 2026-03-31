import json
import numpy as np
from typing import  Tuple


def load_npy_coordinates(npy_file_path: str) -> set:
    """
    Load coordinate points from an NPY file and return a set containing all coordinates
    Args:npy_file_path: Path to the NPY file
    Returns:coordinates_set: A set containing all the coordinates
    """
    data = np.load(npy_file_path, allow_pickle=True).item()
    coordinates_set = set()
    # dict: {height: {strip_idx: {photo_idx: coord}}}
    for height, height_data in data.items():
        for strip_idx, strip_data in height_data.items():
            for photo_idx, coord in strip_data.items():
                # Convert coordinates to tuple form so they can be put into a set
                coord_tuple = tuple(coord[:3])  # get x, y, z position
                coordinates_set.add(coord_tuple)
    return coordinates_set

def extract_and_filter_poses(root,json_file_path: str, npy_file_path: str, output_file_path: str):
    """
    Extract poses from a JSON file, check if the coordinates exist in an NPY file, and then save the filtered results
    Args:
    root: root directory
    json_file_path: path to the input JSON file
    npy_file_path: path to the NPY file (containing coordinate points)
    output_file_path: path to the output filtered JSON file
    """
    # load position in NPY file
    print(f"loading: {npy_file_path}")
    valid_coordinates = load_npy_coordinates(npy_file_path)
    print(f"NPY has {len(valid_coordinates)} valid coordinates")
    print(f"loading: {json_file_path}")
    with open(json_file_path, 'r', encoding='utf-8') as f:
        json_data = json.load(f)
    if "frames" not in json_data:
        raise KeyError("JSON no 'frames' field")

    original_count = len(json_data["frames"])
    print(f"JSON has {original_count} poses")

    #Filtered Pose
    filtered_frames = []
    skipped_count = 0
    for i, frame in enumerate(json_data["frames"]):
        #Check if there is a transform_matrix field
        if "transform_matrix" not in frame:
            print(f"Warning: frame {i} no 'transform_matrix' field, skip")
            skipped_count += 1
            continue
        transform_matrix = np.array(frame["transform_matrix"])
        #Extract xyz coordinates (the last column of the matrix)
        x, y, z = transform_matrix[0, 3], transform_matrix[1, 3], transform_matrix[2, 3]
        coord_tuple = (x, y, z)

        #Check whether the coordinates are within the valid coordinate set of the NPY file
        if coord_tuple in valid_coordinates:
            frame["file_path"] = frame["file_path"].split(".")[0]
            filtered_frames.append(frame)
        else:
            skipped_count += 1

    filtered_json_data = {
        "camera_angle_x": json_data["camera_angle_x"],
        "fl_x": json_data["fl_x"],
        "fl_y": json_data["fl_y"],
        "cx": json_data["cx"],
        "cy": json_data["cy"],
        "w": json_data["w"],
        "h": json_data["h"],
        "frames": filtered_frames
    }
    #Add original statistics to the results (optional)
    filtered_json_data["metadata"] = {
        "original_frame_count": original_count,
        "filtered_frame_count": len(filtered_frames),
        "skipped_frame_count": skipped_count,
        "json_file_path": json_file_path,
        "npy_file_path": npy_file_path
    }
    # Save filtered results
    print(f"Saving the filtered results to: {output_file_path}")
    with open(output_file_path, 'w', encoding='utf-8') as f:
        json.dump(filtered_json_data, f, ensure_ascii=False, indent=2)
    print(f"Processing completed!")
    print(f"- Original pose count: {original_count}")
    print(f"- Filtered pose count: {len(filtered_frames)}")
    print(f"- Skipped pose count: {skipped_count}")

def check_coordinate_match(json_file_path: str, npy_file_path: str) -> Tuple[int, int, int]:
    """
    Check the matching between coordinates in a JSON file and coordinates in an NPY file
    Args: json_file_path: Path to the JSON file
    npy_file_path: Path to the NPY file
    Returns: (total_count, matched_count, unmatched_count): Total count, matched count, unmatched count
    """
    #Load coordinate points from an NPY file
    valid_coordinates = load_npy_coordinates(npy_file_path)
    # Read JSON file
    with open(json_file_path, 'r', encoding='utf-8') as f:
        json_data = json.load(f)

    total_count = 0
    matched_count = 0
    unmatched_count = 0
    for frame in json_data.get("frames", []):
        if "transform_matrix" in frame:
            transform_matrix = np.array(frame["transform_matrix"])
            x, y, z = transform_matrix[0, 3], transform_matrix[1, 3], transform_matrix[2, 3]
            coord_tuple = (x, y, z)
            total_count += 1
            if coord_tuple in valid_coordinates:
                matched_count += 1
            else:
                unmatched_count += 1

    return total_count, matched_count, unmatched_count


if __name__ == "__main__":
    """
    According to the extended partition, select pictures and generate JSON files
    """
    pass

