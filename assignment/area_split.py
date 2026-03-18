import os
import json
import numpy as np
import open3d as o3d

def read_ply_file(file_path):
    pcd = o3d.io.read_point_cloud(file_path)
    return pcd
def main(prefix,ply_path,save_path,x_min, y_min, z_min, x_max, y_max, z_max, ext_x_min, ext_y_min, ext_z_min, ext_x_max, ext_y_max, ext_z_max):
    pcd=read_ply_file(ply_path)
    points = np.asarray(pcd.points)
    mask = (
            (points[:, 0] >= ext_x_min) & (points[:, 0] <= ext_x_max) &
            (points[:, 1] >= ext_y_min) & (points[:, 1] <= ext_y_max) &
            (points[:, 2] >= ext_z_min) & (points[:, 2] <= ext_z_max)
    )
    filtered_points = points[mask]
    cropped_pcd = o3d.geometry.PointCloud()
    cropped_pcd.points = o3d.utility.Vector3dVector(filtered_points)
    if pcd.has_colors():
        colors = np.asarray(pcd.colors)
        filtered_colors = colors[mask]
        cropped_pcd.colors = o3d.utility.Vector3dVector(filtered_colors)

    output_path=os.path.join(save_path,prefix+".ply")
    o3d.io.write_point_cloud(output_path, cropped_pcd)
    print(f"cliped pointcloud saved to : {output_path}")

    info_filename = output_path.replace('.ply', '.json')
    key_info = {
        "original_bounds": {
            "min": [x_min, y_min, z_min],
            "max": [x_max, y_max, z_max]
        },
        "bbx": [
            [x_min, y_min, z_min],
            [x_min, y_max, z_min],
            [x_max, y_max, z_min],
            [x_max, y_min, z_min],
            [x_min, y_min, z_max],
            [x_min, y_max, z_max],
            [x_max, y_max, z_max],
            [x_max, y_min, z_max]
        ],
        "extended_bounds": {
            "min": [ext_x_min, ext_y_min, ext_z_min],
            "max": [ext_x_max, ext_y_max, ext_z_max]
        },
    "bbx_expand": [
        [ext_x_min, ext_y_min, ext_z_min],
        [ext_x_min, ext_y_max, ext_z_min],
        [ext_x_max, ext_y_max, ext_z_min],
        [ext_x_max, ext_y_min, ext_z_min],
        [ext_x_min, ext_y_min, ext_z_max],
        [ext_x_min, ext_y_max, ext_z_max],
        [ext_x_max, ext_y_max, ext_z_max],
        [ext_x_max, ext_y_min, ext_z_max]
    ],
    }
    with open(info_filename, 'w', encoding='utf-8') as f:
        json.dump(key_info, f, ensure_ascii=False, indent=2)
    print(f"block info saved to : {info_filename}")

def parse_bounding_box_from_json(json_path):
    """
    Parse partition JSON file and return the minimum and maximum values of the crop box xyz coordinates
    :param json_path: Path to the JSON file
    :return: (x_min, y_min, z_min, x_max, y_max, z_max) tuple
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    original_min = data['original_bounds']['min']
    original_max = data['original_bounds']['max']
    x_min, y_min, z_min = original_min
    x_max, y_max, z_max = original_max
    ext_min = data['extended_bounds']['min']
    ext_max = data['extended_bounds']['max']
    ext_x_min, ext_y_min, ext_z_min = ext_min
    ext_x_max, ext_y_max, ext_z_max = ext_max
    return x_min, y_min, z_min, x_max, y_max, z_max, ext_x_min, ext_y_min, ext_z_min, ext_x_max, ext_y_max, ext_z_max

def create_box_from_bounds(min_bound, max_bound):
    """
    Create a rectangular mesh based on boundary points
    """
    aabb = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)
    box_mesh = o3d.geometry.TriangleMesh.create_box(
        width=max_bound[0] - min_bound[0],
        height=max_bound[1] - min_bound[1],
        depth=max_bound[2] - min_bound[2]
    )
    box_mesh.translate(min_bound)
    return box_mesh

def visualize_partitioned_grids_with_boxes(pcd,partition_boxes):
    """
    Visualize different grids, represent the original partition boundaries
    with semi-transparent rectangular prisms, and overlay the original point cloud
    """
    geometries = []
    if not pcd.has_colors():
        pcd.paint_uniform_color([1, 0.5, 0.5])
    geometries.append(pcd)
    box_colors = np.random.rand(len(partition_boxes.keys()), 3)
    for idx, (key, indices) in enumerate(partition_boxes.items()):
        min_bound = np.array([indices[0], indices[1], indices[2]])  # original min bounds
        max_bound = np.array([indices[3], indices[4], indices[5]])  # original max bounds
        box = create_box_from_bounds(min_bound, max_bound)
        color = box_colors[idx]
        box.paint_uniform_color(color)
        box_wireframe = o3d.geometry.LineSet.create_from_triangle_mesh(box)
        box_wireframe.paint_uniform_color(color)
        geometries.append(box_wireframe)
    o3d.visualization.draw_geometries(geometries,
                                      window_name="Partitioned Grids with Boxes",
                                      width=1000, height=800)

def get_partition_boxes_with_expansion(ply_path: str, step_x: float, step_y: float, step_z: float,
                                       expand_ratio: float = 0.0):
    """
    Extract the point cloud range and determine the range of each partition box based on
    x, y, z step sizes, supporting proportional expansion.
    Args:
    ply_path: path to the point cloud file
    step_x: step size in the x direction
    step_y: step size in the y direction
    step_z: step size in the z direction
    expand_ratio: expansion ratio
    Returns:
    dict: a dictionary containing the range of each partition,
    in the format {'str(i)': [x_min, y_min, z_min, x_max, y_max, z_max]}
    """
    pcd = o3d.io.read_point_cloud(ply_path)
    points = np.asarray(pcd.points)
    x_min, y_min, z_min = np.min(points, axis=0)
    x_max, y_max, z_max = np.max(points, axis=0)
    print(f"point cloud range: X[{x_min:.2f}, {x_max:.2f}], Y[{y_min:.2f}, {y_max:.2f}], Z[{z_min:.2f}, {z_max:.2f}]")
    num_x = int(np.ceil((x_max - x_min) / step_x))
    num_y = int(np.ceil((y_max - y_min) / step_y))
    num_z = int(np.ceil((z_max - z_min) / step_z))
    print(f"Number of splits: X{num_x}, Y{num_y}, Z{num_z}, Total {num_x * num_y * num_z} partitions")

    partition_dict = {}
    partition_idx = 0
    for i in range(num_x):
        for j in range(num_y):
            for k in range(num_z):
                # Calculate the original boundary of the current partition
                orig_x_min = x_min + i * step_x
                orig_x_max = x_min + (i + 1) * step_x
                orig_y_min = y_min + j * step_y
                orig_y_max = y_min + (j + 1) * step_y
                orig_z_min = z_min + k * step_z
                orig_z_max = z_min + (k + 1) * step_z
                x_expand = step_x * expand_ratio
                y_expand = step_y * expand_ratio
                z_expand = step_z * expand_ratio
                # Calculate the expanded boundaries
                curr_x_min = orig_x_min - x_expand
                curr_x_max = orig_x_max + x_expand
                curr_y_min = orig_y_min - y_expand
                curr_y_max = orig_y_max + y_expand
                curr_z_min = orig_z_min - z_expand
                curr_z_max = orig_z_max + z_expand
                #Add to dictionary
                partition_dict[str(partition_idx)] = [
                    orig_x_min, orig_y_min, orig_z_min,
                    orig_x_max, orig_y_max, orig_z_max,
                    curr_x_min, curr_y_min, curr_z_min,
                    curr_x_max, curr_y_max, curr_z_max ]
                partition_idx += 1
    return partition_dict

def get_partition_boxes_with_distance_list(ply_path: str,
                                         x_distances: list,
                                         y_distances: list,
                                         z_distances: list,
                                         expand_ratio: float = 0.0):
    """
    Extract the point cloud range and determine the range of each partition box
    based on the distance list, supporting proportional expansion.
    Args:
    ply_path: Path to the point cloud file
    x_distances: List of distances in the x direction
    y_distances: List of distances in the y direction
    z_distances: List of distances in the z direction
    expand_ratio: Expansion ratio
    Returns:
    dict: A dictionary containing the range of each partition, in the format {'str(i)':
    [x_min, y_min, z_min, x_max, y_max, z_max, ...]}
    """
    pcd = o3d.io.read_point_cloud(ply_path)
    points = np.asarray(pcd.points)
    x_min, y_min, z_min = np.min(points, axis=0)
    x_max, y_max, z_max = np.max(points, axis=0)
    print(f"point cloud range: X[{x_min:.2f}, {x_max:.2f}], Y[{y_min:.2f}, {y_max:.2f}], Z[{z_min:.2f}, {z_max:.2f}]")

    x_cumulative = [x_min]
    y_cumulative = [y_min]
    z_cumulative = [z_min]
    for dist in x_distances:
        x_cumulative.append(x_cumulative[-1] + dist)
    for dist in y_distances:
        y_cumulative.append(y_cumulative[-1] + dist)
    for dist in z_distances:
        z_cumulative.append(z_cumulative[-1] + dist)
    print(f"X-direction segmentation point: {len(x_cumulative)-1}, "
            f"Y-direction segmentation point {len(y_cumulative)-1}, "
            f"Z-direction segmentation point {len(z_cumulative)-1}")

    partition_dict = {}
    partition_idx = 0
    for i in range(len(x_cumulative) - 1):
        for j in range(len(y_cumulative) - 1):
            for k in range(len(z_cumulative) - 1):
                orig_x_min = x_cumulative[i]
                orig_x_max = x_cumulative[i + 1]
                orig_y_min = y_cumulative[j]
                orig_y_max = y_cumulative[j + 1]
                orig_z_min = z_cumulative[k]
                orig_z_max = z_cumulative[k + 1]

                # Calculate the extended amount
                x_len = orig_x_max - orig_x_min
                y_len = orig_y_max - orig_y_min
                z_len = orig_z_max - orig_z_min
                x_expand = x_len * expand_ratio
                y_expand = y_len * expand_ratio
                z_expand = z_len * expand_ratio
                curr_x_min = orig_x_min - x_expand
                curr_x_max = orig_x_max + x_expand
                curr_y_min = orig_y_min - y_expand
                curr_y_max = orig_y_max + y_expand
                curr_z_min = orig_z_min - z_expand
                curr_z_max = orig_z_max + z_expand

                # Add to dictionary
                partition_dict[str(partition_idx)] = [
                    orig_x_min, orig_y_min, orig_z_min,
                    orig_x_max, orig_y_max, orig_z_max,
                    curr_x_min, curr_y_min, curr_z_min,
                    curr_x_max, curr_y_max, curr_z_max]
                partition_idx += 1
    return partition_dict

if __name__ == '__main__':
    pass



