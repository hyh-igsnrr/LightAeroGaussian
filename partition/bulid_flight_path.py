import json
import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN

def read_position_data(json_file_path):
    """
    Read JSON file and extract location data
    """
    with open(json_file_path, 'r') as f:
        json_data = json.load(f)
    position_list = set()
    # Traverse all frames
    for i in range(len(json_data["frames"])):
        frame = json_data["frames"][i]
        c2w_numpy = np.array(frame["transform_matrix"])
        position = (c2w_numpy[0, 3], c2w_numpy[1, 3], c2w_numpy[2, 3])
        position_list.add(position)

    # if 0:#Count points that appear at least four times
    #     with open(json_file_path, 'r') as f:
    #         json_data = json.load(f)
    #     position_counts = {}  # key: position tuple, value: count
    #     # Traverse all frames to count positions
    #     for i in range(len(json_data["frames"])):
    #         frame = json_data["frames"][i]
    #         c2w_numpy = np.array(frame["transform_matrix"])
    #         # Extract position coordinates
    #         position = (c2w_numpy[0, 3], c2w_numpy[1, 3], c2w_numpy[2, 3])
    #         # Count occurrences of each position
    #         if position in position_counts:
    #             position_counts[position] += 1
    #         else:
    #             position_counts[position] = 1
    #     # Calculate statistics
    #     total_positions = len(json_data["frames"])
    #     unique_positions = len(position_counts)
    #     duplicate_count = total_positions - unique_positions
    #
    #     print(f"total positions: {total_positions}")
    #     print(f"unique positions: {unique_positions}")
    #     print(f"duplicate positions: {duplicate_count}")
    #
    #     # Optional: Print positions that appear more than once (optional)
    #     print("\npositions that appear at least four times:")
    #     for pos, count in position_counts.items():
    #         if count ==3:
    #             print(f"position {pos}: has {count} ")
    #         if count ==2:
    #             print(f"position {pos}: has {count} ")
    #         if count ==1:
    #             print(f"position {pos}: has {count} ")
    return np.array(list(position_list))

def divide_flight_strips(position_array, flight_axis='y', tolerance=0.5, eps=None, min_samples=20):
    """
    Flight Corridor Detection Algorithm Based on DBSCAN Clustering
    Parameters:
    position_array: Array of positions, shaped (N, 3)
    flight_axis: Main flight direction axis, 'x', 'y', or 'z', default is 'y'
    tolerance: Distance tolerance from points to the line (used to adjust DBSCAN's eps parameter)
    eps: DBSCAN's eps parameter, automatically calculated if not set
    min_samples: Minimum number of samples for DBSCAN, default is 2
    Returns:
    strip_labels: Flight strip label for each point
    sorted_indices: Indices of points sorted along the flight direction
    """
    # Determine the index of the axis
    axis_indices = {'x': 0, 'y': 1, 'z': 2}
    if flight_axis not in axis_indices:
        raise ValueError("axis must be 'x', 'y'or 'z'")
    flight_axis_idx = axis_indices[flight_axis]

    # Sort points along the flight axis
    sorted_indices = np.argsort(position_array[:, flight_axis_idx])
    sorted_positions = position_array[sorted_indices]
    n_points = len(position_array)

    # calculate eps if not set
    if eps is None:
        # Estimate eps based on tolerance, considering the three-dimensional space
        # Tolerance can be used as the threshold perpendicular to the flight direction
        eps = tolerance * 2.0
    # DBSCAN
    clustering = DBSCAN(eps=eps, min_samples=min_samples)
    strip_labels_raw = clustering.fit_predict(position_array)

    # DBSCAN will mark noise points as -1, and we need to reprocess these points
    # For noise points, they can be assigned to the nearest cluster or form a separate flight strip
    noise_mask = strip_labels_raw == -1
    if np.any(noise_mask):
        noise_points = position_array[noise_mask]
        non_noise_points = position_array[~noise_mask]
        non_noise_labels = strip_labels_raw[~noise_mask]

        # Find the nearest cluster for the noise point
        for i, noise_point in enumerate(noise_points):
            noise_idx = np.where(noise_mask)[0][i]
            if len(non_noise_points) > 0:
                # Calculate the minimum distance from noise points to all non-noise points
                distances = np.linalg.norm(non_noise_points - noise_point, axis=1)
                closest_non_noise_idx = np.argmin(distances)
                closest_label = non_noise_labels[closest_non_noise_idx]
                strip_labels_raw[noise_idx] = closest_label
            else:
                # If there are no non-noise points, assign all points to the same strip
                strip_labels_raw[noise_idx] = max(strip_labels_raw) + 1

    # Map the labels back to the original sorted order
    strip_labels = np.zeros(n_points, dtype=int)
    for i, idx in enumerate(sorted_indices):
        strip_labels[i] = strip_labels_raw[idx]

    # Renumber the labels so that they are consecutive and start from 0
    unique_labels = np.unique(strip_labels)
    label_mapping = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
    strip_labels = np.array([label_mapping[label] for label in strip_labels])

    return strip_labels, sorted_indices

def create_height_layered_dict(position_array, axis,tolerance=0.1):
    """
    Build a height layer dictionary, remove duplicate z-axis values within the tolerance range,
    and classify points into height layers.
    Parameters:
    position_array: position array, shape (N, 3), containing (x, y, z) coordinates
    axis: axis for height layer division, 'x', 'y', or 'z'
    tolerance: height tolerance value, used to determine if two heights belong to the same layer
    Returns:
    height_dict: A dictionary where the key is the height reference value,
    and the value is a list of all point coordinates in that height layer.
    """
    height_dict = {}

    for point in position_array:
        x, y, z = point
        combine_axis={
            'x':x,
            'y':y,
            'z':z
        }
        # Find a matching height layer within the tolerance range
        matched_height = None
        for existing_height in height_dict.keys():
            if abs(existing_height - combine_axis[axis]) <= tolerance:
                matched_height = existing_height
                break

        # If a matching height layer is found, add it to that layer; otherwise, create a new layer.
        if matched_height is not None:
            height_dict[matched_height].append(point)
        else:
            height_dict[combine_axis[axis]] = [point]

    return height_dict


def analyze_height_layers(position_array, axis,tolerance=0.1):
    """
    Analyze height layers and print statistical information
    Parameters:
    position_array: position array
    tolerance: height tolerance value
    """
    height_dict = create_height_layered_dict(position_array, axis,tolerance=tolerance)
    print(f"find {len(height_dict)} Different layers:")
    for height, points in height_dict.items():
        print(f"  layer {height:.3f}: {len(points)} points")
    return height_dict

def main(position_array, output_base_dir):
    os.makedirs(output_base_dir, exist_ok=True)
    strip_labels, sorted_indices = divide_flight_strips(
        position_array,
        flight_axis='y',  # flight direction
        tolerance=0.16
    )
    n_strips = len(np.unique(strip_labels))
    print(f"divide into {n_strips} strips")
    for i in range(n_strips):
        count = np.sum(strip_labels == i)
        print(f"strip {i}: {count} points")

    result = {
        'original_positions': position_array.tolist(),
        'strip_labels': strip_labels.tolist(),
        'n_strips': int(n_strips)
    }

    result_file = os.path.join(output_base_dir, 'flight_path_analysis.json')
    with open(result_file, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"save to  {result_file}")

def read_excel(xls_path, possible_cols):
    """
    Read position data from an Excel file
    Parameters:
    xls_path: Path to the Excel file, should contain columns for X, Y, Z coordinates
    Returns:
    position_array: Array of positions, shape (N, 3), containing (x, y, z) coordinates
    """
    import pandas as pd
    df = pd.read_excel(xls_path)
    # Check if there is a standard coordinate column name
    possible_x_cols,possible_y_cols,possible_z_cols=possible_cols
    # Find X coordinate column
    x_col = None
    for col in possible_x_cols:
        if col in df.columns:
            x_col = col
            break
    if x_col is None:
        # If the standard column name is not found, assume the first column is the X coordinate
        x_col = df.columns[0]
        print(f"Warning: Standard X coordinate column name not found,\
         using the first column '{x_col}' as the X coordinate")

    # Find Y coordinate column
    y_col = None
    for col in possible_y_cols:
        if col in df.columns:
            y_col = col
            break
    if y_col is None:
        # If the standard column name is not found, assume the second column is the Y coordinate
        y_col = df.columns[1] if len(df.columns) > 1 else x_col
        print(f"Warning: Standard Y coordinate column name not found,\
         using the second column '{y_col}' as the Y coordinate")

    # Find Z coordinate column
    z_col = None
    for col in possible_z_cols:
        if col in df.columns:
            z_col = col
            break
    if z_col is None:
        # If the standard column name is not found, assume the third column is the Z coordinate,
        # if there is no third column, set it to 0
        if len(df.columns) > 2:
            z_col = df.columns[2]
            print(f"Warning: Standard Z coordinate column name not found,\
             using the third column '{z_col}' as the Z coordinate")
        else:
            # If there is no Z column, create a Z column with all zeros
            print("Warning: No Z coordinate column found,\
             setting Z coordinate to 0")
            df['Z_temp'] = 0.0
            z_col = 'Z_temp'

    # Extract coordinate data
    x_coords = df[x_col].values.astype(float)
    y_coords = df[y_col].values.astype(float)
    z_coords = df[z_col].values.astype(float)

    # Combine into position array
    position_list = []
    for x, y, z in zip(x_coords, y_coords, z_coords):
        position_list.append((x, y, z))

    return np.array(position_list)

def sort_and_index_flight_paths(height_dict, primary_axis='x', secondary_axis='y'):
    """
    Reorganize and index flight paths in height layers based on primary and secondary axes.
    Parameters:
    height_dict: Dictionary where keys are height reference values and values are lists of point coordinates at that height
    primary_axis: Primary sorting axis (strip sorting), default is 'x'
    secondary_axis: Secondary sorting axis (slice sorting), default is 'y'
    Returns:
    indexed_dict: Dictionary where keys are height layers and values are lists of tuples (coordinate, strip_index, slice_index)
                 Format: {height_layer: [(coordinate, strip_index, slice_index), ...]}
    """
    axis_map = {'x': 0, 'y': 1, 'z': 2}
    if primary_axis not in axis_map or secondary_axis not in axis_map:
        raise ValueError("Axis parameters must be 'x', 'y', or 'z'")
    primary_idx = axis_map[primary_axis]
    secondary_idx = axis_map[secondary_axis]
    indexed_dict = {}
    # Get height layers and sort them
    sorted_heights = sorted(height_dict.keys())
    # Process each height layer
    for height in sorted_heights:
        points = height_dict[height]
        # First sort all points by primary axis
        sorted_by_primary = sorted(points, key=lambda p: p[primary_idx])
        # Split points into strips based on primary axis values (can use tolerance to determine strip)
        # Here we assume points in the same strip have close primary axis values
        strip_groups = []
        current_strip = [sorted_by_primary[0]]
        # Split points into strips based on primary axis values (can use tolerance to determine strip)
        # Here we assume points in the same strip have close primary axis values
        for i in range(1, len(sorted_by_primary)):
            prev_point = sorted_by_primary[i - 1]
            curr_point = sorted_by_primary[i]

            # If the distance between current point and previous point is larger than the threshold,
            # consider it as a new strip
            if abs(curr_point[primary_idx] - prev_point[primary_idx]) > 0.05:  # Adjustable threshold
                strip_groups.append(current_strip)
                current_strip = [curr_point]
            else:
                current_strip.append(curr_point)
        strip_groups.append(current_strip)

        # For each strip, sort points by secondary axis and assign slice indices
        indexed_points = []
        for strip_idx, strip_points in enumerate(strip_groups):
            # Sort points in the strip by secondary axis
            sorted_in_strip = sorted(strip_points, key=lambda p: p[secondary_idx])
            # Assign slice indices to points in the strip
            for photo_idx, point in enumerate(sorted_in_strip):
                indexed_points.append([point, strip_idx, photo_idx])
        indexed_dict[height] = indexed_points

    return indexed_dict

def print_indexed_results(indexed_dict,flag):
    if flag:
        for height, indexed_points in indexed_dict.items():
            print(f"\nheight {height}:")
            for point, strip_idx, photo_idx in indexed_points:
                print(f"  position{point}, strip_index:{strip_idx}, photo_index:{photo_idx}")


def get_sorted_points_by_indices(indexed_dict):
    """
    Get the list of points sorted by index
    Returns:
    sorted_points: List of points sorted by (swath index, strip index)
    """
    all_points = []
    for height, indexed_points in indexed_dict.items():
        for point, strip_idx, photo_idx in indexed_points:
            all_points.append((point, strip_idx, photo_idx))
    # Sort points first by strip index, then by photo index
    sorted_points = sorted(all_points, key=lambda x: (x[1], x[2]))
    return sorted_points

def visualize_indexed_height_layers(indexed_dict):
    """
Visualize highly hierarchical results with indexed markers
Parameters:
indexed_dict: A dictionary containing index information, formatted as {height_layer:\
[(coordinates, flight line index, flight strip index), ...]}
    """
    # Calculate the total number of strips
    total_strips = 0
    for height, indexed_points in indexed_dict.items():
        if indexed_points:
            max_strip_idx = max(point_data[1] for point_data in indexed_points)
            total_strips = max(total_strips, max_strip_idx + 1)

    # Assign random colors to each strip
    colors = np.random.rand(total_strips, 4)  # RGBA format random colors
    fig = plt.figure(figsize=(60, 20))
    # 3D scatter plot
    ax_3d = fig.add_subplot(131, projection='3d')
    for height, indexed_points in indexed_dict.items():
        for point_data in indexed_points:
            point, strip_idx, photo_idx = point_data
            ax_3d.scatter(point[0], point[1], point[2],
                          c=[colors[strip_idx]],
                          label=f'Strip: {strip_idx}' if strip_idx == 0 and height == list(indexed_dict.keys())[
                              0] else "",
                          s=150, alpha=0.7)
            #Mark the index at each point
            ax_3d.text(point[0], point[1], point[2],
                       f'{strip_idx}-{photo_idx}',
                       fontsize=15, ha='center', va='center')
    ax_3d.set_xlabel('X')
    ax_3d.set_ylabel('Y')
    ax_3d.set_zlabel('Z')
    ax_3d.set_title('3D Height Layers with Index Labels')

    #X-Y plane projection
    ax_xy = fig.add_subplot(132)
    for height, indexed_points in indexed_dict.items():
        for point_data in indexed_points:
            point, strip_idx, photo_idx = point_data
            ax_xy.scatter(point[0], point[1],
                          c=[colors[strip_idx]],
                          s=100, alpha=0.7)
            # Mark the index at each point
            ax_xy.text(point[0], point[1],
                       f'{strip_idx}-{photo_idx}',
                       fontsize=15, ha='center', va='center')
    ax_xy.set_xlabel('X')
    ax_xy.set_ylabel('Y')
    ax_xy.set_title('XY Projection with Strip Colors')
    # ax_xy.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

def save_indexed_result_to_json(indexed_dict, output_file_path):
    """
    Save indexed_result as a JSON file
    Parameters:
    indexed_dict: A dictionary containing the index information
    output_file_path: The path of the output file
    """
    serializable_dict = {}
    for height, info in indexed_dict.items():
        # Convert the data of each point into list format
        serializable_dict[height]={}
        for flight_index, indexed_points in info.items():
            for point_data in indexed_points:
                point, strip_idx, photo_idx = point_data
                try:
                    serializable_dict[height][strip_idx][photo_idx] = point
                except:
                    serializable_dict[height][strip_idx] = {}
                    serializable_dict[height][strip_idx][photo_idx] = point

    import pickle
    with open(output_file_path, 'wb') as f:
        pickle.dump(serializable_dict, f)
    print(f"dict save to  {output_file_path}")
    print(f"result save to {output_file_path}")


if __name__ == '__main__':
    """    
    Label each flight strip with the flight strip number, 
    and label each point with the flight strip number-image number.
    """
    pass


