import os.path
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import os
from plyfile import PlyData, PlyElement

def calculate_block_ranges(gps_array, x_blocks, y_blocks, expand_ratio=0.0):
    """
    Calculate the range of each block based on the specified number of blocks on the x-axis and y-axis
    Parameters:
    gps_array: Array of GPS coordinates, shape (N, 2) or (N, 3)
    x_blocks: Number of blocks on the x-axis
    y_blocks: Number of blocks on the y-axis
    Returns:
    block_ranges: Range of each block [[x_min, x_max, y_min, y_max], ...]
    """
    x_min, x_max = np.min(gps_array[:, 0]), np.max(gps_array[:, 0])
    y_min, y_max = np.min(gps_array[:, 1]), np.max(gps_array[:, 1])
    if expand_ratio:
        x_pad = (x_max - x_min) * expand_ratio * 0.5
        y_pad = (y_max - y_min) * expand_ratio * 0.5
        x_min -= x_pad
        x_max += x_pad
        y_min -= y_pad
        y_max += y_pad

    x_block_size = (x_max - x_min) / x_blocks
    y_block_size = (y_max - y_min) / y_blocks

    # Generate the range of each block
    block_ranges = []
    for i in range(x_blocks):
        for j in range(y_blocks):
            x_start = x_min + i * x_block_size
            x_end = x_min + (i + 1) * x_block_size
            y_start = y_min + j * y_block_size
            y_end = y_min + (j + 1) * y_block_size
            block_ranges.append([x_start, x_end, y_start, y_end])
    return block_ranges

def find_points_in_block_new_format(gps_array, block_range, data):
    """
    Find points in a block based on the specified block range and new data format
    Parameters:
    gps_array: Array of GPS coordinates
    block_range: Range of the block [x_min, x_max, y_min, y_max]
    data: Original data dictionary (new format)
    Returns:
    points_in_block: Points in the block, format consistent with the original npy file
    """
    x_min, x_max, y_min, y_max = block_range
    # Initialize the result dictionary
    points_in_block = {}

    # Iterate through the new format data structure
    for height, height_data in data.items():
        for strip_idx, strip_data in height_data.items():
            for photo_idx, coord in strip_data.items():
                x, y = coord[0], coord[1]  # Assume coord is in list format [x, y, z] or [x, y]

                # Check if the point is within the block range
                if x_min <= x <= x_max and y_min <= y <= y_max:
                    #  Construct the result according to the original npy dictionary format:
                    #  {height: {strip_idx: {photo_idx: coord}}}
                    if height not in points_in_block:
                        points_in_block[height] = {}
                    if strip_idx not in points_in_block[height]:
                        points_in_block[height][strip_idx] = {}
                    # Add the point to the result dictionary
                    points_in_block[height][strip_idx][photo_idx] = coord
    return points_in_block

def visualize_block_with_points(block_index, block_range, points_in_block, all_data_points=None):
    """
    Draw a visualization of a single partition
    Parameters:
    block_index: Partition index
    block_range: Partition range [x_min, x_max, y_min, y_max]
    points_in_block: Point information within the partition, in the format {height: {strip_idx: {photo_idx: coord}}}
    all_data_points: All data points, used to determine the overall display range
    """
    x_min, x_max, y_min, y_max = block_range
    fig, ax = plt.subplots(figsize=(20, 16))
    #Use the overall range if all data points are provided; otherwise, use the current partition range.
    if all_data_points is not None:
        all_x_coords = [coord[0] for coord_list in all_data_points.values()
                        for strip_dict in coord_list.values()
                        for coord in strip_dict.values()]
        all_y_coords = [coord[1] for coord_list in all_data_points.values()
                        for strip_dict in coord_list.values()
                        for coord in strip_dict.values()]

        global_x_min, global_x_max = min(all_x_coords), max(all_x_coords)
        global_y_min, global_y_max = min(all_y_coords), max(all_y_coords)
    else:
        # Get the range of the current partition from points_in_block
        x_coords_current = []
        y_coords_current = []
        for height, height_data in points_in_block.items():
            for strip_idx, strip_data in height_data.items():
                for photo_idx, coord in strip_data.items():
                    x_coords_current.append(coord[0])
                    y_coords_current.append(coord[1])
        if x_coords_current:
            global_x_min, global_x_max = min(x_coords_current), max(x_coords_current)
            global_y_min, global_y_max = min(y_coords_current), max(y_coords_current)
        else:
            #If there are no points in the current partition, use block_range
            global_x_min, global_x_max = x_min, x_max
            global_y_min, global_y_max = y_min, y_max

    # Draw the boundary of the current partition
    rectangle = plt.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                              fill=False, edgecolor='red', linewidth=2, label='Block Boundary')
    ax.add_patch(rectangle)

    # Draw all data points (in light gray) if provided
    if all_data_points is not None:
        all_x_coords = []
        all_y_coords = []
        for height, height_data in all_data_points.items():
            for strip_idx, strip_data in height_data.items():
                for photo_idx, coord in strip_data.items():
                    all_x_coords.append(coord[0])
                    all_y_coords.append(coord[1])
        ax.scatter(all_x_coords, all_y_coords, c='lightgray', s=20, alpha=0.3, label='All Points')

    # Draw points in the current partition (in dark blue) if any
    if points_in_block:
        # Extract coordinate and label information from the nested dictionary
        x_coords = []
        y_coords = []
        labels = []
        for height, height_data in points_in_block.items():
            for strip_idx, strip_data in height_data.items():
                for photo_idx, coord in strip_data.items():
                    x_coords.append(coord[0])
                    y_coords.append(coord[1])
                    labels.append(f"{height}-{strip_idx}-{photo_idx}")
        # Draw points in the current partition (in dark blue) if any
        scatter = ax.scatter(x_coords, y_coords, c='blue', s=50, alpha=0.7, label='Points in Block')
        # Add text labels (strip index and photo index) to each point
        for i, (x, y, label) in enumerate(zip(x_coords, y_coords, labels)):
            ax.annotate(label, (x, y),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=8, ha='left', va='bottom',
                        bbox=dict(boxstyle='round,pad=0.2', fc='yellow', alpha=0.7))

    x_margin = (global_x_max - global_x_min) * 0.05
    y_margin = (global_y_max - global_y_min) * 0.05

    ax.set_xlim(global_x_min - x_margin, global_x_max + x_margin)
    ax.set_ylim(global_y_min - y_margin, global_y_max + y_margin)
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    ax.set_title(f'Block {block_index} Visualization\nRange: X[{x_min:.6f}, {x_max:.6f}], Y[{y_min:.6f}, {y_max:.6f}]')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend()
    plt.tight_layout()
    plt.show()

def visualize_all_blocks_with_points_new_format(data, ranges, gps_array):
    """
    Visualization function for the new dictionary format
    """
    fig, ax = plt.subplots(figsize=(30, 24))

    all_points = []
    point_labels = []
    # Extract all points from the new dictionary format
    for height, height_data in data.items():
        for strip_idx, strip_data in height_data.items():
            for photo_idx, coord in strip_data.items():
                all_points.append(coord)
                # Create labels: height-strip index-photo index
                label = f"{height}-{strip_idx}-{photo_idx}"
                point_labels.append(label)
    all_points = np.array(all_points)
    ax.scatter(all_points[:, 0], all_points[:, 1], c='blue', s=30, alpha=0.7, label='All Points')
    # Add text labels (height-strip index-photo index) to each point
    for i, (coord, label) in enumerate(zip(all_points, point_labels)):
        ax.annotate(label, (coord[0], coord[1]),
                    xytext=(3, 3), textcoords='offset points',
                    fontsize=8, ha='left', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.2', fc='yellow', alpha=0.6))
    # Draw all block boundaries
    colors = np.random.rand(len(ranges), 4)
    for i, block_range in enumerate(ranges):
        x_min, x_max, y_min, y_max = block_range
        #Draw block boundary rectangle
        rectangle = plt.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                                  fill=False, edgecolor=colors[i], linewidth=4,
                                  label=f'Block {i}')
        ax.add_patch(rectangle)

        # Label the block number at the center of the block
        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        ax.text(center_x, center_y, f'B{i}',
                horizontalalignment='center', verticalalignment='center',
                fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=colors[i], alpha=0.5))

    x_min_global = np.min(all_points[:, 0])
    x_max_global = np.max(all_points[:, 0])
    y_min_global = np.min(all_points[:, 1])
    y_max_global = np.max(all_points[:, 1])
    margin_x = (x_max_global - x_min_global) * 0.05
    margin_y = (y_max_global - y_min_global) * 0.05
    ax.set_xlim(x_min_global - margin_x, x_max_global + margin_x)
    ax.set_ylim(y_min_global - margin_y, y_max_global + margin_y)
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    ax.set_title('All Blocks Visualization\nWith Point Labels (Strip-Index)')
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

def expand_strip_photos_new_format(data, strip_idx, min_photo, max_photo, extension_num):
    """
    Extension function for the new dictionary format
    Parameters:
    data: Original data dictionary (new format)
    strip_idx: Strip index
    min_photo: Current minimum photo number
    max_photo: Current maximum photo number
    extension_num: Number of along-track extension numbers
    Returns:
    expanded_photos: List of expanded photos
    """
    expanded_photos = set()
    for height, height_data in data.items():
        for current_strip_idx, strip_data in height_data.items():
            if current_strip_idx == strip_idx:
                for photo_idx, coord in strip_data.items():
                    if min_photo <= int(photo_idx) <= max_photo:
                        expanded_photos.add(int(photo_idx))
    # Expand Scope: Expand Upward
    for ext in range(1, extension_num + 1):
        target_photo = max_photo + ext
        for height, height_data in data.items():
            for current_strip_idx, strip_data in height_data.items():
                if current_strip_idx == strip_idx:
                    if str(target_photo) in strip_data:
                        expanded_photos.add(target_photo)
                        break
    # Extend range: expand downward
    for ext in range(1, extension_num + 1):
        target_photo = min_photo - ext
        for height, height_data in data.items():
            for current_strip_idx, strip_data in height_data.items():
                if current_strip_idx == strip_idx:
                    if str(target_photo) in strip_data:
                        expanded_photos.add(target_photo)
                        break
    return sorted(list(expanded_photos))

def save_block_coordinates_as_npy(points_in_block, block_idx, output_dir):
    """
    Save the coordinate points in the block as an npy file
    Parameters:
    points_in_block: The point information within the block,\
     in the format {height: {strip_idx: {photo_idx: coord}}}
    block_idx: Block index
    output_dir: Path to the output directory
    """
    os.makedirs(output_dir, exist_ok=True)
    # Convert points_in_block to numpy array format for saving
    # Preserve the original dictionary structure
    coordinates_dict = {}
    for height, height_data in points_in_block.items():
        coordinates_dict[height] = {}
        for strip_idx, strip_data in height_data.items():
            coordinates_dict[height][strip_idx] = {}
            for photo_idx, coord in strip_data.items():
                coordinates_dict[height][strip_idx][photo_idx] = coord
    output_file = os.path.join(output_dir, f'block_{block_idx}.npy')
    np.save(output_file, coordinates_dict)
    print(f"block {block_idx} the coordinate point has been saved to: {output_file}")
    return output_file

def split_ply_point_cloud_by_range(ply_file_path, block_range, output_dir, block_idx,
                                   expand_ratio=0.0, pointcloud_coord_scale=1.0):
    """
    Segment the PLY point cloud according to the specified range and save it
    Parameters:
    ply_file_path: Path of the PLY file
    block_range: Segmentation range [x_min, x_max, y_min, y_max]
    output_dir: Output directory
    block_idx: Block index
    """
    os.makedirs(output_dir, exist_ok=True)
    plydata = PlyData.read(ply_file_path)
    vertex = plydata['vertex']
    x = np.array(vertex['x']) * pointcloud_coord_scale
    y = np.array(vertex['y']) * pointcloud_coord_scale
    if 'z' in vertex:
        z = np.array(vertex['z']) * pointcloud_coord_scale
    else:
        z = np.zeros_like(x)
    has_color = ('red' in vertex and 'green' in vertex and 'blue' in vertex) or \
                ('r' in vertex and 'g' in vertex and 'b' in vertex)

    # Application Scope Filtering
    x_min, x_max, y_min, y_max = block_range
    if expand_ratio:
        x_pad = (x_max - x_min) * expand_ratio * 0.5
        y_pad = (y_max - y_min) * expand_ratio * 0.5
        x_min -= x_pad
        x_max += x_pad
        y_min -= y_pad
        y_max += y_pad
    mask = (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)
    # Filtering of Points within the Application Scope
    filtered_indices = np.where(mask)[0]
    if len(filtered_indices) == 0:
        print(f"block {block_idx}: no points found that meet the conditions")
        return None

    new_vertex_data = []
    #Add coordinate information
    coords_dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]
    temp_coords = np.empty(len(filtered_indices), dtype=coords_dtype)
    temp_coords['x'] = x[mask]
    temp_coords['y'] = y[mask]
    temp_coords['z'] = z[mask]

    # If there is color information, it also needs to be filtered.
    if has_color:
        if 'red' in vertex:  # Standard PLY format
            red = np.array(vertex['red'])[mask]
            green = np.array(vertex['green'])[mask]
            blue = np.array(vertex['blue'])[mask]
            coords_dtype.extend([('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
        else:  #Abbreviated format
            red = np.array(vertex['r'])[mask]
            green = np.array(vertex['g'])[mask]
            blue = np.array(vertex['b'])[mask]
            coords_dtype.extend([('r', 'u1'), ('g', 'u1'), ('b', 'u1')])

        # Create complete vertex data
        new_vertex_data = np.empty(len(filtered_indices), dtype=coords_dtype)
        new_vertex_data['x'] = x[mask]
        new_vertex_data['y'] = y[mask]
        new_vertex_data['z'] = z[mask]
        if 'red' in vertex:
            new_vertex_data['red'] = red
            new_vertex_data['green'] = green
            new_vertex_data['blue'] = blue
        else:
            new_vertex_data['r'] = red
            new_vertex_data['g'] = green
            new_vertex_data['b'] = blue
    else:
        new_vertex_data = temp_coords

    # Create a new PLY element
    new_vertex_element = PlyElement.describe(new_vertex_data, 'vertex')
    # Create new PLY data
    new_plydata = PlyData([new_vertex_element])
    # Save the split PLY file
    output_file = os.path.join(output_dir, f'block_{block_idx}.ply')
    new_plydata.write(output_file)
    print(f"block {block_idx}: saved {len(filtered_indices)} points to {output_file}")
    return output_file

def split(data, x_blocks, y_blocks,images_index_expend, flight_path_expend,output_dir,root,
          ply_file_path=None, visualize=True, range_expand_ratio=0.0, pointcloud_coord_scale=1.0):
    gps = []
    # Extract all GPS points
    for height, height_data in data.items():
        for strip_idx, strip_data in height_data.items():
            for photo_idx, coord in strip_data.items():
                gps.append(coord)
    print(f"GPS points total number : {len(gps)}")
    gps_array = np.array(gps)
    # Calculate the range of each block
    ranges = calculate_block_ranges(gps_array, x_blocks, y_blocks, expand_ratio=range_expand_ratio)
    # Draw a global visualization of all blocks and points
    if visualize:
        visualize_all_blocks_with_points_new_format(data, ranges, gps_array)
    # Process and visualize each partition
    for block_idx, block_range in enumerate(ranges):
        # Find all points in the current partition
        points_in_block = find_points_in_block_new_format(gps_array, block_range, data)
        num=0
        for key,value in points_in_block.items():
            for key2,value2 in value.items():
                for key3,value3 in value2.items():
                    num+=1
        print(f"block {block_idx} number of camera points before expansion: {num}")
        if num == 0:
            print(f"block {block_idx}: skip empty camera block")
            continue

        for key,value in points_in_block.items():
            for key2,value2 in value.items():
                img_min_index = min(value[key2].keys())
                img_max_index = max(value[key2].keys())
                for i in range(1,images_index_expend+1):
                    if img_max_index+i>max(data[key][key2].keys()):
                        pass
                    else:
                        value[key2][img_max_index+i]=data[key][key2][img_max_index+i]

                    if img_min_index-i<min(data[key][key2].keys()):
                        pass
                    else:
                        value[key2][img_min_index-i]=data[key][key2][img_min_index-i]

            flight_path_min_index = min( points_in_block[key].keys())
            flight_path_max_index = max( points_in_block[key].keys())
            for i in range(1, flight_path_expend + 1):
                if flight_path_max_index + i > max(data[key].keys()):
                    pass
                else:
                    points_in_block[key][flight_path_max_index + i] = {}
                    for j in range(min(points_in_block[key][flight_path_max_index].keys()),
                                   max(points_in_block[key][flight_path_max_index].keys())+1):
                        if j in data[key][flight_path_max_index + i]:
                            points_in_block[key][flight_path_max_index + i][j] =data[key][flight_path_max_index + i][j]

                if flight_path_min_index - i < min(data[key].keys()):
                    pass
                else:
                    points_in_block[key][flight_path_min_index - i] = {}
                    for j in range(min(points_in_block[key][flight_path_min_index].keys()),
                                   max(points_in_block[key][flight_path_min_index].keys())+1):
                        if j in data[key][flight_path_min_index - i]:
                            points_in_block[key][flight_path_min_index - i][j] =data[key][flight_path_min_index - i][j]

        num2=0
        for key,value in points_in_block.items():
            for key2,value2 in value.items():
                for key3,value3 in value2.items():
                    num2+=1
        print(f"block {block_idx} number of camera points after expansion: {num2}")
        point_cloud_output_dir = os.path.join(output_dir, 'partition', 'pointcloud')
        if ply_file_path and os.path.exists(ply_file_path):
            split_ply_point_cloud_by_range(
                ply_file_path=ply_file_path,
                block_range=block_range,
                output_dir=point_cloud_output_dir,
                block_idx=block_idx,
                expand_ratio=range_expand_ratio,
                pointcloud_coord_scale=pointcloud_coord_scale
            )
        else:
            print(f"block {block_idx}: skip point cloud split because no source point cloud was provided")
        if visualize:
            visualize_block_with_points(block_idx, block_range, points_in_block,all_data_points=data)
        #Save the current chunk's coordinates to an npy file
        output_path=os.path.join(output_dir, r'partition\npy')
        os.makedirs(output_dir, exist_ok=True)
        save_block_coordinates_as_npy(points_in_block, block_idx, output_path)

if __name__ == '__main__':
    """
    Select strip expansion zones based on the flight strip number and image number of each picture, \
    and the number of forward and sideways expansions, and visualize them.
    """
    pass
    # root=r"<DATA_ROOT>/flight_path/1.0"
    # npy_file_path = root + "\indexed_flight_paths.npy"
    # data = np.load(npy_file_path, allow_pickle=True)
    # x_blocks = 3
    # y_blocks = 3
    # split(data, x_blocks, y_blocks,images_index_expend=4, flight_path_expend=4,\
    #      output_dir=root,root=root)


