import os
import json
import argparse
import yaml
from partition import bulid_flight_path
from partition import split_by_position
from partition import generate_json
import numpy as np
import shutil
def main(partition_info):
    #step1 Assign a strip number to each strip, and label each point with "Strip Number-Image Number
    #read config
    root=partition_info["root"]
    json_file_path =partition_info["json_file_path"]
    npy_file_path = partition_info["npy_file_path"]
    primary_secondary_axis=partition_info["primary_secondary_axis"]
    save_result={}
    #read position
    position_array = bulid_flight_path.read_position_data(json_file_path)
    print(f"find {len(position_array)} position")
    height_dict = bulid_flight_path.analyze_height_layers(position_array, axis=partition_info['height_axis'], tolerance=0.1)
    for i in height_dict.keys():
        position_array=np.array(height_dict[i])
        height_dict2 = {i:height_dict[i]}
        # Sort and index the dictionary
        # indexed_result = sort_and_index_flight_paths(height_dict2, primary_axis='x', secondary_axis='y')
        indexed_result = bulid_flight_path.sort_and_index_flight_paths(height_dict2, primary_axis=primary_secondary_axis[i][0],\
                                       secondary_axis=primary_secondary_axis[i][1])
        bulid_flight_path.print_indexed_results(indexed_result,flag=False)
        # Get the sorted list of points.
        sorted_points = bulid_flight_path.get_sorted_points_by_indices(indexed_result)
        # Visualized results with indexes.
        bulid_flight_path.visualize_indexed_height_layers(indexed_result)
        save_result[i]=indexed_result # save indexed_result to JSON file
    bulid_flight_path.save_indexed_result_to_json(save_result, npy_file_path)

    # step2 According to the flight strip number and image quality of each image, and the number of forward and
    # sideways expansions along the flight direction, select the strip expansion partition and visualize it.
    print(partition_info["root"],npy_file_path)
    data = np.load(npy_file_path, allow_pickle=True)
    split_by_position.split(data, partition_info['x_blocks'], partition_info['y_blocks'],\
                            images_index_expend=partition_info['images_index_expend'], flight_path_expend=partition_info['flight_path_expend'],\
                            output_dir= partition_info["root"],root=partition_info["root"])

    #write json file to train
    block_npy_file_root = os.path.join(root, r"partition\npy")
    clip=True
    for i in os.listdir(block_npy_file_root):
        npy_file_path = os.path.join(block_npy_file_root, i)
        output_file_path =os.path.join(root, "partition",os.path.splitext(i)[0],r"transforms_train.json")
        os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
        # Check if the file exists
        if not os.path.exists(json_file_path):
            print(f"error: JSON is not exist - {json_file_path}")
        elif not os.path.exists(npy_file_path):
            print(f"error: NPY is not exist - {npy_file_path}")
        else:
            # Perform filtering operation
            generate_json.extract_and_filter_poses(root,json_file_path, npy_file_path, output_file_path)
            shutil.copy(os.path.join(root, "transforms_test.json"), os.path.join(os.path.dirname(output_file_path),"transforms_test.json"))
            if clip:
                shutil.copy(os.path.join(root, "partition\pointcloud",i.replace(".npy",".ply")), os.path.join(os.path.dirname(output_file_path),"points3d.ply"))
            else:
                shutil.copy(os.path.join(root, "points3d.ply"), os.path.join(os.path.dirname(output_file_path),"points3d.ply"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reconstruction Process of View-based Gaussian Splating.")
    parser.add_argument("--config", "-c", type=str, default="./configs/scene_partition.yaml", help="config filepath")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as yaml_file:
        partition_info = yaml.safe_load(yaml_file)
        print(partition_info)
    main(partition_info)



