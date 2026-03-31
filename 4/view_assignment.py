import os
import argparse
import yaml
import numpy as np
from assignment import json2colmap
from assignment import area_split
from assignment import select_view
from assignment import tool
import shutil
import open3d as o3d

def main(assignment_info):
    data_type=assignment_info["data_type"]
    root = assignment_info["root"]
    output_dir= assignment_info["json2colmap_output_dir"]
    if data_type=='json':
        print("using json data type,convert firstly")
        transforms_json = os.path.join(root,"transforms_train.json")
        os.makedirs(output_dir, exist_ok=True)
        shutil.copyfile(os.path.join(root,"points3d.ply"), os.path.join(output_dir,"points3D.ply"))
        copy_images=assignment_info["copy_images"]
        colmap_path = assignment_info["colmap_path"]
        json2colmap.convert_and_export_txt(transforms_json, root, output_dir,copy_images,colmap_path)

    ply_path = os.path.join(root,r"sparse\0\points3D.ply")
    save_dir = assignment_info["area_split_save_dir"]
    os.makedirs(save_dir, exist_ok=True)
    x_distances = assignment_info["x_repeat_times"] * assignment_info["x_distances"] if assignment_info["x_repeats"] \
        else assignment_info["x_distances"]
    y_distances = assignment_info["y_repeat_times"] * assignment_info["y_distances"] if assignment_info["y_repeats"] \
        else assignment_info["y_distances"]
    z_distances = assignment_info["z_repeat_times"] * assignment_info["z_distances"] if assignment_info["z_repeats"] \
        else assignment_info["z_distances"]
    pcd = o3d.io.read_point_cloud(ply_path)

    partition_boxes = area_split.get_partition_boxes_with_distance_list(
        ply_path,
        x_distances,
        y_distances,
        z_distances,
        expand_ratio=assignment_info["expand_ratio"])
    area_split.visualize_partitioned_grids_with_boxes(pcd, partition_boxes)

    for key, value in partition_boxes.items():
        print(f"block {key}: {value}")
    print("block info:", partition_boxes)

    for key, value in partition_boxes.items():
        name = key
        x_min = value[0];ext_x_min = value[6]
        y_min = value[1];ext_y_min = value[7]
        z_min = value[2];ext_z_min = value[8]
        x_max = value[3];ext_x_max = value[9]
        y_max = value[4];ext_y_max = value[10]
        z_max = value[5];ext_z_max = value[11]
        area_split.main(name, ply_path, save_dir,x_min, y_min, z_min, x_max, y_max, z_max,
             ext_x_min, ext_y_min, ext_z_min, ext_x_max, ext_y_max, ext_z_max)


    ext_path=root+r'\sparse\0\images.txt'
    intri_path=root+r'\sparse\0\cameras.txt'
    images_path = root+r'\images'
    ratio_a = assignment_info["ratio_a"]
    ratio_b = assignment_info["ratio_b"]
    ratio_c = assignment_info["ratio_c"]
    save_proj_image = assignment_info["save_proj_image"]
    ext=tool.read_extrinsics_text(ext_path)
    intri=tool.read_intrinsics_text(intri_path)
    for i in os.listdir(assignment_info["area_split_save_dir"]):
        if i.endswith(".ply"):
            result_path=os.path.join(assignment_info["train_block_save_dir"],i.split(".")[0])
            os.makedirs(result_path, exist_ok=True)
            try:
                os.symlink(src=images_path, dst=os.path.join(result_path, "images"), target_is_directory=True)
            except:
                pass
            pcd_path=os.path.join(assignment_info["area_split_save_dir"], i)
            bbx_path=os.path.join(assignment_info["area_split_save_dir"], i.replace(".ply", ".json"))
            select_view.main(intri_path,ext_path,images_path,pcd_path,ext,intri,result_path,\
                             ratio_a,ratio_b,ratio_c,save_proj_image,bbx_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reconstruction Process of View-based Gaussian Splating.")
    parser.add_argument("--config", "-c", type=str, default="./configs/view_assignment.yaml", help="config filepath")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as yaml_file:
        assignment_info = yaml.safe_load(yaml_file)
        print(assignment_info)
    main(assignment_info)



