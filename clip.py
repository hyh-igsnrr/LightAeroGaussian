import os
import argparse
import yaml
from clip_data import split_gs_by_json_aabb
from clip_data import split_gs_by_ply_aabb
from clip_data import split_gs_by_ply_concave_hull

def main(clip_info):
    root = clip_info["root"]
    if clip_info["clip_type"] == "json_aabb":
        for i in os.listdir(root):
            print("cliping:",i)
            gs_path = os.path.join(root, i, r'result\point_cloud\iteration_{}\point_cloud.ply'.format(clip_info["iteration"]))
            # print(ply_path)
            result_name = clip_info["result_name"]
            # get min/max for each axis
            bbox_path = os.path.join(clip_info["bbox_path"], i+"."+clip_info["bbox_type"])
            # print(bbox_path)
            x_min, y_min, z_min, x_max, y_max, z_max = split_gs_by_json_aabb.parse_bounding_box_from_json(bbox_path)
            split_gs_by_json_aabb.main(gs_path, result_name,os.path.join(root,i),x_min, y_min, z_min, x_max, y_max, z_max)

    if clip_info["clip_type"] == "ply_aabb":
        for i in os.listdir(root):
            print("cliping:",i)
            if os.path.exists(os.path.join(root,i,"points3d.ply")):
                ply_path=os.path.join(root,i,"points3d.ply")
            elif os.path.exists(os.path.join(root,i,"sparse/0/points3D.ply")):
                ply_path=os.path.join(root,i,"sparse/0/points3D.ply")
            else:
                print("no points3d.ply or points3D.ply in",i)
            gs_path = os.path.join(root, i, r'result\point_cloud\iteration_{}\point_cloud.ply'.format(clip_info["iteration"]))
            save_path=os.path.join(root,i)
            split_gs_by_ply_aabb.extract_ply_bounds_and_clip_gs(ply_path, gs_path,save_path, clip_info["result_name"])

    if clip_info["clip_type"] == "ply_concave_hull":
        for i in os.listdir(root):
            print("cliping:", i)
            if os.path.exists(os.path.join(root, i, "points3d.ply")):
                ply_path = os.path.join(root, i, "points3d.ply")
            elif os.path.exists(os.path.join(root, i, "sparse/0/points3D.ply")):
                ply_path = os.path.join(root, i, "sparse/0/points3D.ply")
            else:
                print("no points3d.ply or points3D.ply in",i)
            gs_path = os.path.join(root, i, r'result\point_cloud\iteration_{}\point_cloud.ply'.format(clip_info["iteration"]))
            split_gs_by_ply_concave_hull.process_gs_clipping(
                ply_path=ply_path,
                gs_path=gs_path,
                save_path=os.path.join(root,i),
                result_name=clip_info["result_name"],
                mode=clip_info["mode"],
                alpha=clip_info["alpha"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reconstruction Process of View-based Gaussian Splating.")
    parser.add_argument("--config", "-c", type=str, default="./configs/clip_data.yaml", help="config filepath")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as yaml_file:
        clip_info = yaml.safe_load(yaml_file)
        print(clip_info)
    main(clip_info)



