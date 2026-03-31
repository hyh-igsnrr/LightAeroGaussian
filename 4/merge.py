import os
import numpy as np
from plyfile import PlyData, PlyElement
import pyntcloud
import json
import argparse
import yaml
import shutil

def mkdir_p(folder_path):
    os.makedirs(folder_path, exist_ok=True)
def extract_attributes_from_ply(ply_path: str,ATTRIBUTE_NAMES) -> np.ndarray:
    """
    从单个 PLY 中抽取 supersplat 需要的 62 列属性，返回 float32 numpy 数组 [N,62]
    Extract the 62 column attributes required for supersplat from a single PLY, returning a float32 numpy array [N,62]
    """
    cloud = pyntcloud.PyntCloud.from_file(ply_path)
    pts = cloud.points.values.astype(np.float32)

    means = pts[:, 0:3]              # x,y,z
    normals = np.zeros_like(means)   # nx,ny,nz
    sh0 = pts[:, 6:9]                # f_dc
    shN = pts[:, 9:-8]               # f_rest
    opacities = pts[:, -8:-7]        # opacity
    scales = pts[:, -7:-4]           # scale
    quats = pts[:, -4:]              # rot

    attrs = np.concatenate( (means, normals, sh0, shN, opacities, scales, quats), axis=1 ).astype(np.float32, copy=False)
    if attrs.shape[1] != len(ATTRIBUTE_NAMES):
        raise ValueError(f"{os.path.basename(ply_path)} 列数不匹配，得到 {attrs.shape[1]}，期望 {len(ATTRIBUTE_NAMES)}")
    return attrs

def write_ply(output_path: str, data: np.ndarray,DTYPE_FULL,ATTRIBUTE_NAMES):
    """
    将 [N,62] 的 float32 数组写成 supersplat 可读的 PLY
    Write a [N,62] float32 array as a supersplat-readable PLY
    """
    elements = np.empty(data.shape[0], dtype=DTYPE_FULL)
    for i, name in enumerate(ATTRIBUTE_NAMES):
        elements[name] = data[:, i]
    el = PlyElement.describe(elements, 'vertex')
    PlyData([el], text=False).write(output_path)

def main(merge_info):
    save_path = merge_info["save_path"]
    root = merge_info["root"]
    result_name=merge_info["result_name"]
    os.makedirs(save_path, exist_ok=True)
    sh = merge_info["sh"]

    sh_number=3*(sh + 1) ** 2-3
    ATTRIBUTE_NAMES = (
            ['x', 'y', 'z'] +
            ['nx', 'ny', 'nz'] +
            [f"f_dc_{i}" for i in range(3)] +
            [f"f_rest_{i}" for i in range(sh_number)] +
            ['opacity'] +
            [f"scale_{i}" for i in range(3)] +
            [f"rot_{i}" for i in range(4)])
    DTYPE_FULL = [(name, 'f4') for name in ATTRIBUTE_NAMES]
    mkdir_p(save_path)
    files = [os.path.join(root, f) for f in os.listdir(root)]
    ply_files=[]
    for i in files:
        if merge_info["merge_type"] == "train_result":
            f = os.path.join(i, f"result\point_cloud\iteration_{merge_info['merge_iter']}\point_cloud_{merge_info['merge_iter']}.ply")
        elif merge_info["merge_type"] == "clip_result":
            f = os.path.join(i, "split_by_box.ply")
        ply_files.append(f)
    print(ply_files)

    # 合并所有数据到一个大 numpy 数组
    # Merge all data into one large numpy array
    all_data = []
    total_points = 0
    for ply_path in ply_files:
        print(f"processing: {ply_path}")
        attrs = extract_attributes_from_ply(ply_path,ATTRIBUTE_NAMES)
        all_data.append(attrs)
        total_points += attrs.shape[0]

    all_data = np.vstack(all_data).astype(np.float32, copy=False)
    print(f"total points: {total_points}")
    output_path = os.path.join(save_path, result_name)
    print(f"saving: {output_path}")
    write_ply(output_path, all_data,DTYPE_FULL,ATTRIBUTE_NAMES)

if __name__ == '__main__':
    """
    Concatenate the Gaussian results of multiple Gaussian partitions into a single result
    """
    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description="Reconstruction Process of View-based Gaussian Splating.")
        parser.add_argument("--config", "-c", type=str, default="./configs/merge_data.yaml", help="config filepath")
        args = parser.parse_args()
        with open(args.config, "r", encoding="utf-8") as yaml_file:
            merge_info = yaml.safe_load(yaml_file)
            print(merge_info)
        main(merge_info)


