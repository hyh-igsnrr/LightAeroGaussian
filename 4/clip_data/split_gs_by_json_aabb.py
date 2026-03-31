import torch
from plyfile import PlyData, PlyElement
from errno import EEXIST
from os import makedirs, path
import os
import pyntcloud
import json
import open3d as o3d
import numpy as np

class GaussianModel:
    def __init__(self, means_new, sh0_new, shN_new, scales_new, quats_new, opacities_new):
        self.xyz = means_new
        self.f_dc = sh0_new
        self.f_rest = shN_new
        self.scaling = scales_new
        self.rotation = quats_new
        self.opacity = opacities_new

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(3):
            l.append('f_dc_{}'.format(i))
        for i in range(self.f_rest.shape[1]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(3):
            l.append('scale_{}'.format(i))
        for i in range(4):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        # data on CPU RAM
        self.xyz = self.xyz.cpu().numpy() if torch.is_tensor(self.xyz) else self.xyz
        self.f_dc = self.f_dc.cpu().numpy() if torch.is_tensor(self.f_dc) else self.f_dc
        self.f_rest = self.f_rest.cpu().numpy() if torch.is_tensor(self.f_rest) else self.f_rest
        self.scaling = self.scaling.cpu().numpy() if torch.is_tensor(self.scaling) else self.scaling
        self.rotation = self.rotation.cpu().numpy() if torch.is_tensor(self.rotation) else self.rotation
        self.opacity = self.opacity.cpu().numpy() if torch.is_tensor(self.opacity) else self.opacity
        self.normals = np.zeros_like(self.xyz)
        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]
        elements = np.empty(self.xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate(
            (self.xyz, self.normals, self.f_dc, self.f_rest, self.opacity, self.scaling, self.rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

def main(ply_path,result_name,save_path,x_min, y_min, z_min, x_max, y_max, z_max):
    def mkdir_p(folder_path):
        # Creates a directory. equivalent to using mkdir -p on the command line
        try:
            makedirs(folder_path)
        except OSError as exc: # Python >2.5
            if exc.errno == EEXIST and path.isdir(folder_path):
                pass
            else:
                raise
    cloud = pyntcloud.PyntCloud.from_file(ply_path)
    means = cloud.points.values[:, 0:3]
    # print(cloud.points.values[:, 0:3].shape)
    sh0 = cloud.points.values[:, 6:9]
    shN = cloud.points.values[:, 9:-8]
    opacities = cloud.points.values[:, -8:-7]
    scales = cloud.points.values[:, -7:-4]
    quats = cloud.points.values[:, -4:]

    means=torch.from_numpy(means)
    sh0=torch.from_numpy(sh0)
    shN=torch.from_numpy(shN)
    opacities=torch.from_numpy(opacities)
    scales=torch.from_numpy(scales)
    quats=torch.from_numpy(quats)

    mask = (
            (means[:, 0] > x_min) & (means[:, 0] < x_max) &
            (means[:, 1] > y_min) & (means[:, 1] < y_max) &
            (means[:, 2] > z_min) & (means[:, 2] < z_max)
    )

    means_new = means[mask]
    sh0_new = sh0[mask]
    shN_new = shN[mask]
    opacities_new = opacities[mask]
    scales_new = scales[mask]
    quats_new = quats[mask]
    print(means_new.shape,sh0_new.shape,shN_new.shape,opacities_new.shape,scales_new.shape,quats_new.shape)
    GS=GaussianModel(means_new,sh0_new, shN_new, scales_new, quats_new, opacities_new)
    print("saving")
    GS.save_ply(os.path.join(save_path, result_name))

def parse_bounding_box_from_json(json_path):
    """
    Parse partition file and return the minimum and maximum values of the crop box xyz coordinates
    :param json_path: Path to the  file
    :return: (x_min, y_min, z_min, x_max, y_max, z_max) tuple
    """
    if json_path.endswith(".json"):
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        original_min = data['original_bounds']['min']
        original_max = data['original_bounds']['max']
        x_min, y_min, z_min = original_min
        x_max, y_max, z_max = original_max
        return x_min, y_min, z_min, x_max, y_max, z_max
    if json_path.endswith(".txt"):
        with open(json_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
        coord_values = content.split(',')
        x_min, y_min, z_min = map(float, coord_values[3:6])
        x_max, y_max, z_max = map(float, coord_values[6:9])
        return x_min, y_min, z_min, x_max, y_max, z_max

def get_point_cloud_bounds(ply_path):
    """
    Read a PLY point cloud using Open3D and return the maximum and minimum coordinates of xyz
    param ply_path: Path to the PLY file
    return: (x_min, y_min, z_min, x_max, y_max, z_max) tuple
    """
    point_cloud = o3d.io.read_point_cloud(ply_path)
    points = np.asarray(point_cloud.points)
    x_min, y_min, z_min = points.min(axis=0)
    x_max, y_max, z_max = points.max(axis=0)
    return x_min, y_min, z_min, x_max, y_max, z_max

if __name__ == '__main__':
    """
    Crop the Gaussian results of the training according to aabb
    """
    pass
    # if 1:
    #     root=r"G:\zhangzl\20260121\ours-3dgs\3.5\train_data"
    #     my_path=os.listdir(root)
    #     for i in my_path :
    #         print(i)
    #         save_path = os.path.join(root,i)
    #         os.makedirs(save_path,exist_ok=True)
    #         ply_path=save_path+r'\result\point_cloud\iteration_30000\point_cloud.ply'
    #         print(ply_path)
    #         result_name='split_by_box.ply'
    #         # Calculate min/max for each axis
    #         json_path=r"G:\zhangzl\20260121\ours-3dgs\3.25\ply_partition\{}.txt".format(i)
    #         x_min, y_min, z_min, x_max, y_max, z_max=parse_bounding_box_from_json(json_path)
    #         # x_min, y_min, z_min, x_max, y_max, z_max=get_point_cloud_bounds(os.path.join(root,i,"result/input.ply"))
    #         main(ply_path,result_name)



