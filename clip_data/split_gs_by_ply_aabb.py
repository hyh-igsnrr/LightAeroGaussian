import numpy as np
import open3d as o3d
from plyfile import PlyData, PlyElement
import pyntcloud
import os


def extract_ply_bounds_and_clip_gs(ply_path: str, gs_path: str, save_path: str,result_name):
    """
    Enter the PLY path and the Gaussian point cloud path,
    extract the XYZ boundaries of the PLY, crop the Gaussian point cloud, and finally save the cropped result.
    """
    pcd = o3d.io.read_point_cloud(ply_path)
    if pcd.is_empty():
        raise ValueError("PLY is empty！")
    min_bound = np.asarray(pcd.get_min_bound())  # [x_min, y_min, z_min]
    max_bound = np.asarray(pcd.get_max_bound())  # [x_max, y_max, z_max]
    print(f"PLY range: X[{min_bound[0]:.3f}, {max_bound[0]:.3f}], "
          f"Y[{min_bound[1]:.3f}, {max_bound[1]:.3f}], "
          f"Z[{min_bound[2]:.3f}, {max_bound[2]:.3f}]")

    cloud_gs = pyntcloud.PyntCloud.from_file(gs_path)
    means = cloud_gs.points.values[:, 0:3]  # XYZ
    sh0 = cloud_gs.points.values[:, 6:9]    # SH DC
    shN = cloud_gs.points.values[:, 9:-8]   # SH Rest
    opacities = cloud_gs.points.values[:, -8:-7]  #
    scales = cloud_gs.points.values[:, -7:-4]     #
    quats = cloud_gs.points.values[:, -4:]        #

    print("cliping...")
    mask_x = (means[:, 0] >= min_bound[0]) & (means[:, 0] <= max_bound[0])
    mask_y = (means[:, 1] >= min_bound[1]) & (means[:, 1] <= max_bound[1])
    mask_z = (means[:, 2] >= min_bound[2]) & (means[:, 2] <= max_bound[2])
    mask = mask_x & mask_y & mask_z

    means_new = means[mask]
    sh0_new = sh0[mask]
    shN_new = shN[mask]
    opacities_new = opacities[mask]
    scales_new = scales[mask]
    quats_new = quats[mask]
    print(f"Remaining points after cropping:{means_new.shape[0]}")
    os.makedirs(save_path, exist_ok=True)
    result_name = os.path.join(save_path, result_name)

    class GaussianModel:
        def __init__(self, xyz, f_dc, f_rest, opacity, scale, rot):
            self.xyz = xyz
            self.f_dc = f_dc
            self.f_rest = f_rest
            self.opacity = opacity
            self.scale = scale
            self.rot = rot
        def construct_list_of_attributes(self):
            l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
            for i in range(3): l.append(f'f_dc_{i}')
            for i in range(self.f_rest.shape[1]): l.append(f'f_rest_{i}')
            l.append('opacity')
            for i in range(3): l.append(f'scale_{i}')
            for i in range(4): l.append(f'rot_{i}')
            return l
        def save_ply(self, path):
            normals = np.zeros_like(self.xyz)
            dtype_full = [(attr, 'f4') for attr in self.construct_list_of_attributes()]
            elements = np.empty(self.xyz.shape[0], dtype=dtype_full)
            attributes = np.concatenate(
                (self.xyz, normals, self.f_dc, self.f_rest, self.opacity, self.scale, self.rot), axis=1
            )
            elements[:] = list(map(tuple, attributes))
            el = PlyElement.describe(elements, 'vertex')
            print(f"write to: {path}")
            PlyData([el]).write(path)

    GS = GaussianModel(means_new, sh0_new, shN_new, opacities_new, scales_new, quats_new)
    GS.save_ply(result_name)

if __name__ == "__main__":
    """
    use ply of aabb
    """
    pass
    # for i in [9]:
    #     ply_path = r"G:\zhangzl\20260121\ours-blockgs\sciart\result_bz4\block_init_pcd\{}.ply".format(i)
    #     gs_path = r"G:\zhangzl\20260121\ours-blockgs\sciart\result_bz4\point_cloud\{}\point_cloud_60000.ply".format(i)
    #     save_path = r"G:\zhangzl\20260121\ours-blockgs\sciart\result_bz4\point_cloud_postfix"
    #     result_name="point_cloud_{}".format(ply_path.split("\\")[-1])
    #     extract_ply_bounds_and_clip_gs(ply_path, gs_path, save_path,result_name)
