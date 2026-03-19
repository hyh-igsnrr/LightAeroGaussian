import numpy as np
import open3d as o3d
import torch
import os
from plyfile import PlyData, PlyElement
import pyntcloud
import alphashape
from matplotlib.path import Path



def extract_b1_from_b_by_a_xz(pcd_a: o3d.geometry.PointCloud,
                              pcd_b: o3d.geometry.PointCloud,
                              mode: str = "xz_poly",
                             alpha: float = 0.1):  # The larger alpha is, the more it fits the edges (the more concave)
    """
    Use the concave hull (Alpha Shape) of A to clip B on the specified plane.
    """
    if pcd_a.is_empty() or pcd_b.is_empty():
        return o3d.geometry.PointCloud(), []
    pts_b = np.asarray(pcd_b.points)
    pts_a = np.asarray(pcd_a.points)
    if mode == "obb":
        obb = pcd_a.get_oriented_bounding_box()
        idx = obb.get_point_indices_within_bounding_box(pcd_b)
        return pcd_b.select_by_index(list(idx)), list(idx)

    def get_concave_mask(points_a_2d, points_b_2d, alpha_val):
        #Compute Concave Hull (Alpha Shape)
        hull_poly = alphashape.alphashape(points_a_2d, alpha_val)
        # Processing result (may be Polygon, MultiPolygon, or LineString)
        if hull_poly.geom_type == 'Polygon':
            coords = np.array(hull_poly.exterior.coords)
            return Path(coords).contains_points(points_b_2d)
        elif hull_poly.geom_type == 'MultiPolygon':
            mask = np.zeros(len(points_b_2d), dtype=bool)
            for poly in hull_poly.geoms:
                coords = np.array(poly.exterior.coords)
                mask |= Path(coords).contains_points(points_b_2d)
            return mask
        else:
            # If alpha is too large and prevents forming a surface, revert to the normal judgment
            return np.zeros(len(points_b_2d), dtype=bool)

    try:
        if mode == "xy_poly":
            inside_2d = get_concave_mask(pts_a[:, [0, 1]], pts_b[:, [0, 1]], alpha)
            z_min, z_max = np.min(pts_a[:, 2]), np.max(pts_a[:, 2])
            inside = inside_2d & (pts_b[:, 2] >= z_min) & (pts_b[:, 2] <= z_max)
        elif mode == "yz_poly":
            inside_2d = get_concave_mask(pts_a[:, [1, 2]], pts_b[:, [1, 2]], alpha)
            x_min, x_max = np.min(pts_a[:, 0]), np.max(pts_a[:, 0])
            inside = inside_2d & (pts_b[:, 0] >= x_min) & (pts_b[:, 0] <= x_max)
        elif mode == "xz_poly":
            inside_2d = get_concave_mask(pts_a[:, [0, 2]], pts_b[:, [0, 2]], alpha)
            y_min, y_max = np.min(pts_a[:, 1]), np.max(pts_a[:, 1])
            inside = inside_2d & (pts_b[:, 1] >= y_min) & (pts_b[:, 1] <= y_max)
        else:
            # use AABB
            bbox = pcd_a.get_axis_aligned_bounding_box()
            idx = bbox.get_point_indices_within_bounding_box(pcd_b)
            return pcd_b.select_by_index(list(idx)), list(idx)
        indices = list(np.nonzero(inside)[0])
        return pcd_b.select_by_index(indices), indices
    except Exception as e:
        print(f"Concave hull calculation error: {e}, reverting to AABB clipping...")
        bbox = pcd_a.get_axis_aligned_bounding_box()
        idx = bbox.get_point_indices_within_bounding_box(pcd_b)
        return pcd_b.select_by_index(list(idx)), list(idx)

class GaussianModel:
    def __init__(self, means_new, sh0_new, shN_new, scales_new, quats_new, opacities_new):
        self.xyz = means_new.cpu().numpy() if torch.is_tensor(means_new) else means_new
        self.f_dc = sh0_new.cpu().numpy() if torch.is_tensor(sh0_new) else sh0_new
        self.f_rest = shN_new.cpu().numpy() if torch.is_tensor(shN_new) else shN_new
        self.scaling = scales_new.cpu().numpy() if torch.is_tensor(scales_new) else scales_new
        self.rotation = quats_new.cpu().numpy() if torch.is_tensor(quats_new) else quats_new
        self.opacity = opacities_new.cpu().numpy() if torch.is_tensor(opacities_new) else opacities_new

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        for i in range(3): l.append('f_dc_{}'.format(i))
        for i in range(self.f_rest.shape[1]): l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(3): l.append('scale_{}'.format(i))
        for i in range(4): l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        self.normals = np.zeros_like(self.xyz)
        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]
        elements = np.empty(self.xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate(
            (self.xyz, self.normals, self.f_dc, self.f_rest, self.opacity, self.scaling, self.rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        print(f"Writing file: {path}")
        PlyData([el]).write(path)

def process_gs_clipping(ply_path,gs_path, save_path, result_name, mode='xz_poly', alpha=0.1):
    pcd_a_path=ply_path
    pcd_b_path=gs_path
    pcd_a = o3d.io.read_point_cloud(pcd_a_path)
    pcd_b = o3d.io.read_point_cloud(pcd_b_path)
    print(f"Calculating boundary [{mode}] alpha={alpha}...")
    pcd_b1, indices = extract_b1_from_b_by_a_xz(pcd_a, pcd_b, mode=mode, alpha=alpha)
    mask = np.array(indices)
    if len(mask) == 0:
        print("Warning: No points after clipping, please check the alpha parameter or point cloud overlap")
        return
    cloud = pyntcloud.PyntCloud.from_file(pcd_b_path)
    points_data = cloud.points.values
    means = points_data[:, 0:3]
    sh0 = points_data[:, 6:9]
    shN = points_data[:, 9:-8]
    opacities = points_data[:, -8:-7]
    scales = points_data[:, -7:-4]
    quats = points_data[:, -4:]

    means_new = means[mask]
    sh0_new = sh0[mask]
    shN_new = shN[mask]
    opacities_new = opacities[mask]
    scales_new = scales[mask]
    quats_new = quats[mask]
    print(f"Points before filtering: {len(means)} | Points after filtering: {len(means_new)}")
    os.makedirs(save_path, exist_ok=True)
    print(means_new.shape, sh0_new.shape, shN_new.shape, scales_new.shape, quats_new.shape, opacities_new.shape)
    GS = GaussianModel(means_new, sh0_new, shN_new, scales_new, quats_new, opacities_new)
    GS.save_ply(os.path.join(save_path, result_name))

if __name__ == "__main__":
    '''
    Cut according to the ply recess
    '''
    pass
