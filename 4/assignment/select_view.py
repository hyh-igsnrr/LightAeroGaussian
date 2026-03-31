import os
import shutil
from jaxtyping import Float32
from typing import  Tuple
from scipy.spatial import ConvexHull
import math
import open3d as o3d
from LightAeroGaussian.assignment.tool import get_rectangular_vertices,point_in_image, read_extrinsics_text, read_intrinsics_text,run_graham_scan
from LightAeroGaussian.assignment.tool import func_qvec2rotmat
from LightAeroGaussian.assignment.tool import write_images_text
import cv2
import numpy as np
from PIL import Image, ImageDraw
import json

class CameraState(object):
    fov: float
    aspect: float
    c2w: Float32[np.ndarray, "4 4"]
    position: float
    look_at:float
    up_direction:float
    image_width: int
    image_height: int
    def get_K(self, img_wh: Tuple[int, int]) -> Float32[np.ndarray, "3 3"]:
        W, H = img_wh
        focal_length = H / 2.0 / np.tan(self.fov / 2.0)
        K = np.array(
            [
                [focal_length, 0.0, W / 2.0],
                [0.0, focal_length, H / 2.0],
                [0.0, 0.0, 1.0],
            ]
        )
        return K
camera_state=CameraState()

def add_red_mask_to_image(image_path, points_in_image, output_path=None):
    """
    Add a red mask to an image based on pixel coordinates
    Parameters:
    image_path: Path to the original image
    points_in_image: Array of pixel coordinate points (n, 2) - format [x, y]
    output_path: Path to save the output image (optional)
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"can not read image: {image_path}")
    mask = np.zeros_like(image)
    mask[:, :] = [0, 0, 255]  # BGR

    # Draw points on the mask layer
    for point in points_in_image:
        x, y = int(point[0]), int(point[1])
        # Ensure the point is within the image bounds
        if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
            cv2.circle(mask, (x, y), 2, (0, 0, 255), -1)
    # Overlay the mask onto the original image
    alpha = 0.3
    masked_image = cv2.addWeighted(image, 1 - alpha, mask, alpha, 0)
    for point in points_in_image:
        x, y = int(point[0]), int(point[1])
        if 0 <= x < masked_image.shape[1] and 0 <= y < masked_image.shape[0]:
            cv2.circle(masked_image, (x, y), 3, (0, 0, 255), -1)
    if output_path:
        cv2.imwrite(output_path, masked_image)
        print(f"The mask image has been saved to: {output_path}")
    return masked_image

def visualize_points_on_image(image_path, points_in_image):
    image = Image.open(image_path)
    draw = ImageDraw.Draw(image)
    for point in points_in_image:
        x, y = int(point[0]), int(point[1])
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill='red', outline='red')
    # image.show()
    return image

def generate_block_info_json(images_partition_result, points, file_path,result_path,bbx_path):
    views_ids = list(images_partition_result.keys())
    num_views = len(images_partition_result)
    num_pts = len(points)
    block_pcd_filepath = os.path.abspath(file_path)

    with open(bbx_path, 'r') as f:
        bbx_info = json.load(f)

    block_info = {
        "bbx":bbx_info["bbx"],
        "bbx_expand":bbx_info["bbx_expand"],
        "num_views": num_views,
        "num_pts": num_pts,
        "scene_scale": 1.0,
        "block_pcd_filepath": block_pcd_filepath,
        "views_id": views_ids
    }

    json_path = os.path.join(result_path, "block_info.json")
    with open(json_path, 'w') as f:
        json.dump(block_info, f, indent=2, ensure_ascii=False)

def main(intri_path,ext_path,images_path,pcd_path,ext,intri,result_path,ratio_a,ratio_b,ratio_c,save_proj_image,bbx_path):
    pcd = o3d.io.read_point_cloud(pcd_path)
    sparse_path = result_path +  "/sparse/0"
    os.makedirs(sparse_path, exist_ok=True)
    points = np.asarray(pcd.points)
    # Get the range of the point cloud on the x/y axis
    min_bound = np.min(points, axis=0)
    max_bound = np.max(points, axis=0)
    x_min, y_min, z_min = min_bound[0], min_bound[1], min_bound[2]
    x_max, y_max, z_max = max_bound[0], max_bound[1], max_bound[2]
    center = (0.5*(x_min+x_max), 0.5*(y_min+y_max), 0.5*(z_min+z_max))
    length = x_max-x_min
    width = y_max-y_min
    height = z_max-z_min
    point= get_rectangular_vertices(center, length, width, height)
    result={}
    from tqdm import tqdm
    for idx, key in enumerate(tqdm(ext, desc="Processing cameras", total=len(ext))):
        # if idx>500:
        #     break
        extr = ext[key]
        intr = intri[extr.camera_id]
        R=func_qvec2rotmat(extr.qvec)
        T=extr.tvec
        T = T.T
        image_name=extr.name
        image_height = intr.height
        image_width = intr.width
        def focal2fov(focal, pixels):
            return 2 * math.atan(pixels / (2 * focal))
        if intr.model == "SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            Fovy = focal2fov(focal_length_x, image_height)
            Fovx = focal2fov(focal_length_x, image_width)
        elif intr.model == "PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            Fovy = focal2fov(focal_length_y, image_height)
            Fovx = focal2fov(focal_length_x, image_width)

        if 1:
            _,points_in_image, _ = point_in_image(R,T,image_width,image_height, Fovx, Fovy, points)
            points_in_image_ratio=points_in_image.shape[0]/points.shape[0]
            if save_proj_image:
                original_image_path = images_path + "/" + extr.name
                visualize_points_on_image(original_image_path, points_in_image)

            # Calculate the convex hull area
            if points_in_image.shape[0] >= 3:
                try:
                    hull = ConvexHull(points_in_image)
                    convex_hull_area = hull.volume  #In the case of 2D, volume is just area.
                    cover_rate = convex_hull_area / image_width / image_height
                except:
                    # Use bounding box when convex hull computation fails
                    x_coords = points_in_image[:, 0]
                    y_coords = points_in_image[:, 1]
                    bounding_box_area = (np.max(x_coords) - np.min(x_coords)) * (np.max(y_coords) - np.min(y_coords))
                    cover_rate = bounding_box_area / image_width / image_height
            else:
                cover_rate = 0

            # circumscribed rectangle area rate
            if points_in_image.shape[0] > 2:
                # Obtain bounding box coordinates
                x_coords = points_in_image[:, 0]
                y_coords = points_in_image[:, 1]
                # Calculate area
                bounding_box_area = (np.max(x_coords) - np.min(x_coords)) * (np.max(y_coords) - np.min(y_coords))
                renctangle_area_rate=bounding_box_area/image_width/image_height
            else:
                renctangle_area_rate=0

            # Distribution of visual points on the image
            if points_in_image_ratio >= ratio_a and (cover_rate >= ratio_b and renctangle_area_rate > ratio_c):
                result[key]=extr
                if save_proj_image:
                    mask_image = visualize_points_on_image(original_image_path, points_in_image)
                    os.makedirs(result_path + "/" + "proj_images", exist_ok=True)
                    mask_image.save(result_path + "/" + "proj_images" + "/" + extr.name)
                    # mask_image.show()
            else:
                pass

    print('select',len(result))
    if 1:
        print('save sparse/0 to',sparse_path)
        os.makedirs(sparse_path, exist_ok=True)
        intri_dst_file=sparse_path+"/cameras.txt"
        shutil.copy(intri_path, intri_dst_file)
        ext_dst_file =sparse_path+"/images.txt"
        write_images_text(result,ext_dst_file)
        ply_dst_file =sparse_path+"/points3D.ply"
        shutil.copy(pcd_path, ply_dst_file)
        print("write colmap format train data to ",sparse_path)
        generate_block_info_json(result, points, pcd_path,result_path,bbx_path)
        print("write blockgaussian format train data (block_info.json) to ",os.path.join(result_path, "block_info.json"))

if __name__ == '__main__':
    pass