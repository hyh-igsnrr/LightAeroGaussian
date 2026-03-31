import math
from shapely.geometry import Polygon, box
from scipy.spatial import ConvexHull
import collections
import numpy as np

def write_cameras_text(cameras, path,factor):
    """
    see: src/colmap/scene/reconstruction.cc
        void Reconstruction::WriteCamerasText(const std::string& path)
        void Reconstruction::ReadCamerasText(const std::string& path)
    """
    HEADER = (
        "# Camera list with one line of data per camera:\n"
        + "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        + "# Number of cameras: {}\n".format(len(cameras))
    )
    with open(path, "w") as fid:
        fid.write(HEADER)
        for _, cam in cameras.items():
            to_write = [cam.id, cam.model, cam.width*factor, cam.height*factor, cam.params[0]*factor,cam.params[1]*factor,\
                        cam.params[2]*factor,cam.params[3]*factor]
            line = " ".join([str(elem) for elem in to_write])
            fid.write(line + "\n")
def get_rectangular_vertices(center, length, width, height):
    x, y, z = center
    half_length = length / 2
    half_width = width / 2
    half_height = height / 2
    #Eight corner points
    vertices = np.array(
        [
        [x - half_length, y - half_width, z - half_height],
        [x + half_length, y - half_width, z - half_height],
        [x - half_length, y + half_width, z - half_height],
        [x + half_length, y + half_width, z - half_height],
        [x - half_length, y - half_width, z + half_height],
        [x + half_length, y - half_width, z + half_height],
        [x - half_length, y + half_width, z + half_height],
        [x + half_length, y + half_width, z + half_height]
    ])
    return vertices

def point_in_image(R,T,image_width,image_height, FoVx, FoVy, points):# points 3,n
    """
    Use a projection matrix to project corner points onto a two-dimensional plane
    """
    w2c = np.eye(4)
    w2c[:3, :3] = R
    w2c[:3, 3] = T
    fx = image_width / (2 * math.tan(FoVx / 2))
    fy = image_height / (2 * math.tan(FoVy / 2))
    intrinsic_matrix = np.array([
        [fx, 0, image_width / 2.0],
        [0, fy, image_height / 2.0],
        [0, 0, 1]
    ])
    points_camera = np.dot(w2c[:3, :3], points.T) + w2c[:3, 3:].reshape(3, 1)  # [3, n]
    points_camera = points_camera.T  # [n, 3]
    points_camera = points_camera[np.where(points_camera[:, 2] > 0)]  # [n, 3]Filter points based on the z-axis
    points_image = np.dot(intrinsic_matrix, points_camera.T)  # [3, n]
    points_image = points_image[:2, :] / points_image[2, :]  # [2, n]
    points_image = points_image.T  # [n, 2]

    mask = np.where(np.logical_and.reduce((
        points_image[:, 0] >= 0,
        points_image[:, 0] < image_width,  # x is width
        points_image[:, 1] >= 0,
        points_image[:, 1] < image_height  # y is height
    )))[0]
    return points_image, points_image[mask], mask

def func_qvec2rotmat(qvec):
    return np.array([
        [1 - 2 * qvec[2] ** 2 - 2 * qvec[3] ** 2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1] ** 2 - 2 * qvec[3] ** 2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1] ** 2 - 2 * qvec[2] ** 2]])

def read_extrinsics_text(path):
    BaseImage = collections.namedtuple(
        "Image", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"])

    class Image(BaseImage):
        def qvec2rotmat(self):
            return func_qvec2rotmat(self.qvec)
    """
    Taken from https://github.com/colmap/colmap/blob/dev/scripts/python/read_write_model.py
    """
    images = {}
    with open(path, "r") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                elems = line.split()
                image_id = int(elems[0])
                qvec = np.array(tuple(map(float, elems[1:5])))
                tvec = np.array(tuple(map(float, elems[5:8])))
                camera_id = int(elems[8])
                image_name = elems[9]
                elems = fid.readline().split()
                xys = np.column_stack([tuple(map(float, elems[0::3])),
                                       tuple(map(float, elems[1::3]))])
                point3D_ids = np.array(tuple(map(int, elems[2::3])))
                images[image_id] = Image(
                    id=image_id, qvec=qvec, tvec=tvec,
                    camera_id=camera_id, name=image_name,
                    xys=xys, point3D_ids=point3D_ids)
    return images

def run_graham_scan(points, W, H):
    """
    Get the convex hull of a region formed by multiple points
    points:param points Coordinates of multiple corner points after projection
    W:param W Image width
    H:param H Image height
    return Set of points of the convex hull [x, y]
    """
    try:
        # Make sure there are enough points to compute the convex hull
        if len(points) < 3:
            return {
                "intersection_area": 0,
                "image_area": W * H,
                "intersection_rate": 0,
            }
        convex_hull = ConvexHull(points)
        # Correctly obtain the coordinates of convex hull vertices
        convex_hull_points = convex_hull.points[convex_hull.vertices]
        convex_hull_polygon = Polygon(convex_hull_points)
        image_bounds = box(0, 0, W, H)
        # Compute the intersection of the convex hull and the image boundary
        intersection = convex_hull_polygon.intersection(image_bounds)
        image_area = W * H
        intersection_rate = intersection.area / image_area if image_area > 0 else 0
        return {
            "intersection_area": intersection.area,
            "image_area": image_area,
            "intersection_rate": intersection_rate,
        }
    except Exception as e:
        # Handling cases where convex hull computation fails
        return {
            "intersection_area": 0,
            "image_area": W * H,
            "intersection_rate": 0,
        }

def read_intrinsics_text(path):
    Camera = collections.namedtuple(
        "Camera", ["id", "model", "width", "height", "params"])
    cameras = {}
    with open(path, "r") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                elems = line.split()
                camera_id = int(elems[0])
                model = elems[1]
                assert model == "PINHOLE", "While the loader support other types, the rest of the code assumes PINHOLE"
                width = int(elems[2])
                height = int(elems[3])
                params = np.array(tuple(map(float, elems[4:])))
                cameras[camera_id] = Camera(id=camera_id, model=model,width=width, height=height,params=params)
    return cameras

def write_images_text(images, path):
    """
    see: src/colmap/scene/reconstruction.cc
        void Reconstruction::ReadImagesText(const std::string& path)
        void Reconstruction::WriteImagesText(const std::string& path)
    """
    if len(images) == 0:
        mean_observations = 0
    else:
        mean_observations = sum(
            (len(img.point3D_ids) for _, img in images.items())
        ) / len(images)
    HEADER = (
        "# Image list with two lines of data per image:\n"
        + "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
        + "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
        + "# Number of images: {}, mean observations per image: {}\n".format(
            len(images), mean_observations
        )
    )
    with open(path, "w") as fid:
        fid.write(HEADER)
        for _, img in images.items():
            image_header = [
                img.id,
                *img.qvec,
                *img.tvec,
                img.camera_id,
                img.name,
            ]
            first_line = " ".join(map(str, image_header))
            fid.write(first_line + "\n")
            points_strings = []
            for xy, point3D_id in zip(img.xys, img.point3D_ids):
                points_strings.append(" ".join(map(str, [*xy, point3D_id])))
            fid.write(" ".join(points_strings) + "\n")