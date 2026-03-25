from LightAeroGaussian.utils import read_ply
import os
import torch
import numpy as np
import json

def find_intersection(start_point, end_point,camera_position):
    '''
    计算射线与z=0的平面的交点
    param start_point: 射线起点
    param end_point: 射线终点
    param camera_position: 相机位置
    return: 交点坐标

    Calculate the intersection of a ray with the plane z=0
    param start_point: ray start point
    param end_point: ray end point
    param camera_position: camera position
    return: intersection coordinates
    '''
    x0, y0, z0 = start_point
    x1, y1, z1 = end_point

    dx = x1 - x0
    dy = y1 - y0
    dz = z1 - z0
    if dz == 0:
        return camera_position
    t = -z0 / dz
    x_intersect = x0 + t * dx
    y_intersect = y0 + t * dy
    return (x_intersect, y_intersect,0.0)

def compute_box_vertices(center, length, width, height):
    '''
    计算长方体的顶点坐标
    param center: 中心坐标
    param length: 长度
    param width: 宽度
    param height: 高度
    return: 长方体的顶点坐标和边向量

    Calculate the vertex coordinates of a rectangular prism
    param center: Center coordinates
    param length: Length
    param width: Width
    param height: Height
    return: The vertex coordinates and edge vectors of the rectangular prism
    '''
    half_length = length / 2
    half_width = width / 2
    half_height = height / 2

    vertices2 = np.array([
        [center[0] - half_length, center[1] - half_width, center[2] + half_height],
        [center[0] + half_length, center[1] - half_width, center[2] + half_height],
        [center[0] + half_length, center[1] + half_width, center[2] + half_height],
        [center[0] - half_length, center[1] + half_width, center[2] + half_height],
        [center[0] - half_length, center[1] - half_width, center[2] - half_height],
        [center[0] + half_length, center[1] - half_width, center[2] - half_height],
        [center[0] + half_length, center[1] + half_width, center[2] - half_height],
        [center[0] - half_length, center[1] + half_width, center[2] - half_height],
    ])

    edges2 =np.array( [
        vertices2[1] - vertices2[0],
              vertices2[2] - vertices2[1],
              vertices2[3] - vertices2[2],
              vertices2[0] - vertices2[3],
              vertices2[5] - vertices2[4],
              vertices2[6] - vertices2[5],
              vertices2[7] - vertices2[6],
              vertices2[4] - vertices2[7],
              vertices2[4] - vertices2[0],
              vertices2[5] - vertices2[1],
              vertices2[6] - vertices2[2],
              vertices2[7] - vertices2[3],
              ])
    return vertices2,edges2

def get_boxvertex_boxedges(directory_path,ply_folder):
    '''
    获取场景的box顶点和边
    param directory_path: 场景文件夹路径
    param ply_folder: 场景ply文件夹路径
    return: box顶点 box边向量  box中心· lod的高斯索引

    Get the scene's box vertices and edges
    param directory_path: Path to the scene folder
    param ply_folder: Path to the scene's ply folder
    return: box vertices, box edge vectors, box center, Gaussian index of LOD
    '''

    lod_dict = r'lod_info.pt'
    lod_dict = torch.load(os.path.join(directory_path, lod_dict))
    boxs_vertex_path = r'boxs_vertex.npy'
    boxs_edges_path = r"boxs_edges.npy"
    centers_path = r'centers.json'
    use_pre_compute = boxs_vertex_path in os.listdir(directory_path) and boxs_edges_path in os.listdir(directory_path) \
                      and centers_path in os.listdir(directory_path)
    if use_pre_compute:
        print("loading existing data")
        boxs = boxsvertices = np.load(os.path.join(directory_path, boxs_vertex_path))
        print(boxsvertices.shape)
        boxs_edges = boxsedges = np.load(os.path.join(directory_path, boxs_edges_path))
        print(boxsedges.shape)
        with open(os.path.join(directory_path, centers_path), 'r') as file:
            centers = json.load(file)
    else:
        print("calculate the box of each block")
        ckpt_path = []
        for i in os.listdir(ply_folder):
            if i.endswith(".ply") or i.endswith(".pt"):
                ckpt_path.append(os.path.join(ply_folder, i))
        centers = []
        x_length = []
        y_width = []
        z_height = []
        boxs = []
        boxs_edges = []

        for i in range(0, len(ckpt_path)):
            means, scales, quats, colors, opacities, = read_ply.read_ply_from_3DGS(ckpt_path[i])
            max, _ = torch.max(means, dim=0)
            min, _ = torch.min(means, dim=0)
            x_range = max[0] - min[0]
            y_range = max[1] - min[1]
            z_range = max[2] - min[2]
            center = [0.5 * (max[0].cpu().numpy() + min[0].cpu().numpy()),
                      0.5 * (max[1].cpu().numpy() + min[1].cpu().numpy()),
                      0.5 * (max[2].cpu().numpy() + min[2].cpu().numpy())]
            x_length.append(x_range)
            y_width.append(y_range)
            z_height.append(z_range)
            centers.append(center)
            boxvertex, boxsedges = compute_box_vertices(center, x_range.numpy(force=True),  y_range.numpy(force=True), z_range.numpy(force=True))
            boxs.append(boxvertex)
            boxs_edges.append(boxsedges)

        boxs = np.stack(boxs)  # box vertices
        boxs_edges = np.stack(boxs_edges)  # box edge vectors
        np.save(os.path.join(directory_path, 'boxs_vertex.npy'), boxs)
        np.save(os.path.join(directory_path, "boxs_edges.npy"), boxs_edges)
        with open(os.path.join(directory_path, "centers.json"), 'w', encoding='utf-8') as jsonfile:
            json.dump(centers, jsonfile)

    return boxs, boxs_edges, centers, lod_dict

def draw_frustum(x,y,z, direction,  fov, aspect_ratio, far,up=[0,0,1]):
    '''
    绘制四棱锥的五个顶点
    param x 视点x坐标
    param y 视点y坐标
    param z 视点z坐标
    param direction 观察方向
    param fov 视野角度
    param aspect_ratio 宽高比
    param far 远裁剪面距离
    param up 上向量
    return 四棱锥的五个顶点

    Draw the five vertices of a quadrilateral pyramid
    param x X-coordinate of the viewpoint
    param y Y-coordinate of the viewpoint
    param z Z-coordinate of the viewpoint
    param direction Viewing direction
    param fov Field of view angle
    param aspect_ratio Aspect ratio
    param far Distance to the far clipping plane
    param up Up vector
    return The five vertices of the quadrilateral pyramid
    '''

    eye=[x,y,z]
    eye = np.array(eye)
    direction = np.array(direction) / np.linalg.norm(direction)## Observation Direction
    # if np.linalg.norm(direction) == 0:
    #     direction=direction+0.00001
    up = np.array(up) / np.linalg.norm(up)# Upper Vector
    right = np.cross(direction, up)# Calculate the right vector
    if np.linalg.norm(right) == 0:
        direction[0]+=0.00000001
        right = np.cross(direction, up)

    right = right / np.linalg.norm(right)
    up = np.cross(right, direction)

    # Calculate the width and height of the near clipping plane and the far clipping plane
    far_height = 2 * np.tan(fov / 2) * far
    far_width = far_height * aspect_ratio

    # Calculate the center point of the near clipping plane and the far clipping plane
    # near_center = eye + direction * near
    far_center = eye + direction * far

    # Calculate 8 vertices
    corners = []
    point1=far_center + (up * (far_height / 2)) - (right * (far_width / 2))
    point2=far_center + (up * (far_height / 2)) + (right * (far_width / 2))
    point3= far_center - (up * (far_height / 2)) - (right * (far_width / 2))
    point4=far_center - (up * (far_height / 2)) + (right * (far_width / 2))
    corners.append( point1  )
    corners.append( point2 )
    corners.append( point3 )
    corners.append( point4 )
    corners=np.array(corners)
    camera_position=np.array(eye)
    frustum=np.vstack((camera_position,corners))

    return frustum

def build_frustum(camera_state,img_wh,far=550):
    '''
    构建四棱锥
    param camera_state: 相机状态
    param img_wh: 图像宽高
    param far: 远裁剪面距离
    return: 四棱锥的五个顶点,8条边

    Construct a frustum
    param camera_state: Camera state
    param img_wh: Image width and height
    param far: Distance to the far clipping plane
    return: Five vertices of the frustum, 8 edges
    '''
    direction = camera_state.look_at - camera_state.position
    positon = camera_state.position
    x = positon[0]
    y = positon[1]
    z = positon[2]
    width, height = img_wh  # 宽和高
    frustum = draw_frustum(x, y, z, aspect_ratio=camera_state.aspect, fov=camera_state.fov, far=far,direction=direction)
    vertices1 = frustum  # View frustum apex
    frustum_edges = np.array([
        vertices1[1] - vertices1[0],
        vertices1[2] - vertices1[0],
        vertices1[3] - vertices1[0],
        vertices1[4] - vertices1[0],
        vertices1[2] - vertices1[1],
        vertices1[3] - vertices1[2],
        vertices1[4] - vertices1[3],
        vertices1[1] - vertices1[4]
    ])
    frustum_points=frustum
    return frustum_points,frustum_edges

def calculate_angle(vec_a, vec_b):
    """
    Calculates the angle between two 3D vectors.
    Parameters:
    vec_a (list): The first vector in the form [Ax, Ay, Az].
    vec_b (list): The second vector in the form [Bx, By, Bz].
    Returns:
    float: The angle in radians between the two vectors.
    """
    # Compute the dot product
    dot_product = np.dot(vec_a, vec_b)

    # Compute the magnitudes
    mag_a = np.linalg.norm(vec_a)
    mag_b = np.linalg.norm(vec_b)

    # Compute the cosine of the angle
    cos_theta = dot_product / (mag_a * mag_b)

    # Compute the angle in radians
    theta = np.arccos(cos_theta)
    angle_degrees = np.degrees(theta)

    return angle_degrees

def determine_lod_level_cesium(box_centers,boxs_vertex,camera_state,next_read,height,lod_level_count,research_dict_from_index2lod):
    '''
    确定lod级别
    param box_centersbox中心
    param boxs_vertex box顶点
    param camera_state 相机状态
    param next_read读取的box索引
    param height 场景高度
    param lod_level_count lod级别数量
    param research_dict_from_index2lod 索引到lod级别的字典
    return 读取的lod级别

    Determine LOD level
    param box_centers box centers
    param boxs_vertex box vertices
    param camera_state camera state
    param next_read index of the box to read
    param height scene height
    param lod_level_count number of LOD levels
    param research_dict_from_index2lod dictionary from index to LOD level
    return LOD level being read
    '''

    N = boxs_vertex.shape[0]#Preparing to calculate SSE parameters
    # Calculate the distance between all pairs of vertices
    # Extend the array to calculate the distance between all pairs of vertices
    # To find the diagonals of each box, we need to find the two farthest points
    # We calculate the distance matrix between all pairs of vertices
    # Reshape the vertices to (N, 8, 1, 3) and (N, 1, 8, 3) for broadcasting
    vertices_i = boxs_vertex[:, :, np.newaxis, :]  # (N, 8, 1, 3)
    vertices_j = boxs_vertex[:, np.newaxis, :, :]  # (N, 1, 8, 3)
    distances = np.linalg.norm(vertices_i - vertices_j, axis=-1)  # (N, 8, 8)# Calculate Euclidean Distance
    max_distances = np.max(distances.reshape(N, -1), axis=1)# For each box, find the largest distance (diagonal)


    selected_box = [box_centers[i] for i in next_read]# Calculate the center point of the intersecting box
    selected_box = np.array(selected_box)
    camera_position = camera_state.position  # (3,)

    def check(i,  threshold_list):
        distance = np.linalg.norm(selected_box - camera_position, axis=1)
        #print('distance', distance)
        numerators = [geometry_error * height for geometry_error in threshold_list]
        denominator = 2 * distance * np.tan(camera_state.fov * 0.5)
        sse =[ numerator / float(denominator[i]) for  numerator   in  numerators]
        # print('sse',sse)
        for number in range(len(sse)):
            val = sse[number]
            if val<= 7000:#Increasing the setting lowers the requirements for image quality, making it easier to use coarse LOD levels.
                return number,sse[number]
        index = len(threshold_list)#Since the previous condition was not triggered, it indicates that LOD0 is needed.
        return index,0

    lod_use_list = []
    geometry_error_list = []#Generate the geometric error for each partition
    for i in next_read:
        # print('max_distances.shape',max_distances.shape)
        one_geometry_error=[]
        for j in range(lod_level_count-1):
            ratio =2**(lod_level_count-2-j)#2可以调整
            one_geometry_error.append(max_distances[i]*ratio)
        geometry_error_list.append(one_geometry_error)
    # print('geometry_error_list',geometry_error_list)
    for i in range(len(next_read)):
        index,sse = check(i,geometry_error_list[i])#compare with maximumscreen space error
        lod_use_list.append(research_dict_from_index2lod[index])
        # print("sse result: ",index,next_read[i],sse,lod_use_list[i])
    return lod_use_list