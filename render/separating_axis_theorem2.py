import numpy as np
from numba import cuda, float32
import math
import time

@cuda.jit
def sat_check_kernel(pyramid_vertices, box_vertices, results):

    box_idx = cuda.grid(1)# Each thread processes a rectangular prism
    if box_idx >= box_vertices.shape[0]:
        return

    # Get the vertices of the current rectangular prism
    box_verts = box_vertices[box_idx]
    # Generate separated axes - Use a two-dimensional array to store axis vectors (50 axes, 3 components per axis)
    axes = cuda.local.array((50, 3), float32)
    axis_count = 0
    #Pyramid apex
    apex = pyramid_vertices[0]
    base0 = pyramid_vertices[1]
    base1 = pyramid_vertices[2]
    base2 = pyramid_vertices[3]
    base3 = pyramid_vertices[4]
    # Pyramid edges
    apex_to_base0 = vec_sub(base0, apex)
    apex_to_base1 = vec_sub(base1, apex)
    apex_to_base2 = vec_sub(base2, apex)
    apex_to_base3 = vec_sub(base3, apex)
    base0_to_base1 = vec_sub(base1, base0)
    base1_to_base2 = vec_sub(base2, base1)
    base2_to_base3 = vec_sub(base3, base2)
    base3_to_base0 = vec_sub(base0, base3)

    # Pyramid base normal vector
    normal_base = cross_product(base0_to_base1, base1_to_base2)
    if norm(normal_base) > 1e-6:
        normalized = normalize(normal_base)
        axes[axis_count, 0] = normalized[0]
        axes[axis_count, 1] = normalized[1]
        axes[axis_count, 2] = normalized[2]
        axis_count += 1
    # Pyramid face normal vectors
    normal_face0 = cross_product(apex_to_base0, apex_to_base1)
    if norm(normal_face0) > 1e-6:
        normalized = normalize(normal_face0)
        axes[axis_count, 0] = normalized[0]
        axes[axis_count, 1] = normalized[1]
        axes[axis_count, 2] = normalized[2]
        axis_count += 1

    normal_face1 = cross_product(apex_to_base1, apex_to_base2)
    if norm(normal_face1) > 1e-6:
        normalized = normalize(normal_face1)
        axes[axis_count, 0] = normalized[0]
        axes[axis_count, 1] = normalized[1]
        axes[axis_count, 2] = normalized[2]
        axis_count += 1

    normal_face2 = cross_product(apex_to_base2, apex_to_base3)
    if norm(normal_face2) > 1e-6:
        normalized = normalize(normal_face2)
        axes[axis_count, 0] = normalized[0]
        axes[axis_count, 1] = normalized[1]
        axes[axis_count, 2] = normalized[2]
        axis_count += 1

    normal_face3 = cross_product(apex_to_base3, apex_to_base0)
    if norm(normal_face3) > 1e-6:
        normalized = normalize(normal_face3)
        axes[axis_count, 0] = normalized[0]
        axes[axis_count, 1] = normalized[1]
        axes[axis_count, 2] = normalized[2]
        axis_count += 1

    # Rectangular prism edges
    box_edge0 = vec_sub(box_verts[1], box_verts[0])
    box_edge1 = vec_sub(box_verts[3], box_verts[0])
    box_edge2 = vec_sub(box_verts[4], box_verts[0])

    # Rectangular prism face normal vectors
    box_normal0 = cross_product(box_edge0, box_edge1)
    if norm(box_normal0) > 1e-6:
        normalized = normalize(box_normal0)
        axes[axis_count, 0] = normalized[0]
        axes[axis_count, 1] = normalized[1]
        axes[axis_count, 2] = normalized[2]
        axis_count += 1

        negated = vec_neg(normalized)
        axes[axis_count, 0] = negated[0]
        axes[axis_count, 1] = negated[1]
        axes[axis_count, 2] = negated[2]
        axis_count += 1

    box_normal1 = cross_product(box_edge0, box_edge2)
    if norm(box_normal1) > 1e-6:
        normalized = normalize(box_normal1)
        axes[axis_count, 0] = normalized[0]
        axes[axis_count, 1] = normalized[1]
        axes[axis_count, 2] = normalized[2]
        axis_count += 1

        negated = vec_neg(normalized)
        axes[axis_count, 0] = negated[0]
        axes[axis_count, 1] = negated[1]
        axes[axis_count, 2] = negated[2]
        axis_count += 1

    box_normal2 = cross_product(box_edge1, box_edge2)
    if norm(box_normal2) > 1e-6:
        normalized = normalize(box_normal2)
        axes[axis_count, 0] = normalized[0]
        axes[axis_count, 1] = normalized[1]
        axes[axis_count, 2] = normalized[2]
        axis_count += 1

        negated = vec_neg(normalized)
        axes[axis_count, 0] = negated[0]
        axes[axis_count, 1] = negated[1]
        axes[axis_count, 2] = negated[2]
        axis_count += 1

    # Pyramid edge directions.
    pyramid_edges = (
        apex_to_base0, apex_to_base1, apex_to_base2, apex_to_base3,
        base0_to_base1, base1_to_base2, base2_to_base3, base3_to_base0
    )

    box_edges = (box_edge0, box_edge1, box_edge2)

    for i in range(8):
        for j in range(3):
            cross = cross_product(pyramid_edges[i], box_edges[j])
            if norm(cross) > 1e-6:
                normalized = normalize(cross)
                axes[axis_count, 0] = normalized[0]
                axes[axis_count, 1] = normalized[1]
                axes[axis_count, 2] = normalized[2]
                axis_count += 1

    # 2. Check if the projections of each axis overlap with each other on the pyramid and rectangular prism
    intersecting = True
    for i in range(axis_count):
        axis = (axes[i, 0], axes[i, 1], axes[i, 2])
        # Pyramid projection on the axis i
        p_min, p_max = project_vertices(pyramid_vertices, axis)
        # Rectangular prism projection on the axis i
        b_min, b_max = project_vertices(box_verts, axis)
        # Check if the projections overlap with each other
        if p_max < b_min or b_max < p_min:
            intersecting = False
            break
    results[box_idx] = intersecting

@cuda.jit(device=True)
def vec_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

@cuda.jit(device=True)
def vec_neg(a):
    return (-a[0], -a[1], -a[2])

@cuda.jit(device=True)
def cross_product(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    )

@cuda.jit(device=True)
def dot_product(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

@cuda.jit(device=True)
def norm(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])

@cuda.jit(device=True)
def normalize(a):
    n = norm(a)
    if n > 1e-6:
        return (a[0] / n, a[1] / n, a[2] / n)
    return a

@cuda.jit(device=True)
def project_vertices(vertices, axis):
    proj = dot_product(vertices[0], axis)
    min_val = proj
    max_val = proj
    for i in range(1, len(vertices)):
        proj = dot_product(vertices[i], axis)
        if proj < min_val:
            min_val = proj
        if proj > max_val:
            max_val = proj
    return min_val, max_val

def is_intersecting_gpu(pyramid_vertices, all_box_vertices):
    '''
    Check whether the pyramid intersects with each partition box
    param pyramid_vertices: vertices of the pyramid
    param all_box_vertices: vertices of all boxes
    return: whether there is an intersection
    '''
    # convert to NumPy array
    pyramid_vertices_np = np.array(pyramid_vertices, dtype=np.float32)
    all_box_vertices_np = np.array(all_box_vertices, dtype=np.float32)
    results = np.zeros(len(all_box_vertices), dtype=np.bool_)
    # configure CUDA kernel
    block_size = 256
    grid_size = (len(all_box_vertices) + block_size - 1) // block_size
    # transfer data to device memory
    d_pyramid = cuda.to_device(pyramid_vertices_np)
    d_boxes = cuda.to_device(all_box_vertices_np)
    d_results = cuda.to_device(results)
    # launch CUDA kernel
    sat_check_kernel[grid_size, block_size](d_pyramid, d_boxes, d_results)
    # copy results to host memory
    d_results.copy_to_host(results)

    return results


def is_intersecting_gpu_preloaded(pyramid_vertices, d_boxes, box_count):
    """Check frustum/box intersections with box vertices already on the GPU."""
    pyramid_vertices_np = np.array(pyramid_vertices, dtype=np.float32)
    results = np.zeros(int(box_count), dtype=np.bool_)
    block_size = 256
    grid_size = (int(box_count) + block_size - 1) // block_size
    d_pyramid = cuda.to_device(pyramid_vertices_np)
    d_results = cuda.to_device(results)
    sat_check_kernel[grid_size, block_size](d_pyramid, d_boxes, d_results)
    d_results.copy_to_host(results)
    return results


def is_intersecting_cpu(pyramid_vertices, all_box_vertices):
    """Vectorized CPU SAT for the view pyramid against axis-aligned box vertices."""
    pyramid = np.asarray(pyramid_vertices, dtype=np.float32)
    boxes = np.asarray(all_box_vertices, dtype=np.float32)
    axes = pyramid_sat_axes(pyramid)
    intersects = np.ones(boxes.shape[0], dtype=np.bool_)
    for axis in axes:
        p_proj = pyramid @ axis
        p_min = float(np.min(p_proj))
        p_max = float(np.max(p_proj))
        b_proj = boxes @ axis
        b_min = np.min(b_proj, axis=1)
        b_max = np.max(b_proj, axis=1)
        intersects &= (p_max >= b_min) & (b_max >= p_min)
        if not np.any(intersects):
            break
    return intersects


def pyramid_sat_axes(pyramid):
    apex = pyramid[0]
    base = pyramid[1:5]
    pyramid_edges = [
        base[0] - apex,
        base[1] - apex,
        base[2] - apex,
        base[3] - apex,
        base[1] - base[0],
        base[2] - base[1],
        base[3] - base[2],
        base[0] - base[3],
    ]
    axes = []
    add_axis(axes, np.cross(base[1] - base[0], base[2] - base[1]))
    add_axis(axes, np.cross(base[0] - apex, base[1] - apex))
    add_axis(axes, np.cross(base[1] - apex, base[2] - apex))
    add_axis(axes, np.cross(base[2] - apex, base[3] - apex))
    add_axis(axes, np.cross(base[3] - apex, base[0] - apex))

    box_axes = [
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
    ]
    for axis in box_axes:
        add_axis(axes, axis)
    for pyramid_edge in pyramid_edges:
        for box_axis in box_axes:
            add_axis(axes, np.cross(pyramid_edge, box_axis))
    return axes


def add_axis(axes, axis):
    norm_value = float(np.linalg.norm(axis))
    if norm_value > 1e-6:
        axes.append(np.asarray(axis, dtype=np.float32) / norm_value)

if __name__ == "__main__":
    """
    CUDA implementation to check whether a quadrilateral pyramid intersects with each partition box
    """
    pass
    # pyramid_vertices = np.array([
    #     [173.9525857, -30.96108688, 78.67178394],
    #     [-295.91995597, -72.90663279, -96.73411209],
    #     [-293.75129661, 30.62391712, -96.73411209],
    #     [-276.07043819, -73.32242159, -142.66880857],
    #     [-273.90177882, 30.20812832, -142.66880857]
    # ], dtype=np.float32)
    #
    # boxs_vertices = np.load(r'test_boxs_vertex.npy')
    # while True:
    #     # Use the GPU to accelerate intersection tests.
    #     t1=time.time()
    #     results = is_intersecting_gpu(pyramid_vertices, boxs_vertices.astype(np.float32))
    #     t2=time.time()
    #     print(f"GPU use time: {t2 - t1:.4f} s")
    #     # Collect intersecting box indices.
    #     my_list = []
    #     for i, result in enumerate(results):
    #         if result:
    #             my_list.append(i)




