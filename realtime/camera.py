import math

import numpy as np


class CameraState:
    """Minimal camera state shared by offline JSON rendering and realtime viewers."""

    def __init__(self, c2w, width, height, camera_info):
        self.c2w = np.asarray(c2w, dtype=np.float32)
        self.width = int(width)
        self.height = int(height)
        self.position = c2w[:3, 3]
        self.aspect = width / height
        _, _, self.k = camera_intrinsics({**camera_info, "w": width, "h": height})
        if "fl_y" in camera_info:
            self.fov = 2.0 * math.atan(height / (2.0 * float(camera_info["fl_y"])))
        elif "camera_angle_y" in camera_info:
            self.fov = float(camera_info["camera_angle_y"])
        else:
            fov_x = camera_info.get("camera_angle_x")
            if fov_x is None:
                fov_x = 2.0 * math.atan(width / (2.0 * float(camera_info["fl_x"])))
            self.fov = 2.0 * math.atan(math.tan(float(fov_x) * 0.5) / self.aspect)
        self.look_at = c2w[:3, 3] + c2w[:3, 2]


def expanded_camera_state(camera_state, fov_margin):
    """Return a camera state with the same pose and a wider intrinsic frustum."""

    margin = float(fov_margin)
    if margin <= 1.0:
        return camera_state
    state = type("ExpandedCameraState", (), {})()
    state.c2w = np.asarray(camera_state.c2w, dtype=np.float32)
    state.width = int(camera_state.width)
    state.height = int(camera_state.height)
    state.position = camera_state.position
    state.aspect = camera_state.aspect
    state.look_at = camera_state.look_at
    state.k = np.asarray(camera_state.k, dtype=np.float32).copy()
    state.k[0, 0] /= margin
    state.k[1, 1] /= margin
    state.fov = 2.0 * math.atan(math.tan(float(camera_state.fov) * 0.5) * margin)
    return state


def build_camera_frustum(camera_state, image_size, far):
    """Build a world-space frustum from the real camera pose and intrinsics."""

    width, height = image_size
    k = np.asarray(camera_state.k, dtype=np.float64)
    c2w = np.asarray(camera_state.c2w, dtype=np.float64)
    fx = float(k[0, 0])
    fy = float(k[1, 1])
    cx = float(k[0, 2])
    cy = float(k[1, 2])
    corners = np.asarray(
        [
            [0.0, 0.0],
            [float(width), 0.0],
            [0.0, float(height)],
            [float(width), float(height)],
        ],
        dtype=np.float64,
    )
    far_points_cam = np.stack(
        [
            (corners[:, 0] - cx) * float(far) / fx,
            (corners[:, 1] - cy) * float(far) / fy,
            np.full(4, float(far), dtype=np.float64),
        ],
        axis=1,
    )
    far_points_h = np.concatenate(
        [far_points_cam, np.ones((4, 1), dtype=np.float64)],
        axis=1,
    )
    far_points_world = (c2w @ far_points_h.T).T[:, :3]
    return np.vstack([c2w[:3, 3], far_points_world]).astype(np.float32)


def camera_intrinsics(camera_info):
    width = int(camera_info["w"])
    height = int(camera_info["h"])
    if "fl_x" in camera_info and "fl_y" in camera_info:
        fx = float(camera_info["fl_x"])
        fy = float(camera_info["fl_y"])
    else:
        fx = 0.5 * width / math.tan(0.5 * float(camera_info["camera_angle_x"]))
        fy = fx
    cx = float(camera_info.get("cx", width * 0.5))
    cy = float(camera_info.get("cy", height * 0.5))
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    return width, height, k


def frame_c2w(frame):
    c2w = np.asarray(frame["transform_matrix"], dtype=np.float32).copy()
    c2w[:3, 1:3] *= -1
    return c2w


