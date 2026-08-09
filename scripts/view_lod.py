import argparse
import json
import math
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from core.config import load_config
from realtime import LodRenderer, LodScene, LodSelector, LodStreamer


BOX_EDGE_INDICES = np.array(
    [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
        [4, 5],
        [5, 6],
        [6, 7],
        [7, 4],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ],
    dtype=np.int64,
)

VIEWER_GUI_CREATED = False


def optional_import_viewer_deps():
    try:
        import viser
        import viser.transforms as vt
    except ImportError as exc:
        raise RuntimeError(
            "view-lod requires viser. Install it in the active conda environment first."
        ) from exc
    return viser, vt


def read_viewer_config(path, paths_path=None):
    config = load_config(path, paths_path=paths_path)
    return config["render_lod"] if "render_lod" in config else config


def load_first_camera(config):
    camera_json = config.get("camera_json")
    if not camera_json:
        return None
    path = Path(camera_json)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        camera_info = json.load(f)
    frames = camera_info.get("frames", [])
    if not frames:
        return None
    c2w = np.asarray(frames[0]["transform_matrix"], dtype=np.float32).copy()
    c2w[:3, 1:3] *= -1
    return c2w, camera_info


class RealtimeLodViewer:
    def __init__(self, config):
        global VIEWER_GUI_CREATED
        self.config = config
        self.viser, self.vt = optional_import_viewer_deps()
        self.device = config.get("device", "cuda")
        self.width = int(config.get("viewer_width", 1280))
        self.height = int(config.get("viewer_height", 720))
        self.debug = self.load_debug_config(config.get("debug", {}))
        self.last_status_text = None
        self.last_status_update = 0.0
        self.background = self.rgb_float(
            config.get("background", [0.2352, 0.2588, 0.3215])
        )
        self.radius_clip = float(config.get("radius_clip", 0.0))
        self.profile = bool(config.get("profile", False))
        self.viewer_fov_axis = str(config.get("viewer_fov_axis", "x")).lower()
        if self.viewer_fov_axis not in ("x", "y"):
            raise ValueError("viewer_fov_axis must be 'x' or 'y'.")
        self.viewer_image_format = str(config.get("viewer_image_format", "png")).lower()
        if self.viewer_image_format not in ("jpeg", "png"):
            raise ValueError("viewer_image_format must be 'jpeg' or 'png'.")
        self.viewer_jpeg_quality = int(config.get("viewer_jpeg_quality", 100))
        self.initial_look_distance = float(config.get("initial_look_distance", 300.0))
        self.lock = threading.Lock()
        self.render_condition = threading.Condition()
        self.render_requests = {}
        self.render_request_seq = 0
        self.bounds_box_handle = None
        self.all_boxes_handle = None
        self.selected_box_handle = None
        self.gaussian_bounds_handle = None
        self.orbit_target_handle = None
        self.camera_rotation_gizmo_handle = None
        self.rotation_gizmo_prev_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.updating_rotation_gizmo = False
        self.world_axes_handle = None
        self.world_label_handles = []
        self.active_client = None
        self.camera_pose_text = None
        self.camera_position_inputs = []
        self.camera_look_at_inputs = []
        self.camera_forward_inputs = []
        self.updating_camera_inputs = False
        self.ignore_camera_input_updates_until = 0.0
        self.camera_route_keyframes = []
        self.camera_route_status = None
        self.camera_route_list = None
        self.camera_route_selected_index = None
        self.camera_route_frames_between = None
        self.camera_route_import_path = None
        self.updating_camera_route_controls = False
        self.camera_route_output_dir = config.get(
            "camera_route_output_dir",
            "render_video_path",
        )

        print(f"Loading LoD scene from {config['lod_root']}")
        self.scene = LodScene.load(
            config["lod_root"],
            lod_info_name=config.get("lod_info_name", "lod_info.pt"),
            copy_memmap=bool(config.get("copy_cluster_to_ram", False)),
            runtime_sh_degree=config.get("runtime_sh_degree"),
            runtime_copy_chunk_rows=int(config.get("runtime_copy_chunk_rows", 1_000_000)),
            runtime_cache=bool(config.get("runtime_cache", True)),
            build_runtime_cache=bool(config.get("build_runtime_cache", True)),
        )
        self.selector = LodSelector(
            self.scene,
            fixed_lod_level=config.get("fixed_lod_level", "lod5"),
            frustum_far_margin=float(config.get("frustum_far_margin", 1.5)),
            lod_mode=config.get("lod_mode", "analytical_sse"),
            geometric_error_scale=float(config.get("geometric_error_scale", 1.0)),
            sse_tau_pixels=float(config.get("sse_tau_pixels", 2.0)),
            geometric_error_source=config.get("geometric_error_source", "block_xy_spacing"),
            lod_fov_override=config.get("lod_fov_override"),
            force_block_ids=config.get("force_block_ids"),
            sort_visible_by_distance=bool(config.get("sort_visible_by_distance", True)),
            selection_fov_margin=float(config.get("selection_fov_margin", 1.0)),
            content_weighted_sse=config.get("content_weighted_sse"),
            sat_use_gpu=bool(config.get("sat_use_gpu", True)),
        )
        self.async_preload = bool(config.get("async_preload", True))
        self.streamer = LodStreamer(
            self.scene,
            device=self.device,
            profile=self.profile,
            async_preload=self.async_preload,
            stream_cache=config.get("stream_cache"),
        )
        self.renderer = LodRenderer(device=self.device)
        print(
            "Viewer render settings: "
            f"render={self.width}x{self.height}, "
            f"fov_axis={self.viewer_fov_axis}, "
            f"image_format={self.viewer_image_format}, "
            f"jpeg_quality={self.viewer_jpeg_quality}, "
            f"lod_mode={self.selector.lod_mode}, "
            f"sse_tau_pixels={self.selector.sse_tau_pixels}, "
            f"async_preload={self.async_preload}"
        )

        self.server = self.viser.ViserServer(
            port=int(config.get("port", 8080)),
            verbose=bool(config.get("verbose", False)),
        )
        if VIEWER_GUI_CREATED:
            raise RuntimeError(
                "RealtimeLodViewer GUI was already created in this process. "
                "Stop the old viewer process before starting a new one."
            )
        VIEWER_GUI_CREATED = True
        self.status = self.server.gui.add_markdown("LoD viewer loading...")
        self.debug_log_file = self.open_debug_log()
        self.add_debug_controls()
        self.add_camera_controls()
        self.add_camera_route_controls()
        self.add_debug_scene_overlays()
        self.add_world_axes()
        self.add_camera_rotation_gizmo()
        self.render_thread = threading.Thread(
            target=self.render_worker,
            name="view_lod_render_worker",
            daemon=True,
        )
        self.render_thread.start()
        self.server.on_client_connect(self.on_client_connect)

    def load_debug_config(self, debug_config):
        visual = debug_config.get("visual", {})
        status = debug_config.get("status", {})
        log = debug_config.get("log", {})
        return SimpleNamespace(
            status_update_interval=float(status.get("update_interval", 0.5)),
            log_enabled=bool(log.get("enabled", False)),
            log_path=log.get("path", "logs/view_lod_debug.log"),
            log_bounds=bool(log.get("bounds", True)),
            log_timing=bool(log.get("timing", True)),
            non_bg_threshold=float(log.get("non_bg_threshold", 0.02)),
            show_scene_bounds=bool(visual.get("scene_bounds", False)),
            show_selected_boxes=bool(visual.get("selected_boxes", False)),
            show_all_boxes=bool(visual.get("all_boxes", False)),
            show_gaussian_bounds=bool(visual.get("gaussian_bounds", False)),
            show_orbit_target=True,
            show_rotation_gizmo=bool(visual.get("camera_rotation_gizmo", True)),
            show_world_axes=bool(visual.get("world_axes", True)),
            orbit_target_size=2.0,
            max_all_boxes=int(visual.get("max_all_boxes", 500)),
            box_line_width=float(visual.get("box_line_width", 2.0)),
            selected_box_line_width=float(visual.get("selected_box_line_width", 5.0)),
            box_color=self.rgb_uint8(visual.get("box_color", [255, 210, 60])),
            selected_box_color=self.rgb_uint8(visual.get("selected_box_color", [255, 40, 40])),
            scene_bounds_color=self.rgb_uint8(visual.get("scene_bounds_color", [0, 220, 255])),
            gaussian_bounds_color=self.rgb_uint8(visual.get("gaussian_bounds_color", [0, 255, 90])),
        )

    def open_debug_log(self):
        if not self.debug.log_enabled:
            return None
        path = Path(self.debug.log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        f = open(path, "a", encoding="utf-8")
        f.write(f"\n# view_lod debug session {datetime.now().isoformat(timespec='seconds')}\n")
        f.flush()
        print(f"Writing viewer debug log to {path}")
        return f

    def on_client_connect(self, client):
        self.active_client = client
        self.configure_initial_camera(client)
        self.update_camera_controls(client, update_inputs=True)
        self.sync_rotation_gizmo_position(self.camera_state(client).orbit_target)

        @client.camera.on_update
        def _(_camera):
            self.request_render(client)

        self.request_render(client)

    def configure_initial_camera(self, client):
        loaded = load_first_camera(self.config)
        if loaded is None:
            self.configure_scene_overview_camera(client)
            return
        c2w, camera_info = loaded
        look_at = self.initial_camera_target(c2w)
        with client.atomic():
            self.set_client_camera_pose(client, c2w, look_at)
            if "camera_angle_x" in camera_info:
                client.camera.fov = float(camera_info["camera_angle_x"])

    def initial_camera_target(self, c2w):
        position = c2w[:3, 3]
        forward = c2w[:3, 2]
        hit = self.ray_scene_bounds_intersection(position, forward)
        if hit is not None:
            return hit
        return position + forward * self.initial_look_distance

    def ray_scene_bounds_intersection(self, origin, direction):
        boxes = self.scene.boxs_vertex.astype(np.float32)
        bounds_min = boxes.reshape(-1, 3).min(axis=0)
        bounds_max = boxes.reshape(-1, 3).max(axis=0)
        t_min = -np.inf
        t_max = np.inf
        for axis in range(3):
            if abs(float(direction[axis])) < 1e-8:
                if origin[axis] < bounds_min[axis] or origin[axis] > bounds_max[axis]:
                    return None
                continue
            inv_d = 1.0 / float(direction[axis])
            t0 = (float(bounds_min[axis]) - float(origin[axis])) * inv_d
            t1 = (float(bounds_max[axis]) - float(origin[axis])) * inv_d
            if t0 > t1:
                t0, t1 = t1, t0
            t_min = max(t_min, t0)
            t_max = min(t_max, t1)
            if t_max < t_min:
                return None
        distance = t_min if t_min > 1e-3 else t_max
        if distance <= 1e-3 or not np.isfinite(distance):
            return None
        return origin + direction * distance

    def scene_bounds_center(self):
        boxes = self.scene.boxs_vertex.astype(np.float32)
        bounds_min = boxes.reshape(-1, 3).min(axis=0)
        bounds_max = boxes.reshape(-1, 3).max(axis=0)
        return (bounds_min + bounds_max) * 0.5

    def configure_scene_overview_camera(self, client):
        boxes = self.scene.boxs_vertex.astype(np.float32)
        bounds_min = boxes.reshape(-1, 3).min(axis=0)
        bounds_max = boxes.reshape(-1, 3).max(axis=0)
        center = (bounds_min + bounds_max) * 0.5
        dims = bounds_max - bounds_min
        fov = float(self.config.get("initial_fov", 0.7))
        aspect = self.width / self.height
        mode = str(self.config.get("initial_view_mode", "oblique")).lower()
        padding = float(self.config.get("initial_view_padding", 1.15))
        if mode == "topdown":
            fit_height = max(float(dims[1]), float(dims[0]) / max(aspect, 1e-6))
            distance = (fit_height * 0.5 / max(math.tan(fov * 0.5), 1e-6)) * padding
            min_distance = float(self.config.get("initial_min_distance", 10.0))
            distance = max(distance, min_distance)
            offset = np.array([0.0, 0.0, distance], dtype=np.float32)
        else:
            diag = float(np.linalg.norm(dims))
            scale = float(self.config.get("initial_oblique_distance_scale", 1.0))
            offset = np.array([0.0, -diag * 0.7 * scale, diag * 0.55 * scale], dtype=np.float32)
        c2w = self.look_at_c2w(center + offset, center)
        with client.atomic():
            self.set_client_camera_pose(client, c2w, center)
            client.camera.fov = fov

    def set_client_camera_pose(self, client, c2w, look_at):
        rotation = self.vt.SO3.from_matrix(c2w[:3, :3])
        client.camera.wxyz = rotation.wxyz
        client.camera.position = np.asarray(c2w[:3, 3], dtype=np.float32)
        client.camera.look_at = np.asarray(look_at, dtype=np.float32)
        client.camera.up_direction = self.visual_up_from_c2w(c2w)

    @staticmethod
    def visual_up_from_c2w(c2w):
        up = -np.asarray(c2w[:3, 1], dtype=np.float32)
        norm = np.linalg.norm(up)
        if norm <= 1e-8:
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return up / norm

    @staticmethod
    def look_at_c2w(position, target, up_hint=np.array([0.0, 1.0, 0.0], dtype=np.float32)):
        position = np.asarray(position, dtype=np.float32)
        target = np.asarray(target, dtype=np.float32)
        up_hint = np.asarray(up_hint, dtype=np.float32)
        forward = target - position
        forward_norm = np.linalg.norm(forward)
        if forward_norm <= 1e-8:
            forward = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        else:
            forward = forward / forward_norm
        if abs(float(np.dot(forward, up_hint))) > 0.98:
            up_hint = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        right = np.cross(forward, up_hint)
        if np.linalg.norm(right) <= 1e-8:
            up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            right = np.cross(forward, up_hint)
        right = right / max(np.linalg.norm(right), 1e-8)
        down = np.cross(forward, right)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, 0] = right
        c2w[:3, 1] = down
        c2w[:3, 2] = forward
        c2w[:3, 3] = position
        return c2w

    def camera_state(self, client):
        camera = client.camera
        position = np.asarray(camera.position, dtype=np.float32)
        orbit_target = np.asarray(camera.look_at, dtype=np.float32)
        rotation = self.vt.SO3(camera.wxyz).as_matrix().astype(np.float32)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = rotation
        c2w[:3, 3] = position
        orbit_distance = float(np.linalg.norm(orbit_target - position))
        if orbit_distance <= 1e-6:
            orbit_distance = self.initial_look_distance
        look_at = position + c2w[:3, 2] * orbit_distance
        k, fov_y = self.viewer_intrinsics_and_fov(float(camera.fov))
        return SimpleNamespace(
            position=position,
            look_at=look_at.astype(np.float32),
            orbit_target=orbit_target,
            aspect=float(camera.aspect),
            fov=fov_y,
            c2w=c2w,
            width=self.width,
            height=self.height,
            k=k,
        )

    def viewer_intrinsics_and_fov(self, viewer_fov):
        if self.viewer_fov_axis == "x":
            focal = self.width / (2.0 * math.tan(viewer_fov / 2.0))
            fov_y = 2.0 * math.atan(self.height / (2.0 * focal))
        else:
            focal = self.height / (2.0 * math.tan(viewer_fov / 2.0))
            fov_y = viewer_fov
        k = np.array(
            [
                [focal, 0.0, self.width / 2.0],
                [0.0, focal, self.height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        return k, float(fov_y)

    def camera_intrinsics(self, camera_state):
        if hasattr(camera_state, "k"):
            return np.asarray(camera_state.k, dtype=np.float32)
        k, _fov_y = self.viewer_intrinsics_and_fov(float(camera_state.fov))
        return k

    def set_background_image(self, client, image):
        if self.viewer_image_format == "jpeg":
            client.scene.set_background_image(
                image,
                format="jpeg",
                jpeg_quality=self.viewer_jpeg_quality,
            )
        else:
            client.scene.set_background_image(image, format=self.viewer_image_format)

    def render_client(self, client):
        self.request_render(client)

    def request_render(self, client):
        camera_state = self.camera_state(client)
        with self.render_condition:
            self.render_request_seq += 1
            self.render_requests[client.client_id] = (
                self.render_request_seq,
                client,
                camera_state,
            )
            self.render_condition.notify()

    def render_worker(self):
        while True:
            with self.render_condition:
                while not self.render_requests:
                    self.render_condition.wait()
                client_id, request = max(
                    self.render_requests.items(),
                    key=lambda item: item[1][0],
                )
                del self.render_requests[client_id]
            _seq, client, camera_state = request
            try:
                self.render_camera_state(client, camera_state)
            except Exception as exc:
                self.status.content = f"Render failed: {type(exc).__name__}: {exc}"
                print(f"Render failed: {type(exc).__name__}: {exc}")

    def render_camera_state(self, client, camera_state):
        with self.lock:
            start = time.perf_counter()
            self.update_camera_controls_from_state(camera_state, update_inputs=False)
            self.update_orbit_target(camera_state.orbit_target)
            self.sync_rotation_gizmo_position(camera_state.orbit_target)
            select_start = time.perf_counter()
            selection = self.selector.select(camera_state, (self.width, self.height))
            select_s = time.perf_counter() - select_start
            overlay_start = time.perf_counter()
            self.update_selected_boxes(selection.block_ids)
            overlay_s = time.perf_counter() - overlay_start
            if not selection.block_ids:
                image = np.full((self.height, self.width, 3), 255, dtype=np.uint8)
                self.set_background_image(client, image)
                forward = self.forward_vector(camera_state)
                self.update_status_content(
                    "No visible LoD blocks.<br/>"
                    f"Camera: {self.format_vec(camera_state.position)}<br/>"
                    f"Look: {self.format_vec(camera_state.look_at)}<br/>"
                    f"Forward: {self.format_vec(forward)}<br/>"
                    f"Frustum far: {selection.frustum_far:.1f}"
                )
                return

            gather_start = time.perf_counter()
            gaussians, gather_stats = self.streamer.gather_with_stats(
                selection.block_ids,
                selection.lod_levels,
            )
            self.update_gaussian_bounds(gaussians[0])
            gather_wall_s = time.perf_counter() - gather_start
            k = self.camera_intrinsics(camera_state)
            try:
                render_start = time.perf_counter()
                rgb = self.renderer.render_rgb(
                    gaussians,
                    camera_state.c2w,
                    k,
                    self.width,
                    self.height,
                    self.background,
                    radius_clip=self.radius_clip,
                )
                render_s = time.perf_counter() - render_start
            except Exception as exc:
                self.status.content = (
                    f"Render failed: {type(exc).__name__}: {exc}<br/>"
                    f"blocks: {len(selection.block_ids)} | "
                    f"estimated gaussians: {selection.estimated_gaussian_count} | "
                    f"lod: {self.lod_counts(selection.lod_levels)}"
                )
                raise
            image_start = time.perf_counter()
            image = self.renderer.rgb_to_uint8(rgb)
            image_s = time.perf_counter() - image_start
            set_bg_start = time.perf_counter()
            self.set_background_image(client, image)
            set_bg_s = time.perf_counter() - set_bg_start
            elapsed = max(time.perf_counter() - start, 1e-6)
            profile_text = self.profile_summary(
                total_s=elapsed,
                select_s=select_s,
                overlay_s=overlay_s,
                gather_stats=gather_stats,
                render_s=render_s,
                image_s=image_s,
                set_bg_s=set_bg_s,
            )
            block_names = self.scene.block_records(selection.block_ids)
            names = ", ".join(str(item["name"] or item["id"]) for item in block_names[:8])
            if len(block_names) > 8:
                names += ", ..."
            lod_counts = self.lod_counts(selection.lod_levels)
            forward = self.forward_vector(camera_state)
            self.update_status_content(
                self.compact_status_text(
                    fps=1.0 / elapsed,
                    gaussian_count=gaussians[0].shape[0],
                    camera_position=camera_state.position,
                )
            )
            self.write_debug_log(
                selection=selection,
                gaussians=gaussians,
                rgb=rgb,
                camera_state=camera_state,
                profile_text=profile_text,
                gather_wall_s=gather_wall_s,
                render_s=render_s,
                elapsed=elapsed,
                lod_counts=lod_counts,
                block_names=names,
                forward=forward,
            )

    def add_debug_scene_overlays(self):
        self.clear_static_debug_overlays()
        boxes = self.scene.boxs_vertex.astype(np.float32)
        if self.debug.show_scene_bounds:
            self.add_bounds_box(boxes)
        if not self.debug.show_all_boxes:
            return

        if boxes.shape[0] > self.debug.max_all_boxes:
            print(
                f"Skip drawing all block boxes: count={boxes.shape[0]} exceeds "
                f"debug.visual.max_all_boxes={self.debug.max_all_boxes}"
            )
            return
        self.add_all_block_boxes(boxes)

    def add_all_block_boxes(self, boxes):
        self.all_boxes_handle = self.add_box_segments(
            "/lod_debug/block_boxes",
            boxes,
            self.debug.box_color,
            self.debug.box_line_width,
        )
        print("Added LoD debug block boxes.")

    def add_bounds_box(self, boxes):
        bounds_min = boxes.reshape(-1, 3).min(axis=0)
        bounds_max = boxes.reshape(-1, 3).max(axis=0)
        center = (bounds_min + bounds_max) * 0.5
        dims = bounds_max - bounds_min
        self.bounds_box_handle = self.server.scene.add_box(
            "/lod_debug/scene_bounds",
            color=tuple(int(v) for v in self.debug.scene_bounds_color),
            dimensions=dims,
            position=center,
            wireframe=True,
            opacity=0.35,
            visible=True,
        )

    def update_selected_boxes(self, block_ids):
        if not self.debug.show_selected_boxes:
            self.remove_selected_boxes()
            return
        self.remove_selected_boxes()
        if not block_ids:
            return
        boxes = self.scene.boxs_vertex[np.asarray(block_ids, dtype=np.int64)].astype(
            np.float32
        )
        self.selected_box_handle = self.add_box_segments(
            "/lod_debug/selected_block_boxes",
            boxes,
            self.debug.selected_box_color,
            self.debug.selected_box_line_width,
        )

    def update_gaussian_bounds(self, means):
        if not self.debug.show_gaussian_bounds:
            self.remove_gaussian_bounds()
            return
        self.remove_gaussian_bounds()
        if means is None or means.shape[0] == 0:
            return
        mins = means.min(dim=0).values.detach().cpu().numpy()
        maxs = means.max(dim=0).values.detach().cpu().numpy()
        box = self.aabb_vertices(mins, maxs)[None, :, :].astype(np.float32)
        self.gaussian_bounds_handle = self.add_box_segments(
            "/lod_debug/gaussian_bounds",
            box,
            self.debug.gaussian_bounds_color,
            self.debug.selected_box_line_width,
        )

    def add_box_segments(self, name, boxes, color, line_width):
        segments = boxes[:, BOX_EDGE_INDICES, :].reshape(-1, 2, 3)
        colors = np.tile(
            np.array([color, color], dtype=np.uint8),
            (segments.shape[0], 1, 1),
        )
        return self.server.scene.add_line_segments(
            name,
            points=segments,
            colors=colors,
            line_width=line_width,
            visible=True,
        )

    def add_debug_controls(self):
        with self.server.gui.add_folder("Debug"):
            selected_boxes = self.server.gui.add_checkbox(
                "Selected block boxes",
                initial_value=self.debug.show_selected_boxes,
            )
            scene_bounds = self.server.gui.add_checkbox(
                "Scene bounds",
                initial_value=self.debug.show_scene_bounds,
            )
            all_boxes = self.server.gui.add_checkbox(
                "All block boxes",
                initial_value=self.debug.show_all_boxes,
            )
            gaussian_bounds = self.server.gui.add_checkbox(
                "Gaussian bounds",
                initial_value=self.debug.show_gaussian_bounds,
            )
            orbit_target = self.server.gui.add_checkbox(
                "Orbit target",
                initial_value=self.debug.show_orbit_target,
            )
            rotation_gizmo = self.server.gui.add_checkbox(
                "Camera rotation rings",
                initial_value=self.debug.show_rotation_gizmo,
            )
            world_axes = self.server.gui.add_checkbox(
                "World axes",
                initial_value=self.debug.show_world_axes,
            )

        @selected_boxes.on_update
        def _(_event):
            self.debug.show_selected_boxes = bool(selected_boxes.value)
            if not self.debug.show_selected_boxes:
                self.remove_selected_boxes()

        @scene_bounds.on_update
        def _(_event):
            self.debug.show_scene_bounds = bool(scene_bounds.value)
            self.add_debug_scene_overlays()

        @all_boxes.on_update
        def _(_event):
            self.debug.show_all_boxes = bool(all_boxes.value)
            self.add_debug_scene_overlays()

        @gaussian_bounds.on_update
        def _(_event):
            self.debug.show_gaussian_bounds = bool(gaussian_bounds.value)
            if not self.debug.show_gaussian_bounds:
                self.remove_gaussian_bounds()

        @orbit_target.on_update
        def _(_event):
            self.debug.show_orbit_target = bool(orbit_target.value)
            if not self.debug.show_orbit_target:
                self.remove_orbit_target()

        @rotation_gizmo.on_update
        def _(_event):
            self.debug.show_rotation_gizmo = bool(rotation_gizmo.value)
            self.set_rotation_gizmo_visible(self.debug.show_rotation_gizmo)

        @world_axes.on_update
        def _(_event):
            self.debug.show_world_axes = bool(world_axes.value)
            self.set_world_axes_visible(self.debug.show_world_axes)

    def add_camera_controls(self):
        with self.server.gui.add_folder("Camera"):
            self.camera_pose_text = self.server.gui.add_markdown("No camera connected.")
            self.camera_position_inputs = self.add_vec3_number_inputs(
                "Position",
                on_change=lambda: self.apply_camera_inputs(use_forward=False),
            )
            self.camera_look_at_inputs = self.add_vec3_number_inputs(
                "Look-at",
                on_change=lambda: self.apply_camera_inputs(use_forward=False),
            )
            self.camera_forward_inputs = self.add_vec3_number_inputs(
                "Forward",
                on_change=lambda: self.apply_camera_inputs(use_forward=True),
            )
            sync_button = self.server.gui.add_button("Sync from current view")
            apply_look_button = self.server.gui.add_button("Apply position + look-at")
            apply_forward_button = self.server.gui.add_button("Apply position + forward")
            roll_cw_button = self.server.gui.add_button("Roll clockwise 90")
            roll_ccw_button = self.server.gui.add_button("Roll counterclockwise 90")
            refresh_button = self.server.gui.add_button("Refresh render")

        @sync_button.on_click
        def _(_event):
            if self.active_client is not None:
                self.update_camera_controls(self.active_client, update_inputs=True)

        @apply_look_button.on_click
        def _(_event):
            self.apply_camera_inputs(use_forward=False)

        @apply_forward_button.on_click
        def _(_event):
            self.apply_camera_inputs(use_forward=True)

        @roll_cw_button.on_click
        def _(_event):
            self.roll_active_camera(-math.pi * 0.5)

        @roll_ccw_button.on_click
        def _(_event):
            self.roll_active_camera(math.pi * 0.5)

        @refresh_button.on_click
        def _(_event):
            if self.active_client is not None:
                self.render_client(self.active_client)

    def add_camera_route_controls(self):
        with self.server.gui.add_folder("Camera Route"):
            self.camera_route_status = self.server.gui.add_markdown(
                "Keyframes: 0<br/>Saved: n/a"
            )
            self.camera_route_frames_between = self.server.gui.add_number(
                "Frames between keyframes",
                initial_value=30,
                step=1,
            )
            add_keyframe_button = self.server.gui.add_button("Add keyframe at end")
            self.camera_route_selected_index = self.server.gui.add_number(
                "Selected keyframe",
                initial_value=0,
                step=1,
            )
            go_keyframe_button = self.server.gui.add_button("Go to selected")
            replace_keyframe_button = self.server.gui.add_button("Replace selected")
            add_after_button = self.server.gui.add_button("Add after selected")
            delete_keyframe_button = self.server.gui.add_button("Delete selected")
            clear_button = self.server.gui.add_button("Clear keyframes")
            self.camera_route_list = self.server.gui.add_markdown("No keyframes.")
            self.camera_route_import_path = self.add_text_input(
                "Import transforms JSON",
                initial_value="",
            )
            import_route_button = self.server.gui.add_button("Import JSON")
            save_route_button = self.server.gui.add_button("Save route JSON")

        @add_keyframe_button.on_click
        def _(_event):
            self.add_camera_route_keyframe()

        @self.camera_route_frames_between.on_update
        def _(_event):
            self.update_camera_route_status()

        @self.camera_route_selected_index.on_update
        def _(_event):
            if self.camera_route_keyframes and not self.updating_camera_route_controls:
                self.set_selected_camera_route_index(self.selected_camera_route_index())

        @go_keyframe_button.on_click
        def _(_event):
            self.go_to_camera_route_keyframe(self.selected_camera_route_index())

        @replace_keyframe_button.on_click
        def _(_event):
            self.replace_camera_route_keyframe(self.selected_camera_route_index())

        @add_after_button.on_click
        def _(_event):
            self.add_camera_route_keyframe(insert_after=self.selected_camera_route_index())

        @delete_keyframe_button.on_click
        def _(_event):
            self.delete_camera_route_keyframe(self.selected_camera_route_index())

        @clear_button.on_click
        def _(_event):
            self.camera_route_keyframes.clear()
            self.update_camera_route_status()

        @import_route_button.on_click
        def _(_event):
            self.import_camera_route_json()

        @save_route_button.on_click
        def _(_event):
            self.save_camera_route_json()

    def add_text_input(self, label, initial_value=""):
        add_text = getattr(self.server.gui, "add_text", None)
        if add_text is not None:
            try:
                return add_text(label, initial_value=initial_value)
            except TypeError:
                return add_text(label, value=initial_value)
        add_text = getattr(self.server.gui, "add_text_input", None)
        if add_text is not None:
            try:
                return add_text(label, initial_value=initial_value)
            except TypeError:
                return add_text(label, value=initial_value)
        raise RuntimeError("Installed viser does not expose a text input control.")

    def add_vec3_number_inputs(self, prefix, on_change):
        handles = [
            self.server.gui.add_number(
                f"{prefix} {axis}",
                initial_value=initial,
                step=0.0001,
            )
            for axis, initial in zip(("x", "y", "z"), (0.0, 0.0, 0.0))
        ]
        for handle in handles:
            @handle.on_update
            def _(_event, callback=on_change):
                if (
                    not self.updating_camera_inputs
                    and time.perf_counter() >= self.ignore_camera_input_updates_until
                ):
                    callback()
        return handles

    def update_camera_controls(self, client, update_inputs=False):
        self.update_camera_controls_from_state(
            self.camera_state(client),
            update_inputs=update_inputs,
        )

    def update_camera_controls_from_state(self, camera_state, update_inputs=False):
        if self.camera_pose_text is None:
            return
        forward = self.forward_vector(camera_state)
        self.camera_pose_text.content = (
            f"Position: {self.format_vec_precise(camera_state.position)}<br/>"
            f"Look-at: {self.format_vec_precise(camera_state.look_at)}<br/>"
            f"Forward: {self.format_vec_precise(forward)}"
        )
        if not update_inputs:
            return
        self.updating_camera_inputs = True
        self.ignore_camera_input_updates_until = time.perf_counter() + 0.25
        try:
            self.set_vec3_inputs(self.camera_position_inputs, camera_state.position)
            self.set_vec3_inputs(self.camera_look_at_inputs, camera_state.look_at)
            self.set_vec3_inputs(self.camera_forward_inputs, forward)
        finally:
            self.updating_camera_inputs = False

    def apply_camera_inputs(self, use_forward):
        if self.updating_camera_inputs:
            return
        client = self.active_client
        if client is None:
            self.status.content = "No active viewer client."
            return
        try:
            position = self.get_vec3_inputs(self.camera_position_inputs)
            if use_forward:
                forward = self.get_vec3_inputs(self.camera_forward_inputs)
                norm = np.linalg.norm(forward)
                if norm <= 1e-8:
                    raise ValueError("Forward xyz must not be zero.")
                forward = forward / norm
                current_distance = np.linalg.norm(
                    np.asarray(client.camera.look_at, dtype=np.float32)
                    - np.asarray(client.camera.position, dtype=np.float32)
                )
                if current_distance <= 1e-6:
                    current_distance = self.initial_look_distance
                look_at = position + forward * current_distance
            else:
                look_at = self.get_vec3_inputs(self.camera_look_at_inputs)
                if np.linalg.norm(look_at - position) <= 1e-8:
                    raise ValueError("Look-at xyz must differ from Position xyz.")

            c2w = self.look_at_c2w(position, look_at)
            with client.atomic():
                self.set_client_camera_pose(client, c2w, look_at)
            self.update_camera_controls(client, update_inputs=True)
            self.render_client(client)
        except Exception as exc:
            self.status.content = f"Camera input error: {type(exc).__name__}: {exc}"

    def roll_active_camera(self, angle_rad):
        client = self.active_client
        if client is None:
            self.status.content = "No active viewer client."
            return
        camera_state = self.camera_state(client)
        c2w = camera_state.c2w.copy()
        forward = c2w[:3, 2].astype(np.float32)
        right = c2w[:3, 0].astype(np.float32)
        down = c2w[:3, 1].astype(np.float32)
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        c2w[:3, 0] = right * cos_a + down * sin_a
        c2w[:3, 1] = -right * sin_a + down * cos_a
        c2w[:3, 2] = forward
        with client.atomic():
            self.set_client_camera_pose(client, c2w, camera_state.orbit_target)
        self.update_camera_controls(client, update_inputs=False)
        self.render_client(client)

    def rotate_active_camera_world(self, delta_rot):
        client = self.active_client
        if client is None:
            self.status.content = "No active viewer client."
            return
        camera_state = self.camera_state(client)
        c2w = camera_state.c2w.copy()
        orbit_target = camera_state.orbit_target.astype(np.float32)
        position = c2w[:3, 3].astype(np.float32)
        target_offset = position - orbit_target
        if np.linalg.norm(target_offset) <= 1e-6:
            target_offset = -c2w[:3, 2].astype(np.float32) * self.initial_look_distance
        c2w[:3, :3] = delta_rot @ c2w[:3, :3]
        c2w[:3, 3] = orbit_target + delta_rot @ target_offset
        with client.atomic():
            self.set_client_camera_pose(client, c2w, orbit_target)
        self.sync_rotation_gizmo_position(orbit_target)
        self.update_camera_controls(client, update_inputs=False)
        self.render_client(client)

    def add_camera_route_keyframe(self, insert_after=None):
        client = self.active_client
        if client is None:
            self.status.content = "No active viewer client."
            return
        keyframe = self.client_camera_keyframe(client)
        if insert_after is None or not self.camera_route_keyframes:
            self.camera_route_keyframes.append(keyframe)
            selected = len(self.camera_route_keyframes) - 1
        else:
            selected = max(0, min(int(insert_after), len(self.camera_route_keyframes) - 1))
            self.camera_route_keyframes.insert(selected + 1, keyframe)
            selected += 1
        self.reindex_camera_route_keyframes()
        self.set_selected_camera_route_index(selected)
        self.update_camera_route_status()

    def client_camera_keyframe(self, client):
        camera_state = self.camera_state(client)
        return {
            "position": camera_state.position.astype(float).tolist(),
            "look_at": camera_state.look_at.astype(float).tolist(),
            "orbit_target": camera_state.orbit_target.astype(float).tolist(),
            "wxyz": np.asarray(client.camera.wxyz, dtype=np.float32).astype(float).tolist(),
            "fov": float(client.camera.fov),
            "aspect": float(client.camera.aspect),
            "c2w": camera_state.c2w.astype(float).tolist(),
        }

    def selected_camera_route_index(self):
        if self.camera_route_selected_index is None:
            return 0
        if not self.camera_route_keyframes:
            return 0
        index = int(round(float(self.camera_route_selected_index.value)))
        return max(0, min(index, len(self.camera_route_keyframes) - 1))

    def set_selected_camera_route_index(self, index):
        if self.camera_route_selected_index is None:
            return
        if self.camera_route_keyframes:
            index = max(0, min(int(index), len(self.camera_route_keyframes) - 1))
        else:
            index = 0
        if int(round(float(self.camera_route_selected_index.value))) == index:
            return
        self.updating_camera_route_controls = True
        try:
            self.camera_route_selected_index.value = index
        finally:
            self.updating_camera_route_controls = False

    def replace_camera_route_keyframe(self, index):
        client = self.active_client
        if client is None:
            self.status.content = "No active viewer client."
            return
        if not self.camera_route_keyframes:
            self.add_camera_route_keyframe()
            return
        index = max(0, min(int(index), len(self.camera_route_keyframes) - 1))
        self.camera_route_keyframes[index] = self.client_camera_keyframe(client)
        self.reindex_camera_route_keyframes()
        self.set_selected_camera_route_index(index)
        self.update_camera_route_status()

    def delete_camera_route_keyframe(self, index):
        if not self.camera_route_keyframes:
            self.update_camera_route_status()
            return
        index = max(0, min(int(index), len(self.camera_route_keyframes) - 1))
        self.camera_route_keyframes.pop(index)
        self.reindex_camera_route_keyframes()
        self.set_selected_camera_route_index(min(index, len(self.camera_route_keyframes) - 1))
        self.update_camera_route_status()

    def go_to_camera_route_keyframe(self, index):
        client = self.active_client
        if client is None:
            self.status.content = "No active viewer client."
            return
        if not self.camera_route_keyframes:
            self.status.content = "No camera route keyframes."
            return
        index = max(0, min(int(index), len(self.camera_route_keyframes) - 1))
        keyframe = self.camera_route_keyframes[index]
        c2w = np.asarray(keyframe["c2w"], dtype=np.float32)
        look_at = np.asarray(keyframe.get("orbit_target", keyframe["look_at"]), dtype=np.float32)
        with client.atomic():
            self.set_client_camera_pose(client, c2w, look_at)
            if "fov" in keyframe:
                client.camera.fov = float(keyframe["fov"])
        self.set_selected_camera_route_index(index)
        self.update_camera_controls(client, update_inputs=True)
        self.render_client(client)

    def reindex_camera_route_keyframes(self):
        for index, keyframe in enumerate(self.camera_route_keyframes):
            keyframe["index"] = index

    def save_camera_route_json(self):
        if not self.camera_route_keyframes:
            self.add_camera_route_keyframe()
            if not self.camera_route_keyframes:
                return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        route_name = f"ui_route_{timestamp}"
        output_dir = Path(self.camera_route_output_dir)
        output_path = output_dir / f"transforms_{route_name}.json"
        camera_info = self.camera_route_to_json(route_name)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(camera_info, f, ensure_ascii=False, indent=2)
        self.update_camera_route_status(saved_path=output_path)
        print(f"Saved camera route JSON to {output_path}")

    def camera_route_to_json(self, route_name):
        if not self.camera_route_keyframes:
            raise ValueError("No camera route keyframes to save.")
        fov_x = self.horizontal_fov_from_keyframe(self.camera_route_keyframes[0])
        focal = self.width / (2.0 * math.tan(fov_x * 0.5))
        frames = []
        route_keyframes = self.interpolated_camera_route_keyframes()
        for index, keyframe in enumerate(route_keyframes):
            c2w = np.asarray(keyframe["c2w"], dtype=np.float32).copy()
            transform_matrix = c2w.copy()
            transform_matrix[:3, 1:3] *= -1
            frames.append(
                {
                    "file_path": f"{route_name}/{index:06d}",
                    "transform_matrix": transform_matrix.astype(float).tolist(),
                }
            )
        return {
            "camera_angle_x": fov_x,
            "fl_x": focal,
            "fl_y": focal,
            "cx": self.width * 0.5,
            "cy": self.height * 0.5,
            "w": self.width,
            "h": self.height,
            "frames": frames,
        }

    def interpolated_camera_route_keyframes(self):
        if len(self.camera_route_keyframes) <= 1:
            return list(self.camera_route_keyframes)
        frames_between = self.camera_route_frames_between_count()
        if frames_between <= 0:
            return list(self.camera_route_keyframes)
        output = []
        for start, end in zip(self.camera_route_keyframes[:-1], self.camera_route_keyframes[1:]):
            output.append(start)
            for step in range(1, frames_between + 1):
                t = step / float(frames_between + 1)
                output.append(self.interpolate_camera_keyframes(start, end, t))
        output.append(self.camera_route_keyframes[-1])
        return output

    def camera_route_frames_between_count(self):
        if self.camera_route_frames_between is None:
            return 0
        return max(0, int(round(float(self.camera_route_frames_between.value))))

    def interpolate_camera_keyframes(self, start, end, t):
        start_pos = np.asarray(start["position"], dtype=np.float32)
        end_pos = np.asarray(end["position"], dtype=np.float32)
        position = (1.0 - t) * start_pos + t * end_pos
        start_q = np.asarray(start["wxyz"], dtype=np.float32)
        end_q = np.asarray(end["wxyz"], dtype=np.float32)
        wxyz = self.slerp_wxyz(start_q, end_q, t)
        rotation = self.vt.SO3(wxyz).as_matrix().astype(np.float32)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = rotation
        c2w[:3, 3] = position
        start_target = np.asarray(start.get("orbit_target", start["look_at"]), dtype=np.float32)
        end_target = np.asarray(end.get("orbit_target", end["look_at"]), dtype=np.float32)
        orbit_target = (1.0 - t) * start_target + t * end_target
        fov = (1.0 - t) * float(start.get("fov", 0.0)) + t * float(end.get("fov", 0.0))
        aspect = (1.0 - t) * float(start.get("aspect", 1.0)) + t * float(end.get("aspect", 1.0))
        orbit_distance = float(np.linalg.norm(orbit_target - position))
        if orbit_distance <= 1e-6:
            orbit_distance = self.initial_look_distance
        look_at = position + c2w[:3, 2] * orbit_distance
        return {
            "position": position.astype(float).tolist(),
            "look_at": look_at.astype(float).tolist(),
            "orbit_target": orbit_target.astype(float).tolist(),
            "wxyz": wxyz.astype(float).tolist(),
            "fov": fov,
            "aspect": aspect,
            "c2w": c2w.astype(float).tolist(),
        }

    @staticmethod
    def slerp_wxyz(start, end, t):
        start = np.asarray(start, dtype=np.float32)
        end = np.asarray(end, dtype=np.float32)
        start = start / max(np.linalg.norm(start), 1e-8)
        end = end / max(np.linalg.norm(end), 1e-8)
        dot = float(np.dot(start, end))
        if dot < 0.0:
            end = -end
            dot = -dot
        if dot > 0.9995:
            result = start + t * (end - start)
            return result / max(np.linalg.norm(result), 1e-8)
        theta_0 = math.acos(max(-1.0, min(1.0, dot)))
        theta = theta_0 * t
        sin_theta = math.sin(theta)
        sin_theta_0 = math.sin(theta_0)
        scale_start = math.cos(theta) - dot * sin_theta / sin_theta_0
        scale_end = sin_theta / sin_theta_0
        return scale_start * start + scale_end * end

    def import_camera_route_json(self):
        if self.camera_route_import_path is None:
            self.status.content = "No import path control is available."
            return
        path_text = str(self.camera_route_import_path.value).strip()
        if not path_text:
            self.status.content = "Camera route import path is empty."
            return
        path = Path(path_text)
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                camera_info = json.load(f)
            imported = self.keyframes_from_camera_json(camera_info)
        except Exception as exc:
            self.status.content = f"Import failed: {type(exc).__name__}: {exc}"
            return
        self.camera_route_keyframes = imported
        self.reindex_camera_route_keyframes()
        self.set_selected_camera_route_index(0)
        self.update_camera_route_status(saved_path=f"imported {path}")

    def keyframes_from_camera_json(self, camera_info):
        frames = camera_info.get("frames", [])
        if not frames:
            raise ValueError("camera JSON has no frames.")
        fov = camera_info.get("camera_angle_x")
        if fov is None:
            width = float(camera_info["w"])
            fov = 2.0 * math.atan(width / (2.0 * float(camera_info["fl_x"])))
        aspect = float(camera_info.get("w", self.width)) / float(camera_info.get("h", self.height))
        keyframes = []
        for frame in frames:
            c2w = np.asarray(frame["transform_matrix"], dtype=np.float32).copy()
            c2w[:3, 1:3] *= -1
            position = c2w[:3, 3].astype(np.float32)
            forward = c2w[:3, 2].astype(np.float32)
            orbit_target = position + forward * self.initial_look_distance
            wxyz = self.vt.SO3.from_matrix(c2w[:3, :3]).wxyz
            keyframes.append(
                {
                    "position": position.astype(float).tolist(),
                    "look_at": orbit_target.astype(float).tolist(),
                    "orbit_target": orbit_target.astype(float).tolist(),
                    "wxyz": np.asarray(wxyz, dtype=np.float32).astype(float).tolist(),
                    "fov": float(fov),
                    "aspect": float(aspect),
                    "c2w": c2w.astype(float).tolist(),
                    "source_file_path": frame.get("file_path"),
                }
            )
        return keyframes

    def horizontal_fov_from_keyframe(self, keyframe):
        fov = float(keyframe.get("fov", 0.0))
        if self.viewer_fov_axis == "x":
            return fov
        aspect = float(keyframe.get("aspect", self.width / max(self.height, 1)))
        return 2.0 * math.atan(math.tan(fov * 0.5) * aspect)

    def update_camera_route_status(self, saved_path=None):
        if self.camera_route_status is None:
            return
        saved_text = "n/a" if saved_path is None else str(saved_path)
        exported_count = len(self.interpolated_camera_route_keyframes())
        self.camera_route_status.content = (
            f"Keyframes: {len(self.camera_route_keyframes)}<br/>"
            f"Export frames: {exported_count}<br/>"
            f"Output dir: {self.camera_route_output_dir}<br/>"
            f"Saved: {saved_text}"
        )
        if self.camera_route_list is not None:
            self.camera_route_list.content = self.camera_route_list_text()

    def camera_route_list_text(self):
        if not self.camera_route_keyframes:
            return "No keyframes."
        lines = []
        for keyframe in self.camera_route_keyframes[:30]:
            index = int(keyframe.get("index", len(lines)))
            position = self.format_vec_precise(np.asarray(keyframe["position"], dtype=np.float32))
            source = keyframe.get("source_file_path")
            source_text = "" if source is None else f" | {source}"
            lines.append(f"{index}: {position}{source_text}")
        if len(self.camera_route_keyframes) > 30:
            lines.append(f"... {len(self.camera_route_keyframes) - 30} more")
        return "<br/>".join(lines)

    @staticmethod
    def get_vec3_inputs(handles):
        return np.asarray([float(handle.value) for handle in handles], dtype=np.float32)

    @staticmethod
    def set_vec3_inputs(handles, vec):
        for handle, value in zip(handles, vec):
            rounded = round(float(value), 4)
            if abs(float(handle.value) - rounded) > 1e-4:
                handle.value = rounded

    @staticmethod
    def format_vec_csv(vec):
        return ", ".join(f"{float(v):.6f}" for v in vec)

    @staticmethod
    def format_vec_precise(vec):
        return "[" + ", ".join(f"{float(v):.4f}" for v in vec) + "]"

    def clear_static_debug_overlays(self):
        if self.bounds_box_handle is not None:
            self.bounds_box_handle.remove()
            self.bounds_box_handle = None
        if self.all_boxes_handle is not None:
            self.all_boxes_handle.remove()
            self.all_boxes_handle = None

    def remove_selected_boxes(self):
        if self.selected_box_handle is not None:
            self.selected_box_handle.remove()
            self.selected_box_handle = None

    def remove_gaussian_bounds(self):
        if self.gaussian_bounds_handle is not None:
            self.gaussian_bounds_handle.remove()
            self.gaussian_bounds_handle = None

    def update_orbit_target(self, camera):
        if not self.debug.show_orbit_target:
            self.remove_orbit_target()
            return
        target = np.asarray(camera, dtype=np.float32)
        size = float(self.debug.orbit_target_size)
        x = np.array([size, 0.0, 0.0], dtype=np.float32)
        y = np.array([0.0, size, 0.0], dtype=np.float32)
        z = np.array([0.0, 0.0, size], dtype=np.float32)
        cross_segments = np.array(
            [
                [target - x, target + x],
                [target - y, target + y],
                [target - z, target + z],
            ],
            dtype=np.float32,
        )
        cross_colors = np.array(
            [
                [[255, 70, 70], [255, 70, 70]],
                [[70, 255, 120], [70, 255, 120]],
                [[80, 160, 255], [80, 160, 255]],
            ],
            dtype=np.uint8,
        )
        if self.orbit_target_handle is not None:
            self.orbit_target_handle.remove()
        self.orbit_target_handle = self.server.scene.add_line_segments(
            "/lod_debug/orbit_target",
            points=cross_segments,
            colors=cross_colors,
            line_width=4.0,
            visible=True,
        )

    def remove_orbit_target(self):
        if self.orbit_target_handle is not None:
            self.orbit_target_handle.remove()
            self.orbit_target_handle = None

    def add_world_axes(self):
        axis_len = 12.0
        origin = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        points = np.array(
            [
                [origin, [axis_len, 0.0, 0.0]],
                [origin, [0.0, axis_len, 0.0]],
                [origin, [0.0, 0.0, axis_len]],
                [[-0.6, 0.0, 0.0], [0.6, 0.0, 0.0]],
                [[0.0, -0.6, 0.0], [0.0, 0.6, 0.0]],
                [[0.0, 0.0, -0.6], [0.0, 0.0, 0.6]],
            ],
            dtype=np.float32,
        )
        colors = np.array(
            [
                [[255, 60, 60], [255, 60, 60]],
                [[60, 230, 90], [60, 230, 90]],
                [[80, 150, 255], [80, 150, 255]],
                [[255, 255, 255], [255, 255, 255]],
                [[255, 255, 255], [255, 255, 255]],
                [[255, 255, 255], [255, 255, 255]],
            ],
            dtype=np.uint8,
        )
        self.world_axes_handle = self.server.scene.add_line_segments(
            "/lod_debug/world_axes",
            points=points,
            colors=colors,
            line_width=5.0,
            visible=self.debug.show_world_axes,
        )
        self.add_scene_label("/lod_debug/world_axes_label_x", "X", [axis_len, 0.0, 0.0])
        self.add_scene_label("/lod_debug/world_axes_label_y", "Y", [0.0, axis_len, 0.0])
        self.add_scene_label("/lod_debug/world_axes_label_z", "Z", [0.0, 0.0, axis_len])
        self.add_scene_label("/lod_debug/world_axes_label_o", "O", [0.0, 0.0, 0.0])
        self.set_world_axes_visible(self.debug.show_world_axes)

    def add_scene_label(self, name, text, position):
        add_label = getattr(self.server.scene, "add_label", None)
        if add_label is None:
            return
        try:
            handle = add_label(name, text=text, position=np.asarray(position, dtype=np.float32))
            self.set_handle_visible(handle, self.debug.show_world_axes)
            self.world_label_handles.append(handle)
        except TypeError:
            try:
                handle = add_label(name, text, np.asarray(position, dtype=np.float32))
                self.set_handle_visible(handle, self.debug.show_world_axes)
                self.world_label_handles.append(handle)
            except TypeError:
                return

    def set_world_axes_visible(self, visible):
        self.set_handle_visible(self.world_axes_handle, visible)
        for handle in self.world_label_handles:
            self.set_handle_visible(handle, visible)

    @staticmethod
    def set_handle_visible(handle, visible):
        if handle is None:
            return
        try:
            handle.visible = bool(visible)
        except Exception:
            return

    def add_camera_rotation_gizmo(self):
        center = self.scene_bounds_center()
        boxes = self.scene.boxs_vertex.astype(np.float32)
        dims = boxes.reshape(-1, 3).max(axis=0) - boxes.reshape(-1, 3).min(axis=0)
        scale = float(np.clip(np.linalg.norm(dims) * 0.08, 5.0, 35.0))
        self.camera_rotation_gizmo_handle = self.server.scene.add_transform_controls(
            "/lod_debug/camera_rotation_rings",
            scale=scale,
            line_width=4.0,
            fixed=False,
            active_axes=(True, True, True),
            disable_axes=True,
            disable_sliders=True,
            disable_rotations=False,
            depth_test=False,
            opacity=0.85,
            wxyz=(1.0, 0.0, 0.0, 0.0),
            position=center,
            visible=self.debug.show_rotation_gizmo,
        )
        self.rotation_gizmo_prev_wxyz = np.asarray(
            self.camera_rotation_gizmo_handle.wxyz,
            dtype=np.float32,
        )

        @self.camera_rotation_gizmo_handle.on_drag_start
        def _(_event):
            self.rotation_gizmo_prev_wxyz = np.asarray(
                self.camera_rotation_gizmo_handle.wxyz,
                dtype=np.float32,
            )

        @self.camera_rotation_gizmo_handle.on_update
        def _(_event):
            if self.updating_rotation_gizmo:
                return
            self.apply_rotation_gizmo()

        @self.camera_rotation_gizmo_handle.on_drag_end
        def _(_event):
            self.reset_rotation_gizmo()

    def set_rotation_gizmo_visible(self, visible):
        self.set_handle_visible(self.camera_rotation_gizmo_handle, visible)

    def sync_rotation_gizmo_position(self, target):
        if self.camera_rotation_gizmo_handle is None:
            return
        self.updating_rotation_gizmo = True
        try:
            self.camera_rotation_gizmo_handle.position = np.asarray(target, dtype=np.float32)
        finally:
            self.updating_rotation_gizmo = False

    def reset_rotation_gizmo(self):
        if self.camera_rotation_gizmo_handle is None:
            return
        self.updating_rotation_gizmo = True
        try:
            self.camera_rotation_gizmo_handle.wxyz = np.array(
                [1.0, 0.0, 0.0, 0.0],
                dtype=np.float32,
            )
            self.rotation_gizmo_prev_wxyz = np.asarray(
                self.camera_rotation_gizmo_handle.wxyz,
                dtype=np.float32,
            )
        finally:
            self.updating_rotation_gizmo = False

    def apply_rotation_gizmo(self):
        client = self.active_client
        handle = self.camera_rotation_gizmo_handle
        if client is None or handle is None:
            return
        current_wxyz = np.asarray(handle.wxyz, dtype=np.float32)
        prev_rot = self.vt.SO3(self.rotation_gizmo_prev_wxyz).as_matrix()
        current_rot = self.vt.SO3(current_wxyz).as_matrix()
        delta_rot = current_rot @ prev_rot.T
        if np.allclose(delta_rot, np.eye(3), atol=1e-6):
            return
        self.rotation_gizmo_prev_wxyz = current_wxyz
        self.rotate_active_camera_world(delta_rot)

    @staticmethod
    def aabb_vertices(mins, maxs):
        x0, y0, z0 = mins
        x1, y1, z1 = maxs
        return np.array(
            [
                [x0, y0, z0],
                [x1, y0, z0],
                [x1, y1, z0],
                [x0, y1, z0],
                [x0, y0, z1],
                [x1, y0, z1],
                [x1, y1, z1],
                [x0, y1, z1],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def format_vec(vec):
        return "[" + ", ".join(f"{float(v):.2f}" for v in vec) + "]"

    def render_bounds_diagnostics(self, selection, gaussians, rgb, camera_state):
        boxes = self.scene.boxs_vertex[np.asarray(selection.block_ids, dtype=np.int64)]
        box_min = boxes.reshape(-1, 3).min(axis=0)
        box_max = boxes.reshape(-1, 3).max(axis=0)
        means = gaussians[0]
        gaussian_min = means.min(dim=0).values.detach().cpu().numpy()
        gaussian_max = means.max(dim=0).values.detach().cpu().numpy()
        background = np.asarray(self.background, dtype=np.float32).reshape(1, 1, 3)
        diff = np.abs(rgb - background).max(axis=2)
        mask = diff > self.debug.non_bg_threshold
        if np.any(mask):
            ys, xs = np.where(mask)
            image_bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            coverage = float(mask.mean())
        else:
            image_bbox = None
            coverage = 0.0
        return (
            f"cam_pos={self.format_vec(camera_state.position)}, "
            f"look={self.format_vec(camera_state.look_at)}, "
            f"forward={self.format_vec(self.forward_vector(camera_state))}, "
            f"selected_box_min={self.format_vec(box_min)}, "
            f"selected_box_max={self.format_vec(box_max)}, "
            f"gaussian_min={self.format_vec(gaussian_min)}, "
            f"gaussian_max={self.format_vec(gaussian_max)}, "
            f"image_bbox={image_bbox}, "
            f"image_coverage={coverage * 100.0:.2f}%"
        )

    def write_debug_log(
        self,
        selection,
        gaussians,
        rgb,
        camera_state,
        profile_text,
        gather_wall_s,
        render_s,
        elapsed,
        lod_counts,
        block_names,
        forward,
    ):
        if self.debug_log_file is None:
            return
        lines = []
        if self.debug.log_timing:
            lines.append(
                "frame timing: "
                f"fps={1.0 / max(elapsed, 1e-6):.2f}, "
                f"blocks={len(selection.block_ids)}, "
                f"gaussians={gaussians[0].shape[0]}, "
                f"estimated_gaussians={selection.estimated_gaussian_count}, "
                f"lod={lod_counts}, "
                f"gather_wall={gather_wall_s:.3f}s, "
                f"render={render_s:.3f}s, "
                f"{profile_text.replace('<br/>', ' | ')}, "
                f"pos={self.format_vec(camera_state.position)}, "
                f"look={self.format_vec(camera_state.look_at)}, "
                f"forward={self.format_vec(forward)}, "
                f"blocks_head={block_names}"
            )
        if self.debug.log_bounds:
            lines.append("debug bounds: " + self.render_bounds_diagnostics(selection, gaussians, rgb, camera_state))
        if not lines:
            return
        self.debug_log_file.write("\n".join(lines) + "\n")
        self.debug_log_file.flush()

    @staticmethod
    def rgb_uint8(value):
        if len(value) != 3:
            raise ValueError("RGB color config must contain exactly 3 values.")
        return np.asarray([int(v) for v in value], dtype=np.uint8)

    @staticmethod
    def rgb_float(value):
        if len(value) != 3:
            raise ValueError("RGB color config must contain exactly 3 values.")
        return [float(v) for v in value]

    @staticmethod
    def forward_vector(camera_state):
        forward = camera_state.look_at - camera_state.position
        norm = np.linalg.norm(forward)
        if norm > 1e-8:
            forward = forward / norm
        return forward

    @staticmethod
    def lod_counts(lod_levels):
        counts = {}
        for lod in lod_levels:
            counts[lod] = counts.get(lod, 0) + 1

        def sort_key(name):
            text = str(name)
            return (0, int(text[3:])) if text.startswith("lod") else (1, text)

        return ", ".join(
            f"{key}:{counts[key]}" for key in sorted(counts, key=sort_key)
        )

    def profile_summary(
        self,
        total_s,
        select_s,
        overlay_s,
        gather_stats,
        render_s,
        image_s,
        set_bg_s,
    ):
        cache = "hit" if gather_stats.get("cache_hit") else "miss"
        async_mode = gather_stats.get("async_mode", "sync")
        stale = ", stale" if gather_stats.get("stale") else ""
        gpu = self.gpu_memory_summary()
        return (
            f"time total/select/gather/render/bg: "
            f"{total_s:.2f}/{select_s:.2f}/{gather_stats['total_s']:.2f}/"
            f"{render_s:.2f}/{set_bg_s:.2f}s | "
            f"gather cache={cache}, mode={async_mode}{stale}, "
            f"blocks hit/miss={gather_stats.get('block_cache_hits', 0)}/"
            f"{gather_stats.get('block_cache_misses', 0)}, "
            f"g-hit={gather_stats.get('gaussian_cache_hit_rate', 0.0) * 100.0:.1f}%, "
            f"load={gather_stats.get('loaded_gaussians', 0) / 1000.0:.1f}K, "
            f"cache={gather_stats.get('cached_gb', 0.0):.2f}GiB/"
            f"{self.format_cache_budget(gather_stats)}, "
            f"idx={gather_stats['index_s']:.2f}, "
            f"cpu={gather_stats['cpu_gather_s']:.2f}, "
            f"h2d={gather_stats['h2d_s']:.2f}, split={gather_stats['split_s']:.2f}, "
            f"cat={gather_stats.get('cat_s', 0.0):.2f}, "
            f"overlay={overlay_s:.2f}, image={image_s:.2f}{gpu}"
        )

    @staticmethod
    def format_cache_budget(gather_stats):
        budget = gather_stats.get("cache_budget_gb")
        return "unlimited" if budget is None else f"{float(budget):.2f}GiB"

    def gpu_memory_summary(self):
        if not str(self.device).startswith("cuda"):
            return ""
        try:
            import torch

            allocated = torch.cuda.memory_allocated() / (1024**3)
            reserved = torch.cuda.memory_reserved() / (1024**3)
            return f" | gpu alloc/reserved={allocated:.2f}/{reserved:.2f}GiB"
        except Exception:
            return ""

    def compact_status_text(self, fps, gaussian_count, camera_position=None):
        gpu = self.gpu_memory_values()
        gpu_text = "GPU: n/a" if gpu is None else f"GPU: {gpu[0]:.2f}/{gpu[1]:.2f} GiB"
        camera_text = (
            ""
            if camera_position is None
            else f"<br/>Camera: {self.format_vec(camera_position)}"
        )
        return (
            f"FPS: {fps:.1f}<br/>"
            f"Gaussians: {gaussian_count / 1000.0:.1f}K<br/>"
            f"{gpu_text}"
            f"{camera_text}"
        )

    def update_status_content(self, text, force=False):
        now = time.perf_counter()
        if (
            not force
            and text == self.last_status_text
            and now - self.last_status_update < self.debug.status_update_interval
        ):
            return
        if not force and now - self.last_status_update < self.debug.status_update_interval:
            return
        self.status.content = text
        self.last_status_text = text
        self.last_status_update = now

    def gpu_memory_values(self):
        if not str(self.device).startswith("cuda"):
            return None
        try:
            import torch

            free, total = torch.cuda.mem_get_info()
            used = total - free
            return used / (1024**3), total / (1024**3)
        except Exception:
            return None

    def run(self):
        port = int(self.config.get("port", 8080))
        print(f"LoD viewer running on http://localhost:{port}")
        self.status.content = f"LoD viewer running on port {port}."
        while True:
            time.sleep(1.0)


def main():
    parser = argparse.ArgumentParser(description="Interactive MatrixCity LoD viewer.")
    parser.add_argument("--config", "-c", required=True, help="render_lod/view_lod YAML.")
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    args = parser.parse_args()
    config = read_viewer_config(args.config, paths_path=args.paths)
    viewer = RealtimeLodViewer(config)
    viewer.run()


if __name__ == "__main__":
    main()


