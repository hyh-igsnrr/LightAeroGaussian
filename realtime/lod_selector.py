from dataclasses import dataclass
import time
import numpy as np

from realtime.camera import build_camera_frustum, expanded_camera_state
from render import separating_axis_theorem2


@dataclass
class LodSelection:
    block_ids: list[int]
    lod_levels: list[str]
    frustum_far: float
    forced: bool = False
    estimated_gaussian_count: int = 0
    profile: dict | None = None


class LodSelector:
    """Frustum block selection and LoD level selection."""

    def __init__(
        self,
        scene,
        fixed_lod_level="lod5",
        frustum_far_margin=1.5,
        lod_mode="analytical_sse",
        geometric_error_scale=1.0,
        sse_tau_pixels=2.0,
        geometric_error_source="block_xy_spacing",
        lod_fov_override=None,
        force_block_ids=None,
        sort_visible_by_distance=True,
        selection_fov_margin=1.0,
        content_weighted_sse=None,
        sat_use_gpu=True,
    ):
        self.scene = scene
        self.fixed_lod_level = self.normalize_lod_level(
            fixed_lod_level,
            field_name="fixed_lod_level",
            allow_empty=True,
        )
        self.frustum_far_margin = float(frustum_far_margin)
        self.lod_mode = lod_mode
        self.geometric_error_scale = float(geometric_error_scale)
        self.sse_tau_pixels = float(sse_tau_pixels)
        self.geometric_error_source = str(geometric_error_source)
        self.lod_fov_override = (
            None if lod_fov_override is None else float(lod_fov_override)
        )
        self.force_block_ids = force_block_ids
        self.sort_visible_by_distance = bool(sort_visible_by_distance)
        self.selection_fov_margin = float(selection_fov_margin)
        self.content_weighted_sse = self.parse_content_weighted_sse(
            content_weighted_sse
        )
        self.sat_use_gpu = bool(sat_use_gpu)
        self.box_vertices_f32 = self.scene.boxs_vertex.astype(np.float32, copy=False)
        self.box_centers_np = np.asarray(self.scene.box_centers, dtype=np.float32)
        self.box_vertices_flat = self.box_vertices_f32.reshape(-1, 3)
        self.scene_bounds_vertices = self._compute_scene_bounds_vertices()
        self.box_vertices_gpu = (
            self._try_preload_box_vertices_gpu() if self.sat_use_gpu else None
        )
        self.box_diagonals = self._compute_box_diagonals()
        self.box_xy_areas = self._compute_box_xy_areas()
        self.content_weights = self._compute_content_weights()

    def select(self, camera_state, image_size):
        profile = {
            "resolve_far_seconds": 0.0,
            "build_frustum_seconds": 0.0,
            "sat_seconds": 0.0,
            "flatnonzero_seconds": 0.0,
            "sort_seconds": 0.0,
            "choose_lod_seconds": 0.0,
            "estimate_count_seconds": 0.0,
            "sat_mode": "forced",
            "intersect_tested_block_count": 0,
            "selected_block_count": 0,
        }
        start = time.perf_counter()
        frustum_far = self.resolve_frustum_far(camera_state)
        profile["resolve_far_seconds"] = time.perf_counter() - start
        if self.force_block_ids is None:
            start = time.perf_counter()
            frustum_vertex = build_camera_frustum(
                self.selection_camera_state(camera_state),
                image_size,
                far=frustum_far,
            )
            profile["build_frustum_seconds"] = time.perf_counter() - start
            profile["intersect_tested_block_count"] = int(self.box_vertices_f32.shape[0])
            start = time.perf_counter()
            if self.sat_use_gpu and self.box_vertices_gpu is not None:
                profile["sat_mode"] = "gpu_preloaded"
                intersects = separating_axis_theorem2.is_intersecting_gpu_preloaded(
                    frustum_vertex,
                    self.box_vertices_gpu,
                    self.box_vertices_f32.shape[0],
                )
            elif self.sat_use_gpu:
                profile["sat_mode"] = "gpu_upload"
                intersects = separating_axis_theorem2.is_intersecting_gpu(
                    frustum_vertex,
                    self.box_vertices_f32,
                )
            else:
                profile["sat_mode"] = "cpu"
                intersects = separating_axis_theorem2.is_intersecting_cpu(
                    frustum_vertex,
                    self.box_vertices_f32,
                )
            profile["sat_seconds"] = time.perf_counter() - start
            start = time.perf_counter()
            block_ids = np.flatnonzero(intersects).astype(np.int64).tolist()
            profile["flatnonzero_seconds"] = time.perf_counter() - start
            forced = False
        else:
            block_ids = [int(index) for index in self.force_block_ids]
            forced = True

        if self.sort_visible_by_distance and camera_state is not None:
            start = time.perf_counter()
            block_ids = self.sort_blocks_by_distance(block_ids, camera_state)
            profile["sort_seconds"] = time.perf_counter() - start

        profile["selected_block_count"] = int(len(block_ids))
        start = time.perf_counter()
        lod_levels = self.choose_lod_levels(block_ids, camera_state, image_size)
        profile["choose_lod_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        estimated_gaussian_count = self.estimate_gaussian_count(block_ids, lod_levels)
        profile["estimate_count_seconds"] = time.perf_counter() - start
        return LodSelection(
            block_ids=block_ids,
            lod_levels=lod_levels,
            frustum_far=frustum_far,
            forced=forced,
            estimated_gaussian_count=estimated_gaussian_count,
            profile=profile,
        )

    def selection_camera_state(self, camera_state):
        return expanded_camera_state(camera_state, self.selection_fov_margin)

    def choose_lod_levels(self, block_ids, camera_state=None, image_size=None):
        if self.fixed_lod_level:
            return [self.fixed_lod_level] * len(block_ids)
        if self.lod_mode == "analytical_sse":
            return self.choose_lod_levels_by_analytical_sse(
                block_ids,
                camera_state,
                image_size,
            )
        if self.lod_mode == "analytical_sse_content_weighted":
            return self.choose_lod_levels_by_analytical_sse_content_weighted(
                block_ids,
                camera_state,
                image_size,
            )
        raise ValueError(
            "lod_mode must be 'analytical_sse' or "
            f"'analytical_sse_content_weighted', got {self.lod_mode!r}."
        )

    def choose_lod_levels_by_analytical_sse(self, block_ids, camera_state, image_size):
        """Select the coarsest LoD whose projected error is below tau.

        This implements rho_l = delta_l * H / (2 * d * tan(phi / 2)), where
        delta_l is estimated from the candidate LoD's average point spacing.
        """
        if not block_ids:
            return []
        if camera_state is None or image_size is None:
            return [self.coarsest_lod_level()] * len(block_ids)

        _width, height = image_size
        levels = self.valid_level_numbers()
        fov = float(camera_state.fov if self.lod_fov_override is None else self.lod_fov_override)
        centers = self.box_centers_np[np.asarray(block_ids, dtype=np.int64)]
        distances = np.linalg.norm(centers - camera_state.position[None, :], axis=1)
        distances = np.maximum(distances, 1e-6)
        denominator = 2.0 * distances * np.tan(fov * 0.5)

        lod_levels = []
        for local_index, block_id in enumerate(block_ids):
            selected = f"lod{min(levels)}"
            for level in sorted(levels, reverse=True):
                candidate = f"lod{level}"
                delta = self.estimate_candidate_lod_error(block_id, candidate)
                rho = delta * float(height) / float(denominator[local_index])
                if rho <= self.sse_tau_pixels:
                    selected = candidate
                    break
            lod_levels.append(selected)
        return lod_levels

    def choose_lod_levels_by_analytical_sse_content_weighted(
        self,
        block_ids,
        camera_state,
        image_size,
    ):
        """Analytical SSE with a per-block content weight.

        Sparse/low-content blocks have lower weights, so their projected spacing
        error is discounted before comparing against tau. This keeps edge/empty
        blocks from being promoted to fine LoDs when the visual payoff is small.
        """
        if not block_ids:
            return []
        if camera_state is None or image_size is None:
            return [self.coarsest_lod_level()] * len(block_ids)

        _width, height = image_size
        levels = self.valid_level_numbers()
        fov = float(camera_state.fov if self.lod_fov_override is None else self.lod_fov_override)
        centers = self.box_centers_np[np.asarray(block_ids, dtype=np.int64)]
        distances = np.linalg.norm(centers - camera_state.position[None, :], axis=1)
        distances = np.maximum(distances, 1e-6)
        denominator = 2.0 * distances * np.tan(fov * 0.5)

        lod_levels = []
        for local_index, block_id in enumerate(block_ids):
            selected = f"lod{min(levels)}"
            weight = self.content_weight_for_block(block_id)
            for level in sorted(levels, reverse=True):
                candidate = f"lod{level}"
                delta = self.estimate_candidate_lod_error(block_id, candidate)
                rho = delta * float(height) / float(denominator[local_index])
                if rho * weight <= self.sse_tau_pixels:
                    selected = candidate
                    break
            lod_levels.append(selected)
        return lod_levels

    def valid_level_numbers(self):
        levels = []
        for name in getattr(self.scene, "valid_lod_levels", []):
            if name.startswith("lod"):
                levels.append(int(name[3:]))
        if not levels:
            return [0]
        return sorted(levels)

    def coarsest_lod_level(self):
        return f"lod{max(self.valid_level_numbers())}"

    def estimate_candidate_lod_error(self, block_id, lod_level):
        if self.geometric_error_source == "block_diagonal_spacing":
            base = self.box_diagonals[int(block_id)]
            count = self.lod_gaussian_count(block_id, lod_level)
            return float(base / max(np.sqrt(count), 1.0) * self.geometric_error_scale)
        if self.geometric_error_source == "block_xy_spacing":
            area = self.box_xy_areas[int(block_id)]
            count = self.lod_gaussian_count(block_id, lod_level)
            return float(np.sqrt(area / max(count, 1)) * self.geometric_error_scale)
        raise ValueError(
            "geometric_error_source must be 'block_xy_spacing' or "
            f"'block_diagonal_spacing', got {self.geometric_error_source!r}"
        )

    def lod_gaussian_count(self, block_id, lod_level):
        if lod_level not in self.scene.length_list:
            return 1
        lengths = self.scene.length_list[lod_level]
        if block_id >= len(lengths):
            return 1
        return max(int(lengths[block_id]), 1)

    def normalize_lod_level(self, lod_level, field_name="lod_level", allow_empty=False):
        if lod_level is None or str(lod_level).strip() == "":
            if allow_empty:
                return None
            raise ValueError(
                f"{field_name} must be one of {self.scene.valid_lod_levels}, got empty."
            )
        text = str(lod_level).strip()
        if not text.startswith("lod"):
            raise ValueError(
                f"{field_name} must use the form lod0/lod1/..., got {lod_level!r}."
            )
        try:
            number = int(text[3:])
        except ValueError as exc:
            raise ValueError(
                f"{field_name} must use the form lod0/lod1/..., got {lod_level!r}."
            ) from exc
        normalized = f"lod{number}"
        valid_levels = set(getattr(self.scene, "valid_lod_levels", []))
        if normalized not in valid_levels:
            raise ValueError(
                f"{field_name}={normalized} is not available in this scene. "
                f"Available LoD levels: {self.scene.valid_lod_levels}"
            )
        return normalized

    def sort_blocks_by_distance(self, block_ids, camera_state):
        if not block_ids:
            return []
        centers = self.box_centers_np[np.asarray(block_ids, dtype=np.int64)]
        distances = np.linalg.norm(centers - camera_state.position[None, :], axis=1)
        order = np.argsort(distances)
        return [block_ids[int(index)] for index in order]

    def estimate_gaussian_count(self, block_ids, lod_levels):
        total = 0
        for block_id, lod_level in zip(block_ids, lod_levels):
            if lod_level in self.scene.length_list and block_id < len(self.scene.length_list[lod_level]):
                total += int(self.scene.length_list[lod_level][block_id])
        return total

    def parse_content_weighted_sse(self, value):
        value = value or {}
        enabled = bool(value.get("enabled", True))
        reference_lod_level = value.get("reference_lod_level")
        if reference_lod_level is None:
            levels = self.valid_level_numbers()
            reference_lod_level = f"lod{min(levels)}"
        reference_lod_level = self.normalize_lod_level(
            reference_lod_level,
            field_name="content_weighted_sse.reference_lod_level",
        )
        reference_count_quantile = float(value.get("reference_count_quantile", 0.5))
        if reference_count_quantile > 1.0:
            reference_count_quantile /= 100.0
        reference_count_quantile = max(0.0, min(1.0, reference_count_quantile))
        min_weight = float(value.get("min_weight", 0.1))
        max_weight = float(value.get("max_weight", 1.0))
        if max_weight < min_weight:
            raise ValueError(
                "content_weighted_sse.max_weight must be >= min_weight, got "
                f"{max_weight} < {min_weight}."
            )
        return {
            "enabled": enabled,
            "reference_lod_level": reference_lod_level,
            "reference_count_quantile": reference_count_quantile,
            "alpha": float(value.get("alpha", 0.5)),
            "min_weight": min_weight,
            "max_weight": max_weight,
        }

    def _compute_content_weights(self):
        config = self.content_weighted_sse
        if not config["enabled"]:
            return None
        reference_lod = config["reference_lod_level"]
        counts = np.asarray(self.scene.length_list[reference_lod], dtype=np.float64)
        positive_counts = counts[counts > 0]
        if positive_counts.size == 0:
            return np.ones_like(counts, dtype=np.float32)
        reference_count = float(
            np.quantile(positive_counts, config["reference_count_quantile"])
        )
        reference_count = max(reference_count, 1.0)
        weights = (np.maximum(counts, 1.0) / reference_count) ** config["alpha"]
        weights = np.clip(weights, config["min_weight"], config["max_weight"])
        return weights.astype(np.float32)

    def content_weight_for_block(self, block_id):
        if self.content_weights is None:
            return 1.0
        if block_id >= len(self.content_weights):
            return 1.0
        return float(self.content_weights[int(block_id)])

    def resolve_frustum_far(self, camera_state):
        distances = np.linalg.norm(
            self.scene_bounds_vertices - camera_state.position[None, :],
            axis=1,
        )
        return float(np.max(distances) * self.frustum_far_margin)

    def _compute_box_diagonals(self):
        boxes = self.box_vertices_f32
        mins = boxes.min(axis=1)
        maxs = boxes.max(axis=1)
        return np.linalg.norm(maxs - mins, axis=1)

    def _compute_box_xy_areas(self):
        boxes = self.box_vertices_f32
        mins = boxes.min(axis=1)
        maxs = boxes.max(axis=1)
        extents = np.maximum(maxs[:, :2] - mins[:, :2], 1e-6)
        return extents[:, 0] * extents[:, 1]

    def _compute_scene_bounds_vertices(self):
        mins = self.box_vertices_flat.min(axis=0)
        maxs = self.box_vertices_flat.max(axis=0)
        x0, y0, z0 = mins
        x1, y1, z1 = maxs
        return np.asarray(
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

    def _try_preload_box_vertices_gpu(self):
        try:
            from numba import cuda

            return cuda.to_device(self.box_vertices_f32)
        except Exception as exc:
            print(
                "Warning: failed to preload LoD box vertices on GPU; "
                f"falling back to per-frame upload ({type(exc).__name__}: {exc})"
            )
            return None
