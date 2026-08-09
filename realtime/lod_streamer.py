import time
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch


def split_gaussian_tensor(tensor):
    means = tensor[:, 0:3].contiguous()
    scales = tensor[:, 3:6].contiguous()
    quats = tensor[:, 6:10].contiguous()
    colors = tensor[:, 10:-1].contiguous()
    opacities = tensor[:, -1].contiguous()
    colors = colors.view(colors.shape[0], int(colors.shape[1] / 3), 3)
    return means, scales, quats, colors, opacities


def tensor_bytes(tensor):
    return int(tensor.numel() * tensor.element_size())


def concat_tensors(items):
    if not items:
        return None
    return torch.cat(items, dim=0).contiguous()


@dataclass
class BlockCacheEntry:
    key: tuple[int, str]
    tensor: torch.Tensor
    gaussian_count: int
    estimated_bytes: int
    last_used_frame: int
    last_visible_frame: int


@dataclass
class FrameComponentBuffer:
    capacity: int
    feat_dim: int
    means: torch.Tensor
    scales: torch.Tensor
    quats: torch.Tensor
    colors_flat: torch.Tensor
    opacities: torch.Tensor
    generation: int

    @property
    def color_dim(self):
        return self.feat_dim - 11

    @property
    def estimated_bytes(self):
        return sum(
            tensor_bytes(tensor)
            for tensor in (
                self.means,
                self.scales,
                self.quats,
                self.colors_flat,
                self.opacities,
            )
        )

    def views(self, gaussian_count):
        color_channels = self.color_dim // 3
        return (
            self.means[:gaussian_count],
            self.scales[:gaussian_count],
            self.quats[:gaussian_count],
            self.colors_flat[:gaussian_count].view(
                gaussian_count,
                color_channels,
                3,
            ),
            self.opacities[:gaussian_count],
        )


class LodStreamer:
    """Gather selected LoD gaussians with per-block GPU caching.

    Persistent component outputs are borrowed views and stay valid only until
    the next changed selection is gathered. The synchronous render path fully
    consumes each view before that happens.
    """

    def __init__(
        self,
        scene,
        device="cuda",
        profile=False,
        async_preload=False,
        stream_cache=None,
    ):
        self.scene = scene
        self.device = device
        if str(device).startswith("cuda") and torch.cuda.is_available():
            parsed_device = torch.device(device)
            device_index = (
                torch.cuda.current_device()
                if parsed_device.index is None
                else parsed_device.index
            )
            self.device = f"cuda:{device_index}"
        self.profile = bool(profile)
        self.async_preload = bool(async_preload)
        self.stream_cache = self.parse_stream_cache(stream_cache)
        if (
            self.async_preload
            and self.stream_cache["assembly_mode"] == "persistent_components"
        ):
            raise ValueError(
                "stream_cache.assembly_mode='persistent_components' is not "
                "compatible with async_preload"
            )
        if self._is_cuda_device():
            device_index = self._cuda_device_index()
            with torch.cuda.device(device_index):
                self.load_stream = torch.cuda.Stream(device=device_index)
        else:
            self.load_stream = None
        self.current_key = None
        self.current_gaussians = None
        self.next_key = None
        self.next_gaussians = None
        self.pending_key = None
        self.pending_future = None
        self.executor = ThreadPoolExecutor(max_workers=1) if self.async_preload else None
        self.lock = threading.RLock()
        self.frame_index = 0
        self.block_cache = OrderedDict()
        self.cached_bytes_total = 0
        self.cached_gaussians_total = 0
        self.frame_buffer = None
        self.frame_buffer_grow_count = 0

    def gather(self, block_ids, lod_levels):
        gaussians, _stats = self.gather_with_stats(block_ids, lod_levels)
        return gaussians

    def gather_with_stats(self, block_ids, lod_levels, use_cache=True):
        if self.stream_cache["mode"] == "frame":
            return self.gather_frame_sync(block_ids, lod_levels, use_cache=use_cache)
        if self.async_preload:
            return self.gather_async(block_ids, lod_levels, use_cache=use_cache)
        return self.gather_sync(block_ids, lod_levels, use_cache=use_cache)

    def gather_frame_sync(self, block_ids, lod_levels, use_cache=True, update_current=True):
        stats = self.empty_stats(async_mode="frame")
        stats["assembly_mode"] = "legacy_frame"
        total_start = time.perf_counter()
        key = self._selection_key(block_ids, lod_levels)
        with self.lock:
            if use_cache and key == self.current_key and self.current_gaussians is not None:
                stats["cache_hit"] = True
                stats["selection_changed"] = False
                stats["frame_reused"] = True
                if self._cuda_profile_enabled():
                    stats["h2d_cuda_event_ms"] = 0.0
                    stats["cat_cuda_event_ms"] = 0.0
                    stats["split_cuda_event_ms"] = 0.0
                    stats["assembly_cuda_event_ms"] = 0.0
                stats["requested_blocks"] = len(key)
                stats["block_cache_hits"] = len(key)
                stats["total_s"] = time.perf_counter() - total_start
                return self.current_gaussians, stats

        index_start = time.perf_counter()
        index = self.scene.indices_for_selection(block_ids, lod_levels)
        stats["index_s"] = time.perf_counter() - index_start
        stats["requested_blocks"] = len(key)
        stats["block_cache_misses"] = len(key)
        stats["missing_blocks"] = self._json_keys(key)
        if index is None:
            stats["total_s"] = time.perf_counter() - total_start
            return None, stats

        gather_start = time.perf_counter()
        selected = self.scene.cluster_gaussians.index_select(0, index)
        if (
            self.scene.runtime_columns is not None
            and not self.scene.runtime_columns_applied
            and self.scene.runtime_feat_dim != self.scene.source_feat_dim
        ):
            columns = torch.as_tensor(
                self.scene.runtime_columns,
                dtype=torch.long,
                device=selected.device,
            )
            selected = selected.index_select(1, columns)
        stats["cpu_gather_s"] = time.perf_counter() - gather_start

        selected, h2d_wall, h2d_cuda_ms = self._copy_to_device(selected)
        stats["h2d_s"] = h2d_wall
        stats["h2d_cuda_event_ms"] = h2d_cuda_ms

        gaussians, split_wall, split_cuda_ms = self._timed_cuda_operation(
            lambda: split_gaussian_tensor(selected)
        )
        stats["split_s"] = split_wall
        stats["split_cuda_event_ms"] = split_cuda_ms
        stats["assembly_cuda_event_ms"] = split_cuda_ms
        stats["assembly_s"] = split_wall
        stats["total_s"] = time.perf_counter() - total_start
        if update_current:
            with self.lock:
                self.current_key = key
                self.current_gaussians = gaussians
        return gaussians, stats

    def gather_sync(self, block_ids, lod_levels, use_cache=True, update_current=True):
        stats = self.empty_stats(async_mode="sync")
        stats["assembly_mode"] = self.stream_cache["assembly_mode"]
        total_start = time.perf_counter()
        keys = self._selection_key(block_ids, lod_levels)
        with self.lock:
            if use_cache and keys == self.current_key and self.current_gaussians is not None:
                stats["cache_hit"] = True
                stats["selection_changed"] = False
                stats["frame_reused"] = True
                stats["requested_blocks"] = len(keys)
                stats["block_cache_hits"] = len(keys)
                stats["block_cache_hit_rate"] = 1.0
                stats["reused_gaussians"] = int(self.current_gaussians[0].shape[0])
                if self._cuda_profile_enabled():
                    stats["h2d_cuda_event_ms"] = 0.0
                    stats["cat_cuda_event_ms"] = 0.0
                    stats["split_cuda_event_ms"] = 0.0
                    stats["assembly_cuda_event_ms"] = 0.0
                stats["total_s"] = time.perf_counter() - total_start
                self._add_cache_summary(stats)
                return self.current_gaussians, stats

        frame_index = self._next_frame_index()

        entries, load_stats = self._entries_for_keys(
            keys,
            frame_index,
            use_cache=use_cache,
            wait_for_missing=True,
        )
        stats.update(load_stats)

        gaussians = self._assemble_entries(entries, stats)
        stats["total_s"] = time.perf_counter() - total_start
        stats["cache_hit"] = stats["block_cache_misses"] == 0
        self._add_cache_summary(stats)

        if update_current:
            with self.lock:
                self.current_key = keys
                self.current_gaussians = gaussians
        return gaussians, stats

    def gather_async(self, block_ids, lod_levels, use_cache=True):
        total_start = time.perf_counter()
        keys = self._selection_key(block_ids, lod_levels)
        frame_index = self._next_frame_index()
        self._adopt_finished_future()

        if self.current_gaussians is None:
            gaussians, stats = self.gather_sync(block_ids, lod_levels, use_cache=use_cache)
            stats["async_mode"] = "strict"
            return gaussians, stats

        entries, stats = self._entries_for_keys(
            keys,
            frame_index,
            use_cache=use_cache,
            wait_for_missing=False,
        )
        missing_keys = [key for key in keys if key not in {entry.key for entry in entries}]
        if missing_keys:
            self._submit_missing(keys, missing_keys)

        if entries and not missing_keys:
            gaussians = self._assemble_entries(entries, stats, force_legacy=True)
            stats["async_mode"] = "async_ready"
            stats["stale"] = False
        else:
            gaussians = self.current_gaussians
            stats["async_mode"] = "stale"
            stats["stale"] = True

        stats["cache_hit"] = stats["block_cache_misses"] == 0
        stats["total_s"] = time.perf_counter() - total_start
        self._add_cache_summary(stats)
        with self.lock:
            self.current_key = keys if not missing_keys else self.current_key
            if not missing_keys:
                self.current_gaussians = gaussians
        return gaussians, stats

    def _assemble_entries(self, entries, stats, force_legacy=False):
        if not entries:
            raise RuntimeError("Cannot assemble an empty block-cache selection.")

        mode = "legacy" if force_legacy else self.stream_cache["assembly_mode"]
        stats["assembly_mode"] = mode
        stats["selection_changed"] = True
        stats["frame_reused"] = False
        if self._cuda_profile_enabled() and stats["h2d_cuda_event_ms"] is None:
            stats["h2d_cuda_event_ms"] = 0.0
        stats["assembly_memory_before"] = self._cuda_memory_snapshot()
        assembly_start = time.perf_counter()

        if mode == "persistent_components":
            gaussians = self._assemble_persistent_components(entries, stats)
        else:
            selected, cat_wall, cat_cuda_ms = self._timed_cuda_operation(
                lambda: concat_tensors([entry.tensor for entry in entries])
            )
            stats["cat_s"] = cat_wall
            stats["cat_cuda_event_ms"] = cat_cuda_ms
            gaussians, split_wall, split_cuda_ms = self._timed_cuda_operation(
                lambda: split_gaussian_tensor(selected)
            )
            stats["split_s"] += split_wall
            stats["split_cuda_event_ms"] = split_cuda_ms
            if cat_cuda_ms is not None and split_cuda_ms is not None:
                stats["assembly_cuda_event_ms"] = cat_cuda_ms + split_cuda_ms
            del selected

        stats["assembly_s"] = time.perf_counter() - assembly_start
        stats["assembly_memory_after"] = self._cuda_memory_snapshot()
        self._add_frame_buffer_summary(stats, int(gaussians[0].shape[0]))
        return gaussians

    def _assemble_persistent_components(self, entries, stats):
        gaussian_count = int(sum(entry.gaussian_count for entry in entries))
        template = entries[0].tensor
        buffer, grew = self._ensure_frame_buffer(gaussian_count, template)
        stats["frame_buffer_grew"] = grew

        def assemble():
            tensors = [entry.tensor for entry in entries]
            with torch.no_grad():
                torch.cat(
                    [tensor[:, 0:3] for tensor in tensors],
                    dim=0,
                    out=buffer.means[:gaussian_count],
                )
                torch.cat(
                    [tensor[:, 3:6] for tensor in tensors],
                    dim=0,
                    out=buffer.scales[:gaussian_count],
                )
                torch.cat(
                    [tensor[:, 6:10] for tensor in tensors],
                    dim=0,
                    out=buffer.quats[:gaussian_count],
                )
                torch.cat(
                    [tensor[:, 10:-1] for tensor in tensors],
                    dim=0,
                    out=buffer.colors_flat[:gaussian_count],
                )
                torch.cat(
                    [tensor[:, -1] for tensor in tensors],
                    dim=0,
                    out=buffer.opacities[:gaussian_count],
                )

        _unused, cat_wall, cat_cuda_ms = self._timed_cuda_operation(assemble)
        stats["cat_s"] = cat_wall
        stats["split_s"] = 0.0
        stats["cat_cuda_event_ms"] = cat_cuda_ms
        stats["split_cuda_event_ms"] = 0.0 if cat_cuda_ms is not None else None
        stats["assembly_cuda_event_ms"] = cat_cuda_ms
        return buffer.views(gaussian_count)

    def _ensure_frame_buffer(self, required, template):
        feat_dim = int(template.shape[1])
        color_dim = feat_dim - 11
        if color_dim <= 0 or color_dim % 3 != 0:
            raise ValueError(
                "Persistent component assembly requires a packed Gaussian feature "
                f"dimension of 11 + 3*K, got {feat_dim}."
            )

        current = self.frame_buffer
        compatible = (
            current is not None
            and current.feat_dim == feat_dim
            and current.means.dtype == template.dtype
            and current.means.device == template.device
        )
        if compatible and current.capacity >= required:
            return current, False

        chunk = self.stream_cache["frame_buffer_growth_chunk_gaussians"]
        configured = self.stream_cache["frame_buffer_capacity_gaussians"] or 0
        if (
            self.stream_cache["frame_buffer_strict_capacity"]
            and required > configured
        ):
            raise RuntimeError(
                f"Selection requires {required:,} Gaussians, exceeding strict "
                f"frame-buffer capacity {configured:,}. Increase "
                "stream_cache.frame_buffer_capacity_gaussians after checking VRAM."
            )
        if compatible:
            grown = int(current.capacity * self.stream_cache["frame_buffer_growth_factor"])
            capacity = max(required, grown)
        else:
            capacity = max(required, configured)
        capacity = max(chunk, ((capacity + chunk - 1) // chunk) * chunk)
        generation = 1 if current is None else current.generation + 1

        # Allocate all five tensors before publishing the new buffer. If one
        # allocation fails, the active frame remains intact and reusable.
        with torch.no_grad():
            means = torch.empty((capacity, 3), dtype=template.dtype, device=template.device)
            scales = torch.empty((capacity, 3), dtype=template.dtype, device=template.device)
            quats = torch.empty((capacity, 4), dtype=template.dtype, device=template.device)
            colors_flat = torch.empty(
                (capacity, color_dim),
                dtype=template.dtype,
                device=template.device,
            )
            opacities = torch.empty((capacity,), dtype=template.dtype, device=template.device)
        new_buffer = FrameComponentBuffer(
            capacity=capacity,
            feat_dim=feat_dim,
            means=means,
            scales=scales,
            quats=quats,
            colors_flat=colors_flat,
            opacities=opacities,
            generation=generation,
        )
        self.frame_buffer = new_buffer
        self.frame_buffer_grow_count += 1
        return new_buffer, True

    def _copy_to_device(self, selected):
        wall_start = time.perf_counter()
        cuda_ms = None
        if self.load_stream is None:
            selected = selected.to(self.device, non_blocking=True)
            return selected, time.perf_counter() - wall_start, cuda_ms

        device_index = self._cuda_device_index()
        with torch.cuda.device(device_index):
            start_event = None
            end_event = None
            if self._cuda_profile_enabled():
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record(self.load_stream)
            with torch.cuda.stream(self.load_stream):
                selected = selected.to(self.device, non_blocking=True)
            if end_event is not None:
                end_event.record(self.load_stream)
            self.load_stream.synchronize()
            if end_event is not None:
                cuda_ms = float(start_event.elapsed_time(end_event))
        return selected, time.perf_counter() - wall_start, cuda_ms

    def _timed_cuda_operation(self, operation):
        wall_start = time.perf_counter()
        if not self._cuda_profile_enabled():
            result = operation()
            return result, time.perf_counter() - wall_start, None

        device_index = self._cuda_device_index()
        with torch.cuda.device(device_index):
            stream = torch.cuda.current_stream(device_index)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record(stream)
            result = operation()
            end_event.record(stream)
            end_event.synchronize()
            cuda_ms = float(start_event.elapsed_time(end_event))
        return result, time.perf_counter() - wall_start, cuda_ms

    def _cuda_memory_snapshot(self):
        if not self._cuda_profile_enabled():
            return None
        device_index = self._cuda_device_index()
        with torch.cuda.device(device_index):
            free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
            return {
                "allocated_gb": torch.cuda.memory_allocated(device_index) / (1024**3),
                "reserved_gb": torch.cuda.memory_reserved(device_index) / (1024**3),
                "device_free_gb": free_bytes / (1024**3),
                "device_total_gb": total_bytes / (1024**3),
            }

    def _is_cuda_device(self):
        return str(self.device).startswith("cuda") and torch.cuda.is_available()

    def _cuda_device_index(self):
        parsed = torch.device(self.device)
        return torch.cuda.current_device() if parsed.index is None else parsed.index

    def _cuda_profile_enabled(self):
        return self.profile and self._is_cuda_device()

    def _entries_for_keys(self, keys, frame_index, use_cache=True, wait_for_missing=True):
        stats = self.empty_stats()
        entries = []
        missing = []
        with self.lock:
            for key in keys:
                entry = self.block_cache.get(key) if use_cache else None
                if entry is None:
                    missing.append(key)
                    continue
                entry.last_used_frame = frame_index
                entry.last_visible_frame = frame_index
                self.block_cache.move_to_end(key)
                entries.append(entry)

        stats["block_cache_hits"] = len(entries)
        stats["block_cache_misses"] = len(missing)
        stats["requested_blocks"] = len(keys)
        stats["reused_gaussians"] = int(sum(entry.gaussian_count for entry in entries))
        stats["missing_blocks"] = self._json_keys(missing)

        if missing and wait_for_missing:
            loaded_entries, load_stats = self._load_entries(missing, frame_index)
            stats["index_s"] += load_stats["index_s"]
            stats["cpu_gather_s"] += load_stats["cpu_gather_s"]
            stats["h2d_s"] += load_stats["h2d_s"]
            if load_stats["h2d_cuda_event_ms"] is not None:
                if stats["h2d_cuda_event_ms"] is None:
                    stats["h2d_cuda_event_ms"] = 0.0
                stats["h2d_cuda_event_ms"] += load_stats["h2d_cuda_event_ms"]
            stats["split_s"] += load_stats["split_s"]
            stats["loaded_blocks"] = load_stats["loaded_blocks"]
            stats["loaded_gaussians"] += load_stats["loaded_gaussians"]
            stats["loaded_gb"] += load_stats["loaded_gb"]
            entries_by_key = {entry.key: entry for entry in entries + loaded_entries}
            entries = [entries_by_key[key] for key in keys if key in entries_by_key]

        self._evict_if_needed(set(keys), frame_index, stats)
        return entries, stats

    def _load_entries(self, keys, frame_index):
        stats = self.empty_stats()
        loaded_entries = []
        for key in keys:
            block_id, lod_level = key
            index_start = time.perf_counter()
            index = self.scene.block_lod_indices(block_id, lod_level)
            stats["index_s"] += time.perf_counter() - index_start

            gather_start = time.perf_counter()
            selected = self.scene.cluster_gaussians.index_select(0, index)
            if (
                self.scene.runtime_columns is not None
                and not self.scene.runtime_columns_applied
                and self.scene.runtime_feat_dim != self.scene.source_feat_dim
            ):
                columns = torch.as_tensor(
                    self.scene.runtime_columns,
                    dtype=torch.long,
                    device=selected.device,
                )
                selected = selected.index_select(1, columns)
            stats["cpu_gather_s"] += time.perf_counter() - gather_start

            selected, h2d_wall, h2d_cuda_ms = self._copy_to_device(selected)
            stats["h2d_s"] += h2d_wall
            if h2d_cuda_ms is not None:
                if stats["h2d_cuda_event_ms"] is None:
                    stats["h2d_cuda_event_ms"] = 0.0
                stats["h2d_cuda_event_ms"] += h2d_cuda_ms

            entry = BlockCacheEntry(
                key=key,
                tensor=selected,
                gaussian_count=int(selected.shape[0]),
                estimated_bytes=tensor_bytes(selected),
                last_used_frame=frame_index,
                last_visible_frame=frame_index,
            )
            self._insert_cache_entry(entry)
            loaded_entries.append(entry)
            stats["loaded_blocks"].append(
                {"block_id": int(block_id), "lod_level": str(lod_level)}
            )
            stats["loaded_gaussians"] += entry.gaussian_count
            stats["loaded_gb"] += entry.estimated_bytes / (1024**3)
        return loaded_entries, stats

    def _insert_cache_entry(self, entry):
        if not self.stream_cache["enabled"]:
            return
        with self.lock:
            previous = self.block_cache.pop(entry.key, None)
            if previous is not None:
                self.cached_bytes_total -= previous.estimated_bytes
                self.cached_gaussians_total -= previous.gaussian_count
            self.block_cache[entry.key] = entry
            self.cached_bytes_total += entry.estimated_bytes
            self.cached_gaussians_total += entry.gaussian_count

    def _evict_if_needed(self, protected_keys, frame_index, stats):
        if not self.stream_cache["enabled"]:
            return
        max_bytes = self.stream_cache["max_gpu_cache_bytes"]
        strict_budget = self.stream_cache["strict_budget"]
        keep_frames = self.stream_cache["keep_last_visible_frames"]
        evict_after_frames = self.stream_cache["evict_after_frames"]
        with self.lock:
            candidates = []
            for key, entry in self.block_cache.items():
                if key in protected_keys:
                    continue
                age = frame_index - entry.last_visible_frame
                if evict_after_frames is not None and age > evict_after_frames:
                    candidates.append((entry.last_visible_frame, entry.last_used_frame, key, "age"))
                    continue
                if not strict_budget and age <= keep_frames:
                    continue
                candidates.append((entry.last_visible_frame, entry.last_used_frame, key, "budget"))
            candidates.sort()
            for _last_visible, _last_used, key, reason in candidates:
                if reason != "age" and (
                    max_bytes is None or self.cached_bytes_total <= max_bytes
                ):
                    break
                entry = self.block_cache.pop(key)
                self.cached_bytes_total -= entry.estimated_bytes
                self.cached_gaussians_total -= entry.gaussian_count
                block_id, lod_level = key
                stats["evicted_blocks"].append(
                    {
                        "block_id": int(block_id),
                        "lod_level": str(lod_level),
                        "gaussian_count": int(entry.gaussian_count),
                        "estimated_gb": entry.estimated_bytes / (1024**3),
                        "reason": reason,
                    }
                )
        self._add_cache_summary(stats)

    def _submit_missing(self, target_keys, missing_keys):
        with self.lock:
            if self.pending_future is not None and not self.pending_future.done():
                return
            self.pending_key = tuple(target_keys)
            self.pending_future = self.executor.submit(self._load_missing_async, list(missing_keys))

    def _load_missing_async(self, missing_keys):
        frame_index = self._next_frame_index()
        self._load_entries(missing_keys, frame_index)
        return tuple(missing_keys)

    def _adopt_finished_future(self):
        with self.lock:
            future = self.pending_future
        if future is None or not future.done():
            return
        future.result()
        with self.lock:
            self.pending_key = None
            self.pending_future = None

    def preload_next(self, block_ids, lod_levels):
        if self.stream_cache["assembly_mode"] == "persistent_components":
            raise RuntimeError(
                "preload_next is not supported with the single-slot persistent "
                "component buffer. Use synchronous gather or legacy assembly."
            )
        key = self._selection_key(block_ids, lod_levels)
        self.next_key = key
        gaussians, _stats = self.gather_with_stats(block_ids, lod_levels)
        self.next_gaussians = gaussians

    def switch(self):
        if self.next_gaussians is None:
            return
        if self.load_stream is not None:
            torch.cuda.current_stream().wait_stream(self.load_stream)
        self.current_key = self.next_key
        self.current_gaussians = self.next_gaussians
        self.next_key = None
        self.next_gaussians = None

    def get_current(self):
        return self.current_gaussians

    def _next_frame_index(self):
        with self.lock:
            self.frame_index += 1
            return self.frame_index

    def _add_cache_summary(self, stats):
        with self.lock:
            stats["cached_blocks"] = len(self.block_cache)
            stats["cached_gaussians"] = int(self.cached_gaussians_total)
            stats["cached_gb"] = self.cached_bytes_total / (1024**3)
            stats["cache_budget_gb"] = (
                None
                if self.stream_cache["max_gpu_cache_bytes"] is None
                else self.stream_cache["max_gpu_cache_bytes"] / (1024**3)
            )
        requested = max(1, int(stats.get("requested_blocks", 0)))
        stats["block_cache_hit_rate"] = float(stats.get("block_cache_hits", 0)) / requested
        frame_gaussians = int(stats.get("reused_gaussians", 0)) + int(stats.get("loaded_gaussians", 0))
        stats["frame_gaussians_from_cache"] = frame_gaussians
        stats["gaussian_cache_hit_rate"] = (
            0.0 if frame_gaussians <= 0 else float(stats.get("reused_gaussians", 0)) / frame_gaussians
        )
        self._add_frame_buffer_summary(stats)

    def _add_frame_buffer_summary(self, stats, active_gaussians=None):
        buffer = self.frame_buffer
        if buffer is None:
            stats["frame_buffer_capacity_gaussians"] = 0
            stats["frame_buffer_active_gaussians"] = 0
            stats["frame_buffer_gb"] = 0.0
            stats["frame_buffer_generation"] = 0
            stats["frame_buffer_slot_id"] = None
        else:
            if active_gaussians is None:
                recorded_active = int(stats.get("frame_buffer_active_gaussians", 0))
                if recorded_active > 0:
                    active_gaussians = recorded_active
                elif self.current_gaussians is not None:
                    active_gaussians = int(self.current_gaussians[0].shape[0])
                else:
                    active_gaussians = 0
            stats["frame_buffer_capacity_gaussians"] = int(buffer.capacity)
            stats["frame_buffer_active_gaussians"] = int(active_gaussians)
            stats["frame_buffer_gb"] = buffer.estimated_bytes / (1024**3)
            stats["frame_buffer_generation"] = int(buffer.generation)
            stats["frame_buffer_slot_id"] = int(buffer.means.data_ptr())
        stats["frame_buffer_grow_count"] = int(self.frame_buffer_grow_count)
        stats["effective_resident_gb"] = float(stats.get("cached_gb", 0.0)) + float(
            stats["frame_buffer_gb"]
        )

    @staticmethod
    def empty_stats(cache_hit=False, async_mode="sync"):
        return {
            "cache_hit": cache_hit,
            "async_mode": async_mode,
            "stale": False,
            "index_s": 0.0,
            "cpu_gather_s": 0.0,
            "h2d_s": 0.0,
            "split_s": 0.0,
            "cat_s": 0.0,
            "assembly_s": 0.0,
            "h2d_cuda_event_ms": None,
            "cat_cuda_event_ms": None,
            "split_cuda_event_ms": None,
            "assembly_cuda_event_ms": None,
            "assembly_memory_before": None,
            "assembly_memory_after": None,
            "assembly_mode": None,
            "selection_changed": True,
            "frame_reused": False,
            "total_s": 0.0,
            "requested_blocks": 0,
            "block_cache_hits": 0,
            "block_cache_misses": 0,
            "block_cache_hit_rate": 0.0,
            "missing_blocks": [],
            "loaded_blocks": [],
            "loaded_gaussians": 0,
            "loaded_gb": 0.0,
            "reused_gaussians": 0,
            "frame_gaussians_from_cache": 0,
            "gaussian_cache_hit_rate": 0.0,
            "evicted_blocks": [],
            "cached_blocks": 0,
            "cached_gaussians": 0,
            "cached_gb": 0.0,
            "cache_budget_gb": None,
            "frame_buffer_grew": False,
            "frame_buffer_capacity_gaussians": 0,
            "frame_buffer_active_gaussians": 0,
            "frame_buffer_gb": 0.0,
            "frame_buffer_generation": 0,
            "frame_buffer_grow_count": 0,
            "frame_buffer_slot_id": None,
            "effective_resident_gb": 0.0,
        }

    @staticmethod
    def _selection_key(block_ids, lod_levels):
        return tuple(zip([int(v) for v in block_ids], [str(v) for v in lod_levels]))

    @staticmethod
    def _json_keys(keys):
        return [
            {"block_id": int(block_id), "lod_level": str(lod_level)}
            for block_id, lod_level in keys
        ]

    @staticmethod
    def parse_stream_cache(value):
        value = value or {}
        enabled = bool(value.get("enabled", True))
        mode = str(value.get("mode", "block")).lower()
        if mode not in {"block", "frame"}:
            raise ValueError(
                f"stream_cache.mode must be 'block' or 'frame', got {mode!r}"
            )
        assembly_mode = str(value.get("assembly_mode", "legacy")).lower()
        if assembly_mode not in {"legacy", "persistent_components"}:
            raise ValueError(
                "stream_cache.assembly_mode must be 'legacy' or "
                f"'persistent_components', got {assembly_mode!r}"
            )
        frame_buffer_capacity = value.get("frame_buffer_capacity_gaussians")
        if frame_buffer_capacity is not None:
            frame_buffer_capacity = int(frame_buffer_capacity)
            if frame_buffer_capacity <= 0:
                raise ValueError(
                    "stream_cache.frame_buffer_capacity_gaussians must be > 0."
                )
        growth_chunk = int(value.get("frame_buffer_growth_chunk_gaussians", 250_000))
        if growth_chunk <= 0:
            raise ValueError(
                "stream_cache.frame_buffer_growth_chunk_gaussians must be > 0."
            )
        growth_factor = float(value.get("frame_buffer_growth_factor", 1.15))
        if growth_factor <= 1.0:
            raise ValueError("stream_cache.frame_buffer_growth_factor must be > 1.0.")
        strict_capacity = bool(value.get("frame_buffer_strict_capacity", False))
        if strict_capacity and frame_buffer_capacity is None:
            raise ValueError(
                "stream_cache.frame_buffer_strict_capacity requires "
                "frame_buffer_capacity_gaussians."
            )
        max_gpu_cache_gb = value.get("max_gpu_cache_gb")
        if max_gpu_cache_gb is None or str(max_gpu_cache_gb).strip() == "":
            max_gpu_cache_bytes = None
        else:
            max_gpu_cache_bytes = int(float(max_gpu_cache_gb) * (1024**3))
        return {
            "enabled": enabled,
            "mode": mode,
            "assembly_mode": assembly_mode,
            "frame_buffer_capacity_gaussians": frame_buffer_capacity,
            "frame_buffer_growth_chunk_gaussians": growth_chunk,
            "frame_buffer_growth_factor": growth_factor,
            "frame_buffer_strict_capacity": strict_capacity,
            "max_gpu_cache_bytes": max_gpu_cache_bytes,
            "keep_last_visible_frames": int(value.get("keep_last_visible_frames", 2)),
            "evict_after_frames": (
                None
                if value.get("evict_after_frames") is None
                else int(value.get("evict_after_frames"))
            ),
            "strict_budget": bool(value.get("strict_budget", False)),
        }
