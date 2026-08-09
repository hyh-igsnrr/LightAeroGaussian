import json
import time
from pathlib import Path

import numpy as np
import torch


def read_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


class LodScene:
    """Loaded MatrixCity LoD data produced by the pipeline build-lod step."""

    def __init__(
        self,
        lod_root,
        lod_info_name="lod_info.pt",
        copy_memmap=True,
        runtime_sh_degree=None,
        runtime_copy_chunk_rows=1_000_000,
        runtime_cache=True,
        build_runtime_cache=True,
    ):
        self.lod_root = Path(lod_root)
        self.lod_info_name = lod_info_name
        self.copy_memmap = copy_memmap
        self.runtime_sh_degree = runtime_sh_degree
        self.runtime_copy_chunk_rows = int(runtime_copy_chunk_rows)
        self.runtime_cache = bool(runtime_cache)
        self.build_runtime_cache = bool(build_runtime_cache)

        self.cluster_info = None
        self.cluster_gaussians = None
        self.source_feat_dim = None
        self.runtime_feat_dim = None
        self.runtime_columns = None
        self.runtime_columns_applied = False
        self.lod_dict = None
        self.length_list = None
        self.length_offsets = {}
        self.lod_level_count = 0
        self.valid_lod_levels = []
        self.boxs_vertex = None
        self.box_centers = None
        self.block_names = []

    @classmethod
    def load(
        cls,
        lod_root,
        lod_info_name="lod_info.pt",
        copy_memmap=True,
        runtime_sh_degree=None,
        runtime_copy_chunk_rows=1_000_000,
        runtime_cache=True,
        build_runtime_cache=True,
    ):
        scene = cls(
            lod_root,
            lod_info_name=lod_info_name,
            copy_memmap=copy_memmap,
            runtime_sh_degree=runtime_sh_degree,
            runtime_copy_chunk_rows=runtime_copy_chunk_rows,
            runtime_cache=runtime_cache,
            build_runtime_cache=build_runtime_cache,
        )
        scene.load_data()
        return scene

    def load_data(self):
        print(f"Loading cluster metadata from {self.lod_root}")
        self.cluster_info = read_json(self.lod_root / "cluster_gaussians_info.json")
        total_points = int(self.cluster_info["total_points"])
        self.source_feat_dim = int(self.cluster_info["feat_dim"])
        self.runtime_columns = self._runtime_feature_columns(self.source_feat_dim)
        self.runtime_feat_dim = len(self.runtime_columns)
        source_size_gib = total_points * self.source_feat_dim * 4 / (1024**3)
        runtime_size_gib = total_points * self.runtime_feat_dim * 4 / (1024**3)
        print(
            "Opening cluster_gaussians.dat "
            f"shape=({total_points}, {self.source_feat_dim}), "
            f"copy_memmap={self.copy_memmap}, "
            f"runtime_sh_degree={self.runtime_sh_degree}, "
            f"runtime_feat_dim={self.runtime_feat_dim}"
        )
        if self.runtime_feat_dim != self.source_feat_dim:
            print(
                "Runtime feature truncation enabled: "
                f"source={source_size_gib:.2f} GiB, "
                f"runtime={runtime_size_gib:.2f} GiB"
            )
        cluster_data_path = self.lod_root / "cluster_gaussians.dat"
        data = np.memmap(
            cluster_data_path,
            dtype=np.float32,
            mode="r",
            shape=(
                total_points,
                self.source_feat_dim,
            ),
        )
        if self.copy_memmap:
            if self.runtime_feat_dim == self.source_feat_dim:
                data = self._copy_contiguous_features(
                    data,
                    total_points,
                    label="cluster_gaussians.dat",
                )
            else:
                cached = self._open_runtime_cache(total_points, source_data=data)
                if cached is not None:
                    data = self._copy_contiguous_features(
                        cached,
                        total_points,
                        label="cached runtime features",
                    )
                else:
                    cache_output = self._create_runtime_cache(total_points)
                    print(
                        "Copying runtime feature columns into RAM "
                        f"({self.runtime_feat_dim}/{self.source_feat_dim} dims, "
                        f"chunk_rows={self.runtime_copy_chunk_rows})..."
                    )
                    if cache_output is not None:
                        print(
                            "Writing compact runtime cache during this copy. "
                            "Future loads with the same runtime_sh_degree can reuse it."
                        )
                    data = self._copy_runtime_features(data, total_points, cache_output)
                self.runtime_columns_applied = True
        self.cluster_gaussians = torch.from_numpy(data)

        print(f"Loading {self.lod_info_name}")
        self.lod_dict = torch.load(self.lod_root / self.lod_info_name)
        self.length_list = self.lod_dict["length_list"]
        self.length_offsets = self._build_length_offsets(self.length_list)
        self.lod_level_count = int(self.lod_dict["lod_level_count"])
        self.valid_lod_levels = [
            key for key, value in self.length_list.items() if len(value) > 0
        ]
        print("Loading block boxes and centers")
        self.boxs_vertex = np.load(self.lod_root / "boxs_vertex.npy")
        self.box_centers = read_json(self.lod_root / "centers.json")
        self.block_names = self._load_block_names()
        print(
            f"LoD scene loaded: blocks={len(self.block_names) or self.boxs_vertex.shape[0]}, "
            f"lod_level_count={self.lod_level_count}, valid_lod_levels={self.valid_lod_levels}"
        )
        return self

    def _copy_runtime_features(self, data, total_points, cache_output=None):
        if self.runtime_copy_chunk_rows <= 0:
            raise ValueError(
                "runtime_copy_chunk_rows must be > 0, "
                f"got {self.runtime_copy_chunk_rows}"
            )
        output = np.empty((total_points, self.runtime_feat_dim), dtype=np.float32)
        groups = self._runtime_feature_groups()
        copy_start = time.perf_counter()
        for start in range(0, total_points, self.runtime_copy_chunk_rows):
            end = min(start + self.runtime_copy_chunk_rows, total_points)
            for source_slice, target_slice in groups:
                output[start:end, target_slice] = data[start:end, source_slice]
            if cache_output is not None:
                cache_output[start:end] = output[start:end]
            print(
                "  copied rows "
                f"{end}/{total_points} "
                f"({end / total_points * 100.0:.1f}%, "
                f"{self._rows_per_second(end, copy_start):.2f}M rows/s)",
                flush=True,
            )
        if cache_output is not None:
            cache_output.flush()
            self._close_memmap(cache_output)
            self._write_runtime_cache_meta(total_points)
        return output

    def _copy_contiguous_features(self, data, total_points, label):
        if self.runtime_copy_chunk_rows <= 0:
            raise ValueError(
                "runtime_copy_chunk_rows must be > 0, "
                f"got {self.runtime_copy_chunk_rows}"
            )
        row_bytes = int(self.runtime_feat_dim * np.dtype(np.float32).itemsize)
        total_bytes = int(total_points * row_bytes)
        chunk_bytes = min(
            total_bytes,
            int(self.runtime_copy_chunk_rows * row_bytes),
        )
        print(
            f"Copying {label} into RAM in sequential chunks "
            f"({total_bytes / (1024**3):.2f} GiB, "
            f"chunk_rows={self.runtime_copy_chunk_rows}, "
            f"chunk={chunk_bytes / (1024**2):.1f} MiB)...",
            flush=True,
        )
        output = np.empty((total_points, self.runtime_feat_dim), dtype=np.float32)
        copy_start = time.perf_counter()
        last_report_time = copy_start
        for start in range(0, total_points, self.runtime_copy_chunk_rows):
            end = min(start + self.runtime_copy_chunk_rows, total_points)
            output[start:end] = data[start:end]
            now = time.perf_counter()
            if start == 0 or end == total_points or now - last_report_time >= 5.0:
                self._print_copy_progress(
                    end,
                    total_points,
                    row_bytes,
                    copy_start,
                )
                last_report_time = now
        elapsed = max(time.perf_counter() - copy_start, 1e-6)
        print(
            f"Finished copying {label} into RAM: "
            f"{total_bytes / (1024**3):.2f} GiB in "
            f"{self._format_duration(elapsed)} "
            f"({total_bytes / elapsed / (1024**2):.1f} MiB/s).",
            flush=True,
        )
        return output

    def _runtime_cache_paths(self):
        degree = "full" if self.runtime_sh_degree is None else str(int(self.runtime_sh_degree))
        stem = (
            f"cluster_gaussians_runtime_sh{degree}_"
            f"fdim{self.source_feat_dim}_rdim{self.runtime_feat_dim}"
        )
        return self.lod_root / f"{stem}.dat", self.lod_root / f"{stem}.json"

    def _open_runtime_cache(self, total_points, source_data=None):
        if not self.runtime_cache:
            return None
        data_path, meta_path = self._runtime_cache_paths()
        if not data_path.exists() or not meta_path.exists():
            return None
        try:
            meta = read_json(meta_path)
        except Exception as exc:
            print(f"Runtime cache metadata is unreadable, rebuilding: {exc}")
            return None
        expected = self._runtime_cache_meta(total_points)
        if meta != expected:
            print("Runtime cache metadata does not match current source, rebuilding.")
            return None
        print(f"Using compact runtime cache: {data_path}")
        cache = np.memmap(
            data_path,
            dtype=np.float32,
            mode="r",
            shape=(total_points, self.runtime_feat_dim),
        )
        if source_data is not None and not self._validate_runtime_cache_samples(
            source_data, cache, total_points
        ):
            print("Runtime cache sample validation failed, rebuilding.")
            return None
        return cache

    def _validate_runtime_cache_samples(self, source_data, cache_data, total_points):
        sample_rows = np.unique(
            np.asarray(
                [
                    0,
                    min(1, total_points - 1),
                    min(12_345, total_points - 1),
                    total_points // 4,
                    total_points // 2,
                    (total_points * 3) // 4,
                    total_points - 1,
                ],
                dtype=np.int64,
            )
        )
        expected = source_data[sample_rows][:, self.runtime_columns]
        actual = cache_data[sample_rows]
        max_abs_diff = float(np.max(np.abs(expected - actual)))
        if max_abs_diff > 1e-6:
            print(
                "Runtime cache validation mismatch: "
                f"max_abs_diff={max_abs_diff:.6g}, sample_rows={sample_rows.tolist()}"
            )
            return False
        return True

    def _create_runtime_cache(self, total_points):
        if not self.runtime_cache or not self.build_runtime_cache:
            return None
        data_path, meta_path = self._runtime_cache_paths()
        data_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = data_path.with_suffix(data_path.suffix + ".tmp")
        tmp_meta_path = meta_path.with_suffix(meta_path.suffix + ".tmp")
        if tmp_path.exists():
            tmp_path.unlink()
        if tmp_meta_path.exists():
            tmp_meta_path.unlink()
        self._runtime_cache_tmp_paths = (tmp_path, tmp_meta_path, data_path, meta_path)
        return np.memmap(
            tmp_path,
            dtype=np.float32,
            mode="w+",
            shape=(total_points, self.runtime_feat_dim),
        )

    def _write_runtime_cache_meta(self, total_points):
        tmp_path, tmp_meta_path, data_path, meta_path = self._runtime_cache_tmp_paths
        meta = self._runtime_cache_meta(total_points)
        with open(tmp_meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        tmp_path.replace(data_path)
        tmp_meta_path.replace(meta_path)
        print(f"Saved compact runtime cache: {data_path}")

    @staticmethod
    def _close_memmap(value):
        mmap = getattr(value, "_mmap", None)
        if mmap is not None:
            mmap.close()

    def _runtime_cache_meta(self, total_points):
        return {
            "total_points": int(total_points),
            "source_feat_dim": int(self.source_feat_dim),
            "runtime_feat_dim": int(self.runtime_feat_dim),
            "runtime_sh_degree": self.runtime_sh_degree,
            "runtime_columns": [int(value) for value in self.runtime_columns],
            "dtype": "float32",
        }

    @staticmethod
    def _rows_per_second(done_rows, start_time):
        elapsed = max(time.perf_counter() - start_time, 1e-6)
        return done_rows / elapsed / 1_000_000.0

    @classmethod
    def _print_copy_progress(
        cls,
        done_rows,
        total_rows,
        row_bytes,
        start_time,
    ):
        elapsed = max(time.perf_counter() - start_time, 1e-6)
        done_bytes = int(done_rows * row_bytes)
        total_bytes = int(total_rows * row_bytes)
        bytes_per_second = done_bytes / elapsed
        remaining_seconds = (
            (total_bytes - done_bytes) / bytes_per_second
            if bytes_per_second > 0
            else 0.0
        )
        print(
            "  copied "
            f"{done_rows:,}/{total_rows:,} rows "
            f"({done_rows / total_rows * 100.0:5.1f}%, "
            f"{done_bytes / (1024**3):.2f}/{total_bytes / (1024**3):.2f} GiB, "
            f"{bytes_per_second / (1024**2):.1f} MiB/s, "
            f"elapsed {cls._format_duration(elapsed)}, "
            f"ETA {cls._format_duration(remaining_seconds)})",
            flush=True,
        )

    @staticmethod
    def _format_duration(seconds):
        total_seconds = max(0, int(round(float(seconds))))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours}h {minutes:02d}m {seconds:02d}s"
        if minutes:
            return f"{minutes}m {seconds:02d}s"
        return f"{seconds}s"

    def _runtime_feature_groups(self):
        groups = []
        target_start = 0
        run_start = int(self.runtime_columns[0])
        previous = run_start
        for value in [int(v) for v in self.runtime_columns[1:]]:
            if value == previous + 1:
                previous = value
                continue
            run_len = previous - run_start + 1
            groups.append(
                (
                    slice(run_start, previous + 1),
                    slice(target_start, target_start + run_len),
                )
            )
            target_start += run_len
            run_start = value
            previous = value
        run_len = previous - run_start + 1
        groups.append(
            (
                slice(run_start, previous + 1),
                slice(target_start, target_start + run_len),
            )
        )
        return groups

    def _runtime_feature_columns(self, feat_dim):
        if self.runtime_sh_degree is None:
            return np.arange(feat_dim, dtype=np.int64)
        degree = int(self.runtime_sh_degree)
        if degree < 0:
            raise ValueError(f"runtime_sh_degree must be >= 0, got {degree}")
        sh_coeff_count = (degree + 1) ** 2
        color_dim = sh_coeff_count * 3
        runtime_feat_dim = 10 + color_dim + 1
        if runtime_feat_dim > feat_dim:
            raise ValueError(
                f"runtime_sh_degree={degree} needs {runtime_feat_dim} dims, "
                f"but source feat_dim is {feat_dim}"
            )
        return np.concatenate(
            [
                np.arange(0, 10, dtype=np.int64),
                np.arange(10, 10 + color_dim, dtype=np.int64),
                np.array([feat_dim - 1], dtype=np.int64),
            ]
        )

    def _load_block_names(self):
        summary_path = self.lod_root / "build_lod_summary.json"
        if not summary_path.exists():
            return []
        summary = read_json(summary_path)
        return list(summary.get("blocks", {}).keys())

    def block_records(self, block_ids):
        records = []
        for block_id in block_ids:
            name = (
                self.block_names[block_id]
                if block_id < len(self.block_names)
                else None
            )
            records.append({"id": int(block_id), "name": name})
        return records

    def block_lod_indices(self, block_id, lod_level):
        if (
            lod_level not in self.length_list
            or block_id >= len(self.length_list[lod_level])
        ):
            raise IndexError(
                f"Invalid LoD selection: block_id={block_id}, lod_level={lod_level}, "
                f"valid_lod_levels={self.valid_lod_levels}"
            )
        offsets = self.length_offsets[lod_level]
        start = int(offsets[block_id])
        end = int(offsets[block_id + 1])
        return self.lod_dict[lod_level][start:end]

    def indices_for_selection(self, block_ids, lod_levels):
        indices = []
        for block_id, lod_level in zip(block_ids, lod_levels):
            indices.append(self.block_lod_indices(block_id, lod_level))
        if not indices:
            return None
        return torch.cat(indices, dim=0).long()

    @staticmethod
    def _build_length_offsets(length_list):
        offsets = {}
        for lod_level, lengths in length_list.items():
            prefix = [0]
            total = 0
            for length in lengths:
                total += int(length)
                prefix.append(total)
            offsets[lod_level] = prefix
        return offsets
