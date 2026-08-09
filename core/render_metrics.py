import statistics
import time
from contextlib import contextmanager


@contextmanager
def elapsed_timer():
    start = time.perf_counter()
    record = {}
    try:
        yield record
    finally:
        record["seconds"] = time.perf_counter() - start


def reset_cuda_peak(device):
    if not cuda_metrics_available(device):
        return False
    import torch

    device_index = cuda_device_index(device)
    with torch.cuda.device(device_index):
        torch.cuda.reset_peak_memory_stats(device_index)
    return True


def cuda_metrics_available(device):
    if not str(device).startswith("cuda"):
        return False
    import torch

    return bool(torch.cuda.is_available())


def cuda_device_index(device):
    if not cuda_metrics_available(device):
        return None
    import torch

    parsed = torch.device(device)
    return torch.cuda.current_device() if parsed.index is None else parsed.index


def cuda_memory_snapshot(device):
    if not cuda_metrics_available(device):
        return {
            "cuda_metrics_available": False,
            "cuda_device": str(device),
            "allocated_gb": None,
            "reserved_gb": None,
            "free_gb": None,
            "total_gb": None,
        }
    import torch

    device_index = cuda_device_index(device)
    with torch.cuda.device(device_index):
        free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
        return {
            "cuda_metrics_available": True,
            "cuda_device": str(device),
            "allocated_gb": torch.cuda.memory_allocated(device_index) / 1024**3,
            "reserved_gb": torch.cuda.memory_reserved(device_index) / 1024**3,
            "free_gb": free_bytes / 1024**3,
            "total_gb": total_bytes / 1024**3,
        }


def cuda_metrics(device):
    if not cuda_metrics_available(device):
        metrics = cuda_memory_snapshot(device)
        metrics.update(
            {
                "peak_allocated_gb": None,
                "peak_reserved_gb": None,
            }
        )
        return metrics
    import torch

    device_index = cuda_device_index(device)
    with torch.cuda.device(device_index):
        torch.cuda.synchronize(device_index)
        metrics = {
            "peak_allocated_gb": torch.cuda.max_memory_allocated(device_index) / 1024**3,
            "peak_reserved_gb": torch.cuda.max_memory_reserved(device_index) / 1024**3,
        }
        metrics.update(cuda_memory_snapshot(device))
    return metrics


def fps_from_seconds(seconds):
    return None if seconds <= 0 else 1.0 / seconds


def _numeric_values(values):
    return [
        float(value)
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]


def _percentile(values, fraction):
    if not values:
        return None
    sorted_values = sorted(values)
    index = min(
        len(sorted_values) - 1,
        int(round(float(fraction) * (len(sorted_values) - 1))),
    )
    return sorted_values[index]


def summarize_frames(frames, ignore_first_n=0):
    rendered = [frame for frame in frames if frame.get("status") == "rendered"]
    ignored_rendered_frames = max(0, min(int(ignore_first_n), len(rendered)))
    measured = rendered[ignored_rendered_frames:]
    if not measured:
        return {
            "rendered_frames": len(rendered),
            "measured_rendered_frames": 0,
            "ignored_rendered_frames": ignored_rendered_frames,
            "total_frames": len(frames),
        }
    times = [frame["interactive_time_seconds"] for frame in measured]
    fps_values = [frame["interactive_fps"] for frame in measured if frame.get("interactive_fps")]
    reserved = _numeric_values(frame.get("peak_reserved_gb") for frame in measured)
    allocated = _numeric_values(frame.get("peak_allocated_gb") for frame in measured)
    free = _numeric_values(
        frame.get("cuda_device_free_after_render_gb", frame.get("free_gb"))
        for frame in measured
    )
    summary = {
        "rendered_frames": len(rendered),
        "measured_rendered_frames": len(measured),
        "ignored_rendered_frames": ignored_rendered_frames,
        "total_frames": len(frames),
        "avg_interactive_fps": len(times) / sum(times),
        "median_interactive_fps": statistics.median(fps_values),
        "p95_interactive_time_ms": _percentile(times, 0.95) * 1000.0,
        "p99_interactive_time_ms": _percentile(times, 0.99) * 1000.0,
        "avg_interactive_time_ms": statistics.mean(times) * 1000.0,
        "min_interactive_fps": min(fps_values),
        "max_interactive_fps": max(fps_values),
        "max_peak_reserved_gb": max(reserved) if reserved else None,
        "max_peak_allocated_gb": max(allocated) if allocated else None,
        "min_free_gb": min(free) if free else None,
        "cuda_profiled_frames": sum(
            1 for frame in measured if frame.get("cuda_profile_enabled") is True
        ),
    }

    event_sources = {
        "h2d_cuda_event_ms": [
            frame.get("gather_stats", {}).get("h2d_cuda_event_ms")
            for frame in measured
        ],
        "cat_cuda_event_ms": [
            frame.get("gather_stats", {}).get("cat_cuda_event_ms")
            for frame in measured
        ],
        "split_cuda_event_ms": [
            frame.get("gather_stats", {}).get("split_cuda_event_ms")
            for frame in measured
        ],
        "assembly_cuda_event_ms": [
            frame.get("gather_stats", {}).get("assembly_cuda_event_ms")
            for frame in measured
        ],
        "render_cuda_event_ms": [
            frame.get("render_cuda_event_ms") for frame in measured
        ],
    }
    for name, source_values in event_sources.items():
        values = _numeric_values(source_values)
        summary[f"{name}_samples"] = len(values)
        summary[f"avg_{name}"] = statistics.mean(values) if values else None
        summary[f"p95_{name}"] = _percentile(values, 0.95)

    peak_fields = (
        "cuda_gather_peak_allocated_gb",
        "cuda_gather_peak_reserved_gb",
        "cuda_render_peak_allocated_gb",
        "cuda_render_peak_reserved_gb",
        "cuda_gather_peak_allocated_delta_gb",
        "cuda_render_peak_allocated_delta_gb",
    )
    for name in peak_fields:
        values = _numeric_values(frame.get(name) for frame in measured)
        summary[f"max_{name}"] = max(values) if values else None
    return summary


def rolling_average(values, window):
    result = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        chunk = [value for value in values[start : index + 1] if value is not None]
        result.append(sum(chunk) / len(chunk) if chunk else None)
    return result
