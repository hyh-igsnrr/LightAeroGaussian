import argparse
import copy
import json
import time
from pathlib import Path

from PIL import Image

from core.camera_paths import load_camera_routes
from core.config import load_config
from core.render_metrics import (
    cuda_device_index,
    cuda_memory_snapshot,
    cuda_metrics,
    cuda_metrics_available,
    fps_from_seconds,
    reset_cuda_peak,
    rolling_average,
    summarize_frames,
)
from core.video_writer import write_video
from realtime import CameraState, LodRenderer, LodScene, LodSelector, LodStreamer, camera_intrinsics, frame_c2w


def config_background(config):
    value = config.get("background", [0.2352, 0.2588, 0.3215])
    if len(value) != 3:
        raise ValueError("render_video.background must contain exactly 3 RGB values.")
    return [float(v) for v in value]


def save_rgb(path, rgb):
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)).save(path)


def synchronize_device(device):
    if not cuda_metrics_available(device):
        return
    import torch

    torch.cuda.synchronize(cuda_device_index(device))


def frame_output_name(route_name, route_frame_index, frame):
    source_name = Path(frame.get("file_path", f"frame_{route_frame_index:06d}")).name
    safe_route = route_name.replace(" ", "_")
    return f"{safe_route}_{route_frame_index:06d}_{source_name}.png"


def safe_path_name(value, fallback="route"):
    text = str(value or "").strip().replace("\\", "/")
    if not text:
        text = fallback
    parts = [part for part in text.split("/") if part not in ("", ".", "..")]
    text = parts[0] if parts else fallback
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in text)
    return safe or fallback


def route_output_dir_name(route, config):
    explicit = config.get("run_dir_name")
    if explicit:
        return safe_path_name(explicit, fallback=route.name)
    if route.frames:
        frame_path = route.frames[0].get("file_path")
        if frame_path:
            return safe_path_name(frame_path, fallback=route.name)
    return safe_path_name(route.name, fallback="route")


def per_route_output_root(output_parent, route, config, multi_route=False):
    route_dir = route_output_dir_name(route, {**config, "run_dir_name": None})
    if multi_route and config.get("run_dir_name"):
        return output_parent / safe_path_name(config.get("run_dir_name")) / route_dir
    if multi_route:
        return output_parent / route_dir
    return output_parent / route_output_dir_name(route, config)


def selected_route_frames(route, config):
    """Return `(original_route_frame_index, frame)` pairs after benchmark filters."""
    indexed_frames = list(enumerate(route.frames))
    frame_indices = config.get("frame_indices")
    if frame_indices is not None:
        wanted = {int(index) for index in frame_indices}
        indexed_frames = [(index, frame) for index, frame in indexed_frames if index in wanted]
    else:
        frame_range = config.get("frame_range")
        if frame_range:
            if len(frame_range) != 2:
                raise ValueError("render_video.frame_range must be [start, end_exclusive].")
            start, end = int(frame_range[0]), int(frame_range[1])
            indexed_frames = [
                (index, frame)
                for index, frame in indexed_frames
                if start <= index < end
            ]
        stride = int(config.get("frame_stride", 1))
        if stride <= 0:
            raise ValueError(f"render_video.frame_stride must be > 0, got {stride}.")
        if stride > 1:
            indexed_frames = indexed_frames[::stride]

    max_frames = config.get("max_frames")
    if max_frames is not None:
        indexed_frames = indexed_frames[: int(max_frames)]
    return indexed_frames


def export_video_from_frames(frame_logs, output_root, video_config, save_images):
    """Write MP4 from current metrics and current/prior-pass PNG files."""
    video_path = Path(output_root) / video_config.get("path", "video/render_video.mp4")
    image_source = "saved_this_run" if save_images else "existing_images_from_prior_pass"
    if not save_images:
        print(
            "save_images=false: reusing existing PNGs and applying metrics "
            "from this run to the video overlay."
        )
    written_path = write_video(
        frame_logs,
        video_path,
        video_fps=video_config.get("video_fps", 40),
        overlay=video_config.get("overlay", True),
        fps_field=video_config.get("fps_field", "interactive_fps_avg"),
    )
    return {
        "video_path": written_path,
        "video_image_source": image_source,
        "video_frame_count": sum(
            frame.get("status") == "rendered" and bool(frame.get("output_path"))
            for frame in frame_logs
        ),
    }


def count_lod_levels(lod_levels):
    counts = {}
    for lod_level in lod_levels:
        counts[lod_level] = counts.get(lod_level, 0) + 1
    return dict(sorted(counts.items()))


def estimate_gaussians_by_lod(scene, block_ids, lod_levels):
    counts = {}
    for block_id, lod_level in zip(block_ids, lod_levels):
        value = 0
        if lod_level in scene.length_list and block_id < len(scene.length_list[lod_level]):
            value = int(scene.length_list[lod_level][block_id])
        counts[lod_level] = counts.get(lod_level, 0) + value
    return dict(sorted(counts.items()))


def create_render_runtime(config):
    lod_root = Path(config["lod_root"])
    output_parent = Path(config["output_root"])
    output_parent.mkdir(parents=True, exist_ok=True)
    requested_device = config.get("device", "cuda")
    resolved_device_index = cuda_device_index(requested_device)
    device = (
        f"cuda:{resolved_device_index}"
        if resolved_device_index is not None
        else requested_device
    )
    background = config_background(config)
    radius_clip = float(config.get("radius_clip", 0.0))
    profile = bool(config.get("profile", False))

    print(f"Loading LoD data from {lod_root}")
    scene = LodScene.load(
        lod_root,
        lod_info_name=config.get("lod_info_name", "lod_info.pt"),
        copy_memmap=bool(config.get("copy_cluster_to_ram", False)),
        runtime_sh_degree=config.get("runtime_sh_degree"),
        runtime_copy_chunk_rows=int(config.get("runtime_copy_chunk_rows", 1_000_000)),
        runtime_cache=bool(config.get("runtime_cache", True)),
        build_runtime_cache=bool(config.get("build_runtime_cache", True)),
    )
    selector = LodSelector(
        scene,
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
    streamer = LodStreamer(
        scene,
        device=device,
        profile=profile,
        async_preload=bool(config.get("async_preload", False)),
        stream_cache=config.get("stream_cache"),
    )
    renderer = LodRenderer(
        device=device,
        sh_evaluation_mode=config.get("sh_evaluation_mode", "rasterizer"),
        packed=bool(config.get("rasterization_packed", True)),
    )
    routes = load_camera_routes(config["camera"])
    return {
        "lod_root": lod_root,
        "output_parent": output_parent,
        "requested_device": requested_device,
        "device": device,
        "background": background,
        "radius_clip": radius_clip,
        "scene": scene,
        "selector": selector,
        "streamer": streamer,
        "renderer": renderer,
        "routes": routes,
    }


def run_render_video(config, runtime=None, summary_metadata=None):
    runtime = runtime or create_render_runtime(config)
    lod_root = runtime["lod_root"]
    output_parent = runtime["output_parent"]
    requested_device = runtime["requested_device"]
    device = runtime["device"]
    background = runtime["background"]
    radius_clip = runtime["radius_clip"]
    scene = runtime["scene"]
    selector = runtime["selector"]
    streamer = runtime["streamer"]
    renderer = runtime["renderer"]
    routes = runtime["routes"]
    save_images = bool(config.get("save_images", False))
    profile = bool(config.get("profile", False))
    cuda_profile_enabled = profile and cuda_metrics_available(device)

    route_outputs = {}
    for route_index, route in enumerate(routes):
        output_root = per_route_output_root(
            output_parent,
            route,
            config,
            multi_route=len(routes) > 1,
        )
        images_root = output_root / config.get("images_dir", "images")
        output_root.mkdir(parents=True, exist_ok=True)
        images_root.mkdir(parents=True, exist_ok=True)
        route_outputs[route_index] = (output_root, images_root)
        print(f"Saving route {route.name} to {output_root}")

    frame_logs = []
    global_frame_index = 0
    for route_index, route in enumerate(routes):
        output_root, images_root = route_outputs[route_index]
        width, height, k = camera_intrinsics(route.camera_info)
        route_frames = selected_route_frames(route, config)
        for route_frame_index, frame in route_frames:
            c2w = frame_c2w(frame)
            camera_state = CameraState(c2w, width, height, route.camera_info)
#            reset_cuda_peak(device)
            interactive_start = time.perf_counter()
            select_start = time.perf_counter()
            selection = selector.select(camera_state, (width, height))
            select_seconds = time.perf_counter() - select_start
            block_ids = selection.block_ids
            lod_levels = selection.lod_levels
            lod_counts = count_lod_levels(lod_levels)
            estimated_gaussians_by_lod = estimate_gaussians_by_lod(
                scene,
                block_ids,
                lod_levels,
            )
            frame_log = {
                "frame_index": global_frame_index,
                "route_index": route_index,
                "route_name": route.name,
                "route_frame_index": route_frame_index,
                "camera_source": route.source_path,
                "camera_file_path": frame.get("file_path"),
                "camera_position": c2w[:3, 3].astype(float).tolist(),
#                "selected_block_ids": block_ids,
#                "selected_blocks": scene.block_records(block_ids),
                "lod_levels": lod_levels,
                "lod_counts": lod_counts,
                "estimated_gaussians_by_lod": estimated_gaussians_by_lod,
                "frustum_far": selection.frustum_far,
                "forced_blocks": selection.forced,
                "selection_profile": selection.profile,
            }
#            print(f"Frame {global_frame_index}: route={route.name}, blocks={block_ids}, lod={lod_levels}")
            if not block_ids:
                frame_log["status"] = "no_visible_blocks"
                frame_log["interactive_time_seconds"] = time.perf_counter() - interactive_start
                frame_log["select_seconds"] = select_seconds
                frame_log["unaccounted_seconds"] = (
                    frame_log["interactive_time_seconds"] - select_seconds
                )
                frame_log["interactive_fps"] = fps_from_seconds(frame_log["interactive_time_seconds"])
                frame_logs.append(frame_log)
                global_frame_index += 1
                continue

            cuda_before_gather = None
            cuda_after_gather = None
            cuda_after_render = None
            profiling_overhead_seconds = 0.0
            profiling_overhead_inside_interactive_seconds = 0.0
            if cuda_profile_enabled:
                profile_start = time.perf_counter()
                synchronize_device(device)
                cuda_before_gather = cuda_memory_snapshot(device)
                reset_cuda_peak(device)
                profile_elapsed = time.perf_counter() - profile_start
                profiling_overhead_seconds += profile_elapsed
                profiling_overhead_inside_interactive_seconds += profile_elapsed

            gather_start = time.perf_counter()
            gaussians, gather_stats = streamer.gather_with_stats(block_ids, lod_levels)
            gather_wall_seconds = time.perf_counter() - gather_start
            if cuda_profile_enabled:
                profile_start = time.perf_counter()
                cuda_after_gather = cuda_metrics(device)
                reset_cuda_peak(device)
                profile_elapsed = time.perf_counter() - profile_start
                profiling_overhead_seconds += profile_elapsed
                profiling_overhead_inside_interactive_seconds += profile_elapsed

            render_rgb_start = time.perf_counter()
            render_start_event = None
            render_end_event = None
            if cuda_profile_enabled:
                import torch

                device_index = cuda_device_index(device)
                with torch.cuda.device(device_index):
                    render_stream = torch.cuda.current_stream(device_index)
                    render_start_event = torch.cuda.Event(enable_timing=True)
                    render_end_event = torch.cuda.Event(enable_timing=True)
                    render_start_event.record(render_stream)
            rgb_tensor = renderer.render_rgb_tensor(
                gaussians,
                c2w,
                k,
                width,
                height,
                background,
                radius_clip=radius_clip,
            )
            if render_end_event is not None:
                render_end_event.record(render_stream)
            synchronize_device(device)
            render_rgb_seconds = time.perf_counter() - render_rgb_start
            render_cuda_event_ms = (
                None
                if render_end_event is None
                else float(render_start_event.elapsed_time(render_end_event))
            )
            interactive_elapsed = time.perf_counter() - interactive_start
            if cuda_profile_enabled:
                profile_start = time.perf_counter()
                cuda_after_render = cuda_metrics(device)
                profiling_overhead_seconds += time.perf_counter() - profile_start
            unaccounted_seconds = interactive_elapsed - (
                select_seconds
                + gather_wall_seconds
                + render_rgb_seconds
            )
            if cuda_profile_enabled:
                gather_peak_allocated = cuda_after_gather["peak_allocated_gb"]
                gather_peak_reserved = cuda_after_gather["peak_reserved_gb"]
                render_peak_allocated = cuda_after_render["peak_allocated_gb"]
                render_peak_reserved = cuda_after_render["peak_reserved_gb"]
                cuda_frame_metrics = {
                    "cuda_metrics_available": True,
                    "cuda_profile_enabled": True,
                    "cuda_device": str(device),
                    "cuda_torch_allocated_start_gb": cuda_before_gather["allocated_gb"],
                    "cuda_torch_reserved_start_gb": cuda_before_gather["reserved_gb"],
                    "cuda_device_free_start_gb": cuda_before_gather["free_gb"],
                    "cuda_device_total_gb": cuda_before_gather["total_gb"],
                    "cuda_torch_allocated_after_gather_gb": cuda_after_gather["allocated_gb"],
                    "cuda_torch_reserved_after_gather_gb": cuda_after_gather["reserved_gb"],
                    "cuda_device_free_after_gather_gb": cuda_after_gather["free_gb"],
                    "cuda_gather_peak_allocated_gb": gather_peak_allocated,
                    "cuda_gather_peak_reserved_gb": gather_peak_reserved,
                    "cuda_gather_peak_allocated_delta_gb": max(
                        0.0,
                        gather_peak_allocated - cuda_before_gather["allocated_gb"],
                    ),
                    "cuda_torch_allocated_after_render_gb": cuda_after_render["allocated_gb"],
                    "cuda_torch_reserved_after_render_gb": cuda_after_render["reserved_gb"],
                    "cuda_device_free_after_render_gb": cuda_after_render["free_gb"],
                    "cuda_render_peak_allocated_gb": render_peak_allocated,
                    "cuda_render_peak_reserved_gb": render_peak_reserved,
                    "cuda_render_peak_allocated_delta_gb": max(
                        0.0,
                        render_peak_allocated - cuda_after_gather["allocated_gb"],
                    ),
                    "peak_allocated_gb": max(
                        gather_peak_allocated,
                        render_peak_allocated,
                    ),
                    "peak_reserved_gb": max(
                        gather_peak_reserved,
                        render_peak_reserved,
                    ),
                    "allocated_gb": cuda_after_render["allocated_gb"],
                    "reserved_gb": cuda_after_render["reserved_gb"],
                    "free_gb": cuda_after_render["free_gb"],
                    "total_gb": cuda_after_render["total_gb"],
                }
            else:
                nullable_cuda_fields = (
                    "cuda_torch_allocated_start_gb",
                    "cuda_torch_reserved_start_gb",
                    "cuda_device_free_start_gb",
                    "cuda_device_total_gb",
                    "cuda_torch_allocated_after_gather_gb",
                    "cuda_torch_reserved_after_gather_gb",
                    "cuda_device_free_after_gather_gb",
                    "cuda_gather_peak_allocated_gb",
                    "cuda_gather_peak_reserved_gb",
                    "cuda_gather_peak_allocated_delta_gb",
                    "cuda_torch_allocated_after_render_gb",
                    "cuda_torch_reserved_after_render_gb",
                    "cuda_device_free_after_render_gb",
                    "cuda_render_peak_allocated_gb",
                    "cuda_render_peak_reserved_gb",
                    "cuda_render_peak_allocated_delta_gb",
                    "peak_allocated_gb",
                    "peak_reserved_gb",
                    "allocated_gb",
                    "reserved_gb",
                    "free_gb",
                    "total_gb",
                )
                cuda_frame_metrics = {name: None for name in nullable_cuda_fields}
                cuda_frame_metrics.update(
                    {
                        "cuda_metrics_available": cuda_metrics_available(device),
                        "cuda_profile_enabled": False,
                        "cuda_device": str(device),
                    }
                )
            image_path = images_root / frame_output_name(route.name, route_frame_index, frame)
            gpu_to_cpu_seconds = 0.0
            rgb = None
            if save_images:
                gpu_to_cpu_start = time.perf_counter()
                rgb = renderer.rgb_tensor_to_numpy(rgb_tensor)
                gpu_to_cpu_seconds = time.perf_counter() - gpu_to_cpu_start
            del rgb_tensor
            save_start = time.perf_counter()
            if save_images:
                save_rgb(image_path, rgb)
            frame_log.update(
                {
                    "status": "rendered",
                    "output_path": str(image_path),
                    "gaussian_count": int(gaussians[0].shape[0]),
                    "estimated_gaussian_count": selection.estimated_gaussian_count,
                    "select_seconds": select_seconds,
                    "gather_stats": gather_stats,
                    "gather_wall_seconds": gather_wall_seconds,
                    "render_rgb_seconds": render_rgb_seconds,
                    "render_cuda_event_ms": render_cuda_event_ms,
                    "profiling_overhead_seconds": profiling_overhead_seconds,
                    "profiling_overhead_inside_interactive_seconds": (
                        profiling_overhead_inside_interactive_seconds
                    ),
                    "gpu_to_cpu_seconds": gpu_to_cpu_seconds,
                    "interactive_time_seconds": interactive_elapsed,
                    "unaccounted_seconds": unaccounted_seconds,
                    "interactive_fps": fps_from_seconds(interactive_elapsed),
                    "image_save_seconds": time.perf_counter() - save_start,
                }
            )
            frame_log.update(cuda_frame_metrics)
            frame_logs.append(frame_log)
            global_frame_index += 1

    avg_window = int(config.get("metrics", {}).get("fps_average_window", 30))
    route_summaries = []
    video_config = config.get("video", {})
    ignore_first_n = int(config.get("metrics", {}).get("ignore_first_n", 0))
    timing_mode = (
        "cuda_events_synchronized_stages"
        if cuda_profile_enabled
        else "end_to_end_synchronized_gather_submission_only"
    )
    for route_index, route in enumerate(routes):
        output_root, images_root = route_outputs[route_index]
        route_frame_logs = [
            frame for frame in frame_logs if frame.get("route_index") == route_index
        ]
        rendered_fps = [frame.get("interactive_fps") for frame in route_frame_logs]
        for frame, avg_fps in zip(route_frame_logs, rolling_average(rendered_fps, avg_window)):
            frame["interactive_fps_avg"] = avg_fps

        summary = {
            "lod_root": str(lod_root),
            "device": str(device),
            "requested_device": str(requested_device),
            "output_parent": str(output_parent),
            "output_root": str(output_root),
            "images_root": str(images_root),
            "fixed_lod_level": config.get("fixed_lod_level", "lod5"),
            "lod_mode": config.get("lod_mode", "analytical_sse"),
            "sse_tau_pixels": config.get("sse_tau_pixels"),
            "geometric_error_source": config.get("geometric_error_source"),
            "geometric_error_scale": config.get("geometric_error_scale"),
            "lod_fov_override": config.get("lod_fov_override"),
            "force_block_ids": config.get("force_block_ids"),
            "frustum_far_margin": float(config.get("frustum_far_margin", 1.5)),
            "selection_fov_margin": float(config.get("selection_fov_margin", 1.0)),
            "sat_use_gpu": bool(config.get("sat_use_gpu", True)),
            "sort_visible_by_distance": bool(config.get("sort_visible_by_distance", True)),
            "content_weighted_sse": config.get("content_weighted_sse"),
            "runtime_sh_degree": config.get("runtime_sh_degree"),
            "sh_evaluation_mode": config.get("sh_evaluation_mode", "rasterizer"),
            "rasterization_packed": bool(config.get("rasterization_packed", True)),
            "profile": profile,
            "timing_mode": timing_mode,
            "copy_cluster_to_ram": bool(config.get("copy_cluster_to_ram", False)),
            "runtime_cache": bool(config.get("runtime_cache", True)),
            "build_runtime_cache": bool(config.get("build_runtime_cache", True)),
            "stream_cache": config.get("stream_cache"),
            "save_images": save_images,
            "background": background,
            "radius_clip": radius_clip,
            "cluster_info": scene.cluster_info,
            "block_names": scene.block_names,
            "routes": [
                {
                    "name": route.name,
                    "source_path": route.source_path,
                    "frame_count": len(route.frames),
                    "selected_frame_count": len(selected_route_frames(route, config)),
                }
            ],
            "multi_route_run": len(routes) > 1,
            "frame_range": config.get("frame_range"),
            "frame_indices": config.get("frame_indices"),
            "frame_stride": int(config.get("frame_stride", 1)),
            "max_frames": config.get("max_frames"),
            "metrics_ignore_first_n": ignore_first_n,
            "metrics_summary": summarize_frames(
                route_frame_logs,
                ignore_first_n=ignore_first_n,
            ),
            "frames": route_frame_logs,
        }
        if summary_metadata:
            summary.update(summary_metadata)

        summary_path = output_root / config.get("summary_name", "render_video_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"Saved render/video summary to {summary_path}")

        if video_config.get("enabled", True):
            try:
                summary.update(export_video_from_frames(
                    route_frame_logs,
                    output_root,
                    video_config,
                    save_images=save_images,
                ))
            except Exception as exc:
                summary["video_path"] = None
                summary["video_export_error"] = f"{type(exc).__name__}: {exc}"
                with open(summary_path, "w", encoding="utf-8") as f:
                    json.dump(summary, f, ensure_ascii=False, indent=2)
                raise
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(f"Saved video to {summary['video_path']}")
        route_summaries.append(summary)
    return route_summaries[0] if len(route_summaries) == 1 else route_summaries


RENDER_MODES = ("benchmark", "images", "two-pass")


def config_for_render_pass(config, *, save_images, summary_name):
    pass_config = copy.deepcopy(config)
    pass_config["save_images"] = bool(save_images)
    pass_config["summary_name"] = summary_name
    pass_config["video"] = {
        **pass_config.get("video", {}),
        "enabled": False,
    }
    return pass_config


def write_render_summary(summary, summary_name):
    summary_path = Path(summary["output_root"]) / summary_name
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return summary_path


def summary_list(result):
    return result if isinstance(result, list) else [result]


def frame_alignment_signature(frame):
    return (
        frame.get("route_index"),
        frame.get("route_name"),
        frame.get("route_frame_index"),
        frame.get("status"),
        frame.get("output_path"),
    )


def validate_two_pass_alignment(benchmark_result, image_result):
    benchmark_summaries = summary_list(benchmark_result)
    image_summaries = summary_list(image_result)
    if len(benchmark_summaries) != len(image_summaries):
        raise RuntimeError(
            "Two-pass route count mismatch: "
            f"benchmark={len(benchmark_summaries)}, images={len(image_summaries)}."
        )

    for benchmark_summary, image_summary in zip(
        benchmark_summaries,
        image_summaries,
    ):
        benchmark_frames = [
            frame_alignment_signature(frame)
            for frame in benchmark_summary["frames"]
        ]
        image_frames = [
            frame_alignment_signature(frame)
            for frame in image_summary["frames"]
        ]
        if benchmark_frames != image_frames:
            raise RuntimeError(
                "Two-pass frame mismatch for route "
                f"{benchmark_summary['routes'][0]['name']!r}; refusing to pair "
                "benchmark timings with non-matching images."
            )


def finalize_two_pass_result(benchmark_result, image_result, config):
    validate_two_pass_alignment(benchmark_result, image_result)
    summaries = summary_list(benchmark_result)
    summary_name = config.get("summary_name", "render_video_summary.json")
    capture_summary_name = config.get(
        "capture_summary_name",
        "render_video_capture_summary.json",
    )
    video_config = config.get("video", {})

    for summary in summaries:
        summary.update(
            {
                "two_pass_completed": True,
                "two_pass_order": ["benchmark", "images"],
                "runtime_initialization_count": 1,
                "reported_performance_pass": "benchmark",
                "reported_image_pass": "images",
                "image_pass_completed": True,
                "capture_summary_name": capture_summary_name,
                "timing_isolated_from_image_saving": True,
            }
        )
        if video_config.get("enabled", True):
            try:
                summary.update(
                    export_video_from_frames(
                        summary["frames"],
                        summary["output_root"],
                        video_config,
                        save_images=False,
                    )
                )
                summary["video_image_source"] = "two_pass_image_pass"
            except Exception as exc:
                summary["two_pass_completed"] = False
                summary["video_path"] = None
                summary["video_export_error"] = f"{type(exc).__name__}: {exc}"
                write_render_summary(summary, summary_name)
                raise
        summary_path = write_render_summary(summary, summary_name)
        print(f"Saved final two-pass summary to {summary_path}")
        if summary.get("video_path"):
            print(f"Saved video to {summary['video_path']}")
    return benchmark_result


def run_render_video_mode(config, mode=None):
    if mode is None:
        mode = config.get("mode")
    if mode is None:
        return run_render_video(config)
    if mode not in RENDER_MODES:
        raise ValueError(f"Unsupported render mode: {mode}. Expected one of {RENDER_MODES}.")

    summary_name = config.get("summary_name", "render_video_summary.json")
    capture_summary_name = config.get(
        "capture_summary_name",
        "render_video_capture_summary.json",
    )
    if mode in ("images", "two-pass") and capture_summary_name == summary_name:
        raise ValueError(
            "capture_summary_name must differ from summary_name so image-pass "
            "timings cannot overwrite benchmark results."
        )

    if mode == "benchmark":
        benchmark_config = config_for_render_pass(
            config,
            save_images=False,
            summary_name=summary_name,
        )
        return run_render_video(
            benchmark_config,
            summary_metadata={
                "execution_mode": "benchmark",
                "pass_role": "benchmark",
                "timing_valid": True,
                "reported_performance": True,
            },
        )

    if mode == "images":
        image_config = config_for_render_pass(
            config,
            save_images=True,
            summary_name=capture_summary_name,
        )
        return run_render_video(
            image_config,
            summary_metadata={
                "execution_mode": "images",
                "pass_role": "images",
                "timing_valid": False,
                "reported_performance": False,
            },
        )

    if bool(config.get("async_preload", False)):
        raise ValueError(
            "--mode two-pass does not support async_preload=true because the "
            "shared streamer may retain pending state between passes."
        )

    print("Two-pass render: pass 1/2 benchmark (save_images=false).")
    runtime = create_render_runtime(config)
    benchmark_config = config_for_render_pass(
        config,
        save_images=False,
        summary_name=summary_name,
    )
    benchmark_result = run_render_video(
        benchmark_config,
        runtime=runtime,
        summary_metadata={
            "execution_mode": "two-pass",
            "pass_role": "benchmark",
            "timing_valid": True,
            "reported_performance": True,
            "two_pass_completed": False,
            "image_pass_completed": False,
            "two_pass_order": ["benchmark", "images"],
        },
    )

    print("Two-pass render: pass 2/2 images (save_images=true; timing discarded).")
    image_config = config_for_render_pass(
        config,
        save_images=True,
        summary_name=capture_summary_name,
    )
    try:
        image_result = run_render_video(
            image_config,
            runtime=runtime,
            summary_metadata={
                "execution_mode": "two-pass",
                "pass_role": "images",
                "timing_valid": False,
                "reported_performance": False,
                "benchmark_summary_name": summary_name,
            },
        )
    except Exception as exc:
        for summary in summary_list(benchmark_result):
            summary["two_pass_completed"] = False
            summary["image_pass_completed"] = False
            summary["image_pass_error"] = f"{type(exc).__name__}: {exc}"
            write_render_summary(summary, summary_name)
        raise
    return finalize_two_pass_result(benchmark_result, image_result, config)


def main():
    parser = argparse.ArgumentParser(description="Render a camera route with metrics and MP4 output.")
    parser.add_argument("--config", "-c", required=True, help="Render-video YAML.")
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    parser.add_argument(
        "--mode",
        choices=RENDER_MODES,
        help=(
            "Override render_video.mode: benchmark records timings without "
            "images; images saves PNGs without reporting timings; two-pass runs "
            "benchmark then images with one LoD initialization."
        ),
    )
    parser.add_argument(
        "--run-dir-name",
        help="Optional output run directory override without editing the YAML.",
    )
    args = parser.parse_args()
    config = load_config(args.config, paths_path=args.paths)
    render_config = config["render_video"] if "render_video" in config else config
    if args.run_dir_name:
        render_config = copy.deepcopy(render_config)
        render_config["run_dir_name"] = args.run_dir_name
    run_render_video_mode(render_config, mode=args.mode)


if __name__ == "__main__":
    main()
