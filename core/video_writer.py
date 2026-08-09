from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def natural_frame_key(frame):
    return (frame.get("route_name", ""), int(frame.get("route_frame_index", frame.get("frame_index", 0))))


def frame_overlay_lines(frame, fps_field="interactive_fps_avg"):
    fps_value = frame.get(fps_field) or frame.get("interactive_fps")
    fps_text = "n/a" if fps_value is None else f"{fps_value:.2f}"
    gs_num = frame.get("gaussian_count")
    gs_text = "n/a" if gs_num is None else f"{gs_num / 1_000_000:.2f}M"
    lod = frame.get("lod_levels") or []
    lod_text = ",".join(str(item) for item in sorted(set(lod))) if lod else "n/a"
    return [
        f"FPS: {fps_text}",
        f"Frame: {frame.get('frame_index', 'n/a')}",
        f"GS: {gs_text}",
        f"LoD: {lod_text}",
    ]


def overlay_font(image):
    width, height = image.size
    size = max(24, int(min(width, height) * 0.028))
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_overlay(image, lines):
    draw = ImageDraw.Draw(image)
    font = overlay_font(image)
    width, height = image.size
    x = max(28, int(width * 0.018))
    y = max(24, int(height * 0.026))
    bbox = draw.textbbox((0, 0), "Ag", font=font)
    line_height = int((bbox[3] - bbox[1]) * 1.55)
    padding = max(14, int(line_height * 0.55))
    widths = [draw.textbbox((0, 0), line, font=font)[2] for line in lines]
    box_width = max(widths) + padding * 2
    box_height = len(lines) * line_height + padding * 2
    draw.rectangle((x - padding, y - padding, x - padding + box_width, y - padding + box_height), fill=(0, 0, 0))
    for index, line in enumerate(lines):
        draw.text(
            (x, y + index * line_height),
            line,
            fill=(255, 255, 255),
            font=font,
            stroke_width=1,
            stroke_fill=(0, 0, 0),
        )
    return image


def validate_video_frame_images(frames):
    """Return ordered rendered frames after validating their existing PNGs.

    `save_images=false` runs intentionally keep `output_path` in their frame
    logs. This lets a benchmark pass pair its FPS/GS/LoD values with PNGs from
    a separate image pass.
    """
    rendered = [
        frame
        for frame in frames
        if frame.get("status") == "rendered" and frame.get("output_path")
    ]
    rendered = sorted(rendered, key=natural_frame_key)
    if not rendered:
        raise ValueError("No rendered frames available for video output.")

    paths = [Path(frame["output_path"]) for frame in rendered]
    duplicates = len(paths) - len(set(paths))
    if duplicates:
        raise ValueError(
            f"Video frame list contains {duplicates} duplicate output_path value(s)."
        )

    missing = [path for path in paths if not path.is_file()]
    if missing:
        examples = ", ".join(str(path) for path in missing[:3])
        suffix = "" if len(missing) <= 3 else f", ... ({len(missing)} total)"
        raise FileNotFoundError(
            "Video export could not find the PNGs referenced by this metrics "
            f"run: {examples}{suffix}. Run the same route and frame filters with "
            "`--mode two-pass`, which benchmarks first and then saves matching "
            "images in the same output directory."
        )

    expected_size = None
    unreadable = []
    mismatched = []
    for path in paths:
        try:
            with Image.open(path) as image:
                size = tuple(image.size)
                image.verify()
        except Exception as exc:
            unreadable.append((path, exc))
            continue
        if expected_size is None:
            expected_size = size
        elif size != expected_size:
            mismatched.append((path, size))

    if unreadable:
        path, exc = unreadable[0]
        raise ValueError(
            f"Video export found {len(unreadable)} unreadable image(s); first: "
            f"{path} ({type(exc).__name__}: {exc})."
        )
    if mismatched:
        path, size = mismatched[0]
        raise ValueError(
            f"Video export requires one consistent image size {expected_size}, "
            f"but found {size} at {path} ({len(mismatched)} mismatch(es))."
        )
    return rendered, expected_size


def write_video(frames, video_path, video_fps=40, overlay=True, fps_field="interactive_fps_avg"):
    rendered, image_size = validate_video_frame_images(frames)
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Video export requires opencv-python. Install it or disable video output.") from exc

    width, height = image_size
    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(video_fps),
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"OpenCV could not open the video writer for {video_path}.")
    try:
        for frame_info in rendered:
            with Image.open(frame_info["output_path"]) as source_image:
                image = source_image.convert("RGB")
            if overlay:
                image = draw_overlay(image, frame_overlay_lines(frame_info, fps_field=fps_field))
            writer.write(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    return str(video_path)
