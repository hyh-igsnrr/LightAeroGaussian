from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _add_repo_paths() -> Path:
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "pipeline_matrixcity"))
    return repo


REPO = _add_repo_paths()

from pipeline_matrixcity.core.config import load_config  # noqa: E402
from pipeline_matrixcity.realtime.camera import CameraState, camera_intrinsics, frame_c2w  # noqa: E402
from pipeline_matrixcity.realtime.lod_scene import LodScene  # noqa: E402
from pipeline_matrixcity.realtime.lod_selector import LodSelector  # noqa: E402


COLORS = {
    0: (255, 45, 45, 230),
    1: (255, 146, 35, 225),
    2: (255, 220, 60, 220),
    3: (60, 220, 95, 220),
    4: (45, 190, 255, 220),
    5: (155, 105, 255, 220),
}

BOX_EDGE_IDS = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


def _font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _project_vertices(verts: np.ndarray, w2c: np.ndarray, k: np.ndarray, sign: float) -> tuple[np.ndarray, np.ndarray]:
    pts = np.concatenate([verts, np.ones((verts.shape[0], 1), dtype=np.float64)], axis=1)
    cam = (w2c @ pts.T).T[:, :3]
    z = sign * cam[:, 2]
    valid = z > 1e-4
    uv = np.full((verts.shape[0], 2), np.nan, dtype=np.float64)
    if valid.any():
        uv[valid, 0] = k[0, 0] * cam[valid, 0] / z[valid] + k[0, 2]
        uv[valid, 1] = k[1, 1] * cam[valid, 1] / z[valid] + k[1, 2]
    return uv, valid


def _overlap_score(uv: np.ndarray, valid: np.ndarray, w: int, h: int) -> float:
    if not valid.any():
        return -1e9
    pts = uv[valid]
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        return -1e9
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(w - 1, x1), min(h - 1, y1)
    area = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    in_img = ((pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)).sum()
    return float(area + in_img * 100000)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(REPO / "pipeline_matrixcity/configs/render_video_json.yaml"))
    parser.add_argument("--image", required=True)
    parser.add_argument("--frame", type=int, default=379)
    parser.add_argument(
        "--draw-mode",
        choices=("bbox3d", "footprint"),
        default="bbox3d",
        help="bbox3d projects true 3D block boxes; footprint projects XY ranges at --footprint-z.",
    )
    parser.add_argument(
        "--footprint-z",
        type=float,
        default=0.0,
        help="World Z used to project 2D block XY footprints.",
    )
    parser.add_argument(
        "--out",
        default=str(REPO / "pipeline_matrixcity/outputs/overlays/route_000379_000379_block_lod_overlay.png"),
    )
    args = parser.parse_args()

    old_cwd = Path.cwd()
    os.chdir(REPO / "pipeline_matrixcity")
    try:
        config_all = load_config(Path(args.config))
    finally:
        os.chdir(old_cwd)
    cfg = config_all.get("render_video", config_all)
    route_path = Path(cfg["camera"]["path"])
    with route_path.open("r", encoding="utf-8") as f:
        route = json.load(f)
    frame = dict(route["frames"][args.frame])
    for key in ("w", "h", "fl_x", "fl_y", "cx", "cy", "camera_angle_x", "camera_angle_y"):
        if key in route:
            frame.setdefault(key, route[key])
        elif key in cfg["camera"]:
            frame.setdefault(key, cfg["camera"][key])
    frame.setdefault("w", 1920)
    frame.setdefault("h", 1080)

    w = int(frame["w"])
    h = int(frame["h"])
    w, h, k = camera_intrinsics(frame)
    c2w = frame_c2w(frame)
    w2c = np.linalg.inv(c2w)
    cam_pos = np.asarray(frame["transform_matrix"], dtype=np.float64)[:3, 3]

    scene = LodScene.load(
        Path(cfg["lod_root"]),
        copy_memmap=False,
        runtime_cache=False,
        build_runtime_cache=False,
    )
    selector = LodSelector(
        scene,
        fixed_lod_level=cfg.get("fixed_lod_level", ""),
        frustum_far_margin=cfg.get("frustum_far_margin", 1.5),
        lod_mode=cfg.get("lod_mode", "analytical_sse"),
        geometric_error_scale=cfg.get("geometric_error_scale", 1.0),
        sse_tau_pixels=cfg.get("sse_tau_pixels", 2.0),
        geometric_error_source=cfg.get("geometric_error_source", "block_xy_spacing"),
        lod_fov_override=cfg.get("lod_fov_override"),
        force_block_ids=cfg.get("force_block_ids"),
        sort_visible_by_distance=cfg.get("sort_visible_by_distance", True),
        selection_fov_margin=cfg.get("selection_fov_margin", 1.0),
        content_weighted_sse=cfg.get("content_weighted_sse"),
        sat_use_gpu=False,
    )
    camera_state = CameraState(c2w, w, h, frame)
    selection = selector.select(camera_state, (w, h))
    selected = dict(zip(selection.block_ids, selection.lod_levels))
    footprint_z = float(args.footprint_z)

    scores = []
    for sign in (1.0, -1.0):
        score = 0.0
        for bid in selected:
            uv, valid = _project_vertices(np.asarray(scene.boxs_vertex[bid]), w2c, k, sign)
            score += _overlap_score(uv, valid, w, h)
        scores.append((score, sign))
    proj_sign = max(scores)[1]

    base = Image.open(args.image).convert("RGBA")
    w, h = base.size
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    small = _font("C:/Windows/Fonts/arial.ttf", 15)
    title_font = _font("C:/Windows/Fonts/arial.ttf", 22)
    block_names = list(getattr(scene, "block_names", []))

    rows = []
    all_rows = []
    for bid, lod in selected.items():
        name = block_names[bid] if bid < len(block_names) else f"block_{bid:03d}"
        match = re.search(r"_r(\d+)_c(\d+)$", name)
        row = int(match.group(1)) if match else -1
        col = int(match.group(2)) if match else -1
        box = np.asarray(scene.boxs_vertex[bid])
        if args.draw_mode == "footprint":
            xy_min = box[:, :2].min(axis=0)
            xy_max = box[:, :2].max(axis=0)
            draw_points = np.asarray(
                [
                    [xy_min[0], xy_min[1], footprint_z],
                    [xy_max[0], xy_min[1], footprint_z],
                    [xy_max[0], xy_max[1], footprint_z],
                    [xy_min[0], xy_max[1], footprint_z],
                ],
                dtype=np.float64,
            )
            edges = ((0, 1), (1, 2), (2, 3), (3, 0))
        else:
            draw_points = box.astype(np.float64, copy=False)
            edges = BOX_EDGE_IDS

        uv, valid = _project_vertices(draw_points, w2c, k, proj_sign)
        pts = uv[valid]
        pts = pts[np.isfinite(pts).all(axis=1)]
        visible_status = "projected"
        if len(pts) == 0:
            all_rows.append(
                {
                    "bid": bid,
                    "lod": int(lod.replace("lod", "")),
                    "row": row,
                    "col": col,
                    "rect": None,
                    "count": int(scene.length_list[lod][bid]),
                    "status": "no_clipped_projection",
                }
            )
            continue
        projected_edges = [
            ((float(uv[i0, 0]), float(uv[i0, 1])), (float(uv[i1, 0]), float(uv[i1, 1])))
            for i0, i1 in edges
            if valid[i0]
            and valid[i1]
            and np.isfinite(uv[i0]).all()
            and np.isfinite(uv[i1]).all()
        ]
        poly = [(float(x), float(y)) for x, y in pts]
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        if x1 < -w * 0.2 or y1 < -h * 0.2 or x0 > w * 1.2 or y0 > h * 1.2:
            visible_status = "offscreen"
        count = int(scene.length_list[lod][bid])
        all_rows.append(
            {
                "bid": bid,
                "lod": int(lod.replace("lod", "")),
                "row": row,
                "col": col,
                "rect": (x0, y0, x1, y1),
                "poly": poly,
                "edges": projected_edges,
                "count": count,
                "status": visible_status,
            }
        )
        if x1 < -w * 0.2 or y1 < -h * 0.2 or x0 > w * 1.2 or y0 > h * 1.2:
            continue
        rows.append(
            {
                "bid": bid,
                "lod": int(lod.replace("lod", "")),
                "row": row,
                "col": col,
                "rect": (x0, y0, x1, y1),
                "poly": poly,
                "edges": projected_edges,
                "center": ((x0 + x1) * 0.5, (y0 + y1) * 0.5),
                "count": count,
            }
        )

    for item in sorted(rows, key=lambda r: r["lod"], reverse=True):
        x0, y0, x1, y1 = item["rect"]
        color = COLORS.get(item["lod"], (255, 255, 255, 220))
        for p0, p1 in item["edges"]:
            draw.line([p0, p1], fill=color, width=4)
        if item["lod"] <= 2 or (0 <= item["center"][0] < w and 0 <= item["center"][1] < h):
            label = f"r{item['row']:02d} c{item['col']:02d}  L{item['lod']}"
            lx = int(min(max(item["center"][0] - 44, 4), w - 120))
            ly = int(min(max(item["center"][1] - 12, 4), h - 24))
            bbox = draw.textbbox((lx, ly), label, font=small)
            draw.rectangle((bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2), fill=(0, 0, 0, 170))
            draw.text((lx, ly), label, font=small, fill=(255, 255, 255, 245))

    panel_w, panel_h = 430, 206
    draw.rectangle((14, 14, 14 + panel_w, 14 + panel_h), fill=(0, 0, 0, 150), outline=(255, 255, 255, 120))
    draw.text((28, 26), f"Frame {args.frame} selected block LoD overlay", font=title_font, fill=(255, 255, 255, 245))
    draw.text((28, 58), f"selected blocks: {len(selected)}    projected: {len(rows)}", font=small, fill=(235, 235, 235, 235))
    draw.text((28, 80), f"projected gaussians: {sum(r['count'] for r in rows) / 1e6:.2f}M    tau: {selector.sse_tau_pixels}", font=small, fill=(235, 235, 235, 235))
    x, y = 28, 108
    for lod in range(0, 6):
        color = COLORS[lod]
        n = sum(1 for r in rows if r["lod"] == lod)
        draw.rectangle((x, y + 3, x + 22, y + 17), fill=color, outline=(255, 255, 255, 150))
        draw.text((x + 30, y), f"L{lod}: {n}", font=small, fill=(255, 255, 255, 240))
        x += 66
    if args.draw_mode == "footprint":
        draw_note = f"Projected 2D XY footprints at z={footprint_z:.1f}; labels show row/col and LoD."
    else:
        draw_note = "Projected true 3D block boxes; labels show row/col and LoD."
    draw.text((28, 174), draw_note, font=small, fill=(220, 220, 220, 230))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(base, overlay).convert("RGB").save(out_path, quality=95)
    sidecar = out_path.with_suffix(".txt")
    with sidecar.open("w", encoding="utf-8") as f:
        f.write(
            f"image: {args.image}\nroute: {route_path}\nframe: {args.frame}\n"
            f"projection_sign: {proj_sign}\ndraw_mode: {args.draw_mode}\nfootprint_z: {footprint_z}\n"
        )
        f.write(f"selected_blocks: {len(selected)} projected_blocks: {len(rows)}\n")
        f.write("projected row col block_id lod gaussians\n")
        for row in sorted(rows, key=lambda r: (r["row"], r["col"])):
            f.write(f"{row['row']:02d} {row['col']:02d} {row['bid']:03d} L{row['lod']} {row['count']}\n")
        f.write("\nall_selected row col block_id lod gaussians status rect\n")
        for row in sorted(all_rows, key=lambda r: (r["row"], r["col"])):
            rect = "" if row["rect"] is None else ",".join(f"{v:.1f}" for v in row["rect"])
            f.write(
                f"{row['row']:02d} {row['col']:02d} {row['bid']:03d} "
                f"L{row['lod']} {row['count']} {row['status']} {rect}\n"
            )

    print(out_path)
    print(sidecar)
    print(f"selected={len(selected)} projected={len(rows)} sign={proj_sign}")


if __name__ == "__main__":
    main()
