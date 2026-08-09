import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from core.config import load_config, read_yaml
from scripts.analyze_lod_delta import load_lod_info


def resolve_paths_config(config_path, paths_path=None):
    if paths_path is not None:
        return paths_path
    raw_config = read_yaml(config_path)
    selected = raw_config.get("paths_config")
    if not selected:
        return None
    candidate = PIPELINE_ROOT / selected
    if candidate.name == "paths.yaml":
        local_candidate = candidate.with_name("paths_local.yaml")
        if local_candidate.exists():
            candidate = local_candidate
    return str(candidate) if candidate.exists() else None


def read_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def parse_quantile(value):
    quantile = float(value)
    if quantile > 1.0:
        quantile /= 100.0
    return max(0.0, min(1.0, quantile))


def load_render_config(config_path, paths_path=None):
    paths_path = resolve_paths_config(config_path, paths_path)
    config = load_config(config_path, paths_path=paths_path)
    return config.get("render_video", config)


def analyze_content_weights(
    config,
    reference_lod_level,
    reference_count_quantile,
    alpha,
    min_weight,
    max_weight,
):
    lod_root = Path(config["lod_root"])
    lod_info_name = config.get("lod_info_name", "lod_info.pt")
    lod_dict = load_lod_info(lod_root, lod_info_name)
    length_list = lod_dict["length_list"]
    if reference_lod_level not in length_list or len(length_list[reference_lod_level]) == 0:
        raise ValueError(
            f"reference_lod_level={reference_lod_level!r} is unavailable. "
            f"Available levels: {[k for k, v in length_list.items() if len(v) > 0]}"
        )
    if max_weight < min_weight:
        raise ValueError(
            f"max_weight must be >= min_weight, got {max_weight} < {min_weight}."
        )

    counts = np.asarray(length_list[reference_lod_level], dtype=np.float64)
    positive_counts = counts[counts > 0]
    if positive_counts.size == 0:
        raise ValueError(f"{reference_lod_level} has no positive block counts.")
    reference_count = float(np.quantile(positive_counts, reference_count_quantile))
    reference_count = max(reference_count, 1.0)
    safe_counts = np.maximum(counts, 1.0)
    ratio = safe_counts / reference_count
    raw_weight = ratio ** float(alpha)
    clamped_weight = np.clip(raw_weight, float(min_weight), float(max_weight))
    centers = np.asarray(read_json(lod_root / "centers.json"), dtype=np.float64)

    rows = []
    for block_id in range(len(counts)):
        rows.append(
            {
                "block_id": int(block_id),
                "reference_lod_level": reference_lod_level,
                "reference_count": float(reference_count),
                "lod_count": int(counts[block_id]),
                "count_over_reference": float(ratio[block_id]),
                "alpha": float(alpha),
                "raw_weight": float(raw_weight[block_id]),
                "min_weight": float(min_weight),
                "max_weight": float(max_weight),
                "clamped_weight": float(clamped_weight[block_id]),
                "center_x": float(centers[block_id, 0]),
                "center_y": float(centers[block_id, 1]),
                "center_z": float(centers[block_id, 2]),
            }
        )

    return {
        "lod_root": str(lod_root),
        "lod_info_name": lod_info_name,
        "reference_lod_level": reference_lod_level,
        "reference_count_quantile": float(reference_count_quantile),
        "reference_count": float(reference_count),
        "alpha": float(alpha),
        "min_weight": float(min_weight),
        "max_weight": float(max_weight),
        "block_count": len(rows),
        "count_summary": percentile_summary(counts),
        "ratio_summary": percentile_summary(ratio),
        "raw_weight_summary": percentile_summary(raw_weight),
        "clamped_weight_summary": percentile_summary(clamped_weight),
        "rows": rows,
    }


def percentile_summary(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        f"p{p:g}": float(np.percentile(values, p))
        for p in [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    }


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summary, top_k):
    print(f"LoD root: {summary['lod_root']}")
    print(
        "content weight: "
        f"reference={summary['reference_lod_level']} "
        f"q={summary['reference_count_quantile']} "
        f"reference_count={summary['reference_count']:.0f} "
        f"alpha={summary['alpha']} "
        f"min={summary['min_weight']} max={summary['max_weight']}"
    )
    ratio = summary["ratio_summary"]
    weights = summary["clamped_weight_summary"]
    print(
        "ratio p0/p5/p10/p50/p90/p95/max = "
        f"{ratio['p0']:.6g}/"
        f"{ratio['p5']:.6g}/"
        f"{ratio['p10']:.6g}/"
        f"{ratio['p50']:.6g}/"
        f"{ratio['p90']:.6g}/"
        f"{ratio['p95']:.6g}/"
        f"{ratio['p100']:.6g}"
    )
    print(
        "clamped_weight p0/p5/p10/p50/p90/p95/max = "
        f"{weights['p0']:.6g}/"
        f"{weights['p5']:.6g}/"
        f"{weights['p10']:.6g}/"
        f"{weights['p50']:.6g}/"
        f"{weights['p90']:.6g}/"
        f"{weights['p95']:.6g}/"
        f"{weights['p100']:.6g}"
    )
    print()
    print(f"Lowest {top_k} blocks by lod count:")
    for row in sorted(summary["rows"], key=lambda item: item["lod_count"])[:top_k]:
        print(
            f"  id={row['block_id']:>3} "
            f"count={row['lod_count']:>8} "
            f"ratio={row['count_over_reference']:.6g} "
            f"raw={row['raw_weight']:.6g} "
            f"weight={row['clamped_weight']:.6g} "
            f"center=({row['center_x']:.2f},{row['center_y']:.2f},{row['center_z']:.2f})"
        )
    print()
    print(f"Highest {top_k} blocks by lod count:")
    for row in sorted(summary["rows"], key=lambda item: item["lod_count"], reverse=True)[:top_k]:
        print(
            f"  id={row['block_id']:>3} "
            f"count={row['lod_count']:>8} "
            f"ratio={row['count_over_reference']:.6g} "
            f"raw={row['raw_weight']:.6g} "
            f"weight={row['clamped_weight']:.6g} "
            f"center=({row['center_x']:.2f},{row['center_y']:.2f},{row['center_z']:.2f})"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="List per-block content-weight intermediate values."
    )
    parser.add_argument("--config", "-c", required=True, help="Render-video YAML.")
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    parser.add_argument("--reference-lod-level", default=None)
    parser.add_argument("--reference-count-quantile", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--min-weight", type=float, default=None)
    parser.add_argument("--max-weight", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output-csv", help="Optional CSV path.")
    parser.add_argument("--output-json", help="Optional JSON path.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_render_config(args.config, args.paths)
    defaults = config.get("content_weighted_sse") or {}
    reference_lod_level = args.reference_lod_level or defaults.get(
        "reference_lod_level",
        "lod0",
    )
    reference_count_quantile = parse_quantile(
        args.reference_count_quantile
        if args.reference_count_quantile is not None
        else defaults.get("reference_count_quantile", 0.5)
    )
    alpha = args.alpha if args.alpha is not None else float(defaults.get("alpha", 0.5))
    min_weight = (
        args.min_weight
        if args.min_weight is not None
        else float(defaults.get("min_weight", 0.1))
    )
    max_weight = (
        args.max_weight
        if args.max_weight is not None
        else float(defaults.get("max_weight", 1.0))
    )

    summary = analyze_content_weights(
        config,
        reference_lod_level=reference_lod_level,
        reference_count_quantile=reference_count_quantile,
        alpha=alpha,
        min_weight=min_weight,
        max_weight=max_weight,
    )
    print_summary(summary, args.top_k)

    if args.output_csv:
        write_csv(args.output_csv, summary["rows"])
        print(f"\nSaved CSV to {args.output_csv}")
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"Saved JSON to {output_path}")


if __name__ == "__main__":
    main()
