"""Evaluate IV-D image quality against a conservative dynamic-LoD reference.

The evaluator is tailored to the controlled multi-scale route.  It keeps only
frames marked ``quality_evaluation=true`` in the route JSON, removes a short
initial warm-up, and compares every threshold with the same reference frames.

Reported metrics
----------------
* PSNR from one pooled pixel-wise MSE (exact-match frames remain in the pool).
* Mean full-resolution SSIM over frames.
* Mean LPIPS-VGG v0.1 over frames, with RGB inputs mapped from [0, 1] to [-1, 1].

The script checkpoints each threshold and can safely resume an interrupted run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
LIGHT_GAUSSIAN_ROOT = REPO_ROOT / "LightGaussian"
if str(LIGHT_GAUSSIAN_ROOT) not in sys.path:
    sys.path.insert(0, str(LIGHT_GAUSSIAN_ROOT))

from lpipsPyTorch.modules.lpips import LPIPS  # noqa: E402
from utils.loss_utils import ssim  # noqa: E402


DEFAULT_TAUS = tuple(f"{value / 10:.1f}" for value in range(4, 21, 2))
DEFAULT_IMAGE_STEM = "ivd_controlled_multiscale_topdown_plateaus"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute full-resolution IV-D PSNR, SSIM, and LPIPS."
    )
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--route-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--taus", nargs="+", default=DEFAULT_TAUS)
    parser.add_argument("--reference-tau", default="0.4")
    parser.add_argument("--image-stem", default=DEFAULT_IMAGE_STEM)
    parser.add_argument("--warmup-frames", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional smoke-test limit; use a separate output directory.",
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def load_evaluation_frames(
    route_json: Path, warmup_frames: int, max_frames: int | None
) -> tuple[list[int], dict[int, int]]:
    with route_json.open("r", encoding="utf-8") as stream:
        route = json.load(stream)
    frames = route.get("frames")
    if not isinstance(frames, list):
        raise ValueError(f"Route JSON has no frame list: {route_json}")

    indices: list[int] = []
    heights: dict[int, int] = {}
    for index, frame in enumerate(frames):
        if index < warmup_frames or not bool(frame.get("quality_evaluation", False)):
            continue
        height = frame.get("target_height")
        if height is None:
            raise ValueError(f"Evaluation frame {index} has no target_height")
        indices.append(index)
        heights[index] = int(round(float(height)))

    if max_frames is not None:
        if max_frames <= 0:
            raise ValueError("--max-frames must be positive")
        indices = indices[:max_frames]
        heights = {index: heights[index] for index in indices}
    if not indices:
        raise ValueError("No evaluation frames remain after route filtering")
    return indices, heights


def frame_signature(indices: list[int], heights: dict[int, int]) -> str:
    payload = "\n".join(f"{index}:{heights[index]}" for index in indices)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def image_path(root: Path, tau: str, stem: str, index: int) -> Path:
    filename = f"{stem}_{index:06d}_{index:06d}.png"
    return root / f"route1-SH3Tau{tau}" / "images" / filename


def read_rgb_tensor(path: Path, device: torch.device) -> torch.Tensor:
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
    return tensor.to(device=device, non_blocking=True)


def empty_accumulator() -> dict[str, Any]:
    return {
        "frame_count": 0,
        "squared_error_sum": 0.0,
        "pixel_value_count": 0,
        "ssim_sum": 0.0,
        "lpips_sum": 0.0,
        "per_height": {},
    }


def add_batch(
    accumulator: dict[str, Any],
    frame_heights: list[int],
    squared_errors: list[float],
    pixel_counts: list[int],
    ssims: list[float],
    lpipss: list[float],
) -> None:
    for height, squared_error, pixel_count, ssim_value, lpips_value in zip(
        frame_heights, squared_errors, pixel_counts, ssims, lpipss
    ):
        accumulator["frame_count"] += 1
        accumulator["squared_error_sum"] += squared_error
        accumulator["pixel_value_count"] += pixel_count
        accumulator["ssim_sum"] += ssim_value
        accumulator["lpips_sum"] += lpips_value
        key = str(height)
        group = accumulator["per_height"].setdefault(key, empty_accumulator())
        group["frame_count"] += 1
        group["squared_error_sum"] += squared_error
        group["pixel_value_count"] += pixel_count
        group["ssim_sum"] += ssim_value
        group["lpips_sum"] += lpips_value


def lpips_per_image(model: LPIPS, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return one LPIPS value per image.

    The vendored LPIPS wrapper is written for batch size one and concatenates
    the layer and batch dimensions.  Keeping the dimensions separate here makes
    batched evaluation equivalent to repeated single-image calls.
    """
    features_x = model.net(x)
    features_y = model.net(y)
    layer_values = [
        linear((feature_x - feature_y).square()).mean((2, 3))
        for feature_x, feature_y, linear in zip(
            features_x, features_y, model.lin
        )
    ]
    return torch.stack(layer_values, dim=0).sum(dim=0).reshape(-1)


def lpips_from_features(
    model: LPIPS,
    candidate_features: list[torch.Tensor],
    reference_features: list[torch.Tensor],
) -> torch.Tensor:
    layer_values = [
        linear((candidate - reference).square()).mean((2, 3))
        for candidate, reference, linear in zip(
            candidate_features, reference_features, model.lin
        )
    ]
    return torch.stack(layer_values, dim=0).sum(dim=0).reshape(-1)


def summarize(accumulator: dict[str, Any]) -> dict[str, Any]:
    count = int(accumulator["frame_count"])
    value_count = int(accumulator["pixel_value_count"])
    if count == 0 or value_count == 0:
        raise ValueError("Cannot summarize an empty accumulator")
    pooled_mse = float(accumulator["squared_error_sum"]) / value_count
    exact_match = pooled_mse == 0
    pooled_psnr = None if exact_match else -10.0 * math.log10(pooled_mse)
    result = {
        "frames": count,
        "pooled_mse": pooled_mse,
        "pooled_psnr_db": pooled_psnr,
        "exact_reference_match": exact_match,
        "mean_ssim": float(accumulator["ssim_sum"]) / count,
        "mean_lpips_vgg": float(accumulator["lpips_sum"]) / count,
    }
    if accumulator.get("per_height"):
        result["per_height"] = {
            height: summarize(group)
            for height, group in sorted(
                accumulator["per_height"].items(), key=lambda item: -int(item[0])
            )
        }
    return result


def checkpoint_payload(
    tau: str,
    reference_tau: str,
    signature: str,
    next_offset: int,
    accumulator: dict[str, Any],
) -> dict[str, Any]:
    return {
        "tau": tau,
        "reference_tau": reference_tau,
        "frame_signature": signature,
        "next_offset": next_offset,
        "accumulator": accumulator,
    }


def evaluate_tau(
    *,
    tau: str,
    reference_tau: str,
    indices: list[int],
    heights: dict[int, int],
    signature: str,
    input_root: Path,
    image_stem: str,
    output_dir: Path,
    device: torch.device,
    batch_size: int,
    checkpoint_every: int,
    lpips_model: LPIPS,
) -> dict[str, Any]:
    checkpoint_path = output_dir / "checkpoints" / f"tau_{tau}.json"
    accumulator = empty_accumulator()
    start_offset = 0
    if checkpoint_path.is_file():
        with checkpoint_path.open("r", encoding="utf-8") as stream:
            checkpoint = json.load(stream)
        expected = (tau, reference_tau, signature)
        received = (
            checkpoint.get("tau"),
            checkpoint.get("reference_tau"),
            checkpoint.get("frame_signature"),
        )
        if received != expected:
            raise ValueError(
                f"Checkpoint provenance mismatch for tau={tau}: {received} != {expected}"
            )
        start_offset = int(checkpoint["next_offset"])
        accumulator = checkpoint["accumulator"]
        if int(accumulator.get("frame_count", -1)) != start_offset:
            raise ValueError(
                f"Checkpoint frame count does not match next offset for tau={tau}"
            )
        print(f"tau={tau}: resuming at {start_offset}/{len(indices)}", flush=True)

    started = time.perf_counter()
    batches_since_checkpoint = 0
    with torch.inference_mode():
        for offset in range(start_offset, len(indices), batch_size):
            batch_indices = indices[offset : offset + batch_size]
            references = torch.stack(
                [
                    read_rgb_tensor(
                        image_path(input_root, reference_tau, image_stem, index), device
                    )
                    for index in batch_indices
                ]
            )
            candidates = torch.stack(
                [
                    read_rgb_tensor(
                        image_path(input_root, tau, image_stem, index), device
                    )
                    for index in batch_indices
                ]
            )
            if references.shape != candidates.shape:
                raise ValueError(
                    f"Image-shape mismatch at frames {batch_indices}: "
                    f"{tuple(references.shape)} != {tuple(candidates.shape)}"
                )

            differences = candidates - references
            squared_errors = (
                differences.square().flatten(1).sum(1).detach().cpu().double().tolist()
            )
            pixel_counts = [int(references[0].numel())] * len(batch_indices)
            ssim_values = (
                ssim(candidates, references, size_average=False)
                .detach()
                .cpu()
                .double()
                .tolist()
            )
            lpips_values = (
                lpips_per_image(
                    lpips_model,
                    candidates.mul(2).sub(1),
                    references.mul(2).sub(1),
                )
                .reshape(-1)
                .detach()
                .cpu()
                .double()
                .tolist()
            )
            add_batch(
                accumulator,
                [heights[index] for index in batch_indices],
                squared_errors,
                pixel_counts,
                ssim_values,
                lpips_values,
            )

            next_offset = offset + len(batch_indices)
            batches_since_checkpoint += 1
            if (
                batches_since_checkpoint >= checkpoint_every
                or next_offset == len(indices)
            ):
                atomic_json(
                    checkpoint_path,
                    checkpoint_payload(
                        tau,
                        reference_tau,
                        signature,
                        next_offset,
                        accumulator,
                    ),
                )
                batches_since_checkpoint = 0
            if next_offset % 50 < batch_size or next_offset == len(indices):
                elapsed = time.perf_counter() - started
                rate = (next_offset - start_offset) / elapsed if elapsed > 0 else 0.0
                print(
                    f"tau={tau}: {next_offset}/{len(indices)} frames "
                    f"({rate:.2f} frame/s)",
                    flush=True,
                )

    summary = summarize(accumulator)
    summary.update(
        {
            "tau": tau,
            "reference_tau": reference_tau,
            "frame_signature": signature,
        }
    )
    atomic_json(output_dir / "per_tau" / f"tau_{tau}.json", summary)
    return summary


def evaluate_joint(
    *,
    taus: list[str],
    reference_tau: str,
    indices: list[int],
    heights: dict[int, int],
    signature: str,
    input_root: Path,
    image_stem: str,
    output_dir: Path,
    device: torch.device,
    batch_size: int,
    checkpoint_every: int,
    lpips_model: LPIPS,
) -> list[dict[str, Any]]:
    """Evaluate all non-reference thresholds while sharing reference features."""
    comparison_taus = [tau for tau in taus if tau != reference_tau]
    checkpoint_path = output_dir / "checkpoints" / "joint.json"
    accumulators = {tau: empty_accumulator() for tau in comparison_taus}
    start_offset = 0
    if checkpoint_path.is_file():
        with checkpoint_path.open("r", encoding="utf-8") as stream:
            checkpoint = json.load(stream)
        expected = (comparison_taus, reference_tau, signature)
        received = (
            checkpoint.get("taus"),
            checkpoint.get("reference_tau"),
            checkpoint.get("frame_signature"),
        )
        if received != expected:
            raise ValueError(
                f"Joint checkpoint provenance mismatch: {received} != {expected}"
            )
        start_offset = int(checkpoint["next_offset"])
        accumulators = checkpoint["accumulators"]
        for tau in comparison_taus:
            if int(accumulators[tau].get("frame_count", -1)) != start_offset:
                raise ValueError(
                    f"Joint checkpoint count does not match offset for tau={tau}"
                )
        print(f"joint: resuming at {start_offset}/{len(indices)}", flush=True)

    started = time.perf_counter()
    batches_since_checkpoint = 0
    with torch.inference_mode():
        for offset in range(start_offset, len(indices), batch_size):
            batch_indices = indices[offset : offset + batch_size]
            references = torch.stack(
                [
                    read_rgb_tensor(
                        image_path(input_root, reference_tau, image_stem, index), device
                    )
                    for index in batch_indices
                ]
            )
            reference_features: list[torch.Tensor] | None = None

            for tau in comparison_taus:
                candidates = torch.stack(
                    [
                        read_rgb_tensor(
                            image_path(input_root, tau, image_stem, index), device
                        )
                        for index in batch_indices
                    ]
                )
                if references.shape != candidates.shape:
                    raise ValueError(
                        f"Image-shape mismatch at tau={tau}, frames={batch_indices}"
                    )
                differences = candidates - references
                exact_mask = candidates.eq(references).flatten(1).all(1)
                squared_errors = (
                    differences.square()
                    .flatten(1)
                    .sum(1)
                    .detach()
                    .cpu()
                    .double()
                    .tolist()
                )
                pixel_counts = [int(references[0].numel())] * len(batch_indices)
                ssim_tensor = torch.ones(len(batch_indices), device=device)
                lpips_tensor = torch.zeros(len(batch_indices), device=device)
                nonexact_mask = ~exact_mask
                if bool(nonexact_mask.any()):
                    ssim_tensor[nonexact_mask] = ssim(
                        candidates[nonexact_mask],
                        references[nonexact_mask],
                        size_average=False,
                    )
                    if reference_features is None:
                        reference_features = lpips_model.net(references.mul(2).sub(1))
                    candidate_features = lpips_model.net(
                        candidates[nonexact_mask].mul(2).sub(1)
                    )
                    selected_reference_features = [
                        feature[nonexact_mask] for feature in reference_features
                    ]
                    lpips_tensor[nonexact_mask] = lpips_from_features(
                        lpips_model,
                        candidate_features,
                        selected_reference_features,
                    )
                    del candidate_features, selected_reference_features
                ssim_values = ssim_tensor.detach().cpu().double().tolist()
                lpips_values = lpips_tensor.detach().cpu().double().tolist()
                add_batch(
                    accumulators[tau],
                    [heights[index] for index in batch_indices],
                    squared_errors,
                    pixel_counts,
                    ssim_values,
                    lpips_values,
                )
                del candidates, differences, exact_mask, nonexact_mask

            next_offset = offset + len(batch_indices)
            batches_since_checkpoint += 1
            if (
                batches_since_checkpoint >= checkpoint_every
                or next_offset == len(indices)
            ):
                atomic_json(
                    checkpoint_path,
                    {
                        "taus": comparison_taus,
                        "reference_tau": reference_tau,
                        "frame_signature": signature,
                        "next_offset": next_offset,
                        "accumulators": accumulators,
                    },
                )
                batches_since_checkpoint = 0
            if next_offset % 50 < batch_size or next_offset == len(indices):
                elapsed = time.perf_counter() - started
                comparisons = (next_offset - start_offset) * len(comparison_taus)
                rate = comparisons / elapsed if elapsed > 0 else 0.0
                print(
                    f"joint: {next_offset}/{len(indices)} route frames, "
                    f"{comparisons} comparisons ({rate:.2f} comparison/s)",
                    flush=True,
                )
            del references, reference_features

    summaries: list[dict[str, Any]] = []
    for tau in comparison_taus:
        summary = summarize(accumulators[tau])
        summary.update(
            {
                "tau": tau,
                "reference_tau": reference_tau,
                "frame_signature": signature,
            }
        )
        atomic_json(output_dir / "per_tau" / f"tau_{tau}.json", summary)
        summaries.append(summary)
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "tau",
                "reference_tau",
                "frames",
                "pooled_mse",
                "pooled_psnr_db",
                "mean_ssim",
                "mean_lpips_vgg",
            ),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.checkpoint_every <= 0:
        raise ValueError("Batch size and checkpoint interval must be positive")
    if args.reference_tau not in args.taus:
        raise ValueError("--reference-tau must be included in --taus")

    input_root = args.input_root.resolve()
    route_json = args.route_json.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    indices, heights = load_evaluation_frames(
        route_json, args.warmup_frames, args.max_frames
    )
    signature = frame_signature(indices, heights)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.backends.cudnn.benchmark = True
    lpips_model = LPIPS("vgg", "0.1").eval().to(device)

    print(
        f"Evaluating {len(indices)} frames at heights "
        f"{sorted(set(heights.values()), reverse=True)} on {device}",
        flush=True,
    )
    summaries: list[dict[str, Any]] = []
    reference_summary = {
        "tau": args.reference_tau,
        "reference_tau": args.reference_tau,
        "frames": len(indices),
        "pooled_mse": 0.0,
        "pooled_psnr_db": None,
        "mean_ssim": 1.0,
        "mean_lpips_vgg": 0.0,
        "frame_signature": signature,
        "role": "conservative dynamic-LoD reference",
    }
    summaries.append(reference_summary)

    summaries.extend(
        evaluate_joint(
            taus=list(args.taus),
            reference_tau=args.reference_tau,
            indices=indices,
            heights=heights,
            signature=signature,
            input_root=input_root,
            image_stem=args.image_stem,
            output_dir=output_dir,
            device=device,
            batch_size=args.batch_size,
            checkpoint_every=args.checkpoint_every,
            lpips_model=lpips_model,
        )
    )

    provenance = {
        "metric_definitions": {
            "PSNR": "10*log10(1/pooled_MSE) for RGB values in [0,1]",
            "SSIM": "mean frame-wise full-resolution SSIM, 11-pixel Gaussian window",
            "LPIPS": "mean frame-wise LPIPS-VGG v0.1; inputs mapped to [-1,1]",
        },
        "input_root": str(input_root),
        "route_json": str(route_json),
        "route_json_sha256": file_sha256(route_json),
        "image_stem": args.image_stem,
        "reference_tau": args.reference_tau,
        "taus": list(args.taus),
        "warmup_frames": args.warmup_frames,
        "evaluation_frame_count": len(indices),
        "frame_signature": signature,
        "heights": sorted(set(heights.values()), reverse=True),
        "resolution": "960x540 (verified during tensor stacking)",
        "device": str(device),
        "torch_version": torch.__version__,
    }
    final = {"provenance": provenance, "results": summaries}
    atomic_json(output_dir / "ivd_quality_metrics.json", final)
    write_csv(output_dir / "ivd_quality_metrics.csv", summaries)
    print(output_dir / "ivd_quality_metrics.json", flush=True)
    print(output_dir / "ivd_quality_metrics.csv", flush=True)


if __name__ == "__main__":
    main()
