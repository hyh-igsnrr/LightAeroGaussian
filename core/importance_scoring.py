import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData

from core.config import load_config


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def count_ply_vertices(path):
    return len(PlyData.read(path)["vertex"].data)


def count_imp_scores(path):
    data = np.load(path)
    return int(data["arr_0"].shape[0])


def list_block_names(config):
    train_blocks_root = Path(config["train_blocks_root"])
    block_glob = config.get("block_glob", "block_*")
    block_names = sorted(
        path.name for path in train_blocks_root.glob(block_glob) if path.is_dir()
    )
    only = config.get("only")
    if only:
        allowed = set(only)
        block_names = [name for name in block_names if name in allowed]
    limit = config.get("limit")
    if limit is not None:
        block_names = block_names[: int(limit)]
    return block_names


def validate_lightgaussian_root(lightgaussian_root):
    required_paths = [
        "prune_finetune.py",
        "utils/loss_utils.py",
        "scene",
        "gaussian_renderer",
        "arguments",
        "prune.py",
    ]
    missing = [
        rel_path
        for rel_path in required_paths
        if not (lightgaussian_root / rel_path).exists()
    ]
    if missing:
        missing_text = ", ".join(missing)
        raise FileNotFoundError(
            f"lightgaussian_root is not a complete LightGaussian project: "
            f"{lightgaussian_root}. Missing: {missing_text}"
        )


def resolve_paths(config):
    lightgaussian_root = Path(config["lightgaussian_root"])
    validate_lightgaussian_root(lightgaussian_root)
    return {
        "train_blocks_root": Path(config["train_blocks_root"]),
        "clipped_root": Path(config["clipped_root"]),
        "lightgaussian_root": lightgaussian_root,
        "prune_script": lightgaussian_root / "prune_finetune.py",
    }


def build_scoring_command(config, block_name, paths=None):
    paths = paths or resolve_paths(config)
    train_blocks_root = paths["train_blocks_root"]
    clipped_root = paths["clipped_root"]
    prune_script = paths["prune_script"]

    source_path = train_blocks_root / block_name
    clipped_block = clipped_root / block_name
    start_pointcloud = clipped_block / config.get("start_ply_name", "split_by_box.ply")
    model_path = clipped_block / config.get("temp_model_dir", "lod_score_tmp")

    if not source_path.exists():
        raise FileNotFoundError(f"missing source block: {source_path}")
    if not start_pointcloud.exists():
        raise FileNotFoundError(f"missing start pointcloud: {start_pointcloud}")

    command = [
        sys.executable,
        str(prune_script),
        "--iterations",
        str(config.get("iterations", 10)),
        "--source_path",
        str(source_path),
        "--m",
        str(model_path),
        "--start_pointcloud",
        str(start_pointcloud),
        "--resolution",
        str(config.get("resolution", 1)),
        "--prune_iterations",
        *[str(value) for value in config.get("prune_iterations", [10])],
        "--prune_type",
        config.get("prune_type", "v_important_score"),
        "--sh_degree",
        str(config.get("sh_degree", 3)),
    ]
    if config.get("eval", True):
        command.append("--eval")
    return command, source_path, clipped_block, start_pointcloud, model_path


def run_block_scoring(config, block_name, paths=None):
    paths = paths or resolve_paths(config)
    (
        command,
        source_path,
        clipped_block,
        start_pointcloud,
        model_path,
    ) = build_scoring_command(config, block_name, paths=paths)
    score_path = clipped_block / config.get("score_name", "imp_score.npz")
    dry_run = bool(config.get("dry_run", False))

    info = {
        "block_name": block_name,
        "source_path": str(source_path),
        "clipped_block": str(clipped_block),
        "start_pointcloud": str(start_pointcloud),
        "model_path": str(model_path),
        "score_path": str(score_path),
        "command": command,
        "dry_run": dry_run,
    }
    if dry_run:
        return info

    subprocess.run(command, cwd=paths["lightgaussian_root"], check=True)
    if not score_path.exists():
        raise FileNotFoundError(
            f"importance scoring finished but score file was not written: {score_path}"
        )

    point_count = count_ply_vertices(start_pointcloud)
    score_count = count_imp_scores(score_path)
    info.update(
        {
            "point_count": point_count,
            "score_count": score_count,
            "score_matches_points": point_count == score_count,
        }
    )
    if config.get("remove_temp_model", True) and model_path.exists():
        shutil.rmtree(model_path)
        info["removed_temp_model"] = True
    else:
        info["removed_temp_model"] = False
    return info


def run_importance_scoring(config):
    paths = resolve_paths(config)
    block_names = list_block_names(config)
    if not block_names:
        raise FileNotFoundError(f"no blocks found in {config['train_blocks_root']}")

    summary = {
        "train_blocks_root": config["train_blocks_root"],
        "clipped_root": config["clipped_root"],
        "lightgaussian_root": config["lightgaussian_root"],
        "block_count": len(block_names),
        "blocks": {},
    }
    for index, block_name in enumerate(block_names, start=1):
        print(f"[{index}/{len(block_names)}] importance scoring {block_name}")
        info = run_block_scoring(config, block_name, paths=paths)
        summary["blocks"][block_name] = info
        if info.get("dry_run"):
            print("  " + " ".join(info["command"]))
        else:
            print(
                f"  score {info['score_count']}/{info['point_count']} "
                f"matches={info['score_matches_points']}"
            )

    summary_path = Path(config["clipped_root"]) / config.get(
        "summary_name", "importance_scoring_summary.json"
    )
    write_json(summary_path, summary)
    print(f"Saved importance scoring summary to {summary_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run LightGaussian importance scoring.")
    parser.add_argument("--config", "-c", required=True, help="Importance scoring YAML.")
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    args = parser.parse_args()

    config = load_config(args.config, paths_path=args.paths)
    run_importance_scoring(
        config["importance_scoring"] if "importance_scoring" in config else config
    )


if __name__ == "__main__":
    main()


