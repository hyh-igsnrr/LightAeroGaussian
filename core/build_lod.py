import argparse
import json
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData

from core.config import load_config
from lod import convert_to_pt
from lod import prepare_gs


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def count_ply_vertices(path):
    return len(PlyData.read(path)["vertex"].data)


def load_importance_scores(path):
    data = np.load(path)
    return torch.from_numpy(data["arr_0"])


def list_block_dirs(root, block_glob="block_*", only=None, limit=None, gs_ply_name="split_by_box.ply"):
    block_dirs = sorted(
        path
        for path in root.glob(block_glob)
        if path.is_dir() and (path / gs_ply_name).exists()
    )
    if only:
        allowed = set(only)
        block_dirs = [path for path in block_dirs if path.name in allowed]
    if limit is not None:
        block_dirs = block_dirs[: int(limit)]
    return block_dirs


def validate_block_inputs(block_dirs, gs_ply_name, score_name):
    infos = {}
    for block_dir in block_dirs:
        ply_path = block_dir / gs_ply_name
        score_path = block_dir / score_name
        if not score_path.exists():
            raise FileNotFoundError(f"missing importance score: {score_path}")
        point_count = count_ply_vertices(ply_path)
        score_count = int(np.load(score_path)["arr_0"].shape[0])
        if point_count != score_count:
            raise ValueError(
                f"score count mismatch for {block_dir.name}: "
                f"points={point_count}, scores={score_count}"
            )
        infos[block_dir.name] = {
            "block_name": block_dir.name,
            "ply_path": str(ply_path),
            "score_path": str(score_path),
            "point_count": point_count,
            "score_count": score_count,
        }
    return infos


def build_lod_info_from_scores(block_dirs, config, output_root, index_txt_dict):
    lod_percents = config["lod_percent"]
    score_name = config.get("score_name", "imp_score.npz")

    lod_dict = {
        "lod0": [],
        "length_list": {"lod0": []},
        "lod_level_count": 1 + len(index_txt_dict),
    }
    for lod_name in index_txt_dict:
        lod_dict[lod_name] = []
        lod_dict["length_list"][lod_name] = []

    block_results = {}
    global_offset = 0

    for block_dir in block_dirs:
        import_score = load_importance_scores(block_dir / score_name)
        sorted_score, _ = torch.sort(import_score, dim=0)
        total_count = int(import_score.shape[0])
        lod_dict["length_list"]["lod0"].append(total_count)
        block_info = {}
        for lod_name, keep_percent in zip(index_txt_dict.keys(), lod_percents):
            delete_percent = 1 - float(keep_percent)
            folder_name = index_txt_dict[lod_name]
            threshold_index = int(delete_percent * (total_count - 1))
            threshold = sorted_score[threshold_index]
            local_indices = torch.nonzero(
                (import_score > threshold).squeeze(), as_tuple=False
            ).squeeze(1).cpu()
            kept_count = int(local_indices.numel())
            lod_dict[lod_name].append(local_indices + global_offset)
            lod_dict["length_list"][lod_name].append(kept_count)
            print(
                "index info:",
                kept_count,
                ",gs point num",
                total_count,
                ",keep ratio",
                round(kept_count * 100 / total_count, 4),
            )
            block_info[folder_name] = {
                "keep_percent": float(keep_percent),
                "delete_percent": delete_percent,
                "kept_count": kept_count,
            }
        block_results[block_dir.name] = block_info
        global_offset += total_count

    lod_dict["lod0"] = torch.arange(0, global_offset)
    for lod_name in index_txt_dict:
        lod_dict[lod_name] = (
            torch.cat(lod_dict[lod_name])
            if lod_dict[lod_name]
            else torch.empty(0, dtype=torch.long)
        )

    lod_info_path = output_root / config.get("lod_info_name", "lod_info.pt")
    torch.save(lod_dict, lod_info_path)
    return block_results, lod_info_path


def default_index_txt_dict(lod_percents):
    return {
        f"lod{index}": "lod_delete_percent" + str(1 - float(percent))
        for index, percent in enumerate(lod_percents, start=1)
    }


def run_build_lod(config):
    root = Path(config["root"])
    output_root = Path(config["output_root"])
    gs_ply_name = config.get("gs_ply_name", "split_by_box.ply")
    score_name = config.get("score_name", "imp_score.npz")
    block_dirs = list_block_dirs(
        root,
        block_glob=config.get("block_glob", "block_*"),
        only=config.get("only"),
        limit=config.get("limit"),
        gs_ply_name=gs_ply_name,
    )
    if not block_dirs:
        raise FileNotFoundError(f"no clipped block directories found in {root}")
    block_names = [path.name for path in block_dirs]

    output_root.mkdir(parents=True, exist_ok=True)
    gs_pt_root = output_root / config.get("gs_pt_dir_name", "gs_pt")
    gs_pt_root.mkdir(parents=True, exist_ok=True)

    summary = {
        "root": str(root),
        "output_root": str(output_root),
        "gs_pt_root": str(gs_pt_root),
        "block_count": len(block_dirs),
        "lod_percent": config["lod_percent"],
        "gs_ply_name": gs_ply_name,
        "score_name": score_name,
        "blocks": validate_block_inputs(block_dirs, gs_ply_name, score_name),
    }

    index_txt_dict = config.get("index_txt_dict") or default_index_txt_dict(
        config["lod_percent"]
    )
    print("Building LoD indices and global lod_info.pt")
    summary["lod_indices"], lod_info_path = build_lod_info_from_scores(
        block_dirs,
        config,
        output_root,
        index_txt_dict,
    )
    summary["lod_info_path"] = str(lod_info_path)

    print("Converting clipped PLY files to per-block .pt files")
    convert_to_pt.convert_3dgs(
        str(root),
        str(gs_pt_root),
        gs_ply_name=gs_ply_name,
        block_names=block_names,
    )
    summary["gs_pt_count"] = len([path for path in gs_pt_root.glob("*.pt") if path.stem in block_names])

    if config.get("build_cluster_data", True):
        print("Building cluster_gaussians.dat and block box files")
        prepare_gs.read_gs_data(
            str(output_root),
            str(gs_pt_root),
            block_names=block_names,
            load_cluster_data=False,
        )
        summary["cluster_gaussians_path"] = str(output_root / "cluster_gaussians.dat")
        summary["cluster_gaussians_info_path"] = str(
            output_root / "cluster_gaussians_info.json"
        )
        summary["boxs_vertex_path"] = str(output_root / "boxs_vertex.npy")

    summary_path = output_root / config.get("summary_name", "build_lod_summary.json")
    write_json(summary_path, summary)
    print(f"Saved build LoD summary to {summary_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build MatrixCity LoD data.")
    parser.add_argument("--config", "-c", required=True, help="Build LoD YAML.")
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    args = parser.parse_args()

    config = load_config(args.config, paths_path=args.paths)
    run_build_lod(config["build_lod"] if "build_lod" in config else config)


if __name__ == "__main__":
    main()


