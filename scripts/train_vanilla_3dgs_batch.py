import argparse
import json
import subprocess
import sys
from pathlib import Path

from _bootstrap import add_workspace_to_path

add_workspace_to_path()

from core.config import load_config


def list_arg(values):
    return [str(value) for value in values]


def is_completed(model_path, iterations):
    return (model_path / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply").exists()


def optional_path(value):
    return Path(value) if value else None


def resolve_train_blocks_root(config, train):
    explicit_root = optional_path(train.get("train_blocks_root"))
    if explicit_root:
        return explicit_root
    prepared_root = Path(config["paths"]["prepared_root"])
    return prepared_root / config["view_assignment"]["output_dir_name"]


def resolve_output_root(config, train):
    explicit_root = optional_path(train.get("output_root"))
    if explicit_root:
        return explicit_root
    prepared_root = Path(config["paths"]["prepared_root"])
    return prepared_root / train["output_dir_name"]


def resolve_arg(cli_value, config_value):
    return cli_value if cli_value is not None else config_value


def build_train_command(config, source_path, model_path):
    train = config["train_batch"]
    command = [
        sys.executable,
        "train.py",
        "-s",
        str(source_path),
        "-m",
        str(model_path),
        "--iterations",
        str(train["iterations"]),
        "--test_iterations",
        *list_arg(train["test_iterations"]),
        "--save_iterations",
        *list_arg(train["save_iterations"]),
        "--checkpoint_iterations",
        *list_arg(train["checkpoint_iterations"]),
    ]
    if train.get("eval", False):
        command.append("--eval")
    if train.get("disable_viewer", True):
        command.append("--disable_viewer")
    memory_profile = train.get("memory_profile", {}) or {}
    if memory_profile.get("enabled", False):
        profile_name = memory_profile.get(
            "filename", "reconstruction_memory_profile.json"
        )
        command.extend(
            [
                "--memory_profile_json",
                str(model_path / profile_name),
                "--memory_profile_sample_interval_ms",
                str(memory_profile.get("sample_interval_ms", 100)),
            ]
        )
    return command


def write_memory_profile_summary(output_root, train):
    memory_profile = train.get("memory_profile", {}) or {}
    if not memory_profile.get("enabled", False):
        return None
    profile_name = memory_profile.get("filename", "reconstruction_memory_profile.json")
    summary_name = memory_profile.get(
        "summary_filename", "reconstruction_memory_summary.json"
    )
    profiles = []
    for profile_path in sorted(output_root.glob(f"*/{profile_name}")):
        try:
            with profile_path.open("r", encoding="utf-8") as handle:
                profile = json.load(handle)
        except (OSError, json.JSONDecodeError) as error:
            profiles.append(
                {
                    "profile_path": str(profile_path),
                    "status": "unreadable",
                    "error": repr(error),
                }
            )
            continue
        profile["profile_path"] = str(profile_path)
        profile["block_name"] = profile_path.parent.name
        profiles.append(profile)

    completed = [profile for profile in profiles if profile.get("status") == "completed"]

    def maximum(field):
        candidates = [
            profile
            for profile in completed
            if isinstance(profile.get(field), (int, float))
        ]
        if not candidates:
            return None
        winner = max(candidates, key=lambda profile: profile[field])
        return {
            "block_name": winner.get("block_name"),
            "value": winner[field],
            "profile_path": winner.get("profile_path"),
        }

    summary = {
        "schema_version": 1,
        "profile_count": len(profiles),
        "completed_profile_count": len(completed),
        "failed_profile_count": sum(
            1 for profile in profiles if profile.get("status") != "completed"
        ),
        "maxima": {
            "peak_sampled_device_memory_gib": maximum(
                "peak_sampled_device_memory_gib"
            ),
            "peak_torch_allocated_gib": maximum("peak_torch_allocated_gib"),
            "peak_torch_reserved_gib": maximum("peak_torch_reserved_gib"),
            "max_live_gaussians": maximum("max_live_gaussians"),
        },
        "profiles": profiles,
    }
    summary_path = output_root / summary_name
    temporary_path = summary_path.with_suffix(summary_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    temporary_path.replace(summary_path)
    return summary_path


def run_batch(config, limit=None, start_after=None, only=None, dry_run=False, force=False):
    train = config["train_batch"]
    train_blocks_root = resolve_train_blocks_root(config, train)
    output_root = resolve_output_root(config, train)
    gaussian_root = Path(config["paths"]["gaussian_splatting_root"])
    iterations = int(train["iterations"])
    block_glob = train.get("block_glob", "block_*")
    limit = resolve_arg(limit, train.get("limit"))
    start_after = resolve_arg(start_after, train.get("start_after"))
    only = resolve_arg(only, train.get("only"))
    dry_run = resolve_arg(dry_run, train.get("dry_run", False))
    force = resolve_arg(force, train.get("force", False))

    block_dirs = sorted(path for path in train_blocks_root.glob(block_glob) if path.is_dir())
    if only:
        allowed = set(only)
        block_dirs = [path for path in block_dirs if path.name in allowed]
    if start_after:
        block_dirs = [path for path in block_dirs if path.name > start_after]
    if limit is not None:
        block_dirs = block_dirs[:limit]

    if not block_dirs:
        print("No blocks selected.")
        return

    output_root.mkdir(parents=True, exist_ok=True)
    print(f"Selected {len(block_dirs)} blocks")
    print(f"Train blocks root: {train_blocks_root}")
    print(f"Output root: {output_root}")

    for index, block_dir in enumerate(block_dirs, start=1):
        model_path = output_root / block_dir.name
        if not force and is_completed(model_path, iterations):
            print(f"[{index}/{len(block_dirs)}] skip completed {block_dir.name}")
            continue

        command = build_train_command(config, block_dir, model_path)
        print(f"[{index}/{len(block_dirs)}] train {block_dir.name}")
        print(" ".join(command))
        if dry_run:
            continue
        subprocess.run(command, cwd=gaussian_root, check=True)
        summary_path = write_memory_profile_summary(output_root, train)
        if summary_path is not None:
            print(f"Updated memory profile summary: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Batch train vanilla 3DGS blocks.")
    parser.add_argument("--config", "-c", required=True, help="MatrixCity pipeline/training YAML.")
    parser.add_argument("--paths", help="Optional global paths YAML override.")
    parser.add_argument("--limit", type=int, default=None, help="Override YAML limit.")
    parser.add_argument("--start-after", default=None, help="Override YAML start_after.")
    parser.add_argument("--only", nargs="+", default=None, help="Override YAML only list.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=None,
        help="Override YAML dry_run to true.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=None,
        help="Override YAML force to true.",
    )
    args = parser.parse_args()

    config = load_config(args.config, paths_path=args.paths)
    run_batch(
        config,
        limit=args.limit,
        start_after=args.start_after,
        only=args.only,
        dry_run=args.dry_run,
        force=args.force,
    )


if __name__ == "__main__":
    main()


