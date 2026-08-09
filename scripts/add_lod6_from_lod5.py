import argparse
from pathlib import Path

import torch


def build_offsets(lengths):
    offsets = [0]
    total = 0
    for value in lengths:
        total += int(value)
        offsets.append(total)
    return offsets


def sample_block(indices, ratio, seed, block_id):
    count = int(indices.numel())
    if count <= 0:
        return indices
    keep = max(1, int(round(count * ratio)))
    keep = min(keep, count)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + int(block_id))
    order = torch.randperm(count, generator=generator)[:keep]
    order, _ = torch.sort(order)
    return indices[order]


def main():
    parser = argparse.ArgumentParser(
        description="Add a derived lod6 level by sampling each block's lod5 indices."
    )
    parser.add_argument("--input", required=True, help="Input lod_info.pt path.")
    parser.add_argument("--output", required=True, help="Output lod_info.pt path.")
    parser.add_argument("--ratio", type=float, default=0.5, help="Sampling ratio from lod5.")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")
    parser.add_argument(
        "--source-lod",
        default="lod5",
        help="Source LoD level to sample from.",
    )
    parser.add_argument(
        "--target-lod",
        default="lod6",
        help="Target LoD level to write.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {output_path}")
    if not (0.0 < args.ratio <= 1.0):
        raise ValueError(f"--ratio must be in (0, 1], got {args.ratio}")

    print(f"Loading {input_path}")
    lod_info = torch.load(input_path, map_location="cpu")
    length_list = lod_info["length_list"]
    if args.source_lod not in lod_info or args.source_lod not in length_list:
        raise KeyError(f"{args.source_lod} is missing from {input_path}")

    source_indices = lod_info[args.source_lod].long()
    source_lengths = [int(value) for value in length_list[args.source_lod]]
    offsets = build_offsets(source_lengths)
    target_chunks = []
    target_lengths = []

    source_total = int(source_indices.numel())
    print(
        f"Sampling {args.source_lod} -> {args.target_lod}: "
        f"blocks={len(source_lengths)}, source_total={source_total}, "
        f"ratio={args.ratio}, seed={args.seed}"
    )
    for block_id, count in enumerate(source_lengths):
        start = offsets[block_id]
        end = offsets[block_id + 1]
        sampled = sample_block(
            source_indices[start:end],
            ratio=args.ratio,
            seed=args.seed,
            block_id=block_id,
        )
        target_chunks.append(sampled)
        target_lengths.append(int(sampled.numel()))
        if (block_id + 1) % 20 == 0 or block_id + 1 == len(source_lengths):
            print(
                f"  block {block_id + 1}/{len(source_lengths)}: "
                f"target_so_far={sum(target_lengths)}"
            )

    target_indices = torch.cat(target_chunks, dim=0).long()
    lod_info[args.target_lod] = target_indices
    length_list[args.target_lod] = target_lengths

    existing_levels = [
        int(key[3:])
        for key, value in length_list.items()
        if key.startswith("lod") and len(value) > 0
    ]
    lod_info["lod_level_count"] = max(existing_levels + [int(args.target_lod[3:])]) + 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"Writing {output_path}\n"
        f"  {args.source_lod}: {source_total}\n"
        f"  {args.target_lod}: {int(target_indices.numel())}\n"
        f"  lod_level_count: {lod_info['lod_level_count']}"
    )
    torch.save(lod_info, output_path)
    print("Done")


if __name__ == "__main__":
    main()
