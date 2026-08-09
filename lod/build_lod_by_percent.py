import torch
import numpy as np
import os

def write_lod_index(index, save_folder, index_txt_name="index.txt"):
    os.makedirs(save_folder, exist_ok=True)
    save_txt_path = os.path.join(save_folder, index_txt_name)
    np.savetxt(save_txt_path, index, fmt="%d")


def prune_gaussians(percent, import_score, save_folder, index_txt_name="index.txt"):
    sorted_tensor, _ = torch.sort(import_score, dim=0)
    index_nth_percentile = int(percent * (sorted_tensor.shape[0] - 1))
    value_nth_percentile = sorted_tensor[index_nth_percentile]
    prune_mask = (import_score <= value_nth_percentile).squeeze()
    index = ~prune_mask
    index = index.cpu().numpy()
    kept_count = int(index.sum())
    total_count = len(index)
    print(
        "index info:",
        kept_count,
        ",gs point num",
        total_count,
        ",keep ratio",
        round(kept_count * 100 / total_count, 4),
    )
    write_lod_index(index, save_folder, index_txt_name=index_txt_name)
    return kept_count

if __name__ == '__main__':
    pass


