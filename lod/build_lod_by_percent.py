import torch
import numpy as np
import os

def prune_gaussians(percent, import_score, save_folder ):
    sorted_tensor, _ = torch.sort(import_score, dim=0)
    index_nth_percentile = int(percent * (sorted_tensor.shape[0] - 1))
    value_nth_percentile = sorted_tensor[index_nth_percentile]
    prune_mask = (import_score <= value_nth_percentile).squeeze()
    index = ~prune_mask
    index = index.cpu().numpy()
    print('index info:', sum(index), ',gs point num', len( index), ',keep ratio',round(sum(index)*100 / len(index), 4), ',index', index)
    os.makedirs(save_folder, exist_ok=True)
    save_txt_path = save_folder + '/' + 'index.txt'
    np.savetxt(save_txt_path, index, fmt='%d')

if __name__ == '__main__':
    pass
