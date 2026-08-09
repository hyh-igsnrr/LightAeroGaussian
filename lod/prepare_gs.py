from lod.read_ply import read_ply_from_3DGS
import torch
from lod import tool
from tqdm import tqdm
import numpy as np
import os
import json


def cluster_data_matches(output_dir, expected_file_count):
    data_path = os.path.join(output_dir, "cluster_gaussians.dat")
    info_path = os.path.join(output_dir, "cluster_gaussians_info.json")
    if not os.path.exists(data_path) or not os.path.exists(info_path):
        return False
    try:
        with open(info_path, "r") as f:
            info = json.load(f)
        return int(info.get("len_ply_folder", -1)) == int(expected_file_count)
    except (OSError, ValueError, TypeError):
        return False

def get_total_points(ply_folder, file_list=None):
    total = 0
    if file_list is None:
        file_list = os.listdir(ply_folder)
    total_files = len(file_list)
    progress_bar = tqdm(total=total_files, desc="get point number")
    for fname in file_list:
        full_path = os.path.join(ply_folder, fname)
        if fname.endswith(".ply") or fname.endswith(".pt"):
            progress_bar.update(1)
            means, _, _, colors, _ = read_ply_from_3DGS(full_path)
            total += means.shape[0]
            feat_dim = colors.shape[1] * colors.shape[2] + 3 + 3 + 4 + 1
            del means, colors
            torch.cuda.empty_cache()
    progress_bar.close()
    print("numpy mapping size", (total, feat_dim), "Note saving")
    return total, feat_dim

def read_gs_data(boxfile_path,ply_folder,ply_from_3DGS=None, load_cluster_data=True, block_names=None):
    '''
    Read GS data
    param ply_folder: path to the ply folder
    param boxfile_path: path to the box file
    param ply_from_3DGS: path to a single ply file read from 3DGS
    return: number of ply files, all Gaussian parameters concatenated, box vertices,
            box edges, box center, dictionary of Gaussian indices
    '''

    file_list = None
    if block_names is not None:
        file_list = [f"{block_name}.pt" for block_name in block_names]

    boxs_vertex, boxs_edges, box_centers,lod_dict = tool.get_boxvertex_boxedges(
        boxfile_path,
        ply_folder,
        file_names=file_list,
    )

    if ply_from_3DGS is not None:
        all_means, all_scales, all_quats,all_colors, all_opacities=read_ply_from_3DGS(ply_from_3DGS)
        all_colors = all_colors.squeeze(1)
        all_opacities = all_opacities.unsqueeze(1)
        zzl_cluster_gaussians = torch.cat([all_means, all_scales, all_quats, all_colors, all_opacities], dim=1)
        del all_means, all_scales, all_quats, all_colors, all_opacities

    if ply_folder is not None:
        file_list = file_list or os.listdir(ply_folder)
        len_ply_list = len(file_list)
        output_dir = os.path.dirname(ply_folder)
        if cluster_data_matches(output_dir, len_ply_list):
            pass
        else:
            # Step 1: scan once to count total points.
            print("Scanning total points...")
            total_points, feat_dim = get_total_points(ply_folder, file_list=file_list)

            cluster_gaussians_info = {}
            cluster_gaussians_info["total_points"] = total_points
            cluster_gaussians_info["feat_dim"] = feat_dim
            cluster_gaussians_info["len_ply_folder"]=len_ply_list
            output_path = os.path.join(output_dir, "cluster_gaussians_info.json")
            with open(output_path, 'w') as f:
                json.dump(cluster_gaussians_info, f, indent=4)
            dtype = np.float32

            # Create memmap file (allocate space all at once)
            final_memmap_file = os.path.join(output_dir, "cluster_gaussians.dat")
            mmap = np.memmap(final_memmap_file, dtype=dtype, mode='w+', shape=(total_points, feat_dim))

            # Process and write in batches
            current_offset = 0
            batch_size = 5
            total_files = len(file_list)
            progress_bar = tqdm(total=total_files, desc="Processing PLY files")

            batch_buffer = []  # Store the numpy array of the current batch
            for i, fname in enumerate(file_list):
                progress_bar.update(1)
                full_path = os.path.join(ply_folder, fname)
                means, scales, quats, colors, opacities = read_ply_from_3DGS(full_path)

                means = means.cpu().numpy()
                scales = scales.cpu().numpy()
                quats = quats.cpu().numpy()
                colors = colors.view(colors.shape[0], -1).cpu().numpy()  # flatten color
                opacities = opacities.unsqueeze(1).cpu().numpy()

                # concat to [N, feat_dim]
                gaussians_np = np.concatenate([means, scales, quats, colors, opacities], axis=1)
                batch_buffer.append(gaussians_np)

                del means, scales, quats, colors, opacities
                # Write to memmap when batch_size is reached or on the last round
                if len(batch_buffer) >= batch_size or i == total_files - 1:
                    # Merge all blocks in the current buffer
                    combined = np.concatenate(batch_buffer, axis=0)  # shape: (N_batch, feat_dim)
                    end_idx = current_offset + combined.shape[0]
                    mmap[current_offset:end_idx] = combined   # Write to memmap
                    current_offset = end_idx # Update Offset
                    batch_buffer.clear()
                    del combined  # Explicitly delete large arrays
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()

            progress_bar.close()
            mmap.flush()
            print(mmap)
            print(f"Final memmap saved to {final_memmap_file}, shape: ({total_points}, {feat_dim})")
            del mmap
            gc.collect()

        if not load_cluster_data:
            return len_ply_list, None, boxs_vertex, boxs_edges, box_centers, lod_dict

        print("loading gaussians data")
        input_path = os.path.join(os.path.dirname(ply_folder), "cluster_gaussians_info.json")
        with open(input_path, 'r') as f:
            cluster_gaussians_info = json.load(f)
        total_points=cluster_gaussians_info["total_points"]
        feat_dim=cluster_gaussians_info["feat_dim"]
        try:
            len_ply_list=cluster_gaussians_info["len_ply_folder"]
        except:
            len_ply_list = len(os.listdir(ply_folder))

        full_data = np.empty((total_points, feat_dim), dtype=np.float32, order='C')
        # Read this array directly using file reading instead of copying via memmap
        input_file_path = os.path.join(os.path.dirname(ply_folder), "cluster_gaussians.dat")
        with open(input_file_path, 'rb') as f:
            f.readinto(full_data) # Directly read into the memory buffer
        zzl_cluster_gaussians = torch.from_numpy(full_data)

    return len_ply_list,zzl_cluster_gaussians,boxs_vertex, boxs_edges, box_centers,lod_dict


