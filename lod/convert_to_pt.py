from lod.read_ply import read_ply_from_3DGS
from tqdm import tqdm
import os

def convert_3dgs(ply_folder,result_path,gs_ply_name="split_by_box.ply",block_names=None):
    if block_names is None:
        block_names = sorted(
            f
            for f in os.listdir(ply_folder)
            if os.path.isdir(os.path.join(ply_folder, f))
            and os.path.exists(os.path.join(ply_folder, f, gs_ply_name))
        )
    else:
        block_names = [
            f
            for f in block_names
            if os.path.isdir(os.path.join(ply_folder, f))
            and os.path.exists(os.path.join(ply_folder, f, gs_ply_name))
        ]
    total_length = len(block_names)
    progress_bar = tqdm(total=total_length, desc="Processing")
    len_ply_list=0
    print(block_names)
    for block_name in block_names:
        progress_bar.update(1)
        len_ply_list += 1
        read_ply_from_3DGS(os.path.join(ply_folder, block_name, gs_ply_name),True,result_path)

if __name__ == '__main__':
    pass


