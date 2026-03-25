from LightAeroGaussian.utils.read_ply import read_ply_from_3DGS
from tqdm import tqdm
import os

def convert_3dgs(ply_folder,result_path,gs_ply_name="split_by_box.ply"):
    total_length = len([f for f in os.listdir(ply_folder)])
    progress_bar = tqdm(total=total_length, desc="Processing")
    len_ply_list=0
    print(os.listdir(ply_folder))
    for i in range(len(os.listdir(ply_folder))):
        progress_bar.update(1)
        len_ply_list += 1
        read_ply_from_3DGS(os.path.join(ply_folder, os.listdir(ply_folder)[i],gs_ply_name),True,result_path)

if __name__ == '__main__':
    pass
