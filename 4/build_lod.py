import argparse
import yaml
import torch
import numpy as np
import os
from lod import build_lod_by_percent
from lod import convert_to_pt
from lod import build_index_of_lod
from utils import prepare_gs

def main(build_info):
    root_path=build_info["root"]
    lod_percents=build_info["lod_percent"]
    for i in os.listdir(root_path):
        for percent in lod_percents:
            score_path=os.path.join(root_path,i,'imp_score.npz')
            import_score = np.load(score_path)
            import_score =torch.from_numpy(import_score['arr_0'] )
            save_folder=os.path.join(root_path,i,"lod_delete_percent"+str(1-percent))
            build_lod_by_percent.prune_gaussians(1-percent, import_score, save_folder)


    index_txt_name=build_info["index_txt_name"]
    lodptfile_result_path = build_info["ptfile_result_path"]
    index_txt_dict=build_info["index_txt_dict"]
    os.makedirs(lodptfile_result_path, exist_ok=True)
    build_index_of_lod.main(lodptfile_result_path, root_path, lod_level_over_0=True, lod_level_count=1+len(index_txt_dict.keys()), \
                            index_txt_name=index_txt_name,index_txt_dict=index_txt_dict)


    gspt_result_path=build_info["result_path"]
    gs_ply_name=build_info["gs_ply_name"]
    os.makedirs(gspt_result_path, exist_ok=True)
    convert_to_pt.convert_3dgs(root_path, gspt_result_path,gs_ply_name=gs_ply_name)

    prepare_gs.read_gs_data(lodptfile_result_path,gspt_result_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reconstruction Process of View-based Gaussian Splating.")
    parser.add_argument("--config", "-c", type=str, default="./configs/lod.yaml", help="config filepath")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as yaml_file:
        build_info = yaml.safe_load(yaml_file)
        print(build_info)
    main(build_info)



