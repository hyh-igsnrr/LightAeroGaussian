import os
import shutil
import subprocess

sh_degree=3
root=r"G:\zhangzl\LAG_code_test\lightgs\1"
mode = r"v_important_score"

for i in range(0, len(os.listdir(root))):
    ratio = 0.5  # Temporary parameter, will not be saved
    images_path = os.path.join(root,os.listdir(root)[i])
    save_path=images_path+r'\lod_delete_percent'+str(ratio)
    os.makedirs(save_path, exist_ok=True)
    ply=images_path+r'\split_by_box.ply'

    command = (f'python  prune_finetune.py  \
    --iterations 10   \
    --source_path {images_path} \
    --m {save_path} \
    --start_pointcloud {ply} \
    --resolution 1 \
    --prune_percent {ratio}\
    --eval \
    --prune_iterations 10\
    --prune_type {mode}\
    --sh_degree {sh_degree}')
    subprocess.run(command, shell=True)
    shutil.rmtree(save_path)

