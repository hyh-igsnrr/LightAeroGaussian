from lod import read_ply
import os
import time
import torch
def main(result_directory_path,ply_folder,lod_level_over_0=False,lod_level_count=0,index_txt_name="index.txt",index_txt_dict={},block_names=None):
    '''
    Build LoD index tensors from per-block index text files.

    :param result_directory_path: output directory for lod_info.pt
    :param ply_folder: directory containing block folders
    :return: writes lod_info.pt with per-level Gaussian indices
    '''
    print("Building LoD indices")
    if block_names is None:
        block_names = sorted(
            i
            for i in os.listdir(ply_folder)
            if os.path.isdir(os.path.join(ply_folder, i))
            and os.path.exists(os.path.join(ply_folder, i, "split_by_box.ply"))
        )
    else:
        block_names = [
            i
            for i in block_names
            if os.path.isdir(os.path.join(ply_folder, i))
            and os.path.exists(os.path.join(ply_folder, i, "split_by_box.ply"))
        ]
    ckpt_path = []
    for i in block_names:
        ckpt_path.append(os.path.join(ply_folder, i,"split_by_box.ply"))
    print(ckpt_path)
    length_list = []
    lod_dict = {'lod0': [], 'lod1': [], 'lod2': [], 'lod3': [], 'lod4': [], 'lod5': [], 'lod6': [],
                'length_list':{'lod0': [], 'lod1': [], 'lod2': [], 'lod3': [], 'lod4': [], 'lod5': [], 'lod6': []},
                'lod_level_count':lod_level_count}
    for i in range(0, len(ckpt_path)):
        means, scales, quats, colors, opacities, = read_ply.read_ply_from_3DGS(ckpt_path[i])
        length_list.append(means.shape[0])
        del  means, scales, quats, colors, opacities
        print("reading", i, "ply")
    print(sum(length_list),length_list)


    #lod0
    a = torch.arange(0, sum(length_list))
    lod_dict['lod0'] = a


    # LOD1 and above
    for i in range(0, len(ckpt_path)):
        t1=time.time()

        def build_index_1(txt_path, str_lod):
            with open(txt_path, 'r') as file:
                index = [int(line.strip()) for line in file if line.strip()]
                b = [i for i, val in enumerate(index) if val == 1]
            lod_dict[str_lod].extend(b)
            lod_dict['length_list'][str_lod].append(len(b))

        def build_index_2(txt_path, str_lod, length_list):
            with open(txt_path, 'r') as file:
                index = [int(line.strip()) for line in file if line.strip()]
                b = [count + sum(length_list[:i]) for count, val in enumerate(index) if val == 1]
            lod_dict[str_lod].extend(b)
            lod_dict['length_list'][str_lod].append(len(b))


        if i==0:

            lod_dict['length_list']['lod0'].append(length_list[i])

            if lod_level_over_0 and lod_level_count==1:
                pass
            else:
                for key,value in index_txt_dict.items():
                    build_index_1( os.path.join(ply_folder, block_names[i],value, index_txt_name) , str_lod=key)

        else:
            lod_dict['length_list']['lod0'].append(length_list[i])
            if lod_level_over_0 and lod_level_count==1:
                pass
            else:
                for key,value in index_txt_dict.items():
                    build_index_2( os.path.join(ply_folder, block_names[i],value, index_txt_name), str_lod=key, length_list=length_list)

    for key,value in index_txt_dict.items():
        lod_dict[key]=torch.tensor(lod_dict[key])
    torch.save(lod_dict, os.path.join(result_directory_path, 'lod_info.pt'))


if __name__ == '__main__':
    print(
        """LoD construction notes:
    1. Clip/split Gaussians by block.
    2. Run LightGaussian importance scoring.
    3. Build per-level LoD indices with build_lod_by_percent.py.
    4. Convert PLY data to PT/DAT streaming files.
    5. Use the generated metadata for offline rendering or realtime viewing.
    """
    )
    # index_txt_name="index.txt"
    # ptfile_result_path = r"<LOD_ROOT>/result_v2.1"
    # block_folder = r"<DATA_ROOT>/training_data/train_result_all"
    # index_txt_dict={"lod1":"lod_delete_percent0.5","lod2":"lod_delete_percent0.75","lod3":"lod_delete_percent0.875","lod4":"lod_delete_percent0.9375","lod5":"lod_delete_percent0.96875"}
    # # index_txt_dict={"lod1":"split_0.5"}
    # # build_lod_index(ptfile_path,ply_folder,lod_level_over_0=False,lod_level_count=1)
    # os.makedirs(ptfile_result_path, exist_ok=True)
    # build_lod_index(ptfile_result_path, block_folder, lod_level_over_0=True, lod_level_count=1+len(index_txt_dict.keys()), index_txt_name=index_txt_name)



