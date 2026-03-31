import os
import numpy as np
import torch
import json
import argparse
import yaml
from render.tool import Big_scene
from render.tool import Camera_state
from render.tool import Parameter
from render.tool import render_images
from render.tool import load_camera_json
from render.tool import show_performance_results


def main(render_info):
    big_scene = Big_scene()
    gspt_data_path = render_info["gspt_data_path"]
    bbox_data_path = render_info["bbox_data_path"]
    save_image= render_info["save_images"]

    np.set_printoptions(suppress=True)
    torch.manual_seed(42)
    device = "cuda"
    parameter = Parameter()
    fps_cuda_list = []
    average_gs_num_list = []

    big_scene.stream_manager, big_scene.boxs_vertex, big_scene.box_centers, big_scene.lod_dict, big_scene.length_list, big_scene.research_dict_from_index2lod, \
        big_scene.lod_level_count, big_scene.big_scene_flag, big_scene.x_range, big_scene.y_range, big_scene.finish_read = \
        big_scene.load_big_scene_data(gspt_data_path, bbox_data_path, parameter)

    for camera_json in os.listdir(render_info["json_folder"]):
        print("loading", camera_json)
        camera_info = load_camera_json(os.path.join(render_info["json_folder"], camera_json))
        use_LoD = render_info["use_LoD"]
        result_path = render_info["result_path"]
        for i in range(len(camera_info['frames'])):
            source_json_path = camera_info['frames'][i]['file_path'] + '.png' \
                if os.path.splitext(camera_info['frames'][i]['file_path'])[1] == '' \
                else camera_info['frames'][i]['file_path']

            c2w = np.array(camera_info['frames'][i]['transform_matrix'])
            c2w[:3, 1:3] *= -1
            width = int(camera_info['w'])
            height = int(camera_info['h'])
            K = np.array(
                [[camera_info['fl_x'], 0, camera_info['cx']], [0, camera_info['fl_y'], camera_info['cy']], [0, 0, 1]])
            file_name = os.path.join(result_path, source_json_path.split('/')[-1])#this is file path
            camera_state = Camera_state(c2w, width, height, camera_info)
            print("Rerdening:", file_name)
            render_images(c2w, width, height, K, camera_state, file_name, i, big_scene, device, parameter, use_LoD,
                          fps_cuda_list, average_gs_num_list,save_image)

    show_performance_results(use_LoD, fps_cuda_list, average_gs_num_list, parameter)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Reconstruction Process of View-based Gaussian Splating.")
    parser.add_argument("--config", "-c", type=str, default="./configs/render.yaml", help="config filepath")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as yaml_file:
        render_info = yaml.safe_load(yaml_file)
        print(render_info)
    main(render_info)


