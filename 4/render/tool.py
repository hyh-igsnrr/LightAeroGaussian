import json
import numpy as np
from LightAeroGaussian.submodules.seele.scene.gaussian_model import GaussianStreamManager
from LightAeroGaussian.utils.prepare_gs import read_gs_data
import time
from LightAeroGaussian.render import separating_axis_theorem2
from LightAeroGaussian.utils import tool
from gsplat.rendering import rasterization
import math
import torch

class Camera_state: 
    def __init__(self, c2w, width, height, camera_info):
        self.position = c2w[:3, 3]
        self.aspect = width / height
        self.fov = camera_info['camera_angle_x']
        self.look_at = c2w[:3, 3] + c2w[:3, 2]

class Parameter: 
    '''
    Define parameter classes, including flag parameters and Gaussian parameters
    depths: depth
    depths_flag: enable depth flag
    means: mean
    scales: scale
    quats: quaternion
    colors: color
    opacities: opacity
    '''
    def __init__(self):
        self.depths=None
        self.depths_flag=False
        self.means=None
        self.scales= None
        self.quats, self.colors, self.opacities=None, None, None
        self.background_color = 'white'
        self.camera_state=None

class Big_scene:
    def __init__(self):
        pass
    def load_big_scene_data(self,ply_folder,boxfile_path,parameter):
        '''
        加载大场景数据
        param ply_folder: ply文件夹路径
        param boxfile_path: 框文件路径
        param parameter: 参数
        return: 高斯流管理器,框的顶点,框的中心,lod字典,长度列表,从索引到lod的字典,lod层级数量,大场景标志,x轴场景范围，y轴场景范围,完成阅读标志

        Load large scene data
        param ply_folder: path to the ply folder
        param boxfile_path: path to the box file
        param parameter: parameter
        return: Gaussian flow manager, box vertices, box center, LOD dictionary, length list, dictionary from index to LOD,
                number of LOD levels, large scene flag, scene range on X-axis, scene range on Y-axis, completed reading flag
        '''
        parameter.depths_flag=False
        len_ply_list, zzl_cluster_gaussians, boxs_vertex, boxs_edges, box_centers, lod_dict = read_gs_data(boxfile_path=boxfile_path,ply_folder=ply_folder)
        box_centers_numpy = np.array(box_centers)
        print("lod_dict",lod_dict)
        length_list = lod_dict['length_list']
        lod_level_count = lod_dict['lod_level_count']
        print('lod level number', lod_level_count)

        research_dict_from_index2lod = {}
        for i in range(lod_level_count):
            research_dict_from_index2lod[i] = f'lod{lod_level_count - 1 - i}'
        print(research_dict_from_index2lod)
        stream_manager = GaussianStreamManager(cluster_gaussians=zzl_cluster_gaussians, initial_cid=[0])  # 起始索引
        x_range, y_range, _ = np.max(boxs_vertex[0, :, :], axis=0) - np.min(boxs_vertex[0, :, :], axis=0)  # 假设所有分区的xy边长一样,按照xy分区

        finish_read = [False for i in range(len_ply_list)]
        finish_read[0] = True
        big_scene_flag = True
        print('load big scene OK')
        return stream_manager,boxs_vertex,box_centers,lod_dict,length_list,research_dict_from_index2lod,\
                       lod_level_count,big_scene_flag,x_range, y_range,finish_read

def save_render_image(flag,render_rgbs,file_name=None):
    if flag:
        rgbs = (render_rgbs * 255).astype(np.uint8)
        from PIL import Image
        image = Image.fromarray(rgbs)
        if file_name is not None:
            image.save(file_name)
        else:
            image.save('rendered_image.png')

def load_camera_json(json_path):
    camera_info=json.load(open(json_path))
    camera_info['frames'].insert(1,camera_info['frames'][0])
    return camera_info

def show_performance_results(use_LoD, fps_cuda_list, average_gs_num_list, parameter):
    fps_cuda_list = fps_cuda_list[4:]  # Remove the preheating part
    average_gs_num_list = average_gs_num_list[3:]
    print("Average FPS", len(fps_cuda_list) / sum(fps_cuda_list))
    print("average_gs_num_list", sum(average_gs_num_list) / len(average_gs_num_list) / 10000)
    result = {
        "use_LoD": use_LoD,
        "Average FPS": len(fps_cuda_list) / sum(fps_cuda_list),
        "average_gs_num(w)": sum(average_gs_num_list) / len(average_gs_num_list) / 10000,
        "sh(1 is sh0 16 is sh 3)": parameter.colors.shape[1],
    }
    print("result:", result)

@torch.no_grad()
def render_images(c2w,width,height,K,camera_state,file_name,count_number,big_scene,device,parameter,use_LoD,fps_cuda_list,average_gs_num_list,save_image):
    t1=time.time()
    img_wh = (width, height)
    c2w = torch.from_numpy(c2w).float().to(device)#
    viewmat = c2w.inverse()#get W2C
    K = torch.from_numpy(K).float().to(device)

    if True:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize();
        fps_cuda_t0 = time.time()
        if big_scene.boxs_vertex is None:  # If there is no partition data, return all white
            render_rgbs = np.ones((height, width, 3), dtype=np.uint8) * 255
            depths = np.ones((height, width, 1), dtype=np.float32) * 9999.0
            return (render_rgbs, depths)

        frustum_vertex, frustum_edges = tool.build_frustum(camera_state, img_wh)
        intersection_bool_list = separating_axis_theorem2.is_intersecting_gpu(frustum_vertex, big_scene.boxs_vertex.astype(np.float32))
        # print("intersection_num",np.sum(intersection_bool_list))
        intersection_rate=np.sum(intersection_bool_list)/len(intersection_bool_list)
        will_read = [i for i, (a, b) in enumerate(zip(big_scene.finish_read, intersection_bool_list)) if (a != b) and (b)]

        gaussian_parameters=big_scene.stream_manager.get_current()
        parameter.means, parameter.scales, parameter.quats, parameter.colors, parameter.opacities=gaussian_parameters[0],gaussian_parameters[1],gaussian_parameters[2],gaussian_parameters[3],gaussian_parameters[4]
        big_scene.finish_read=intersection_bool_list
        next_read = [i for i, val in enumerate(big_scene.finish_read) if val]
        if next_read==[]:
            print("empty")
            return np.full((height, width, 3), 155, dtype=np.uint8)

        if use_LoD:
            use_lod_level= tool.determine_lod_level_cesium(big_scene.box_centers, big_scene.boxs_vertex, camera_state, next_read, height, big_scene.lod_level_count, big_scene.research_dict_from_index2lod)
        if not use_LoD:
            use_lod_level=['lod0']*len(use_lod_level)
        use_lod_level = ['lod5'] *len(use_lod_level)#lod0
        print("use_lod_level", use_lod_level)

        if type(parameter.means) == torch.Tensor:
            if parameter.means.shape==torch.Size([]):#No Gaussian data
                big_scene.stream_manager.preload_next_v2(next_read, big_scene.lod_dict, 'lod0', big_scene.length_list)
                big_scene.stream_manager.switch_gaussians()
                return np.full((height, width, 3), 155, dtype=np.uint8)

        if next_read == big_scene.stream_manager.current_cid and big_scene.stream_manager.lod_use_str_list == use_lod_level:
            big_scene.stream_manager.next_gaussians = big_scene.stream_manager.current_gaussians
        else:
            big_scene.stream_manager.preload_next_v2(next_read,big_scene.lod_dict,use_lod_level,big_scene.length_list)

    rasterization_fn = rasterization
    if type(parameter.means) == torch.Tensor:#Have GS data
        color_dict = {'white': torch.ones(1, 3, device=device),#color range 0-1
                      'black': torch.zeros(1, 3, device=device),
                      'gray_blue': torch.tensor([[0.2352, 0.2588, 0.3215]], device=device) }
        parameter.background_color = 'gray_blue' if big_scene.big_scene_flag else 'white'
        render_colors, render_alphas, meta = rasterization_fn(
            parameter.means,  # [N, 3]
            parameter.quats,  # [N, 4]
            parameter.scales,  # [N, 3]
            parameter.opacities,  # [N]
            parameter.colors,  # [N, 1/4/9/16,3]
            viewmat[None],  # [1, 4, 4]
            K[None],  # [1, 3, 3]
            width,
            height,
            sh_degree=int(math.sqrt(parameter.colors.shape[-2]) - 1),#点数 16行 3列,
            render_mode="RGB",#"RGB+ED"
            # backgrounds=torch.ones(1, 4, device=device),
            backgrounds=color_dict[parameter.background_color],
            # this is to speedup large-scale rendering by skipping far-away Gaussians.
            # 这是为了加速大规模渲染而采取的措施，通过跳过远处的高斯函数来实现。
            radius_clip=0.0,
        )

        torch.cuda.synchronize();fps_cuda_t1 = time.time()
        fps_cuda_list.append(fps_cuda_t1 - fps_cuda_t0)
        average_gs_num_list.append(parameter.means.shape[0])

        def switch(big_scene_flag):
            if big_scene_flag:
                torch.cuda.current_stream().wait_stream(big_scene.stream_manager.load_stream)
                big_scene.stream_manager.switch_gaussians()
        render_rgbs = render_colors[0, ..., 0:3].cpu().numpy()#第一张RGB三通道
        switch(big_scene.big_scene_flag)
        save_render_image(flag=save_image, render_rgbs=render_rgbs, file_name=file_name)

    else:#If there is no Gaussian data, return a blank image
        render_rgbs = np.ones((height, width, 3), dtype=np.uint8) * 255
        depths= np.ones((height, width, 1), dtype=np.float32) * 9999.0
        return (render_rgbs,depths)

if __name__ == '__main__':
    pass