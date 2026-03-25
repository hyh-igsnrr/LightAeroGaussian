#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr

import argparse
import yaml
from PIL import Image
import torch
import torchvision.transforms.functional as tf
from LightAeroGaussian.metrics.metrics_utils.loss_utils import ssim
from LightAeroGaussian.metrics.lpipsPyTorch import lpips
from LightAeroGaussian.metrics.metrics_utils.image_utils import psnr
import os
import json

def readImages(renders_name, gt_name):
    render = Image.open(renders_name)
    gt = Image.open(gt_name)
    if render.width != gt.width:
        gt = gt.resize((render.width, render.height))
    render = tf.to_tensor(render).unsqueeze(0)[:, :3, :, :].cuda()
    gt = tf.to_tensor(gt).unsqueeze(0)[:, :3, :, :].cuda()
    return render, gt

def main(metrics_info):
    render_img_path=metrics_info["render_img_path"]
    gt_img_path=metrics_info["gt_img_path"]
    save_path=metrics_info["save_path"]
    os.makedirs(save_path, exist_ok=True)
    render_img_list=os.listdir(render_img_path)

    ssims = []
    psnrs = []
    lpipss = []
    ssim_dict={}
    psnrs_dict={}
    lpipss_dict={}

    for i in render_img_list:
        render_image=os.path.join(render_img_path,i)
        gt_image=os.path.join(gt_img_path,i.replace(metrics_info["render_img_type"],metrics_info["gt_img_type"]))
        print("processing",render_image,"and",gt_image)
        renders_file, gts = readImages(render_image, gt_image)
        ssims.append(ssim(renders_file, gts).item())
        if not torch.isinf(psnr(renders_file, gts)):
            psnrs.append(psnr(renders_file, gts).item())
        lpipss.append(lpips(renders_file, gts, net_type='vgg').item())
        del renders_file, gts
        torch.cuda.empty_cache()

        if len(ssims) > 0 and len(psnrs) > 0 and len(lpipss) > 0:
            avg_psnr = sum(psnrs) / float(len(psnrs))
            avg_ssim = sum(ssims) / len(ssims)
            avg_lpiPS = sum(lpipss) / float(len(lpipss))
            # print("avg",avg_ssim, avg_psnr, avg_lpiPS)
        if len(ssims) > 0:
            ssim_dict[render_image]=ssims[-1]
        if len(psnrs) > 0:
            psnrs_dict[render_image]=psnrs[-1]
        if len(lpipss) > 0:
            lpipss_dict[render_image]=lpipss[-1]

    with open(os.path.join(save_path,"ssim_results.json"), "w") as f:
        json.dump(ssim_dict, f, indent=4)
    with open(os.path.join(save_path,"psnr_results.json"), "w") as f:
        json.dump(psnrs_dict, f, indent=4)
    with open(os.path.join(save_path,"lpips_results.json"), "w") as f:
        json.dump(lpipss_dict, f, indent=4)

    results = {
        "ssim": sum(ssims)/float(len(ssims)),
        "psnr": sum(psnrs)/float(len(psnrs)),
        "lpips": sum(lpipss)/float(len(lpipss))
    }
    print("results",results)
    with open(os.path.join(save_path,"evaluation_metrics.json"), "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reconstruction Process of View-based Gaussian Splating.")
    parser.add_argument("--config", "-c", type=str, default="./configs/metrics.yaml",
                        help="config filepath")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as yaml_file:
        metrics_info = yaml.safe_load(yaml_file)
        print(metrics_info)
    main(metrics_info)









