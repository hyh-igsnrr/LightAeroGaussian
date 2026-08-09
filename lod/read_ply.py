import math
from plyfile import PlyData
import numpy as np
import torch
import os
device = "cuda"


def read_ply_from_3DGS(ply_path,save_pt_flag=False,save_path=None):
    '''
    Read the training results of the 3DGS original code
    param ply_path: File path of the training results of the 3DGS original code
    return: Gaussian coordinates, opacity, SH coefficients, scale, rotation
    '''
    if ply_path.endswith(".pt"):
        gs=torch.load(ply_path)
        return gs["means"], gs["scales"], gs["quats"], gs["colors"], gs["opacities"]

    if ply_path.endswith(".ply"):
        device="cpu"
        plydata = PlyData.read(ply_path)
        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])), axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        # features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc = np.zeros((xyz.shape[0], 3, 1),dtype=plydata.elements[0]["f_dc_0"].dtype)
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        sh_is_123=False
        for p in plydata.elements[0].properties:
            if p.name.startswith("f_rest_"):
                sh_is_123=True
        if sh_is_123:
            extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
            extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split('_')[-1]))
            # assert len(extra_f_names) == 3 * (self.max_sh_degree + 1) ** 2 - 3
            # features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
            features_extra = np.zeros((xyz.shape[0], len(extra_f_names)),dtype=plydata.elements[0]["f_rest_0"].dtype)
            for idx, attr_name in enumerate(extra_f_names):
                features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
            # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
            if  features_extra.shape[-1]==45:
                features_extra = features_extra.reshape((features_extra.shape[0], 3, 15))
            if features_extra.shape[-1] == 24:
                features_extra = features_extra.reshape((features_extra.shape[0], 3, 8))#15

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key=lambda x: int(x.split('_')[-1]))
        # scales = np.zeros((xyz.shape[0], len(scale_names)))
        scales = np.zeros((xyz.shape[0], len(scale_names)),dtype=plydata.elements[0]["scale_0"].dtype)
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key=lambda x: int(x.split('_')[-1]))
        # rots = np.zeros((xyz.shape[0], len(rot_names)))
        rots = np.zeros((xyz.shape[0], len(rot_names)),dtype=plydata.elements[0]["rot_0"].dtype)
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        # print(xyz.dtype, scales.dtype, rots.dtype, features_dc.dtype, features_extra.dtype, opacities.dtype)
        if xyz.dtype=="int16":
            xyz=xyz.view(np.float16)
            scales=scales.view(np.float16)
            rots=rots.view(np.float16)
            features_dc=features_dc.view(np.float16)
            opacities = opacities.view(np.float16)
            if sh_is_123:
                features_extra = features_extra.view(np.float16)
        xyz = torch.from_numpy(xyz)
        xyz = xyz.to(dtype=torch.float, device="cpu")

        features_dc = torch.from_numpy(features_dc)
        features_dc =features_dc.to(dtype=torch.float, device="cpu").transpose(1, 2).contiguous()
        if sh_is_123:
            features_rest = torch.from_numpy(features_extra)
            features_rest = features_rest.to(dtype=torch.float, device="cpu").transpose(1, 2).contiguous()
        opacity = torch.from_numpy(opacities)
        opacity=opacity.to(dtype=torch.float, device="cpu")
        scaling = torch.from_numpy(scales)
        scaling=scaling.to(dtype=torch.float, device="cpu")
        rotation = torch.from_numpy(rots)
        rotation=rotation.to(dtype=torch.float, device="cpu")

        means = xyz
        scales = torch.exp(scaling)
        quats = torch.nn.functional.normalize(rotation)
        #quats = F.normalize(quats, p=2,dim=-1)
        opacities = torch.sigmoid(opacity)
        opacities = opacities.squeeze(axis=1)

        if sh_is_123:
            colors = torch.cat((features_dc, features_rest), dim=1)
        else:
            colors = features_dc
        # colors = features_dc

        if save_pt_flag:
            gs={
                "means": means,
                "scales": scales,
                "quats": quats,
                "colors": colors,
                "opacities": opacities
            }
            filename_with_extension = os.path.dirname(ply_path).split("\\")[-1]
            print(filename_with_extension)
            filename=filename_with_extension+".pt"
            result_file_name=os.path.join(save_path,filename)
            torch.save(gs, result_file_name)

        return means,scales,quats,colors,opacities

