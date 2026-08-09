import math

import numpy as np
import torch
from gsplat import spherical_harmonics
from gsplat.rendering import rasterization


class LodRenderer:
    """gsplat renderer for selected LoD gaussian tensors."""

    def __init__(
        self,
        device="cuda",
        rasterization_fn=rasterization,
        sh_evaluation_mode="rasterizer",
        packed=True,
    ):
        self.device = device
        self.rasterization_fn = rasterization_fn
        self.sh_evaluation_mode = str(sh_evaluation_mode).lower()
        if self.sh_evaluation_mode not in {"rasterizer", "precompute_rgb"}:
            raise ValueError(
                "sh_evaluation_mode must be 'rasterizer' or 'precompute_rgb', "
                f"got {self.sh_evaluation_mode!r}."
            )
        self.packed = bool(packed)

    def background_tensor(self, background):
        if len(background) != 3:
            raise ValueError("background must contain exactly 3 RGB values.")
        return torch.tensor(background, dtype=torch.float32, device=self.device)

    def gaussian_tensor(self, tensor):
        tensor = tensor.to(self.device)
        return tensor if tensor.is_contiguous() else tensor.contiguous()

    @torch.no_grad()
    def render_rgb_tensor(self, gaussians, c2w, k, width, height, background, radius_clip=0.0):
        means, scales, quats, colors, opacities = [
            self.gaussian_tensor(item) for item in gaussians
        ]
        if not isinstance(c2w, torch.Tensor):
            c2w = torch.from_numpy(c2w).float().to(self.device)
        else:
            c2w = c2w.float().to(self.device)
        c2w = c2w.contiguous()
        if not isinstance(k, torch.Tensor):
            k = torch.from_numpy(k).float().to(self.device)
        else:
            k = k.float().to(self.device)
        k = k.contiguous()

        if not isinstance(background, torch.Tensor):
            background = self.background_tensor(background)
        background = background.to(self.device).view(-1).contiguous()

        viewmat = torch.linalg.inv(c2w)
        sh_degree = int(math.sqrt(colors.shape[-2]) - 1)
        if self.sh_evaluation_mode == "precompute_rgb":
            # gsplat's packed SH path first gathers [nnz, K, 3]. For SH3 and
            # ~8M visible Gaussians that is a new ~1.4 GiB allocation whose
            # slightly changing size fragments the Windows CUDA allocator.
            # Evaluate SH for all selected Gaussians once, then let the packed
            # path gather only [nnz, 3] RGB values.
            campos = torch.inverse(viewmat[None])[0, :3, 3]
            directions = means - campos
            colors = spherical_harmonics(sh_degree, directions, colors)
            colors = torch.clamp_min(colors + 0.5, 0.0)
            rasterizer_sh_degree = None
        else:
            rasterizer_sh_degree = sh_degree
        render_colors, _, _ = self.rasterization_fn(
            means,
            quats,
            scales,
            opacities,
            colors,
            viewmat[None],
            k[None],
            width,
            height,
            sh_degree=rasterizer_sh_degree,
            render_mode="RGB",
            backgrounds=background,
            radius_clip=radius_clip,
            packed=self.packed,
        )
        if render_colors.ndim == 4:
            return render_colors[0, ..., 0:3]
        return render_colors[..., 0:3]

    @torch.no_grad()
    def render_rgb(self, gaussians, c2w, k, width, height, background, radius_clip=0.0):
        rgb = self.render_rgb_tensor(
            gaussians,
            c2w,
            k,
            width,
            height,
            background,
            radius_clip=radius_clip,
        )
        return self.rgb_tensor_to_numpy(rgb)

    @staticmethod
    def rgb_tensor_to_numpy(rgb):
        return rgb.detach().cpu().numpy()

    @staticmethod
    def rgb_to_uint8(rgb):
        return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
