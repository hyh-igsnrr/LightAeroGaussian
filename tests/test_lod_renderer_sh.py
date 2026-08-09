import sys
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from realtime.lod_renderer import LodRenderer


def small_gaussian_scene(device):
    """Return a deterministic SH3 scene with non-zero higher-order terms."""

    means = torch.tensor(
        [[0.0, 0.0, 3.0], [0.35, 0.10, 4.0], [-0.40, -0.15, 3.5]],
        dtype=torch.float32,
        device=device,
    )
    scales = torch.tensor(
        [[0.16, 0.14, 0.12], [0.18, 0.12, 0.15], [0.14, 0.17, 0.13]],
        dtype=torch.float32,
        device=device,
    )
    quats = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0]] * 3,
        dtype=torch.float32,
        device=device,
    )
    colors = torch.linspace(
        -0.20,
        0.25,
        steps=3 * 16 * 3,
        dtype=torch.float32,
        device=device,
    ).view(3, 16, 3)
    opacities = torch.tensor(
        [0.85, 0.65, 0.75], dtype=torch.float32, device=device
    )
    return means, scales, quats, colors, opacities


class RecordingRasterizer:
    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        width = int(args[7])
        height = int(args[8])
        rendered = torch.full(
            (1, height, width, 3),
            0.25,
            dtype=args[0].dtype,
            device=args[0].device,
        )
        return rendered, None, {}


class LodRendererShTests(unittest.TestCase):
    def test_rejects_invalid_sh_evaluation_mode(self):
        for mode in ("", "precompute", "renderer", None):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, "sh_evaluation_mode"):
                    LodRenderer(device="cpu", sh_evaluation_mode=mode)

    def test_passes_packed_and_rasterizer_sh_degree_to_backend(self):
        gaussians = (
            torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float32),
            torch.tensor([[0.1, 0.1, 0.1]], dtype=torch.float32),
            torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
            torch.tensor([[[0.2, 0.1, -0.1]]], dtype=torch.float32),
            torch.tensor([0.8], dtype=torch.float32),
        )
        c2w = torch.eye(4, dtype=torch.float32)
        intrinsics = torch.tensor(
            [[12.0, 0.0, 4.0], [0.0, 12.0, 3.0], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )

        for packed in (False, True):
            with self.subTest(packed=packed):
                rasterizer = RecordingRasterizer()
                renderer = LodRenderer(
                    device="cpu",
                    rasterization_fn=rasterizer,
                    sh_evaluation_mode="rasterizer",
                    packed=packed,
                )
                rgb = renderer.render_rgb_tensor(
                    gaussians,
                    c2w,
                    intrinsics,
                    width=8,
                    height=6,
                    background=[0.0, 0.0, 0.0],
                    radius_clip=0.125,
                )

                self.assertEqual(tuple(rgb.shape), (6, 8, 3))
                self.assertEqual(len(rasterizer.calls), 1)
                args, kwargs = rasterizer.calls[0]
                self.assertEqual(tuple(args[5].shape), (1, 4, 4))
                self.assertEqual(tuple(args[6].shape), (1, 3, 3))
                self.assertEqual(kwargs["sh_degree"], 0)
                self.assertEqual(kwargs["render_mode"], "RGB")
                self.assertEqual(kwargs["radius_clip"], 0.125)
                self.assertIs(kwargs["packed"], packed)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_precompute_rgb_matches_rasterizer_rgb_elementwise(self):
        device = torch.device("cuda")
        gaussians = small_gaussian_scene(device)
        c2w = torch.eye(4, dtype=torch.float32, device=device)
        intrinsics = torch.tensor(
            [[24.0, 0.0, 8.0], [0.0, 24.0, 6.0], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=device,
        )
        background = torch.tensor(
            [0.01, 0.02, 0.03], dtype=torch.float32, device=device
        )

        rasterizer_renderer = LodRenderer(
            device=device,
            sh_evaluation_mode="rasterizer",
            packed=True,
        )
        precompute_renderer = LodRenderer(
            device=device,
            sh_evaluation_mode="precompute_rgb",
            packed=True,
        )
        expected = rasterizer_renderer.render_rgb_tensor(
            gaussians,
            c2w,
            intrinsics,
            width=16,
            height=12,
            background=background,
        )
        actual = precompute_renderer.render_rgb_tensor(
            gaussians,
            c2w,
            intrinsics,
            width=16,
            height=12,
            background=background,
        )
        torch.cuda.synchronize(device)

        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
