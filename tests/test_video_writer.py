import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from core.render_video import export_video_from_frames
from core.video_writer import frame_overlay_lines, validate_video_frame_images


def rendered_frame(path, route_frame_index):
    return {
        "status": "rendered",
        "route_name": "route",
        "route_frame_index": route_frame_index,
        "frame_index": route_frame_index,
        "output_path": str(path),
        "interactive_fps": 30.0,
        "interactive_fps_avg": 31.0,
    }


class VideoFrameValidationTests(unittest.TestCase):
    def test_overlay_does_not_include_vram(self):
        lines = frame_overlay_lines(
            {
                "frame_index": 7,
                "interactive_fps_avg": 31.0,
                "gaussian_count": 2_000_000,
                "lod_levels": [0, 1],
                "peak_reserved_gb": 12.5,
            }
        )

        self.assertEqual(
            lines,
            ["FPS: 31.00", "Frame: 7", "GS: 2.00M", "LoD: 0,1"],
        )

    def test_existing_images_are_reused_in_route_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first = root / "first.png"
            second = root / "second.png"
            Image.new("RGB", (8, 6), color=(10, 20, 30)).save(first)
            Image.new("RGB", (8, 6), color=(40, 50, 60)).save(second)

            frames, size = validate_video_frame_images(
                [rendered_frame(second, 2), rendered_frame(first, 1)]
            )

            self.assertEqual([frame["route_frame_index"] for frame in frames], [1, 2])
            self.assertEqual(size, (8, 6))

    def test_missing_prior_pass_image_has_two_pass_guidance(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "missing.png"
            with self.assertRaisesRegex(FileNotFoundError, "--mode two-pass"):
                validate_video_frame_images([rendered_frame(missing, 0)])

    def test_unreadable_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            broken = Path(temp_dir) / "broken.png"
            broken.write_bytes(b"not a png")
            with self.assertRaisesRegex(ValueError, "unreadable image"):
                validate_video_frame_images([rendered_frame(broken, 0)])

    def test_mismatched_image_size_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first = root / "first.png"
            second = root / "second.png"
            Image.new("RGB", (8, 6)).save(first)
            Image.new("RGB", (9, 6)).save(second)
            with self.assertRaisesRegex(ValueError, "consistent image size"):
                validate_video_frame_images(
                    [rendered_frame(first, 0), rendered_frame(second, 1)]
                )


class TwoPassVideoExportTests(unittest.TestCase):
    @patch("core.render_video.write_video", return_value="video.mp4")
    def test_metrics_only_pass_still_calls_video_writer(self, write_video_mock):
        frames = [rendered_frame("existing.png", 0)]
        result = export_video_from_frames(
            frames,
            Path("run"),
            {
                "path": "video/output.mp4",
                "video_fps": 40,
                "overlay": True,
                "fps_field": "interactive_fps_avg",
            },
            save_images=False,
        )

        write_video_mock.assert_called_once_with(
            frames,
            Path("run/video/output.mp4"),
            video_fps=40,
            overlay=True,
            fps_field="interactive_fps_avg",
        )
        self.assertEqual(result["video_path"], "video.mp4")
        self.assertEqual(result["video_image_source"], "existing_images_from_prior_pass")
        self.assertEqual(result["video_frame_count"], 1)


if __name__ == "__main__":
    unittest.main()
