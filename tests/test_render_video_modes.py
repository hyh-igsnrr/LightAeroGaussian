import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.render_video import (
    finalize_two_pass_result,
    run_render_video_mode,
    validate_two_pass_alignment,
)


def frame(route_name="route", route_index=0, route_frame_index=0):
    return {
        "route_index": route_index,
        "route_name": route_name,
        "route_frame_index": route_frame_index,
        "status": "rendered",
        "output_path": f"run/images/{route_name}_{route_frame_index:06d}.png",
        "interactive_fps": 60.0,
    }


def summary(output_root, route_name="route", route_index=0):
    return {
        "output_root": str(output_root),
        "save_images": False,
        "routes": [{"name": route_name}],
        "frames": [frame(route_name, route_index)],
    }


class RenderModeOrchestrationTests(unittest.TestCase):
    def test_two_pass_reuses_one_runtime_and_orders_benchmark_before_images(self):
        config = {
            "summary_name": "benchmark.json",
            "capture_summary_name": "capture.json",
            "video": {"enabled": False},
        }
        runtime = object()
        benchmark_result = {"pass": "benchmark"}
        image_result = {"pass": "images"}

        with (
            patch(
                "core.render_video.create_render_runtime",
                return_value=runtime,
            ) as create_runtime,
            patch(
                "core.render_video.run_render_video",
                side_effect=[benchmark_result, image_result],
            ) as run_render,
            patch(
                "core.render_video.finalize_two_pass_result",
                return_value=benchmark_result,
            ) as finalize,
        ):
            result = run_render_video_mode(config, mode="two-pass")

        self.assertIs(result, benchmark_result)
        create_runtime.assert_called_once_with(config)
        self.assertEqual(run_render.call_count, 2)

        benchmark_call, image_call = run_render.call_args_list
        self.assertFalse(benchmark_call.args[0]["save_images"])
        self.assertFalse(benchmark_call.args[0]["video"]["enabled"])
        self.assertEqual(benchmark_call.args[0]["summary_name"], "benchmark.json")
        self.assertIs(benchmark_call.kwargs["runtime"], runtime)
        self.assertEqual(
            benchmark_call.kwargs["summary_metadata"]["pass_role"],
            "benchmark",
        )

        self.assertTrue(image_call.args[0]["save_images"])
        self.assertFalse(image_call.args[0]["video"]["enabled"])
        self.assertEqual(image_call.args[0]["summary_name"], "capture.json")
        self.assertIs(image_call.kwargs["runtime"], runtime)
        self.assertEqual(
            image_call.kwargs["summary_metadata"]["pass_role"],
            "images",
        )
        finalize.assert_called_once_with(benchmark_result, image_result, config)

    def test_two_pass_rejects_async_preload_before_initialization(self):
        config = {
            "async_preload": True,
            "summary_name": "benchmark.json",
            "capture_summary_name": "capture.json",
        }
        with patch("core.render_video.create_render_runtime") as create_runtime:
            with self.assertRaisesRegex(ValueError, "async_preload=true"):
                run_render_video_mode(config, mode="two-pass")
        create_runtime.assert_not_called()

    def test_omitting_mode_preserves_legacy_single_pass(self):
        config = {"save_images": True, "video": {"enabled": True}}
        expected = {"legacy": True}
        with patch(
            "core.render_video.run_render_video",
            return_value=expected,
        ) as run_render:
            result = run_render_video_mode(config)

        self.assertIs(result, expected)
        run_render.assert_called_once_with(config)

    def test_mode_can_be_selected_from_config(self):
        config = {
            "mode": "benchmark",
            "summary_name": "benchmark.json",
            "video": {"enabled": True},
        }
        with patch("core.render_video.run_render_video", return_value={}) as run_render:
            run_render_video_mode(config)

        benchmark_config = run_render.call_args.args[0]
        self.assertFalse(benchmark_config["save_images"])
        self.assertFalse(benchmark_config["video"]["enabled"])
        self.assertEqual(
            run_render.call_args.kwargs["summary_metadata"]["pass_role"],
            "benchmark",
        )

    def test_cli_mode_overrides_config_mode(self):
        config = {
            "mode": "images",
            "summary_name": "benchmark.json",
            "capture_summary_name": "capture.json",
            "video": {"enabled": True},
        }
        with patch("core.render_video.run_render_video", return_value={}) as run_render:
            run_render_video_mode(config, mode="benchmark")

        benchmark_config = run_render.call_args.args[0]
        self.assertFalse(benchmark_config["save_images"])
        self.assertEqual(benchmark_config["summary_name"], "benchmark.json")

    def test_images_mode_uses_separate_capture_summary(self):
        config = {
            "summary_name": "benchmark.json",
            "capture_summary_name": "capture.json",
            "video": {"enabled": True},
        }
        with patch("core.render_video.run_render_video", return_value={}) as run_render:
            run_render_video_mode(config, mode="images")

        image_config = run_render.call_args.args[0]
        self.assertTrue(image_config["save_images"])
        self.assertFalse(image_config["video"]["enabled"])
        self.assertEqual(image_config["summary_name"], "capture.json")
        self.assertFalse(
            run_render.call_args.kwargs["summary_metadata"]["timing_valid"]
        )


class TwoPassAlignmentTests(unittest.TestCase):
    def test_frame_mismatch_is_rejected(self):
        benchmark = summary("run")
        images = summary("run")
        images["frames"][0]["route_frame_index"] = 1

        with self.assertRaisesRegex(RuntimeError, "frame mismatch"):
            validate_two_pass_alignment(benchmark, images)

    def test_multiple_routes_align_independently(self):
        benchmark = [
            summary("run/r1", "r1", 0),
            summary("run/r2", "r2", 1),
        ]
        images = [
            summary("run/r1", "r1", 0),
            summary("run/r2", "r2", 1),
        ]

        validate_two_pass_alignment(benchmark, images)

    @patch(
        "core.render_video.export_video_from_frames",
        return_value={
            "video_path": "video.mp4",
            "video_image_source": "existing_images_from_prior_pass",
            "video_frame_count": 1,
        },
    )
    def test_final_summary_uses_benchmark_logs_and_two_pass_images(self, export_video):
        with tempfile.TemporaryDirectory() as temp_dir:
            benchmark = summary(temp_dir)
            images = summary(temp_dir)
            config = {
                "summary_name": "benchmark.json",
                "capture_summary_name": "capture.json",
                "video": {"enabled": True, "path": "video/output.mp4"},
            }

            result = finalize_two_pass_result(benchmark, images, config)

            self.assertIs(result, benchmark)
            export_video.assert_called_once_with(
                benchmark["frames"],
                benchmark["output_root"],
                config["video"],
                save_images=False,
            )
            written = json.loads(
                (Path(temp_dir) / "benchmark.json").read_text(encoding="utf-8")
            )
            self.assertFalse(written["save_images"])
            self.assertTrue(written["two_pass_completed"])
            self.assertTrue(written["image_pass_completed"])
            self.assertEqual(written["reported_performance_pass"], "benchmark")
            self.assertEqual(written["video_image_source"], "two_pass_image_pass")


if __name__ == "__main__":
    unittest.main()
