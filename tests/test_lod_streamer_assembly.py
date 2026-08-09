import sys
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from realtime.lod_streamer import LodStreamer, split_gaussian_tensor


class FakeScene:
    """Minimal CPU scene implementing the block-cache interface."""

    def __init__(self, cluster_gaussians, block_indices):
        self.cluster_gaussians = cluster_gaussians
        self.block_indices = {
            (int(block_id), str(lod_level)): tuple(indices)
            for (block_id, lod_level), indices in block_indices.items()
        }
        self.runtime_columns = None
        self.runtime_columns_applied = True
        self.source_feat_dim = int(cluster_gaussians.shape[1])
        self.runtime_feat_dim = self.source_feat_dim

    def block_lod_indices(self, block_id, lod_level):
        return torch.tensor(
            self.block_indices[(int(block_id), str(lod_level))],
            dtype=torch.long,
        )


def packed_gaussians(row_count, sh_degree):
    color_channels = (sh_degree + 1) ** 2
    feat_dim = 11 + 3 * color_channels
    values = torch.arange(row_count * feat_dim, dtype=torch.float32)
    return values.view(row_count, feat_dim)


def assert_gaussian_tuples_equal(test_case, actual, expected):
    test_case.assertEqual(len(actual), 5)
    test_case.assertEqual(len(expected), 5)
    for component_index, (actual_component, expected_component) in enumerate(
        zip(actual, expected)
    ):
        test_case.assertTrue(
            torch.equal(actual_component, expected_component),
            msg=f"Gaussian component {component_index} differs",
        )


class LodStreamerAssemblyTests(unittest.TestCase):
    def test_parse_stream_cache_defaults_to_legacy(self):
        parsed = LodStreamer.parse_stream_cache(None)

        self.assertEqual(parsed["mode"], "block")
        self.assertEqual(parsed["assembly_mode"], "legacy")
        self.assertIsNone(parsed["frame_buffer_capacity_gaussians"])
        self.assertEqual(parsed["frame_buffer_growth_chunk_gaussians"], 250_000)
        self.assertGreater(parsed["frame_buffer_growth_factor"], 1.0)

    def test_parse_stream_cache_rejects_invalid_values(self):
        invalid_configs = (
            ({"mode": "blocks"}, "stream_cache.mode"),
            ({"assembly_mode": "componentish"}, "assembly_mode"),
            ({"frame_buffer_capacity_gaussians": 0}, "capacity_gaussians"),
            ({"frame_buffer_growth_chunk_gaussians": 0}, "growth_chunk"),
            ({"frame_buffer_growth_factor": 1.0}, "growth_factor"),
            ({"frame_buffer_strict_capacity": True}, "strict_capacity"),
        )

        for config, message_pattern in invalid_configs:
            with self.subTest(config=config):
                with self.assertRaisesRegex(ValueError, message_pattern):
                    LodStreamer.parse_stream_cache(config)

    def test_legacy_and_persistent_outputs_match_in_selection_order_for_sh0_and_sh3(
        self,
    ):
        selected_rows = [7, 2, 5, 0, 4]
        block_indices = {
            (2, "1"): [7, 2],
            (1, "0"): [5, 0, 4],
        }

        for sh_degree in (0, 3):
            with self.subTest(sh_degree=sh_degree):
                packed = packed_gaussians(8, sh_degree)
                scene = FakeScene(packed, block_indices)
                legacy = LodStreamer(
                    scene,
                    device="cpu",
                    stream_cache={"assembly_mode": "legacy"},
                )
                persistent = LodStreamer(
                    scene,
                    device="cpu",
                    stream_cache={
                        "assembly_mode": "persistent_components",
                        "frame_buffer_capacity_gaussians": 8,
                        "frame_buffer_growth_chunk_gaussians": 1,
                    },
                )

                legacy_output, legacy_stats = legacy.gather_with_stats(
                    [2, 1], ["1", "0"]
                )
                persistent_output, persistent_stats = persistent.gather_with_stats(
                    [2, 1], ["1", "0"]
                )
                expected_packed = packed.index_select(
                    0, torch.tensor(selected_rows, dtype=torch.long)
                )
                expected = split_gaussian_tensor(expected_packed)

                assert_gaussian_tuples_equal(self, legacy_output, expected)
                assert_gaussian_tuples_equal(self, persistent_output, expected)
                assert_gaussian_tuples_equal(self, persistent_output, legacy_output)
                self.assertEqual(
                    persistent_output[3].shape,
                    (len(selected_rows), (sh_degree + 1) ** 2, 3),
                )
                self.assertEqual(legacy_stats["assembly_mode"], "legacy")
                self.assertEqual(
                    persistent_stats["assembly_mode"], "persistent_components"
                )

    def test_same_key_fast_path_returns_current_buffer_without_reassembly(self):
        scene = FakeScene(packed_gaussians(4, 3), {(0, "0"): [3, 1, 2]})
        streamer = LodStreamer(
            scene,
            device="cpu",
            stream_cache={
                "assembly_mode": "persistent_components",
                "frame_buffer_capacity_gaussians": 4,
                "frame_buffer_growth_chunk_gaussians": 1,
            },
        )

        first, first_stats = streamer.gather_with_stats([0], ["0"])
        second, second_stats = streamer.gather_with_stats([0], ["0"])

        self.assertIs(second, first)
        for first_component, second_component in zip(first, second):
            self.assertIs(second_component, first_component)
        self.assertTrue(first_stats["frame_buffer_grew"])
        self.assertTrue(second_stats["cache_hit"])
        self.assertFalse(second_stats["selection_changed"])
        self.assertTrue(second_stats["frame_reused"])
        self.assertEqual(second_stats["assembly_s"], 0.0)
        self.assertEqual(
            second_stats["frame_buffer_slot_id"], first_stats["frame_buffer_slot_id"]
        )
        self.assertEqual(second_stats["frame_buffer_generation"], 1)

    def test_persistent_buffer_reuses_capacity_then_grows(self):
        scene = FakeScene(
            packed_gaussians(12, 0),
            {
                (0, "0"): [0, 1, 2],
                (1, "0"): [3, 4, 5, 6],
                (2, "0"): [7, 8, 9, 10, 11],
            },
        )
        streamer = LodStreamer(
            scene,
            device="cpu",
            stream_cache={
                "assembly_mode": "persistent_components",
                "frame_buffer_capacity_gaussians": 4,
                "frame_buffer_growth_chunk_gaussians": 2,
                "frame_buffer_growth_factor": 1.5,
            },
        )

        first, first_stats = streamer.gather_with_stats([0], ["0"])
        second, second_stats = streamer.gather_with_stats([1], ["0"])
        third, third_stats = streamer.gather_with_stats([2], ["0"])

        self.assertTrue(first_stats["frame_buffer_grew"])
        self.assertEqual(first_stats["frame_buffer_capacity_gaussians"], 4)
        self.assertFalse(second_stats["frame_buffer_grew"])
        self.assertEqual(second_stats["frame_buffer_capacity_gaussians"], 4)
        self.assertEqual(first[0].data_ptr(), second[0].data_ptr())
        self.assertEqual(
            first_stats["frame_buffer_slot_id"], second_stats["frame_buffer_slot_id"]
        )
        self.assertEqual(second_stats["frame_buffer_generation"], 1)

        self.assertTrue(third_stats["frame_buffer_grew"])
        self.assertEqual(third_stats["frame_buffer_capacity_gaussians"], 6)
        self.assertNotEqual(second[0].data_ptr(), third[0].data_ptr())
        self.assertNotEqual(
            second_stats["frame_buffer_slot_id"], third_stats["frame_buffer_slot_id"]
        )
        self.assertEqual(third_stats["frame_buffer_generation"], 2)
        self.assertEqual(third_stats["frame_buffer_grow_count"], 2)

    def test_persistent_components_rejects_async_preload(self):
        scene = FakeScene(packed_gaussians(1, 0), {(0, "0"): [0]})

        with self.assertRaisesRegex(ValueError, "not compatible with async_preload"):
            LodStreamer(
                scene,
                device="cpu",
                async_preload=True,
                stream_cache={"assembly_mode": "persistent_components"},
            )

    def test_persistent_components_rejects_single_slot_preload_next(self):
        scene = FakeScene(packed_gaussians(1, 0), {(0, "0"): [0]})
        streamer = LodStreamer(
            scene,
            device="cpu",
            stream_cache={"assembly_mode": "persistent_components"},
        )

        with self.assertRaisesRegex(RuntimeError, "preload_next is not supported"):
            streamer.preload_next([0], ["0"])


if __name__ == "__main__":
    unittest.main()
