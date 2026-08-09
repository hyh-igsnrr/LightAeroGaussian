# Code Map

This pipeline directory now owns a self-contained copy of the MatrixCity
pre-training pipeline under `core/`.

| Pipeline wrapper | Implementation |
| --- | --- |
| `scripts/prepare_matrixcity.py` | `core/prepare_matrixcity.py` |
| `scripts/visualize_flight_paths.py` | `core/visualize_flight_paths.py` |
| `scripts/scene_partition_station.py` | `core/station_partition.py` |
| `scripts/visualize_block_ranges.py` | `core/visualize_block_ranges.py` |
| `scripts/view_assignment_station.py` | `core/station_view_assignment.py` |
| `scripts/check_train_blocks.py` | `core/check_train_blocks.py` |
| `scripts/train_vanilla_3dgs_block.py` | External vanilla 3DGS `gaussian-splatting/train.py` |

The core files were copied from the verified working scripts under
`LightAeroGaussian/` and then adjusted to use pipeline-local imports.

Third-party code under `LightAeroGaussian/submodules/seele/` is not part of this pipeline.




