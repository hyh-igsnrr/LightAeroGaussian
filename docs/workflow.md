# Workflow

## Unified Config

Daily usage can use one config:

```text
configs\matrixcity_big_high_s2.yaml
```

Each stage is launched with:

```powershell
python scripts\run_step.py `
  -c configs\matrixcity_big_high_s2.yaml `
  --step <step-name>
```

## 1. Prepare MatrixCity

Use original MatrixCity block folders as pose input. If downsampled images
already exist, point `--image-root` to that image root and do not process images.

```powershell
python scripts\run_step.py `
  -c configs\matrixcity_big_high_s2.yaml `
  --step prepare
```

## 2. Visualize Flight Paths

```powershell
python scripts\run_step.py `
  -c configs\matrixcity_big_high_s2.yaml `
  --step visualize-flight-paths
```

## 3. Station-Aware Scene Partition

```powershell
python scripts\run_step.py `
  -c configs\matrixcity_big_high_s2.yaml `
  --step partition
```

## 4. Visualize Block Ranges

```powershell
python scripts\run_step.py `
  -c configs\matrixcity_big_high_s2.yaml `
  --step visualize-block-ranges
```

## 5. Convert To Train Blocks

```powershell
python scripts\run_step.py `
  -c configs\matrixcity_big_high_s2.yaml `
  --step view-assignment
```

## 6. Check Train Blocks

```powershell
python scripts\run_step.py `
  -c configs\matrixcity_big_high_s2.yaml `
  --step check-train-blocks
```

## 7. Vanilla 3DGS Smoke Train

Clone vanilla 3DGS separately:

```text
<GAUSSIAN_SPLATTING_ROOT>
```

Then run:

```powershell
python scripts\run_step.py `
  -c configs\matrixcity_big_high_s2.yaml `
  --step train-smoke
```

## 8. Batch Train Vanilla 3DGS Blocks

Preview commands without running:

```powershell
python scripts\run_step.py `
  -c configs\matrixcity_big_high_s2.yaml `
  --step train-batch `
  --limit 3 `
  --dry-run
```

Train the first three unfinished blocks:

```powershell
python scripts\run_step.py `
  -c configs\matrixcity_big_high_s2.yaml `
  --step train-batch `
  --limit 3
```

Train all unfinished blocks:

```powershell
python scripts\run_step.py `
  -c configs\matrixcity_big_high_s2.yaml `
  --step train-batch
```

Completed blocks are skipped when this file exists:

```text
train_outputs_3dgs\block_xxx\point_cloud\iteration_30000\point_cloud.ply
```

## 9. Clip Trained Blocks

After block-wise training, each model contains Gaussians learned from expanded
views and neighboring context. Clip each trained block back to the block-owned
region before merge or LoD construction.

The normal full-scene clip config should point to:

```text
train_blocks_root: <DATA_ROOT>/LightAero_MatrixCityBig_s2/train_blocks
train_outputs_root: <DATA_ROOT>/LightAero_MatrixCityBig_s2/train_outputs_3dgs
output_root: <DATA_ROOT>/LightAero_MatrixCityBig_s2/train_outputs_3dgs_clipped
```

Run:

```powershell
python scripts\run_step.py `
  -c <clip-config.yaml> `
  --step clip-blocks
```

Each clipped block writes:

```text
train_outputs_3dgs_clipped\block_xxx\split_by_box.ply
```

## 10. Inspect Clipped Blocks

Inspect clipped outputs before LoD. This step can optionally merge clipped PLYs,
draw block boxes, and write point-count logs.

Run:

```powershell
python scripts\run_step.py `
  -c <inspect-clipped-config.yaml> `
  --step inspect-clipped-blocks
```

Typical outputs:

```text
block_boxes.png
inspect_clipped_blocks_summary.json
block_xxx\inspect_log.json
```

For full-scene processing, keep merged PLY disabled unless there is enough disk
space.

## 11. LightGaussian Importance Scoring

LoD construction needs one importance score per clipped Gaussian:

```text
train_outputs_3dgs_clipped\block_xxx\imp_score.npz
```

The scoring step uses a complete LightGaussian checkout. Apply the patch files
from:

```text
lod\lightgaussian_patch
```

to the LightGaussian project:

```text
prune_finetune.py
scene\dataset_readers.py
scene\gaussian_model.py
```

Then run:

```powershell
python scripts\run_step.py `
  -c <importance-scoring-config.yaml> `
  --step importance-scoring
```

The config must point `lightgaussian_root` to the complete LightGaussian project,
not to the patch folder.

## 12. Build LoD Data

After every clipped block has both:

```text
split_by_box.ply
imp_score.npz
```

build LoD indices and final Gaussian data with the pipeline-local LoD tools under:

```text
lod
```

The LoD root is the clipped block folder:

```text
<DATA_ROOT>/LightAero_MatrixCityBig_s2/train_outputs_3dgs_clipped
```

The output should contain files such as:

```text
lod_info.pt
gs_pt
cluster_gaussians.dat
cluster_gaussians_info.json
```




