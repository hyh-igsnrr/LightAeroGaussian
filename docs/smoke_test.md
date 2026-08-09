# Smoke Test Path

This path is intended for reviewers or maintainers who want to verify the code
without running the full MatrixCity Big experiment. It assumes a small subset of
MatrixCity frames/blocks has been prepared locally and the global path values in
`configs/paths_local.yaml` have been set. If `paths_local.yaml` exists next to
`paths.yaml`, it is used automatically.

## 0. Environment

Install PyTorch for the local CUDA version first, then install the package-level
dependencies:

```powershell
pip install -r requirements.txt
```

Install the external project dependencies separately:

```text
<GAUSSIAN_SPLATTING_ROOT>
<LIGHTGAUSSIAN_ROOT>
```

The realtime viewer additionally needs a working `gsplat` install and a CUDA
device for normal use.

## 1. Prepare And Partition

```powershell
python scripts/run_step.py `
  -c configs/matrixcity_big_high_s2.yaml `
  --step prepare

python scripts/run_step.py `
  -c configs/matrixcity_big_high_s2.yaml `
  --step partition

python scripts/run_step.py `
  -c configs/matrixcity_big_high_s2.yaml `
  --step view-assignment

python scripts/run_step.py `
  -c configs/matrixcity_big_high_s2.yaml `
  --step check-train-blocks
```

Expected output:

```text
<DATA_ROOT>/LightAero_MatrixCityBig_s2/transforms_train.json
<DATA_ROOT>/LightAero_MatrixCityBig_s2/partition_station/block_*
<DATA_ROOT>/LightAero_MatrixCityBig_s2/train_blocks/block_*
<DATA_ROOT>/LightAero_MatrixCityBig_s2/train_blocks/check_report.json
```

## 2. Short 3DGS Training

Run a 100-iteration vanilla 3DGS smoke job:

```powershell
python scripts/run_step.py `
  -c configs/matrixcity_big_high_s2.yaml `
  --step train-smoke
```

Expected output:

```text
<DATA_ROOT>/LightAero_MatrixCityBig_s2/train_outputs_3dgs/<block>_test/point_cloud/iteration_100/point_cloud.ply
```

## 3. Clip, Score, And Build LoD

Use the subset configs when a small subset has already been trained:

```powershell
python scripts/run_step.py `
  -c configs/clip_blocks_subset_10000.yaml `
  --step clip-blocks

python scripts/run_step.py `
  -c configs/inspect_clipped_blocks_subset_10000.yaml `
  --step inspect-clipped-blocks

python scripts/run_step.py `
  -c configs/importance_scoring_subset_10000_smoke.yaml `
  --step importance-scoring

python scripts/run_step.py `
  -c configs/build_lod_subset_10000.yaml `
  --step build-lod
```

Expected LoD files:

```text
cluster_gaussians.dat
cluster_gaussians_info.json
lod_info.pt
boxs_vertex.npy
centers.json
```

## 4. Render Or View

Offline render a camera route:

```powershell
python scripts/run_step.py `
  -c configs/render_video_subset_10000_json.yaml `
  --step render-video
```

Realtime viewer:

```powershell
python scripts/view_lod.py `
  -c configs/view_lod_subset_10000.yaml
```

Open the printed localhost URL in a browser. If no blocks are visible, check
`camera_json`, `frustum_far`, and `fixed_lod_level` in the viewer config.
See `docs/view_lod.md` for full-scene memory and launch notes.



