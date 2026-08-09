# LightAeroGaussian: Breaking the Scale Barrier in Large-Scale UAV Scene Reconstruction and Real-Time Rendering with 3D Gaussians

[Project Page](https://hyh-igsnrr.github.io/LightAeroGaussian/)

This repository contains the MatrixCity Aerial pipeline for **LightAeroGaussian**, a scalable framework for reconstructing and rendering ultra-large UAV scenes with 3D Gaussian Splatting (3DGS) on commodity GPUs.

LightAeroGaussian couples spatial partitioning with flight-strip-topology-guided and contribution-aware view assignment for consistent block-wise optimization, and further adopts an index-driven hierarchical representation to avoid redundant multi-scale storage, thereby supporting scalable streaming-based rendering within a bounded VRAM budget. In the paper, the complete system reconstructs a **25.3 km²** aerial scene from **51,632 images**, containing **261.38 million Gaussians**, and renders it on a single NVIDIA RTX 4090 (24 GB).

> The repository contains source code, configurations, camera routes, evaluation tools, and the paper overview/demo assets below. MatrixCity data, trained Gaussian models, and generated LoD files are not included.

## Overview and Demo

![Fig. 1: Breaking the scale barrier in Gaussian splatting for ultra-large aerial scenes](assets/figures/fig1.png)

**Fig. 1. Breaking the scale barrier in Gaussian splatting for ultra-large aerial scenes.** **a)** Overview of the reconstructed MatrixCity Aerial-Big scene covering ~25 km² from more than 50k images. **b)** A representative urban crop demonstrating preserved geometric and structural details. **c)** Peak VRAM usage with increasing scene scale. Existing methods quickly reach out-of-memory (OOM) limits, whereas our approach maintains bounded memory consumption and enables real-time rendering of ultra-large-scale scenes on a single RTX 4090 GPU (24 GB).

### Route Rendering Demo

[▶ Watch the original 960 × 540 MP4 demo](assets/videos/route2_sh3_tau1.2.mp4)

Route 2 rendering demo with SH3 and `tau = 1.2`.

## Method Overview

The pipeline has two stages:

1. **Scalable reconstruction.** The scene is spatially partitioned into core blocks. UAV stations are expanded along and across flight strips, and contribution-aware view filtering removes weak observations. Each block is then trained independently, clipped to its owned region, and assigned importance-based LoD indices.
2. **Streaming rendering.** Visible blocks are selected by view-frustum intersection. A screen-space error policy chooses a LoD for each block, and the required Gaussian indices are gathered and streamed to a bounded GPU cache for rendering with `gsplat`.

![Fig. 2: Overview of the LightAeroGaussian framework](assets/figures/fig2.png)

**Fig. 2. Overview of the LightAeroGaussian framework.** The proposed system decouples large-scale scene storage (resident in System RAM) from GPU-limited rendering resources through a two-stage pipeline. Stage 1 performs spatial core partitioning with flight-strip-topology-guided and contribution-aware view assignment and parallelizable block-wise Gaussian optimization, producing a global primitive pool organized by an explicit hierarchical LoD. Stage 2 enables real-time rendering via view-dependent querying, CW-SSE based analytical LoD selection, and asynchronous GPU streaming with LRU-based cache management, ensuring that rendering workload is bounded by the number of active primitives rather than the full scene size.

```text
MatrixCity aerial data
  -> preparation and station-aware partitioning
  -> flight-strip expansion and view filtering
  -> block-wise 3DGS training
  -> clipping and importance scoring
  -> index-driven LoD construction
  -> view-dependent selection, streaming, and rendering
```

## Paper Results

Selected results reported in `LightAeroGaussian-V7.1` are shown below.

| Scene scale | Images | Gaussians | Peak VRAM |
| --- | ---: | ---: | ---: |
| 0.25 km² | 716 | 2.535 M | 9.21 GB |
| 3.5 km² | 9,548 | 38.839 M | 15.20 GB |
| 25.3 km² | 51,632 | 261.380 M | 22.16 GB |

On the seven multi-altitude routes used in the paper, the system reported average frame rates between **50.35 and 124.07 FPS**. At the paper's practical LoD setting of `tau = 1.2`, it used an average of **3.137 M active Gaussians** and achieved **37.69 FPS** on the controlled quality-efficiency trajectory.

These values are paper results measured on the authors' data and hardware. Reproducing them requires the full dataset, trained blocks, and matching runtime settings.

## Repository Structure

| Path | Purpose |
| --- | --- |
| `core/` | Data preparation, partitioning, view assignment, clipping, LoD building, and route rendering |
| `realtime/` | Frustum selection, analytical LoD selection, streaming cache, and `gsplat` rendering |
| `lod/` | LoD index construction and the LightGaussian integration patch |
| `scripts/` | Command-line entry points, route generators, diagnostics, and evaluation scripts |
| `configs/` | Example paths, pipeline settings, viewer settings, and paper camera routes |
| `assets/` | Paper figures and the original Route 2 MP4 demo used by this README |
| `docs/` | Detailed workflow, data contracts, smoke tests, troubleshooting, and viewer documentation |
| `tests/` | Unit tests for rendering metrics, video modes, streaming assembly, and SH rendering |

## Requirements

- Python with a CUDA-compatible PyTorch installation
- NVIDIA GPU for training and realtime rendering
- A complete [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) checkout for block training
- A complete [LightGaussian](https://github.com/VITA-Group/LightGaussian) checkout for importance scoring
- MatrixCity Aerial-Big data and its camera transforms

Install the PyTorch build matching the local CUDA environment first, then install the pipeline dependencies:

```bash
python -m pip install -r requirements.txt
```

The external 3DGS and LightGaussian repositories may require their own dependencies and CUDA extensions.

## Path Configuration

Copy `configs/paths.yaml` to `configs/paths_local.yaml` and replace the placeholders:

```yaml
paths:
  matrixcity_root: <MATRIXCITY_ROOT>
  matrixcity_processed_root: <MATRIXCITY_PROCESSED_ROOT>
  data_root: <DATA_ROOT>
  gaussian_splatting_root: <GAUSSIAN_SPLATTING_ROOT>
  lightgaussian_root: <LIGHTGAUSSIAN_ROOT>
  lod_root: <LOD_ROOT>
```

`paths_local.yaml` is loaded automatically and should remain local. Pipeline configs refer to these values through expressions such as `${data_root}`.

## Quick Start

Run commands from the repository root.

### 1. Prepare and partition MatrixCity

```bash
python scripts/run_step.py -c configs/matrixcity_big_high_s2.yaml --step prepare
python scripts/run_step.py -c configs/matrixcity_big_high_s2.yaml --step partition
python scripts/run_step.py -c configs/matrixcity_big_high_s2.yaml --step view-assignment
python scripts/run_step.py -c configs/matrixcity_big_high_s2.yaml --step check-train-blocks
```

Optional visual checks are available through the `visualize-flight-paths` and `visualize-block-ranges` steps.

### 2. Train the 3DGS blocks

Run a short smoke test first:

```bash
python scripts/run_step.py -c configs/matrixcity_big_high_s2.yaml --step train-smoke
```

Preview or launch batch training:

```bash
python scripts/run_step.py -c configs/matrixcity_big_high_s2.yaml --step train-batch --limit 3 --dry-run
python scripts/run_step.py -c configs/matrixcity_big_high_s2.yaml --step train-batch
```

Training is performed by the external `gaussian-splatting/train.py`. Completed blocks are skipped unless forced.

### 3. Clip, score, and build LoD data

The repository includes subset configs that demonstrate these stages:

```bash
python scripts/run_step.py -c configs/clip_blocks_subset_10000.yaml --step clip-blocks
python scripts/run_step.py -c configs/importance_scoring_subset_10000_smoke.yaml --step importance-scoring
python scripts/run_step.py -c configs/build_lod_subset_10000.yaml --step build-lod
```

Before importance scoring, apply the files under `lod/lightgaussian_patch/` to a complete LightGaussian checkout as described in `docs/workflow.md`. For a full-scene run, copy the example configs and update their input and output roots.

### 4. Launch the viewer

For the included subset configuration:

```bash
python -u scripts/view_lod.py -c configs/view_lod_subset_10000.yaml
```

For the complete MatrixCity scene:

```bash
python -u scripts/view_lod.py -c configs/view_lod_big_city_v2.yaml
```

The viewer prints a local Viser URL, normally `http://localhost:8080`.

### 5. Render a camera route

```bash
python scripts/render_video.py -c configs/render_video_json.yaml
```

Route rendering exports frames, an MP4, and per-frame metrics. The reported `interactive_fps` includes LoD selection, Gaussian gathering, rasterization, and CUDA synchronization; image saving and video encoding are excluded.

## Main Outputs

| Stage | Typical output |
| --- | --- |
| Preparation | `transforms_train.json`, prepared images, and point cloud |
| Partitioning | `partition_station/` and block summaries |
| View assignment | Per-block COLMAP-style training folders |
| Block training | Per-block `point_cloud.ply` files |
| Clipping | Per-block `split_by_box.ply` files |
| Importance scoring | Per-block `imp_score.npz` files |
| LoD construction | `cluster_gaussians.dat`, `cluster_gaussians_info.json`, `lod_info.pt`, and block bounds |
| Route rendering | PNG frames, MP4 video, and `render_video_summary.json` |

## Reproducibility Notes

- Block optimization is delegated to an external 3DGS implementation; this repository prepares its inputs and orchestrates training.
- Importance scoring requires a complete LightGaussian checkout plus the supplied patch.
- Camera poses are read from the prepared MatrixCity transforms. This package writes COLMAP-style block inputs but does not provide a separate SfM or global pose-alignment pipeline.
- Full-scene processing requires substantial system RAM and disk space even when GPU memory is bounded by streaming.
- Start with `docs/smoke_test.md` before attempting the complete scene.

More detailed documentation:

- `docs/workflow.md`
- `docs/data_contract.md`
- `docs/view_lod.md`
- `docs/troubleshooting.md`

## Citation

If you use this code, please cite the LightAeroGaussian paper:

> Y. Huang, Q. Zhou, Z. Zhang, and R. Shi, “LightAeroGaussian: Breaking the Scale Barrier in Large-Scale UAV Scene Reconstruction and Real-Time Rendering with 3D Gaussians.”

The final BibTeX entry and publication link will be added after the paper record is publicly available.

## Acknowledgements

We gratefully acknowledge the [MatrixCity](https://github.com/city-super/MatrixCity) team for making the dataset publicly available. The large-scale experiments in this project use the MatrixCity Aerial-Big scene. Please follow the original dataset terms and cite the [MatrixCity paper](https://openaccess.thecvf.com/content/ICCV2023/html/Li_MatrixCity_A_Large-scale_City_Dataset_for_City-scale_Neural_Rendering_and_ICCV_2023_paper.html) when using these data.
