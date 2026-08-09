# Realtime LoD Viewer

The realtime viewer streams LoD Gaussians from files produced by the
`build-lod` step and serves an interactive Viser page.

## Launch

Run from this pipeline directory:

```powershell
cd <PIPELINE_ROOT>
conda activate LightAeroGaussian
python -u scripts/view_lod.py -c configs/view_lod_subset_10000.yaml
```

For the full MatrixCity Big LoD scene:

```powershell
cd <PIPELINE_ROOT>
conda activate LightAeroGaussian
python -u scripts/view_lod.py -c configs/view_lod_big_city_v2.yaml
```

The viewer prints a URL such as:

```text
http://localhost:8080
```

Open that URL in a browser.

If using `conda run`, disable output capture so progress messages are visible:

```powershell
conda run --no-capture-output -n LightAeroGaussian python -u scripts/view_lod.py -c configs/view_lod_big_city_v2.yaml
```

## Required LoD Files

The configured `lod_root` must contain:

```text
cluster_gaussians.dat
cluster_gaussians_info.json
lod_info.pt
boxs_vertex.npy
centers.json
```

`paths_local.yaml` is used automatically when it exists next to `paths.yaml`.
For example, `view_lod_big_city_v2.yaml` resolves:

```yaml
lod_root: ${lod_root}/big_city_v2
```

## Memory Settings

For complete scenes, keep:

```yaml
copy_cluster_to_ram: false
runtime_sh_degree: 0
```

`copy_cluster_to_ram: true` copies the LoD feature table into system memory at
startup. On a full MatrixCity Big scene this can consume tens of GiB, and the
operating-system file cache can make total memory use appear much higher while
the `.dat` file is scanned.

For small subsets, `copy_cluster_to_ram: true` can improve responsiveness after
startup.

## Stream Cache

The viewer caches GPU tensors by `(block_id, lod_level)`. When the camera moves
slightly, blocks that remain visible and keep the same LoD are reused, while
only newly visible or changed-LoD blocks are loaded.

```yaml
async_preload: true
stream_cache:
  enabled: true
  mode: block
  max_gpu_cache_gb: 8.0
  keep_last_visible_frames: 2
  evict_after_frames: 10
  strict_budget: false
```

`max_gpu_cache_gb` is the target cache budget. Current-frame blocks are
protected, so `strict_budget: false` can temporarily exceed the target to avoid
dropping visible content. `keep_last_visible_frames` keeps recently visible
blocks warm during short camera reversals, while `evict_after_frames` removes
stale blocks during long sessions. With `async_preload: true`, the viewer keeps
the previous complete frame visible while missing blocks load in the background,
then swaps to the new complete frame when it is ready.

The debug timing line reports block hit/miss counts, Gaussian-level cache hit
rate, newly loaded Gaussians, cache size in GiB, and cat/split timings.

## Safe Full-Scene Debug Profile

If startup or first-frame rendering is too heavy, temporarily use:

```yaml
copy_cluster_to_ram: false
runtime_sh_degree: 0
fixed_lod_level: lod5
async_preload: false
profile: true
```

Then switch back to dynamic LoD and relax the fixed level when startup is stable.

## Common Issues

No console output:
Use `python -u` or `conda run --no-capture-output`; otherwise `conda run` may
buffer output until the process exits.

No visible blocks:
Check `camera_json`, `frustum_far`, `auto_frustum_far`, `fixed_lod_level`, and
whether `boxs_vertex.npy` matches the LoD data.

Port already in use:
Change the `port` value in the viewer YAML.
