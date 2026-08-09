# Troubleshooting

## `seele` Is Not The Primary Training Path

README section `4. Training` recommends external vanilla 3DGS or Block_GS.
`submodules/seele` is not required for the MatrixCity block training path used
here.

## MatrixCity Point Cloud Has No Normals

Vanilla 3DGS and related readers can expect `nx/ny/nz` fields in PLY files.
The station view-assignment conversion writes zero normals into
`sparse/0/points3D.ply`.

## Windows Symlink Behavior

`image_mode: "symlink"` first tries symbolic links. If Windows denies symlink
creation, the conversion tries hardlinks. Hardlinks look like normal files in
Explorer but do not duplicate file content.

## `pynvml` Warning

The PyTorch warning about deprecated `pynvml` is harmless for this workflow.

## Realtime Viewer Has No Console Output

When launching with `conda run`, pass `--no-capture-output` and use Python's
unbuffered mode:

```powershell
conda run --no-capture-output -n LightAeroGaussian python -u scripts/view_lod.py -c configs/view_lod_big_city_v2.yaml
```

Alternatively, activate the environment first and run `python -u` directly.

## Realtime Viewer Uses Too Much System Memory

For complete scenes, keep `copy_cluster_to_ram: false` in the viewer config.
Setting it to `true` copies the LoD feature table into RAM during startup; for a
large `cluster_gaussians.dat` file this can consume tens of GiB before the first
frame is rendered.

## Vanilla 3DGS Smoke Test Success

A successful 100-iteration smoke test writes:

```text
cameras.json
input.ply
point_cloud\iteration_100\point_cloud.ply
chkpnt100.pth
```

## LightGaussian Importance Scoring

`importance-scoring` runs a complete LightGaussian project. The config
`lightgaussian_root` must point to that project root, not to
`lod\lightgaussian_patch`.

Before running scoring, copy only these patch files into LightGaussian:

```text
lod\lightgaussian_patch\prune_finetune.py
lod\lightgaussian_patch\scene\dataset_readers.py
lod\lightgaussian_patch\scene\gaussian_model.py
```

Do not overwrite LightGaussian's `scene\__init__.py`.

If scoring fails with:

```text
ModuleNotFoundError: No module named 'utils'
```

then `lightgaussian_root` is not a complete LightGaussian checkout or the command
is running from the wrong project root.

If scoring fails with:

```text
ModuleNotFoundError: No module named 'icecream'
```

install the missing package in the active conda environment:

```powershell
pip install icecream
```

If scoring fails with:

```text
GaussianRasterizationSettings.__new__() got an unexpected keyword argument 'f_count'
```

the environment is using the wrong `diff_gaussian_rasterization` package.
Install LightGaussian's compressed rasterizer:

```powershell
Set-Location <LIGHTGAUSSIAN_ROOT>
git submodule update --init --recursive
pip uninstall diff-gaussian-rasterization -y
pip install .\submodules\compress-diff-gaussian-rasterization --no-build-isolation
```




