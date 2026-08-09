# Pipeline MatrixCity LoD

This folder keeps the LoD-related pieces used by the MatrixCity pipeline.

## Local LoD Tools

These modules are owned by this pipeline directory and do not import the original
`LightAeroGaussian` package:

- `build_lod.py`
- `build_lod_by_percent.py`
- `build_index_of_lod.py`
- `convert_to_pt.py`
- `read_ply.py`
- `prepare_gs.py`
- `tool.py`

They consume clipped block results such as `split_by_box.ply` and
`imp_score.npz`, then produce LoD indices and the final `.pt`/streaming data.

## LightGaussian Patch

`lightgaussian_patch/` contains files copied from the original
LightAeroGaussian LoD patch for LightGaussian. It is not a complete runnable
LightGaussian project. Copy only these patch files into a complete
LightGaussian checkout before running importance scoring:

- `prune_finetune.py`
- `scene/dataset_readers.py`
- `scene/gaussian_model.py`

The `importance_scoring` pipeline step expects `lightgaussian_root` to point to
that complete LightGaussian project, not to this patch folder.




