# Data Contract

## Prepared Scene

Root:

```text
<DATA_ROOT>/LightAero_MatrixCityBig_s2
```

Expected files:

```text
transforms_train.json
transforms_test.json
intrinsic.json
intrinsic_original.json
matrixcity_prepare_summary.json
```

## Station Partition Block

Example:

```text
partition_station\block_003_r003_c000
```

Expected files:

```text
transforms_train.json
transforms_test.json
points3d.ply
stations.npy
block_info.json
```

Concepts:

- `image`: one frame in `transforms_train.json`.
- `station`: one unique camera center `(x, y, z)`, often with multiple images.
- `strip`: one flight line inside one height layer.
- `core_block_range`: original XY grid range.
- `selected_station_range`: selected station bounding box after strip expansion.
- `expanded_block_range`: union of core block range and selected station range.
- `pointcloud_range`: expanded block range plus point cloud padding.

## Train Block

Example:

```text
train_blocks\block_003_r003_c000
```

Expected files:

```text
images\
sparse\0\cameras.txt
sparse\0\images.txt
sparse\0\points3D.ply
sparse\0\points3D.txt
transforms_train.json
transforms_test.json
block_info.json
```

`points3D.ply` must contain:

```text
x, y, z, nx, ny, nz, red, green, blue
```

The normal fields are written as zeros when MatrixCity point clouds do not
provide normals.





