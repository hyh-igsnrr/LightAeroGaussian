# Supplementary Submission Checklist

Use this checklist before packaging the code for anonymous review.

## Package Hygiene

- Remove `__pycache__`, `.pytest_cache`, temporary logs, and local `outputs`.
- Do not include MatrixCity data, trained 3DGS blocks, LoD binaries, or rendered
  videos unless the submission system explicitly allows those large artifacts.
- Keep only source code, configs, lightweight docs, and intentional tiny assets.

## Path And Identity Check

- Keep `configs/paths.yaml` with placeholder values and avoid packaging private
  `paths_local.yaml` files unless local paths have been anonymized.
- Use `${data_root}`, `${matrixcity_root}`, and similar variables in stage
  configs instead of repeating absolute paths.
- Check comments, docs, configs, and shell snippets for machine names, user
  names, private server names, or institution-specific paths.
- If the review stage is double blind, avoid repository links or metadata that
  reveal author identity.

## Reproducibility Check

- Confirm `requirements.txt` lists the pipeline-level Python
  dependencies.
- Confirm the README points to the smoke-test path.
- Run `check-train-blocks` on the prepared subset before packaging.
- Record any known GPU, disk, or external-project requirements in
  `docs/troubleshooting.md`.



