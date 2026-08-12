# Semantic Scaffold-GS

Anonymous release of the semantic Scaffold-GS training code used for anchor-level semantic embeddings with child refinement, strict multiview ownership supervision, and scaffold child-mask regularization.

This repository is code-only. Datasets, rendered images, logs, checkpoints, caches, and pretrained weights are intentionally excluded.

## Layout

```text
semantic/                 Core semantic training, rendering, evaluation, and export code
arguments/                Command-line parameter definitions inherited from the base GS code
scene/                    Dataset, camera, and Gaussian model code
gaussian_renderer/        Gaussian rendering entry points
utils/                    Shared training/rendering utilities
submodules/               CUDA rasterization and simple-knn extensions
scripts/                  Thin, dataset-agnostic command wrappers
docs/                     Training pipeline notes
```

Scene-specific preparation scripts and local experiment helpers are not included. Prepare masks and hierarchy files in the data format described below, then run the generic training entry.

## Environment

```bash
conda env create -f environment.yml
conda activate scaffold_gs
pip install -e submodules/diff-gaussian-rasterization
pip install -e submodules/simple-knn
```

## Required Inputs

The main semantic training entry expects:

- a scene directory readable by the base Gaussian Splatting data loader
- a trained base Scaffold-GS checkpoint directory
- a per-frame semantic mask root
- a flat semantic hierarchy JSON
- optionally, a precomputed multiview ownership cache

No dataset paths are hard-coded in this repository.
