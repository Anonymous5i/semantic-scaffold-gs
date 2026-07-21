# Training Pipeline

This repository keeps the core code needed to train the semantic Scaffold-GS pipeline. It excludes scene-specific preparation scripts, local experiment backups, rendered overlays, checkpoints, logs, and generated caches.

## Core Method

The final training path is implemented by:

- `semantic/train_semantic_ownership_child_refine.py`
- `semantic/train_semantic_child_refine.py`
- `semantic/anchor_semantic_rendering.py`
- `semantic/semantic_utils.py`
- `semantic/semantic_edit_utils.py`

The method trains anchor semantic embeddings, enables child refinement after a warmup phase, adds strict multiview child ownership supervision, and regularizes child assignments with scaffold-style mask losses.

## Dependency Surface

The semantic code depends on the included base modules:

- `arguments`
- `scene`
- `gaussian_renderer`
- `utils`
- `submodules/diff-gaussian-rasterization`
- `submodules/simple-knn`

These are included so the project remains trainable without requiring local backup folders.

## Expected Data

Prepare these resources outside the repository:

- scene images and camera data readable by the base GS loader
- a trained base Scaffold-GS checkpoint directory
- per-frame semantic masks
- a flat hierarchy JSON mapping class/object names to labels
- optionally, a multiview ownership cache

Scene-specific conversion scripts are intentionally omitted. Any dataset can be used if it is converted into the expected mask and hierarchy format.

## Main Schedule

The representative final schedule is:

- anchor semantic phase: iterations `[0, 3000)`
- child refinement phase: iterations `[3000, 30000]`
- strict multiview child labels enabled at iteration `3000`
- scaffold child-mask loss enabled at iteration `3000`

## Generic Command

```bash
CUDA_VISIBLE_DEVICES=0 python -m semantic.train_semantic_ownership_child_refine \
  -s /path/to/scene \
  -m /path/to/output \
  --scaffold_checkpoint_dir /path/to/base_scaffold_output \
  --scaffold_iteration 30000 \
  --mask_root /path/to/masks \
  --mask_format per_class_dirs \
  --hierarchy_path /path/to/hierarchy.json \
  --semantic_variant anchor_semantic_embedding_rendering \
  --semantic_embedding_dim 16 \
  --semantic_anchor_feature_dim 16 \
  --semantic_child_refinement_enabled 1 \
  --semantic_child_refinement_start_iteration 3000 \
  --semantic_child_render_mode rendered_embedding_classification \
  --ownership_multiview_enabled 1 \
  --ownership_multiview_start_iteration 3000 \
  --ownership_multiview_weight 0.2 \
  --ownership_multiview_negative_enabled 1 \
  --ownership_multiview_negative_weight 0.05 \
  --semantic_scaffold_child_mask_enabled 1 \
  --semantic_scaffold_child_mask_start_iteration 3000 \
  --semantic_scaffold_child_mask_weight 0.1 \
  --semantic_auxiliary_garbage_class_enabled 1 \
  --iterations 30000
```

The same entry can be called through:

```bash
bash scripts/train_semantic.sh [same arguments...]
```

## What Is Not Included

The public code intentionally avoids:

- local absolute paths
- usernames, machine names, and private account names
- scene-specific one-off preparation scripts
- rendered figures, overlays, masks, or videos
- trained checkpoints and intermediate caches
- local experiment logs
