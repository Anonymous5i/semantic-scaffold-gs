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

## Main Training

Use the module entry point so the `semantic/` package imports stay clean:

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
  --semantic_weight 1.0 \
  --semantic_start_iteration 0 \
  --semantic_warmup 100 \
  --semantic_freeze_scaffold 1 \
  --semantic_child_refinement_enabled 1 \
  --semantic_child_refinement_start_iteration 3000 \
  --semantic_child_refinement_warmup 100 \
  --semantic_child_render_mode rendered_embedding_classification \
  --semantic_child_use_child_world_xyz 1 \
  --semantic_child_use_slot_index 1 \
  --ownership_multiview_enabled 1 \
  --ownership_multiview_start_iteration 3000 \
  --ownership_multiview_warmup 100 \
  --ownership_multiview_weight 0.2 \
  --ownership_multiview_max_views 64 \
  --ownership_multiview_obj_ratio_threshold 0.6 \
  --ownership_multiview_min_target_views 2 \
  --ownership_multiview_negative_enabled 1 \
  --ownership_multiview_negative_weight 0.05 \
  --ownership_multiview_negative_obj_ratio_threshold 0.05 \
  --semantic_scaffold_child_mask_enabled 1 \
  --semantic_scaffold_child_mask_start_iteration 3000 \
  --semantic_scaffold_child_mask_warmup 100 \
  --semantic_scaffold_child_mask_weight 0.1 \
  --semantic_scaffold_child_mask_max_objects 2 \
  --semantic_scaffold_pixel_alpha_weight_enabled 1 \
  --semantic_auxiliary_garbage_class_enabled 1 \
  --iterations 30000
```

Equivalent thin wrappers are provided in `scripts/`.

## Included Entrypoints

- `python -m semantic.train_semantic_ownership_child_refine`: final training pipeline
- `python -m semantic.evaluate_anchor_semantic_rendering`: semantic evaluation
- `python -m semantic.export_anchor_semantics`: export semantic predictions/features
- `python -m semantic.render_child_semantic_objects`: render object-level semantic outputs
- `python -m semantic.render_child_slot_semantic_objects`: render child-slot semantic outputs
- `python -m semantic.render_external_mask_anchor_subset`: render selected anchor subsets from external masks

See [docs/TRAINING_PIPELINE.md](docs/TRAINING_PIPELINE.md) for the concise pipeline description.
