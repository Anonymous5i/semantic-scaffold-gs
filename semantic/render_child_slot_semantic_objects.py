import json
import os
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from render_child_semantic_objects import (
    compute_child_predictions,
    ensure_dir,
    render_class_rgb,
    save_json,
    select_cameras,
    slugify_label,
)
from .semantic_edit_utils import load_camera_splits, load_gaussians_for_edit, load_semantic_head


def main():
    parser = ArgumentParser(description="Render per-slot, per-object RGB results according to predicted child semantics.")
    parser.add_argument("-m", "--model_path", required=True, type=str)
    parser.add_argument("--use_best_model", action="store_true")
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--split", type=str, default="train", choices=["train", "test", "train_subset", "all"])
    parser.add_argument("--train_subset_holdout", type=int, default=8)
    parser.add_argument("--train_subset_offset", type=int, default=0)
    parser.add_argument("--max_views", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--child_refinement_scale", type=float, default=1.0)
    parser.add_argument("--chunk_size", type=int, default=8192)
    args = parser.parse_args()

    load_result = load_gaussians_for_edit(
        args.model_path,
        use_best_model=args.use_best_model,
        iteration=args.iteration,
    )
    gaussians = load_result["gaussians"]
    saved_args = load_result["saved_args"]
    dataset_args = load_result["dataset_args"]
    pipe_args = load_result["pipe_args"]

    semantic_model, semantic_payload = load_semantic_head(
        load_result["semantic_head_path"], feat_dim=gaussians.feat_dim
    )
    class_names = list(semantic_payload["class_names"])
    use_anchor_xyz = bool(semantic_payload.get("use_anchor_xyz", True))

    camera_splits = load_camera_splits(saved_args, dataset_args)
    cameras = select_cameras(
        camera_splits,
        args.split,
        holdout=args.train_subset_holdout,
        offset=args.train_subset_offset,
    )
    if args.max_views and int(args.max_views) > 0:
        cameras = cameras[: int(args.max_views)]
    if not cameras:
        raise RuntimeError(f"No cameras available for split {args.split!r}.")

    output_dir = args.output_dir
    if not output_dir:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_dir = os.path.join(
            args.model_path,
            f"child_semantic_slot_obj_renders_{args.split}_{timestamp}",
        )
    output_dir = ensure_dir(output_dir)

    background = torch.tensor(
        [1, 1, 1] if getattr(saved_args, "white_background", False) else [0, 0, 0],
        dtype=torch.float32,
        device="cuda",
    )

    prediction_maps = compute_child_predictions(
        gaussians,
        semantic_model,
        use_anchor_xyz=use_anchor_xyz,
        refinement_scale=float(args.child_refinement_scale),
        chunk_size=int(args.chunk_size),
    )
    child_label_map = prediction_maps["child_label_map"]
    child_confidence_map = prediction_maps["child_confidence_map"]
    child_margin_map = prediction_maps["child_margin_map"]
    n_offsets = int(gaussians.n_offsets)

    np.savez_compressed(
        output_dir / "child_semantic_predictions.npz",
        class_names=np.asarray(class_names),
        child_label_map=child_label_map.astype(np.int64, copy=False),
        child_confidence_map=child_confidence_map.astype(np.float32, copy=False),
        child_margin_map=child_margin_map.astype(np.float32, copy=False),
        anchor_labels=prediction_maps["anchor_labels"].astype(np.int64, copy=False),
        anchor_confidences=prediction_maps["anchor_confidences"].astype(np.float32, copy=False),
    )

    slot_summaries = []
    per_slot_root = ensure_dir(output_dir / "per_slot")
    for slot_idx in range(n_offsets):
        slot_dir = ensure_dir(per_slot_root / f"slot_{slot_idx:02d}")
        slot_mask = np.zeros_like(child_label_map, dtype=bool)
        slot_mask[:, slot_idx] = True
        slot_label_map = np.where(slot_mask, child_label_map, -1)
        class_summaries = []
        per_class_root = ensure_dir(slot_dir / "per_class")
        for class_idx, class_name in enumerate(class_names):
            class_dir = ensure_dir(per_class_root / f"{class_idx:02d}_{slugify_label(class_name)}")
            class_summary = render_class_rgb(
                cameras=cameras,
                gaussians=gaussians,
                pipe_args=pipe_args,
                background=background,
                child_label_map=slot_label_map,
                class_idx=class_idx,
                class_name=class_name,
                output_dir=class_dir,
            )
            mask = slot_label_map == class_idx
            class_summary["class_index"] = int(class_idx)
            class_summary["mean_child_confidence"] = float(child_confidence_map[mask].mean()) if np.any(mask) else 0.0
            class_summary["mean_child_margin"] = float(child_margin_map[mask].mean()) if np.any(mask) else 0.0
            class_summaries.append(class_summary)
        slot_summary = {
            "slot_index": int(slot_idx),
            "views": len(cameras),
            "class_summaries": class_summaries,
        }
        save_json(slot_dir / "summary.json", slot_summary)
        slot_summaries.append(slot_summary)

    summary = {
        "model_path": os.path.abspath(args.model_path),
        "weight_dir": os.path.abspath(str(load_result["weight_dir"])),
        "semantic_head_path": os.path.abspath(str(load_result["semantic_head_path"])),
        "output_dir": os.path.abspath(str(output_dir)),
        "split": args.split,
        "views": len(cameras),
        "class_names": class_names,
        "n_offsets": n_offsets,
        "child_refinement_scale": float(args.child_refinement_scale),
        "chunk_size": int(args.chunk_size),
        "slot_summaries": slot_summaries,
    }
    save_json(output_dir / "summary.json", summary)
    print(json.dumps({
        "output_dir": str(output_dir),
        "split": args.split,
        "views": len(cameras),
        "n_offsets": n_offsets,
    }, indent=2))


if __name__ == "__main__":
    main()
