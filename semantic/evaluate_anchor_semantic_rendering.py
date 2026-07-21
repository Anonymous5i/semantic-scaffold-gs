import json
import os
from argparse import ArgumentParser

import torch

from .anchor_semantic_rendering import evaluate_anchor_semantic_rendering
from .semantic_edit_utils import (
    load_camera_splits,
    load_gaussians_for_edit,
    load_semantic_head,
)
from .semantic_utils import MaskLabelProvider


def select_cameras(camera_splits, split_name, holdout=8, offset=0):
    if split_name == "test":
        return camera_splits["test"]
    if split_name == "train_subset":
        cameras = sorted(camera_splits["train"], key=lambda cam: cam.image_name)
        holdout = max(int(holdout), 1)
        offset = int(offset) % holdout
        return [cam for idx, cam in enumerate(cameras) if idx % holdout == offset]
    return camera_splits["train"]


def main():
    parser = ArgumentParser(description="Evaluate render-aware anchor semantic variants")
    parser.add_argument("-m", "--model_path", required=True, type=str)
    parser.add_argument("--use_best_model", action="store_true")
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "test", "train_subset"],
    )
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--max_visualizations", type=int, default=4)
    parser.add_argument("--train_subset_holdout", type=int, default=8)
    parser.add_argument("--train_subset_offset", type=int, default=0)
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
    background_name = semantic_payload.get(
        "synthetic_background_name",
        getattr(saved_args, "synthetic_background_name", "background"),
    )

    mask_root = getattr(saved_args, "mask_root", "")
    if not mask_root:
        raise ValueError("mask_root is missing from the saved training args.")

    label_provider = MaskLabelProvider(
        mask_root,
        class_names[:-1] if background_name in class_names else class_names,
        synthetic_background_name=background_name,
    )

    camera_splits = load_camera_splits(saved_args, dataset_args)
    cameras = select_cameras(
        camera_splits,
        args.split,
        holdout=args.train_subset_holdout,
        offset=args.train_subset_offset,
    )
    if not cameras:
        raise RuntimeError(f"No cameras available for split {args.split!r}.")

    output_dir = args.output_dir or os.path.join(
        args.model_path,
        f"eval_{args.split}_{semantic_payload.get('semantic_variant', 'anchor_semantic_rendering')}",
    )
    rgb_background = torch.tensor(
        [1, 1, 1] if getattr(saved_args, "white_background", False) else [0, 0, 0],
        dtype=torch.float32,
        device="cuda",
    )

    metrics = evaluate_anchor_semantic_rendering(
        cameras=cameras,
        gaussians=gaussians,
        semantic_model=semantic_model,
        pipe=pipe_args,
        label_provider=label_provider,
        class_names=class_names,
        background_name=background_name,
        alpha_threshold=float(getattr(saved_args, "semantic_alpha_threshold", 1e-4)),
        use_anchor_xyz=bool(semantic_payload.get("use_anchor_xyz", True)),
        output_dir=output_dir,
        max_visualizations=args.max_visualizations,
        save_anchor_predictions=True,
        rgb_background=rgb_background,
    )

    metrics_payload = {
        "semantic_variant": semantic_payload.get("semantic_variant", "unknown"),
        "render_aware_segmentation": semantic_payload.get(
            "render_aware_segmentation", True
        ),
        "embedding_rendering": semantic_payload.get("semantic_variant", "")
        == "anchor_semantic_embedding_rendering",
        "embedding_dim": int(semantic_payload.get("embedding_dim", 0)),
        "split": args.split,
        "metrics": metrics,
    }
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(json.dumps(metrics_payload, indent=2))


if __name__ == "__main__":
    main()
