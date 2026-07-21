import json
import os
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torchvision

from .anchor_semantic_rendering import (
    classify_local_child_semantic_features,
    compose_horizontal_panel,
    compute_local_child_semantic_refinement,
    tensor_to_rgb_image,
)
from gaussian_renderer import prefilter_voxel, render
from .semantic_edit_utils import (
    load_camera_splits,
    load_gaussians_for_edit,
    load_semantic_head,
    predict_anchor_semantics,
)


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def slugify_label(label_name):
    safe = "".join(ch if ch.isalnum() else "_" for ch in str(label_name).strip())
    safe = "_".join(part for part in safe.split("_") if part)
    return safe.lower() or "unnamed"


def select_cameras(camera_splits, split_name, holdout=8, offset=0):
    if split_name == "test":
        return list(camera_splits["test"])
    if split_name == "train_subset":
        cameras = sorted(camera_splits["train"], key=lambda cam: cam.image_name)
        holdout = max(int(holdout), 1)
        offset = int(offset) % holdout
        return [cam for idx, cam in enumerate(cameras) if idx % holdout == offset]
    if split_name == "all":
        merged = {}
        for camera in list(camera_splits["train"]) + list(camera_splits["test"]):
            merged[camera.image_name] = camera
        return [merged[name] for name in sorted(merged.keys())]
    return list(camera_splits["train"])


def tensor_gray_to_rgb_image(gray_tensor):
    if gray_tensor.ndim == 2:
        gray_tensor = gray_tensor.unsqueeze(0)
    gray_tensor = gray_tensor.detach().clamp(0.0, 1.0)
    if gray_tensor.shape[0] == 1:
        gray_tensor = gray_tensor.repeat(3, 1, 1)
    return tensor_to_rgb_image(gray_tensor)


def compute_child_predictions(
    gaussians,
    semantic_model,
    use_anchor_xyz,
    refinement_scale=1.0,
    chunk_size=8192,
):
    with torch.no_grad():
        anchor_result = predict_anchor_semantics(
            gaussians, semantic_model, use_anchor_xyz=use_anchor_xyz
        )
        anchor_probs = anchor_result["probs"]
        anchor_labels = anchor_probs.argmax(dim=1)
        anchor_confidences = anchor_probs.amax(dim=1)

        num_anchors = int(gaussians.get_anchor.shape[0])
        n_offsets = int(gaussians.n_offsets)
        device = gaussians.get_anchor.device
        chunk_size = max(int(chunk_size), 1)

        child_label_map = np.full((num_anchors, n_offsets), -1, dtype=np.int64)
        child_confidence_map = np.zeros((num_anchors, n_offsets), dtype=np.float32)
        child_margin_map = np.zeros((num_anchors, n_offsets), dtype=np.float32)

        if not bool(getattr(semantic_model, "uses_embedding_rendering", False)):
            repeated_labels = (
                anchor_labels[:, None]
                .expand(-1, n_offsets)
                .detach()
                .cpu()
                .numpy()
                .astype(np.int64, copy=False)
            )
            repeated_conf = (
                anchor_confidences[:, None]
                .expand(-1, n_offsets)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )
            child_label_map[:] = repeated_labels
            child_confidence_map[:] = repeated_conf
            child_margin_map[:] = repeated_conf
            return {
                "anchor_labels": anchor_labels.detach().cpu().numpy().astype(np.int64, copy=False),
                "anchor_confidences": anchor_confidences.detach().cpu().numpy().astype(np.float32, copy=False),
                "child_label_map": child_label_map,
                "child_confidence_map": child_confidence_map,
                "child_margin_map": child_margin_map,
            }

        for start in range(0, num_anchors, chunk_size):
            end = min(start + chunk_size, num_anchors)
            visible_mask = torch.zeros((num_anchors,), dtype=torch.bool, device=device)
            visible_mask[start:end] = True

            child_refinement_pkg = compute_local_child_semantic_refinement(
                gaussians,
                semantic_model,
                anchor_result,
                visible_mask=visible_mask,
                refinement_scale=float(refinement_scale),
                detach_offsets=True,
                detach_scaling=True,
                detach_anchor_context=False,
            )
            if child_refinement_pkg is not None:
                local_child_feat = child_refinement_pkg["child_semantic_feat"]
            else:
                local_anchor_embeddings = anchor_result["embeddings"][visible_mask]
                local_child_feat = local_anchor_embeddings.unsqueeze(1).expand(
                    -1, gaussians.n_offsets, -1
                )

            child_classifier_result = classify_local_child_semantic_features(
                semantic_model,
                local_child_feat,
            )
            local_probs = child_classifier_result["probs"]
            local_labels = local_probs.argmax(dim=-1)
            local_conf = local_probs.amax(dim=-1)
            local_top2 = torch.topk(local_probs, k=min(2, local_probs.shape[-1]), dim=-1).values
            local_margins = (
                local_top2[..., 0] - local_top2[..., 1]
                if local_top2.shape[-1] == 2
                else local_top2[..., 0]
            )

            sl = slice(start, end)
            child_label_map[sl] = local_labels.detach().cpu().numpy().astype(np.int64, copy=False)
            child_confidence_map[sl] = (
                local_conf.detach().cpu().numpy().astype(np.float32, copy=False)
            )
            child_margin_map[sl] = (
                local_margins.detach().cpu().numpy().astype(np.float32, copy=False)
            )

    return {
        "anchor_labels": anchor_labels.detach().cpu().numpy().astype(np.int64, copy=False),
        "anchor_confidences": anchor_confidences.detach().cpu().numpy().astype(np.float32, copy=False),
        "child_label_map": child_label_map,
        "child_confidence_map": child_confidence_map,
        "child_margin_map": child_margin_map,
    }


def render_class_rgb(
    cameras,
    gaussians,
    pipe_args,
    background,
    child_label_map,
    class_idx,
    class_name,
    output_dir,
):
    output_dir = ensure_dir(output_dir)
    render_dir = ensure_dir(output_dir / "renders")
    gt_dir = ensure_dir(output_dir / "gt")
    panel_dir = ensure_dir(output_dir / "panels")

    class_keep_map = child_label_map == int(class_idx)
    selected_child_count = int(np.count_nonzero(class_keep_map))
    selected_anchor_count = int(np.count_nonzero(np.any(class_keep_map, axis=1)))
    if selected_child_count == 0:
        summary = {
            "class_name": class_name,
            "selected_child_count": 0,
            "selected_anchor_count": 0,
            "views": 0,
        }
        save_json(output_dir / "summary.json", summary)
        return summary

    child_edit_gate = torch.as_tensor(
        (~class_keep_map).astype(np.float32, copy=False),
        dtype=torch.float32,
        device="cuda",
    )

    per_view = []
    with torch.no_grad():
        for idx, camera in enumerate(cameras):
            visible_mask = prefilter_voxel(camera, gaussians, pipe_args, background)
            render_pkg = render(
                camera,
                gaussians,
                pipe_args,
                background,
                visible_mask=visible_mask,
                child_edit_gate=child_edit_gate,
                child_edit_gate_mode="hard",
                child_edit_gate_threshold=0.5,
            )
            rendering = render_pkg["render"]
            gt = camera.original_image[0:3, :, :]
            file_name = f"{idx:05d}_{camera.image_name}.png"

            torchvision.utils.save_image(rendering, render_dir / file_name)
            torchvision.utils.save_image(gt, gt_dir / file_name)

            panel = compose_horizontal_panel(
                [
                    tensor_to_rgb_image(rendering),
                    tensor_to_rgb_image(gt),
                ]
            )
            panel.save(panel_dir / file_name)

            per_view.append(
                {
                    "image_name": str(camera.image_name),
                    "render_mean": float(rendering.mean().item()),
                    "render_max": float(rendering.max().item()),
                }
            )

    summary = {
        "class_name": class_name,
        "selected_child_count": selected_child_count,
        "selected_anchor_count": selected_anchor_count,
        "views": len(cameras),
        "per_view": per_view,
    }
    save_json(output_dir / "summary.json", summary)
    return summary


def main():
    parser = ArgumentParser(
        description="Render per-object RGB results according to predicted child semantics."
    )
    parser.add_argument("-m", "--model_path", required=True, type=str)
    parser.add_argument("--use_best_model", action="store_true")
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "test", "train_subset", "all"],
    )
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
            f"child_semantic_obj_renders_{args.split}_{timestamp}",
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

    child_label_counts = np.bincount(
        child_label_map.reshape(-1).astype(np.int64),
        minlength=len(class_names),
    )
    anchor_label_counts = np.bincount(
        prediction_maps["anchor_labels"].astype(np.int64),
        minlength=len(class_names),
    )

    np.savez_compressed(
        output_dir / "child_semantic_predictions.npz",
        class_names=np.asarray(class_names),
        child_label_map=child_label_map.astype(np.int64, copy=False),
        child_confidence_map=child_confidence_map.astype(np.float32, copy=False),
        child_margin_map=child_margin_map.astype(np.float32, copy=False),
        anchor_labels=prediction_maps["anchor_labels"].astype(np.int64, copy=False),
        anchor_confidences=prediction_maps["anchor_confidences"].astype(np.float32, copy=False),
    )

    class_summaries = []
    per_class_root = ensure_dir(output_dir / "per_class")
    for class_idx, class_name in enumerate(class_names):
        class_dir = ensure_dir(per_class_root / f"{class_idx:02d}_{slugify_label(class_name)}")
        class_summary = render_class_rgb(
            cameras=cameras,
            gaussians=gaussians,
            pipe_args=pipe_args,
            background=background,
            child_label_map=child_label_map,
            class_idx=class_idx,
            class_name=class_name,
            output_dir=class_dir,
        )
        class_summary["class_index"] = int(class_idx)
        class_summary["anchor_label_count"] = int(anchor_label_counts[class_idx])
        class_summary["child_label_count"] = int(child_label_counts[class_idx])
        class_summary["mean_child_confidence"] = float(
            child_confidence_map[child_label_map == class_idx].mean()
        ) if np.any(child_label_map == class_idx) else 0.0
        class_summary["mean_child_margin"] = float(
            child_margin_map[child_label_map == class_idx].mean()
        ) if np.any(child_label_map == class_idx) else 0.0
        class_summaries.append(class_summary)

    summary = {
        "model_path": os.path.abspath(args.model_path),
        "weight_dir": os.path.abspath(str(load_result["weight_dir"])),
        "semantic_head_path": os.path.abspath(str(load_result["semantic_head_path"])),
        "output_dir": os.path.abspath(str(output_dir)),
        "split": args.split,
        "views": len(cameras),
        "class_names": class_names,
        "child_refinement_scale": float(args.child_refinement_scale),
        "chunk_size": int(args.chunk_size),
        "class_summaries": class_summaries,
    }
    save_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
