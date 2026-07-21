import json
import os
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import torchvision
from tqdm import tqdm

from gaussian_renderer import prefilter_voxel, rasterize_exact_child_contributions, render
from .semantic_edit_utils import (
    load_camera_splits,
    load_child_edit_gate_tensor,
    load_gaussians_for_edit,
    subset_gaussians_inplace,
)
from train_semantic_ownership import FrameMaskProvider
from utils.general_utils import safe_state


def render_views(
    output_dir,
    cameras,
    gaussians,
    pipe_args,
    background,
    max_views=0,
    child_edit_gate=None,
    child_edit_gate_mode="soft",
    child_edit_gate_threshold=0.5,
):
    output_dir = Path(output_dir)
    render_dir = output_dir / "renders"
    gt_dir = output_dir / "gt"
    render_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    if max_views and max_views > 0:
        cameras = cameras[: int(max_views)]

    for idx, camera in enumerate(tqdm(cameras, desc=f"Render {output_dir.name}")):
        visible_mask = prefilter_voxel(camera, gaussians, pipe_args, background)
        render_pkg = render(
            camera,
            gaussians,
            pipe_args,
            background,
            visible_mask=visible_mask,
            child_edit_gate=child_edit_gate,
            child_edit_gate_mode=child_edit_gate_mode,
            child_edit_gate_threshold=child_edit_gate_threshold,
        )
        rendering = render_pkg["render"]
        gt = camera.original_image[0:3, :, :]
        file_name = f"{idx:05d}_{camera.image_name}.png"
        torchvision.utils.save_image(rendering, render_dir / file_name)
        torchvision.utils.save_image(gt, gt_dir / file_name)


def collect_cameras(camera_splits, camera_split):
    if camera_split == "train":
        return list(camera_splits["train"])
    if camera_split == "test":
        return list(camera_splits["test"])
    return list(camera_splits["train"]) + list(camera_splits["test"])


def main():
    parser = ArgumentParser(
        description="Render only the anchors that are strongly supported by an arbitrary external binary mask."
    )
    parser.add_argument("-m", "--model_path", required=True, type=str)
    parser.add_argument("--use_best_model", action="store_true")
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--mask_root", required=True, type=str)
    parser.add_argument("--mask_name", required=True, type=str)
    parser.add_argument("--veto_mask_root", type=str, default="")
    parser.add_argument("--veto_mask_name", type=str, default="")
    parser.add_argument("--min_target_vs_veto_ratio", type=float, default=0.0)
    parser.add_argument("--max_veto_views", type=int, default=-1)
    parser.add_argument("--camera_split", type=str, default="train", choices=["train", "test", "all"])
    parser.add_argument("--max_views", type=int, default=0)
    parser.add_argument("--min_child_ratio", type=float, default=0.5)
    parser.add_argument("--min_child_views", type=int, default=2)
    parser.add_argument("--child_gate_npz", type=str, default="")
    parser.add_argument("--child_gate_key", type=str, default="suggested_edit_gate")
    parser.add_argument("--child_gate_mode", type=str, default="hard", choices=["hard", "soft"])
    parser.add_argument("--child_gate_threshold", type=float, default=0.5)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    safe_state(args.quiet)

    load_result = load_gaussians_for_edit(
        args.model_path,
        use_best_model=args.use_best_model,
        iteration=args.iteration,
    )
    gaussians = load_result["gaussians"]
    saved_args = load_result["saved_args"]
    dataset_args = load_result["dataset_args"]
    pipe_args = load_result["pipe_args"]
    camera_splits = load_camera_splits(saved_args, dataset_args)
    cameras = collect_cameras(camera_splits, args.camera_split)
    if args.max_views and args.max_views > 0:
        cameras = cameras[: int(args.max_views)]
    if not cameras:
        raise RuntimeError(f"No cameras found for split {args.camera_split!r}.")

    background = torch.tensor(
        [1, 1, 1] if saved_args.white_background else [0, 0, 0],
        dtype=torch.float32,
        device="cuda",
    )
    mask_provider = FrameMaskProvider(args.mask_root, args.mask_name, require_mask=True)
    veto_provider = None
    use_veto = bool(str(args.veto_mask_name or "").strip())
    if use_veto:
        veto_root = str(args.veto_mask_root or "").strip() or args.mask_root
        veto_provider = FrameMaskProvider(veto_root, args.veto_mask_name, require_mask=True)
    else:
        veto_root = ""

    num_anchors = int(gaussians.get_anchor.shape[0])
    n_offsets = int(gaussians.n_offsets)
    num_children = num_anchors * n_offsets
    child_edit_gate = None
    if args.child_gate_npz:
        child_edit_gate = load_child_edit_gate_tensor(
            args.child_gate_npz,
            num_anchors=num_anchors,
            n_offsets=n_offsets,
            gate_key=args.child_gate_key,
            device="cuda",
        )
    child_ids = np.arange(num_children, dtype=np.int64)
    anchor_ids = np.repeat(np.arange(num_anchors, dtype=np.int64), n_offsets)
    offset_slots = np.tile(np.arange(n_offsets, dtype=np.int32), num_anchors)

    obj_contrib = torch.zeros((num_children,), dtype=torch.float32, device="cuda")
    bg_contrib = torch.zeros((num_children,), dtype=torch.float32, device="cuda")
    target_views = torch.zeros((num_children,), dtype=torch.int32, device="cuda")
    veto_contrib = torch.zeros((num_children,), dtype=torch.float32, device="cuda")
    veto_views = torch.zeros((num_children,), dtype=torch.int32, device="cuda")
    views_used = []
    mask_pixel_sum = 0
    veto_mask_pixel_sum = 0

    with torch.no_grad():
        for camera in cameras:
            target_mask = mask_provider.get_mask(
                camera.image_name,
                int(camera.image_width),
                int(camera.image_height),
                device="cuda",
            )
            if not torch.any(target_mask):
                continue

            mask_pixel_sum += int(torch.count_nonzero(target_mask).item())
            visible_mask = prefilter_voxel(camera, gaussians, pipe_args, background)
            contrib = rasterize_exact_child_contributions(
                camera,
                gaussians,
                pipe_args,
                target_mask=target_mask,
                visible_mask=visible_mask,
                child_edit_gate=child_edit_gate,
                child_edit_gate_mode=args.child_gate_mode,
                child_edit_gate_threshold=float(args.child_gate_threshold),
            )
            obj_local = contrib["obj_contrib"]
            bg_local = contrib["bg_contrib"]
            obj_contrib += obj_local
            bg_contrib += bg_local
            target_views += (obj_local > 1e-8).to(dtype=torch.int32)
            views_used.append(camera.image_name)

            if veto_provider is not None:
                veto_mask = veto_provider.get_mask(
                    camera.image_name,
                    int(camera.image_width),
                    int(camera.image_height),
                    device="cuda",
                )
                if torch.any(veto_mask):
                    veto_mask_pixel_sum += int(torch.count_nonzero(veto_mask).item())
                    veto_local = rasterize_exact_child_contributions(
                        camera,
                        gaussians,
                        pipe_args,
                        target_mask=veto_mask,
                        visible_mask=visible_mask,
                        child_edit_gate=child_edit_gate,
                        child_edit_gate_mode=args.child_gate_mode,
                        child_edit_gate_threshold=float(args.child_gate_threshold),
                    )["obj_contrib"]
                    veto_contrib += veto_local
                    veto_views += (veto_local > 1e-8).to(dtype=torch.int32)

    total_contrib = obj_contrib + bg_contrib
    obj_ratio = torch.zeros_like(obj_contrib)
    valid = total_contrib > 1e-8
    obj_ratio[valid] = obj_contrib[valid] / total_contrib[valid]
    target_vs_veto_ratio = torch.ones_like(obj_contrib)
    if veto_provider is not None:
        target_plus_veto = obj_contrib + veto_contrib
        target_vs_veto_ratio = torch.ones_like(obj_contrib)
        target_vs_veto_valid = target_plus_veto > 1e-8
        target_vs_veto_ratio[target_vs_veto_valid] = (
            obj_contrib[target_vs_veto_valid] / target_plus_veto[target_vs_veto_valid]
        )

    obj_np = obj_contrib.detach().cpu().numpy().astype(np.float32, copy=False)
    bg_np = bg_contrib.detach().cpu().numpy().astype(np.float32, copy=False)
    total_np = total_contrib.detach().cpu().numpy().astype(np.float32, copy=False)
    obj_ratio_np = obj_ratio.detach().cpu().numpy().astype(np.float32, copy=False)
    target_views_np = target_views.detach().cpu().numpy().astype(np.int32, copy=False)
    veto_np = veto_contrib.detach().cpu().numpy().astype(np.float32, copy=False)
    veto_views_np = veto_views.detach().cpu().numpy().astype(np.int32, copy=False)
    target_vs_veto_ratio_np = target_vs_veto_ratio.detach().cpu().numpy().astype(
        np.float32, copy=False
    )

    child_keep = (
        (obj_np > 1e-8)
        & (obj_ratio_np >= float(args.min_child_ratio))
        & (target_views_np >= int(args.min_child_views))
    )
    if veto_provider is not None and float(args.min_target_vs_veto_ratio) > 0.0:
        child_keep &= target_vs_veto_ratio_np >= float(args.min_target_vs_veto_ratio)
    if veto_provider is not None and int(args.max_veto_views) >= 0:
        child_keep &= veto_views_np <= int(args.max_veto_views)
    child_keep_map = child_keep.reshape(num_anchors, n_offsets)
    anchor_keep = np.any(child_keep_map, axis=1)
    anchor_obj_sum = obj_np.reshape(num_anchors, n_offsets).sum(axis=1)
    anchor_max_ratio = obj_ratio_np.reshape(num_anchors, n_offsets).max(axis=1)
    anchor_max_views = target_views_np.reshape(num_anchors, n_offsets).max(axis=1)
    anchor_veto_sum = veto_np.reshape(num_anchors, n_offsets).sum(axis=1)
    anchor_target_vs_veto_ratio = target_vs_veto_ratio_np.reshape(num_anchors, n_offsets).max(axis=1)
    selected_anchor_ids = np.flatnonzero(anchor_keep).astype(np.int64)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "selected_anchor_ids.npy", selected_anchor_ids)
    np.savez_compressed(
        output_dir / "selection_stats.npz",
        child_ids=child_ids,
        anchor_ids=anchor_ids,
        offset_slots=offset_slots,
        obj_contrib=obj_np,
        bg_contrib=bg_np,
        total_contrib=total_np,
        obj_contrib_ratio=obj_ratio_np,
        target_views=target_views_np,
        veto_contrib=veto_np,
        veto_views=veto_views_np,
        target_vs_veto_ratio=target_vs_veto_ratio_np,
        selected_child_mask=child_keep.astype(np.uint8),
        selected_anchor_mask=anchor_keep.astype(np.uint8),
        selected_anchor_ids=selected_anchor_ids,
        anchor_obj_sum=anchor_obj_sum.astype(np.float32),
        anchor_max_ratio=anchor_max_ratio.astype(np.float32),
        anchor_max_views=anchor_max_views.astype(np.int32),
        anchor_veto_sum=anchor_veto_sum.astype(np.float32),
        anchor_target_vs_veto_ratio=anchor_target_vs_veto_ratio.astype(np.float32),
    )

    active_child_obj = obj_np[obj_np > 1e-8]
    active_anchor_obj = anchor_obj_sum[anchor_obj_sum > 1e-8]
    summary = {
        "mode": "external_mask_anchor_subset_render",
        "source_model_path": args.model_path,
        "use_best_model": bool(args.use_best_model),
        "iteration": int(args.iteration),
        "mask_root": str(Path(args.mask_root).resolve()),
        "mask_name": args.mask_name,
        "veto_mask_root": str(Path(veto_root).resolve()) if veto_root else "",
        "veto_mask_name": args.veto_mask_name,
        "min_target_vs_veto_ratio": float(args.min_target_vs_veto_ratio),
        "max_veto_views": int(args.max_veto_views),
        "camera_split": args.camera_split,
        "child_gate_npz": args.child_gate_npz,
        "child_gate_key": args.child_gate_key,
        "child_gate_mode": args.child_gate_mode,
        "child_gate_threshold": float(args.child_gate_threshold),
        "views_considered": int(len(cameras)),
        "views_used": views_used,
        "mean_mask_pixels": float(mask_pixel_sum / max(len(views_used), 1)),
        "mean_veto_mask_pixels": float(veto_mask_pixel_sum / max(len(views_used), 1))
        if veto_provider is not None
        else 0.0,
        "num_anchors": int(num_anchors),
        "n_offsets": int(n_offsets),
        "num_children": int(num_children),
        "children_with_obj_support": int(np.count_nonzero(obj_np > 1e-8)),
        "anchors_with_obj_support": int(np.count_nonzero(anchor_obj_sum > 1e-8)),
        "children_with_veto_support": int(np.count_nonzero(veto_np > 1e-8)),
        "anchors_with_veto_support": int(np.count_nonzero(anchor_veto_sum > 1e-8)),
        "min_child_ratio": float(args.min_child_ratio),
        "min_child_views": int(args.min_child_views),
        "selected_children": int(np.count_nonzero(child_keep)),
        "selected_anchors": int(selected_anchor_ids.size),
        "selected_anchor_ratio": float(selected_anchor_ids.size / max(num_anchors, 1)),
        "obj_contrib_q50": float(np.quantile(active_child_obj, 0.5)) if active_child_obj.size else 0.0,
        "obj_contrib_q90": float(np.quantile(active_child_obj, 0.9)) if active_child_obj.size else 0.0,
        "anchor_obj_q50": float(np.quantile(active_anchor_obj, 0.5)) if active_anchor_obj.size else 0.0,
        "anchor_obj_q90": float(np.quantile(active_anchor_obj, 0.9)) if active_anchor_obj.size else 0.0,
        "output_dir": str(output_dir.resolve()),
    }
    with open(output_dir / "selection_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if selected_anchor_ids.size == 0:
        raise RuntimeError("No anchors survived the requested selection thresholds.")

    selection_delete_gate = torch.from_numpy((~child_keep_map).astype(np.float32)).to(device="cuda")
    combined_child_edit_gate = selection_delete_gate
    if child_edit_gate is not None:
        combined_child_edit_gate = torch.maximum(
            child_edit_gate.to(device=selection_delete_gate.device, dtype=selection_delete_gate.dtype),
            selection_delete_gate,
        )

    np.savez_compressed(
        output_dir / "child_edit_gate.npz",
        suggested_edit_gate=combined_child_edit_gate.detach().cpu().numpy().astype(np.float32, copy=False),
        suggested_edit_gate_map=combined_child_edit_gate.detach().cpu().numpy().astype(np.float32, copy=False),
        selected_child_keep_map=child_keep_map.astype(np.uint8),
    )

    subset_gaussians_inplace(gaussians, anchor_keep)
    anchor_keep_t = torch.as_tensor(anchor_keep, dtype=torch.bool, device=combined_child_edit_gate.device)
    combined_child_edit_gate = combined_child_edit_gate[anchor_keep_t].contiguous()
    gaussians.eval()

    split_output_dir = output_dir / args.camera_split
    render_views(
        split_output_dir,
        cameras,
        gaussians,
        pipe_args,
        background,
        max_views=0,
        child_edit_gate=combined_child_edit_gate,
        child_edit_gate_mode=args.child_gate_mode,
        child_edit_gate_threshold=float(args.child_gate_threshold),
    )

    print(json.dumps(summary, indent=2))
    print(f"Rendered selected anchors to {split_output_dir}")


if __name__ == "__main__":
    main()
