import json
import os
from argparse import ArgumentParser, Namespace
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement

from .anchor_semantic_rendering import (
    AnchorSemanticModel,
    classify_local_child_semantic_features,
    compute_local_child_semantic_refinement,
    forward_anchor_semantics,
    predict_anchor_semantics as predict_anchor_semantics_shared,
)
from arguments import ModelParams, PipelineParams
from gaussian_renderer import (
    generate_neural_gaussians,
    prefilter_voxel,
    rasterize_exact_child_contributions,
)
from scene import GaussianModel
from scene.dataset_readers import sceneLoadTypeCallbacks
from .semantic_utils import MaskLabelProvider
from utils.camera_utils import cameraList_from_camInfos
from utils.graphics_utils import geom_transform_points


def load_saved_args(model_root):
    model_root = Path(model_root)
    args_json = model_root / "args_full.json"
    if args_json.is_file():
        with open(args_json, "r", encoding="utf-8") as f:
            return Namespace(**json.load(f))

    cfg_args = model_root / "cfg_args"
    if cfg_args.is_file():
        text = cfg_args.read_text(encoding="utf-8")
        return eval(text, {"Namespace": Namespace})

    raise FileNotFoundError(f"No args_full.json or cfg_args found under {model_root}")


def extract_model_and_pipeline(saved_args):
    parser = ArgumentParser()
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    # Older saved cfg_args often omit pipeline flags like debug/compute_cov3D_python.
    # Start from parser defaults, then overlay the persisted args so downstream tools
    # always see a complete pipeline config.
    default_args = parser.parse_args([])
    merged_args = Namespace(**vars(default_args))
    merged_args.__dict__.update(vars(saved_args))
    return model_params.extract(merged_args), pipeline_params.extract(merged_args)


def find_iteration_dir(model_root, iteration=-1):
    point_cloud_root = Path(model_root) / "point_cloud"
    if not point_cloud_root.is_dir():
        raise FileNotFoundError(f"point_cloud directory not found under {model_root}")

    iteration_dirs = []
    for child in point_cloud_root.iterdir():
        if child.is_dir() and child.name.startswith("iteration_"):
            try:
                iteration_dirs.append((int(child.name.split("_")[-1]), child))
            except ValueError:
                continue
    if not iteration_dirs:
        raise FileNotFoundError(f"No iteration_* directories found under {point_cloud_root}")

    if iteration == -1:
        return max(iteration_dirs, key=lambda x: x[0])

    for iter_value, iter_dir in iteration_dirs:
        if iter_value == iteration:
            return iter_value, iter_dir
    raise FileNotFoundError(f"Iteration {iteration} not found under {point_cloud_root}")


def load_gaussians_for_edit(model_root, use_best_model=True, iteration=-1, device="cuda"):
    saved_args = load_saved_args(model_root)
    dataset_args, pipe_args = extract_model_and_pipeline(saved_args)

    gaussians = GaussianModel(
        dataset_args.feat_dim,
        dataset_args.n_offsets,
        dataset_args.voxel_size,
        dataset_args.update_depth,
        dataset_args.update_init_factor,
        dataset_args.update_hierachy_factor,
        dataset_args.use_feat_bank,
        dataset_args.appearance_dim,
        dataset_args.ratio,
        dataset_args.add_opacity_dist,
        dataset_args.add_cov_dist,
        dataset_args.add_color_dist,
    )

    if use_best_model:
        weight_dir = Path(model_root) / "best_model"
        if not weight_dir.is_dir():
            raise FileNotFoundError(f"best_model directory not found under {model_root}")
        point_cloud_path = weight_dir / "point_cloud.ply"
        semantic_head_path = weight_dir / "semantic_head.pth"
    else:
        iteration_value, iteration_dir = find_iteration_dir(model_root, iteration=iteration)
        weight_dir = iteration_dir
        point_cloud_path = iteration_dir / "point_cloud.ply"
        semantic_head_path = Path(model_root) / "semantic_head.pth"
        saved_args.iteration = iteration_value

    gaussians.load_ply_sparse_gaussian(str(point_cloud_path))
    gaussians.load_mlp_checkpoints(str(weight_dir))
    gaussians.eval()

    return {
        "saved_args": saved_args,
        "dataset_args": dataset_args,
        "pipe_args": pipe_args,
        "gaussians": gaussians,
        "weight_dir": weight_dir,
        "semantic_head_path": semantic_head_path,
    }


def load_semantic_head(semantic_head_path, feat_dim, device="cuda"):
    try:
        payload = torch.load(semantic_head_path, map_location=device, weights_only=True)
    except TypeError:
        payload = torch.load(semantic_head_path, map_location=device)
    semantic_model = AnchorSemanticModel.from_payload(
        payload,
        feat_dim=feat_dim,
        device=device,
    )
    return semantic_model, payload


def predict_anchor_semantics(gaussians, semantic_model, use_anchor_xyz):
    return predict_anchor_semantics_shared(gaussians, semantic_model, use_anchor_xyz)


def compute_semantic_child_delete_gate(
    gaussians,
    semantic_model,
    use_anchor_xyz,
    class_names,
    target_labels,
    refinement_scale=1.0,
    delete_prob_threshold=0.5,
    require_argmax=True,
    min_margin=0.0,
    chunk_size=16384,
):
    class_names = list(class_names)
    if not class_names:
        raise ValueError("class_names must not be empty.")
    target_labels = list(target_labels or [])
    if not target_labels:
        raise ValueError("target_labels must not be empty.")

    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    target_class_ids = []
    for label_name in target_labels:
        if label_name not in label_to_idx:
            raise ValueError(f"Unknown target label '{label_name}'. Available labels: {class_names}")
        target_class_ids.append(int(label_to_idx[label_name]))
    target_class_ids = np.asarray(sorted(set(target_class_ids)), dtype=np.int64)

    with torch.no_grad():
        anchor_result = forward_anchor_semantics(
            gaussians,
            semantic_model,
            use_anchor_xyz,
            use_independent_anchor_feat=getattr(
                semantic_model, "use_independent_anchor_feat", False
            ),
        )
        anchor_probs = anchor_result["probs"]
        anchor_confidences, anchor_labels = anchor_probs.max(dim=1)
        anchor_top2 = torch.topk(anchor_probs, k=min(2, anchor_probs.shape[1]), dim=1).values
        anchor_margins = (
            anchor_top2[:, 0] - anchor_top2[:, 1]
            if anchor_top2.shape[1] == 2
            else anchor_top2[:, 0]
        )

        num_anchors = int(gaussians.get_anchor.shape[0])
        n_offsets = int(gaussians.n_offsets)
        device = gaussians.get_anchor.device
        chunk_size = max(int(chunk_size), 1)

        child_label_map = np.full((num_anchors, n_offsets), -1, dtype=np.int64)
        child_confidence_map = np.zeros((num_anchors, n_offsets), dtype=np.float32)
        child_margin_map = np.zeros((num_anchors, n_offsets), dtype=np.float32)
        target_delete_probability_map = np.zeros((num_anchors, n_offsets), dtype=np.float32)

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
                local_child_semantic_feat = child_refinement_pkg["child_semantic_feat"]
            else:
                local_anchor_embeddings = anchor_result["embeddings"][visible_mask]
                local_child_semantic_feat = local_anchor_embeddings.unsqueeze(1).expand(
                    -1, gaussians.n_offsets, -1
                )

            child_classifier_result = classify_local_child_semantic_features(
                semantic_model,
                local_child_semantic_feat,
            )
            local_probs = child_classifier_result["probs"]
            local_conf = child_classifier_result["confidences"]
            local_labels = local_probs.argmax(dim=-1)
            local_top2 = torch.topk(local_probs, k=min(2, local_probs.shape[-1]), dim=-1).values
            local_margins = (
                local_top2[..., 0] - local_top2[..., 1]
                if local_top2.shape[-1] == 2
                else local_top2[..., 0]
            )
            local_target_prob = local_probs[..., target_class_ids.tolist()].sum(dim=-1)

            sl = slice(start, end)
            child_label_map[sl] = local_labels.detach().cpu().numpy().astype(np.int64, copy=False)
            child_confidence_map[sl] = local_conf.detach().cpu().numpy().astype(np.float32, copy=False)
            child_margin_map[sl] = local_margins.detach().cpu().numpy().astype(np.float32, copy=False)
            target_delete_probability_map[sl] = (
                local_target_prob.detach().cpu().numpy().astype(np.float32, copy=False)
            )

    target_label_match_map = np.isin(child_label_map, target_class_ids)
    suggested_edit_gate_map = target_delete_probability_map >= float(delete_prob_threshold)
    if require_argmax:
        suggested_edit_gate_map &= target_label_match_map
    if float(min_margin) > 0.0:
        suggested_edit_gate_map &= child_margin_map >= float(min_margin)

    anchor_target_probability = target_delete_probability_map.max(axis=1)
    delete_anchor_ids = np.nonzero(suggested_edit_gate_map.any(axis=1))[0].astype(np.int64)

    summary = {
        "mode": "semantic_child_delete_gate",
        "class_names": list(class_names),
        "target_labels": list(target_labels),
        "target_class_ids": target_class_ids.tolist(),
        "num_anchors": int(num_anchors),
        "n_offsets": int(n_offsets),
        "num_children": int(num_anchors * n_offsets),
        "delete_prob_threshold": float(delete_prob_threshold),
        "require_argmax": bool(require_argmax),
        "min_margin": float(min_margin),
        "refinement_scale": float(refinement_scale),
        "chunk_size": int(chunk_size),
        "deleted_child_count": int(np.count_nonzero(suggested_edit_gate_map)),
        "deleted_child_fraction": float(
            np.count_nonzero(suggested_edit_gate_map) / max(num_anchors * n_offsets, 1)
        ),
        "deleted_anchor_count": int(delete_anchor_ids.size),
        "deleted_anchor_fraction": float(delete_anchor_ids.size / max(num_anchors, 1)),
        "max_target_delete_probability": float(target_delete_probability_map.max())
        if target_delete_probability_map.size > 0
        else 0.0,
        "mean_target_delete_probability": float(target_delete_probability_map.mean())
        if target_delete_probability_map.size > 0
        else 0.0,
    }

    return {
        "class_names": list(class_names),
        "target_labels": list(target_labels),
        "target_class_ids": target_class_ids,
        "anchor_labels": anchor_labels.detach().cpu().numpy().astype(np.int64, copy=False),
        "anchor_confidences": anchor_confidences.detach().cpu().numpy().astype(np.float32, copy=False),
        "anchor_margins": anchor_margins.detach().cpu().numpy().astype(np.float32, copy=False),
        "anchor_target_probability": anchor_target_probability.astype(np.float32, copy=False),
        "child_labels": child_label_map.reshape(-1).astype(np.int64, copy=False),
        "child_confidences": child_confidence_map.reshape(-1).astype(np.float32, copy=False),
        "child_margins": child_margin_map.reshape(-1).astype(np.float32, copy=False),
        "child_label_map": child_label_map.astype(np.int64, copy=False),
        "child_confidence_map": child_confidence_map.astype(np.float32, copy=False),
        "child_margin_map": child_margin_map.astype(np.float32, copy=False),
        "target_delete_probability": target_delete_probability_map.reshape(-1).astype(np.float32, copy=False),
        "target_delete_probability_map": target_delete_probability_map.astype(np.float32, copy=False),
        "target_label_match_map": target_label_match_map.astype(np.uint8, copy=False),
        "suggested_edit_gate": suggested_edit_gate_map.reshape(-1).astype(np.float32, copy=False),
        "suggested_edit_gate_map": suggested_edit_gate_map.astype(np.float32, copy=False),
        "delete_anchor_ids": delete_anchor_ids,
        "summary": summary,
    }


def export_semantic_child_delete_gate(output_dir, gate_result):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "output_class_names": np.asarray(gate_result["class_names"]),
        "target_labels": np.asarray(gate_result["target_labels"]),
        "target_class_ids": np.asarray(gate_result["target_class_ids"], dtype=np.int64),
        "anchor_labels": np.asarray(gate_result["anchor_labels"], dtype=np.int64),
        "anchor_confidences": np.asarray(gate_result["anchor_confidences"], dtype=np.float32),
        "anchor_margins": np.asarray(gate_result["anchor_margins"], dtype=np.float32),
        "anchor_target_probability": np.asarray(
            gate_result["anchor_target_probability"], dtype=np.float32
        ),
        "child_labels": np.asarray(gate_result["child_labels"], dtype=np.int64),
        "child_confidences": np.asarray(gate_result["child_confidences"], dtype=np.float32),
        "child_margins": np.asarray(gate_result["child_margins"], dtype=np.float32),
        "child_label_map": np.asarray(gate_result["child_label_map"], dtype=np.int64),
        "child_confidence_map": np.asarray(gate_result["child_confidence_map"], dtype=np.float32),
        "child_margin_map": np.asarray(gate_result["child_margin_map"], dtype=np.float32),
        "target_delete_probability": np.asarray(
            gate_result["target_delete_probability"], dtype=np.float32
        ),
        "target_delete_probability_map": np.asarray(
            gate_result["target_delete_probability_map"], dtype=np.float32
        ),
        "target_label_match_map": np.asarray(gate_result["target_label_match_map"], dtype=np.uint8),
        "suggested_edit_gate": np.asarray(gate_result["suggested_edit_gate"], dtype=np.float32),
        "suggested_edit_gate_map": np.asarray(
            gate_result["suggested_edit_gate_map"], dtype=np.float32
        ),
        "delete_anchor_ids": np.asarray(gate_result["delete_anchor_ids"], dtype=np.int64),
    }
    np.savez_compressed(output_dir / "child_edit_gate.npz", **payload)

    with open(output_dir / "child_edit_gate_summary.json", "w", encoding="utf-8") as f:
        json.dump(gate_result["summary"], f, indent=2)


def default_cluster_voxel_size(gaussians, saved_args, voxel_scale=4.0):
    voxel_size = float(getattr(saved_args, "voxel_size", 0.0) or 0.0)
    if voxel_size > 0:
        return voxel_size * float(voxel_scale)

    scaling = gaussians.get_scaling[:, :3].detach()
    return float(torch.median(scaling).item() * float(voxel_scale))


def cluster_anchor_components(anchor_xyz, labels, class_names, voxel_size):
    anchor_xyz = np.asarray(anchor_xyz, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    voxel_coords = np.floor(anchor_xyz / voxel_size).astype(np.int32)
    component_ids = np.full(labels.shape[0], -1, dtype=np.int32)
    summary = {"voxel_size": float(voxel_size), "classes": {}}

    global_component_id = 0
    neighbor_shifts = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    for class_id, class_name in enumerate(class_names):
        anchor_idx = np.where(labels == class_id)[0]
        components = []
        if anchor_idx.size == 0:
            summary["classes"][class_name] = {
                "class_id": int(class_id),
                "anchor_count": 0,
                "component_count": 0,
                "components": [],
            }
            continue

        voxel_to_anchor_idx = defaultdict(list)
        for idx in anchor_idx.tolist():
            voxel_to_anchor_idx[tuple(voxel_coords[idx])].append(idx)

        unvisited = set(voxel_to_anchor_idx.keys())
        local_component_id = 0
        while unvisited:
            seed = unvisited.pop()
            queue = deque([seed])
            component_voxels = [seed]

            while queue:
                cell = queue.popleft()
                cx, cy, cz = cell
                for dx, dy, dz in neighbor_shifts:
                    nbr = (cx + dx, cy + dy, cz + dz)
                    if nbr in unvisited:
                        unvisited.remove(nbr)
                        queue.append(nbr)
                        component_voxels.append(nbr)

            component_anchor_idx = []
            for cell in component_voxels:
                component_anchor_idx.extend(voxel_to_anchor_idx[cell])
            component_anchor_idx = np.asarray(component_anchor_idx, dtype=np.int64)
            component_ids[component_anchor_idx] = global_component_id

            center_xyz = anchor_xyz[component_anchor_idx].mean(axis=0).tolist()
            components.append(
                {
                    "component_id": int(global_component_id),
                    "local_component_id": int(local_component_id),
                    "anchor_count": int(component_anchor_idx.size),
                    "center_xyz": center_xyz,
                }
            )
            global_component_id += 1
            local_component_id += 1

        components.sort(key=lambda item: item["anchor_count"], reverse=True)
        summary["classes"][class_name] = {
            "class_id": int(class_id),
            "anchor_count": int(anchor_idx.size),
            "component_count": int(len(components)),
            "components": components,
        }

    summary["total_components"] = int(global_component_id)
    return component_ids, summary


def export_anchor_semantics(
    output_dir,
    anchor_xyz,
    labels,
    confidences,
    margins,
    class_names,
    component_ids=None,
    component_summary=None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_dir / "anchor_semantics.npz",
        anchor_xyz=np.asarray(anchor_xyz, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int32),
        confidences=np.asarray(confidences, dtype=np.float32),
        margins=np.asarray(margins, dtype=np.float32),
        component_ids=np.asarray(component_ids if component_ids is not None else np.full(len(labels), -1), dtype=np.int32),
    )

    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=len(class_names))
    payload = {
        "class_names": list(class_names),
        "anchor_count": int(len(labels)),
        "class_anchor_counts": {
            class_name: int(counts[idx]) for idx, class_name in enumerate(class_names)
        },
    }
    if component_summary is not None:
        payload["components"] = component_summary
    with open(output_dir / "anchor_semantics_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def save_colored_anchor_ply(output_path, anchor_xyz, labels, class_names):
    palette = np.array(
        [
            [230, 25, 75],
            [60, 180, 75],
            [255, 225, 25],
            [0, 130, 200],
            [245, 130, 48],
            [145, 30, 180],
            [70, 240, 240],
            [240, 50, 230],
            [210, 245, 60],
            [250, 190, 190],
            [0, 128, 128],
            [230, 190, 255],
        ],
        dtype=np.uint8,
    )
    reps = int(np.ceil(len(class_names) / len(palette)))
    colors = np.tile(palette, (reps, 1))[: len(class_names)]
    vertex_colors = colors[np.asarray(labels, dtype=np.int64)]
    normals = np.zeros_like(anchor_xyz, dtype=np.float32)

    dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("nx", "f4"),
        ("ny", "f4"),
        ("nz", "f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
    elements = np.empty(anchor_xyz.shape[0], dtype=dtype)
    attributes = np.concatenate([anchor_xyz, normals, vertex_colors], axis=1)
    elements[:] = list(map(tuple, attributes))
    PlyData([PlyElement.describe(elements, "vertex")]).write(str(output_path))


def parse_delete_labels(raw_value):
    if not raw_value:
        return []
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def parse_delete_component_ids(raw_value):
    if not raw_value:
        return []
    return [int(item.strip()) for item in raw_value.split(",") if item.strip()]


def build_keep_mask(labels, class_names, delete_labels=None, component_ids=None, delete_component_ids=None):
    labels = np.asarray(labels, dtype=np.int64)
    keep_mask = np.ones(labels.shape[0], dtype=bool)

    delete_labels = delete_labels or []
    delete_component_ids = delete_component_ids or []
    label_to_id = {name: idx for idx, name in enumerate(class_names)}

    for label_name in delete_labels:
        if label_name not in label_to_id:
            raise ValueError(f"Unknown label '{label_name}'. Available labels: {class_names}")
        keep_mask &= labels != label_to_id[label_name]

    if delete_component_ids:
        if component_ids is None:
            raise ValueError("delete_component_ids provided but component_ids are not available.")
        component_ids = np.asarray(component_ids, dtype=np.int64)
        for component_id in delete_component_ids:
            keep_mask &= component_ids != component_id

    return keep_mask


def flatten_child_ids(anchor_ids, offset_slots, n_offsets):
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    offset_slots = np.asarray(offset_slots, dtype=np.int64)
    return anchor_ids * int(n_offsets) + offset_slots


def compute_persistent_child_centers(gaussians, anchor_mask=None):
    anchor_xyz = gaussians.get_anchor
    anchor_scaling = gaussians.get_scaling[:, :3]
    anchor_offsets = gaussians._offset

    if anchor_mask is None:
        anchor_mask = torch.ones(
            anchor_xyz.shape[0], dtype=torch.bool, device=anchor_xyz.device
        )
    else:
        anchor_mask = anchor_mask.to(device=anchor_xyz.device, dtype=torch.bool)
        if anchor_mask.ndim != 1 or anchor_mask.shape[0] != anchor_xyz.shape[0]:
            raise ValueError(
                f"anchor_mask must have shape [{anchor_xyz.shape[0]}], got {tuple(anchor_mask.shape)}"
            )

    selected_anchor_ids = torch.nonzero(anchor_mask, as_tuple=False).squeeze(1)
    if selected_anchor_ids.numel() == 0:
        empty_xyz = torch.empty((0, 3), dtype=anchor_xyz.dtype, device=anchor_xyz.device)
        empty_i64 = torch.empty((0,), dtype=torch.long, device=anchor_xyz.device)
        return {
            "child_xyz": empty_xyz,
            "anchor_ids": empty_i64,
            "offset_slots": empty_i64,
            "child_ids": empty_i64,
        }

    local_anchor = anchor_xyz[selected_anchor_ids]
    local_scaling = anchor_scaling[selected_anchor_ids]
    local_offsets = anchor_offsets[selected_anchor_ids]

    child_xyz = local_anchor[:, None, :] + local_offsets * local_scaling[:, None, :]
    offset_slots = torch.arange(
        gaussians.n_offsets, dtype=torch.long, device=anchor_xyz.device
    ).view(1, -1).expand(selected_anchor_ids.shape[0], -1)
    anchor_ids = selected_anchor_ids[:, None].expand(-1, gaussians.n_offsets)
    child_ids = anchor_ids * gaussians.n_offsets + offset_slots

    return {
        "child_xyz": child_xyz.reshape(-1, 3),
        "anchor_ids": anchor_ids.reshape(-1),
        "offset_slots": offset_slots.reshape(-1),
        "child_ids": child_ids.reshape(-1),
    }


def unflatten_child_ids(child_ids, n_offsets):
    child_ids = np.asarray(child_ids, dtype=np.int64)
    n_offsets = int(n_offsets)
    return child_ids // n_offsets, child_ids % n_offsets


def reshape_child_array(values, num_anchors, n_offsets, dtype=np.float32):
    values = np.asarray(values, dtype=dtype)
    expected = int(num_anchors) * int(n_offsets)
    if values.size != expected:
        raise ValueError(
            f"Expected {expected} child values for {num_anchors} anchors x {n_offsets} offsets, "
            f"got {values.size}."
        )
    return values.reshape(int(num_anchors), int(n_offsets))


def load_child_edit_gate_tensor(
    npz_path,
    num_anchors,
    n_offsets,
    gate_key="suggested_edit_gate",
    device="cuda",
):
    with np.load(npz_path) as payload:
        gate_map_key = f"{gate_key}_map"
        if gate_map_key in payload:
            gate = np.asarray(payload[gate_map_key], dtype=np.float32)
        elif gate_key in payload:
            gate = np.asarray(payload[gate_key], dtype=np.float32)
        else:
            raise KeyError(
                f"Gate key '{gate_key}' not found in {npz_path}. "
                f"Available keys: {list(payload.keys())}"
            )

    if gate.ndim == 1:
        gate = reshape_child_array(gate, num_anchors, n_offsets, dtype=np.float32)
    elif gate.ndim == 2:
        expected_shape = (int(num_anchors), int(n_offsets))
        if gate.shape != expected_shape:
            raise ValueError(
                f"{gate_key} has shape {tuple(gate.shape)}, expected {expected_shape}."
            )
    else:
        raise ValueError(f"{gate_key} must be 1D or 2D, got ndim={gate.ndim}.")

    return torch.from_numpy(gate).to(device=device)


def _empty_projected_child_hits(visible_anchor_ids=None):
    empty_i64 = np.empty((0,), dtype=np.int64)
    empty_i32 = np.empty((0,), dtype=np.int32)
    empty_f32 = np.empty((0,), dtype=np.float32)
    visible_anchor_ids = (
        np.asarray(visible_anchor_ids, dtype=np.int64)
        if visible_anchor_ids is not None
        else empty_i64
    )
    return {
        "visible_anchor_ids": visible_anchor_ids,
        "child_ids": empty_i64,
        "parent_anchor_ids": empty_i64,
        "offset_slots": empty_i32,
        "px": empty_i32,
        "py": empty_i32,
        "opacity": empty_f32,
    }


def _collect_projected_child_hits(viewpoint_camera, gaussians, pipe_args, background):
    visible_mask = prefilter_voxel(viewpoint_camera, gaussians, pipe_args, background)
    visible_anchor_ids = torch.nonzero(visible_mask, as_tuple=False).squeeze(1)
    if visible_anchor_ids.numel() == 0:
        return _empty_projected_child_hits()

    xyz, _color, opacity, _scaling, _rot, _neural_opacity, selection_mask = generate_neural_gaussians(
        viewpoint_camera, gaussians, visible_mask=visible_mask, is_training=True
    )
    if xyz.numel() == 0:
        return _empty_projected_child_hits(
            visible_anchor_ids=visible_anchor_ids.detach().cpu().numpy()
        )

    parent_anchor_ids = visible_anchor_ids.repeat_interleave(gaussians.n_offsets)[selection_mask]
    offset_slots = torch.arange(
        gaussians.n_offsets, device=visible_anchor_ids.device, dtype=torch.long
    ).repeat(visible_anchor_ids.shape[0])[selection_mask]
    child_ids = parent_anchor_ids * gaussians.n_offsets + offset_slots
    clip_xyz = geom_transform_points(xyz, viewpoint_camera.full_proj_transform)
    cam_xyz = geom_transform_points(xyz, viewpoint_camera.world_view_transform)

    px = torch.round(((clip_xyz[:, 0] + 1.0) * viewpoint_camera.image_width - 1.0) * 0.5).long()
    py = torch.round(((clip_xyz[:, 1] + 1.0) * viewpoint_camera.image_height - 1.0) * 0.5).long()
    depth = cam_xyz[:, 2]

    valid = (
        torch.isfinite(depth)
        & torch.isfinite(clip_xyz[:, 0])
        & torch.isfinite(clip_xyz[:, 1])
        & (depth > 0)
        & (px >= 0)
        & (px < viewpoint_camera.image_width)
        & (py >= 0)
        & (py < viewpoint_camera.image_height)
    )
    if not torch.any(valid):
        return _empty_projected_child_hits(
            visible_anchor_ids=visible_anchor_ids.detach().cpu().numpy()
        )

    return {
        "visible_anchor_ids": visible_anchor_ids.detach().cpu().numpy(),
        "child_ids": child_ids[valid].detach().cpu().numpy(),
        "parent_anchor_ids": parent_anchor_ids[valid].detach().cpu().numpy(),
        "offset_slots": offset_slots[valid].detach().cpu().numpy().astype(np.int32),
        "px": px[valid].detach().cpu().numpy(),
        "py": py[valid].detach().cpu().numpy(),
        "opacity": opacity[valid].detach().cpu().view(-1).numpy().astype(np.float32),
    }


def _collect_projected_anchor_hits(viewpoint_camera, gaussians, pipe_args, background):
    projected = _collect_projected_child_hits(viewpoint_camera, gaussians, pipe_args, background)
    return {
        "visible_anchor_ids": projected["visible_anchor_ids"],
        "parent_anchor_ids": projected["parent_anchor_ids"],
        "px": projected["px"],
        "py": projected["py"],
    }


def compute_multiview_child_edit_stats(
    cameras,
    gaussians,
    pipe_args,
    background,
    mask_root,
    class_names,
    target_labels,
    max_views=0,
):
    if not mask_root:
        raise ValueError("mask_root is required for child-level edit statistics.")

    target_labels = list(target_labels or [])
    if not target_labels:
        raise ValueError("target_labels must not be empty for child-level edit statistics.")

    mask_provider = MaskLabelProvider(
        mask_root,
        class_names[:-1] if "background" in class_names else class_names,
    )
    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    for label_name in target_labels:
        if label_name not in label_to_idx:
            raise ValueError(f"Unknown label '{label_name}'. Available labels: {class_names}")

    num_anchors = int(gaussians.get_anchor.shape[0])
    n_offsets = int(gaussians.n_offsets)
    num_children = num_anchors * n_offsets
    child_ids = np.arange(num_children, dtype=np.int64)
    anchor_ids, offset_slots = unflatten_child_ids(child_ids, n_offsets)

    obj_contrib = np.zeros((num_children,), dtype=np.float64)
    bg_contrib = np.zeros((num_children,), dtype=np.float64)
    total_contrib = np.zeros((num_children,), dtype=np.float64)
    visible_views = np.zeros((num_children,), dtype=np.int32)
    target_views = np.zeros((num_children,), dtype=np.int32)
    views_used = []

    if max_views and max_views > 0:
        cameras = cameras[:max_views]

    for camera in cameras:
        frame_label = mask_provider.get_label(
            camera.image_name,
            int(camera.image_width),
            int(camera.image_height),
            device="cpu",
        ).numpy()

        target_mask = np.zeros_like(frame_label, dtype=bool)
        for label_name in target_labels:
            target_mask |= frame_label == label_to_idx[label_name]

        projected = _collect_projected_child_hits(camera, gaussians, pipe_args, background)
        active_child_ids = projected["child_ids"]
        if active_child_ids.size == 0:
            continue

        visible_views[np.unique(active_child_ids)] += 1
        opacities = projected["opacity"].astype(np.float64, copy=False)
        total_contrib[active_child_ids] += opacities

        hit = target_mask[projected["py"], projected["px"]]
        if np.any(hit):
            hit_child_ids = active_child_ids[hit]
            obj_contrib[hit_child_ids] += opacities[hit]
            target_views[np.unique(hit_child_ids)] += 1
        if np.any(~hit):
            miss_child_ids = active_child_ids[~hit]
            bg_contrib[miss_child_ids] += opacities[~hit]

        views_used.append(camera.image_name)

    denom = obj_contrib + bg_contrib
    obj_contrib_ratio = np.divide(
        obj_contrib,
        denom,
        out=np.zeros_like(obj_contrib, dtype=np.float64),
        where=denom > 1e-8,
    ).astype(np.float32)
    bg_contrib_ratio = np.divide(
        bg_contrib,
        denom,
        out=np.zeros_like(bg_contrib, dtype=np.float64),
        where=denom > 1e-8,
    ).astype(np.float32)
    suggested_edit_gate = np.clip(obj_contrib_ratio - bg_contrib_ratio, 0.0, 1.0).astype(
        np.float32
    )

    summary = {
        "mode": "child_multiview_gate",
        "target_labels": target_labels,
        "views_considered": int(len(cameras)),
        "views_used": views_used,
        "num_anchors": int(num_anchors),
        "n_offsets": int(n_offsets),
        "num_children": int(num_children),
        "children_with_support": int(np.count_nonzero(denom > 1e-8)),
        "children_with_target_support": int(np.count_nonzero(obj_contrib > 1e-8)),
        "max_obj_contrib_ratio": float(obj_contrib_ratio.max()) if obj_contrib_ratio.size > 0 else 0.0,
        "max_bg_contrib_ratio": float(bg_contrib_ratio.max()) if bg_contrib_ratio.size > 0 else 0.0,
        "suggested_gate_formula": "clip(obj_contrib_ratio - bg_contrib_ratio, 0, 1)",
    }

    return {
        "child_ids": child_ids,
        "anchor_ids": anchor_ids.astype(np.int64),
        "offset_slots": offset_slots.astype(np.int32),
        "obj_contrib": obj_contrib.astype(np.float32),
        "bg_contrib": bg_contrib.astype(np.float32),
        "total_contrib": total_contrib.astype(np.float32),
        "obj_contrib_ratio": obj_contrib_ratio,
        "bg_contrib_ratio": bg_contrib_ratio,
        "suggested_edit_gate": suggested_edit_gate,
        "visible_views": visible_views,
        "target_views": target_views,
        "summary": summary,
    }


def compute_multiview_child_edit_stats_exact(
    cameras,
    gaussians,
    pipe_args,
    background,
    mask_root,
    class_names,
    target_labels,
    max_views=0,
):
    if not mask_root:
        raise ValueError("mask_root is required for child-level edit statistics.")

    target_labels = list(target_labels or [])
    if not target_labels:
        raise ValueError("target_labels must not be empty for child-level edit statistics.")

    mask_provider = MaskLabelProvider(
        mask_root,
        class_names[:-1] if "background" in class_names else class_names,
    )
    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    for label_name in target_labels:
        if label_name not in label_to_idx:
            raise ValueError(f"Unknown label '{label_name}'. Available labels: {class_names}")

    num_anchors = int(gaussians.get_anchor.shape[0])
    n_offsets = int(gaussians.n_offsets)
    num_children = num_anchors * n_offsets
    child_ids = np.arange(num_children, dtype=np.int64)
    anchor_ids, offset_slots = unflatten_child_ids(child_ids, n_offsets)

    obj_contrib = torch.zeros((num_children,), dtype=torch.float32, device="cuda")
    bg_contrib = torch.zeros((num_children,), dtype=torch.float32, device="cuda")
    total_contrib = torch.zeros((num_children,), dtype=torch.float32, device="cuda")
    visible_views = torch.zeros((num_children,), dtype=torch.int32, device="cuda")
    target_views = torch.zeros((num_children,), dtype=torch.int32, device="cuda")
    views_used = []

    if max_views and max_views > 0:
        cameras = cameras[:max_views]

    for camera in cameras:
        frame_label = mask_provider.get_label(
            camera.image_name,
            int(camera.image_width),
            int(camera.image_height),
            device="cuda",
        )

        target_mask = torch.zeros_like(frame_label, dtype=torch.bool, device=frame_label.device)
        for label_name in target_labels:
            target_mask |= frame_label == label_to_idx[label_name]

        visible_mask = prefilter_voxel(camera, gaussians, pipe_args, background)
        contrib = rasterize_exact_child_contributions(
            camera,
            gaussians,
            pipe_args,
            target_mask=target_mask,
            visible_mask=visible_mask,
        )
        obj_local = contrib["obj_contrib"]
        bg_local = contrib["bg_contrib"]
        total_local = obj_local + bg_local
        visible_local = total_local > 1e-8
        target_local = obj_local > 1e-8

        obj_contrib += obj_local
        bg_contrib += bg_local
        total_contrib += total_local
        visible_views += visible_local.to(dtype=torch.int32)
        target_views += target_local.to(dtype=torch.int32)

        if torch.any(visible_local):
            views_used.append(camera.image_name)

    denom = obj_contrib + bg_contrib
    obj_contrib_ratio = torch.zeros_like(obj_contrib)
    bg_contrib_ratio = torch.zeros_like(bg_contrib)
    valid = denom > 1e-8
    obj_contrib_ratio[valid] = obj_contrib[valid] / denom[valid]
    bg_contrib_ratio[valid] = bg_contrib[valid] / denom[valid]
    suggested_edit_gate = torch.clamp(obj_contrib_ratio - bg_contrib_ratio, min=0.0, max=1.0)

    obj_contrib_np = obj_contrib.detach().cpu().numpy().astype(np.float32, copy=False)
    bg_contrib_np = bg_contrib.detach().cpu().numpy().astype(np.float32, copy=False)
    total_contrib_np = total_contrib.detach().cpu().numpy().astype(np.float32, copy=False)
    obj_ratio_np = obj_contrib_ratio.detach().cpu().numpy().astype(np.float32, copy=False)
    bg_ratio_np = bg_contrib_ratio.detach().cpu().numpy().astype(np.float32, copy=False)
    gate_np = suggested_edit_gate.detach().cpu().numpy().astype(np.float32, copy=False)
    visible_views_np = visible_views.detach().cpu().numpy().astype(np.int32, copy=False)
    target_views_np = target_views.detach().cpu().numpy().astype(np.int32, copy=False)

    summary = {
        "mode": "child_multiview_gate_exact_raster",
        "target_labels": target_labels,
        "views_considered": int(len(cameras)),
        "views_used": views_used,
        "num_anchors": int(num_anchors),
        "n_offsets": int(n_offsets),
        "num_children": int(num_children),
        "children_with_support": int(np.count_nonzero(total_contrib_np > 1e-8)),
        "children_with_target_support": int(np.count_nonzero(obj_contrib_np > 1e-8)),
        "max_obj_contrib_ratio": float(obj_ratio_np.max()) if obj_ratio_np.size > 0 else 0.0,
        "max_bg_contrib_ratio": float(bg_ratio_np.max()) if bg_ratio_np.size > 0 else 0.0,
        "suggested_gate_formula": "clip(obj_contrib_ratio - bg_contrib_ratio, 0, 1)",
    }

    return {
        "child_ids": child_ids,
        "anchor_ids": anchor_ids.astype(np.int64),
        "offset_slots": offset_slots.astype(np.int32),
        "obj_contrib": obj_contrib_np,
        "bg_contrib": bg_contrib_np,
        "total_contrib": total_contrib_np,
        "obj_contrib_ratio": obj_ratio_np,
        "bg_contrib_ratio": bg_ratio_np,
        "suggested_edit_gate": gate_np,
        "visible_views": visible_views_np,
        "target_views": target_views_np,
        "summary": summary,
    }


def export_child_edit_stats(output_dir, stats, class_names, mask_root):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    num_anchors = int(stats["summary"]["num_anchors"])
    n_offsets = int(stats["summary"]["n_offsets"])
    payload = {
        "child_ids": np.asarray(stats["child_ids"], dtype=np.int64),
        "anchor_ids": np.asarray(stats["anchor_ids"], dtype=np.int64),
        "offset_slots": np.asarray(stats["offset_slots"], dtype=np.int32),
        "obj_contrib": np.asarray(stats["obj_contrib"], dtype=np.float32),
        "bg_contrib": np.asarray(stats["bg_contrib"], dtype=np.float32),
        "total_contrib": np.asarray(stats["total_contrib"], dtype=np.float32),
        "obj_contrib_ratio": np.asarray(stats["obj_contrib_ratio"], dtype=np.float32),
        "bg_contrib_ratio": np.asarray(stats["bg_contrib_ratio"], dtype=np.float32),
        "suggested_edit_gate": np.asarray(stats["suggested_edit_gate"], dtype=np.float32),
        "visible_views": np.asarray(stats["visible_views"], dtype=np.int32),
        "target_views": np.asarray(stats["target_views"], dtype=np.int32),
        "obj_contrib_map": reshape_child_array(stats["obj_contrib"], num_anchors, n_offsets),
        "bg_contrib_map": reshape_child_array(stats["bg_contrib"], num_anchors, n_offsets),
        "total_contrib_map": reshape_child_array(stats["total_contrib"], num_anchors, n_offsets),
        "obj_contrib_ratio_map": reshape_child_array(
            stats["obj_contrib_ratio"], num_anchors, n_offsets
        ),
        "bg_contrib_ratio_map": reshape_child_array(
            stats["bg_contrib_ratio"], num_anchors, n_offsets
        ),
        "suggested_edit_gate_map": reshape_child_array(
            stats["suggested_edit_gate"], num_anchors, n_offsets
        ),
        "visible_views_map": reshape_child_array(stats["visible_views"], num_anchors, n_offsets, dtype=np.int32),
        "target_views_map": reshape_child_array(stats["target_views"], num_anchors, n_offsets, dtype=np.int32),
    }
    np.savez_compressed(output_dir / "child_edit_gate.npz", **payload)

    summary = dict(stats["summary"])
    summary["class_names"] = list(class_names)
    summary["mask_root"] = str(mask_root)
    with open(output_dir / "child_edit_gate_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def infer_multiview_delete_anchor_ids(
    cameras,
    gaussians,
    pipe_args,
    background,
    mask_root,
    class_names,
    target_labels,
    anchor_probabilities,
    min_views=2,
    min_target_prob=0.2,
    max_views=0,
):
    if not mask_root:
        raise ValueError("mask_root is required for multiview deletion.")

    target_labels = list(target_labels or [])
    if not target_labels:
        raise ValueError("target_labels must not be empty for multiview deletion.")

    mask_provider = MaskLabelProvider(mask_root, class_names[:-1] if "background" in class_names else class_names)
    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    for label_name in target_labels:
        if label_name not in label_to_idx:
            raise ValueError(f"Unknown label '{label_name}'. Available labels: {class_names}")

    num_anchors = int(gaussians.get_anchor.shape[0])
    view_hits = np.zeros((num_anchors,), dtype=np.int32)
    pixel_hits = np.zeros((num_anchors,), dtype=np.int32)
    visible_views = np.zeros((num_anchors,), dtype=np.int32)
    views_used = []

    if max_views and max_views > 0:
        cameras = cameras[:max_views]

    for camera in cameras:
        frame_label = mask_provider.get_label(
            camera.image_name,
            int(camera.image_width),
            int(camera.image_height),
            device="cpu",
        ).numpy()

        target_mask = np.zeros_like(frame_label, dtype=bool)
        for label_name in target_labels:
            target_mask |= frame_label == label_to_idx[label_name]
        if not np.any(target_mask):
            continue

        projected = _collect_projected_anchor_hits(camera, gaussians, pipe_args, background)
        visible_anchor_ids = projected["visible_anchor_ids"]
        if visible_anchor_ids.size > 0:
            visible_views[np.unique(visible_anchor_ids)] += 1

        parent_anchor_ids = projected["parent_anchor_ids"]
        if parent_anchor_ids.size == 0:
            continue

        hit = target_mask[projected["py"], projected["px"]]
        if not np.any(hit):
            continue

        hit_anchor_ids = parent_anchor_ids[hit]
        unique_anchor_ids, counts = np.unique(hit_anchor_ids, return_counts=True)
        view_hits[unique_anchor_ids] += 1
        pixel_hits[unique_anchor_ids] += counts.astype(np.int32)
        views_used.append(camera.image_name)

    target_prob = np.zeros((num_anchors,), dtype=np.float32)
    for label_name in target_labels:
        target_prob += anchor_probabilities[:, label_to_idx[label_name]].detach().cpu().numpy()

    delete_mask = (view_hits >= int(min_views)) & (target_prob >= float(min_target_prob))
    delete_anchor_ids = np.nonzero(delete_mask)[0].astype(np.int64)

    summary = {
        "mode": "multiview",
        "target_labels": target_labels,
        "views_considered": int(len(cameras)),
        "views_used": views_used,
        "min_views": int(min_views),
        "min_target_prob": float(min_target_prob),
        "delete_anchor_count": int(delete_anchor_ids.size),
        "max_view_hits": int(view_hits.max()) if view_hits.size > 0 else 0,
        "max_pixel_hits": int(pixel_hits.max()) if pixel_hits.size > 0 else 0,
    }

    return {
        "delete_anchor_ids": delete_anchor_ids,
        "view_hits": view_hits,
        "pixel_hits": pixel_hits,
        "visible_views": visible_views,
        "target_prob": target_prob,
        "summary": summary,
    }


def compute_anchor_multiview_pseudo_labels(
    cameras,
    gaussians,
    pipe_args,
    background,
    mask_root,
    class_names,
    max_views=0,
    min_views=2,
    min_pixels=32,
    min_ratio=0.6,
    include_background=True,
    auxiliary_class_name=None,
    min_margin=0.0,
):
    if not mask_root:
        raise ValueError("mask_root is required for anchor pseudo-label generation.")

    class_names = list(class_names)
    output_class_names = list(class_names)
    auxiliary_idx = None
    if auxiliary_class_name:
        auxiliary_class_name = str(auxiliary_class_name)
        if auxiliary_class_name in output_class_names:
            raise ValueError(
                f"auxiliary_class_name {auxiliary_class_name!r} already exists in class_names."
            )
        auxiliary_idx = len(output_class_names)
        output_class_names.append(auxiliary_class_name)
    num_classes = int(len(class_names))
    background_idx = class_names.index("background") if "background" in class_names else None
    mask_provider = MaskLabelProvider(
        mask_root,
        class_names[:-1] if background_idx is not None else class_names,
    )

    num_anchors = int(gaussians.get_anchor.shape[0])
    pixel_hits = np.zeros((num_anchors, num_classes), dtype=np.int32)
    view_hits = np.zeros((num_anchors, num_classes), dtype=np.int32)
    visible_views = np.zeros((num_anchors,), dtype=np.int32)
    views_used = []

    if max_views and max_views > 0:
        cameras = cameras[:max_views]

    for camera in cameras:
        frame_label = mask_provider.get_label(
            camera.image_name,
            int(camera.image_width),
            int(camera.image_height),
            device="cpu",
        ).numpy()

        projected = _collect_projected_anchor_hits(camera, gaussians, pipe_args, background)
        visible_anchor_ids = projected["visible_anchor_ids"]
        if visible_anchor_ids.size > 0:
            visible_views[np.unique(visible_anchor_ids)] += 1

        parent_anchor_ids = projected["parent_anchor_ids"]
        if parent_anchor_ids.size == 0:
            continue

        hit_labels = frame_label[projected["py"], projected["px"]].astype(np.int64, copy=False)
        valid = (hit_labels >= 0) & (hit_labels < num_classes)
        if not include_background and background_idx is not None:
            valid &= hit_labels != int(background_idx)
        if not np.any(valid):
            continue

        valid_anchor_ids = parent_anchor_ids[valid].astype(np.int64, copy=False)
        valid_labels = hit_labels[valid].astype(np.int64, copy=False)
        np.add.at(pixel_hits, (valid_anchor_ids, valid_labels), 1)

        unique_pairs = np.unique(valid_anchor_ids * num_classes + valid_labels)
        pair_anchor_ids = unique_pairs // num_classes
        pair_label_ids = unique_pairs % num_classes
        view_hits[pair_anchor_ids, pair_label_ids] += 1
        views_used.append(camera.image_name)

    total_hits = pixel_hits.sum(axis=1)
    best_labels = pixel_hits.argmax(axis=1).astype(np.int64, copy=False)
    best_counts = pixel_hits[np.arange(num_anchors), best_labels]
    best_view_hits = view_hits[np.arange(num_anchors), best_labels]
    if num_classes > 1:
        second_best_counts = np.partition(pixel_hits, kth=num_classes - 2, axis=1)[:, -2]
    else:
        second_best_counts = np.zeros((num_anchors,), dtype=np.int32)
    best_ratio = np.divide(
        best_counts.astype(np.float32),
        np.maximum(total_hits.astype(np.float32), 1.0),
        out=np.zeros((num_anchors,), dtype=np.float32),
        where=total_hits > 0,
    )
    best_margin = np.divide(
        (best_counts - second_best_counts).astype(np.float32),
        np.maximum(total_hits.astype(np.float32), 1.0),
        out=np.zeros((num_anchors,), dtype=np.float32),
        where=total_hits > 0,
    )
    base_soft_targets = np.divide(
        pixel_hits.astype(np.float32),
        np.maximum(total_hits[:, None].astype(np.float32), 1.0),
        out=np.zeros((num_anchors, num_classes), dtype=np.float32),
        where=total_hits[:, None] > 0,
    )

    pseudo_labels = np.full((num_anchors,), -1, dtype=np.int64)
    pseudo_weights = np.zeros((num_anchors,), dtype=np.float32)
    strong = (
        (total_hits > 0)
        & (best_view_hits >= int(min_views))
        & (best_counts >= int(min_pixels))
        & (best_ratio >= float(min_ratio))
        & (best_margin >= float(min_margin))
    )
    if not include_background and background_idx is not None:
        strong &= best_labels != int(background_idx)
    pseudo_labels[strong] = best_labels[strong]

    if auxiliary_idx is not None:
        ambiguous = (total_hits > 0) & (~strong) & (visible_views >= int(min_views))
        pseudo_labels[ambiguous] = int(auxiliary_idx)
    else:
        ambiguous = np.zeros((num_anchors,), dtype=bool)

    support_scale = np.clip(
        best_counts.astype(np.float32) / max(float(min_pixels), 1.0),
        0.0,
        1.0,
    )
    pseudo_weights[strong] = best_ratio[strong] * support_scale[strong]
    if auxiliary_idx is not None and np.any(ambiguous):
        ambiguity_score = np.clip(
            (1.0 - best_ratio[ambiguous]) + np.maximum(float(min_margin) - best_margin[ambiguous], 0.0),
            0.0,
            1.0,
        )
        pseudo_weights[ambiguous] = np.clip(
            support_scale[ambiguous] * np.maximum(ambiguity_score, 0.25),
            0.0,
            1.0,
        )

    pseudo_soft_targets = np.zeros((num_anchors, len(output_class_names)), dtype=np.float32)
    valid_soft = pseudo_weights > 0
    if np.any(valid_soft):
        pseudo_soft_targets[valid_soft, :num_classes] = base_soft_targets[valid_soft]
    if auxiliary_idx is not None and np.any(ambiguous):
        garbage_mass = np.clip(
            (1.0 - best_ratio[ambiguous]) + np.maximum(float(min_margin) - best_margin[ambiguous], 0.0),
            0.25,
            0.95,
        ).astype(np.float32, copy=False)
        pseudo_soft_targets[ambiguous, :num_classes] *= (1.0 - garbage_mass[:, None])
        pseudo_soft_targets[ambiguous, int(auxiliary_idx)] = garbage_mass
    if np.any(valid_soft):
        row_sum = pseudo_soft_targets[valid_soft].sum(axis=1, keepdims=True)
        pseudo_soft_targets[valid_soft] = np.divide(
            pseudo_soft_targets[valid_soft],
            np.maximum(row_sum, 1e-8),
            out=np.zeros_like(pseudo_soft_targets[valid_soft]),
            where=row_sum > 0,
        )

    labeled_class_counts = {}
    for class_idx, class_name in enumerate(output_class_names):
        labeled_class_counts[class_name] = int(np.count_nonzero(pseudo_labels == class_idx))

    summary = {
        "mode": "anchor_multiview_pseudo_labels",
        "mask_root": str(mask_root),
        "views_considered": int(len(cameras)),
        "views_used": views_used,
        "num_anchors": int(num_anchors),
        "min_views": int(min_views),
        "min_pixels": int(min_pixels),
        "min_ratio": float(min_ratio),
        "min_margin": float(min_margin),
        "include_background": bool(include_background),
        "auxiliary_class_name": auxiliary_class_name or "",
        "labeled_anchor_count": int(np.count_nonzero(pseudo_labels >= 0)),
        "labeled_anchor_fraction": float(np.count_nonzero(pseudo_labels >= 0) / max(num_anchors, 1)),
        "labeled_class_counts": labeled_class_counts,
        "max_total_hits": int(total_hits.max()) if total_hits.size > 0 else 0,
        "max_best_ratio": float(best_ratio.max()) if best_ratio.size > 0 else 0.0,
    }

    return {
        "output_class_names": output_class_names,
        "pseudo_labels": pseudo_labels,
        "pseudo_weights": pseudo_weights,
        "pixel_hits": pixel_hits,
        "view_hits": view_hits,
        "visible_views": visible_views,
        "best_labels": best_labels,
        "best_counts": best_counts,
        "best_view_hits": best_view_hits,
        "best_ratio": best_ratio,
        "best_margin": best_margin,
        "second_best_counts": second_best_counts,
        "summary": summary,
        "pseudo_soft_targets": pseudo_soft_targets.astype(np.float32, copy=False),
    }


def compute_multiclass_child_pseudo_labels_exact(
    cameras,
    gaussians,
    pipe_args,
    background,
    mask_root,
    class_names,
    max_views=0,
    min_views=2,
    min_score=0.6,
    min_margin=0.15,
    min_total_contrib=1e-8,
    auxiliary_class_name=None,
):
    if not mask_root:
        raise ValueError("mask_root is required for child pseudo-label generation.")

    class_names = list(class_names)
    if not class_names:
        raise ValueError("class_names must not be empty for child pseudo-label generation.")

    output_class_names = list(class_names)
    auxiliary_idx = None
    if auxiliary_class_name:
        auxiliary_class_name = str(auxiliary_class_name)
        if auxiliary_class_name in output_class_names:
            raise ValueError(
                f"auxiliary_class_name {auxiliary_class_name!r} already exists in class_names."
            )
        auxiliary_idx = len(output_class_names)
        output_class_names.append(auxiliary_class_name)

    per_class_stats = []
    for class_name in class_names:
        per_class_stats.append(
            compute_multiview_child_edit_stats_exact(
                cameras,
                gaussians,
                pipe_args,
                background,
                mask_root,
                class_names,
                target_labels=[class_name],
                max_views=max_views,
            )
        )

    reference_stats = per_class_stats[0]
    num_children = int(reference_stats["child_ids"].shape[0])
    num_anchors = int(reference_stats["summary"]["num_anchors"])
    n_offsets = int(reference_stats["summary"]["n_offsets"])

    visible_views = np.asarray(reference_stats["visible_views"], dtype=np.int32)
    total_contrib = np.asarray(reference_stats["total_contrib"], dtype=np.float32)
    target_view_matrix = np.stack(
        [np.asarray(stats["target_views"], dtype=np.int32) for stats in per_class_stats],
        axis=1,
    )
    obj_ratio_matrix = np.stack(
        [np.asarray(stats["obj_contrib_ratio"], dtype=np.float32) for stats in per_class_stats],
        axis=1,
    )
    support_scale = np.clip(
        target_view_matrix.astype(np.float32) / max(float(min_views), 1.0),
        0.0,
        1.0,
    )
    class_scores = obj_ratio_matrix * support_scale
    best_labels = class_scores.argmax(axis=1).astype(np.int64, copy=False)
    best_scores = class_scores[np.arange(num_children), best_labels]
    if len(class_names) > 1:
        second_best_scores = np.partition(class_scores, kth=len(class_names) - 2, axis=1)[:, -2]
    else:
        second_best_scores = np.zeros((num_children,), dtype=np.float32)
    best_margins = best_scores - second_best_scores

    pseudo_labels = np.full((num_children,), -1, dtype=np.int64)
    pseudo_weights = np.zeros((num_children,), dtype=np.float32)
    valid_support = (visible_views >= int(min_views)) & (total_contrib >= float(min_total_contrib))
    strong = valid_support & (best_scores >= float(min_score)) & (best_margins >= float(min_margin))
    pseudo_labels[strong] = best_labels[strong]
    pseudo_weights[strong] = np.clip(best_scores[strong], 0.0, 1.0)

    if auxiliary_idx is not None:
        ambiguous = valid_support & (~strong)
        pseudo_labels[ambiguous] = int(auxiliary_idx)
        ambiguity_score = np.clip(
            (1.0 - best_scores[ambiguous]) + np.maximum(float(min_margin) - best_margins[ambiguous], 0.0),
            0.0,
            1.0,
        )
        pseudo_weights[ambiguous] = np.clip(np.maximum(ambiguity_score, 0.25), 0.0, 1.0)
    else:
        ambiguous = np.zeros((num_children,), dtype=bool)

    base_soft_targets = np.divide(
        class_scores.astype(np.float32),
        np.maximum(class_scores.sum(axis=1, keepdims=True).astype(np.float32), 1e-8),
        out=np.zeros((num_children, len(class_names)), dtype=np.float32),
        where=class_scores.sum(axis=1, keepdims=True) > 0,
    )
    pseudo_soft_targets = np.zeros((num_children, len(output_class_names)), dtype=np.float32)
    valid_soft = pseudo_weights > 0
    if np.any(valid_soft):
        pseudo_soft_targets[valid_soft, : len(class_names)] = base_soft_targets[valid_soft]
    if auxiliary_idx is not None and np.any(ambiguous):
        garbage_mass = np.clip(
            np.maximum(
                np.clip(
                    (1.0 - best_scores[ambiguous]) + np.maximum(float(min_margin) - best_margins[ambiguous], 0.0),
                    0.0,
                    1.0,
                ),
                0.25,
            ),
            0.25,
            0.95,
        ).astype(np.float32, copy=False)
        pseudo_soft_targets[ambiguous, : len(class_names)] *= (1.0 - garbage_mass[:, None])
        pseudo_soft_targets[ambiguous, int(auxiliary_idx)] = garbage_mass
    if np.any(valid_soft):
        row_sum = pseudo_soft_targets[valid_soft].sum(axis=1, keepdims=True)
        pseudo_soft_targets[valid_soft] = np.divide(
            pseudo_soft_targets[valid_soft],
            np.maximum(row_sum, 1e-8),
            out=np.zeros_like(pseudo_soft_targets[valid_soft]),
            where=row_sum > 0,
        )

    label_map = pseudo_labels.reshape(num_anchors, n_offsets)
    weight_map = pseudo_weights.reshape(num_anchors, n_offsets)
    soft_target_map = pseudo_soft_targets.reshape(num_anchors, n_offsets, len(output_class_names))
    score_map = class_scores.reshape(num_anchors, n_offsets, len(class_names))
    child_visible_map = visible_views.reshape(num_anchors, n_offsets)

    labeled_child_mask = pseudo_labels >= 0
    labeled_child_weights = np.where(labeled_child_mask, pseudo_weights, 0.0).astype(np.float32, copy=False)
    num_output_classes = len(output_class_names)
    anchor_vote_scores = np.zeros((num_anchors, num_output_classes), dtype=np.float32)
    for class_idx in range(num_output_classes):
        class_mask = pseudo_labels == class_idx
        if np.any(class_mask):
            np.add.at(anchor_vote_scores[:, class_idx], reference_stats["anchor_ids"][class_mask], labeled_child_weights[class_mask])

    anchor_total_vote = anchor_vote_scores.sum(axis=1)
    anchor_best_labels = anchor_vote_scores.argmax(axis=1).astype(np.int64, copy=False)
    anchor_best_scores = np.divide(
        anchor_vote_scores[np.arange(num_anchors), anchor_best_labels],
        np.maximum(anchor_total_vote, 1e-6),
        out=np.zeros((num_anchors,), dtype=np.float32),
        where=anchor_total_vote > 0,
    )
    if num_output_classes > 1:
        anchor_second_best_scores = np.partition(anchor_vote_scores, kth=num_output_classes - 2, axis=1)[:, -2]
        anchor_second_best_scores = np.divide(
            anchor_second_best_scores,
            np.maximum(anchor_total_vote, 1e-6),
            out=np.zeros((num_anchors,), dtype=np.float32),
            where=anchor_total_vote > 0,
        )
    else:
        anchor_second_best_scores = np.zeros((num_anchors,), dtype=np.float32)
    anchor_best_margins = anchor_best_scores - anchor_second_best_scores
    anchor_labeled_children = (label_map >= 0).sum(axis=1).astype(np.int32)

    anchor_pseudo_labels = np.full((num_anchors,), -1, dtype=np.int64)
    anchor_pseudo_weights = np.zeros((num_anchors,), dtype=np.float32)
    anchor_strong = (
        (anchor_total_vote > 1e-8)
        & (anchor_best_scores >= float(min_score))
        & (anchor_best_margins >= float(min_margin))
    )
    anchor_pseudo_labels[anchor_strong] = anchor_best_labels[anchor_strong]
    anchor_pseudo_weights[anchor_strong] = anchor_best_scores[anchor_strong]
    if auxiliary_idx is not None:
        anchor_ambiguous = (anchor_total_vote > 1e-8) & (~anchor_strong)
        anchor_pseudo_labels[anchor_ambiguous] = int(auxiliary_idx)
        anchor_ambiguity = np.clip(
            (1.0 - anchor_best_scores[anchor_ambiguous])
            + np.maximum(float(min_margin) - anchor_best_margins[anchor_ambiguous], 0.0),
            0.0,
            1.0,
        )
        anchor_pseudo_weights[anchor_ambiguous] = np.clip(
            np.maximum(anchor_ambiguity, 0.25),
            0.0,
            1.0,
        )

    child_class_counts = {
        class_name: int(np.count_nonzero(pseudo_labels == class_idx))
        for class_idx, class_name in enumerate(output_class_names)
    }
    anchor_class_counts = {
        class_name: int(np.count_nonzero(anchor_pseudo_labels == class_idx))
        for class_idx, class_name in enumerate(output_class_names)
    }
    summary = {
        "mode": "multiclass_child_pseudo_labels_exact",
        "mask_root": str(mask_root),
        "views_considered": int(reference_stats["summary"]["views_considered"]),
        "views_used": reference_stats["summary"]["views_used"],
        "num_anchors": int(num_anchors),
        "n_offsets": int(n_offsets),
        "num_children": int(num_children),
        "min_views": int(min_views),
        "min_score": float(min_score),
        "min_margin": float(min_margin),
        "min_total_contrib": float(min_total_contrib),
        "auxiliary_class_name": auxiliary_class_name or "",
        "labeled_child_count": int(np.count_nonzero(labeled_child_mask)),
        "labeled_child_fraction": float(np.count_nonzero(labeled_child_mask) / max(num_children, 1)),
        "child_class_counts": child_class_counts,
        "labeled_anchor_count": int(np.count_nonzero(anchor_pseudo_labels >= 0)),
        "labeled_anchor_fraction": float(np.count_nonzero(anchor_pseudo_labels >= 0) / max(num_anchors, 1)),
        "anchor_class_counts": anchor_class_counts,
    }

    return {
        "output_class_names": output_class_names,
        "child_ids": np.asarray(reference_stats["child_ids"], dtype=np.int64),
        "anchor_ids": np.asarray(reference_stats["anchor_ids"], dtype=np.int64),
        "offset_slots": np.asarray(reference_stats["offset_slots"], dtype=np.int32),
        "visible_views": visible_views,
        "total_contrib": total_contrib,
        "class_scores": class_scores.astype(np.float32, copy=False),
        "class_score_map": score_map.astype(np.float32, copy=False),
        "best_labels": best_labels,
        "best_scores": best_scores.astype(np.float32, copy=False),
        "best_margins": best_margins.astype(np.float32, copy=False),
        "pseudo_labels": pseudo_labels,
        "pseudo_weights": pseudo_weights,
        "pseudo_soft_targets": pseudo_soft_targets.astype(np.float32, copy=False),
        "pseudo_label_map": label_map,
        "pseudo_weight_map": weight_map,
        "pseudo_soft_target_map": soft_target_map.astype(np.float32, copy=False),
        "anchor_pseudo_labels": anchor_pseudo_labels,
        "anchor_pseudo_weights": anchor_pseudo_weights,
        "anchor_vote_scores": anchor_vote_scores,
        "anchor_best_scores": anchor_best_scores,
        "anchor_best_margins": anchor_best_margins,
        "anchor_labeled_children": anchor_labeled_children,
        "child_visible_view_map": child_visible_map,
        "summary": summary,
    }


def subset_gaussians_inplace(gaussians, keep_mask):
    keep_mask = torch.as_tensor(keep_mask, dtype=torch.bool)

    def mask_for(tensor):
        return keep_mask.to(device=tensor.device)

    def subset_param(param):
        local_mask = mask_for(param)
        return torch.nn.Parameter(param.detach()[local_mask].contiguous().requires_grad_(False))

    def subset_buffer(name, reshape=None, fill_value=0.0):
        tensor = getattr(gaussians, name, None)
        if tensor is None or not torch.is_tensor(tensor) or tensor.numel() == 0:
            return

        local_mask = mask_for(tensor if reshape is None else gaussians.get_anchor)
        if reshape is None:
            subset = tensor[local_mask].contiguous()
        else:
            anchor_count = int(local_mask.shape[0])
            subset = tensor.view(anchor_count, reshape, *tensor.shape[1:])[local_mask].contiguous()
            subset = subset.view(-1, *tensor.shape[2:])
        setattr(gaussians, name, subset)

    gaussians._anchor = subset_param(gaussians._anchor)
    gaussians._offset = subset_param(gaussians._offset)
    gaussians._anchor_feat = subset_param(gaussians._anchor_feat)
    if hasattr(gaussians, "_semantic_feat") and torch.is_tensor(gaussians._semantic_feat) and gaussians._semantic_feat.numel() > 0:
        gaussians._semantic_feat = subset_param(gaussians._semantic_feat)
    gaussians._scaling = subset_param(gaussians._scaling)
    gaussians._rotation = subset_param(gaussians._rotation)
    gaussians._opacity = subset_param(gaussians._opacity)

    anchor_device = gaussians.get_anchor.device
    anchor_count = gaussians.get_anchor.shape[0]
    gaussians.max_radii2D = torch.zeros((anchor_count,), device=anchor_device, dtype=torch.float32)

    subset_buffer("opacity_accum")
    subset_buffer("anchor_demon")
    subset_buffer("offset_gradient_accum", reshape=gaussians.n_offsets)
    subset_buffer("offset_denom", reshape=gaussians.n_offsets)


def append_gaussians_inplace(
    gaussians,
    new_anchor,
    new_offset,
    new_anchor_feat,
    new_semantic_feat,
    new_scaling,
    new_rotation,
    new_opacity,
):
    def append_param(param, new_tensor):
        new_tensor = torch.as_tensor(new_tensor, dtype=param.dtype, device=param.device)
        return torch.nn.Parameter(
            torch.cat([param.detach(), new_tensor], dim=0).contiguous().requires_grad_(False)
        )

    new_anchor = torch.as_tensor(new_anchor, dtype=gaussians._anchor.dtype, device=gaussians._anchor.device)
    if new_anchor.numel() == 0:
        return

    gaussians._anchor = append_param(gaussians._anchor, new_anchor)
    gaussians._offset = append_param(gaussians._offset, new_offset)
    gaussians._anchor_feat = append_param(gaussians._anchor_feat, new_anchor_feat)
    if hasattr(gaussians, "_semantic_feat") and torch.is_tensor(gaussians._semantic_feat) and gaussians._semantic_feat.numel() > 0:
        gaussians._semantic_feat = append_param(gaussians._semantic_feat, new_semantic_feat)
    gaussians._scaling = append_param(gaussians._scaling, new_scaling)
    gaussians._rotation = append_param(gaussians._rotation, new_rotation)
    gaussians._opacity = append_param(gaussians._opacity, new_opacity)

    anchor_device = gaussians.get_anchor.device
    anchor_count = gaussians.get_anchor.shape[0]
    offset_count = anchor_count * gaussians.n_offsets
    gaussians.max_radii2D = torch.zeros((anchor_count,), device=anchor_device, dtype=torch.float32)

    if hasattr(gaussians, "opacity_accum") and torch.is_tensor(gaussians.opacity_accum):
        gaussians.opacity_accum = torch.zeros((anchor_count, 1), device=anchor_device, dtype=torch.float32)
    if hasattr(gaussians, "anchor_demon") and torch.is_tensor(gaussians.anchor_demon):
        gaussians.anchor_demon = torch.zeros((anchor_count, 1), device=anchor_device, dtype=torch.float32)
    if hasattr(gaussians, "offset_gradient_accum") and torch.is_tensor(gaussians.offset_gradient_accum):
        gaussians.offset_gradient_accum = torch.zeros((offset_count, 1), device=anchor_device, dtype=torch.float32)
    if hasattr(gaussians, "offset_denom") and torch.is_tensor(gaussians.offset_denom):
        gaussians.offset_denom = torch.zeros((offset_count, 1), device=anchor_device, dtype=torch.float32)


def load_camera_splits(saved_args, dataset_args):
    if os.path.exists(os.path.join(dataset_args.source_path, "sparse")):
        scene_info = sceneLoadTypeCallbacks["Colmap"](
            dataset_args.source_path, dataset_args.images, dataset_args.eval, dataset_args.lod
        )
    elif os.path.exists(os.path.join(dataset_args.source_path, "transforms_train.json")):
        scene_info = sceneLoadTypeCallbacks["Blender"](
            dataset_args.source_path, dataset_args.white_background, dataset_args.eval
        )
    else:
        raise RuntimeError(f"Could not recognize scene type under {dataset_args.source_path}")

    train_cameras = cameraList_from_camInfos(scene_info.train_cameras, 1.0, saved_args)
    test_cameras = cameraList_from_camInfos(scene_info.test_cameras, 1.0, saved_args)
    return {"train": train_cameras, "test": test_cameras}
