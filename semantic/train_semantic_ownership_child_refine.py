import json
import os
import shutil
import sys
import uuid
from argparse import ArgumentParser
from pathlib import Path
from random import randint

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .anchor_semantic_rendering import (
    ANCHOR_SEMANTIC_EMBEDDING_RENDERING,
    BASELINE_ANCHOR_SEMANTIC_RENDERING,
    BASELINE_ANCHOR_SEMANTIC_RENDERING_PLUS_3D_REG,
    SUPPORTED_SEMANTIC_VARIANTS,
    AnchorSemanticModel,
    build_rendered_semantic_target,
    compute_anchor_knn_consistency_loss,
    compute_child_semantic_regularizers,
    compute_class_weights,
    forward_anchor_semantics,
    get_anchor_semantic_input_dim,
    render_anchor_semantic_outputs,
    save_anchor_prediction_artifacts,
)
from arguments import ModelParams, OptimizationParams, PipelineParams, ParamGroup
from gaussian_renderer import (
    generate_neural_gaussians,
    prefilter_voxel,
    render,
)
from scene import Scene, GaussianModel
from .semantic_utils import MaskLabelProvider, load_flat_root_names
from .train_semantic_child_refine import (
    SemanticParams,
    evaluate_semantics,
    get_logger,
    install_output_capture,
    load_resume_state,
    log_metric_summary,
    metric_score,
    save_args,
    save_best_model_artifacts,
    save_metrics,
    build_semantic_head_payload,
    warmup_factor,
    resolve_child_refinement_schedule,
    resolve_semantic_feature_dim,
)
from .semantic_edit_utils import compute_anchor_multiview_pseudo_labels
from utils.general_utils import safe_state
from utils.graphics_utils import geom_transform_points
from utils.loss_utils import l1_loss, ssim


class OwnershipParams(ParamGroup):
    def __init__(self, parser):
        self.ownership_enabled = False
        self.ownership_weight = 1.0
        self.ownership_start_iteration = 0
        self.ownership_warmup = 0
        self.ownership_mode = "background_only"
        self.ownership_objective = "inside_penalty"
        self.ownership_labels = ""
        self.ownership_include_background = False
        self.ownership_background_group_weight = 1.0
        self.ownership_rules_path = ""
        self.ownership_target_label = "bear"
        self.ownership_background_label = "background"
        self.ownership_support_mask_root = ""
        self.ownership_support_mask_name = "big grey stone_obj_001.png"
        self.ownership_support_weight = 2.0
        self.ownership_require_support_mask = False
        self.ownership_detach_background_prob = False
        super().__init__(parser, "Ownership Parameters")


class FrameMaskProvider:
    def __init__(self, mask_root, mask_name, require_mask=False):
        self.mask_root = Path(mask_root)
        self.mask_name = str(mask_name)
        self.require_mask = bool(require_mask)
        self._cache = {}

    def _frame_dir(self, image_name):
        candidates = [
            self.mask_root / image_name,
            self.mask_root / image_name.replace("frame_", ""),
            self.mask_root / image_name.zfill(2),
            self.mask_root / image_name.zfill(5),
        ]
        for candidate in candidates:
            if candidate.is_dir():
                return candidate
        return candidates[0]

    def get_mask(self, image_name, width, height, device="cuda"):
        cache_key = (image_name, int(width), int(height))
        if cache_key not in self._cache:
            frame_dir = self._frame_dir(image_name)
            mask_path = frame_dir / self.mask_name
            if not mask_path.is_file():
                if self.require_mask:
                    raise FileNotFoundError(
                        f"Required ownership support mask not found for {image_name}: {mask_path}"
                    )
                arr = np.zeros((int(height), int(width)), dtype=bool)
            else:
                mask = Image.open(mask_path).convert("L")
                if mask.size != (int(width), int(height)):
                    mask = mask.resize((int(width), int(height)), Image.NEAREST)
                arr = np.array(mask, dtype=np.uint8) > 127
            self._cache[cache_key] = torch.from_numpy(arr)
        return self._cache[cache_key].to(device=device, non_blocking=True)


try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("PIL is required for ownership mask loading.") from exc


SUPPORTED_OWNERSHIP_MODES = {
    "background_only",
    "all_non_target",
    "other_foreground",
    "mask_rules",
}

SUPPORTED_OWNERSHIP_OBJECTIVES = {
    "inside_penalty",
    "outside_target",
    "outside_target_opacity_ratio",
}

SUPPORTED_CONTRASTIVE_GRADIENT_MODES = {
    "full_render_chain",
    "head_only",
}


def parse_name_list(raw_value):
    if not raw_value:
        return []
    return [item.strip() for item in str(raw_value).split(",") if item.strip()]


def normalize_contrastive_gradient_mode(raw_mode):
    mode = str(raw_mode or "full_render_chain").strip().lower()
    if mode not in SUPPORTED_CONTRASTIVE_GRADIENT_MODES:
        raise ValueError(
            f"Unsupported semantic_contrastive_gradient_mode {mode!r}. "
            f"Expected one of {sorted(SUPPORTED_CONTRASTIVE_GRADIENT_MODES)!r}."
        )
    return mode


def refresh_anchor_pseudo_label_cache(
    scene,
    gaussians,
    pipe,
    background,
    class_names,
    sem,
):
    cameras = scene.getTrainCameras().copy()
    result = compute_anchor_multiview_pseudo_labels(
        cameras,
        gaussians,
        pipe,
        background,
        sem.mask_root,
        class_names,
        max_views=int(getattr(sem, "semantic_anchor_pseudo_max_views", 0)),
        min_views=int(getattr(sem, "semantic_anchor_pseudo_min_views", 2)),
        min_pixels=int(getattr(sem, "semantic_anchor_pseudo_min_pixels", 32)),
        min_ratio=float(getattr(sem, "semantic_anchor_pseudo_min_ratio", 0.6)),
        include_background=bool(
            getattr(sem, "semantic_anchor_pseudo_include_background", True)
        ),
    )
    return {
        "iteration": None,
        "anchor_count": int(gaussians.get_anchor.shape[0]),
        "labels": torch.as_tensor(
            result["pseudo_labels"], dtype=torch.long, device="cuda"
        ),
        "weights": torch.as_tensor(
            result["pseudo_weights"], dtype=torch.float32, device="cuda"
        ),
        "summary": result["summary"],
    }


def compute_anchor_pseudo_label_loss(anchor_logits, pseudo_labels, pseudo_weights=None):
    valid = pseudo_labels >= 0
    if not torch.any(valid):
        zero = torch.zeros((), device=anchor_logits.device, dtype=anchor_logits.dtype)
        return zero, {"labeled_anchors": 0, "mean_weight": 0.0}

    per_anchor_loss = F.cross_entropy(
        anchor_logits[valid],
        pseudo_labels[valid],
        reduction="none",
    )
    if pseudo_weights is not None:
        weights = pseudo_weights[valid].to(
            device=per_anchor_loss.device,
            dtype=per_anchor_loss.dtype,
        ).clamp_min(0.0)
        loss = (per_anchor_loss * weights).sum() / weights.sum().clamp_min(1e-6)
        mean_weight = float(weights.mean().item())
    else:
        loss = per_anchor_loss.mean()
        mean_weight = 1.0
    return loss, {
        "labeled_anchors": int(valid.sum().item()),
        "mean_weight": mean_weight,
    }


def load_ownership_rule_specs(rules_path):
    with open(rules_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict):
        rules = payload.get("rules")
        if rules is None:
            raise ValueError(
                f"ownership_rules_path={rules_path!r} must contain a top-level 'rules' list "
                "or be a JSON list directly."
            )
    elif isinstance(payload, list):
        rules = payload
    else:
        raise ValueError(
            f"ownership_rules_path={rules_path!r} must decode to a dict or list, got "
            f"{type(payload).__name__}."
        )

    if not isinstance(rules, list) or not rules:
        raise ValueError(
            f"ownership_rules_path={rules_path!r} does not contain any ownership rules."
        )
    return rules


def normalize_penalized_labels(raw_labels):
    if isinstance(raw_labels, str):
        return parse_name_list(raw_labels)
    if isinstance(raw_labels, (list, tuple)):
        return [str(label).strip() for label in raw_labels if str(label).strip()]
    raise ValueError(
        "penalized_labels must be a comma-separated string or a list of strings."
    )


def build_ownership_groups(class_names, sem, own, logger):
    mode = str(getattr(own, "ownership_mode", "background_only") or "background_only").strip().lower()
    if mode not in SUPPORTED_OWNERSHIP_MODES:
        raise ValueError(
            f"Unsupported ownership_mode {mode!r}. "
            f"Expected one of {sorted(SUPPORTED_OWNERSHIP_MODES)!r}."
        )
    objective = str(
        getattr(own, "ownership_objective", "inside_penalty") or "inside_penalty"
    ).strip().lower()
    if objective not in SUPPORTED_OWNERSHIP_OBJECTIVES:
        raise ValueError(
            f"Unsupported ownership_objective {objective!r}. "
            f"Expected one of {sorted(SUPPORTED_OWNERSHIP_OBJECTIVES)!r}."
        )

    background_name = str(getattr(own, "ownership_background_label", "background") or "").strip()
    support_mask_root = (
        str(getattr(own, "ownership_support_mask_root", "") or "").strip()
        or sem.mask_root
    )
    background_idx = class_names.index(background_name) if background_name in class_names else None
    label_to_idx = {name: idx for idx, name in enumerate(class_names)}

    if mode == "background_only":
        if own.ownership_target_label not in class_names:
            raise ValueError(
                f"ownership_target_label {own.ownership_target_label!r} not found in classes {class_names!r}"
            )
        if background_idx is None:
            raise ValueError(
                f"ownership_background_label {background_name!r} not found in classes {class_names!r}"
            )
        support_provider = FrameMaskProvider(
            support_mask_root,
            own.ownership_support_mask_name,
            require_mask=bool(own.ownership_require_support_mask),
        )
        groups = [
            {
                "label": own.ownership_target_label,
                "target_idx": class_names.index(own.ownership_target_label),
                "target_provider": None,
                "target_kind": "semantic_label",
                "target_mask_name": None,
                "target_mask_root": None,
                "owner_idx": class_names.index(own.ownership_target_label),
                "penalty_indices": (background_idx,),
                "support_provider": support_provider,
                "support_mask_name": own.ownership_support_mask_name,
                "support_mask_root": support_mask_root,
                "support_weight": float(own.ownership_support_weight),
            }
        ]
        logger.info(
            "Ownership loss: enabled mode=%s objective=%s weight=%.4f start=%d warmup=%d target=%s penalized=%s support_mask_root=%s support_mask=%s support_weight=%.4f detach_bg_prob=%s",
            mode,
            objective,
            float(own.ownership_weight),
            int(own.ownership_start_iteration),
            int(own.ownership_warmup),
            own.ownership_target_label,
            [background_name],
            support_mask_root,
            own.ownership_support_mask_name,
            float(own.ownership_support_weight),
            bool(own.ownership_detach_background_prob),
        )
        return {
            "mode": mode,
            "objective": objective,
            "background_label": background_name,
            "support_mask_root": support_mask_root,
            "groups": groups,
            "ownership_labels": [own.ownership_target_label],
        }

    if mode == "mask_rules":
        rules_path = str(getattr(own, "ownership_rules_path", "") or "").strip()
        if not rules_path:
            raise ValueError(
                "ownership_mode='mask_rules' requires --ownership_rules_path."
            )
        rules = load_ownership_rule_specs(rules_path)
        groups = []
        for rule_idx, raw_rule in enumerate(rules):
            if not isinstance(raw_rule, dict):
                raise ValueError(
                    f"Ownership rule #{rule_idx} must be a JSON object, got {type(raw_rule).__name__}."
                )

            target_label = str(raw_rule.get("target_label", "") or "").strip()
            target_mask_name = str(raw_rule.get("target_mask_name", "") or "").strip()
            if bool(target_label) == bool(target_mask_name):
                raise ValueError(
                    f"Ownership rule #{rule_idx} must define exactly one of "
                    "'target_label' or 'target_mask_name'."
                )

            penalized_labels = normalize_penalized_labels(raw_rule.get("penalized_labels", []))
            if not penalized_labels:
                raise ValueError(
                    f"Ownership rule #{rule_idx} must define at least one penalized label."
                )
            unknown_labels = [name for name in penalized_labels if name not in label_to_idx]
            if unknown_labels:
                raise ValueError(
                    f"Ownership rule #{rule_idx} references unknown penalized labels "
                    f"{unknown_labels!r}; available classes: {class_names!r}"
                )
            penalty_indices = tuple(dict.fromkeys(label_to_idx[name] for name in penalized_labels))

            target_provider = None
            target_idx = None
            target_kind = "semantic_label"
            target_mask_root = None
            target_label_for_log = target_label
            owner_idx = None
            if target_label:
                if target_label not in label_to_idx:
                    raise ValueError(
                        f"Ownership rule #{rule_idx} target_label {target_label!r} is not in "
                        f"classes {class_names!r}"
                    )
                target_idx = label_to_idx[target_label]
                owner_idx = target_idx
            else:
                target_mask_root = str(raw_rule.get("target_mask_root", "") or "").strip() or sem.mask_root
                target_provider = FrameMaskProvider(
                    target_mask_root,
                    target_mask_name,
                    require_mask=bool(raw_rule.get("require_target_mask", False)),
                )
                target_kind = "mask_file"
                target_label_for_log = str(raw_rule.get("label", "") or "").strip() or Path(target_mask_name).stem
                owner_label = str(raw_rule.get("owner_label", "") or "").strip()
                if owner_label:
                    if owner_label not in label_to_idx:
                        raise ValueError(
                            f"Ownership rule #{rule_idx} owner_label {owner_label!r} is not in "
                            f"classes {class_names!r}"
                        )
                    owner_idx = label_to_idx[owner_label]
                elif objective in {"outside_target", "outside_target_opacity_ratio"}:
                    raise ValueError(
                        f"Ownership rule #{rule_idx} uses target_mask_name={target_mask_name!r} "
                        f"but ownership_objective={objective!r} requires owner_label so the "
                        "target semantic anchors to constrain are unambiguous."
                    )

            support_mask_name = str(raw_rule.get("support_mask_name", "") or "").strip()
            support_mask_root_rule = str(raw_rule.get("support_mask_root", "") or "").strip()
            support_provider = None
            if support_mask_name:
                support_provider = FrameMaskProvider(
                    support_mask_root_rule or sem.mask_root,
                    support_mask_name,
                    require_mask=bool(raw_rule.get("require_support_mask", False)),
                )

            groups.append(
                {
                    "label": target_label_for_log,
                    "target_idx": target_idx,
                    "target_provider": target_provider,
                    "target_kind": target_kind,
                    "target_mask_name": target_mask_name or None,
                    "target_mask_root": target_mask_root,
                    "owner_idx": owner_idx,
                    "penalty_indices": penalty_indices,
                    "support_provider": support_provider,
                    "support_mask_name": support_mask_name or None,
                    "support_mask_root": (support_mask_root_rule or sem.mask_root) if support_mask_name else None,
                    "support_weight": float(raw_rule.get("support_weight", 0.0)),
                }
            )

        logger.info(
            "Ownership loss: enabled mode=%s objective=%s weight=%.4f start=%d warmup=%d rules_path=%s detach_bg_prob=%s",
            mode,
            objective,
            float(own.ownership_weight),
            int(own.ownership_start_iteration),
            int(own.ownership_warmup),
            rules_path,
            bool(own.ownership_detach_background_prob),
        )
        logger.info(
            "Ownership loss group rules: %s",
            [
                {
                    "target": group["label"],
                    "target_kind": group["target_kind"],
                    "target_mask_name": group["target_mask_name"],
                    "owner_label": class_names[group["owner_idx"]] if group["owner_idx"] is not None else None,
                    "penalized": [class_names[idx] for idx in group["penalty_indices"]],
                    "support_mask_name": group["support_mask_name"],
                    "support_weight": group["support_weight"],
                }
                for group in groups
            ],
        )
        return {
            "mode": mode,
            "objective": objective,
            "background_label": background_name,
            "support_mask_root": support_mask_root,
            "rules_path": rules_path,
            "groups": groups,
            "ownership_labels": [group["label"] for group in groups],
        }

    include_background = bool(getattr(own, "ownership_include_background", False))
    background_group_weight = float(getattr(own, "ownership_background_group_weight", 1.0))
    ownership_labels = parse_name_list(getattr(own, "ownership_labels", ""))
    if ownership_labels:
        selected_labels = ownership_labels
    else:
        selected_labels = [name for name in class_names if name != background_name]
        if include_background and background_name:
            selected_labels.append(background_name)

    unknown_labels = [name for name in selected_labels if name not in class_names]
    if unknown_labels:
        raise ValueError(
            f"ownership_labels contains unknown classes {unknown_labels!r}; "
            f"available classes: {class_names!r}"
        )

    selected_labels = list(dict.fromkeys(selected_labels))
    if background_name and background_name in selected_labels:
        if objective not in {"outside_target", "outside_target_opacity_ratio"}:
            raise ValueError(
                "ownership_labels must not include the background label when using "
                f"ownership_objective={objective!r}."
            )
        if mode == "other_foreground":
            raise ValueError(
                "ownership_mode='other_foreground' does not support including the "
                "background label. Use ownership_mode='all_non_target' instead."
            )
    if not selected_labels:
        raise ValueError(
            f"No ownership labels available for ownership_mode={mode!r}. "
            "Populate hierarchy masks or pass --ownership_labels explicitly."
        )
    if mode == "other_foreground" and len(selected_labels) < 2:
        raise ValueError(
            "ownership_mode='other_foreground' requires at least two labels in ownership_labels "
            "or in the semantic class list."
        )

    groups = []
    for label_name in selected_labels:
        target_idx = label_to_idx[label_name]
        if mode == "all_non_target":
            penalty_indices = tuple(idx for idx in range(len(class_names)) if idx != target_idx)
        else:
            penalty_indices = tuple(label_to_idx[name] for name in selected_labels if name != label_name)
        if not penalty_indices:
            continue
        groups.append(
            {
                "label": label_name,
                "target_idx": target_idx,
                "target_provider": None,
                "target_kind": "semantic_label",
                "target_mask_name": None,
                "target_mask_root": None,
                "owner_idx": target_idx,
                "penalty_indices": penalty_indices,
                "support_provider": None,
                "support_mask_name": None,
                "support_mask_root": None,
                "support_weight": 0.0,
                "group_weight": (
                    background_group_weight if label_name == background_name else 1.0
                ),
            }
        )
    if not groups:
        raise ValueError(
            f"ownership_mode={mode!r} did not produce any valid ownership groups from labels "
            f"{selected_labels!r}."
        )

    logger.info(
        "Ownership loss: enabled mode=%s objective=%s weight=%.4f start=%d warmup=%d labels=%s detach_bg_prob=%s",
        mode,
        objective,
        float(own.ownership_weight),
        int(own.ownership_start_iteration),
        int(own.ownership_warmup),
        selected_labels,
        bool(own.ownership_detach_background_prob),
    )
    logger.info(
        "Ownership loss group rules: %s",
        [
            {
                "target": group["label"],
                "owner_label": class_names[group["owner_idx"]] if group["owner_idx"] is not None else None,
                "penalized": [class_names[idx] for idx in group["penalty_indices"]],
                "group_weight": float(group.get("group_weight", 1.0)),
            }
            for group in groups
        ],
    )
    return {
        "mode": mode,
        "objective": objective,
        "background_label": background_name,
        "support_mask_root": support_mask_root,
        "groups": groups,
        "ownership_labels": selected_labels,
        "include_background": include_background,
        "background_group_weight": background_group_weight,
    }


def collect_projected_ownership_inputs(
    viewpoint_camera,
    gaussians,
    pipe,
    visible_mask=None,
):
    zero = torch.zeros((), dtype=torch.float32, device=gaussians.get_anchor.device)
    stats = {
        "active_children": 0,
        "valid_children": 0,
    }

    if visible_mask is None:
        visible_mask = torch.ones(
            gaussians.get_anchor.shape[0],
            dtype=torch.bool,
            device=gaussians.get_anchor.device,
        )

    (
        xyz,
        _color,
        opacity,
        _scaling,
        _rot,
        _neural_opacity,
        selection_mask,
    ) = generate_neural_gaussians(
        viewpoint_camera,
        gaussians,
        visible_mask=visible_mask,
        is_training=True,
    )

    if xyz.numel() == 0:
        return None, stats

    visible_anchor_ids = torch.nonzero(visible_mask, as_tuple=False).squeeze(1)
    active_anchor_ids = visible_anchor_ids.repeat_interleave(gaussians.n_offsets)[selection_mask]
    active_opacity = opacity.view(-1)
    stats["active_children"] = int(active_anchor_ids.shape[0])

    clip_xyz = geom_transform_points(xyz, viewpoint_camera.full_proj_transform)
    cam_xyz = geom_transform_points(xyz, viewpoint_camera.world_view_transform)
    px = torch.round(
        ((clip_xyz[:, 0] + 1.0) * viewpoint_camera.image_width - 1.0) * 0.5
    ).long()
    py = torch.round(
        ((clip_xyz[:, 1] + 1.0) * viewpoint_camera.image_height - 1.0) * 0.5
    ).long()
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
        return None, stats

    stats["valid_children"] = int(torch.count_nonzero(valid).item())
    return {
        "active_anchor_ids": active_anchor_ids[valid],
        "opacity": active_opacity[valid],
        "px": px[valid],
        "py": py[valid],
        "zero": zero,
    }, stats


def compute_projected_ownership_loss(
    projected_inputs,
    target_mask,
    support_mask,
    anchor_signal_prob,
    support_weight=2.0,
    objective="inside_penalty",
):
    zero = torch.zeros((), dtype=torch.float32, device=anchor_signal_prob.device)
    stats = {
        "target_hits": 0,
        "support_hits": 0,
        "inside_hits": 0,
        "sample_weight": 0.0,
    }

    if target_mask.ndim != 2:
        raise ValueError("target_mask must be [H, W].")
    if support_mask is not None and support_mask.ndim != 2:
        raise ValueError("support_mask must be [H, W].")
    if projected_inputs is None:
        return zero, zero, zero, stats

    if objective not in SUPPORTED_OWNERSHIP_OBJECTIVES:
        raise ValueError(
            f"Unsupported ownership objective {objective!r}. "
            f"Expected one of {sorted(SUPPORTED_OWNERSHIP_OBJECTIVES)!r}."
        )

    active_anchor_ids = projected_inputs["active_anchor_ids"]
    px = projected_inputs["px"]
    py = projected_inputs["py"]
    opacity_valid = projected_inputs["opacity"]
    signal_prob = anchor_signal_prob[active_anchor_ids]

    if objective == "inside_penalty":
        target_hits = target_mask[py, px]
        inside_hits = None
    else:
        inside_hits = target_mask[py, px]
        target_hits = ~inside_hits
        stats["inside_hits"] = int(torch.count_nonzero(inside_hits).item())
    stats["target_hits"] = int(torch.count_nonzero(target_hits).item())
    if not torch.any(target_hits):
        return zero, zero, zero, stats

    target_hits_f = target_hits.to(dtype=opacity_valid.dtype)
    signal_opacity = signal_prob * opacity_valid
    if objective == "outside_target_opacity_ratio":
        inside_hits_f = inside_hits.to(dtype=opacity_valid.dtype)
        outside_mass = signal_opacity.mul(target_hits_f).sum()
        inside_mass = signal_opacity.mul(inside_hits_f).sum()
        target_loss = outside_mass / (outside_mass + inside_mass.detach()).clamp_min(1e-6)
        stats["sample_weight"] = float(torch.count_nonzero(inside_hits).item())
    else:
        target_loss = signal_opacity.mul(target_hits_f).sum() / target_hits_f.sum().clamp_min(1.0)
        stats["sample_weight"] = float(stats["target_hits"])

    support_loss = zero
    if objective == "inside_penalty" and support_mask is not None:
        support_hits = support_mask[py, px] & target_hits
        stats["support_hits"] = int(torch.count_nonzero(support_hits).item())
        if torch.any(support_hits):
            support_hits_f = support_hits.to(dtype=opacity_valid.dtype)
            support_loss = signal_opacity.mul(support_hits_f).sum() / support_hits_f.sum().clamp_min(1.0)

    total_loss = target_loss + float(support_weight) * support_loss
    return total_loss, target_loss, support_loss, stats


def compute_rendered_embedding_contrastive_loss(
    embedding_map,
    semantic_target,
    alpha=None,
    alpha_threshold=0.25,
    temperature=0.07,
    max_samples=384,
):
    if embedding_map is None:
        zero = torch.zeros((), dtype=torch.float32, device=semantic_target.device)
        return zero, {"sampled_pixels": 0, "sampled_classes": 0, "anchors_with_positive": 0}
    if embedding_map.ndim != 3:
        raise ValueError("embedding_map must be [embedding_dim, height, width].")
    if semantic_target.ndim != 2:
        raise ValueError("semantic_target must be [height, width].")

    zero = torch.zeros((), dtype=torch.float32, device=embedding_map.device)
    flat_target = semantic_target.reshape(-1)
    valid_mask = flat_target >= 0
    if alpha is not None:
        if alpha.ndim != 3:
            raise ValueError("alpha must be [1, height, width].")
        flat_alpha = alpha.reshape(-1)
        valid_mask = valid_mask & (flat_alpha >= float(alpha_threshold))
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
    if valid_idx.numel() < 2:
        return zero, {"sampled_pixels": 0, "sampled_classes": 0, "anchors_with_positive": 0}

    flat_embedding = embedding_map.permute(1, 2, 0).reshape(-1, embedding_map.shape[0])
    valid_labels = flat_target[valid_idx]
    unique_labels = torch.unique(valid_labels)
    if unique_labels.numel() == 0:
        return zero, {"sampled_pixels": 0, "sampled_classes": 0, "anchors_with_positive": 0}

    max_samples = max(2, int(max_samples))
    per_class_cap = max(1, max_samples // max(1, int(unique_labels.numel())))
    sampled_chunks = []
    for class_id in unique_labels.tolist():
        class_valid = valid_idx[valid_labels == int(class_id)]
        if class_valid.numel() == 0:
            continue
        take = min(int(class_valid.numel()), per_class_cap)
        perm = torch.randperm(class_valid.numel(), device=class_valid.device)[:take]
        sampled_chunks.append(class_valid[perm])
    if not sampled_chunks:
        return zero, {"sampled_pixels": 0, "sampled_classes": 0, "anchors_with_positive": 0}

    sampled_idx = torch.cat(sampled_chunks, dim=0)
    if sampled_idx.numel() > max_samples:
        trim = torch.randperm(sampled_idx.numel(), device=sampled_idx.device)[:max_samples]
        sampled_idx = sampled_idx[trim]
    if sampled_idx.numel() < 2:
        return zero, {"sampled_pixels": int(sampled_idx.numel()), "sampled_classes": int(unique_labels.numel()), "anchors_with_positive": 0}

    sampled_labels = flat_target[sampled_idx]
    sampled_embeddings = F.normalize(flat_embedding[sampled_idx], p=2, dim=1)
    logits = sampled_embeddings @ sampled_embeddings.t()
    logits = logits / max(float(temperature), 1e-6)
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()

    self_mask = torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
    positive_mask = sampled_labels[:, None].eq(sampled_labels[None, :]) & (~self_mask)
    positive_counts = positive_mask.sum(dim=1)
    valid_anchor_mask = positive_counts > 0
    if not torch.any(valid_anchor_mask):
        return zero, {
            "sampled_pixels": int(sampled_idx.numel()),
            "sampled_classes": int(torch.unique(sampled_labels).numel()),
            "anchors_with_positive": 0,
        }

    exp_logits = torch.exp(logits) * (~self_mask).to(dtype=logits.dtype)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    mean_log_prob_pos = (
        log_prob.mul(positive_mask.to(dtype=logits.dtype)).sum(dim=1)
        / positive_counts.clamp_min(1).to(dtype=logits.dtype)
    )
    loss = -mean_log_prob_pos[valid_anchor_mask].mean()
    return loss, {
        "sampled_pixels": int(sampled_idx.numel()),
        "sampled_classes": int(torch.unique(sampled_labels).numel()),
        "anchors_with_positive": int(torch.count_nonzero(valid_anchor_mask).item()),
    }


def seed_best_model_from_resume(
    model_path,
    resume_dir,
    best_iteration,
    best_split_name,
    best_score,
    logger,
):
    resume_dir = str(resume_dir or "").strip()
    if not resume_dir:
        return

    resume_dir = os.path.abspath(resume_dir)
    best_dir = os.path.join(model_path, "best_model")
    if os.path.abspath(best_dir) == resume_dir:
        return

    os.makedirs(best_dir, exist_ok=True)
    copied_any = False
    for entry in os.listdir(resume_dir):
        src = os.path.join(resume_dir, entry)
        dst = os.path.join(best_dir, entry)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
            copied_any = True
        elif os.path.isfile(src):
            shutil.copy2(src, dst)
            copied_any = True

    best_metrics_path = os.path.join(best_dir, "best_metrics.json")
    if not os.path.isfile(best_metrics_path) and best_iteration is not None:
        save_metrics(
            {
                "best_iteration": int(best_iteration),
                "best_split": best_split_name,
                "best_score": float(best_score),
            },
            best_metrics_path,
        )
        copied_any = True

    if copied_any:
        logger.info(
            "Seeded local best_model from resume checkpoint: %s -> %s",
            resume_dir,
            best_dir,
        )


def training(dataset, opt, pipe, sem, own, args, logger):
    if sem.semantic_variant not in SUPPORTED_SEMANTIC_VARIANTS:
        raise ValueError(
            "Unknown semantic_variant "
            f"{sem.semantic_variant!r}. Expected one of "
            f"{sorted(SUPPORTED_SEMANTIC_VARIANTS)!r}."
        )
    if sem.semantic_variant == BASELINE_ANCHOR_SEMANTIC_RENDERING_PLUS_3D_REG:
        sem.semantic_3d_reg_enabled = True
    if bool(getattr(sem, "semantic_use_anchor_xyz", True)):
        logger.info(
            "Feat-only semantic identity mode: overriding semantic_use_anchor_xyz=True -> False"
        )
    sem.semantic_use_anchor_xyz = False
    if bool(getattr(sem, "semantic_child_refinement_enabled", False)):
        if sem.semantic_variant != ANCHOR_SEMANTIC_EMBEDDING_RENDERING:
            raise ValueError(
                "semantic_child_refinement_enabled=True requires "
                "semantic_variant=anchor_semantic_embedding_rendering."
            )

    class_names = load_flat_root_names(sem.hierarchy_path)
    label_provider = MaskLabelProvider(
        sem.mask_root,
        class_names,
        synthetic_background_name=sem.synthetic_background_name,
    )
    class_names = label_provider.class_names
    logger.info("Semantic variant: %s", sem.semantic_variant)
    logger.info("Render-aware segmentation baseline: enabled")
    logger.info(
        "Embedding rendering path: %s",
        "enabled" if sem.semantic_variant == ANCHOR_SEMANTIC_EMBEDDING_RENDERING else "disabled",
    )
    logger.info(
        "Semantic anchor inputs: %s",
        "independent_semantic_feat"
        if bool(getattr(sem, "semantic_use_independent_anchor_feat", False))
        else "shared_anchor_feat",
    )
    logger.info(
        "Semantic anchor feature dim: %d",
        int(resolve_semantic_feature_dim(dataset, sem)),
    )
    if sem.semantic_variant == ANCHOR_SEMANTIC_EMBEDDING_RENDERING:
        logger.info("Semantic embedding dim: %d", int(sem.semantic_embedding_dim))
    child_refine_start, child_refine_warmup = resolve_child_refinement_schedule(sem)
    logger.info(
        "Child semantic refinement: enabled=%s hidden_dim=%d start=%d warmup=%d delta_l2=%.6f sibling_smooth=%.6f",
        bool(getattr(sem, "semantic_child_refinement_enabled", False)),
        int(getattr(sem, "semantic_child_refinement_hidden_dim", 64)),
        child_refine_start,
        child_refine_warmup,
        float(getattr(sem, "semantic_child_delta_reg_weight", 1e-3)),
        float(getattr(sem, "semantic_child_sibling_smoothness_weight", 1e-3)),
    )
    logger.info("Semantic classes: %s", class_names)
    logger.info(
        "3D regularization: enabled=%s type=%s weight=%.4f k=%d sample_size=%d interval=%d",
        bool(sem.semantic_3d_reg_enabled),
        sem.semantic_3d_reg_type,
        float(sem.semantic_3d_reg_weight),
        int(sem.semantic_3d_reg_k),
        int(sem.semantic_3d_reg_sample_size),
        int(sem.semantic_3d_reg_interval),
    )
    logger.info(
        "Rendered contrastive: enabled=%s weight=%.4f start=%d warmup=%d temperature=%.4f max_samples=%d alpha_threshold=%.3f gradient_mode=%s",
        bool(getattr(sem, "semantic_contrastive_enabled", False)),
        float(getattr(sem, "semantic_contrastive_weight", 0.1)),
        int(getattr(sem, "semantic_contrastive_start_iteration", sem.semantic_start_iteration)),
        int(getattr(sem, "semantic_contrastive_warmup", sem.semantic_warmup)),
        float(getattr(sem, "semantic_contrastive_temperature", 0.07)),
        int(getattr(sem, "semantic_contrastive_max_samples", 384)),
        float(getattr(sem, "semantic_contrastive_alpha_threshold", 0.25)),
        normalize_contrastive_gradient_mode(
            getattr(sem, "semantic_contrastive_gradient_mode", "full_render_chain")
        ),
    )
    logger.info(
        "Anchor pseudo-labels: enabled=%s weight=%.4f start=%d warmup=%d refresh=%d min_views=%d min_pixels=%d min_ratio=%.3f max_views=%d include_background=%s",
        bool(getattr(sem, "semantic_anchor_pseudo_enabled", False)),
        float(getattr(sem, "semantic_anchor_pseudo_weight", 0.5)),
        int(getattr(sem, "semantic_anchor_pseudo_start_iteration", sem.semantic_start_iteration)),
        int(getattr(sem, "semantic_anchor_pseudo_warmup", sem.semantic_warmup)),
        int(getattr(sem, "semantic_anchor_pseudo_refresh_interval", 500)),
        int(getattr(sem, "semantic_anchor_pseudo_min_views", 2)),
        int(getattr(sem, "semantic_anchor_pseudo_min_pixels", 32)),
        float(getattr(sem, "semantic_anchor_pseudo_min_ratio", 0.6)),
        int(getattr(sem, "semantic_anchor_pseudo_max_views", 48)),
        bool(getattr(sem, "semantic_anchor_pseudo_include_background", True)),
    )

    ownership_enabled = bool(own.ownership_enabled)
    ownership_config = None
    if ownership_enabled:
        ownership_config = build_ownership_groups(class_names, sem, own, logger)
        if sem.semantic_save_best_only:
            logger.warning(
                "semantic_save_best_only=True still selects checkpoints by semantic eval score only. "
                "Ownership-improving updates can be dropped if they do not improve mIoU; "
                "disable semantic_save_best_only when running ownership-focused training if you need the final weights."
            )
    else:
        logger.info("Ownership loss: disabled")

    gaussians = GaussianModel(
        dataset.feat_dim,
        dataset.n_offsets,
        dataset.voxel_size,
        dataset.update_depth,
        dataset.update_init_factor,
        dataset.update_hierachy_factor,
        dataset.use_feat_bank,
        dataset.appearance_dim,
        dataset.ratio,
        dataset.add_opacity_dist,
        dataset.add_cov_dist,
        dataset.add_color_dist,
        semantic_feat_dim=resolve_semantic_feature_dim(dataset, sem),
    )
    scene = Scene(dataset, gaussians, shuffle=False)
    resume_state = load_resume_state(dataset, gaussians, sem, logger)
    resume_iteration = int(resume_state["resume_iteration"])
    gaussians.training_setup(opt)
    gaussians.train()
    semantic_model = resume_state["semantic_model"]
    semantic_optimizer = None
    anchor_pseudo_cache = None
    best_score = float(resume_state["best_score"])
    best_iteration = resume_state["best_iteration"]
    best_split_name = resume_state["best_split_name"]
    if semantic_model is not None and sem.semantic_save_best_only:
        seed_best_model_from_resume(
            dataset.model_path,
            getattr(sem, "resume_checkpoint_dir", ""),
            best_iteration,
            best_split_name,
            best_score,
            logger,
        )
    if (
        semantic_model is not None
        and bool(getattr(sem, "semantic_child_refinement_enabled", False))
        and not bool(getattr(semantic_model, "uses_child_refinement", False))
    ):
        logger.warning(
            "Resumed semantic head does not include child refinement weights; "
            "continuing with the checkpoint architecture."
        )
    if semantic_model is not None:
        semantic_optimizer = torch.optim.Adam(
            semantic_model.parameters(), lr=sem.semantic_head_lr
        )

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)
    viewpoint_stack = None
    ema_loss = 0.0
    progress_bar = tqdm(
        total=opt.iterations,
        initial=resume_iteration,
        desc=f"Ownership semantic training ({sem.semantic_variant})",
    )
    last_progress = resume_iteration

    background = torch.tensor(
        [1, 1, 1] if dataset.white_background else [0, 0, 0],
        dtype=torch.float32,
        device="cuda",
    )

    for iteration in range(resume_iteration + 1, opt.iterations + 1):
        iter_start.record()
        gaussians.update_learning_rate(iteration)

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        retain_grad = iteration < opt.update_until
        voxel_visible_mask = prefilter_voxel(viewpoint_cam, gaussians, pipe, background)
        render_pkg = render(
            viewpoint_cam,
            gaussians,
            pipe,
            background,
            visible_mask=voxel_visible_mask,
            retain_grad=retain_grad,
        )

        image = render_pkg["render"]
        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter = render_pkg["visibility_filter"]
        offset_selection_mask = render_pkg.get("selection_mask")
        scaling = render_pkg["scaling"]
        opacity = render_pkg.get("neural_opacity")

        gt_image = viewpoint_cam.original_image.cuda()
        rgb_l1 = l1_loss(image, gt_image)
        rgb_ssim = 1.0 - ssim(image, gt_image)
        scaling_reg = scaling.prod(dim=1).mean()
        total_loss = (
            (1.0 - opt.lambda_dssim) * rgb_l1 + opt.lambda_dssim * rgb_ssim + 0.01 * scaling_reg
        )

        semantic_factor = warmup_factor(
            iteration, sem.semantic_start_iteration, sem.semantic_warmup
        )
        child_refinement_factor = warmup_factor(
            iteration,
            child_refine_start,
            child_refine_warmup,
        )
        contrastive_factor = warmup_factor(
            iteration,
            int(getattr(sem, "semantic_contrastive_start_iteration", sem.semantic_start_iteration)),
            int(getattr(sem, "semantic_contrastive_warmup", sem.semantic_warmup)),
        )
        anchor_pseudo_factor = warmup_factor(
            iteration,
            int(getattr(sem, "semantic_anchor_pseudo_start_iteration", sem.semantic_start_iteration)),
            int(getattr(sem, "semantic_anchor_pseudo_warmup", sem.semantic_warmup)),
        )
        contrastive_gradient_mode = normalize_contrastive_gradient_mode(
            getattr(sem, "semantic_contrastive_gradient_mode", "full_render_chain")
        )
        ownership_factor = warmup_factor(
            iteration, own.ownership_start_iteration, own.ownership_warmup
        )

        semantic_loss = torch.zeros((), device="cuda")
        contrastive_loss = torch.zeros((), device="cuda")
        anchor_pseudo_loss = torch.zeros((), device="cuda")
        reg_3d_loss = torch.zeros((), device="cuda")
        child_delta_reg_loss = torch.zeros((), device="cuda")
        child_sibling_smoothness_loss = torch.zeros((), device="cuda")
        ownership_loss = torch.zeros((), device="cuda")
        ownership_target_loss = torch.zeros((), device="cuda")
        ownership_support_loss = torch.zeros((), device="cuda")
        ownership_stats = {
            "active_children": 0,
            "valid_children": 0,
            "target_hits": 0,
            "support_hits": 0,
            "groups_considered": 0,
            "groups_with_hits": 0,
        }
        anchor_pseudo_stats = {
            "labeled_anchors": 0,
            "mean_weight": 0.0,
            "labeled_fraction": 0.0,
        }

        if semantic_factor > 0.0:
            if semantic_model is None:
                input_dim = get_anchor_semantic_input_dim(
                    gaussians,
                    sem.semantic_use_anchor_xyz,
                    use_independent_anchor_feat=bool(
                        getattr(sem, "semantic_use_independent_anchor_feat", False)
                    ),
                )
                semantic_model = AnchorSemanticModel(
                    variant=sem.semantic_variant,
                    input_dim=input_dim,
                    num_classes=len(class_names),
                    hidden_dim=sem.semantic_head_hidden_dim,
                    embedding_dim=sem.semantic_embedding_dim,
                    use_independent_anchor_feat=bool(
                        getattr(sem, "semantic_use_independent_anchor_feat", False)
                    ),
                    child_refinement_enabled=bool(
                        getattr(sem, "semantic_child_refinement_enabled", False)
                    ),
                    child_refinement_hidden_dim=int(
                        getattr(sem, "semantic_child_refinement_hidden_dim", 64)
                    ),
                ).cuda()
                semantic_optimizer = torch.optim.Adam(
                    semantic_model.parameters(), lr=sem.semantic_head_lr
                )

            anchor_semantic_result = forward_anchor_semantics(
                gaussians, semantic_model, sem.semantic_use_anchor_xyz
            )
            semantic_pkg = render_anchor_semantic_outputs(
                viewpoint_cam,
                gaussians,
                pipe,
                semantic_model,
                anchor_semantic_result,
                visible_mask=voxel_visible_mask,
                embedding_render_detach_gaussian_grad=True,
                child_refinement_scale=child_refinement_factor,
            )
            target = label_provider.get_label(
                viewpoint_cam.image_name,
                viewpoint_cam.image_width,
                viewpoint_cam.image_height,
            )
            semantic_target = build_rendered_semantic_target(
                target,
                semantic_pkg["alpha"],
                sem.semantic_alpha_threshold,
            )
            semantic_loss = F.cross_entropy(
                semantic_pkg["logits"].unsqueeze(0),
                semantic_target.unsqueeze(0),
                weight=compute_class_weights(
                    semantic_target, len(class_names), sem.semantic_class_balance
                ),
                ignore_index=-1,
            )
            total_loss = total_loss + sem.semantic_weight * semantic_factor * semantic_loss

            if semantic_pkg.get("child_delta") is not None:
                child_reg = compute_child_semantic_regularizers(
                    semantic_pkg["child_delta"]
                )
                child_delta_reg_loss = child_reg["delta_l2"]
                child_sibling_smoothness_loss = child_reg["sibling_smoothness"]
                total_loss = total_loss + float(
                    getattr(sem, "semantic_child_delta_reg_weight", 1e-3)
                ) * child_delta_reg_loss
                total_loss = total_loss + float(
                    getattr(sem, "semantic_child_sibling_smoothness_weight", 1e-3)
                ) * child_sibling_smoothness_loss

            use_anchor_pseudo = (
                bool(getattr(sem, "semantic_anchor_pseudo_enabled", False))
                and anchor_pseudo_factor > 0.0
            )
            if use_anchor_pseudo:
                refresh_interval = max(
                    int(getattr(sem, "semantic_anchor_pseudo_refresh_interval", 500)),
                    1,
                )
                current_anchor_count = int(gaussians.get_anchor.shape[0])
                need_refresh = (
                    anchor_pseudo_cache is None
                    or int(anchor_pseudo_cache.get("anchor_count", -1)) != current_anchor_count
                    or anchor_pseudo_cache.get("labels") is None
                    or anchor_pseudo_cache.get("iteration") is None
                    or (iteration - int(anchor_pseudo_cache.get("iteration", 0))) >= refresh_interval
                )
                if need_refresh:
                    anchor_pseudo_cache = refresh_anchor_pseudo_label_cache(
                        scene,
                        gaussians,
                        pipe,
                        background,
                        class_names,
                        sem,
                    )
                    anchor_pseudo_cache["iteration"] = int(iteration)
                    logger.info(
                        "[PSEUDO] iter=%d labeled=%d fraction=%.4f class_counts=%s",
                        iteration,
                        int(anchor_pseudo_cache["summary"]["labeled_anchor_count"]),
                        float(anchor_pseudo_cache["summary"]["labeled_anchor_fraction"]),
                        anchor_pseudo_cache["summary"]["labeled_class_counts"],
                    )

                anchor_pseudo_loss, anchor_pseudo_stats = compute_anchor_pseudo_label_loss(
                    anchor_semantic_result["logits"],
                    anchor_pseudo_cache["labels"],
                    anchor_pseudo_cache["weights"],
                )
                anchor_pseudo_stats["labeled_fraction"] = (
                    float(anchor_pseudo_stats["labeled_anchors"]) / max(current_anchor_count, 1)
                )
                total_loss = (
                    total_loss
                    + float(getattr(sem, "semantic_anchor_pseudo_weight", 0.5))
                    * anchor_pseudo_factor
                    * anchor_pseudo_loss
                )

            use_contrastive = (
                bool(getattr(sem, "semantic_contrastive_enabled", False))
                and semantic_model.uses_embedding_rendering
                and contrastive_factor > 0.0
            )
            if use_contrastive:
                contrastive_embedding_map = semantic_pkg.get("embedding_map")
                contrastive_alpha = semantic_pkg.get("alpha")
                if contrastive_gradient_mode == "head_only":
                    # Keep contrastive gradients on the semantic branch while
                    # preventing them from nudging RGB geometry.
                    allow_semantic_feat_grad = bool(
                        getattr(sem, "semantic_use_independent_anchor_feat", False)
                    )
                    contrastive_anchor_result = forward_anchor_semantics(
                        gaussians,
                        semantic_model,
                        sem.semantic_use_anchor_xyz,
                        detach_anchor_feat=not allow_semantic_feat_grad,
                        detach_anchor_xyz=True,
                    )
                    contrastive_embedding_pkg = render_anchor_semantic_outputs(
                        viewpoint_cam,
                        gaussians,
                        pipe,
                        semantic_model,
                        contrastive_anchor_result,
                        visible_mask=voxel_visible_mask,
                        embedding_render_detach_gaussian_grad=True,
                        child_refinement_scale=child_refinement_factor,
                        child_refinement_detach_offsets=True,
                        child_refinement_detach_scaling=True,
                    )
                    contrastive_embedding_map = contrastive_embedding_pkg["embedding_map"]
                    contrastive_alpha = contrastive_embedding_pkg["alpha"]
                contrastive_loss, _contrastive_stats = compute_rendered_embedding_contrastive_loss(
                    contrastive_embedding_map,
                    semantic_target,
                    alpha=contrastive_alpha,
                    alpha_threshold=float(
                        getattr(sem, "semantic_contrastive_alpha_threshold", 0.25)
                    ),
                    temperature=float(getattr(sem, "semantic_contrastive_temperature", 0.07)),
                    max_samples=int(getattr(sem, "semantic_contrastive_max_samples", 384)),
                )
                total_loss = (
                    total_loss
                    + float(getattr(sem, "semantic_contrastive_weight", 0.1))
                    * contrastive_factor
                    * contrastive_loss
                )

            use_3d_reg = (
                bool(sem.semantic_3d_reg_enabled)
                and iteration >= int(sem.semantic_3d_reg_start_iteration)
                and int(sem.semantic_3d_reg_interval) > 0
                and iteration % int(sem.semantic_3d_reg_interval) == 0
            )
            if use_3d_reg:
                reg_result = compute_anchor_knn_consistency_loss(
                    anchor_xyz=gaussians.get_anchor.detach(),
                    anchor_logits=anchor_semantic_result["logits"],
                    k=sem.semantic_3d_reg_k,
                    sample_size=sem.semantic_3d_reg_sample_size,
                    loss_type=sem.semantic_3d_reg_type,
                )
                if reg_result is not None:
                    reg_3d_loss = reg_result["loss"]
                    total_loss = total_loss + sem.semantic_3d_reg_weight * reg_3d_loss

            if ownership_enabled and ownership_factor > 0.0:
                projected_inputs, projected_stats = collect_projected_ownership_inputs(
                    viewpoint_cam,
                    gaussians,
                    pipe,
                    visible_mask=voxel_visible_mask,
                )
                ownership_stats["active_children"] = projected_stats["active_children"]
                ownership_stats["valid_children"] = projected_stats["valid_children"]
                group_loss_accum = []
                group_target_accum = []
                group_support_accum = []
                group_weight_accum = []
                signal_prob_cache = {}
                ownership_objective = ownership_config["objective"]

                for group in ownership_config["groups"]:
                    if group["target_provider"] is None:
                        target_mask = target == int(group["target_idx"])
                    else:
                        target_mask = group["target_provider"].get_mask(
                            viewpoint_cam.image_name,
                            viewpoint_cam.image_width,
                            viewpoint_cam.image_height,
                        )
                    if not torch.any(target_mask):
                        continue

                    support_mask = None
                    if group["support_provider"] is not None:
                        support_mask = group["support_provider"].get_mask(
                            viewpoint_cam.image_name,
                            viewpoint_cam.image_width,
                            viewpoint_cam.image_height,
                        )

                    if ownership_objective in {"outside_target", "outside_target_opacity_ratio"}:
                        if group["owner_idx"] is None:
                            raise RuntimeError(
                                f"Ownership group {group['label']!r} has no owner_idx but "
                                f"ownership_objective={ownership_objective!r} requires one."
                            )
                        signal_key = ("owner", int(group["owner_idx"]))
                        if signal_key not in signal_prob_cache:
                            signal_prob = anchor_semantic_result["probs"][:, int(group["owner_idx"])]
                            if own.ownership_detach_background_prob:
                                signal_prob = signal_prob.detach()
                            signal_prob_cache[signal_key] = signal_prob
                        support_mask = None
                    else:
                        signal_key = ("penalty", tuple(group["penalty_indices"]))
                        if signal_key not in signal_prob_cache:
                            penalty_key = tuple(group["penalty_indices"])
                            if len(penalty_key) == 1:
                                signal_prob = anchor_semantic_result["probs"][:, penalty_key[0]]
                            else:
                                signal_prob = anchor_semantic_result["probs"][:, list(penalty_key)].sum(dim=1)
                            if own.ownership_detach_background_prob:
                                signal_prob = signal_prob.detach()
                            signal_prob_cache[signal_key] = signal_prob

                    (
                        group_loss,
                        group_target_loss,
                        group_support_loss,
                        group_stats,
                    ) = compute_projected_ownership_loss(
                        projected_inputs,
                        target_mask=target_mask,
                        support_mask=support_mask,
                        anchor_signal_prob=signal_prob_cache[signal_key],
                        support_weight=float(group["support_weight"]),
                        objective=ownership_objective,
                    )
                    ownership_stats["target_hits"] += int(group_stats["target_hits"])
                    ownership_stats["support_hits"] += int(group_stats["support_hits"])
                    ownership_stats["groups_considered"] += 1
                    if group_stats["target_hits"] > 0:
                        ownership_stats["groups_with_hits"] += 1
                        group_loss_accum.append(group_loss)
                        group_target_accum.append(group_target_loss)
                        group_support_accum.append(group_support_loss)
                        group_weight_accum.append(
                            float(group.get("group_weight", 1.0))
                            * max(float(group_stats.get("sample_weight", 0.0)), 1.0)
                        )

                if group_loss_accum:
                    group_weights = torch.tensor(
                        group_weight_accum,
                        dtype=group_loss_accum[0].dtype,
                        device=group_loss_accum[0].device,
                    )
                    group_weights = group_weights / group_weights.sum().clamp_min(1e-6)
                    ownership_loss = (torch.stack(group_loss_accum) * group_weights).sum()
                    ownership_target_loss = (torch.stack(group_target_accum) * group_weights).sum()
                    ownership_support_loss = (torch.stack(group_support_accum) * group_weights).sum()
                    total_loss = (
                        total_loss
                        + float(own.ownership_weight) * ownership_factor * ownership_loss
                    )

        gaussians.optimizer.zero_grad(set_to_none=True)
        if semantic_optimizer is not None:
            semantic_optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        iter_end.record()

        with torch.no_grad():
            ema_loss = 0.4 * total_loss.item() + 0.6 * ema_loss
            if iteration % 10 == 0 or iteration == opt.iterations:
                progress_bar.set_postfix(
                    {
                        "loss": f"{ema_loss:.6f}",
                        "sem": f"{semantic_loss.item():.4f}",
                        "cdel": f"{child_delta_reg_loss.item():.4f}",
                        "csib": f"{child_sibling_smoothness_loss.item():.4f}",
                        "ctr": f"{contrastive_loss.item():.4f}",
                        "apse": f"{anchor_pseudo_loss.item():.4f}",
                        "own": f"{ownership_loss.item():.4f}",
                        "reg3d": f"{reg_3d_loss.item():.4f}",
                        "anchors": gaussians.get_anchor.shape[0],
                    }
                )
                progress_bar.update(iteration - last_progress)
                last_progress = iteration

            if iteration < opt.update_until and iteration > opt.start_stat:
                if opacity is None or offset_selection_mask is None:
                    raise RuntimeError(
                        "Render package is missing densification tensors while anchor updates are active. "
                        "Expected neural_opacity and selection_mask in training mode."
                    )
                gaussians.training_statis(
                    viewspace_point_tensor,
                    opacity,
                    visibility_filter,
                    offset_selection_mask,
                    voxel_visible_mask,
                )
                if iteration > opt.update_from and iteration % opt.update_interval == 0:
                    gaussians.adjust_anchor(
                        check_interval=opt.update_interval,
                        success_threshold=opt.success_threshold,
                        grad_threshold=opt.densify_grad_threshold,
                        min_opacity=opt.min_opacity,
                    )
            elif iteration == opt.update_until:
                del gaussians.opacity_accum
                del gaussians.offset_gradient_accum
                del gaussians.offset_denom
                torch.cuda.empty_cache()

            gaussians.optimizer.step()
            if semantic_optimizer is not None:
                semantic_optimizer.step()

            if iteration % 100 == 0 or iteration == 1:
                logger.info(
                    "iter=%d total=%.6f rgb_l1=%.6f rgb_ssim=%.6f sem=%.6f cdel=%.6f csib=%.6f ctr=%.6f apse=%.6f own=%.6f own_target=%.6f own_support=%.6f reg3d=%.6f sem_factor=%.3f child_factor=%.3f ctr_factor=%.3f apse_factor=%.3f own_factor=%.3f pseudo_labeled=%d pseudo_frac=%.4f target_hits=%d support_hits=%d anchors=%d elapsed_ms=%.2f",
                    iteration,
                    total_loss.item(),
                    rgb_l1.item(),
                    rgb_ssim.item(),
                    semantic_loss.item(),
                    child_delta_reg_loss.item(),
                    child_sibling_smoothness_loss.item(),
                    contrastive_loss.item(),
                    anchor_pseudo_loss.item(),
                    ownership_loss.item(),
                    ownership_target_loss.item(),
                    ownership_support_loss.item(),
                    reg_3d_loss.item(),
                    semantic_factor,
                    child_refinement_factor,
                    contrastive_factor,
                    anchor_pseudo_factor,
                    ownership_factor,
                    anchor_pseudo_stats["labeled_anchors"],
                    anchor_pseudo_stats["labeled_fraction"],
                    ownership_stats["target_hits"],
                    ownership_stats["support_hits"],
                    gaussians.get_anchor.shape[0],
                    iter_start.elapsed_time(iter_end),
                )

            should_eval = (
                semantic_model is not None
                and (
                    iteration == opt.iterations
                    or (
                        sem.semantic_eval_interval > 0
                        and iteration % sem.semantic_eval_interval == 0
                    )
                )
            )
            if should_eval:
                if dataset.eval and scene.getTestCameras():
                    eval_split = "test"
                elif sem.semantic_eval_use_train_subset:
                    eval_split = "train_subset"
                else:
                    eval_split = "train"
                eval_metrics = evaluate_semantics(
                    scene,
                    gaussians,
                    semantic_model,
                    pipe,
                    label_provider,
                    class_names,
                    sem.synthetic_background_name,
                    sem.semantic_alpha_threshold,
                    sem.semantic_use_anchor_xyz,
                    eval_split,
                    os.path.join(dataset.model_path, "_periodic_eval", f"iter_{iteration:06d}_{eval_split}"),
                    use_train_subset=sem.semantic_eval_use_train_subset,
                    train_subset_holdout=sem.semantic_eval_train_subset_holdout,
                    train_subset_offset=sem.semantic_eval_train_subset_offset,
                    max_visualizations=0,
                    save_anchor_predictions=False,
                    rgb_background=background,
                )
                eval_score = metric_score(eval_metrics)
                logger.info(
                    "[EVAL] iter=%d split=%s score=%.6f overall_miou=%.6f foreground_miou=%s",
                    iteration,
                    eval_split,
                    eval_score,
                    eval_metrics["overall_miou"],
                    f"{eval_metrics['foreground_miou']:.6f}" if "foreground_miou" in eval_metrics else "n/a",
                )
                if eval_score > best_score:
                    best_score = eval_score
                    best_iteration = iteration
                    best_split_name = eval_split
                    save_best_model_artifacts(
                        dataset,
                        gaussians,
                        semantic_model,
                        class_names,
                        sem,
                        iteration,
                        eval_split,
                        eval_metrics,
                    )
                    logger.info(
                        "[BEST] iter=%d split=%s score=%.6f",
                        best_iteration,
                        best_split_name,
                        best_score,
                    )

    progress_bar.close()

    if sem.semantic_save_best_only and best_iteration is None:
        raise RuntimeError(
            "semantic_save_best_only=True but no best checkpoint was recorded; "
            "check semantic_start_iteration and semantic_eval_interval."
        )

    if sem.semantic_save_best_only:
        logger.info("[FINAL] Skip final checkpoint save because semantic_save_best_only=True")
    else:
        logger.info("[FINAL] Saving Scaffold-GS checkpoint")
        scene.save(opt.iterations)
    if semantic_model is None:
        raise RuntimeError("Semantic model was never initialized; increase semantic iterations.")
    if sem.semantic_save_best_only:
        logger.info("[FINAL] Skip final semantic_head/class_mapping save because semantic_save_best_only=True")
    else:
        torch.save(
            build_semantic_head_payload(semantic_model, class_names, sem),
            os.path.join(dataset.model_path, "semantic_head.pth"),
        )
        with open(os.path.join(dataset.model_path, "class_mapping.json"), "w", encoding="utf-8") as f:
            json.dump({name: idx for idx, name in enumerate(class_names)}, f, indent=2)

    if sem.semantic_save_anchor_predictions:
        anchor_semantic_result = forward_anchor_semantics(
            gaussians,
            semantic_model,
            sem.semantic_use_anchor_xyz,
        )
        with torch.no_grad():
            probs = anchor_semantic_result["probs"]
            confidences, labels = probs.max(dim=1)
            top2 = torch.topk(probs, k=min(2, probs.shape[1]), dim=1).values
            margins = top2[:, 0] - top2[:, 1] if top2.shape[1] == 2 else top2[:, 0]
        anchor_semantic_result.update(
            {
                "labels": labels,
                "confidences": confidences,
                "margins": margins,
            }
        )
        save_anchor_prediction_artifacts(
            output_dir=os.path.join(dataset.model_path, "anchor_semantic_predictions"),
            anchor_xyz=gaussians.get_anchor.detach().cpu().numpy(),
            semantic_result=anchor_semantic_result,
            class_names=class_names,
        )

    train_metrics = evaluate_semantics(
        scene,
        gaussians,
        semantic_model,
        pipe,
        label_provider,
        class_names,
        sem.synthetic_background_name,
        sem.semantic_alpha_threshold,
        sem.semantic_use_anchor_xyz,
        "train",
        os.path.join(dataset.model_path, "semantic_eval_train"),
        use_train_subset=False,
        train_subset_holdout=sem.semantic_eval_train_subset_holdout,
        train_subset_offset=sem.semantic_eval_train_subset_offset,
        max_visualizations=sem.eval_visualization_views,
        save_anchor_predictions=sem.semantic_save_anchor_predictions,
        rgb_background=background,
    )
    test_metrics = None
    if dataset.eval and scene.getTestCameras():
        test_metrics = evaluate_semantics(
            scene,
            gaussians,
            semantic_model,
            pipe,
            label_provider,
            class_names,
            sem.synthetic_background_name,
            sem.semantic_alpha_threshold,
            sem.semantic_use_anchor_xyz,
            "test",
            os.path.join(dataset.model_path, "semantic_eval_test"),
            use_train_subset=False,
            train_subset_holdout=sem.semantic_eval_train_subset_holdout,
            train_subset_offset=sem.semantic_eval_train_subset_offset,
            max_visualizations=sem.eval_visualization_views,
            save_anchor_predictions=sem.semantic_save_anchor_predictions,
            rgb_background=background,
        )
    subset_metrics = None
    if (not dataset.eval) and sem.semantic_eval_use_train_subset:
        subset_metrics = evaluate_semantics(
            scene,
            gaussians,
            semantic_model,
            pipe,
            label_provider,
            class_names,
            sem.synthetic_background_name,
            sem.semantic_alpha_threshold,
            sem.semantic_use_anchor_xyz,
            "train_subset",
            os.path.join(dataset.model_path, "semantic_eval_train_subset"),
            use_train_subset=True,
            train_subset_holdout=sem.semantic_eval_train_subset_holdout,
            train_subset_offset=sem.semantic_eval_train_subset_offset,
            max_visualizations=sem.eval_visualization_views,
            save_anchor_predictions=sem.semantic_save_anchor_predictions,
            rgb_background=background,
        )

    metrics = {
        "semantic_variant": sem.semantic_variant,
        "render_aware_segmentation": True,
        "embedding_rendering": sem.semantic_variant == ANCHOR_SEMANTIC_EMBEDDING_RENDERING,
        "semantic_anchor_inputs": (
            "independent_semantic_feat"
            if bool(getattr(sem, "semantic_use_independent_anchor_feat", False))
            else "shared_anchor_feat"
        ),
        "train": train_metrics,
        "ownership": {
            "enabled": ownership_enabled,
            "weight": float(own.ownership_weight),
            "start_iteration": int(own.ownership_start_iteration),
            "warmup": int(own.ownership_warmup),
            "mode": str(getattr(own, "ownership_mode", "background_only") or "background_only"),
            "objective": (
                str(ownership_config["objective"])
                if ownership_config is not None
                else str(getattr(own, "ownership_objective", "inside_penalty") or "inside_penalty")
            ),
            "rules_path": str(getattr(own, "ownership_rules_path", "") or ""),
            "ownership_labels": (
                list(ownership_config["ownership_labels"])
                if ownership_config is not None
                else parse_name_list(getattr(own, "ownership_labels", ""))
            ),
            "include_background": bool(getattr(own, "ownership_include_background", False)),
            "background_group_weight": float(getattr(own, "ownership_background_group_weight", 1.0)),
            "target_label": own.ownership_target_label,
            "background_label": own.ownership_background_label,
            "support_mask_root": str(
                ownership_config["support_mask_root"] if ownership_config is not None else (
                    getattr(own, "ownership_support_mask_root", "") or sem.mask_root
                )
            ),
            "support_mask_name": own.ownership_support_mask_name,
            "support_weight": float(own.ownership_support_weight),
            "detach_background_prob": bool(own.ownership_detach_background_prob),
            "groups": (
                [
                    {
                        "label": group["label"],
                        "target_kind": group["target_kind"],
                        "target_mask_name": group["target_mask_name"],
                        "target_mask_root": group["target_mask_root"],
                        "owner_label": (
                            class_names[group["owner_idx"]] if group["owner_idx"] is not None else None
                        ),
                        "penalized_labels": [class_names[idx] for idx in group["penalty_indices"]],
                        "support_mask_name": group["support_mask_name"],
                        "support_mask_root": group["support_mask_root"],
                        "support_weight": float(group["support_weight"]),
                        "group_weight": float(group.get("group_weight", 1.0)),
                    }
                    for group in ownership_config["groups"]
                ]
                if ownership_config is not None
                else []
            ),
        },
    }
    if sem.semantic_variant == ANCHOR_SEMANTIC_EMBEDDING_RENDERING:
        metrics["embedding_dim"] = int(sem.semantic_embedding_dim)
    if bool(getattr(sem, "semantic_child_refinement_enabled", False)):
        metrics["child_refinement"] = {
            "enabled": True,
            "hidden_dim": int(getattr(sem, "semantic_child_refinement_hidden_dim", 64)),
            "start_iteration": int(child_refine_start),
            "warmup": int(child_refine_warmup),
            "delta_reg_weight": float(
                getattr(sem, "semantic_child_delta_reg_weight", 1e-3)
            ),
            "sibling_smoothness_weight": float(
                getattr(sem, "semantic_child_sibling_smoothness_weight", 1e-3)
            ),
        }
    if test_metrics is not None:
        metrics["test"] = test_metrics
    if subset_metrics is not None:
        metrics["train_subset"] = subset_metrics
    if sem.semantic_3d_reg_enabled:
        metrics["semantic_3d_reg"] = {
            "enabled": True,
            "weight": float(sem.semantic_3d_reg_weight),
            "k": int(sem.semantic_3d_reg_k),
            "sample_size": int(sem.semantic_3d_reg_sample_size),
            "type": sem.semantic_3d_reg_type,
            "start_iteration": int(sem.semantic_3d_reg_start_iteration),
            "interval": int(sem.semantic_3d_reg_interval),
        }
    if bool(getattr(sem, "semantic_contrastive_enabled", False)):
        metrics["semantic_contrastive"] = {
            "enabled": True,
            "weight": float(getattr(sem, "semantic_contrastive_weight", 0.1)),
            "start_iteration": int(
                getattr(sem, "semantic_contrastive_start_iteration", sem.semantic_start_iteration)
            ),
            "warmup": int(getattr(sem, "semantic_contrastive_warmup", sem.semantic_warmup)),
            "temperature": float(getattr(sem, "semantic_contrastive_temperature", 0.07)),
            "max_samples": int(getattr(sem, "semantic_contrastive_max_samples", 384)),
            "alpha_threshold": float(getattr(sem, "semantic_contrastive_alpha_threshold", 0.25)),
            "gradient_mode": normalize_contrastive_gradient_mode(
                getattr(sem, "semantic_contrastive_gradient_mode", "full_render_chain")
            ),
        }
    if bool(getattr(sem, "semantic_anchor_pseudo_enabled", False)):
        metrics["semantic_anchor_pseudo"] = {
            "enabled": True,
            "weight": float(getattr(sem, "semantic_anchor_pseudo_weight", 0.5)),
            "start_iteration": int(
                getattr(sem, "semantic_anchor_pseudo_start_iteration", sem.semantic_start_iteration)
            ),
            "warmup": int(getattr(sem, "semantic_anchor_pseudo_warmup", sem.semantic_warmup)),
            "refresh_interval": int(getattr(sem, "semantic_anchor_pseudo_refresh_interval", 500)),
            "min_views": int(getattr(sem, "semantic_anchor_pseudo_min_views", 2)),
            "min_pixels": int(getattr(sem, "semantic_anchor_pseudo_min_pixels", 32)),
            "min_ratio": float(getattr(sem, "semantic_anchor_pseudo_min_ratio", 0.6)),
            "max_views": int(getattr(sem, "semantic_anchor_pseudo_max_views", 48)),
            "include_background": bool(
                getattr(sem, "semantic_anchor_pseudo_include_background", True)
            ),
        }
    if best_iteration is not None:
        metrics["best"] = {
            "iteration": best_iteration,
            "split": best_split_name,
            "score": best_score,
        }
    save_metrics(metrics, os.path.join(dataset.model_path, "semantic_metrics.json"))
    log_metric_summary(logger, "[FINAL][TRAIN]", train_metrics)
    if test_metrics is not None:
        log_metric_summary(logger, "[FINAL][TEST]", test_metrics)
    if subset_metrics is not None:
        log_metric_summary(logger, "[FINAL][TRAIN_SUBSET]", subset_metrics)
    if best_iteration is not None:
        logger.info(
            "[FINAL][BEST] iteration=%d split=%s score=%.6f",
            best_iteration,
            best_split_name,
            best_score,
        )
    return metrics


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Train child-refined anchor semantics with ownership supervision for Scaffold-GS"
    )
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    sp = SemanticParams(parser)
    ow = OwnershipParams(parser)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])

    if not args.model_path:
        args.model_path = os.path.join("./output", str(uuid.uuid4())[:10])
    if bool(getattr(args, "semantic_use_anchor_xyz", True)):
        print(
            "[train_semantic_ownership_child_refine] overriding semantic_use_anchor_xyz=True -> False "
            "for feat-only semantic identity training"
        )
    args.semantic_use_anchor_xyz = False

    save_args(args.model_path, args)
    _captured_log_stream = install_output_capture(args.model_path)
    logger = get_logger(args.model_path)
    logger.info("Args: %s", args)

    safe_state(args.quiet)
    metrics = training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        sp.extract(args),
        ow.extract(args),
        args,
        logger,
    )
    logger.info("Ownership-aware semantic training complete.")
    logger.info("Metrics: %s", json.dumps(metrics, indent=2))
