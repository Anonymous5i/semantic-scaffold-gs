import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import torch
import torch.nn.functional as F

from gaussian_renderer import (
    prefilter_voxel,
    render,
    render_anchor_embeddings,
    render_anchor_probabilities,
)
from .semantic_utils import compute_iou_metrics, update_confusion


BASELINE_ANCHOR_SEMANTIC_RENDERING = "baseline_anchor_semantic_rendering"
BASELINE_ANCHOR_SEMANTIC_RENDERING_PLUS_3D_REG = (
    "baseline_anchor_semantic_rendering_plus_3d_reg"
)
ANCHOR_SEMANTIC_EMBEDDING_RENDERING = "anchor_semantic_embedding_rendering"
CHILD_RENDER_MODE_EMBEDDING_MAP = "rendered_embedding_classification"
CHILD_RENDER_MODE_PROBABILITY_MAP = "child_probability_rendering"
SUPPORTED_CHILD_RENDER_MODES = {
    CHILD_RENDER_MODE_EMBEDDING_MAP,
    CHILD_RENDER_MODE_PROBABILITY_MAP,
}

SEMANTIC_BASELINE_VARIANTS = {
    BASELINE_ANCHOR_SEMANTIC_RENDERING,
    BASELINE_ANCHOR_SEMANTIC_RENDERING_PLUS_3D_REG,
}
SEMANTIC_EMBEDDING_VARIANTS = {
    ANCHOR_SEMANTIC_EMBEDDING_RENDERING,
}
SUPPORTED_SEMANTIC_VARIANTS = SEMANTIC_BASELINE_VARIANTS | SEMANTIC_EMBEDDING_VARIANTS
CLASSIFIER_MODE_LINEAR = "linear"
CLASSIFIER_MODE_PROTOTYPE = "prototype"
SUPPORTED_CLASSIFIER_MODES = {
    CLASSIFIER_MODE_LINEAR,
    CLASSIFIER_MODE_PROTOTYPE,
}


class AnchorSemanticHead(torch.nn.Module):
    """Anchor classifier used by the render-aware anchor semantic baselines."""

    def __init__(self, input_dim, num_classes, hidden_dim=64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class AnchorSemanticEmbeddingHead(torch.nn.Module):
    """Maps anchor features to a semantic embedding that can be rendered into 2D."""

    def __init__(self, input_dim, embedding_dim, hidden_dim=64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x):
        return self.net(x)


class ChildSemanticRefinementHead(torch.nn.Module):
    """Predicts a per-child residual in semantic embedding space."""

    def __init__(
        self,
        anchor_input_dim,
        embedding_dim,
        hidden_dim=64,
        use_child_world_xyz=False,
        use_slot_index=False,
    ):
        super().__init__()
        self.anchor_input_dim = int(anchor_input_dim)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.use_child_world_xyz = bool(use_child_world_xyz)
        self.use_slot_index = bool(use_slot_index)
        input_dim = self.anchor_input_dim + self.embedding_dim + 6
        if self.use_child_world_xyz:
            input_dim += 3
        if self.use_slot_index:
            input_dim += 1
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, self.hidden_dim),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(self.hidden_dim, self.hidden_dim),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(self.hidden_dim, self.embedding_dim),
        )

    def forward(
        self,
        anchor_inputs,
        anchor_embeddings,
        raw_offsets,
        scaled_offsets,
        child_world_xyz=None,
    ):
        if anchor_inputs.ndim != 2:
            raise ValueError("anchor_inputs must be [num_anchors, input_dim]")
        if anchor_embeddings.ndim != 2:
            raise ValueError("anchor_embeddings must be [num_anchors, embedding_dim]")
        if raw_offsets.ndim != 3 or scaled_offsets.ndim != 3:
            raise ValueError(
                "raw_offsets and scaled_offsets must be [num_anchors, n_offsets, 3]"
            )
        if raw_offsets.shape != scaled_offsets.shape:
            raise ValueError("raw_offsets and scaled_offsets must share the same shape.")
        if anchor_inputs.shape[0] != anchor_embeddings.shape[0]:
            raise ValueError("anchor_inputs and anchor_embeddings must share num_anchors.")
        if anchor_inputs.shape[0] != raw_offsets.shape[0]:
            raise ValueError("Child offsets must align with anchor inputs.")

        repeated_inputs = anchor_inputs.unsqueeze(1).expand(-1, raw_offsets.shape[1], -1)
        repeated_embeddings = anchor_embeddings.unsqueeze(1).expand(
            -1, raw_offsets.shape[1], -1
        )
        parts = [repeated_embeddings, repeated_inputs, raw_offsets, scaled_offsets]
        if self.use_child_world_xyz:
            if child_world_xyz is None:
                raise ValueError(
                    "child_world_xyz must be provided when use_child_world_xyz=True."
                )
            if child_world_xyz.shape != raw_offsets.shape:
                raise ValueError(
                    "child_world_xyz must match offset shape "
                    f"{tuple(raw_offsets.shape)!r}, got {tuple(child_world_xyz.shape)!r}."
                )
            parts.append(child_world_xyz)
        if self.use_slot_index:
            n_offsets = raw_offsets.shape[1]
            if n_offsets <= 1:
                slot_coord = torch.zeros(
                    (1, n_offsets, 1),
                    dtype=raw_offsets.dtype,
                    device=raw_offsets.device,
                )
            else:
                slot_coord = torch.linspace(
                    -1.0,
                    1.0,
                    steps=n_offsets,
                    dtype=raw_offsets.dtype,
                    device=raw_offsets.device,
                ).view(1, n_offsets, 1)
            parts.append(slot_coord.expand(raw_offsets.shape[0], -1, -1))
        mlp_input = torch.cat(parts, dim=-1)
        delta = self.net(mlp_input.reshape(-1, mlp_input.shape[-1]))
        return delta.view(anchor_inputs.shape[0], raw_offsets.shape[1], self.embedding_dim)


class SharedSemanticClassifier(torch.nn.Module):
    """Shared classifier for both per-anchor embeddings and rendered embedding maps."""

    def __init__(self, embedding_dim, num_classes):
        super().__init__()
        self.linear = torch.nn.Linear(embedding_dim, num_classes)

    def forward(self, embedding):
        return self.linear(embedding)

    def forward_map(self, embedding_map):
        if embedding_map.ndim != 3:
            raise ValueError("embedding_map must be [embedding_dim, height, width]")
        height, width = embedding_map.shape[1:]
        flat_embedding = embedding_map.permute(1, 2, 0).reshape(-1, embedding_map.shape[0])
        flat_logits = self.linear(flat_embedding)
        return flat_logits.view(height, width, -1).permute(2, 0, 1).contiguous()


class PrototypeSemanticClassifier(torch.nn.Module):
    """Cosine-similarity classifier with learnable class prototypes."""

    def __init__(self, embedding_dim, num_classes, init_scale=10.0, max_scale=100.0):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.num_classes = int(num_classes)
        self.max_scale = float(max_scale)
        self.weight = torch.nn.Parameter(torch.empty(self.num_classes, self.embedding_dim))
        torch.nn.init.normal_(self.weight, mean=0.0, std=0.02)
        init_scale = max(float(init_scale), 1e-3)
        self.logit_scale = torch.nn.Parameter(
            torch.tensor(np.log(init_scale), dtype=torch.float32)
        )

    def _normalized_weight(self):
        return F.normalize(self.weight, p=2, dim=1)

    def _current_scale(self):
        return torch.exp(self.logit_scale).clamp(max=self.max_scale)

    def forward(self, embedding):
        embedding = F.normalize(embedding, p=2, dim=-1)
        return self._current_scale() * (embedding @ self._normalized_weight().t())

    def forward_map(self, embedding_map):
        if embedding_map.ndim != 3:
            raise ValueError("embedding_map must be [embedding_dim, height, width]")
        height, width = embedding_map.shape[1:]
        flat_embedding = embedding_map.permute(1, 2, 0).reshape(-1, embedding_map.shape[0])
        flat_logits = self.forward(flat_embedding)
        return flat_logits.view(height, width, -1).permute(2, 0, 1).contiguous()


class AnchorSemanticModel(torch.nn.Module):
    """Unified semantic model for both probability and embedding rendering variants."""

    def __init__(
        self,
        variant,
        input_dim,
        num_classes,
        hidden_dim=64,
        embedding_dim=16,
        classifier_mode=CLASSIFIER_MODE_LINEAR,
        prototype_logit_scale_init=10.0,
        use_independent_anchor_feat=False,
        child_refinement_enabled=False,
        child_refinement_hidden_dim=64,
        child_refinement_use_child_world_xyz=False,
        child_refinement_use_slot_index=False,
    ):
        super().__init__()
        if variant not in SUPPORTED_SEMANTIC_VARIANTS:
            raise ValueError(
                f"Unsupported semantic variant {variant!r}. "
                f"Expected one of {sorted(SUPPORTED_SEMANTIC_VARIANTS)!r}."
            )
        self.variant = variant
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.embedding_dim = int(embedding_dim)
        self.classifier_mode = str(classifier_mode)
        if self.classifier_mode not in SUPPORTED_CLASSIFIER_MODES:
            raise ValueError(
                f"Unsupported classifier_mode {self.classifier_mode!r}. "
                f"Expected one of {sorted(SUPPORTED_CLASSIFIER_MODES)!r}."
            )
        self.prototype_logit_scale_init = float(prototype_logit_scale_init)
        self.use_independent_anchor_feat = bool(use_independent_anchor_feat)
        self.child_refinement_enabled = bool(child_refinement_enabled)
        self.child_refinement_hidden_dim = int(child_refinement_hidden_dim)
        self.child_refinement_use_child_world_xyz = bool(
            child_refinement_use_child_world_xyz
        )
        self.child_refinement_use_slot_index = bool(child_refinement_use_slot_index)

        if self.uses_embedding_rendering:
            self.embedding_head = AnchorSemanticEmbeddingHead(
                self.input_dim,
                self.embedding_dim,
                hidden_dim=self.hidden_dim,
            )
            if self.classifier_mode == CLASSIFIER_MODE_PROTOTYPE:
                self.classifier_head = PrototypeSemanticClassifier(
                    self.embedding_dim,
                    self.num_classes,
                    init_scale=self.prototype_logit_scale_init,
                )
            else:
                self.classifier_head = SharedSemanticClassifier(
                    self.embedding_dim,
                    self.num_classes,
                )
            self.child_refinement_head = None
            if self.child_refinement_enabled:
                self.child_refinement_head = ChildSemanticRefinementHead(
                    anchor_input_dim=self.input_dim,
                    embedding_dim=self.embedding_dim,
                    hidden_dim=self.child_refinement_hidden_dim,
                    use_child_world_xyz=self.child_refinement_use_child_world_xyz,
                    use_slot_index=self.child_refinement_use_slot_index,
                )
        else:
            self.anchor_head = AnchorSemanticHead(
                self.input_dim,
                self.num_classes,
                hidden_dim=self.hidden_dim,
            )
            self.child_refinement_head = None

    @property
    def uses_embedding_rendering(self):
        return self.variant in SEMANTIC_EMBEDDING_VARIANTS

    @property
    def uses_child_refinement(self):
        return self.uses_embedding_rendering and self.child_refinement_head is not None

    def forward_anchor_inputs(self, inputs):
        if self.uses_embedding_rendering:
            embeddings = self.embedding_head(inputs)
            logits = self.classifier_head(embeddings)
            probs = torch.softmax(logits, dim=1)
            return {
                "inputs": inputs,
                "embeddings": embeddings,
                "logits": logits,
                "probs": probs,
            }

        logits = self.anchor_head(inputs)
        probs = torch.softmax(logits, dim=1)
        return {"inputs": inputs, "logits": logits, "probs": probs}

    def classify_rendered_embedding_map(self, embedding_map):
        if not self.uses_embedding_rendering:
            raise RuntimeError(
                "classify_rendered_embedding_map is only available for embedding variants."
            )
        logits = self.classifier_head.forward_map(embedding_map)
        probs = torch.softmax(logits, dim=0)
        return {"logits": logits, "probabilities": probs}

    def forward_child_semantic_delta(
        self,
        anchor_inputs,
        anchor_embeddings,
        raw_offsets,
        scaled_offsets,
        child_world_xyz=None,
    ):
        if not self.uses_child_refinement:
            raise RuntimeError(
                "forward_child_semantic_delta is only available when child refinement is enabled."
            )
        return self.child_refinement_head(
            anchor_inputs,
            anchor_embeddings,
            raw_offsets,
            scaled_offsets,
            child_world_xyz=child_world_xyz,
        )

    @classmethod
    def from_payload(cls, payload, feat_dim, device="cuda"):
        class_names = payload["class_names"]
        use_anchor_xyz = bool(payload.get("use_anchor_xyz", True))
        hidden_dim = int(payload.get("hidden_dim", 64))
        embedding_dim = int(payload.get("embedding_dim", 16))
        classifier_mode = payload.get("classifier_mode", CLASSIFIER_MODE_LINEAR)
        prototype_logit_scale_init = float(payload.get("prototype_logit_scale_init", 10.0))
        use_independent_anchor_feat = bool(payload.get("use_independent_anchor_feat", False))
        variant = payload.get("semantic_variant", BASELINE_ANCHOR_SEMANTIC_RENDERING)
        input_dim = int(payload.get("input_dim", int(feat_dim) + (3 if use_anchor_xyz else 0)))
        child_refinement_enabled = bool(payload.get("child_refinement_enabled", False))
        child_refinement_hidden_dim = int(
            payload.get("child_refinement_hidden_dim", hidden_dim)
        )
        child_refinement_use_child_world_xyz = bool(
            payload.get("child_refinement_use_child_world_xyz", False)
        )
        child_refinement_use_slot_index = bool(
            payload.get("child_refinement_use_slot_index", False)
        )
        semantic_model = cls(
            variant=variant,
            input_dim=input_dim,
            num_classes=len(class_names),
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            classifier_mode=classifier_mode,
            prototype_logit_scale_init=prototype_logit_scale_init,
            use_independent_anchor_feat=use_independent_anchor_feat,
            child_refinement_enabled=child_refinement_enabled,
            child_refinement_hidden_dim=child_refinement_hidden_dim,
            child_refinement_use_child_world_xyz=child_refinement_use_child_world_xyz,
            child_refinement_use_slot_index=child_refinement_use_slot_index,
        ).to(device)
        state_dict = payload["state_dict"]
        if variant in SEMANTIC_BASELINE_VARIANTS and state_dict:
            first_key = next(iter(state_dict))
            if first_key.startswith("net."):
                state_dict = {
                    f"anchor_head.{key}": value for key, value in state_dict.items()
                }
        semantic_model.load_state_dict(state_dict)
        semantic_model.eval()
        return semantic_model


def build_anchor_semantic_inputs(
    gaussians,
    use_anchor_xyz,
    detach_inputs=False,
    detach_anchor_feat=None,
    detach_anchor_xyz=None,
    use_independent_anchor_feat=False,
):
    if detach_anchor_feat is None:
        detach_anchor_feat = bool(detach_inputs)
    if detach_anchor_xyz is None:
        detach_anchor_xyz = bool(detach_inputs)
    anchor_feat = gaussians._anchor_feat
    if use_independent_anchor_feat:
        semantic_feat = getattr(gaussians, "_semantic_feat", None)
        if torch.is_tensor(semantic_feat) and semantic_feat.numel() > 0:
            anchor_feat = semantic_feat
    if detach_anchor_feat:
        anchor_feat = anchor_feat.detach()
    parts = [anchor_feat]
    if use_anchor_xyz:
        anchor_xyz = gaussians.get_anchor
        if detach_anchor_xyz:
            anchor_xyz = anchor_xyz.detach()
        xyz_mean = anchor_xyz.mean(dim=0, keepdim=True)
        xyz_std = anchor_xyz.std(dim=0, keepdim=True).clamp_min(1e-6)
        parts.append((anchor_xyz - xyz_mean) / xyz_std)
    return torch.cat(parts, dim=1)


def get_anchor_semantic_feature_dim(
    gaussians,
    use_independent_anchor_feat=False,
):
    anchor_feat = gaussians._anchor_feat
    if use_independent_anchor_feat:
        semantic_feat = getattr(gaussians, "_semantic_feat", None)
        if torch.is_tensor(semantic_feat) and semantic_feat.ndim == 2 and semantic_feat.numel() > 0:
            anchor_feat = semantic_feat
    return int(anchor_feat.shape[1])


def get_anchor_semantic_input_dim(
    gaussians,
    use_anchor_xyz,
    use_independent_anchor_feat=False,
):
    return get_anchor_semantic_feature_dim(
        gaussians,
        use_independent_anchor_feat=use_independent_anchor_feat,
    ) + (3 if use_anchor_xyz else 0)


def forward_anchor_semantics(
    gaussians,
    semantic_model,
    use_anchor_xyz,
    detach_inputs=False,
    detach_anchor_feat=None,
    detach_anchor_xyz=None,
    use_independent_anchor_feat=None,
):
    if use_independent_anchor_feat is None:
        use_independent_anchor_feat = bool(
            getattr(semantic_model, "use_independent_anchor_feat", False)
        )
    inputs = build_anchor_semantic_inputs(
        gaussians,
        use_anchor_xyz,
        detach_inputs=detach_inputs,
        detach_anchor_feat=detach_anchor_feat,
        detach_anchor_xyz=detach_anchor_xyz,
        use_independent_anchor_feat=use_independent_anchor_feat,
    )
    return semantic_model.forward_anchor_inputs(inputs)


def compute_local_child_semantic_refinement(
    gaussians,
    semantic_model,
    anchor_semantic_result,
    visible_mask=None,
    refinement_scale=1.0,
    detach_offsets=False,
    detach_scaling=False,
    detach_anchor_context=False,
):
    if not semantic_model.uses_child_refinement:
        return None
    refinement_scale = float(refinement_scale)
    if refinement_scale <= 0.0:
        return None
    if "embeddings" not in anchor_semantic_result:
        raise RuntimeError(
            "Child semantic refinement requires anchor embeddings in anchor_semantic_result."
        )
    if "inputs" not in anchor_semantic_result:
        raise RuntimeError(
            "Child semantic refinement requires anchor inputs in anchor_semantic_result."
        )

    if visible_mask is None:
        visible_mask = torch.ones(
            gaussians.get_anchor.shape[0],
            dtype=torch.bool,
            device=gaussians.get_anchor.device,
        )

    local_anchor_inputs = anchor_semantic_result["inputs"][visible_mask]
    local_anchor_embeddings = anchor_semantic_result["embeddings"][visible_mask]
    if detach_anchor_context:
        local_anchor_inputs = local_anchor_inputs.detach()
        local_anchor_embeddings = local_anchor_embeddings.detach()
    if local_anchor_embeddings.numel() == 0:
        child_shape = (0, gaussians.n_offsets, semantic_model.embedding_dim)
        empty = torch.empty(
            child_shape,
            dtype=local_anchor_embeddings.dtype,
            device=local_anchor_embeddings.device,
        )
        return {
            "child_delta": empty,
            "child_semantic_feat": empty,
        }

    raw_offsets = gaussians._offset[visible_mask]
    if detach_offsets:
        raw_offsets = raw_offsets.detach()
    local_anchor_xyz = gaussians.get_anchor[visible_mask]
    if detach_anchor_context:
        local_anchor_xyz = local_anchor_xyz.detach()
    local_scaling = gaussians.get_scaling[visible_mask][:, :3].unsqueeze(1)
    if detach_scaling:
        local_scaling = local_scaling.detach()
    scaled_offsets = raw_offsets * local_scaling
    child_world_xyz = None
    if bool(getattr(semantic_model, "child_refinement_use_child_world_xyz", False)):
        global_anchor_xyz = gaussians.get_anchor.detach()
        xyz_mean = global_anchor_xyz.mean(dim=0, keepdim=True)
        xyz_std = global_anchor_xyz.std(dim=0, keepdim=True).clamp_min(1e-6)
        child_world_xyz = (
            local_anchor_xyz.unsqueeze(1) + scaled_offsets - xyz_mean.unsqueeze(1)
        ) / xyz_std.unsqueeze(1)

    child_delta = semantic_model.forward_child_semantic_delta(
        local_anchor_inputs,
        local_anchor_embeddings,
        raw_offsets,
        scaled_offsets,
        child_world_xyz=child_world_xyz,
    )
    child_delta = child_delta * refinement_scale
    child_semantic_feat = local_anchor_embeddings.unsqueeze(1) + child_delta
    return {
        "child_delta": child_delta,
        "child_semantic_feat": child_semantic_feat,
    }


def classify_local_child_semantic_features(
    semantic_model,
    local_child_semantic_feat,
):
    if not semantic_model.uses_embedding_rendering:
        raise RuntimeError(
            "classify_local_child_semantic_features is only available for embedding variants."
        )
    if local_child_semantic_feat.ndim != 3:
        raise ValueError(
            "local_child_semantic_feat must be [num_visible_anchors, n_offsets, embedding_dim]"
        )

    num_visible_anchors, n_offsets, embedding_dim = local_child_semantic_feat.shape
    if embedding_dim != semantic_model.embedding_dim:
        raise ValueError(
            "local_child_semantic_feat has embedding_dim "
            f"{embedding_dim}, expected {semantic_model.embedding_dim}"
        )

    if local_child_semantic_feat.numel() == 0:
        empty_logits = torch.zeros(
            (num_visible_anchors, n_offsets, semantic_model.num_classes),
            dtype=local_child_semantic_feat.dtype,
            device=local_child_semantic_feat.device,
        )
        empty_probs = torch.zeros_like(empty_logits)
        empty_conf = torch.zeros(
            (num_visible_anchors, n_offsets),
            dtype=local_child_semantic_feat.dtype,
            device=local_child_semantic_feat.device,
        )
        return {
            "logits": empty_logits,
            "probs": empty_probs,
            "confidences": empty_conf,
        }

    flat_child_feat = local_child_semantic_feat.reshape(-1, embedding_dim)
    flat_child_logits = semantic_model.classifier_head(flat_child_feat)
    child_logits = flat_child_logits.view(
        num_visible_anchors, n_offsets, semantic_model.num_classes
    )
    child_probs = torch.softmax(child_logits, dim=-1)
    child_confidences = child_probs.amax(dim=-1)
    return {
        "logits": child_logits,
        "probs": child_probs,
        "confidences": child_confidences,
    }


def predict_anchor_semantics(gaussians, semantic_model, use_anchor_xyz):
    with torch.no_grad():
        result = forward_anchor_semantics(
            gaussians,
            semantic_model,
            use_anchor_xyz,
            use_independent_anchor_feat=getattr(
                semantic_model, "use_independent_anchor_feat", False
            ),
        )
        probs = result["probs"]
        confidences, labels = probs.max(dim=1)
        top2 = torch.topk(probs, k=min(2, probs.shape[1]), dim=1).values
        margins = top2[:, 0] - top2[:, 1] if top2.shape[1] == 2 else top2[:, 0]
    result.update(
        {
            "labels": labels,
            "confidences": confidences,
            "margins": margins,
        }
    )
    return result


def render_anchor_semantic_outputs(
    viewpoint_camera,
    gaussians,
    pipe,
    semantic_model,
    anchor_semantic_result,
    visible_mask=None,
    embedding_render_detach_gaussian_grad=False,
    child_refinement_scale=1.0,
    child_refinement_detach_offsets=False,
    child_refinement_detach_scaling=False,
    child_refinement_detach_anchor_context=False,
    semantic_render_mode=CHILD_RENDER_MODE_EMBEDDING_MAP,
):
    if semantic_render_mode not in SUPPORTED_CHILD_RENDER_MODES:
        raise ValueError(
            f"Unsupported semantic_render_mode {semantic_render_mode!r}. "
            f"Expected one of {sorted(SUPPORTED_CHILD_RENDER_MODES)!r}."
        )
    if semantic_model.uses_embedding_rendering:
        if visible_mask is None:
            visible_mask = torch.ones(
                gaussians.get_anchor.shape[0],
                dtype=torch.bool,
                device=gaussians.get_anchor.device,
            )
        child_refinement_pkg = compute_local_child_semantic_refinement(
            gaussians,
            semantic_model,
            anchor_semantic_result,
            visible_mask=visible_mask,
            refinement_scale=child_refinement_scale,
            detach_offsets=child_refinement_detach_offsets,
            detach_scaling=child_refinement_detach_scaling,
            detach_anchor_context=child_refinement_detach_anchor_context,
        )
        if child_refinement_pkg is not None:
            local_child_semantic_feat = child_refinement_pkg["child_semantic_feat"]
        else:
            local_anchor_embeddings = anchor_semantic_result["embeddings"][visible_mask]
            local_child_semantic_feat = local_anchor_embeddings.unsqueeze(1).expand(
                -1, gaussians.n_offsets, -1
            )
        child_classifier_result = classify_local_child_semantic_features(
            semantic_model,
            local_child_semantic_feat,
        )

        if semantic_render_mode == CHILD_RENDER_MODE_PROBABILITY_MAP:
            probability_pkg = render_anchor_probabilities(
                viewpoint_camera,
                gaussians,
                pipe,
                anchor_semantic_result["probs"],
                local_child_probabilities=child_classifier_result["probs"],
                visible_mask=visible_mask,
                detach_gaussian_grad=embedding_render_detach_gaussian_grad,
            )
            return {
                "render": probability_pkg["render"],
                "embedding_render": None,
                "embedding_map": None,
                "logits": torch.log(probability_pkg["probabilities"].clamp_min(1e-6)),
                "probabilities": probability_pkg["probabilities"],
                "alpha": probability_pkg["alpha"],
                "selection_mask": probability_pkg["selection_mask"],
                "child_delta": (
                    child_refinement_pkg["child_delta"]
                    if child_refinement_pkg is not None
                    else None
                ),
                "child_confidence": child_classifier_result["confidences"],
                "child_logits": child_classifier_result["logits"],
                "child_refinement_active": child_refinement_pkg is not None,
            }

        embedding_pkg = render_anchor_embeddings(
            viewpoint_camera,
            gaussians,
            pipe,
            anchor_semantic_result["embeddings"],
            local_child_embeddings=(
                child_refinement_pkg["child_semantic_feat"]
                if child_refinement_pkg is not None
                else None
            ),
            visible_mask=visible_mask,
            detach_gaussian_grad=embedding_render_detach_gaussian_grad,
        )
        classifier_result = semantic_model.classify_rendered_embedding_map(
            embedding_pkg["embedding_map"]
        )
        return {
            "render": embedding_pkg["render"],
            "embedding_render": embedding_pkg["render"],
            "embedding_map": embedding_pkg["embedding_map"],
            "logits": classifier_result["logits"],
            "probabilities": classifier_result["probabilities"],
            "alpha": embedding_pkg["alpha"],
            "selection_mask": embedding_pkg["selection_mask"],
            "child_delta": (
                child_refinement_pkg["child_delta"]
                if child_refinement_pkg is not None
                else None
            ),
            "child_confidence": child_classifier_result["confidences"],
            "child_logits": child_classifier_result["logits"],
            "child_refinement_active": child_refinement_pkg is not None,
        }

    semantic_pkg = render_anchor_probabilities(
        viewpoint_camera,
        gaussians,
        pipe,
        anchor_semantic_result["probs"],
        visible_mask=visible_mask,
    )
    semantic_pkg["logits"] = torch.log(semantic_pkg["probabilities"].clamp_min(1e-6))
    return semantic_pkg


def compute_child_semantic_regularizers(
    child_delta,
    child_confidence=None,
    confidence_power=2.0,
    min_sibling_weight=0.1,
):
    if child_delta is None or child_delta.numel() == 0:
        zero = torch.zeros(
            (),
            dtype=torch.float32,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        return {
            "delta_l2": zero,
            "sibling_smoothness": zero,
            "sibling_weights": torch.empty(
                (0,),
                dtype=torch.float32,
                device=zero.device,
            ),
        }

    delta_l2 = child_delta.square().mean()
    sibling_centered = child_delta - child_delta.mean(dim=1, keepdim=True)
    sibling_sq = sibling_centered.square().mean(dim=-1)
    if child_confidence is not None:
        if child_confidence.shape != sibling_sq.shape:
            raise ValueError(
                "child_confidence must match child layout "
                f"{tuple(sibling_sq.shape)!r}, got {tuple(child_confidence.shape)!r}"
            )
        sibling_weights = (
            1.0 - child_confidence.detach().to(dtype=sibling_sq.dtype).clamp(0.0, 1.0)
        ).pow(float(confidence_power))
        sibling_weights = sibling_weights.clamp_min(float(min_sibling_weight))
        sibling_weights = sibling_weights / sibling_weights.mean().clamp_min(1e-6)
    else:
        sibling_weights = torch.ones_like(sibling_sq)
    sibling_smoothness = (sibling_sq * sibling_weights).mean()
    return {
        "delta_l2": delta_l2,
        "sibling_smoothness": sibling_smoothness,
        "sibling_weights": sibling_weights,
    }


def build_rendered_semantic_target(label, alpha, alpha_threshold):
    target = label.clone()
    if alpha_threshold > 0:
        target = target.clone()
        target[alpha.squeeze(0) <= alpha_threshold] = -1
    return target


def compute_class_weights(target, num_classes, mode):
    if mode != "frame_inv_freq":
        return None
    valid = target[target >= 0]
    if valid.numel() == 0:
        return None
    counts = torch.bincount(valid, minlength=num_classes).float()
    present = counts > 0
    weights = torch.zeros_like(counts)
    weights[present] = 1.0 / counts[present]
    weights[present] = weights[present] / weights[present].mean().clamp_min(1e-6)
    return weights


def compute_anchor_knn_consistency_loss(
    anchor_xyz,
    anchor_logits,
    k=5,
    sample_size=512,
    loss_type="kl",
):
    num_anchors = int(anchor_xyz.shape[0])
    if num_anchors < 2:
        return None

    k = min(int(k), num_anchors - 1)
    sample_size = min(int(sample_size), num_anchors)
    if k <= 0 or sample_size <= 0:
        return None

    sample_indices = torch.randperm(num_anchors, device=anchor_xyz.device)[:sample_size]
    sampled_xyz = anchor_xyz[sample_indices]

    distances = torch.cdist(sampled_xyz, anchor_xyz)
    distances.scatter_(1, sample_indices.view(-1, 1), float("inf"))
    knn_distances, knn_indices = torch.topk(distances, k=k, largest=False, dim=1)

    anchor_probs = torch.softmax(anchor_logits, dim=1)
    sampled_probs = anchor_probs[sample_indices]
    neighbor_probs = anchor_probs[knn_indices].detach()

    weights = 1.0 / knn_distances.clamp_min(1e-6)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    neighbor_target = torch.sum(weights.unsqueeze(-1) * neighbor_probs, dim=1)
    neighbor_target = neighbor_target / neighbor_target.sum(dim=1, keepdim=True).clamp_min(1e-6)

    if loss_type == "cosine":
        loss = 1.0 - F.cosine_similarity(sampled_probs, neighbor_target, dim=1).mean()
    else:
        loss = F.kl_div(
            torch.log(sampled_probs.clamp_min(1e-6)),
            neighbor_target.clamp_min(1e-6),
            reduction="batchmean",
        )

    return {
        "loss": loss,
        "sample_indices": sample_indices,
        "knn_indices": knn_indices,
        "knn_distances": knn_distances,
    }


def make_palette(num_classes):
    base = np.array(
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
    if num_classes <= len(base):
        return base[:num_classes]
    reps = int(np.ceil(num_classes / len(base)))
    return np.tile(base, (reps, 1))[:num_classes]


def colorize_label(label, palette):
    image = np.zeros((label.shape[0], label.shape[1], 3), dtype=np.uint8)
    for idx, color in enumerate(palette):
        image[label == idx] = color
    return Image.fromarray(image)


def tensor_to_rgb_image(image_tensor):
    array = (
        image_tensor.detach()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    return Image.fromarray(array)


def tensor_channel_map_to_rgb_image(channel_map):
    if channel_map.ndim != 3:
        raise ValueError("channel_map must be [channels, height, width]")
    preview = channel_map[:3]
    if preview.shape[0] == 1:
        preview = preview.repeat(3, 1, 1)
    elif preview.shape[0] == 2:
        preview = torch.cat([preview, preview[:1]], dim=0)
    preview = preview.detach()
    channel_min = preview.amin(dim=(1, 2), keepdim=True)
    channel_max = preview.amax(dim=(1, 2), keepdim=True)
    normalized = (preview - channel_min) / (channel_max - channel_min).clamp_min(1e-6)
    return tensor_to_rgb_image(normalized)


def tensor_norm_map_to_rgb_image(channel_map):
    if channel_map.ndim != 3:
        raise ValueError("channel_map must be [channels, height, width]")
    norm_map = channel_map.detach().norm(dim=0, keepdim=True)
    norm_min = norm_map.amin()
    norm_max = norm_map.amax()
    normalized = (norm_map - norm_min) / (norm_max - norm_min).clamp_min(1e-6)
    return tensor_to_rgb_image(normalized.repeat(3, 1, 1))


def compose_horizontal_panel(images):
    valid_images = [img for img in images if img is not None]
    if not valid_images:
        return None
    max_height = max(img.height for img in valid_images)
    widths = [img.width for img in valid_images]
    panel = Image.new("RGB", (sum(widths), max_height))
    offset = 0
    for img in valid_images:
        rgb_img = img.convert("RGB")
        if rgb_img.height != max_height:
            canvas = Image.new("RGB", (rgb_img.width, max_height))
            canvas.paste(rgb_img, (0, 0))
            rgb_img = canvas
        panel.paste(rgb_img, (offset, 0))
        offset += rgb_img.width
    return panel


def save_anchor_prediction_artifacts(
    output_dir,
    anchor_xyz,
    semantic_result,
    class_names,
    file_prefix="anchor_predictions",
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = semantic_result["labels"].detach().cpu().numpy()
    confidences = semantic_result["confidences"].detach().cpu().numpy()
    margins = semantic_result["margins"].detach().cpu().numpy()
    probs = semantic_result["probs"].detach().cpu().numpy()
    anchor_xyz = np.asarray(anchor_xyz, dtype=np.float32)
    payload = {
        "anchor_xyz": anchor_xyz,
        "labels": np.asarray(labels, dtype=np.int32),
        "confidences": np.asarray(confidences, dtype=np.float32),
        "margins": np.asarray(margins, dtype=np.float32),
        "probs": np.asarray(probs, dtype=np.float32),
    }
    if "embeddings" in semantic_result:
        payload["embeddings"] = np.asarray(
            semantic_result["embeddings"].detach().cpu().numpy(),
            dtype=np.float32,
        )
    if "logits" in semantic_result:
        payload["logits"] = np.asarray(
            semantic_result["logits"].detach().cpu().numpy(),
            dtype=np.float32,
        )
    np.savez_compressed(output_dir / f"{file_prefix}.npz", **payload)

    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=len(class_names))
    summary = {
        "class_names": list(class_names),
        "anchor_count": int(len(labels)),
        "class_anchor_counts": {
            class_name: int(counts[idx]) for idx, class_name in enumerate(class_names)
        },
    }
    with open(output_dir / f"{file_prefix}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_colored_anchor_ply(
        output_dir / f"{file_prefix}_colored.ply",
        anchor_xyz=anchor_xyz,
        labels=labels,
        class_names=class_names,
    )


def save_colored_anchor_ply(output_path, anchor_xyz, labels, class_names):
    palette = make_palette(len(class_names))
    vertex_colors = palette[np.asarray(labels, dtype=np.int64)]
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


def save_rendered_semantic_visualizations(
    output_dir,
    image_name,
    rendered_rgb,
    gt_rgb,
    predicted_label,
    gt_label,
    palette,
    rendered_embedding_map=None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_image = colorize_label(predicted_label.detach().cpu().numpy(), palette)
    gt_mask_image = colorize_label(gt_label.detach().cpu().numpy(), palette)
    rendered_rgb_image = tensor_to_rgb_image(rendered_rgb)
    gt_rgb_image = tensor_to_rgb_image(gt_rgb)
    embedding_preview = None
    embedding_norm = None
    if rendered_embedding_map is not None:
        embedding_preview = tensor_channel_map_to_rgb_image(rendered_embedding_map)
        embedding_norm = tensor_norm_map_to_rgb_image(rendered_embedding_map)
    comparison = compose_horizontal_panel(
        [
            rendered_rgb_image,
            pred_image,
            gt_mask_image,
            gt_rgb_image,
            embedding_preview,
            embedding_norm,
        ]
    )

    pred_image.save(output_dir / f"{image_name}_rendered_segmentation.png")
    gt_mask_image.save(output_dir / f"{image_name}_gt_mask.png")
    rendered_rgb_image.save(output_dir / f"{image_name}_rgb_render.png")
    gt_rgb_image.save(output_dir / f"{image_name}_rgb_gt.png")
    if embedding_preview is not None:
        embedding_preview.save(output_dir / f"{image_name}_rendered_embedding_preview.png")
    if embedding_norm is not None:
        embedding_norm.save(output_dir / f"{image_name}_rendered_embedding_norm.png")
    if comparison is not None:
        comparison.save(output_dir / f"{image_name}_rgb_segmentation_comparison.png")


def evaluate_anchor_semantic_rendering(
    cameras,
    gaussians,
    semantic_model,
    pipe,
    label_provider,
    class_names,
    background_name,
    alpha_threshold,
    use_anchor_xyz,
    output_dir,
    max_visualizations=4,
    save_anchor_predictions=False,
    rgb_background=None,
    semantic_render_mode=CHILD_RENDER_MODE_EMBEDDING_MAP,
    auxiliary_class_names=None,
):
    os.makedirs(output_dir, exist_ok=True)
    confusion = torch.zeros(len(class_names), len(class_names), dtype=torch.int64, device="cuda")
    palette = make_palette(len(class_names))
    background_index = class_names.index(background_name) if background_name in class_names else None

    gaussians_was_training = gaussians.mlp_opacity.training
    semantic_model_was_training = semantic_model.training
    gaussians.eval()
    semantic_model.eval()

    semantic_background = torch.zeros(3, dtype=torch.float32, device="cuda")
    rgb_background = rgb_background if rgb_background is not None else semantic_background

    with torch.no_grad():
        anchor_semantic_result = predict_anchor_semantics(
            gaussians, semantic_model, use_anchor_xyz=use_anchor_xyz
        )
        if save_anchor_predictions:
            save_anchor_prediction_artifacts(
                output_dir=os.path.join(output_dir, "anchor_predictions"),
                anchor_xyz=gaussians.get_anchor.detach().cpu().numpy(),
                semantic_result=anchor_semantic_result,
                class_names=class_names,
            )

        for idx, viewpoint in enumerate(cameras):
            visible_mask = prefilter_voxel(viewpoint, gaussians, pipe, semantic_background)
            semantic_pkg = render_anchor_semantic_outputs(
                viewpoint,
                gaussians,
                pipe,
                semantic_model,
                anchor_semantic_result,
                visible_mask=visible_mask,
                semantic_render_mode=semantic_render_mode,
            )
            probabilities = semantic_pkg["probabilities"]
            alpha = semantic_pkg["alpha"]

            pred = probabilities.argmax(dim=0)
            if background_index is not None:
                pred = pred.clone()
                pred[alpha.squeeze(0) <= alpha_threshold] = background_index

            label = label_provider.get_label(
                viewpoint.image_name, viewpoint.image_width, viewpoint.image_height
            )
            confusion = update_confusion(confusion, pred, label, len(class_names))

            if idx < max_visualizations:
                rgb_pkg = render(
                    viewpoint,
                    gaussians,
                    pipe,
                    rgb_background,
                    visible_mask=visible_mask,
                )
                save_rendered_semantic_visualizations(
                    output_dir=os.path.join(output_dir, "visualizations"),
                    image_name=viewpoint.image_name,
                    rendered_rgb=rgb_pkg["render"],
                    gt_rgb=viewpoint.original_image[0:3, :, :],
                    predicted_label=pred,
                    gt_label=label,
                    palette=palette,
                    rendered_embedding_map=semantic_pkg.get("embedding_map"),
                )

    auxiliary_class_names = set(auxiliary_class_names or [])
    metrics = compute_iou_metrics(
        confusion.cpu(),
        class_names,
        exclude_class_names=auxiliary_class_names,
    )
    if background_index is not None:
        fg_names = [
            name
            for name in class_names
            if name != background_name and name not in auxiliary_class_names
        ]
        fg_scores = [metrics["class_iou"][name] for name in fg_names]
        metrics["foreground_miou"] = float(sum(fg_scores) / max(len(fg_scores), 1))

    if gaussians_was_training:
        gaussians.train()
    if semantic_model_was_training:
        semantic_model.train()
    return metrics
