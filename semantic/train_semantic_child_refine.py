import json
import logging
import os
import sys
import uuid
from argparse import ArgumentParser, Namespace
from random import randint

import torch
from tqdm import tqdm

from .anchor_semantic_rendering import (
    ANCHOR_SEMANTIC_EMBEDDING_RENDERING,
    BASELINE_ANCHOR_SEMANTIC_RENDERING,
    BASELINE_ANCHOR_SEMANTIC_RENDERING_PLUS_3D_REG,
    CHILD_RENDER_MODE_EMBEDDING_MAP,
    CHILD_RENDER_MODE_PROBABILITY_MAP,
    SUPPORTED_SEMANTIC_VARIANTS,
    AnchorSemanticModel,
    build_rendered_semantic_target,
    compute_anchor_knn_consistency_loss,
    compute_child_semantic_regularizers,
    compute_class_weights,
    evaluate_anchor_semantic_rendering,
    forward_anchor_semantics,
    get_anchor_semantic_feature_dim,
    get_anchor_semantic_input_dim,
    predict_anchor_semantics,
    render_anchor_semantic_outputs,
    save_anchor_prediction_artifacts,
)
from arguments import ModelParams, OptimizationParams, PipelineParams, ParamGroup
from gaussian_renderer import prefilter_voxel, render
from scene import Scene, GaussianModel
from .semantic_utils import MaskLabelProvider, load_flat_root_names
from utils.general_utils import safe_state
from utils.loss_utils import l1_loss, ssim
from utils.system_utils import searchForMaxIteration


class TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


def install_output_capture(model_path):
    os.makedirs(model_path, exist_ok=True)
    log_path = os.path.join(model_path, "semantic_outputs.log")
    log_stream = open(log_path, "a", encoding="utf-8", buffering=1)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = TeeStream(original_stdout, log_stream)
    sys.stderr = TeeStream(original_stderr, log_stream)
    return log_stream


def _populate_base_semantic_params(target):
    target.mask_root = ""
    target.hierarchy_path = ""
    target.semantic_variant = ANCHOR_SEMANTIC_EMBEDDING_RENDERING
    target.synthetic_background_name = "background"
    target.semantic_start_iteration = 600
    target.semantic_warmup = 400
    target.semantic_weight = 1.0
    target.semantic_head_lr = 0.01
    target.semantic_alpha_threshold = 1e-4
    target.semantic_class_balance = "frame_inv_freq"
    target.semantic_head_hidden_dim = 64
    target.semantic_embedding_dim = 16
    target.semantic_anchor_feature_dim = 16
    target.semantic_use_anchor_xyz = True
    target.semantic_use_independent_anchor_feat = True
    target.semantic_child_refinement_enabled = True
    target.semantic_child_render_mode = CHILD_RENDER_MODE_EMBEDDING_MAP
    target.semantic_child_refinement_hidden_dim = 64
    target.semantic_child_refinement_start_iteration = -1
    target.semantic_child_refinement_warmup = 400
    target.semantic_child_detach_anchor_context = False
    target.semantic_child_use_child_world_xyz = False
    target.semantic_child_use_slot_index = False
    target.semantic_child_delta_reg_weight = 0.0
    target.semantic_child_sibling_smoothness_weight = 1e-3
    target.semantic_child_sibling_confidence_power = 2.0
    target.semantic_child_sibling_min_weight = 0.1
    target.semantic_eval_interval = 1000
    target.semantic_save_best_only = False
    target.semantic_eval_use_train_subset = False
    target.semantic_eval_train_subset_holdout = 8
    target.semantic_eval_train_subset_offset = 0
    target.eval_visualization_views = 4
    target.semantic_save_anchor_predictions = True
    target.semantic_3d_reg_enabled = False
    target.semantic_3d_reg_weight = 0.2
    target.semantic_3d_reg_k = 5
    target.semantic_3d_reg_sample_size = 512
    target.semantic_3d_reg_type = "kl"
    target.semantic_3d_reg_start_iteration = 600
    target.semantic_3d_reg_interval = 4
    target.resume_checkpoint_dir = ""


def _populate_extended_semantic_params(target):
    target.semantic_contrastive_enabled = False
    target.semantic_contrastive_weight = 0.1
    target.semantic_contrastive_start_iteration = 600
    target.semantic_contrastive_warmup = 400
    target.semantic_contrastive_temperature = 0.07
    target.semantic_contrastive_max_samples = 384
    target.semantic_contrastive_alpha_threshold = 0.25
    target.semantic_contrastive_gradient_mode = "full_render_chain"
    target.semantic_anchor_pseudo_enabled = False
    target.semantic_anchor_pseudo_weight = 0.5
    target.semantic_anchor_pseudo_start_iteration = 600
    target.semantic_anchor_pseudo_warmup = 400
    target.semantic_anchor_pseudo_refresh_interval = 500
    target.semantic_anchor_pseudo_min_views = 2
    target.semantic_anchor_pseudo_min_pixels = 32
    target.semantic_anchor_pseudo_min_ratio = 0.6
    target.semantic_anchor_pseudo_max_views = 48
    target.semantic_anchor_pseudo_include_background = True
    target.semantic_anchor_pseudo_min_margin = 0.1
    target.semantic_anchor_pseudo_use_soft_targets = 1
    target.semantic_child_pseudo_enabled = False
    target.semantic_child_pseudo_weight = 0.5
    target.semantic_child_pseudo_start_iteration = -1
    target.semantic_child_pseudo_warmup = 400
    target.semantic_child_pseudo_max_views = 48
    target.semantic_child_pseudo_min_views = 2
    target.semantic_child_pseudo_min_score = 0.6
    target.semantic_child_pseudo_min_margin = 0.15
    target.semantic_child_pseudo_use_soft_targets = 1
    target.semantic_classifier_mode = "linear"
    target.semantic_prototype_logit_scale_init = 10.0
    target.semantic_auxiliary_garbage_class_enabled = False
    target.semantic_auxiliary_garbage_class_name = "garbage"
    target.semantic_pseudo_cache_dir = ""


def apply_child_refine_defaults(target):
    target.semantic_variant = ANCHOR_SEMANTIC_EMBEDDING_RENDERING
    target.semantic_use_independent_anchor_feat = True
    target.semantic_child_refinement_enabled = True
    target.semantic_child_render_mode = CHILD_RENDER_MODE_EMBEDDING_MAP


class BaseSemanticParams(ParamGroup):
    def __init__(self, parser):
        _populate_base_semantic_params(self)
        del self.semantic_variant
        del self.semantic_use_independent_anchor_feat
        del self.semantic_child_refinement_enabled
        del self.semantic_child_render_mode
        del self.semantic_child_delta_reg_weight
        super().__init__(parser, "Semantic Parameters")


class SemanticParams(ParamGroup):
    def __init__(self, parser):
        _populate_base_semantic_params(self)
        _populate_extended_semantic_params(self)
        super().__init__(parser, "Semantic Parameters")


def get_logger(model_path):
    logger = logging.getLogger(f"semantic_train_{model_path}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    return logger


def save_args(model_path, args):
    os.makedirs(model_path, exist_ok=True)
    with open(os.path.join(model_path, "cfg_args"), "w", encoding="utf-8") as f:
        f.write(str(Namespace(**vars(args))))
    with open(os.path.join(model_path, "args_full.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)
    with open(os.path.join(model_path, "cmdline.txt"), "w", encoding="utf-8") as f:
        f.write("python " + " ".join(sys.argv))


def warmup_factor(iteration, start_iteration, warmup_iters):
    if iteration < start_iteration:
        return 0.0
    if warmup_iters <= 0:
        return 1.0
    return min(1.0, float(iteration - start_iteration + 1) / float(warmup_iters))


def resolve_semantic_feature_dim(dataset, sem):
    if bool(getattr(sem, "semantic_use_independent_anchor_feat", False)):
        return int(getattr(sem, "semantic_anchor_feature_dim", sem.semantic_embedding_dim))
    return int(dataset.feat_dim)


def resolve_child_refinement_schedule(sem):
    start_iteration = int(
        getattr(sem, "semantic_child_refinement_start_iteration", -1)
    )
    if start_iteration < 0:
        start_iteration = int(sem.semantic_start_iteration) + int(sem.semantic_warmup)
    warmup_iters = int(
        getattr(sem, "semantic_child_refinement_warmup", sem.semantic_warmup)
    )
    return start_iteration, max(warmup_iters, 0)


def get_eval_cameras(
    scene,
    split_name,
    use_train_subset=False,
    train_subset_holdout=8,
    train_subset_offset=0,
):
    if split_name == "test":
        return scene.getTestCameras()
    if split_name == "train_subset":
        cameras = sorted(scene.getTrainCameras(), key=lambda cam: cam.image_name)
        holdout = max(int(train_subset_holdout), 1)
        offset = int(train_subset_offset) % holdout
        return [cam for idx, cam in enumerate(cameras) if idx % holdout == offset]
    return scene.getTrainCameras()


def evaluate_semantics(
    scene,
    gaussians,
    semantic_model,
    pipe,
    label_provider,
    class_names,
    background_name,
    alpha_threshold,
    use_anchor_xyz,
    split_name,
    output_dir,
    use_train_subset=False,
    train_subset_holdout=8,
    train_subset_offset=0,
    max_visualizations=4,
    save_anchor_predictions=True,
    rgb_background=None,
    semantic_render_mode=CHILD_RENDER_MODE_EMBEDDING_MAP,
    auxiliary_class_names=None,
):
    cameras = get_eval_cameras(
        scene,
        split_name,
        use_train_subset=use_train_subset,
        train_subset_holdout=train_subset_holdout,
        train_subset_offset=train_subset_offset,
    )
    if not cameras:
        return None
    return evaluate_anchor_semantic_rendering(
        cameras=cameras,
        gaussians=gaussians,
        semantic_model=semantic_model,
        pipe=pipe,
        label_provider=label_provider,
        class_names=class_names,
        background_name=background_name,
        alpha_threshold=alpha_threshold,
        use_anchor_xyz=use_anchor_xyz,
        output_dir=output_dir,
        max_visualizations=max_visualizations,
        save_anchor_predictions=save_anchor_predictions,
        rgb_background=(
            rgb_background
            if rgb_background is not None
            else torch.zeros(3, dtype=torch.float32, device="cuda")
        ),
        semantic_render_mode=semantic_render_mode,
        auxiliary_class_names=auxiliary_class_names,
    )


def save_metrics(metrics, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def metric_score(metrics):
    if metrics is None:
        return float("-inf")
    if "foreground_miou" in metrics:
        return float(metrics["foreground_miou"])
    return float(metrics["overall_miou"])


def build_semantic_head_payload(semantic_model, class_names, sem):
    return {
        "state_dict": semantic_model.state_dict(),
        "class_names": class_names,
        "synthetic_background_name": sem.synthetic_background_name,
        "semantic_variant": semantic_model.variant,
        "render_aware_segmentation": True,
        "hidden_dim": int(semantic_model.hidden_dim),
        "embedding_dim": int(semantic_model.embedding_dim),
        "input_dim": int(semantic_model.input_dim),
        "classifier_mode": str(getattr(semantic_model, "classifier_mode", "linear")),
        "prototype_logit_scale_init": float(
            getattr(semantic_model, "prototype_logit_scale_init", 10.0)
        ),
        "use_anchor_xyz": bool(sem.semantic_use_anchor_xyz),
        "use_independent_anchor_feat": bool(semantic_model.use_independent_anchor_feat),
        "child_refinement_enabled": bool(
            getattr(semantic_model, "uses_child_refinement", False)
        ),
        "child_refinement_hidden_dim": int(
            getattr(semantic_model, "child_refinement_hidden_dim", sem.semantic_head_hidden_dim)
        ),
        "child_refinement_use_child_world_xyz": bool(
            getattr(semantic_model, "child_refinement_use_child_world_xyz", False)
        ),
        "child_refinement_use_slot_index": bool(
            getattr(semantic_model, "child_refinement_use_slot_index", False)
        ),
        "semantic_child_render_mode": str(
            getattr(sem, "semantic_child_render_mode", CHILD_RENDER_MODE_EMBEDDING_MAP)
        ),
        "semantic_3d_reg_enabled": bool(sem.semantic_3d_reg_enabled),
        "semantic_3d_reg_weight": float(sem.semantic_3d_reg_weight),
        "semantic_3d_reg_k": int(sem.semantic_3d_reg_k),
        "semantic_3d_reg_sample_size": int(sem.semantic_3d_reg_sample_size),
        "semantic_3d_reg_type": sem.semantic_3d_reg_type,
        "semantic_3d_reg_start_iteration": int(sem.semantic_3d_reg_start_iteration),
        "semantic_3d_reg_interval": int(sem.semantic_3d_reg_interval),
        "semantic_anchor_feature_dim": int(
            getattr(sem, "semantic_anchor_feature_dim", sem.semantic_embedding_dim)
        ),
        "semantic_child_refinement_start_iteration": int(
            getattr(sem, "semantic_child_refinement_start_iteration", -1)
        ),
        "semantic_child_refinement_warmup": int(
            getattr(sem, "semantic_child_refinement_warmup", sem.semantic_warmup)
        ),
        "semantic_child_delta_reg_weight": float(
            getattr(sem, "semantic_child_delta_reg_weight", 0.0)
        ),
        "semantic_child_sibling_smoothness_weight": float(
            getattr(sem, "semantic_child_sibling_smoothness_weight", 1e-3)
        ),
        "semantic_child_sibling_confidence_power": float(
            getattr(sem, "semantic_child_sibling_confidence_power", 2.0)
        ),
        "semantic_child_sibling_min_weight": float(
            getattr(sem, "semantic_child_sibling_min_weight", 0.1)
        ),
        "auxiliary_class_names": (
            [str(getattr(sem, "semantic_auxiliary_garbage_class_name", "garbage"))]
            if bool(getattr(sem, "semantic_auxiliary_garbage_class_enabled", False))
            else []
        ),
    }


def save_best_model_artifacts(
    dataset, gaussians, semantic_model, class_names, sem, iteration, split_name, metrics
):
    best_dir = os.path.join(dataset.model_path, "best_model")
    os.makedirs(best_dir, exist_ok=True)

    gaussians.save_ply(os.path.join(best_dir, "point_cloud.ply"))
    gaussians.save_mlp_checkpoints(best_dir)
    torch.save(
        build_semantic_head_payload(semantic_model, class_names, sem),
        os.path.join(best_dir, "semantic_head.pth"),
    )
    with open(os.path.join(best_dir, "class_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({name: idx for idx, name in enumerate(class_names)}, f, indent=2)
    save_metrics(
        {
            "best_iteration": iteration,
            "best_split": split_name,
            "best_score": metric_score(metrics),
            "metrics": metrics,
        },
        os.path.join(best_dir, "best_metrics.json"),
    )


def log_metric_summary(logger, prefix, metrics):
    if metrics is None:
        logger.info("%s: none", prefix)
        return
    fg = metrics.get("foreground_miou")
    if fg is None:
        logger.info("%s: overall_miou=%.6f", prefix, metrics["overall_miou"])
    else:
        logger.info(
            "%s: overall_miou=%.6f foreground_miou=%.6f",
            prefix,
            metrics["overall_miou"],
            fg,
        )


def resolve_resume_checkpoint_paths(resume_dir):
    resume_dir = os.path.abspath(resume_dir)
    semantic_head_path = os.path.join(resume_dir, "semantic_head.pth")
    best_metrics_path = os.path.join(resume_dir, "best_metrics.json")
    semantic_metrics_path = os.path.join(resume_dir, "semantic_metrics.json")

    point_cloud_path = os.path.join(resume_dir, "point_cloud.ply")
    model_dir = resume_dir
    iteration_hint = None
    if os.path.isfile(point_cloud_path):
        return {
            "resume_dir": resume_dir,
            "model_dir": model_dir,
            "point_cloud_path": point_cloud_path,
            "semantic_head_path": semantic_head_path,
            "best_metrics_path": best_metrics_path,
            "semantic_metrics_path": semantic_metrics_path,
            "iteration_hint": iteration_hint,
        }

    point_cloud_root = os.path.join(resume_dir, "point_cloud")
    if os.path.isdir(point_cloud_root):
        iteration_hint = int(searchForMaxIteration(point_cloud_root))
        model_dir = os.path.join(point_cloud_root, f"iteration_{iteration_hint}")
        point_cloud_path = os.path.join(model_dir, "point_cloud.ply")
        if os.path.isfile(point_cloud_path):
            return {
                "resume_dir": resume_dir,
                "model_dir": model_dir,
                "point_cloud_path": point_cloud_path,
                "semantic_head_path": semantic_head_path,
                "best_metrics_path": best_metrics_path,
                "semantic_metrics_path": semantic_metrics_path,
                "iteration_hint": iteration_hint,
            }

    return {
        "resume_dir": resume_dir,
        "model_dir": model_dir,
        "point_cloud_path": point_cloud_path,
        "semantic_head_path": semantic_head_path,
        "best_metrics_path": best_metrics_path,
        "semantic_metrics_path": semantic_metrics_path,
        "iteration_hint": iteration_hint,
    }


def load_resume_state(dataset, gaussians, sem, logger):
    resume_dir = str(getattr(sem, "resume_checkpoint_dir", "") or "").strip()
    if not resume_dir:
        return {
            "resume_iteration": 0,
            "semantic_model": None,
            "best_score": float("-inf"),
            "best_iteration": None,
            "best_split_name": None,
        }

    resolved_paths = resolve_resume_checkpoint_paths(resume_dir)
    resume_dir = resolved_paths["resume_dir"]
    point_cloud_path = resolved_paths["point_cloud_path"]
    semantic_head_path = resolved_paths["semantic_head_path"]
    best_metrics_path = resolved_paths["best_metrics_path"]
    semantic_metrics_path = resolved_paths["semantic_metrics_path"]
    model_dir = resolved_paths["model_dir"]
    iteration_hint = resolved_paths["iteration_hint"]
    missing = [
        path
        for path in (point_cloud_path, semantic_head_path)
        if not os.path.isfile(path)
    ]
    if missing:
        raise FileNotFoundError(
            "Resume checkpoint is incomplete. Missing files: "
            + ", ".join(missing)
        )

    logger.info("Resuming from checkpoint dir: %s", resume_dir)
    gaussians.load_ply_sparse_gaussian(point_cloud_path)
    gaussians.load_mlp_checkpoints(model_dir)

    payload = torch.load(semantic_head_path, map_location="cuda")
    checkpoint_variant = payload.get(
        "semantic_variant", BASELINE_ANCHOR_SEMANTIC_RENDERING
    )
    if checkpoint_variant != sem.semantic_variant:
        raise ValueError(
            "semantic_variant mismatch between args "
            f"({sem.semantic_variant!r}) and checkpoint ({checkpoint_variant!r})."
        )
    checkpoint_render_mode = str(
        payload.get("semantic_child_render_mode", CHILD_RENDER_MODE_EMBEDDING_MAP)
    )
    expected_render_mode = str(
        getattr(sem, "semantic_child_render_mode", CHILD_RENDER_MODE_EMBEDDING_MAP)
    )
    if checkpoint_render_mode != expected_render_mode:
        raise ValueError(
            "semantic_child_render_mode mismatch between args "
            f"({expected_render_mode!r}) and checkpoint ({checkpoint_render_mode!r})."
        )

    semantic_model = AnchorSemanticModel.from_payload(
        payload,
        feat_dim=get_anchor_semantic_feature_dim(
            gaussians,
            use_independent_anchor_feat=bool(
                payload.get("use_independent_anchor_feat", False)
            ),
        ),
        device="cuda",
    )
    semantic_model.train()

    best_score = float("-inf")
    best_iteration = None
    best_split_name = None
    resume_iteration = int(iteration_hint) if iteration_hint is not None else 0
    if os.path.isfile(best_metrics_path):
        with open(best_metrics_path, "r", encoding="utf-8") as f:
            best_payload = json.load(f)
        best_score = float(best_payload.get("best_score", float("-inf")))
        best_iteration = best_payload.get("best_iteration")
        best_split_name = best_payload.get("best_split")
        if best_iteration is not None and iteration_hint is None:
            resume_iteration = int(best_iteration)
    elif os.path.isfile(semantic_metrics_path):
        with open(semantic_metrics_path, "r", encoding="utf-8") as f:
            semantic_metrics = json.load(f)
        best_payload = semantic_metrics.get("best")
        if isinstance(best_payload, dict):
            best_score = float(best_payload.get("score", float("-inf")))
            best_iteration = best_payload.get("iteration")
            best_split_name = best_payload.get("split")
    logger.info(
        "Resume metadata: iteration=%d best_score=%.6f best_split=%s model_dir=%s",
        resume_iteration,
        best_score,
        best_split_name if best_split_name is not None else "n/a",
        model_dir,
    )
    return {
        "resume_iteration": resume_iteration,
        "semantic_model": semantic_model,
        "best_score": best_score,
        "best_iteration": best_iteration,
        "best_split_name": best_split_name,
    }


def training(dataset, opt, pipe, sem, args, logger):
    if sem.semantic_variant not in SUPPORTED_SEMANTIC_VARIANTS:
        raise ValueError(
            "Unknown semantic_variant "
            f"{sem.semantic_variant!r}. Expected one of "
            f"{sorted(SUPPORTED_SEMANTIC_VARIANTS)!r}."
        )
    if sem.semantic_variant == BASELINE_ANCHOR_SEMANTIC_RENDERING_PLUS_3D_REG:
        sem.semantic_3d_reg_enabled = True
    if bool(getattr(sem, "semantic_child_refinement_enabled", False)):
        if sem.semantic_variant != ANCHOR_SEMANTIC_EMBEDDING_RENDERING:
            raise ValueError(
                "semantic_child_refinement_enabled=True requires "
                "semantic_variant=anchor_semantic_embedding_rendering."
            )
    semantic_render_mode = str(
        getattr(sem, "semantic_child_render_mode", CHILD_RENDER_MODE_EMBEDDING_MAP)
    )
    if semantic_render_mode not in {
        CHILD_RENDER_MODE_EMBEDDING_MAP,
        CHILD_RENDER_MODE_PROBABILITY_MAP,
    }:
        raise ValueError(
            "Unsupported semantic_child_render_mode "
            f"{semantic_render_mode!r}."
        )

    class_names = load_flat_root_names(sem.hierarchy_path)
    label_provider = MaskLabelProvider(
        sem.mask_root,
        class_names,
        synthetic_background_name=sem.synthetic_background_name,
        overlap_mode="ignore",
    )
    class_names = label_provider.class_names
    if (
        str(getattr(sem, "semantic_classifier_mode", "linear")) == "prototype"
        and semantic_render_mode == CHILD_RENDER_MODE_EMBEDDING_MAP
    ):
        logger.warning(
            "Prototype classifier expects probability rendering for the primary semantic loss; overriding semantic_child_render_mode to %s.",
            CHILD_RENDER_MODE_PROBABILITY_MAP,
        )
        semantic_render_mode = CHILD_RENDER_MODE_PROBABILITY_MAP
        sem.semantic_child_render_mode = semantic_render_mode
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
    logger.info("Child semantic render mode: %s", semantic_render_mode)
    logger.info(
        "Semantic anchor feature dim: %d",
        int(resolve_semantic_feature_dim(dataset, sem)),
    )
    if sem.semantic_variant == ANCHOR_SEMANTIC_EMBEDDING_RENDERING:
        logger.info("Semantic embedding dim: %d", int(sem.semantic_embedding_dim))
    child_refine_start, child_refine_warmup = resolve_child_refinement_schedule(sem)
    logger.info(
        "Child semantic refinement: enabled=%s hidden_dim=%d start=%d warmup=%d sibling_smooth=%.6f conf_power=%.3f min_weight=%.3f",
        bool(getattr(sem, "semantic_child_refinement_enabled", False)),
        int(getattr(sem, "semantic_child_refinement_hidden_dim", 64)),
        child_refine_start,
        child_refine_warmup,
        float(getattr(sem, "semantic_child_sibling_smoothness_weight", 1e-3)),
        float(getattr(sem, "semantic_child_sibling_confidence_power", 2.0)),
        float(getattr(sem, "semantic_child_sibling_min_weight", 0.1)),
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
    best_score = float(resume_state["best_score"])
    best_iteration = resume_state["best_iteration"]
    best_split_name = resume_state["best_split_name"]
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
        desc=f"Semantic training ({sem.semantic_variant})",
    )
    last_progress = resume_iteration

    background = torch.tensor(
        [1, 1, 1] if dataset.white_background else [0, 0, 0],
        dtype=torch.float32,
        device="cuda",
    )

    if resume_iteration >= opt.iterations:
        logger.info(
            "Resume iteration %d already reaches target iterations %d; running final evaluation only.",
            resume_iteration,
            opt.iterations,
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
        radii = render_pkg["radii"]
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
        semantic_loss = torch.zeros((), device="cuda")
        reg_3d_loss = torch.zeros((), device="cuda")
        child_delta_reg_loss = torch.zeros((), device="cuda")
        child_sibling_smoothness_loss = torch.zeros((), device="cuda")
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
                    child_refinement_use_child_world_xyz=bool(
                        getattr(sem, "semantic_child_use_child_world_xyz", False)
                    ),
                    child_refinement_use_slot_index=bool(
                        getattr(sem, "semantic_child_use_slot_index", False)
                    ),
                ).cuda()
                semantic_optimizer = torch.optim.Adam(
                    semantic_model.parameters(), lr=sem.semantic_head_lr
                )

            anchor_semantic_result = forward_anchor_semantics(
                gaussians,
                semantic_model,
                sem.semantic_use_anchor_xyz,
                detach_anchor_xyz=True,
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
                child_refinement_detach_offsets=True,
                child_refinement_detach_scaling=True,
                child_refinement_detach_anchor_context=bool(
                    getattr(sem, "semantic_child_detach_anchor_context", False)
                ),
                semantic_render_mode=semantic_render_mode,
            )
            target = label_provider.get_label(
                viewpoint_cam.image_name, viewpoint_cam.image_width, viewpoint_cam.image_height
            )
            semantic_target = build_rendered_semantic_target(
                target,
                semantic_pkg["alpha"],
                sem.semantic_alpha_threshold,
            )
            semantic_loss = torch.nn.functional.cross_entropy(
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
                    semantic_pkg["child_delta"],
                    child_confidence=semantic_pkg.get("child_confidence"),
                    confidence_power=float(
                        getattr(sem, "semantic_child_sibling_confidence_power", 2.0)
                    ),
                    min_sibling_weight=float(
                        getattr(sem, "semantic_child_sibling_min_weight", 0.1)
                    ),
                )
                child_delta_reg_loss = child_reg["delta_l2"]
                child_sibling_smoothness_loss = child_reg["sibling_smoothness"]
                total_loss = total_loss + float(
                    getattr(sem, "semantic_child_delta_reg_weight", 0.0)
                ) * child_delta_reg_loss
                total_loss = total_loss + float(
                    getattr(sem, "semantic_child_sibling_smoothness_weight", 1e-3)
                ) * child_sibling_smoothness_loss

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
                    "iter=%d total=%.6f rgb_l1=%.6f rgb_ssim=%.6f sem=%.6f cdel=%.6f csib=%.6f reg3d=%.6f sem_factor=%.3f child_factor=%.3f anchors=%d elapsed_ms=%.2f",
                    iteration,
                    total_loss.item(),
                    rgb_l1.item(),
                    rgb_ssim.item(),
                    semantic_loss.item(),
                    child_delta_reg_loss.item(),
                    child_sibling_smoothness_loss.item(),
                    reg_3d_loss.item(),
                    semantic_factor,
                    child_refinement_factor,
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
                    semantic_render_mode=semantic_render_mode,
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
        anchor_semantic_result = predict_anchor_semantics(
            gaussians,
            semantic_model,
            use_anchor_xyz=sem.semantic_use_anchor_xyz,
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
        semantic_render_mode=semantic_render_mode,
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
            semantic_render_mode=semantic_render_mode,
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
            semantic_render_mode=semantic_render_mode,
        )

    metrics = {
        "semantic_variant": sem.semantic_variant,
        "render_aware_segmentation": True,
        "embedding_rendering": sem.semantic_variant == ANCHOR_SEMANTIC_EMBEDDING_RENDERING,
        "child_render_mode": semantic_render_mode,
        "semantic_anchor_inputs": (
            "independent_semantic_feat"
            if bool(getattr(sem, "semantic_use_independent_anchor_feat", False))
            else "shared_anchor_feat"
        ),
        "train": train_metrics,
    }
    if sem.semantic_variant == ANCHOR_SEMANTIC_EMBEDDING_RENDERING:
        metrics["embedding_dim"] = int(sem.semantic_embedding_dim)
    if bool(getattr(sem, "semantic_child_refinement_enabled", False)):
        metrics["child_refinement"] = {
            "enabled": True,
            "hidden_dim": int(getattr(sem, "semantic_child_refinement_hidden_dim", 64)),
            "start_iteration": int(child_refine_start),
            "warmup": int(child_refine_warmup),
            "detach_anchor_context": bool(
                getattr(sem, "semantic_child_detach_anchor_context", False)
            ),
            "use_child_world_xyz": bool(
                getattr(sem, "semantic_child_use_child_world_xyz", False)
            ),
            "use_slot_index": bool(
                getattr(sem, "semantic_child_use_slot_index", False)
            ),
            "delta_reg_weight": float(
                getattr(sem, "semantic_child_delta_reg_weight", 0.0)
            ),
            "sibling_smoothness_weight": float(
                getattr(sem, "semantic_child_sibling_smoothness_weight", 1e-3)
            ),
            "sibling_confidence_power": float(
                getattr(sem, "semantic_child_sibling_confidence_power", 2.0)
            ),
            "sibling_min_weight": float(
                getattr(sem, "semantic_child_sibling_min_weight", 0.1)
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
        description="Train anchor semantic features with child semantic refinement for Scaffold-GS"
    )
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    sp = BaseSemanticParams(parser)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])

    if not args.model_path:
        args.model_path = os.path.join("./output", str(uuid.uuid4())[:10])

    apply_child_refine_defaults(args)
    sem_args = sp.extract(args)
    apply_child_refine_defaults(sem_args)

    save_args(args.model_path, args)
    _captured_log_stream = install_output_capture(args.model_path)
    logger = get_logger(args.model_path)
    logger.info("Args: %s", args)

    safe_state(args.quiet)
    metrics = training(lp.extract(args), op.extract(args), pp.extract(args), sem_args, args, logger)
    logger.info("Semantic training complete.")
    logger.info("Metrics: %s", json.dumps(metrics, indent=2))
