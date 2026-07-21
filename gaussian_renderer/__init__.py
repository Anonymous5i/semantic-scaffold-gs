#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import torch
from einops import repeat

import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel

def generate_neural_gaussians(
    viewpoint_camera,
    pc : GaussianModel,
    visible_mask=None,
    is_training=False,
    anchor_opacity_scale=None,
    child_edit_gate=None,
    child_edit_gate_mode="soft",
    child_edit_gate_threshold=0.5,
):
    ## view frustum filtering for acceleration    
    if visible_mask is None:
        visible_mask = torch.ones(pc.get_anchor.shape[0], dtype=torch.bool, device = pc.get_anchor.device)
    
    feat = pc._anchor_feat[visible_mask]
    anchor = pc.get_anchor[visible_mask]
    grid_offsets = pc._offset[visible_mask]
    grid_scaling = pc.get_scaling[visible_mask]

    ## get view properties for anchor
    ob_view = anchor - viewpoint_camera.camera_center
    # dist
    ob_dist = ob_view.norm(dim=1, keepdim=True)
    # view
    ob_view = ob_view / ob_dist

    ## view-adaptive feature
    if pc.use_feat_bank:
        cat_view = torch.cat([ob_view, ob_dist], dim=1)
        
        bank_weight = pc.get_featurebank_mlp(cat_view).unsqueeze(dim=1) # [n, 1, 3]

        ## multi-resolution feat
        feat = feat.unsqueeze(dim=-1)
        feat = feat[:,::4, :1].repeat([1,4,1])*bank_weight[:,:,:1] + \
            feat[:,::2, :1].repeat([1,2,1])*bank_weight[:,:,1:2] + \
            feat[:,::1, :1]*bank_weight[:,:,2:]
        feat = feat.squeeze(dim=-1) # [n, c]


    cat_local_view = torch.cat([feat, ob_view, ob_dist], dim=1) # [N, c+3+1]
    cat_local_view_wodist = torch.cat([feat, ob_view], dim=1) # [N, c+3]
    if pc.appearance_dim > 0:
        camera_indicies = torch.ones_like(cat_local_view[:,0], dtype=torch.long, device=ob_dist.device) * viewpoint_camera.uid
        # camera_indicies = torch.ones_like(cat_local_view[:,0], dtype=torch.long, device=ob_dist.device) * 10
        appearance = pc.get_appearance(camera_indicies)

    # get offset's opacity
    if pc.add_opacity_dist:
        neural_opacity = pc.get_opacity_mlp(cat_local_view) # [N, k]
    else:
        neural_opacity = pc.get_opacity_mlp(cat_local_view_wodist)

    if anchor_opacity_scale is not None:
        if anchor_opacity_scale.ndim != 1 or anchor_opacity_scale.shape[0] != pc.get_anchor.shape[0]:
            raise ValueError("anchor_opacity_scale must be [num_anchors]")
        local_scale = anchor_opacity_scale[visible_mask].view(-1, 1).to(
            device=neural_opacity.device, dtype=neural_opacity.dtype
        )
        neural_opacity = neural_opacity * local_scale

    if child_edit_gate is not None:
        if child_edit_gate.ndim != 2 or child_edit_gate.shape != (pc.get_anchor.shape[0], pc.n_offsets):
            raise ValueError("child_edit_gate must be [num_anchors, n_offsets]")
        child_edit_gate = child_edit_gate.to(device=visible_mask.device)
        local_gate = child_edit_gate[visible_mask].to(
            device=neural_opacity.device, dtype=neural_opacity.dtype
        ).clamp_(0.0, 1.0)
        if child_edit_gate_mode == "hard":
            local_gate = (local_gate >= float(child_edit_gate_threshold)).to(
                dtype=neural_opacity.dtype
            )
        elif child_edit_gate_mode != "soft":
            raise ValueError(
                f"Unsupported child_edit_gate_mode {child_edit_gate_mode!r}. "
                "Expected 'soft' or 'hard'."
            )
        neural_opacity = neural_opacity * (1.0 - local_gate)

    # opacity mask generation
    neural_opacity = neural_opacity.reshape([-1, 1])
    mask = (neural_opacity>0.0)
    mask = mask.view(-1)

    # select opacity 
    opacity = neural_opacity[mask]

    # get offset's color
    if pc.appearance_dim > 0:
        if pc.add_color_dist:
            color = pc.get_color_mlp(torch.cat([cat_local_view, appearance], dim=1))
        else:
            color = pc.get_color_mlp(torch.cat([cat_local_view_wodist, appearance], dim=1))
    else:
        if pc.add_color_dist:
            color = pc.get_color_mlp(cat_local_view)
        else:
            color = pc.get_color_mlp(cat_local_view_wodist)
    color = color.reshape([anchor.shape[0]*pc.n_offsets, 3])# [mask]

    # get offset's cov
    if pc.add_cov_dist:
        scale_rot = pc.get_cov_mlp(cat_local_view)
    else:
        scale_rot = pc.get_cov_mlp(cat_local_view_wodist)
    scale_rot = scale_rot.reshape([anchor.shape[0]*pc.n_offsets, 7]) # [mask]
    
    # offsets
    offsets = grid_offsets.view([-1, 3]) # [mask]
    
    # combine for parallel masking
    concatenated = torch.cat([grid_scaling, anchor], dim=-1)
    concatenated_repeated = repeat(concatenated, 'n (c) -> (n k) (c)', k=pc.n_offsets)
    concatenated_all = torch.cat([concatenated_repeated, color, scale_rot, offsets], dim=-1)
    masked = concatenated_all[mask]
    scaling_repeat, repeat_anchor, color, scale_rot, offsets = masked.split([6, 3, 3, 7, 3], dim=-1)
    
    # post-process cov
    scaling = scaling_repeat[:,3:] * torch.sigmoid(scale_rot[:,:3]) # * (1+torch.sigmoid(repeat_dist))
    rot = pc.rotation_activation(scale_rot[:,3:7])
    
    # post-process offsets to get centers for gaussians
    offsets = offsets * scaling_repeat[:,:3]
    xyz = repeat_anchor + offsets

    if is_training:
        return xyz, color, opacity, scaling, rot, neural_opacity, mask
    else:
        return xyz, color, opacity, scaling, rot


def _build_raster_settings(viewpoint_camera, pipe, bg_color, scaling_modifier=1.0):
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    return GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=1,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
    )


def rasterize_gaussians(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    xyz: torch.Tensor,
    colors: torch.Tensor,
    opacity: torch.Tensor,
    scaling: torch.Tensor,
    rot: torch.Tensor,
    scaling_modifier=1.0,
    retain_grad=False,
):
    screenspace_points = torch.zeros_like(
        xyz, dtype=pc.get_anchor.dtype, requires_grad=True, device="cuda"
    ) + 0
    if retain_grad:
        try:
            screenspace_points.retain_grad()
        except Exception:
            pass

    rasterizer = GaussianRasterizer(
        raster_settings=_build_raster_settings(
            viewpoint_camera, pipe, bg_color, scaling_modifier=scaling_modifier
        )
    )

    rendered_image, radii = rasterizer(
        means3D=xyz,
        means2D=screenspace_points,
        shs=None,
        colors_precomp=colors,
        opacities=opacity,
        scales=scaling,
        rotations=rot,
        cov3D_precomp=None,
    )
    return rendered_image, radii, screenspace_points


def rasterize_gaussians_with_depth(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    xyz: torch.Tensor,
    colors: torch.Tensor,
    opacity: torch.Tensor,
    scaling: torch.Tensor,
    rot: torch.Tensor,
    scaling_modifier=1.0,
    retain_grad=False,
):
    screenspace_points = torch.zeros_like(
        xyz, dtype=pc.get_anchor.dtype, requires_grad=True, device="cuda"
    ) + 0
    if retain_grad:
        try:
            screenspace_points.retain_grad()
        except Exception:
            pass

    rasterizer = GaussianRasterizer(
        raster_settings=_build_raster_settings(
            viewpoint_camera, pipe, bg_color, scaling_modifier=scaling_modifier
        )
    )

    rendered_image, radii, depth = rasterizer.forward_with_depth(
        means3D=xyz,
        means2D=screenspace_points,
        shs=None,
        colors_precomp=colors,
        opacities=opacity,
        scales=scaling,
        rotations=rot,
        cov3D_precomp=None,
    )
    return rendered_image, radii, screenspace_points, depth


def rasterize_exact_child_contributions(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    target_mask: torch.Tensor,
    visible_mask=None,
    child_edit_gate=None,
    child_edit_gate_mode="soft",
    child_edit_gate_threshold=0.5,
):
    if target_mask.ndim != 2:
        raise ValueError("target_mask must be [H, W]")

    if visible_mask is None:
        visible_mask = torch.ones(
            pc.get_anchor.shape[0], dtype=torch.bool, device=pc.get_anchor.device
        )

    (
        xyz,
        color,
        opacity,
        scaling,
        rot,
        _neural_opacity,
        selection_mask,
    ) = generate_neural_gaussians(
        viewpoint_camera,
        pc,
        visible_mask=visible_mask,
        is_training=True,
        child_edit_gate=child_edit_gate,
        child_edit_gate_mode=child_edit_gate_mode,
        child_edit_gate_threshold=child_edit_gate_threshold,
    )

    num_children = int(pc.get_anchor.shape[0]) * int(pc.n_offsets)
    zero_obj = torch.zeros((num_children,), dtype=torch.float32, device=pc.get_anchor.device)
    zero_bg = torch.zeros((num_children,), dtype=torch.float32, device=pc.get_anchor.device)
    if xyz.numel() == 0:
        return {
            "obj_contrib": zero_obj,
            "bg_contrib": zero_bg,
            "selection_mask": selection_mask,
        }

    visible_anchor_ids = torch.nonzero(visible_mask, as_tuple=False).squeeze(1)
    parent_anchor_ids = visible_anchor_ids.repeat_interleave(pc.n_offsets)[selection_mask]
    offset_slots = torch.arange(
        pc.n_offsets,
        device=visible_anchor_ids.device,
        dtype=torch.long,
    ).repeat(visible_anchor_ids.shape[0])[selection_mask]
    child_ids = (parent_anchor_ids * pc.n_offsets + offset_slots).to(dtype=torch.int32)

    screenspace_points = torch.zeros_like(
        xyz, dtype=pc.get_anchor.dtype, requires_grad=False, device=xyz.device
    )
    rasterizer = GaussianRasterizer(
        raster_settings=_build_raster_settings(
            viewpoint_camera, pipe, torch.zeros(3, dtype=torch.float32, device=xyz.device)
        )
    )
    obj_contrib, bg_contrib, _radii = rasterizer.forward_exact_attribution(
        means3D=xyz,
        means2D=screenspace_points,
        opacities=opacity,
        child_ids=child_ids,
        num_children=num_children,
        target_mask=target_mask.to(device=xyz.device, dtype=torch.bool, non_blocking=True).contiguous(),
        shs=None,
        colors_precomp=color,
        scales=scaling,
        rotations=rot,
        cov3D_precomp=None,
    )
    return {
        "obj_contrib": obj_contrib,
        "bg_contrib": bg_contrib,
        "selection_mask": selection_mask,
    }


def _render_anchor_attribute_map(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    anchor_attributes: torch.Tensor,
    local_child_attributes: torch.Tensor = None,
    visible_mask=None,
    child_edit_gate=None,
    child_edit_gate_mode="soft",
    child_edit_gate_threshold=0.5,
    detach_gaussian_grad=False,
):
    if anchor_attributes.ndim != 2:
        raise ValueError("anchor_attributes must be [num_anchors, num_channels]")

    if visible_mask is None:
        visible_mask = torch.ones(
            pc.get_anchor.shape[0], dtype=torch.bool, device=pc.get_anchor.device
        )

    num_visible_anchors = int(torch.count_nonzero(visible_mask).item())
    bg_color = torch.zeros(3, dtype=torch.float32, device=pc.get_anchor.device)
    (
        xyz,
        _color,
        opacity,
        scaling,
        rot,
        _neural_opacity,
        selection_mask,
    ) = generate_neural_gaussians(
        viewpoint_camera,
        pc,
        visible_mask=visible_mask,
        is_training=True,
        child_edit_gate=child_edit_gate,
        child_edit_gate_mode=child_edit_gate_mode,
        child_edit_gate_threshold=child_edit_gate_threshold,
    )
    if detach_gaussian_grad:
        xyz = xyz.detach()
        opacity = opacity.detach()
        scaling = scaling.detach()
        rot = rot.detach()

    num_channels = anchor_attributes.shape[1]
    height = int(viewpoint_camera.image_height)
    width = int(viewpoint_camera.image_width)
    if xyz.numel() == 0:
        empty_render = torch.zeros(
            (num_channels, height, width),
            dtype=anchor_attributes.dtype,
            device=anchor_attributes.device,
        )
        empty_alpha = torch.zeros(
            (1, height, width),
            dtype=anchor_attributes.dtype,
            device=anchor_attributes.device,
        )
        return {
            "render": empty_render,
            "alpha": empty_alpha,
            "selection_mask": selection_mask,
        }

    if local_child_attributes is not None:
        if local_child_attributes.ndim != 3:
            raise ValueError(
                "local_child_attributes must be [num_visible_anchors, n_offsets, num_channels]"
            )
        expected_shape = (num_visible_anchors, pc.n_offsets, num_channels)
        if tuple(local_child_attributes.shape) != expected_shape:
            raise ValueError(
                "local_child_attributes has shape "
                f"{tuple(local_child_attributes.shape)!r}, expected {expected_shape!r}"
            )
        repeated_attributes = local_child_attributes.reshape(-1, num_channels)
    else:
        visible_attributes = anchor_attributes[visible_mask]
        repeated_attributes = repeat(visible_attributes, "n c -> (n k) c", k=pc.n_offsets)
    selected_attributes = repeated_attributes[selection_mask]

    rendered_chunks = []
    for start in range(0, num_channels, 3):
        chunk = selected_attributes[:, start : start + 3]
        actual_channels = chunk.shape[1]
        if actual_channels < 3:
            padding = torch.zeros(
                chunk.shape[0], 3 - actual_channels, device=chunk.device, dtype=chunk.dtype
            )
            chunk = torch.cat([chunk, padding], dim=1)

        chunk_image, _, _ = rasterize_gaussians(
            viewpoint_camera,
            pc,
            pipe,
            bg_color,
            xyz,
            chunk,
            opacity,
            scaling,
            rot,
        )
        rendered_chunks.append(chunk_image[:actual_channels])

    alpha_image, _, _ = rasterize_gaussians(
        viewpoint_camera,
        pc,
        pipe,
        bg_color,
        xyz,
        torch.ones((xyz.shape[0], 3), dtype=opacity.dtype, device=opacity.device),
        opacity,
        scaling,
        rot,
    )
    alpha = alpha_image[:1]
    return {
        "render": torch.cat(rendered_chunks, dim=0),
        "alpha": alpha,
        "selection_mask": selection_mask,
    }


def render_anchor_probabilities(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    anchor_probabilities: torch.Tensor,
    local_child_probabilities: torch.Tensor = None,
    visible_mask=None,
    child_edit_gate=None,
    child_edit_gate_mode="soft",
    child_edit_gate_threshold=0.5,
    detach_gaussian_grad=False,
):
    """
    Render a 2D semantic probability map from per-anchor class probabilities.

    The render-aware anchor semantic baseline works as follows:
    1. visible anchors are filtered for the current view,
    2. active neural Gaussians are generated from those anchors,
    3. each active Gaussian inherits the probability vector of its parent anchor,
    4. the inherited probabilities are alpha-composited through rasterization.
    """
    if anchor_probabilities.ndim != 2:
        raise ValueError("anchor_probabilities must be [num_anchors, num_classes]")
    render_pkg = _render_anchor_attribute_map(
        viewpoint_camera,
        pc,
        pipe,
        anchor_probabilities,
        local_child_attributes=local_child_probabilities,
        visible_mask=visible_mask,
        child_edit_gate=child_edit_gate,
        child_edit_gate_mode=child_edit_gate_mode,
        child_edit_gate_threshold=child_edit_gate_threshold,
        detach_gaussian_grad=detach_gaussian_grad,
    )
    rendered = render_pkg["render"]
    alpha = render_pkg["alpha"]
    probabilities = rendered / alpha.clamp_min(1e-6)
    return {
        "render": rendered,
        "probabilities": probabilities,
        "alpha": alpha,
        "selection_mask": render_pkg["selection_mask"],
    }


def render_anchor_embeddings(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    anchor_embeddings: torch.Tensor,
    local_child_embeddings: torch.Tensor = None,
    visible_mask=None,
    child_edit_gate=None,
    child_edit_gate_mode="soft",
    child_edit_gate_threshold=0.5,
    detach_gaussian_grad=False,
):
    """
    Render a 2D semantic embedding map from per-anchor embeddings.

    Each active child Gaussian inherits its parent anchor embedding, and the rendered
    embedding map is alpha-normalized so a shared classifier can be applied per pixel.
    """
    if anchor_embeddings.ndim != 2:
        raise ValueError("anchor_embeddings must be [num_anchors, embedding_dim]")

    render_pkg = _render_anchor_attribute_map(
        viewpoint_camera,
        pc,
        pipe,
        anchor_embeddings,
        local_child_attributes=local_child_embeddings,
        visible_mask=visible_mask,
        child_edit_gate=child_edit_gate,
        child_edit_gate_mode=child_edit_gate_mode,
        child_edit_gate_threshold=child_edit_gate_threshold,
        detach_gaussian_grad=detach_gaussian_grad,
    )
    embedding_map = render_pkg["render"] / render_pkg["alpha"].clamp_min(1e-6)
    return {
        "render": render_pkg["render"],
        "embedding_render": render_pkg["render"],
        "embedding_map": embedding_map,
        "alpha": render_pkg["alpha"],
        "selection_mask": render_pkg["selection_mask"],
    }


def render_depth_and_coverage(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    visible_mask=None,
    scaling_modifier=1.0,
    anchor_opacity_scale=None,
    child_edit_gate=None,
    child_edit_gate_mode="soft",
    child_edit_gate_threshold=0.5,
):
    bg_color = torch.zeros(3, dtype=torch.float32, device=pc.get_anchor.device)
    xyz, _color, opacity, scaling, rot = generate_neural_gaussians(
        viewpoint_camera,
        pc,
        visible_mask=visible_mask,
        is_training=False,
        anchor_opacity_scale=anchor_opacity_scale,
        child_edit_gate=child_edit_gate,
        child_edit_gate_mode=child_edit_gate_mode,
        child_edit_gate_threshold=child_edit_gate_threshold,
    )
    coverage_color = torch.ones((xyz.shape[0], 3), dtype=torch.float32, device=xyz.device)
    rendered_image, radii, screenspace_points, depth = rasterize_gaussians_with_depth(
        viewpoint_camera,
        pc,
        pipe,
        bg_color,
        xyz,
        coverage_color,
        opacity,
        scaling,
        rot,
        scaling_modifier=scaling_modifier,
        retain_grad=False,
    )
    coverage = rendered_image[0]
    return {
        "coverage": coverage,
        "depth": depth,
        "radii": radii,
        "viewspace_points": screenspace_points,
    }

def render(
    viewpoint_camera,
    pc : GaussianModel,
    pipe,
    bg_color : torch.Tensor,
    scaling_modifier = 1.0,
    visible_mask=None,
    retain_grad=False,
    anchor_opacity_scale=None,
    child_edit_gate=None,
    child_edit_gate_mode="soft",
    child_edit_gate_threshold=0.5,
):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    is_training = pc.get_color_mlp.training
        
    if is_training:
        xyz, color, opacity, scaling, rot, neural_opacity, mask = generate_neural_gaussians(
            viewpoint_camera,
            pc,
            visible_mask,
            is_training=is_training,
            anchor_opacity_scale=anchor_opacity_scale,
            child_edit_gate=child_edit_gate,
            child_edit_gate_mode=child_edit_gate_mode,
            child_edit_gate_threshold=child_edit_gate_threshold,
        )
    else:
        xyz, color, opacity, scaling, rot = generate_neural_gaussians(
            viewpoint_camera,
            pc,
            visible_mask,
            is_training=is_training,
            anchor_opacity_scale=anchor_opacity_scale,
            child_edit_gate=child_edit_gate,
            child_edit_gate_mode=child_edit_gate_mode,
            child_edit_gate_threshold=child_edit_gate_threshold,
        )
    

    rendered_image, radii, screenspace_points = rasterize_gaussians(
        viewpoint_camera,
        pc,
        pipe,
        bg_color,
        xyz,
        color,
        opacity,
        scaling,
        rot,
        scaling_modifier=scaling_modifier,
        retain_grad=retain_grad,
    )
    
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    if is_training:
        return {"render": rendered_image,
                "viewspace_points": screenspace_points,
                "visibility_filter" : radii > 0,
                "radii": radii,
                "selection_mask": mask,
                "neural_opacity": neural_opacity,
                "scaling": scaling,
                }
    else:
        return {"render": rendered_image,
                "viewspace_points": screenspace_points,
                "visibility_filter" : radii > 0,
                "radii": radii,
                }


def prefilter_voxel(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_anchor, dtype=pc.get_anchor.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    rasterizer = GaussianRasterizer(
        raster_settings=_build_raster_settings(
            viewpoint_camera, pipe, bg_color, scaling_modifier=scaling_modifier
        )
    )

    means3D = pc.get_anchor


    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    radii_pure = rasterizer.visible_filter(means3D = means3D,
        scales = scales[:,:3],
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    return radii_pure > 0
