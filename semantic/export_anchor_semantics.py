import json
import os
from argparse import ArgumentParser

from .semantic_edit_utils import (
    cluster_anchor_components,
    default_cluster_voxel_size,
    export_anchor_semantics,
    load_gaussians_for_edit,
    load_semantic_head,
    predict_anchor_semantics,
    save_colored_anchor_ply,
)


def main():
    parser = ArgumentParser(description="Export anchor-level semantic labels for Scaffold-GS editing")
    parser.add_argument("-m", "--model_path", required=True, type=str)
    parser.add_argument("--use_best_model", action="store_true")
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--cluster_voxel_size", type=float, default=0.0)
    parser.add_argument("--cluster_voxel_scale", type=float, default=4.0)
    args = parser.parse_args()

    load_result = load_gaussians_for_edit(
        args.model_path,
        use_best_model=args.use_best_model,
        iteration=args.iteration,
    )
    gaussians = load_result["gaussians"]
    saved_args = load_result["saved_args"]
    semantic_head, semantic_payload = load_semantic_head(
        load_result["semantic_head_path"], feat_dim=gaussians.feat_dim
    )

    semantic_result = predict_anchor_semantics(
        gaussians,
        semantic_head,
        use_anchor_xyz=bool(semantic_payload.get("use_anchor_xyz", True)),
    )
    anchor_xyz = gaussians.get_anchor.detach().cpu().numpy()
    labels = semantic_result["labels"].detach().cpu().numpy()
    confidences = semantic_result["confidences"].detach().cpu().numpy()
    margins = semantic_result["margins"].detach().cpu().numpy()

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = os.path.join(args.model_path, "edit_exports")

    voxel_size = args.cluster_voxel_size
    if voxel_size <= 0:
        voxel_size = default_cluster_voxel_size(
            gaussians, saved_args, voxel_scale=args.cluster_voxel_scale
        )

    component_ids, component_summary = cluster_anchor_components(
        anchor_xyz,
        labels,
        semantic_payload["class_names"],
        voxel_size=voxel_size,
    )
    export_anchor_semantics(
        output_dir,
        anchor_xyz,
        labels,
        confidences,
        margins,
        semantic_payload["class_names"],
        component_ids=component_ids,
        component_summary=component_summary,
    )
    save_colored_anchor_ply(
        os.path.join(output_dir, "anchor_semantics_colored.ply"),
        anchor_xyz,
        labels,
        semantic_payload["class_names"],
    )

    summary_path = os.path.join(output_dir, "anchor_semantics_summary.json")
    print(f"Exported anchor semantics to {output_dir}")
    print(f"Summary: {summary_path}")
    print(json.dumps({"voxel_size": voxel_size, "classes": semantic_payload["class_names"]}, indent=2))


if __name__ == "__main__":
    main()
