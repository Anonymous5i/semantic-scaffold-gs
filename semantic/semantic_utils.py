import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_flat_root_names(hierarchy_path):
    with open(hierarchy_path, "r", encoding="utf-8") as f:
        hierarchy = json.load(f)

    root_of = hierarchy.get("relations", {}).get("root_of", {})
    names = []
    seen = set()
    for node in hierarchy.get("nodes", []):
        root_name = root_of.get(node, node)
        if root_name not in seen:
            names.append(root_name)
            seen.add(root_name)
    if not names:
        raise ValueError(f"No root names found in hierarchy: {hierarchy_path}")
    return names


class MaskLabelProvider:
    def __init__(
        self,
        mask_root,
        class_names,
        synthetic_background_name="background",
        overlap_mode="ignore",
    ):
        self.mask_root = Path(mask_root)
        self.synthetic_background_name = synthetic_background_name or ""
        self.foreground_class_names = list(class_names)
        self.class_names = list(class_names)
        if self.synthetic_background_name:
            self.class_names.append(self.synthetic_background_name)
        self.class_to_index = {name: idx for idx, name in enumerate(self.class_names)}
        self.overlap_mode = str(overlap_mode or "ignore").strip().lower()
        if self.overlap_mode not in {"ignore", "last_wins"}:
            raise ValueError(
                f"Unsupported overlap_mode {self.overlap_mode!r}. Expected 'ignore' or 'last_wins'."
            )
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

    def _load_mask(self, path, width, height):
        mask = Image.open(path).convert("L")
        if mask.size != (width, height):
            mask = mask.resize((width, height), Image.NEAREST)
        arr = np.array(mask, dtype=np.uint8)
        return arr > 127

    def get_label(self, image_name, width, height, device="cuda"):
        cache_key = (image_name, width, height)
        if cache_key not in self._cache:
            frame_dir = self._frame_dir(image_name)
            if not frame_dir.is_dir():
                raise FileNotFoundError(f"Mask frame directory not found for {image_name}: {frame_dir}")

            label = np.full((height, width), -1, dtype=np.int64)
            occupied = np.zeros((height, width), dtype=bool)
            overlap = np.zeros((height, width), dtype=bool)

            for class_idx, class_name in enumerate(self.foreground_class_names):
                mask_path = frame_dir / f"{class_name}.png"
                if not mask_path.exists():
                    continue
                mask = self._load_mask(mask_path, width, height)
                if self.overlap_mode == "ignore":
                    overlap |= occupied & mask
                label[mask] = class_idx
                occupied |= mask

            if self.overlap_mode == "ignore":
                label[overlap] = -1

            if self.synthetic_background_name:
                background_idx = self.class_to_index[self.synthetic_background_name]
                label[~occupied] = background_idx

            self._cache[cache_key] = torch.from_numpy(label)

        return self._cache[cache_key].to(device=device, non_blocking=True)


def update_confusion(confusion, pred, target, num_classes, ignore_index=-1):
    valid = (
        (target != ignore_index)
        & (pred != ignore_index)
        & (target >= 0)
        & (target < num_classes)
        & (pred >= 0)
        & (pred < num_classes)
    )
    if not torch.any(valid):
        return confusion
    pred = pred[valid].view(-1)
    target = target[valid].view(-1)
    combined = target * num_classes + pred
    counts = torch.bincount(combined, minlength=num_classes * num_classes)
    confusion += counts.reshape(num_classes, num_classes)
    return confusion


def compute_iou_metrics(confusion, class_names, exclude_class_names=None):
    exclude_class_names = set(exclude_class_names or [])
    tp = torch.diag(confusion)
    fp = confusion.sum(dim=0) - tp
    fn = confusion.sum(dim=1) - tp
    denom = tp + fp + fn
    iou = torch.where(denom > 0, tp.float() / denom.float(), torch.zeros_like(tp, dtype=torch.float32))
    include_mask = torch.tensor(
        [name not in exclude_class_names for name in class_names],
        dtype=torch.bool,
        device=iou.device,
    )
    if torch.any(include_mask):
        overall_miou = float(iou[include_mask].mean().item())
    else:
        overall_miou = float(iou.mean().item())
    result = {
        "overall_miou": overall_miou,
        "class_iou": {name: float(score.item()) for name, score in zip(class_names, iou)},
        "confusion": confusion.tolist(),
        "eval_class_names": [
            name for name in class_names if name not in exclude_class_names
        ],
    }
    return result
