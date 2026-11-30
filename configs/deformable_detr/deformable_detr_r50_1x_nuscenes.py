"""Experimental group: Deformable DETR (ResNet-50 + Transformer) on nuScenes.

Inherits the official MMDetection Deformable DETR (refine) recipe, then
applies the shared nuScenes dataset/schedule overrides, so data, image
scale, augmentation and evaluation are identical to the Faster R-CNN
control group. The only variable is the architecture.

NOTE: run all scripts from the repository root.

Run:
    python tools/train_detector.py --config configs/deformable_detr/deformable_detr_r50_1x_nuscenes.py
"""

_base_ = ["mmdet::deformable_detr/deformable-detr-refine_r50_16xb2-50e_coco.py"]

# Shared nuScenes overrides (single source of truth for BOTH model groups).
from mmengine.config import Config as _Config
_shared = _Config.fromfile("configs/_base_/nuscenes_dataset.py")
globals().update(dict(_shared))
del _Config, _shared  # keep helper objects out of the dumped config

model = dict(
    data_preprocessor=dict(pad_size_divisor=32),
    bbox_head=dict(num_classes=10),
    # Keep the shared single-scale pipeline; DETR-specific multi-scale
    # augmentation is intentionally disabled for a controlled comparison.
)

# Official recipe: AdamW, lr=2e-4 at total batch size 32.
auto_scale_lr = dict(enable=True, base_batch_size=32)

# COCO pre-trained Deformable DETR (refine) checkpoint from the MMDetection
# model zoo, stored locally in checkpoints/ (git-ignored).
load_from = ("checkpoints/deformable-detr-refine_r50_16xb2-50e_coco_"
             "20221022_225303-844e0f93.pth")

work_dir = "./work_dirs/deformable_detr_r50_nuscenes"