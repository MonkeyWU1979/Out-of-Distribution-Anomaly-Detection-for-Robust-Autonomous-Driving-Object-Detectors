"""E5 (RQ2): Faster R-CNN + photometric augmentation ablation on nuScenes.

Identical to the EXP-001 baseline (faster_rcnn_r50_fpn_1x_nuscenes.py) except
the training pipeline adds PhotoMetricDistortion (brightness / contrast /
saturation / hue jitter). Single-variable ablation: does appearance
augmentation during fine-tuning improve OOD robustness?

NOTE: run all scripts from the repository root (the shared-config path
below is resolved relative to the working directory).

Run:
    python tools/train_detector.py --config configs/faster_rcnn/faster_rcnn_r50_fpn_1x_nuscenes_aug.py
"""

_base_ = ["mmdet::faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py"]

# Shared nuScenes overrides (single source of truth for BOTH model groups).
from mmengine.config import Config as _Config
_shared = _Config.fromfile("configs/_base_/nuscenes_dataset.py")
globals().update(dict(_shared))
del _Config, _shared  # keep helper objects out of the dumped config

model = dict(
    data_preprocessor=dict(pad_size_divisor=32),
    roi_head=dict(bbox_head=dict(num_classes=10)),
)

# --- E5 single variable: photometric distortion added to the shared pipeline.
train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(type="Resize", scale=(1333, 800), keep_ratio=True),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PhotoMetricDistortion",
         brightness_delta=32, contrast_range=(0.5, 1.5),
         saturation_range=(0.5, 1.5), hue_delta=18),
    dict(type="PackDetInputs"),
]
# Mutate the shared dataloader IN PLACE: a partial dict assignment here would
# merge back into the COCO base dataloader (losing the nuScenes data_root /
# ann_file) and silently train on COCO instead.
train_dataloader["dataset"]["pipeline"] = train_pipeline

# Same LR policy / weights / schedule as the baseline (fair ablation).
auto_scale_lr = dict(enable=True, base_batch_size=16)
load_from = "checkpoints/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth"

work_dir = "./work_dirs/frcnn_r50_nuscenes_aug"