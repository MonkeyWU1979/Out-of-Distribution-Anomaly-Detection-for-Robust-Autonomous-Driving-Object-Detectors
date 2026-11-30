"""Control group: Faster R-CNN + ResNet-50-FPN (pure CNN) on nuScenes.

Inherits the official MMDetection 1x COCO recipe, then applies the shared
nuScenes dataset/schedule overrides so settings match Deformable DETR.

NOTE: run all scripts from the repository root (the shared-config path
below is resolved relative to the working directory).

Run:
    python tools/train_detector.py --config configs/faster_rcnn/faster_rcnn_r50_fpn_1x_nuscenes.py
"""

_base_ = ["mmdet::faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py"]

# Shared nuScenes overrides (single source of truth for BOTH model groups).
# Applied as top-level keys to avoid mmengine's duplicate-key-across-bases rule.
from mmengine.config import Config as _Config
_shared = _Config.fromfile("configs/_base_/nuscenes_dataset.py")
globals().update(dict(_shared))
del _Config, _shared  # keep helper objects out of the dumped config

model = dict(
    data_preprocessor=dict(pad_size_divisor=32),
    roi_head=dict(bbox_head=dict(num_classes=10)),
)

# Scale LR automatically for our batch size (official recipe uses 16).
auto_scale_lr = dict(enable=True, base_batch_size=16)

# COCO pre-trained weights (official MMDetection model zoo) for fine-tuning.
# Local copy in checkpoints/ (git-ignored); each member downloads it once.
load_from = "checkpoints/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth"

work_dir = "./work_dirs/frcnn_r50_nuscenes"