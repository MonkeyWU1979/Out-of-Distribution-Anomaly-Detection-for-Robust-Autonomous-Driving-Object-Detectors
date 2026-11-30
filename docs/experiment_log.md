# Experiment Log

## EXP-001 — Faster R-CNN baseline: COCO-pretrained vs nuScenes-fine-tuned
Date: 2026-11-30 | Detector: Faster R-CNN R50-FPN | Feature: last FPN level, GAP (256-d)

### Detector fine-tuning
- Data: nuScenes v1.0-mini (1938 train / 486 val images), 12 epochs, batch 2, auto-scaled LR
- Best checkpoint: epoch 2 (val mAP 0.236, mAP@0.5 0.498); mild overfitting afterwards (mini dataset)

### OOD results on RoadAnomaly21 (110 novel-obstacle images)
| Setup | Normal fit data | Covariance | AU-ROC | AU-PR | Agent FPR / FNR | Driver FPR / FNR |
|-------|-----------------|------------|--------|-------|-----------------|------------------|
| COCO-pretrained (sanity) | 180 COCO ID imgs | per_class | 0.638 | 0.803 | 5.5% / 76.4% | 1.8% / 85.5% |
| **nuScenes-fine-tuned** | 1938 nuScenes train | **per_class** | **0.976** | **0.943** | **5.1% / 11.8%** | **1.0% / 15.5%** |
| nuScenes-fine-tuned | 1938 nuScenes train | global | 0.969 | 0.934 | 5.1% / 12.7% | 1.0% / 16.4% |

Thresholds calibrated on 486 nuScenes val images (agent target FPR 5%, driver 1%).

### Findings
1. **Domain-aligned training is decisive**: fine-tuning on driving data + fitting the normal
   distribution on driving scenes raised AU-ROC from 0.638 to 0.976 and cut the agent-pathway
   missed-hazard rate (FNR) from 76.4% to 11.8%.
2. **First ablation evidence (E1 vs E2)**: per-class covariance beats global covariance
   (AU-ROC 0.976 vs 0.969; driver FNR 15.5% vs 16.4%), supporting the proposed refinement.
3. Dual-pathway design behaves as intended: the agent pathway catches ~88% of novel obstacles
   at ~5% false alarms; the driver pathway keeps false alarms at ~1% while still catching ~85%.

### Artifacts
- Checkpoint: `work_dirs/frcnn_r50_nuscenes/best_coco_bbox_mAP_epoch_2.pth`
- Reports: `work_dirs/results/frcnn_nusc_perclass/`, `work_dirs/results/frcnn_nusc_global/`
- Features: `work_dirs/features/frcnn_nusc_*.npz`

### Next
- E3/E4: repeat with Deformable DETR (hybrid backbone) — core RQ1 comparison
- Weather / occlusion subsets from nuScenes for per-corner-case breakdown
- E5: data augmentation ablation (RQ2)