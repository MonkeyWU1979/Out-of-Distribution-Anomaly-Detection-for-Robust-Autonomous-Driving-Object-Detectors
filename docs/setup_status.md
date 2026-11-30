# Setup Status (this machine)

## Environment — READY
- Virtual environment: `.venv` (Python 3.10.9), created with `uv`
- PyTorch 2.1.0+cu121 | torchvision 0.16.0+cu121 | CUDA verified on RTX 4060 Laptop
- mmcv 2.1.0 (prebuilt GPU wheel) | mmdet 3.3.0 | mmengine 0.10.7
- numpy pinned to 1.26.4; setuptools < 81 (required by openmim)
- Activate: `.venv\Scripts\activate` (PowerShell), then run all scripts from the repo root

## Model weights — READY (`checkpoints/`, git-ignored)
| File | Size |
|------|------|
| faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth | 159.5 MB |
| deformable-detr-refine_r50_16xb2-50e_coco_20221022_225303-844e0f93.pth | 231.7 MB |

Both configs' `load_from` now point to these local files.

## Datasets
| Dataset | Status | Location |
|---------|--------|----------|
| COCO val2017 (5000 images) + annotations | READY | `data/coco/` |
| COCO-OOD split (235 ID / 4717 OOD images) | READY | `data/coco/ood_split/` |
| RoadAnomaly21 (110 images + masks) | READY | `data/roadanomaly/dataset_AnomalyTrack/` |
| nuScenes v1.0-mini | READY | `data/nuscenes/` |

### nuScenes conversion — DONE
- mini_train: 1938 images / 16344 boxes -> `data/nuscenes/annotations/train_coco.json`
- mini_val: 486 images / 5434 boxes -> `data/nuscenes/annotations/val_coco.json`
- Verified: repo config + nuScenes val images extract features successfully.
- To re-run conversion on another machine:
   ```
   python data/convert_nuscenes.py --dataroot data/nuscenes --version v1.0-mini --split mini_train --out data/nuscenes/annotations/train_coco.json
   python data/convert_nuscenes.py --dataroot data/nuscenes --version v1.0-mini --split mini_val --out data/nuscenes/annotations/val_coco.json
   ```

## First verified results (sanity baseline, COCO-pretrained Faster R-CNN)
Features: last FPN level, global average pooling (256-d). Mahalanobis mode: per_class,
fit on 180 COCO ID images, validated on 55 held-out ID images.

| Test set | AU-ROC | AU-PR | Agent FPR / FNR | Driver FPR / FNR |
|----------|--------|-------|-----------------|------------------|
| COCO-OOD (150 imgs) | 0.846 | 0.942 | see report.json | see report.json |
| RoadAnomaly21 (110 imgs) | 0.638 | 0.803 | 5.5% / 76.4% | 1.8% / 85.5% |

Reports: `work_dirs/results/frcnn_perclass_cocoood/` and `work_dirs/results/frcnn_perclass_roadanomaly/`.

**Interpretation**: the pipeline works end-to-end. The RoadAnomaly numbers are a
starting point, not the final result — the detector is COCO-pretrained (not yet
fine-tuned on driving data), and only the coarsest FPN level is used. Expected
improvements: fine-tune on nuScenes, try richer feature layers, per-class vs
diagonal covariance ablation, and the Deformable DETR comparison.

## Windows-specific fixes applied
- `mmdet::` package paths crash when passed directly to `Config.fromfile` on
  Windows (colon is an invalid filename char). Use the installed file path
  (`.venv/Lib/site-packages/mmdet/.mim/configs/...`) for ad-hoc runs; repo
  configs use `mmdet::` only inside `_base_`, which works.
- Repo configs use a single `_base_` plus shared overrides loaded from
  `configs/_base_/nuscenes_dataset.py` (mmengine forbids duplicate keys across bases).
- `tools/extract_features.py` calls `init_default_scope("mmdet")` so pipeline
  transforms resolve correctly.