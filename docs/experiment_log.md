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

---

## EXP-002 — Deformable DETR (hybrid backbone) + RQ1 head-to-head
Date: 2026-12-01 | Detector: Deformable DETR (R50 + transformer encoder/decoder) | Feature: last neck level, GAP (256-d), same rule as EXP-001

### Detector fine-tuning
- Data / schedule identical to EXP-001: nuScenes v1.0-mini, 12 epochs, batch 2; AdamW LR 1e-4 (auto LR scaling disabled — designed for SGD)
- Best checkpoint: epoch 4 (val mAP **0.253**, mAP@0.5 0.504); overfits afterwards like FRCNN (mini dataset)
- Training cost: ~80 min on RTX 4060 Laptop 8GB, peak VRAM ~7.6/8.0 GB, no OOM

### OOD results on RoadAnomaly21 (same 486 ID / 110 OOD protocol)
| Setup | Covariance | AU-ROC | AU-PR | Agent FPR / FNR | Driver FPR / FNR |
|-------|------------|--------|-------|-----------------|------------------|
| Deformable DETR | per_class | 0.971 | 0.904 | 5.1% / 13.6% | 1.0% / **34.5%** |
| Deformable DETR | global | 0.973 | 0.909 | 5.1% / 11.8% | 1.0% / **30.0%** |

### RQ1 head-to-head (best mode per detector)
| Metric | Faster R-CNN (per_class) | Deformable DETR (global) |
|--------|--------------------------|--------------------------|
| ID detection mAP / mAP@0.5 | 0.236 / 0.498 | **0.253 / 0.504** |
| OOD AU-ROC | **0.976** | 0.973 |
| OOD AU-PR | **0.943** | 0.909 |
| Agent FNR @5% FPR | **11.8%** | 11.8% (per_class 13.6%) |
| Driver FNR @1% FPR | **15.5%** | 30.0% |

### Findings
1. **RQ1 (provisional answer): the hybrid backbone improves in-distribution detection
   (+0.017 mAP) but does NOT improve OOD robustness.** FRCNN per_class wins on AU-ROC,
   AU-PR and especially the strict driver operating point (FNR 15.5% vs 30.0% at 1% FPR).
2. **Tail separation matters more than AU-ROC for safety.** The AU-ROC gap is small
   (0.003), yet at the driver's 1% FPR threshold DETR misses twice as many novel
   obstacles — the ID/OOD score distributions overlap more in the tail.
3. **Covariance-mode preference flips across architectures**: per_class > global for
   FRCNN (0.976 vs 0.969), but global > per_class for DETR (0.973 vs 0.971). The
   per-class refinement is not universally beneficial; it interacts with how the
   backbone organises its feature space.
4. Caveats: nuScenes **mini** (single split), one seed, one OOD benchmark. Differences
   of ~0.005 AU-ROC are within plausible run-to-run noise; the driver-FNR gap (15.5%
   vs 30%) is the more robust signal. Full v1.0-trainval + multiple seeds needed
   before final claims.

### Artifacts
- Checkpoint: `work_dirs/deformable_detr_r50_nuscenes/best_coco_bbox_mAP_epoch_4.pth`
- Reports: `work_dirs/results/detr_nusc_perclass/`, `work_dirs/results/detr_nusc_global/`
- Features: `work_dirs/features/detr_nusc_*.npz`; OOD models: `work_dirs/ood/detr_nusc_*.npz`

### Next
- Weather / occlusion subsets from nuScenes val for per-corner-case breakdown (both detectors)
- E5: data augmentation ablation (RQ2)
- Optional: multi-seed repeat to bound run-to-run variance

---

## EXP-003 — Corner-case breakdown (occlusion / lighting) of the ID side
Date: 2026-12-01 | Tool: `tools/analyze_corner_cases.py` | CPU-only, reuses EXP-001/002 scores

### Protocol
- Tags per val image from nuScenes metadata: scene description (night / rain) and
  per-box `visibility_token` (occluded = any box with visibility <= 60%).
- Metric: false-alarm rate (FPR) at the ALREADY-CALIBRATED agent (5%) / driver (1%)
  thresholds, per condition subset. Tests whether aggregate targets hide
  condition-specific failure — the per-scene analysis motivated in the proposal.

### Dataset limitation (important, honest reporting)
The **official nuScenes mini_val split contains only 2 scenes (0103, 0916), both
day/dry**. All 3 night scenes (1077, 1094, 1100; one "after rain") are in
mini_train. A clean held-out night/wet evaluation is therefore impossible on
mini without leaking training scenes into val. This motivates the full
v1.0-trainval split for final experiments.

### Occlusion breakdown on val (held-out, clean)
486 val images = 75 fully-visible + 393 with >=1 occluded box + 18 no-box images.

| Run | Visible n=75: FPR agent / driver | Occluded n=393: FPR agent / driver |
|-----|----------------------------------|-------------------------------------|
| FRCNN per_class | 9.3% / 2.7% | 4.1% / 0.8% |
| FRCNN global | 8.0% / 2.7% | 4.3% / 0.8% |
| DETR per_class | 9.3% / 2.7% | 2.3% / 0.0% |
| DETR global | 9.3% / 2.7% | 2.8% / 0.0% |

Findings:
1. **Aggregate targets hide subset variation**: the driver pathway's nominal 1%
   FPR is actually 2.7% on fully-visible scenes for ALL four runs — supporting
   the proposal's argument for per-scene reporting over aggregate metrics.
2. Counter-intuitively, fully-visible scenes false-alarm MORE than occluded ones.
   Caveat: n=75 is small (7 images over threshold vs ~4 expected); do not
   over-interpret. Occluded scenes are the majority of mini val (urban clutter).
3. DETR's occluded-subset FPR is lower than FRCNN's (2.3-2.8% vs 4.1-4.3% agent),
   consistent with its tighter ID score distribution — but recall EXP-002: that
   same tightness costs it OOD tail separation (driver FNR 30% vs 15.5%).

### Night diagnostic on TRAIN images (in-sample, NOT a headline result)
Night train scenes (726 imgs) scored with the fitted models; day = 1212 imgs.
Caveat: Gaussians were fit on these same images, so absolute FPR is optimistic;
only the relative day-vs-night shift is informative.

| Run | Day mean score | Night mean score | Night FPR agent / driver |
|-----|----------------|------------------|--------------------------|
| FRCNN per_class | 7.86 | 7.81 | 0.0% / 0.0% |
| FRCNN global | 8.39 | 7.26 | 0.0% / 0.0% |
| DETR per_class | 13.12 | 14.24 | 1.9% / 0.3% |
| DETR global | 12.43 | 12.24 | 0.0% / 0.0% |

No substantial night false-alarm inflation for either architecture on mini's
night scenes; DETR per_class shows a slight upward shift. Proper held-out night
evaluation requires the full split.

### Artifacts
- `work_dirs/results/corner_cases/` — val_subsets.json, corner_case_report.json/csv,
  train_night_diagnostic.json
- Tool: `tools/analyze_corner_cases.py` (generic, reusable for full split)

---

## EXP-004 (E5, RQ2) — Photometric augmentation ablation [COMPLETE]
Date: 2026-12-01 | Config: `configs/faster_rcnn/faster_rcnn_r50_fpn_1x_nuscenes_aug.py`

- Single variable vs EXP-001: adds `PhotoMetricDistortion` (brightness 32,
  contrast 0.5-1.5, saturation 0.5-1.5, hue 18) to the shared train pipeline.
  Everything else identical (data, schedule, LR policy, COCO init).
- Training: 12 epochs, ~72 min, VRAM ~4.5 GB. Best checkpoint: epoch 9
  (val mAP 0.235, mAP@0.5 0.478) — ID detection on par with baseline (0.236 / 0.498).
- Config pitfall fixed: a partial `train_dataloader = dict(dataset=dict(pipeline=...))`
  assignment merges back into the COCO base dataloader (silently trains on COCO);
  must mutate the shared dict in place: `train_dataloader["dataset"]["pipeline"] = ...`.

### OOD results on RoadAnomaly21 (same protocol)
| Setup | Covariance | AU-ROC | AU-PR | Agent FPR / FNR | Driver FPR / FNR |
|-------|------------|--------|-------|-----------------|------------------|
| FRCNN + photometric aug | per_class | 0.970 | 0.940 | 5.1% / 11.8% | 1.0% / **14.5%** |
| FRCNN + photometric aug | global | 0.956 | 0.922 | 5.1% / 13.6% | 1.0% / 15.5% |
| FRCNN baseline (EXP-001) | per_class | **0.976** | **0.943** | 5.1% / 11.8% | 1.0% / 15.5% |
| FRCNN baseline (EXP-001) | global | 0.969 | 0.934 | 5.1% / 12.7% | 1.0% / 16.4% |

### Findings (RQ2, provisional)
1. **Photometric augmentation does NOT clearly improve OOD robustness on mini.**
   AU-ROC slightly decreases (per_class 0.970 vs 0.976; global 0.956 vs 0.969);
   driver FNR improves by exactly one image (14.5% vs 15.5% of 110). Both deltas
   are within single-seed / small-OOD-set noise. Honest verdict: no significant
   benefit, no significant harm.
2. **The per_class > global pattern replicates under augmentation** (0.970 vs
   0.956, gap 0.014 — wider than the baseline's 0.007), strengthening the
   per-class covariance refinement as the more robust design choice for CNNs.
3. Corner-case profile unchanged: the aug model shows the same visible-subset
   driver FPR inflation (2.7% vs nominal 1%) as all other runs — augmentation
   does not fix the condition-specific false-alarm concentration.
4. Caveats: mini split, one seed, 110 OOD images. A negative/neutral ablation is
   still a valid empirical contribution; stronger or geometric augmentations
   (e.g. multi-scale, mosaic) and the full split are natural follow-ups.

### Artifacts
- Checkpoint: `work_dirs/frcnn_r50_nuscenes_aug/best_coco_bbox_mAP_epoch_9.pth`
- Reports: `work_dirs/results/frcnn_aug_nusc_perclass/`, `work_dirs/results/frcnn_aug_nusc_global/`
- Features: `work_dirs/features/frcnn_aug_nusc_*.npz`; OOD models: `work_dirs/ood/frcnn_aug_nusc_*.npz`
- Corner-case report updated to include the aug run: `work_dirs/results/corner_cases/`

---

## EXP-005 (E6) — Diagonal covariance ablation [COMPLETE]
Date: 2026-12-01 | CPU-only, reuses EXP-001/002/004 features | Same 486 ID / 110 OOD protocol

Question: how much does the full covariance structure matter? Diagonal mode
keeps per-class means and per-dimension variances but drops all cross-channel
correlations (with the same shrinkage estimator).

### Results (all three trained detectors)
| Detector | Covariance | AU-ROC | AU-PR | Agent FNR @5% FPR | Driver FNR @1% FPR |
|----------|------------|--------|-------|-------------------|--------------------|
| FRCNN | per_class (full) | **0.976** | 0.943 | 11.8% | 15.5% |
| FRCNN | diagonal | 0.860 | 0.619 | 60.0% | 84.5% |
| DETR | global (full) | **0.973** | 0.909 | 11.8% | 30.0% |
| DETR | diagonal | 0.886 | 0.710 | 45.5% | 67.3% |
| FRCNN + aug | per_class (full) | **0.970** | 0.940 | 11.8% | 14.5% |
| FRCNN + aug | diagonal | 0.850 | 0.560 | 70.9% | 88.2% |

### Findings
1. **Full covariance is essential — the largest effect in the whole ablation
   matrix.** Dropping cross-channel correlations costs ~0.11 AU-ROC and pushes
   the driver missed-hazard rate from 15.5% to 84.5% (FRCNN). Unlike the
   architecture / augmentation deltas (noise-level), this gap is decisive and
   consistent across all three detectors.
2. Interpretation: OOD novelty in neck features lives largely in the
   *correlation pattern* across channels, not in marginal variances. A diagonal
   Gaussian treats correlated ID feature directions as independent, inflating
   ID likelihood tails and swallowing the anomaly signal.
3. Under diagonal, DETR scores higher than FRCNN (0.886 vs 0.860) — the
   architecture ranking flips again, reinforcing that covariance modelling
   interacts with the backbone's feature geometry (EXP-002 finding 3).
4. Practical implication for the thesis: the shrinkage-regularised FULL
   covariance (per-class for CNNs) is not a minor refinement but a necessary
   component; diagonal is not a viable cheap approximation at 256-d.

### Artifacts
- OOD models: `work_dirs/ood/{frcnn,detr,frcnn_aug}_nusc_diagonal.npz`
- Reports: `work_dirs/results/{frcnn,detr,frcnn_aug}_nusc_diagonal/`

---

## EXP-006 — Multi-seed repeat of the FRCNN baseline (seeds 0/1/2) [COMPLETE]
Date: 2026-12-01 | Tool: `tools/run_multiseed.py` | ~3.5 h total, sequential on RTX 4060

Purpose: bound run-to-run (seed) variance so small deltas can be judged against
noise instead of a single run. Each seed: full 12-epoch fine-tune -> best ckpt
-> feature extraction -> per_class + global OOD fit -> RoadAnomaly evaluation.

### Per-seed results (RoadAnomaly21, same protocol)
| Seed | per_class AU-ROC | global AU-ROC | per_class driver FNR | global driver FNR |
|------|------------------|---------------|----------------------|-------------------|
| 0 | 0.9801 | 0.9725 | 11.8% | 13.6% |
| 1 | 0.9861 | 0.9798 | 10.0% | 12.7% |
| 2 | 0.9773 | 0.9680 | 12.7% | 15.5% |
| **mean ± std** | **0.9812 ± 0.0045** | **0.9734 ± 0.0060** | **11.5% ± 1.4%** | **13.9% ± 1.4%** |

AU-PR: per_class 0.957 ± 0.010; global 0.943 ± 0.011.

### Significance analysis
1. **per_class > global is statistically significant (paired by seed).**
   Deltas +0.0075 / +0.0063 / +0.0093 (all positive); paired t-test:
   t = 8.93, df = 2, two-sided p = 0.012 < 0.05. The per-class covariance
   refinement is a real effect, not seed luck — the strongest formal support
   for the proposed module so far.
2. **RQ1 strengthened: FRCNN per_class (0.9812 ± 0.0045) vs DETR (0.973, single
   run).** Gap 0.0082 ≈ 1.8× the FRCNN seed std, and ALL three FRCNN seeds
   (0.9773-0.9861) exceed the DETR value. Caveat: DETR has no seed repeats, so
   a formal two-sample test is not possible; the evidence is consistent but
   DETR multi-seed would close the loop. The driver-FNR gap (11.5% vs 30%) is
   ~13× the FRCNN seed std — far beyond noise, the robust headline finding.
3. **RQ2 revised wording: augmentation shows no benefit and possibly slight
   harm.** The single aug run (0.970) falls BELOW the entire baseline seed
   range (0.9773-0.9861), ~2.4 seed-std under the baseline mean. Earlier
   "neutral" wording is upgraded to "no observed benefit; point estimate
   suggests slight degradation", still subject to multi-seed aug confirmation.
4. Seed noise scale established for this setup: AU-ROC std ≈ 0.005, driver FNR
   std ≈ 1.4 pp (≈ 1-2 images of 110). Any future delta smaller than ~0.01
   AU-ROC should be treated as inconclusive without repeats.

### Artifacts
- Training: `work_dirs/frcnn_r50_nuscenes_seed{0,1,2}/`
- Reports: `work_dirs/results/frcnn_seed{0,1,2}_{perclass,global}/`
- Aggregate: `work_dirs/results/multiseed_frcnn_summary.json`
- Orchestrator: `tools/run_multiseed.py` (reusable for DETR / aug repeats)

---

## Status: planned matrix + multi-seed baseline COMPLETE
- **RQ1 (final wording):** the hybrid backbone improves ID detection mAP
  (+0.017) but does NOT improve OOD robustness; FRCNN per_class beats DETR on
  AU-ROC across all 3 seeds and on driver FNR by ~18.5 pp (11.5% vs 30%),
  far beyond seed noise. DETR multi-seed repeat is the remaining gap.
- **RQ2 (final wording):** photometric augmentation yields no observed OOD
  benefit on mini; the aug run sits below the full baseline seed range.
- **Per-class covariance refinement: paired-significant (p = 0.012).**
- **Covariance ablation:** diagonal collapses everywhere (ΔAU-ROC ≈ -0.11,
  decisive); full covariance is a necessary component.
- Corner cases: aggregate FPR targets hide subset inflation (driver 2.7% on
  fully-visible scenes); official mini_val has no night/wet scenes.
- Remaining optional work: DETR multi-seed, aug multi-seed, full v1.0-trainval
  split, update progress-report slides with real numbers.