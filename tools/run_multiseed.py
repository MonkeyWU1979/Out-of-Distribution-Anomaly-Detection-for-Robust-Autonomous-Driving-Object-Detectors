"""Multi-seed repeat of a detector experiment with full OOD evaluation.

For each seed: fine-tune the detector (seed set via --cfg-options), locate the
best checkpoint, extract nuScenes train/val + RoadAnomaly features, fit
Mahalanobis OOD models (per_class and global), evaluate on RoadAnomaly, and
finally aggregate AU-ROC / AU-PR / pathway FNR across seeds (mean +/- std).

Purpose: bound run-to-run variance so small deltas (e.g. FRCNN vs DETR,
baseline vs augmentation) can be judged against seed noise instead of a
single run. Uses the standard local data layout (see data/README.md).

Usage (from repo root):
    python tools/run_multiseed.py \
        --config configs/faster_rcnn/faster_rcnn_r50_fpn_1x_nuscenes.py \
        --tag frcnn --seeds 0 1 2

Outputs:
    work_dirs/frcnn_r50_nuscenes_seed{S}/          training
    work_dirs/features/frcnn_seed{S}_nusc_*.npz    features
    work_dirs/ood/frcnn_seed{S}_*.npz              OOD models
    work_dirs/results/frcnn_seed{S}_{mode}/        per-seed reports
    work_dirs/results/multiseed_frcnn_summary.json aggregate stats
"""

import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

PY = sys.executable
SPLITS = [
    ("train", "data/nuscenes/annotations/train_coco.json", "data/nuscenes"),
    ("val", "data/nuscenes/annotations/val_coco.json", "data/nuscenes"),
    ("roadanomaly", "data/roadanomaly/roadanomaly_images.json",
     "data/roadanomaly/dataset_AnomalyTrack/images"),
]
MODE_SUFFIX = {"per_class": "perclass", "global": "global", "diagonal": "diagonal"}


def run(cmd):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--tag", default="frcnn", help="Name prefix for artifacts")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--work-dir-prefix", default="work_dirs/frcnn_r50_nuscenes")
    p.add_argument("--modes", nargs="+", default=["per_class", "global"])
    args = p.parse_args()

    for seed in args.seeds:
        wd = f"{args.work_dir_prefix}_seed{seed}"
        print(f"\n===== SEED {seed} : training -> {wd} =====", flush=True)
        run([PY, "-W", "ignore", "tools/train_detector.py",
             "--config", args.config, "--work-dir", wd,
             "--cfg-options", f"seed={seed}"])

        ckpts = sorted(glob.glob(os.path.join(wd, "best_*.pth")))
        assert ckpts, f"no best checkpoint found in {wd}"
        ckpt = ckpts[0]
        print(f"best checkpoint: {ckpt}", flush=True)

        feat = {}
        for split, ann, root in SPLITS:
            out = f"work_dirs/features/{args.tag}_seed{seed}_nusc_{split}.npz"
            run([PY, "-W", "ignore", "tools/extract_features.py",
                 "--config", args.config, "--checkpoint", ckpt,
                 "--ann-file", ann, "--img-root", root, "--out", out])
            feat[split] = out

        # Tag RoadAnomaly images as the novel_obstacle corner-case category.
        d = np.load(feat["roadanomaly"], allow_pickle=True)
        tagged = feat["roadanomaly"].replace(".npz", "_tagged.npz")
        np.savez(tagged, features=d["features"], img_ids=d["img_ids"],
                 categories=np.array(["novel_obstacle"] * len(d["features"]),
                                     dtype=object))

        for mode in args.modes:
            suffix = MODE_SUFFIX[mode]
            model_out = f"work_dirs/ood/{args.tag}_seed{seed}_{suffix}.npz"
            result_dir = f"work_dirs/results/{args.tag}_seed{seed}_{suffix}"
            run([PY, "-W", "ignore", "tools/fit_ood.py",
                 "--features", feat["train"], "--mode", mode, "--out", model_out])
            run([PY, "-W", "ignore", "tools/test_ood.py",
                 "--ood-model", model_out, "--id-features", feat["val"],
                 "--ood-features", tagged, "--out", result_dir])

    # ---- aggregate across seeds
    summary = {}
    for mode in args.modes:
        suffix = MODE_SUFFIX[mode]
        rows = []
        for seed in args.seeds:
            rp = f"work_dirs/results/{args.tag}_seed{seed}_{suffix}/report.json"
            r = json.load(open(rp))
            rows.append({"seed": seed, "auroc": r["auroc"], "aupr": r["aupr"],
                         "agent_fnr": r["agent"]["fnr"],
                         "driver_fnr": r["driver"]["fnr"]})
        stats = {}
        for key in ["auroc", "aupr", "agent_fnr", "driver_fnr"]:
            vals = np.array([row[key] for row in rows])
            stats[key] = {"mean": float(vals.mean()),
                          "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
        summary[mode] = {"per_seed": rows, "stats": stats}
        print(f"\n=== {args.tag} / {mode} across seeds {args.seeds} ===")
        for row in rows:
            print(f"  seed {row['seed']}: AUROC={row['auroc']:.4f} AUPR={row['aupr']:.4f} "
                  f"agentFNR={row['agent_fnr']:.3f} driverFNR={row['driver_fnr']:.3f}")
        print(f"  mean+/-std AUROC: {stats['auroc']['mean']:.4f} +/- {stats['auroc']['std']:.4f}")

    out = f"work_dirs/results/multiseed_{args.tag}_summary.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved aggregate summary to {out}", flush=True)


if __name__ == "__main__":
    main()