"""Corner-case breakdown of the ID (normal-scene) side of the OOD warner.

Splits the nuScenes validation images into condition subsets and reports, for
each fitted OOD run, the false-alarm rate (FPR) at the ALREADY-CALIBRATED
agent/driver thresholds. This answers: does the warner false-alarm more in
adverse conditions (night / wet road / occlusion) than the aggregate 5%/1%
targets suggest?

Subset tags (per validation image):
- lighting: "night" if the nuScenes scene description mentions night, else "day"
- weather:  "rain_wet" if the description mentions rain, else "dry"
            (nuScenes v1.0-mini contains one "after rain" scene, which is also
            a night scene -- reported honestly, not over-claimed)
- occlusion: "occluded" if >=1 annotated box has visibility <= 60%
            (visibility_token 1 or 2), "visible" if all boxes > 60%,
            "no_boxes" otherwise (excluded from the occlusion split)

Usage (from repo root):
    python tools/analyze_corner_cases.py \
        --nuscenes-root data/nuscenes \
        --val-ann data/nuscenes/annotations/val_coco.json \
        --results work_dirs/results/frcnn_nusc_perclass ... \
        --features work_dirs/features/frcnn_nusc_val.npz ... \
        --out work_dirs/results/corner_cases

--results and --features are parallel lists: features[i] provides the img_ids
ordering for the id_scores stored in results[i]/scores.npz.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd


def build_image_tags(nuscenes_root, val_ann):
    """Map every validation image id -> condition tags."""
    meta = os.path.join(nuscenes_root, "v1.0-mini")
    scenes = {s["token"]: s for s in json.load(open(os.path.join(meta, "scene.json")))}
    samples = {s["token"]: s for s in json.load(open(os.path.join(meta, "sample.json")))}
    fname_to_sample = {}
    for sd in json.load(open(os.path.join(meta, "sample_data.json"))):
        if sd["is_key_frame"] and sd["filename"].startswith("samples/"):
            fname_to_sample[sd["filename"]] = sd["sample_token"]

    coco = json.load(open(val_ann))
    vis_by_img = {}
    for ann in coco["annotations"]:
        vis_by_img.setdefault(ann["image_id"], []).append(int(ann.get("visibility_token", 4)))

    tags = {}
    for img in coco["images"]:
        sample_token = fname_to_sample[img["file_name"]]
        scene = scenes[samples[sample_token]["scene_token"]]
        desc = scene["description"].lower()
        vis = vis_by_img.get(img["id"], [])
        if not vis:
            occlusion = "no_boxes"
        elif min(vis) <= 2:
            occlusion = "occluded"
        else:
            occlusion = "visible"
        tags[img["id"]] = {
            "scene": scene["name"],
            "lighting": "night" if "night" in desc else "day",
            "weather": "rain_wet" if "rain" in desc else "dry",
            "occlusion": occlusion,
        }
    return tags


def subset_stats(scores, thresholds):
    return {
        "n": int(len(scores)),
        "mean_score": float(np.mean(scores)) if len(scores) else None,
        "fpr_agent": float(np.mean(scores > thresholds["agent"])) if len(scores) else None,
        "fpr_driver": float(np.mean(scores > thresholds["driver"])) if len(scores) else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nuscenes-root", default="data/nuscenes")
    p.add_argument("--val-ann", default="data/nuscenes/annotations/val_coco.json")
    p.add_argument("--results", nargs="+", required=True, help="Result dirs with scores.npz + report.json")
    p.add_argument("--features", nargs="+", required=True, help="Parallel list of ID feature npz (img_ids order)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    assert len(args.results) == len(args.features), "parallel lists must match"

    tags = build_image_tags(args.nuscenes_root, args.val_ann)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "val_subsets.json"), "w") as f:
        json.dump(tags, f, indent=2)

    splits = {
        "lighting": ["day", "night"],
        "weather": ["dry", "rain_wet"],
        "occlusion": ["visible", "occluded"],
    }

    rows, report = [], {}
    for result_dir, feat_path in zip(args.results, args.features):
        run = os.path.basename(result_dir.rstrip("/\\"))
        id_scores = np.load(os.path.join(result_dir, "scores.npz"))["id_scores"]
        thresholds = json.load(open(os.path.join(result_dir, "report.json")))["thresholds"]
        img_ids = np.load(feat_path, allow_pickle=True)["img_ids"]
        assert len(img_ids) == len(id_scores), f"{run}: score/id mismatch"

        report[run] = {"thresholds": thresholds, "overall": subset_stats(id_scores, thresholds)}
        for split_name, values in splits.items():
            report[run][split_name] = {}
            for value in values:
                mask = np.array([tags[int(i)][split_name] == value for i in img_ids])
                st = subset_stats(id_scores[mask], thresholds)
                report[run][split_name][value] = st
                rows.append({"run": run, "split": split_name, "subset": value, **st})

    with open(os.path.join(args.out, "corner_case_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "corner_case_report.csv"), index=False)

    # Console summary
    for run, r in report.items():
        print(f"\n=== {run} (agent thr {r['thresholds']['agent']:.2f}, driver thr {r['thresholds']['driver']:.2f}) ===")
        print(f"overall: n={r['overall']['n']}  FPR_agent={r['overall']['fpr_agent']:.3f}  FPR_driver={r['overall']['fpr_driver']:.3f}")
        for split_name in splits:
            for value, st in r[split_name].items():
                if st["n"]:
                    print(f"  {split_name:9s} {value:9s} n={st['n']:3d}  mean={st['mean_score']:6.2f}  "
                          f"FPR_agent={st['fpr_agent']:.3f}  FPR_driver={st['fpr_driver']:.3f}")
    print(f"\nSaved report to {args.out}")


if __name__ == "__main__":
    main()