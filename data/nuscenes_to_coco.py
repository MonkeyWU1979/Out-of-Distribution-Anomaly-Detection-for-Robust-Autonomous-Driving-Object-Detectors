# -*- coding: utf-8 -*-
"""
nuScenes v1.0-mini -> COCO 2D detection annotations
- 6 cameras, keyframes only (sample_data.is_key_frame == True)
- 3D boxes projected to each camera; boxes clipped to image bounds
- Standard nuScenes 10 detection classes
- Scene-level 8:2 train/val split (deterministic, sorted scene names)

Usage:
    python nuscenes_to_coco.py --dataroot C:/Users/LI/Desktop/nuscenes --out ./nuscenes_coco
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import view_points

CAMERAS = [
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
]

# nuScenes official detection class mapping (10 classes)
NAME_MAPPING = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.bus.rigid": "bus",
    "vehicle.bus.bendy": "bus",
    "vehicle.trailer": "trailer",
    "vehicle.construction": "construction_vehicle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "vehicle.bicycle": "bicycle",
    "vehicle.motorcycle": "motorcycle",
    "movable_object.barrier": "barrier",
    "movable_object.trafficcone": "traffic_cone",
}
CLASSES = [
    "car", "truck", "bus", "trailer", "construction_vehicle",
    "pedestrian", "bicycle", "motorcycle", "barrier", "traffic_cone",
]
CAT_ID = {name: i + 1 for i, name in enumerate(CLASSES)}

MIN_BOX_SIZE = 4.0     # px, drop tiny projected boxes
MIN_DEPTH = 1.0        # m, all corners must be at least this far in front


def project_box(nusc, ann, sd):
    """Project a sample_annotation 3D box into camera sd; return xyxy or None."""
    box = nusc.get_box(ann["token"])  # global frame
    # global -> ego (at sample_data timestamp)
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    box.translate(-np.array(pose["translation"]))
    box.rotate(Quaternion(pose["rotation"]).inverse)
    # ego -> sensor
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    box.translate(-np.array(cs["translation"]))
    box.rotate(Quaternion(cs["rotation"]).inverse)

    # depth check MUST happen before view_points(normalize=True),
    # which divides every row (incl. z) by depth and destroys depth info
    corners_3d = box.corners()
    if np.any(corners_3d[2, :] < MIN_DEPTH):
        return None
    corners = view_points(corners_3d, np.array(cs["camera_intrinsic"]), normalize=True)

    w, h = sd["width"], sd["height"]
    x1 = float(np.clip(corners[0, :].min(), 0, w - 1))
    y1 = float(np.clip(corners[1, :].min(), 0, h - 1))
    x2 = float(np.clip(corners[0, :].max(), 0, w - 1))
    y2 = float(np.clip(corners[1, :].max(), 0, h - 1))
    if (x2 - x1) < MIN_BOX_SIZE or (y2 - y1) < MIN_BOX_SIZE:
        return None
    # box must actually overlap the image
    if corners[0, :].max() < 0 or corners[0, :].min() > w - 1:
        return None
    if corners[1, :].max() < 0 or corners[1, :].min() > h - 1:
        return None
    return [x1, y1, x2 - x1, y2 - y1]  # COCO xywh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", default=r"C:\Users\LI\Desktop\nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "nuscenes_coco"))
    ap.add_argument("--val-scenes", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=True)

    # deterministic scene split
    scene_names = sorted(s["name"] for s in nusc.scene)
    val_names = set(scene_names[-args.val_scenes:])
    print("train scenes:", scene_names[:-args.val_scenes])
    print("val scenes:  ", scene_names[-args.val_scenes:])

    splits = {
        "train": {"images": [], "annotations": [], "categories": []},
        "val": {"images": [], "annotations": [], "categories": []},
    }
    for name, cid in CAT_ID.items():
        for sp in splits.values():
            sp["categories"].append({"id": cid, "name": name, "supercategory": "object"})

    img_id, ann_id = defaultdict(int), defaultdict(int)
    stats = defaultdict(lambda: defaultdict(int))
    dropped = defaultdict(int)

    for sample in nusc.sample:
        scene = nusc.get("scene", sample["scene_token"])
        split = "val" if scene["name"] in val_names else "train"
        for cam in CAMERAS:
            sd_token = sample["data"][cam]
            sd = nusc.get("sample_data", sd_token)
            assert sd["is_key_frame"], "expected keyframe in sample['data']"
            img_id[split] += 1
            cur_img = img_id[split]
            splits[split]["images"].append({
                "id": cur_img,
                "file_name": sd["filename"].replace("\\", "/"),  # e.g. samples/CAM_FRONT/xxx.jpg
                "width": sd["width"],
                "height": sd["height"],
                "scene": scene["name"],
                "camera": cam,
                "sample_token": sample["token"],
            })
            stats[split]["images"] += 1
            for ann_token in sample["anns"]:
                ann = nusc.get("sample_annotation", ann_token)
                cat = NAME_MAPPING.get(ann["category_name"])
                if cat is None:
                    dropped["category_ignored"] += 1
                    continue
                if ann["num_lidar_pts"] + ann["num_radar_pts"] == 0:
                    dropped["no_sensor_pts"] += 1
                    continue
                bbox = project_box(nusc, ann, sd)
                if bbox is None:
                    dropped["out_of_view_or_tiny"] += 1
                    continue
                ann_id[split] += 1
                splits[split]["annotations"].append({
                    "id": ann_id[split],
                    "image_id": cur_img,
                    "category_id": CAT_ID[cat],
                    "bbox": [round(v, 2) for v in bbox],
                    "area": round(bbox[2] * bbox[3], 2),
                    "iscrowd": 0,
                    "num_lidar_pts": ann["num_lidar_pts"],
                    "instance_token": ann["instance_token"],
                })
                stats[split]["boxes"] += 1
                stats[split][cat] += 1

    for split, coco in splits.items():
        path = os.path.join(args.out, f"instances_{split}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(coco, f)
        print(f"\n[{split}] images={stats[split]['images']} boxes={stats[split]['boxes']} -> {path}")
        for c in CLASSES:
            print(f"  {c:22s} {stats[split][c]}")
    print("\ndropped:", dict(dropped))

    # sanity check with pycocotools + per-class counts
    from pycocotools.coco import COCO
    for split in splits:
        path = os.path.join(args.out, f"instances_{split}.json")
        coco = COCO(path)
        assert len(coco.imgs) == stats[split]["images"]
        assert len(coco.anns) == stats[split]["boxes"]
    print("\nCOCO validation passed.")


if __name__ == "__main__":
    main()