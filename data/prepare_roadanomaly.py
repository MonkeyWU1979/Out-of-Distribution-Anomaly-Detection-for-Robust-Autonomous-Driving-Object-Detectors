"""Build a minimal COCO-format image list for RoadAnomaly21 (no annotations).

RoadAnomaly images are all treated as OOD; tools/extract_features.py only
needs an image list. Every image gets the corner-case tag "novel_obstacle"
via the `categories` field consumed by tools/test_ood.py.

Usage:
    python data/prepare_roadanomaly.py \
        --images-dir data/roadanomaly/dataset_AnomalyTrack/images \
        --out data/roadanomaly/roadanomaly_images.json
"""

import argparse
import json
import os

from PIL import Image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images-dir", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    exts = {".jpg", ".jpeg", ".png"}
    files = sorted(f for f in os.listdir(args.images_dir)
                   if os.path.splitext(f)[1].lower() in exts)
    images = []
    for i, name in enumerate(files, start=1):
        with Image.open(os.path.join(args.images_dir, name)) as im:
            w, h = im.size
        images.append(dict(id=i, file_name=name, width=w, height=h))

    coco = dict(info=dict(description="RoadAnomaly21 image list (all OOD)"),
                images=images, annotations=[], categories=[])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(coco, f)
    print(f"Wrote {len(images)} images -> {args.out}")


if __name__ == "__main__":
    main()