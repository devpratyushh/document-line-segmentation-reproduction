import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.segment import METHODS, segment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=METHODS, default="adaptive")
    args = parser.parse_args()
    image = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if image is None:
        parser.error(f"Cannot read {args.image}")
    labels, ink, region, profiles, boundaries = segment(image, args.method)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "labels.npz", labels=labels)
    cv2.imwrite(str(args.output / "binary.png"), (1-ink)*255)
    lines = []
    ys, xs = np.nonzero(labels)
    ids = labels[ys, xs]
    for label in np.unique(ids):
        take = ids == label
        lines.append(dict(label=int(label), ink_pixels=int(take.sum()),
                          bbox=[int(xs[take].min()), int(ys[take].min()),
                                int(xs[take].max())+1, int(ys[take].max())+1]))
    stages = {
        "method": args.method, "lines": lines,
        "coordinates": "Bounding boxes are x0,y0,x1,y1 (half-open); profiles and strip bounds use crop coordinates.",
        "crop_xy": [region[1].start, region[0].start],
        "profiles": [[x, profile.tolist()] for x, profile in profiles],
        "bands": [[int(v) for v in band] for band in boundaries],
    }
    (args.output / "regions.json").write_text(json.dumps(stages, indent=2)+"\n")


if __name__ == "__main__":
    main()
