"""Measure how many true lines have enough binarised ink to possibly reach each IoU."""
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from src.datasets import load_page
from src.degrade import LEVELS, degrade
from src.preprocess import binarize


def main():
    cv2.setNumThreads(1)
    dest = Path("results/foreground-ceiling.csv")
    columns = ("dataset", "page", "degradation", "level", "reference", "possible_75", "possible_95")
    with dest.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for dataset in ("2009", "2010"):
            with (Path("data/processed") / dataset / "manifest.csv").open() as file:
                manifest = {r["page"]: r for r in csv.DictReader(file)}
            with Path(f"results/{dataset}-robust.csv").open() as file:
                sample = sorted({r["page"] for r in csv.DictReader(file)})
            for page in sample:
                row = manifest[page]
                image, truth = load_page(row["image"], row["annotation"])
                for kind, level in [("clean", 0)]+[(k, lv) for k in LEVELS for lv in range(1, 4)]:
                    seed = int.from_bytes(hashlib.sha256(
                        f"207710:{dataset}:{page}:{kind}".encode()).digest()[:8], "little")
                    changed, target = degrade(image, truth, kind, level, seed)
                    ink = binarize(changed) > 0
                    target_areas = np.bincount(target.ravel())
                    retained = np.bincount(target[ink], minlength=len(target_areas))
                    valid = target_areas > 0
                    valid[0] = False
                    ratios = retained[valid]/target_areas[valid]
                    writer.writerow(dict(dataset=dataset, page=page, degradation=kind, level=level,
                                         reference=int(valid.sum()), possible_75=int((ratios >= .75).sum()),
                                         possible_95=int((ratios >= .95).sum())))


if __name__ == "__main__":
    main()
