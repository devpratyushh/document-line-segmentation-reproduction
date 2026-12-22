"""Compress only fully empty gaps between disjoint reference line row intervals."""
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import platform
import resource
from time import perf_counter

import cv2
import numpy as np

from src.datasets import load_page
from src.evaluation import evaluate
from src.segment import METHODS, segment
from src.strips import bands


def spacing_gaps(image, truth):
    covered = np.any(image == 0, axis=1)
    y, x = np.nonzero(truth)
    ids = truth[y, x]
    for value in np.unique(ids):
        rows = y[ids == value]
        covered[rows.min():rows.max()+1] = True
    runs = bands(covered)
    return [(a[1], b[0]) for a, b in zip(runs, runs[1:]) if b[0]-a[1] >= 4]


def page_run(task):
    dataset, row = task
    cv2.setNumThreads(1)
    image, truth = load_page(row["image"], row["annotation"])
    gaps = spacing_gaps(image, truth)
    rows = []
    if not gaps:
        return rows
    for level, fraction in enumerate((0, .25, .50, .75)):
        keep = np.ones(len(image), dtype=bool)
        for top, bottom in gaps:
            remove = int((bottom-top)*fraction)
            start = (top+bottom-remove)//2
            keep[start:start+remove] = False
        sample, target = image[keep], truth[keep]
        for method in METHODS[:5]:
            start = perf_counter()
            pred, *_ = segment(sample, method)
            elapsed = (perf_counter()-start)*1000
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if platform.system()=="Darwin" else 1024)
            rows.append(dict(dataset=dataset, suite="spacing", page=row["page"], language=row["language"],
                             degradation="spacing" if level else "clean", level=level, method=method,
                             height=sample.shape[0], width=sample.shape[1], ms=round(elapsed, 3),
                             worker_peak_mib=round(rss, 2), gaps=len(gaps),
                             removed_blank_rows=int((~keep).sum()), **evaluate(target, pred)))
    return rows


def main():
    for dataset in ("2009", "2010"):
        with Path(f"data/processed/{dataset}/manifest.csv").open() as stream:
            manifest = {row["page"]: row for row in csv.DictReader(stream)}
        with Path(f"results/{dataset}-robust.csv").open() as stream:
            sampled = sorted({row["page"] for row in csv.DictReader(stream)})
        dest = Path(f"results/{dataset}-spacing.csv")
        pending = dest.with_suffix(".part")
        with ProcessPoolExecutor(max_workers=3) as pool, pending.open("w") as stream:
            writer = None
            for rows in pool.map(page_run, [(dataset, manifest[p]) for p in sampled]):
                if rows:
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                        writer.writeheader()
                    writer.writerows(rows)
        pending.replace(dest)


if __name__ == "__main__":
    main()
