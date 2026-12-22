"""Measure row-envelope displacement for one-to-one ink matches at IoU >= .75."""
import csv
from pathlib import Path

import cv2
import numpy as np

from src.datasets import load_page
from src.evaluation import overlap_table
from src.segment import segment


def envelope(labels, identity):
    y, x = np.nonzero(labels == identity)
    lo = np.full(labels.shape[1], labels.shape[0], np.int32)
    hi = np.full(labels.shape[1], -1, np.int32)
    np.minimum.at(lo, x, y)
    np.maximum.at(hi, x, y)
    return lo, hi


def main():
    cv2.setNumThreads(1)
    keys = ("dataset", "page", "method", "reference", "matched_75", "overlap_columns",
            "upper_mae_px", "lower_mae_px")
    with Path("results/ink-envelope-displacement.csv").open("w") as output:
        writer = csv.DictWriter(output, fieldnames=keys)
        writer.writeheader()
        for dataset in ("2009", "2010"):
            with Path(f"data/processed/{dataset}/manifest.csv").open() as stream:
                records = {r["page"]: r for r in csv.DictReader(stream)}
            with Path(f"results/{dataset}-robust.csv").open() as stream:
                sample = sorted({r["page"] for r in csv.DictReader(stream)})
            for page in sample:
                info = records[page]
                image, truth = load_page(info["image"], info["annotation"])
                ref = np.unique(truth[truth > 0])
                for method in ("adaptive", "fixed"):
                    pred, *_ = segment(image, method)
                    ids = np.unique(pred[pred > 0])
                    _, iou, *_ = overlap_table(truth, pred)
                    pairs = np.argwhere(iou >= .75)
                    # For disjoint label partitions, IoU > .5 implies unique eligible pairs.
                    col_count, upper_error, lower_error = 0, 0, 0
                    for i, j in pairs:
                        gt_lo, gt_hi = envelope(truth, ref[i])
                        pr_lo, pr_hi = envelope(pred, ids[j])
                        shared = (gt_hi >= 0) & (pr_hi >= 0)
                        col_count += int(shared.sum())
                        upper_error += int(abs(gt_lo[shared]-pr_lo[shared]).sum())
                        lower_error += int(abs(gt_hi[shared]-pr_hi[shared]).sum())
                    writer.writerow(dict(dataset=dataset, page=page, method=method, reference=len(ref),
                                         matched_75=len(pairs), overlap_columns=col_count,
                                         upper_mae_px=upper_error/col_count if col_count else "",
                                         lower_mae_px=lower_error/col_count if col_count else ""))


if __name__ == "__main__":
    main()
