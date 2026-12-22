"""Reconcile completed scores, manifests, and duplicate page identities."""
import csv
import hashlib
import json
from pathlib import Path

import cv2

from src.datasets import load_page
from scripts.analyze import analyze, read_results


def main():
    rows = read_results()
    if not rows:
        raise ValueError("No completed scores")
    hashes = {}
    outcomes = {}
    cv2.setNumThreads(1)
    for dataset in sorted({r["dataset"] for r in rows}):
        path = Path("data/processed") / dataset / "manifest.csv"
        with path.open() as stream:
            manifest = {r["page"]: r for r in csv.DictReader(stream)}
        evaluation = [r for r in rows if r["dataset"] == dataset]
        clean = {r["page"]: r for r in evaluation if r["suite"] == "clean" and r["method"] == "adaptive"}
        if clean.keys() != manifest.keys():
            raise ValueError(f"Missing or additional evaluated pages for {dataset}")
        for page, row in manifest.items():
            image, target = load_page(row["image"], row["annotation"])
            key = hashlib.sha256(str(image.shape).encode()+image.tobytes()).hexdigest()
            if key in hashes:
                raise ValueError(f"Duplicate page {hashes[key]} and {(dataset, page)}")
            hashes[key] = (dataset, page)
            if int(clean[page]["reference"]) != len(set(target[target > 0])) or tuple(
                int(clean[page][axis]) for axis in ("height", "width")
            ) != image.shape:
                raise ValueError(f"Reference count mismatch for {dataset}:{page}")
        for r in evaluation:
            n = int(r["reference"])
            m = int(r["predicted"])
            hits = [int(r[f"matches_{t}"]) for t in (75, 90, 95)]
            if not 0 <= hits[2] <= hits[1] <= hits[0] <= min(n, m):
                raise ValueError(f"Inconsistent match counts for {dataset}:{r['page']}")
        outcomes[dataset] = dict(pages=len(manifest), reference=sum(int(r["reference"]) for r in clean.values()),
                                 evaluated_rows=len(evaluation))
    summaries, comparisons = analyze(rows)
    saved = json.loads(Path("results/metrics.json").read_text())
    paired = json.loads(Path("results/paired.json").read_text())
    if summaries != saved or comparisons != paired:
        raise ValueError("Derived metrics differ from regenerated results")
    audit = dict(datasets=outcomes, unique_decoded_pages=len(hashes),
                 per_page_rows=len(rows), conditions=len(saved), paired_contrasts=len(paired))
    Path("results/integrity.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
