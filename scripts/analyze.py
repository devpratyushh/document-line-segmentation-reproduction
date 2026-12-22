import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

SEED = 207710


def read_results():
    rows = []
    for path in sorted(Path("results").glob("*.csv")):
        if path.name.endswith(("-clean.csv", "-robust.csv", "-path.csv", "-spacing.csv")):
            with path.open() as stream:
                rows.extend(csv.DictReader(stream))
    return rows


def counts(rows, threshold):
    return np.array([[int(r[f"matches_{threshold}"]), int(r["reference"]), int(r["predicted"])]
                     for r in rows], dtype=float)


def rates(values):
    matched, gt, pred = np.moveaxis(values, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return tuple(np.nan_to_num(rate) for rate in (matched/gt, matched/pred, 2*matched/(gt+pred)))


def analyze(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["dataset"], row["suite"], row["degradation"], int(row["level"]), row["method"])
        groups[key].append(row)
    summaries, comparisons = [], []
    for key, group in sorted(groups.items()):
        group.sort(key=lambda r: r["page"])
        dataset, suite, kind, level, method = key
        n = len(group)
        if len({r["page"] for r in group}) != n:
            raise ValueError(f"Duplicate pages in {key}")
        rng = np.random.default_rng(SEED)
        samples = rng.integers(n, size=(2000, n))
        base_key = (dataset, suite, "clean", 0, method) if kind != "clean" else (
            dataset, suite, "clean", 0, "adaptive")
        base_keys = [base_key]
        if suite == "path" and method == "astar":
            base_keys.append((dataset, suite, "clean", 0, "straight"))
        summary = dict(dataset=dataset, suite=suite, degradation=kind, level=level,
                       method=method, pages=n, languages=sorted({r["language"] for r in group}),
                       median_ms=float(np.median([float(r["ms"]) for r in group])),
                       peak_worker_mib=max(float(r["worker_peak_mib"]) for r in group),
                       fragmented=sum(int(r["fragmented"]) for r in group),
                       merged=sum(int(r["merged"]) for r in group),
                       mean_best_iou=float(np.mean([float(r["mean_best_iou"])
                                                   for r in group if r["mean_best_iou"]])),
                       signed_line_count_error=sum(int(r["predicted"])-int(r["reference"]) for r in group))
        for threshold in (75, 90, 95):
            values = counts(group, threshold)
            totals = values.sum(axis=0)
            dr, ra, fm = rates(totals)
            page_fm = rates(values)[2]
            boot = rates(values[samples].sum(axis=1))[2]
            summary[str(threshold)] = dict(n_gt=int(totals[1]), n_pred=int(totals[2]),
                                           matches=int(totals[0]), dr=float(dr), ra=float(ra),
                                           fm=float(fm), page_fm=float(page_fm.mean()),
                                           ci95=np.quantile(boot, [.025, .975]).tolist())
            if threshold != 95:
                continue
            for base_key in base_keys:
                base = sorted(groups.get(base_key, []), key=lambda r: r["page"])
                if base_key == key or not base:
                    continue
                if [r["page"] for r in group] != [r["page"] for r in base]:
                    raise ValueError(f"Unpaired comparison {key}")
                reference = counts(base, threshold)
                base_fm = rates(reference.sum(axis=0))[2]
                differences = page_fm - rates(reference)[2]
                # Randomly swap the pair within each page under the null.
                signs = rng.choice([-1, 1], size=(10000, n))
                null = (signs * differences).mean(axis=1)
                pvalue = (1 + np.sum(abs(null) >= abs(differences.mean())-1e-12)) / (1 + len(null))
                boot_diff = boot - rates(reference[samples].sum(axis=1))[2]
                comparisons.append(dict(
                    dataset=dataset, suite=suite, degradation=kind, level=level, method=method,
                    reference_method=base_key[-1], pages=n, threshold=.95,
                    pooled_delta=float(fm-base_fm), relative_delta=float((fm-base_fm)/base_fm) if base_fm else None,
                    ci95=np.quantile(boot_diff, [.025, .975]).tolist(),
                    page_mean_delta=float(differences.mean()), paired_p=float(pvalue),
                    wins=int((differences > 0).sum()), ties=int((differences == 0).sum()),
                    losses=int((differences < 0).sum())))
        summaries.append(summary)
    return summaries, comparisons


if __name__ == "__main__":
    rows = read_results()
    if not rows:
        raise SystemExit("No completed benchmark results available")
    summaries, comparisons = analyze(rows)
    Path("results/metrics.json").write_text(json.dumps(summaries, indent=2)+"\n")
    Path("results/paired.json").write_text(json.dumps(comparisons, indent=2)+"\n")
    print(f"{len(rows)} per-page evaluations, {len(summaries)} conditions, {len(comparisons)} paired contrasts")
