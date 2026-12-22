import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import platform
import resource
from time import perf_counter

import cv2
import numpy as np

from src.datasets import load_page
from src.degrade import LEVELS, degrade
from src.evaluation import evaluate
from src.segment import segment


def run_page(task):
    dataset, suite, row, config, output, fingerprint = task
    page = row["page"]
    cache = output / (hashlib.sha256(page.encode()).hexdigest() + ".json")
    if cache.is_file():
        entry = json.loads(cache.read_text())
        if entry["fingerprint"] == fingerprint:
            return entry["rows"]
    cv2.setNumThreads(1)
    image, truth = load_page(row["image"], row["annotation"])
    scenarios = [("clean", 0)]
    methods = config["baselines"] + config["ablations"] if suite == "clean" else config["baselines"]
    if suite == "robust":
        scenarios.extend((kind, level) for kind in LEVELS for level in range(1, 4))
    rows = []
    for kind, level in scenarios:
        seed = int.from_bytes(hashlib.sha256(f'{config["seed"]}:{dataset}:{page}:{kind}'.encode()).digest()[:8], "little")
        sample, target = degrade(image, truth, kind, level, seed)
        for method in methods:
            start = perf_counter()
            labels, *_ = segment(sample, method)
            elapsed = (perf_counter()-start)*1000
            metrics = evaluate(target, labels, config["thresholds"])
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if platform.system()=="Darwin" else 1024)
            rows.append(dict(dataset=dataset, suite=suite, page=page, language=row["language"],
                             degradation=kind, level=level, method=method, height=image.shape[0],
                             width=image.shape[1], ms=round(elapsed, 3), worker_peak_mib=round(rss, 2),
                             **metrics))
    pending = cache.with_suffix(".part")
    pending.write_text(json.dumps(dict(fingerprint=fingerprint, rows=rows)))
    pending.replace(cache)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("suite", choices=("clean", "robust"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--pages", type=int)
    args = parser.parse_args()
    manifest = Path("data/processed") / args.dataset / "manifest.csv"
    config_path = Path("configs/experiment.json")
    config = json.loads(config_path.read_text())
    digest = hashlib.sha256()
    for path in [Path(__file__), config_path, manifest, manifest.with_name("sha256.json"),
                 *sorted(Path("src").glob("*.py"))]:
        digest.update(path.read_bytes())
    fingerprint = digest.hexdigest()
    with manifest.open() as stream:
        pages = list(csv.DictReader(stream))
    if args.pages is not None:
        rng = np.random.default_rng(config["seed"])
        chosen = sorted(rng.choice(len(pages), min(args.pages, len(pages)), replace=False))
        pages = [pages[i] for i in chosen]
    key = f"{args.dataset}-{args.suite}"
    output = Path("experiments/cache") / key
    output.mkdir(parents=True, exist_ok=True)
    dest = Path("results") / f"{key}{'-sample' if args.pages and args.suite == 'clean' else ''}.csv"
    dest.parent.mkdir(exist_ok=True)
    pending = dest.with_suffix(".part")
    tasks = [(args.dataset, args.suite, p, config, output, fingerprint) for p in pages]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, pending.open("w") as stream:
        writer = None
        for index, batch in enumerate(pool.map(run_page, tasks), 1):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(batch[0]))
                writer.writeheader()
            writer.writerows(batch)
            if index == 1 or index % 5 == 0:
                print(f"{key} {index}/{len(pages)} pages, adaptive clean FM95 "
                      f"{200*batch[0]['matches_95']/max(1, batch[0]['reference']+batch[0]['predicted']):.2f}%",
                      flush=True)
    pending.replace(dest)


if __name__ == "__main__":
    main()
