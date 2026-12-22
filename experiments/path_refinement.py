"""Exploratory A* using median line centres from the strip reimplementation."""
import csv
import heapq
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.datasets import load_page
from src.evaluation import evaluate
from src.segment import segment


def separator(cost, start):
    """Cheapest left-to-right route on a layered lattice, with a consistent heuristic."""
    rows, cols = cost.shape
    if cols == 1:
        return np.array([start])
    distance = np.full(cost.shape, np.inf)
    parent = np.full(cost.shape, -1, np.int32)
    distance[start, 0] = cost[start, 0]
    queue = [(float(cost[start, 0]+cols-1), start, 0)]
    while queue:
        priority, y, x = heapq.heappop(queue)
        score = distance[y, x]
        if priority > score + cols-1-x + 1e-10:
            continue
        if x == cols-1:
            route = [y]
            for column in range(x, 0, -1):
                y = parent[y, column]
                route.append(y)
            return np.asarray(route[::-1])
        for ny in range(max(0, y-1), min(rows, y+2)):
            new = score + cost[ny, x+1] + .15 * abs(ny-y)
            if new < distance[ny, x+1]:
                distance[ny, x+1] = new
                parent[ny, x+1] = y
                heapq.heappush(queue, (new+cols-2-x, ny, x+1))
    raise RuntimeError("Unreachable endpoint")


def partition(ink, centers, refine):
    height, width = ink.shape
    y, x = np.nonzero(ink)
    label = np.ones(len(y), dtype=np.int32)
    centers = np.unique(centers)
    for left, right in zip(centers[:-1], centers[1:]):
        middle = int((left+right)//2)
        if refine and right-left >= 8:
            lo = int(np.ceil((3*left+right)/4))
            hi = int(np.floor((left+3*right)/4))+1
            corridor = ink[lo:hi]
            cols = max(2, (width+7)//8)
            row_step = 2
            rows = np.arange(0, len(corridor), row_step)
            density = cv2.resize(corridor.astype(np.float32), (cols, len(corridor)), interpolation=cv2.INTER_AREA)[rows]
            seed = int(np.argmin(abs(rows+lo-middle)))
            cost = 1 + 12*density + .035*abs(rows[:, None] + lo - middle)
            coarse = separator(cost, seed) * row_step + lo
            boundary = np.interp(x, np.linspace(0, width-1, cols), coarse)
        else:
            boundary = middle
        label += y >= boundary
    result = np.zeros(ink.shape, np.int32)
    result[y, x] = label
    return result


def main():
    import resource
    import platform
    cv2.setNumThreads(1)
    dataset = "2010"
    with Path("data/processed/2010/manifest.csv").open() as stream:
        pages = list(csv.DictReader(stream))
    rng = np.random.default_rng(207710)
    choose = sorted(rng.choice(len(pages), 24, replace=False))
    dest = Path("results/2010-path.csv")
    pending = dest.with_suffix(".part")
    with pending.open("w") as stream:
        writer = None
        for index in choose:
            row = pages[index]
            image, truth = load_page(row["image"], row["annotation"])
            start = perf_counter()
            labels, ink, region, *_ = segment(image)
            local_labels = labels[region]
            ys, xs = np.nonzero(local_labels)
            ids = local_labels[ys, xs]
            centers = [int(np.median(ys[ids == n])) for n in np.unique(ids)]
            preparation = perf_counter()-start
            for method in ("adaptive", "straight", "astar"):
                start = perf_counter()
                if method == "adaptive":
                    pred = labels
                else:
                    pred = np.zeros(image.shape, np.int32)
                    pred[region] = partition(ink[region], centers, method == "astar")
                elapsed = (perf_counter()-start+preparation)*1000
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if platform.system()=="Darwin" else 1024)
                record = dict(dataset=dataset, suite="path", page=row["page"], language="unverified",
                              degradation="clean", level=0, method=method, height=image.shape[0],
                              width=image.shape[1], ms=round(elapsed, 3), worker_peak_mib=round(rss, 2),
                              **evaluate(truth, pred))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
    pending.replace(dest)


if __name__ == "__main__":
    main()
