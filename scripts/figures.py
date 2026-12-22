import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from src.datasets import load_page
from src.degrade import LEVELS
from src.segment import segment


FIGURES = Path("figures")
COLORS = ["#225a83", "#bd5739", "#348166", "#8b6397", "#8e6924"]
METHODS = ["adaptive", "fixed", "projection", "components", "morphology"]
LABELS = dict(adaptive="Adaptive strips", fixed="Fixed strips", projection="Global projection",
              morphology="Morphology", components="Component grouping", no_cc="No shared-component vote",
              no_alignment="No strip alignment", no_overlap="No overlap split", no_touch="No touching split",
              local="Local threshold", width_2x="Width multiplier 2", width_4x="Width multiplier 4",
              straight="Straight dividers", astar="A* dividers")
DATASETS = {"2009": "ICDAR 2009", "2010": "ICFHR 2010", "reid": "REID2019 · Bengali print", "transkribus": "BL Transkribus · Bengali print"}


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{suffix}", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bar_plot(metrics, datasets, methods, name, heading):
    fig, axs = plt.subplots(1, len(datasets), figsize=(4.0*len(datasets), max(3.1, .34*len(methods)+1.2)),
                            sharey=True, squeeze=False, layout="constrained")
    for ax, dataset in zip(axs[0], datasets):
        values = [metrics[dataset, method]["95"] for method in methods]
        y = np.arange(len(methods))
        means = np.array([m["fm"] for m in values])*100
        limits = np.array([m["ci95"] for m in values])*100
        ax.barh(y, means, color=[COLORS[0] if m == "adaptive" else "#8899a5" for m in methods],
                xerr=np.maximum(0, np.array([means-limits[:, 0], limits[:, 1]-means])),
                error_kw=dict(ecolor="#384554", capsize=2, lw=1))
        ax.set_title(f"{DATASETS[dataset]} ({metrics[dataset, methods[0]]['pages']} pages)", loc="left", fontsize=10)
        ax.set_xlabel("Pooled FM at IoU ≥ 0.95 (%)")
        ax.set_yticks(y, [LABELS[m] for m in methods])
        ax.set_xlim(0, 100)
    axs[0, 0].invert_yaxis()
    fig.suptitle(heading, fontsize=15)
    save(fig, name)


def robustness(rows, dataset):
    fig, axs = plt.subplots(2, 4, figsize=(11, 5.6), sharey=True, layout="constrained")
    index = {(r["degradation"], r["level"], r["method"]): r for r in rows
             if r["dataset"] == dataset and r["suite"] == "robust"}
    for ax, kind in zip(axs.flat, LEVELS):
        for method, color in zip(METHODS, COLORS):
            values = [index["clean", 0, method]["95"]["fm"]] + [
                index[kind, level, method]["95"]["fm"] for level in range(1, 4)]
            ax.plot(range(4), np.array(values)*100, marker="o", color=color, label=LABELS[method], ms=3)
        ax.set_title(kind.capitalize(), loc="left", fontsize=10)
        ax.set_xticks(range(4), ["Clean", *[str(v) for v in LEVELS[kind]]], fontsize=8)
        ax.set_ylim(0, 100)
    axs[0, 0].set_ylabel("Pooled FM95 (%)")
    axs[1, 0].set_ylabel("Pooled FM95 (%)")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False, fontsize=8)
    fig.suptitle(f"Controlled degradations · {DATASETS[dataset]} ({index['clean', 0, 'adaptive']['pages']} pages)")
    save(fig, f"robustness-{dataset}")


def color_labels(labels):
    rng = np.random.default_rng(22)
    palette = rng.integers(20, 180, (int(labels.max())+1, 3), dtype=np.uint8)
    palette[0] = 255
    return palette[labels]


def examples(dataset, rows):
    path = Path("data/processed") / dataset / "manifest.csv"
    with path.open() as stream:
        pages = {r["page"]: r for r in csv.DictReader(stream)}
    eligible = [r for r in rows if r["dataset"] == dataset and r["suite"] == "clean"
                and r["method"] == "adaptive"]
    if not eligible:
        return
    threshold = 75 if dataset == "transkribus" else 95
    eligible.sort(key=lambda r: int(r[f"matches_{threshold}"])*2/(int(r["reference"])+int(r["predicted"])))
    fig, axes = plt.subplots(2, 5, figsize=(12, 7), layout="constrained")
    for axs, record in zip(axes, (eligible[-1], eligible[0])):
        page = pages[record["page"]]
        image, truth = load_page(page["image"], page["annotation"])
        labels, ink, region, profiles, bounds = segment(image)
        ox, oy = region[1].start, region[0].start
        for ax, view in zip(axs, (image, 1-ink, image, color_labels(labels), color_labels(truth))):
            ax.imshow(view, cmap="gray", interpolation="nearest")
            ax.set_axis_off()
        for x, profile in profiles:
            x += ox
            axs[2].axvline(x, lw=.5, color="#225a83")
            ys = oy + np.arange(len(profile))
            span = min(image.shape[1] * .035, max(0, image.shape[1]-1-x))
            axs[2].plot(x+span*profile/max(1, profile.max()), ys, lw=.55, color="#225a83")
        for x0, x1, y0, y1 in bounds:
            axs[2].add_patch(Rectangle((x0+ox, y0+oy), x1-x0, y1-y0, fill=False,
                                      lw=.35, edgecolor="#bd5739"))
        fm = int(record[f"matches_{threshold}"])*200/(int(record["reference"])+int(record["predicted"]))
        for ax, title in zip(axs, (f"{record['page']}\nInput", "Binary", "Profiles and bands",
                                   f"Prediction · {fm:.1f}% FM{threshold}", "Reference labels")):
            ax.set_title(title, fontsize=8, wrap=True)
    fig.suptitle(f"Best and worst adaptive page scores · {DATASETS[dataset]}", fontsize=14)
    save(fig, f"examples-{dataset}")


def main():
    from scripts.analyze import read_results
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.right": False,
                         "axes.spines.top": False, "axes.labelsize": 9})
    rows = json.loads(Path("results/metrics.json").read_text())
    metrics = {(r["dataset"], r["method"]): r for r in rows if r["suite"] == "clean"}
    datasets = [d for d in DATASETS if (d, "adaptive") in metrics]
    bar_plot(metrics, datasets, METHODS, "baselines", "Clean-page baseline comparison")
    bar_plot(metrics, datasets, ["adaptive", "fixed", "no_cc", "no_touch", "no_overlap",
                                "no_alignment", "local", "width_2x", "width_4x"],
             "ablations", "One-factor changes to the reconstruction")
    fig, (published, external) = plt.subplots(1, 2, figsize=(8.2, 2.5), sharex=True, layout="constrained")
    published.barh([0], [97.99], color="#818c9a", height=.42)
    published.set_yticks([0], ["2017 chapter"])
    published.set_title("Published · ICDAR 2013", loc="left", fontsize=10)
    published.text(97.99, 0, " 97.99", va="center", fontsize=8)
    for i, dataset in enumerate(reversed(datasets)):
        row = metrics[dataset, "adaptive"]["95"]
        value = 100*row["fm"]
        external.barh([i], [value], color=COLORS[0], height=.58)
        external.text(value, i, f" {value:.2f}", va="center", fontsize=8)
    external.set_yticks(range(len(datasets)), [DATASETS[d] for d in reversed(datasets)])
    external.set_title("Reimplementation · external cohorts", loc="left", fontsize=10)
    for ax in (published, external):
        ax.set_xlim(0, 109)
        ax.set_xlabel("Reported or measured line FM (%)")
    fig.suptitle("The original and external evaluations use different pages", fontsize=12)
    save(fig, "published-context")
    baseline = [r for r in rows if r["suite"] == "clean" and r["method"] in METHODS]
    fig, axs = plt.subplots(1, len(datasets), figsize=(4.3*len(datasets), 3.8), sharey=True,
                            squeeze=False, layout="constrained")
    for ax, dataset in zip(axs[0], datasets):
        for row in (r for r in baseline if r["dataset"] == dataset):
            x, y = row["median_ms"], row["95"]["fm"]*100
            ax.scatter(x, y, color=COLORS[METHODS.index(row["method"])])
            ax.annotate(LABELS[row["method"]], (x, y), xytext=(4, 5), textcoords="offset points", fontsize=7)
        ax.set(xlabel="Median segmentation time (ms)", xlim=(0, None), ylim=(0, 104), title=DATASETS[dataset])
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi*1.4)
    axs[0, 0].set_ylabel("Pooled FM95 (%)")
    save(fig, "runtime")
    fig, ax = plt.subplots(figsize=(7.2, 2.6), layout="constrained")
    ax.set_axis_off()
    stages = ["Binary ink\nand crop", "Probe strips\nand width", "Profile bands\nand splitting",
              "Associate\nstrip bands", "Restore\nsmall bands"]
    for i, stage in enumerate(stages):
        x = .07 + i*.212
        ax.text(x, .58, stage, ha="center", va="center", fontsize=10, transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=.6", fc="#edf4f8", ec="#92a8b8"))
        if i:
            ax.annotate("", (x-.079, .58), (x-.136, .58), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="->", color="#425870"))
    ax.text(.5, .2, "Labelled foreground → one-to-one IoU matching → page-level paired analysis",
            transform=ax.transAxes, ha="center", fontsize=10)
    save(fig, "method")
    if ("transkribus", "adaptive") in metrics:
        fig, ax = plt.subplots(figsize=(7.0, 3.1), layout="constrained")
        for method, color in zip(METHODS, COLORS):
            row = metrics["transkribus", method]
            ax.plot([.75, .9, .95], [100*row[str(t)]["fm"] for t in (75, 90, 95)],
                    marker="o", color=color, label=LABELS[method])
        ax.set(xlabel="Ink IoU threshold", ylabel="Pooled FM (%)",
               title="British Library Transkribus · 24 historical Bengali print pages")
        ax.legend(ncols=2, frameon=False, fontsize=8)
        save(fig, "historical-thresholds")
    raw = read_results()
    for dataset in datasets:
        if any(r["dataset"] == dataset and r["suite"] == "robust" for r in rows):
            robustness(rows, dataset)
        if dataset != "2009":
            examples(dataset, raw)


if __name__ == "__main__":
    main()
