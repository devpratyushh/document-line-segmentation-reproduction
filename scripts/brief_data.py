import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.figures import save


def main():
    rows = json.loads(Path("results/metrics.json").read_text())
    clean = {(r["dataset"], r["method"]): r for r in rows if r["suite"] == "clean"}
    path = {r["method"]: r for r in rows if r["suite"] == "path"}
    cohorts = [("2009", "ICDAR 2009"), ("2010", "ICFHR 2010"),
               ("transkribus", "BL Bengali print"), ("reid", "REID2019 Bengali print")]
    table, rates, gains, losses = [], [], [], []
    for dataset, label in cohorts:
        if (dataset, "adaptive") not in clean:
            continue
        a, f = (clean[dataset, method]["95"] for method in ("adaptive", "fixed"))
        low, high = (100*x for x in a["ci95"])
        table.append(f"{label} & {clean[dataset,'adaptive']['pages']} & {a['n_gt']:,} & "
                     f"{100*a['fm']:.2f} & {low:.1f}--{high:.1f} & {100*f['fm']:.2f} " + chr(92) * 2)
        if dataset in ("2009", "2010"):
            rates.append(f"{100*a['dr']:.2f}\\%/{100*a['ra']:.2f}\\%")
            gains.append(f"{100*(f['fm']-a['fm']):+.2f}")
            losses.append(f"{100*(a['fm']-clean[dataset,'no_overlap']['95']['fm']):.2f}")
    if "astar" in path:
        astar, straight = (100*path[key]["95"]["fm"] for key in ("astar", "straight"))
        path_note = (f"Its FM was {astar:.2f}\\%, compared with {straight:.2f}\\% using straight dividers "
                     "from the same seeds. The 2024 YOLO detector and its learned weights were unavailable.")
    else:
        path_note = "The 2024 full methodology and learned weights were unavailable."
    if ("transkribus", "adaptive") in clean:
        item = clean["transkribus", "adaptive"]
        historical = (f"\\textbf{{Historical Bengali print.}} On {item['pages']} British Library Transkribus pages, "
                      f"adaptive FM was {100*item['95']['fm']:.2f}\\% at IoU 0.95 and "
                      f"{100*item['75']['fm']:.2f}\\% at IoU 0.75. References derive from published ALTO "
                      "line rectangles intersected with binarised ink. The comparison combines script, print, scan quality and annotation effects.")
    else:
        historical = (r"\textbf{Historical Bengali print.} The British Library archive was investigated for explicit line coordinates.")
    out = {
        "CleanRows": "\n".join(table), "AdaptiveDRRA": " and ".join(rates), "FixedDeltas": " and ".join(gains),
        "OverlapDeltas": " and ".join(losses), "PathNote": path_note, "HistoricalNote": historical,
    }
    Path("paper/numbers.tex").write_text("".join(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key,value in out.items()))
    index = {(r["degradation"], r["level"], r["method"]): r for r in rows
             if r["dataset"] == "2010" and r["suite"] == "robust"}
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2), sharey=True, layout="constrained")
    for ax, kind in zip(axes, ("rotation", "illumination", "gaussian")):
        for method, color in [("adaptive", "#225a83"), ("fixed", "#bd5739")]:
            ordered = [index["clean", 0, method]] + [index[kind, n, method] for n in range(1, 4)]
            for threshold, style in [("95", "-"), ("75", "--")]:
                ax.plot(range(4), [100*r[threshold]["fm"] for r in ordered], style, marker="o", ms=3,
                        label=f"{method.capitalize()} · {threshold}", color=color, lw=1)
        ax.set_title(kind.capitalize(), fontsize=9)
        ax.set_xticks(range(4), ["Clean", "1", "2", "3"], fontsize=8)
        ax.set_ylim(0, 100)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Pooled FM (%)", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=7)
    save(fig, "brief-robustness")


if __name__ == "__main__":
    main()
