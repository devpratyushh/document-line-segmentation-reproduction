import argparse
import json
from pathlib import Path
import shutil

BENCHMARK_METHODS = {"adaptive", "fixed", "projection", "components", "morphology"}


def main():
    parser = argparse.ArgumentParser(description="Build the static demo for GitHub Pages.")
    parser.add_argument("output", type=Path)
    destination = parser.parse_args().output
    root = Path(__file__).resolve().parents[1]
    destination.mkdir(parents=True, exist_ok=True)
    for path in (root / "demo/browser").iterdir():
        if path.is_file():
            shutil.copyfile(path, destination / path.name)
    shutil.copyfile(root / "demo/static/demo.css", destination / "demo.css")
    for relative in ("demo/preview.py", "src/degrade.py", "src/preprocess.py",
                     "src/segment.py", "src/strips.py"):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, target)
    metrics = json.loads((root / "results/metrics.json").read_text())
    clean = [
        dict(dataset=row["dataset"], method=row["method"], pages=row["pages"], fm95=row["95"]["fm"])
        for row in metrics if row["suite"] == "clean" and row["method"] in BENCHMARK_METHODS
    ]
    (destination / "benchmarks.json").write_text(json.dumps(clean) + "\n")


if __name__ == "__main__":
    main()
