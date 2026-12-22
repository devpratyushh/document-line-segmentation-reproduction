import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

from src.datasets import prepare_historical


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("2009", "2010", "2013-train", "2013-test", "reid", "transkribus"))
    args = parser.parse_args()
    dataset = args.dataset
    out = Path("data/processed") / dataset
    raw = Path("data/raw")
    out.mkdir(parents=True, exist_ok=True)
    if dataset in ("reid", "transkribus"):
        source = raw / f"{dataset}-subset.zip"
        if dataset == "reid" and (raw / "reid2019.zip").is_file():
            source = raw / "reid2019.zip"
        sources = [source]
        settings = json.loads(Path("configs/experiment.json").read_text())
        inspected = list(prepare_historical(source, out, settings["reid_max_edge"]))
        with (out / "annotation-audit.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(("page", "overlap_px", "xml_lines", "usable_labels"))
            writer.writerows(inspected)
        rows = [
            (name, "Bengali", out / f"{name}.image.png", out / f"{name}.labels.png",
             overlap, polygons, nonempty)
            for name, overlap, polygons, nonempty in inspected if nonempty
        ]
    else:
        if dataset.startswith("2013"):
            sources = []
        else:
            sources = [raw / dataset / name for name in ("images_test.rar", "gt_lines_test.rar")]
            for archive in sources:
                subprocess.run(["bsdtar", "-xf", str(archive.resolve()), "-C", str(out)], check=True)
        images = {p.name.lower(): p for p in out.rglob("*") if p.suffix.lower() in (".tif", ".bmp", ".tiff")}
        truth = {p.stem.lower(): p for p in out.rglob("*") if p.suffix.lower() == ".dat"
                 and "word" not in str(p.parent).lower()}
        if not images or images.keys() != truth.keys():
            raise ValueError("Images and line annotations do not match")
        expected = {"2009": 200, "2010": 100, "2013-train": 200, "2013-test": 150}[dataset]
        if len(images) != expected:
            raise ValueError(f"Expected {expected} distinct images, found {len(images)}")
        rows = [(Path(name).stem, "unverified", images[name], truth[name], "", "", "")
                for name in sorted(images)]
    out_manifest = out / "manifest.csv"
    with out_manifest.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("page", "language", "image", "annotation",
                         "reference_overlap_px", "polygons", "usable_labels"))
        writer.writerows(rows)
    checksums = {}
    for path in sources:
        with path.open("rb") as stream:
            checksums[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    (out / "sha256.json").write_text(json.dumps(checksums, indent=2) + "\n")
    print(f"{dataset}: {len(rows)} paired pages in {out_manifest}")


if __name__ == "__main__":
    main()
