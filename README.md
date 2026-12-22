# Independent document line segmentation study

Pratyush Mishra · Independent methodological reimplementation of Biswas, Bhattacharya and Chaudhuri (2017).

**[Try the live demo](https://devpratyushh.github.io/document-line-segmentation-reproduction/)** · [Read the two-page report](output/pdf/brief.pdf)

The chapter reported **97.99% line F-measure** on a collection whose stated composition matches the ICDAR 2013 training release. Both official 2013 download directories returned 404. The experiments here use two genuine older handwriting benchmarks and separately evaluate historical Bengali print with British Library line annotations. The published figure and the external scores describe different cohorts.

| Clean benchmark | Pages | Reference lines | Adaptive FM95 | Fixed-strip FM95 |
|---|---:|---:|---:|---:|
| ICDAR 2009 | 200 | 4,034 | 71.56% | 76.75% |
| ICFHR 2010 | 100 | 1,629 | 74.10% | 76.82% |
| BL Transkribus, Bengali print | 24 | 787 | 0.00% | 0.00% |

Adaptive FM on British Library print was 21.17% at IoU 0.75. Its ALTO-derived reference masks use a different annotation protocol. [Historical threshold figure](figures/historical-thresholds.pdf)

FM95 is the harmonic mean of segmentation detection rate and segmentation recognition accuracy using one-to-one ink IoU ≥ 0.95. [Method and reproduction audit](documentation/reproduction-audit.md) · [Dataset provenance](documentation/dataset-provenance.md) · [Two-page brief](output/pdf/brief.pdf)

## Install and run

Python 3.12, `curl`, `shasum`, and `bsdtar` with RAR support. Tectonic is only needed to rebuild the PDF. The tested host was Apple M5 arm64 with 16 GB RAM and CPU-only inference. Override the Python executable with `PYTHON=/path/to/python3.12`.

```sh
sh scripts/setup.sh
sh scripts/fetch_contests.sh
.venv/bin/python -m scripts.prepare 2009
.venv/bin/python -m scripts.prepare 2010
.venv/bin/python -m scripts.benchmark 2009 clean
.venv/bin/python -m scripts.benchmark 2010 clean
.venv/bin/python -m scripts.benchmark 2009 robust --pages 24
.venv/bin/python -m scripts.benchmark 2010 robust --pages 24
.venv/bin/python -m experiments.foreground_ceiling
.venv/bin/python -m experiments.spacing
.venv/bin/python -m experiments.envelopes
.venv/bin/python -m experiments.path_refinement
```

The 2009/2010 acquisition checks the organizers’ archives against recorded SHA-256 digests. Raw extracted images and integer labels stay in `data/processed/`. Resumable per-page JSON checkpoints are in `experiments/cache/`. The benchmark lets you set `--workers` for a smaller machine.

For the historical annotation audit and evaluation:

```sh
.venv/bin/python -m scripts.fetch_historical reid --pages 1
.venv/bin/python -m scripts.prepare reid
.venv/bin/python -m scripts.benchmark reid clean --pages 1 --workers 1
.venv/bin/python -m scripts.fetch_historical transkribus --pages 24
.venv/bin/python -m scripts.prepare transkribus
.venv/bin/python -m scripts.benchmark transkribus clean
.venv/bin/python -m scripts.benchmark transkribus robust --pages 24
```

The British Library commands use public archive ranges, validate each retrieved file’s ZIP CRC, and cache downloads under `data/raw/`. Selection draws across all XML files with explicit line records and uses seed 207710. Original images are resized to a long edge of 1,600 px for that experiment. Its annotation-derived masks and different document domain limit cross-cohort comparisons.

For future exact-split evaluation, place a legitimately obtained ICDAR 2013 partition’s images and paired raw **line** `.dat` annotations under `data/processed/2013-train/` or `data/processed/2013-test/`. Keep word labels in a separate directory. Run `scripts.prepare` and `scripts.benchmark ... clean` on the corresponding partition; verify the expected integer packing, membership and any language metadata against the organizer archive before comparing scores. The loader rejects mismatched counts, shapes and foreground coordinates.

```sh
.venv/bin/python -m scripts.analyze
.venv/bin/python -m scripts.verify
MPLCONFIGDIR=experiments/cache/mpl .venv/bin/python -m scripts.figures
MPLCONFIGDIR=experiments/cache/mpl .venv/bin/python -m scripts.brief_data
(cd paper && tectonic -X compile --outdir ../output/pdf brief.tex)
```

## Inspect an image

The [live demo](https://devpratyushh.github.io/document-line-segmentation-reproduction/) runs the Python implementation in the browser. Try the public-domain Bengali example or select a document image, change the segmentation algorithm, and apply a degradation. Images stay in the browser. The first run downloads Python and OpenCV. The included sample is British Library Transkribus page `14043_c_3_0003`. [Dataset record](https://doi.org/10.23636/506)

For local analysis:

```sh
.venv/bin/python -m scripts.segment_image path/to/page.png experiments/cache/first-page
.venv/bin/python -m demo.server
```

Open [the local demonstration](http://127.0.0.1:5000) while the server is running. The command-line tool saves the pixel label map in compressed NumPy format, binary input as PNG, and line bounding boxes, strips, profiles and candidate bounds as JSON. The demonstration runs the same algorithm on uploads and shows precomputed benchmark rows. No external service receives the image.

## Evidence and repository layout

- [src/](src/) contains preprocessing, profile segmentation, transforms and the independent evaluator. [tests/](tests/) checks pixel preservation, touching-line splitting, threshold-edge matching and annotation transforms.
- [configs/](configs/) records the fixed experiment settings. [scripts/](scripts/) contains acquisition, preparation, benchmarking, export and analysis.
- [results/](results/) contains raw per-document CSVs, pooled and macro scores, page-bootstrap intervals, paired effects and an integrity report.
- [figures/](figures/) contains SVG, PDF and PNG results. The local ICFHR 2010 page illustrations are excluded from version control because the archive supplies no explicit reuse licence.
- [documentation/](documentation/) contains the method mapping, audit and execution log. [paper/](paper/) contains the two-page LaTeX source and the numeric macros generated from the benchmark files.

The 2024 experiment uses a small A* divider refinement with strip-derived anchors because the full setup and model weights were unavailable. Pretrained neural comparisons and glyph-specific Bengali failure labels remain open. The separate spacing suite uses completely empty row intervals, and the envelope audit measures displacement only on overlapping columns in matched foreground regions.
