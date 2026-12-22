# Reproduction audit

## Sources and scope

The complete 2017 chapter was read through the indexed proceedings copy (printed pp. 107–116, including Figs. 1–9 and references). The direct file fetch returned a login page. The chapter by Barun Biswas, Ujjwal Bhattacharya and Bidyut B. Chaudhuri spells the second author’s given name “Ujwal” on its title page. This project uses “Ujjwal”, the spelling used in his later publications. Section 4 gives 150 English/Greek and 50 Bengali pages, matching the official **training** release. The official benchmark comprises 150 other pages, split 50/50/50. The chapter supplies no page IDs or per-language counts beyond the two groups. Figure 6 compares the chapter’s reported **97.99% line FM** with values from the contest’s 150-page benchmark, including INMC 98.66%, NUS 98.41%, both GOLESTAN entries 98.28% and CUBS 97.45%. Matching page composition strongly supports the training-release inference. The exact author input remains unverified. [2017 chapter](https://ndl.ethernet.edu.et/bitstream/123456789/20883/1/160.pdf#page=118) · [Contest report](https://users.iit.demokritos.gr/~bgat/ICDAR_2013_Stamatopoulos.pdf)

Both ICDAR 2013 linked archive directories returned HTTP 404 from direct HTTPS requests. No equivalent official mirror was verified. ICDAR 2009 and ICFHR 2010 preserve the integer-labelled ink protocol and are independent validation cohorts. On those pages, official installers were archived and inspected as legacy Windows installers. Evaluation ran through an independently implemented metric on macOS ARM64. No claim of executable parity is made.

The 2024 publisher preview gives YOLO-predicted left endpoints followed by modified A* traversal. The ISI entry directs readers to the publication. The full training protocol, cost, weights, and complete implementation were unavailable. The separate A* experiment compares straight and ink-avoiding routes seeded by the same classical line centres. [Publisher preview](https://link.springer.com/chapter/10.1007/978-3-031-70546-5_24) · [ISI entry](https://digitalcommons.isical.ac.in/conf-articles/915/)

The 2022 OCR paper motivates separating foreground fidelity from recognition, and the binarisation paper motivates illumination and foreground-domain stress tests. Neither supports conclusions about line segmentation performance. [Deep OCR](https://doi.org/10.1145/3511807) · [Domain adaptation](https://doi.org/10.1145/3571600.3571614)

## Chapter-to-code mapping

| Chapter | Operation | Implementation | Local decision |
|---|---|---|---|
| §3.1 | Mean filter, cited 2014 binariser, tight ink crop | `binarize`, `foreground_crop` in `src/preprocess.py` | Exact binary inputs pass through. Grey inputs get 3×3 mean then Otsu. The 2014 binariser was not reconstructed. Gaussian adaptive threshold (51 px, C=12) is an ablation. |
| §3.2 | Estimate mean occupied-run height H and mean inter-run gap G in ten probes. Final width is 3(H+G). | `width_estimate` | Half-open, non-overlapping probes. Mean pools each observed run or inter-run gap equally. Empty probes contribute nothing. Zero observed gaps imply G=0. Round and clip to image width. |
| §3.3 | Build strip projections and drop short bands below H/3 temporarily | `projection_profiles`, `bands`, `strip_segmentation` | Interpret components of the projection image as per-strip positive runs. Recompute H on final strips, before filtering short bands. Retain a narrower final strip when needed. |
| §3.4 | Split tall bands at a central valley. Tall connected ink is cut. Overlapping separate components move intact. | `components`, `valley`, `split_band` | Use 8-connectivity, row sums, rounded midpoint of a minimum plateau in the central third, and pixel-majority assignment. For tall components cut at the valley and use majority for the remaining components. Equality at 2H triggers examination. Stop when a split is empty or its child does not shrink in height. |
| §3.5 | Associate right-side bands using shared components, then with greatest vertical overlap | `associate` | Use the largest shared page component by pixel area. Break ties by vertical overlap then earliest label. Search leftward until a strip has positive overlap. Multiple right-side bands can choose the same line. |
| §3.6 | Restore ignored small components to nearest line | `strip_segmentation` | Use vertical distance to a line band, preferring the same strip. If empty, consult the nearest occupied strip. Preserve foreground when the page has no viable initial bands. |
| §4 | Compute one-to-one DR, RA and FM | `overlap_table`, `evaluate` | Maximum-cardinality eligible matching on label IoU. Pooled FM = 2 × matches / (truth count + prediction count). |

The paper’s definitions use vertical runs in the **projection**, distinct from connected ink components. Caret-inserted lines are a qualitative failure described in §5. The current audit tests touch/overlap surrogates and does not identify caret insertions or annotate linguistic glyph features.

## Statistical protocol

- Native-resolution clean evaluation for the two binary benchmarks. The preregistration-equivalent here is the frozen configuration and absence of fitting or post-score parameter selection. Width multipliers 2 and 4 are sensitivity analyses around the published 3. The strongest observed variant remains exploratory.
- Forty-eight handwriting pages for robustness, with a 24-page seeded sample from each benchmark. The samples are reused across all 24 degradations. Keep the native binary image geometry for clean controls and robustness runs. An initial resampling pilot mixed foreground interpolation with the perturbation effects and was superseded. No page from these runs contributes independent evidence twice within an interval or contrast.
- Three severity levels for blur (pixels σ), fade (intensity-range contraction), illumination (peak intensity reduction), Gaussian noise (intensity σ), impulse noise (fraction), rotation (degrees), local skew (fraction of height) and bleed (opacity). Photometric transforms leave reference labels intact. Geometry transports labels by nearest-neighbour using the same warp on the same canvas. Clipping near margins is included. Impulse and Gaussian variants share random draws across severities. A separate spacing experiment deletes 25%, 50% or 75% of rows in verified blank intervals of at least four rows between disjoint reference line spans. It uses only pages with removable gaps. It preserves every labelled ink pixel, so findings apply to compressible gaps and do not cover touching or vertically overlapping pairs.
- Two thousand page bootstrap draws for pooled FM95 and paired FM95 differences. Ten thousand within-page random swaps for two-sided tests using mean page FM95 difference. P-values are unadjusted and exploratory. No multiple-comparison claim is made. Writer identifiers are unavailable, so resampling at writer level was infeasible.
- Partial intersection diagnostics count a line as fragmented or a prediction as merged when it shares >=10% of **both** masks with multiple counterparts. Severe many-to-one collapses can evade the diagnostic. Signed predicted-minus-reference counts and mean best IoU complement this count. The separate ink-envelope audit measures upper and lower row displacement in pixels on clean, IoU ≥ 0.75 matched regions and jointly occupied columns. It conditions on viable matches and measures foreground envelopes, not the placement of a divider through background.
- Runtime is segmentation-only wall time, single OpenCV thread per worker with several concurrent page workers. The peak RSS field is a cumulative worker high-water mark including scoring and dependencies, unsuitable as an isolated method memory figure. Timing can vary with host load and filesystem state.

## Reanalysis

`results/*-clean.csv`, `*-robust.csv` and `*-path.csv` preserve raw page rows. `metrics.json` records pooled scores, page means and confidence intervals at IoU 0.75, 0.90 and 0.95. `paired.json` records paired effects, intervals, relative changes and exploratory p-values. See [the execution log](execution-log.md) for the chronological run record.

The foreground ceiling experiment measures the fraction of each labelled line surviving binarisation. Any method that predicts only selected foreground is limited to an IoU no larger than this recall for that reference. On the 24 ICFHR 2010 stress pages, all 405 lines retained at least 95% of their pixels under 6° rotation and blur σ=3.2, while adaptive FM95 reached zero in both settings. Extra labelled background and grouping errors therefore matter even when nearly all reference ink survives. This bound does not distinguish those two sources. See `results/foreground-ceiling.csv` and `results/ink-envelope-displacement.csv`.

ALTO line rectangles are project-supplied geometry. A page-wide Otsu mask provides a reproducible foreground proxy within those rectangles. Pixels assigned to overlapping rectangles are cleared from the reference to avoid artificial multiple membership. All predictions are scored on the full page including any predicted non-reference ink. This proxy is sensitive to clipping, print artifacts and threshold choices. Its scores should be interpreted within the historical cohort.

### Observed results on the handwriting cohorts

| Finding | Observation |
|---|---|
| Fixed-width difference | ICDAR 2009 gained 5.19 FM95 points (page-bootstrap 95% CI 2.93–7.60). ICFHR 2010 gained 2.72 points (0.12–5.32). Same clean images and evaluator for both methods. |
| Shared-component votes | Removing the vote raised FM95 by 0.96 and 1.33 points, respectively. A continuation can connect across two locally split bands, so shared ink is an imperfect association signal. |
| Blank-gap compression | With 75% blank-gap removal, adaptive FM95 changed from 91.96% to 91.32% on 19 eligible ICDAR 2009 pages and from 94.07% to 96.05% on 15 eligible ICFHR 2010 pages. Restricting to globally empty interline gaps selects cleaner page geometry. |
| Candidate path refinement | On 24 ICFHR 2010 pages, straight-divider FM95 was 51.96%, A* FM95 was 59.07%, and adaptive-strip FM95 was 81.62%. A* minus straight was +7.11 points (95% CI 3.52–11.74). Both divider variants inherit missing or merged strip-derived seeds. |
| Score threshold under rotation | Adaptive FM fell from 81.62% to 0.00% at IoU 0.95 under 6° rotation on the ICFHR 2010 robustness sample. The same severity reached 28.06% at IoU 0.75. Ratio and severity units are documented in the configuration and figures. |

No association between observed errors and specific Bengali ascenders, descenders or vowel modifiers was measured. The available Bengali line reference is printed and provides line geometry without glyph-level labels.

On British Library Transkribus pages, adaptive FM was 21.17% at IoU 0.75 and 0.00% at IoU 0.95. Fixed strips obtained 20.86% and 0.00%. Fourteen of 801 ALTO line rectangles produced no usable thresholded ink. The reference audit records masks and ambiguous overlap per page. Poor transfer can involve layout, binarisation, connected characters and the proxy annotation geometry. The experiment does not assign the difference to a specific cause.

The single eligible REID2019 page, `279_2_a_28_0002`, had 20 usable reference line masks. The adaptive method predicted 26 groups and matched 8 at IoU 0.75 and 0 at IoU 0.95. These rows stay in `results/reid-clean-sample.csv`, outside the cohort summaries.

The external adaptive FM95 values lie 26.43 percentage points (ICDAR 2009) and 23.89 points (ICFHR 2010) below the chapter’s 97.99%. These are arithmetic offsets across different cohorts and support no same-partition reproduction error estimate.
