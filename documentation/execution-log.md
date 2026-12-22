# Execution log

Local run on 22 December 2026. Apple M5 MacBook Air, 10 CPU cores, 8 GPU cores, 16 GB unified memory and 87 GiB initially free. CPU-only execution, arm64, Python 3.12 and the pinned packages in `requirements.txt`.

| Local time | Checkpoint |
|---|---|
| 11:43 | Read task and 2017 chapter, checked host resources and organizer archive endpoints. |
| 11:44 | ICDAR 2013 training and benchmark links returned 404. Isolated Python dependencies installed from PyPI. |
| 11:45–47 | Retrieved ICDAR 2009 and ICFHR 2010 organizer archives. Verified little-endian 32-bit integer masks against matching TIFF ink. Started REID2019 download. |
| 11:48 | First genuine scored document, ICFHR 2010 page 301. Adaptive: 0/20 at IoU 0.95, 13 predictions. Fixed: 3/20, 18 predictions. |
| 11:48–49 | Completed both full clean handwriting runs and both 24-page perturbation suites. Retained unexpected width and association effects. |
| 11:50 | Completed conceptual straight-divider versus A* experiment on the same deterministic ICFHR 2010 sample. Tested demo upload and real result rendering via the Flask test client. |
| 11:52–54 | Identified a resampling confound in the initial robustness pilot. Moved pilot rows to the ignored cache and repeated robustness and A* at native resolution. The first PAGE XML inspection found region-only records. Started auditing the full REID2019 archive and the companion ALTO release. |
| 11:55–57 | Recompiled and rendered the brief, verified the loopback upload, audited 81 REID2019 XML members, and ran foreground-retention, blank-gap and ink-envelope experiments. |
| 11:59–12:01 | Validated the 24-page Transkribus sample and scored the one eligible REID2019 case. Reconciled 13,640 cohort rows from 324 unique pages, with the REID2019 case stored separately. Compiled and rendered the final two-page brief. |
| 12:01 | Stopped the redundant bulk REID2019 transfer after the selective member audit located and verified the only eligible image. Removed incomplete bulk-download scratch files and kept the validated members and subset archive. |
