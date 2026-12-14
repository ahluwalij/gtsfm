# Zhu 2018 motion averaging (PR #1189, commit 71f95a5ae2) versus the 2022 derivative

This table compares the Zhu 2018 baseline from borglab/gtsfm PR #1189 with Suhan's 2022 derivative on gerrard-hall-100 and palace-fine-arts-281. All methods shared the same front end (CPU SIFT, exhaustive matching, and COLMAP verification), and pose AUC was measured against dataset ground-truth poses after final bundle adjustment. Wall times are only indicative because the shared 16-thread rig was under heavy load (load average roughly 20 to 45).

| Scene | Method | AUC@1 | AUC@5 | AUC@10 | Runtime | Cameras registered | Points |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gerrard-hall-100 | Zhu 2018, PR code before fixes (91aef77e, max-cameras 25) [a] | 0.496 | 0.879 | 0.929 | 1h22m | 100/100 | 63,022 |
| gerrard-hall-100 | Zhu 2018, with fixes (71f95a5ae2) [a] | 0.722 | 0.940 | 0.970 | 2h06m | 100/100 | 69,796 |
| gerrard-hall-100 | Suhan 2022 derivative | pending | pending | pending | pending | pending | pending |
| gerrard-hall-100 | GTSfM default averager, for reference [a] | 0.050 | 0.504 | 0.742 | about 13m | 100/100 | 61,503 |
| palace-fine-arts-281 | Zhu 2018, with fixes, halo cap 0.5 (71f95a5ae2) [a][b] | 0.141 | 0.794 | 0.896 | 4h16m | 281/281 | 154,009 |
| palace-fine-arts-281 | Zhu 2018, with fixes, uncapped (71f95a5ae2) [c] | 0.141 | 0.794 | 0.896 | 1h02m | 281/281 | 154,009 |
| palace-fine-arts-281 | Suhan 2022 derivative | pending | pending | pending | pending | pending | pending |
| palace-fine-arts-281 | GTSfM default averager, for reference [a][d] | 0.138 | 0.783 | 0.887 | 1h13m | 281/281 | 265,073 |

[a] The source is the PR #1189 final benchmark report dated 2026-12-10 23:25 PT. Each run directory contains `metrics.json` (`zhu1189-runs/v2-gerrard-zhu`, `gerrard-zhu2018-c25`, `v2-gerrard-default`, `palace-zhu`, `palace-default`). Palace used `--min-pair-inliers 600` (13,223 verified pairs).

[b] This run used `--max-cameras 100 --max-halo-ratio 0.5`. Partitioning took 20s, local reconstruction 3h19m, averaging 3m, and triangulation and final BA 49m. The halo cap may not be the best case for Zhu.

[c] Same settings without `--max-halo-ratio`, run on 2026-12-14 (run directory `zhu1189-runs/palace-zhu-uncapped`, `metrics.json`). Stage times: partitioning 2s, local reconstruction 50m, averaging 33s, triangulation and final BA 6m. The rig was nearly idle for this run, while the Dec 10 runs were under heavy load, so its wall time is not comparable to theirs.

[d] This run used `--no-default-all-tracks` (per-camera track subset) because the all-tracks run ran out of memory. Its point count is not comparable to Zhu's.

Suhan 2022 rows stay pending until his numbers are supplied.

## Verdict on #1189

Keep draft: on gerrard-hall-100 Zhu with fixes reaches AUC@5 0.940 against 0.504 for the default averager, all 100 cameras registered.\
On palace-fine-arts-281 it only roughly ties the default (AUC@5 0.794 against 0.783), with or without the halo cap, at about 3.5x the runtime with the halo cap; the 2022 numbers are still pending.
