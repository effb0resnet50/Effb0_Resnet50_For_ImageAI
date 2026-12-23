# Changelog

## 2.0.0 (December 2026)

Final run of the paper; final evaluation on 20–21 December 2026.

Added, as requested in review:

- **K6c**: K6 with a constant gate (v = 0), with the same calibrated logits, scale, bias and threshold rule. K6 is compared with K6c directly (paired bootstrap, McNemar, DeLong). K6c is not a candidate for K* and not part of the Holm correction.
- **Same-architecture controls for the learned fusion methods**: K3 and K4 fitted on two EfficientNet-B0 or two ResNet-50 networks of different seeds (no new network is trained), and K5 trained end to end on two branches of one architecture (new training runs; settings `K5_SAME_ARCH` and `K5_SAME_PROTOCOLS`).
- **P2b**: a second held-out-generator split of the same design as P2 (settings `RUN_P2B` and `P2B_TRAIN_GENERATORS`).
- **Statistics**: the bootstrap of ΔBA is paired (the same resampled test images for both methods and all seeds). The results also report its two-sided p value, whether the whole 95% CI lies above the prespecified margin (0.5 points in P1, 2 points in P2), and the BA difference between the mixed-architecture pair and each same-architecture pair, with its 95% CI. New tables: `table5b_pair_deltas_*.csv` and `table9_k6_gate_*.csv`.

Changed:

- English names: the settings and helpers are `USE_GOOGLE_DRIVE`, `RESTORE_FROM_ZIP`, `SESSION_HOURS`, `UPLOAD_FROM_COMPUTER` and `PARALLEL_TRAINING`. Progress files are named `fbaigi_progress_*.zip`; those of the first run (`fbaigi_tien_do_*.zip`) are still accepted.
- A training run counts as finished only when both `done.json` and `best.pt` exist; otherwise it is trained again.
- Results written by version 1 are not reused: every protocol is evaluated again with the version-2 analysis (`analysis_version` "2" in `results.json`).

## 1.0.0 (November 2026)

- First run (24 November 2026), with an analysis update on 3–4 December 2026: EfficientNet-B0, ResNet-50 and the fusion methods K1–K6 in P1 and P2 (20 training runs).
