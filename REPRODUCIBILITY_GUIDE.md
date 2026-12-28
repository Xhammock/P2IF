---
title: P2IF-dst200 reproduction guide
created: 2026-12-28
author: AI-assisted
last_updated: 2026-12-28
updated_by: AI-assisted
status: active
---

# Reproducibility guide

This guide covers the `dst200 + GatedSkip + R1.5` revision. Follow the [environment and run commands](README.md#environment) in the README and the [data dictionary](data/README.md) for unpacking. The [method and evaluation protocol](docs/METHODS.md) explains the split and metric definitions.

- **Main results:** evaluate the supplied `results/reference/dst200_h_fused.npz` with `task/evaluate_dst200.py`. For a quick run, append `--tasks house --seeds 42`. Use `--out` to keep different evaluations separate.
- **Raw-feature baseline:** unpack the data and run `python task/evaluate_dst200.py --raw --out results/evaluation/raw`.
- **Model retraining and ablations:** train from the main configuration or a matching `config/ablation_dst200/` configuration. Then evaluate each run's `best_embeddings.npz` separately. The training output supplies a loss curve and a snapshot of the config.
- **Archived comparisons:** `results/reference/` contains aggregate scores, per-split scores, paired tests, spatial-block evaluation and representation diagnostics. It does not contain model checkpoints or raw sources for every comparator. The runnable evaluation command targets the main downstream protocol, not every archived analysis.

The reference tables may contain auxiliary 2024 arrival scores and variants using other OD inputs. Keep these separate from the four main downstream tasks when comparing or reporting results.

On the Windows CPU verification run, the LightGBM headline metrics matched the reference for each of the five splits. The balanced linear probe was sensitive to BLAS threading: the mean macro-F1 ranged from 0.677 to 0.683 with 1, 2, 4 and 8 BLAS threads (reference: 0.680). Keep the archived scores and locally recomputed scores distinct.
