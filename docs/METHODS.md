---
title: P2IF-dst200 method and evaluation
created: 2026-12-28
author: AI-assisted
last_updated: 2026-12-28
updated_by: AI-assisted
status: active
---

# P2IF-dst200 method and evaluation

## Architecture

The spatial branch uses a two-layer, four-head GAT. The OD branch uses four query projections of the destination's local features; keys and values come from the origin's resident-profile input block. For each attention head, a learned edge bias and a direct linear term use standardized `log1p(flow)`. Softmax is over incoming origins for each destination. The OD branch output is combined with the spatial embedding and passed through layer normalization and a residual feed-forward network.

The local skip MLP encodes the node's input without graph aggregation. A learned per-dimension sigmoid gate takes the graph output and the local vector, multiplies the local vector elementwise, and adds it to the graph output. The resulting 256-dimensional `h_fused` is the downstream readout. See [`PopulationPlaceInteraction`](../model/layers/od_cross_attention.py) and [`UrbanModelAug`](../model/nets/model_aug.py).

## Exact feature convention

The original CSV contains 981 feature columns after the grid ID. The trained configuration reads the first 979 in position order, in blocks of 155, 28, 28 and 768, rather than selecting columns by name. Consequently the third block starts with the final resident-profile column, and the final block starts with two visitor columns followed by `embedding_0` through `embedding_765`; `embedding_766` and `embedding_767` are unused. The packaged data preserves that slice so the released configuration reproduces the reported experiment. Selecting strictly by modality names would change the experiment and requires retraining and reevaluation.

## Training

Two forwards use independent network dropout. Explicit feature dropping, edge dropping and additive noise are disabled in the main configuration. The contrastive projection uses `h_fused`; the negative mask excludes spatial-neighbor pairs and OD-linked pairs. The loss also includes flow ranking on the OD readout and projection, OD decorrelation, and a training-only reconstruction loss. The decoder reconstructs standardized input features with MSE weighted 0.7 on the first 211 entries and 0.3 on the final 768. Its total loss weight is 1.5. The training seed is 42 and the configuration uses cosine learning-rate decay and early stopping.

The matched configurations in [`config/ablation_dst200/`](../config/ablation_dst200/) retain the same OD graph. `W/o-Res` uses full origin features for K/V; `W/o-Inc` disables the incoming-profile input block; `W/o-Interaction` merges the destination queries into a single fused query; `W/o-CL` retains contrastive learning but disables the neighbor-based negative mask. The short names are historical labels, not removals of the entire corresponding subsystem.

## Downstream evaluation

The protocol is transductive: unsupervised embeddings use all study nodes, but downstream labels are split separately using seeds 42–46. Each seed holds out 20% for testing and sets aside 25% of the remaining 80% for validation (64/16/20 overall). Land use is stratified. LightGBM selects the iteration using only the validation set, then predicts the test set. The balanced logistic regression probe uses the training-plus-validation labels and fits standardization on that same portion. Reference dispersion is sample standard deviation across splits.

House prices are trained on `log1p(price)` and scored after inverse transformation. Land-use accuracy and tree macro-F1 come from multiclass LightGBM, with balanced logistic regression macro-F1 reported separately. Vitality is reported as raw-scale Tweedie R² (variance power 1.5) and as log-scale R² of a separate log-target regression. The fallback-subtracted vitality series is a sensitivity check, not a replacement for the full series. Daytime share is reported on its original proportion scale.

Random-split results are not geographic extrapolation estimates; the separate spatial-block reference table reports that setting. Do not mix the corrected WGS84 targets with pre-correction figures, or interpret same-period 2024 arrival diagnostics as temporally held-out results.
