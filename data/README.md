---
title: P2IF-dst200 data dictionary
created: 2026-12-28
author: AI-assisted
last_updated: 2026-12-28
updated_by: AI-assisted
status: active
---

# Model-ready data

The study graph has 3,395 500 m grid cells. `GWBH` is the grid identifier. Keep the order in [`dst200/weekday/Spatial_Adjacency/adjacency_ids.txt`](dst200/weekday/Spatial_Adjacency/adjacency_ids.txt); the feature rows and spatial adjacency matrix follow that order. Downstream targets are joined by grid identifier, not by row number. The small legacy files outside `data/dst200/` are demonstration inputs and are not used in the experiments below.

## Training inputs

`python scripts/unpack_data.py` reconstructs the following original CSVs under `data/dst200/` from ordered gzip parts in [`dst200/bundles/`](dst200/bundles/). The script checks SHA-256 against the [manifest](dst200/bundles/manifest.json) and will not replace a different existing CSV.

- `weekday/features.csv`: grid-level POI, resident and visitor profiles, and street-view embeddings. The reference loader uses the original positional 979-column slice after `GWBH`; see the [exact feature convention](../docs/METHODS.md#exact-feature-convention).
- `weekday/Spatial_Adjacency/adjacency_matrix.csv`: square grid adjacency with a row identifier in the first column.
- `weekday/OD_Aajacency/od_202412_clean_d1km_dst200.csv`: December 2024 aggregate flow in `destination_id,origin_id,flow` order. The historical directory spelling is retained for compatibility. The loader stores destination first; the attention layer reverses the internal graph to aggregate from origins into destinations.

The OD input starts from double-end grid-overlap allocation of aggregate flows. Cleaning removes self-loops and edges with grid-center Haversine distance under 1 km, then keeps at most 200 strongest remaining incoming origins per destination. The resulting graph has 651,528 directed edges and 3,387 destinations with incoming edges. `scripts/prepare_od.py` reproduces the cleaning and clipping given the grid-aligned aggregate OD table and a WGS84 center CSV (`GWBH,lon,lat`). The unfiltered source and individual-level records are not included.

## Downstream targets

All targets are model-ready CSVs in [`dst200/downstream/`](dst200/downstream/).

- `house_price.csv`: `avgprice` per grid cell.
- `land_use_sinolc.csv`: five modeled SinoLC classes, codes 2 (tree), 5 (cropland), 6 (built-up), 7 (barren), and 9 (water).
- `vitality_20231119_wgs84.csv`: November 19, 2023 total people counts per grid. The source 100 m cell centers were converted from GCJ-02 to WGS84 before matching to the 500 m polygons and aggregating.
- `hourly_20231119_wgs84.csv`: grid totals by hour, `h00`–`h23`, from the same corrected aggregation. The daytime target is hours 09:00 through 17:59 inclusive divided by the full-day total.

The full vitality CSV is unchanged. The evaluation sensitivity variant subtracts one recorded fallback source contribution (1,446,043 counts) from grid 176102. It does not drop the grid or alter the hourly daytime-share target.
