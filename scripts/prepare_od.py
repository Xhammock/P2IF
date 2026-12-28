"""Clean a grid-aligned OD table supplied by the data owner."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build(od, coords):
    dest = od["destination_id"]
    orig = od["origin_id"]
    lon_o, lat_o = (np.deg2rad(orig.map(coords[c]).to_numpy()) for c in ("lon", "lat"))
    lon_d, lat_d = (np.deg2rad(dest.map(coords[c]).to_numpy()) for c in ("lon", "lat"))
    if not np.isfinite(np.array([lon_o, lat_o, lon_d, lat_d])).all():
        raise ValueError("Every OD endpoint must have a finite WGS84 center")
    a = np.sin((lat_d - lat_o) / 2) ** 2 + np.cos(lat_o) * np.cos(lat_d) * np.sin(
        (lon_d - lon_o) / 2
    ) ** 2
    km = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    clean = od.loc[(orig != dest) & (km >= 1.0), ["destination_id", "origin_id", "flow"]]
    return clean.sort_values("flow", ascending=False).groupby("destination_id", sort=False).head(200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--od", required=True, type=Path, help="CSV: destination_id,origin_id,flow")
    parser.add_argument("--centers", required=True, type=Path, help="CSV: GWBH,lon,lat (WGS84)")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = build(pd.read_csv(args.od), pd.read_csv(args.centers).set_index("GWBH"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        result.to_csv(stream, index=False)
    print(f"Wrote {len(result):,} edges to {args.out}")


if __name__ == "__main__":
    main()
