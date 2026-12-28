"""Reproduce the main dst200 downstream protocol on saved node embeddings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import Dataset, early_stopping, train
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "dst200"
CLASSES = np.array([2, 5, 6, 7, 9])
TASKS = ("house", "land", "vitality", "no-fallback", "day-share")


def load_inputs(args):
    if args.raw:
        frame = pd.read_csv(DATA / "weekday" / "features.csv")
        return frame.iloc[:, 0].to_numpy(dtype=np.int64), np.nan_to_num(
            frame.iloc[:, 1:980].to_numpy(dtype=np.float64)
        )
    with np.load(args.embeddings, allow_pickle=False) as data:
        return data["node_ids"].astype(np.int64), data[args.readout].astype(np.float64)


def make_tasks():
    root = DATA / "downstream"
    house = pd.read_csv(root / "house_price.csv")
    land = pd.read_csv(root / "land_use_sinolc.csv").query("landuse in @CLASSES")
    vital = pd.read_csv(root / "vitality_20231119_wgs84.csv")
    no_fallback = vital.copy()
    no_fallback.loc[no_fallback["GWBH"] == 176102, "total_people"] -= 1_446_043.0
    hourly = pd.read_csv(root / "hourly_20231119_wgs84.csv").set_index("GWBH")
    hours = hourly[[f"h{i:02d}" for i in range(24)]].to_numpy(dtype=float)
    day_share = pd.DataFrame(
        {"GWBH": hourly.index, "share": hours[:, 9:18].sum(axis=1) / hours.sum(axis=1).clip(min=1)}
    )
    return {
        "house": (house, "avgprice"),
        "land": (land, "landuse"),
        "vitality": (vital, "total_people"),
        "no-fallback": (no_fallback, "total_people"),
        "day-share": (day_share, "share"),
    }


def align(ids, x, frame, target):
    lookup = pd.Index(ids)
    rows = frame[frame["GWBH"].isin(lookup)]
    return x[lookup.get_indexer(rows["GWBH"])], rows[target].to_numpy()


def split(x, y, seed, classification):
    x_tv, x_te, y_tv, y_te = train_test_split(
        x, y, test_size=0.2, random_state=seed, stratify=y if classification else None
    )
    x_tr, x_va, y_tr, y_va = train_test_split(
        x_tv, y_tv, test_size=0.25, random_state=seed, stratify=y_tv if classification else None
    )
    return x_tr, x_va, x_te, y_tr, y_va, y_te


def score(task, x, y, seed, threads):
    xtr, xva, xte, ytr, yva, yte = split(x, y, seed, task == "land")
    params = {
        "num_leaves": 31, "learning_rate": 0.05, "feature_fraction": 0.9,
        "bagging_fraction": 0.8, "bagging_freq": 5, "verbosity": -1, "seed": seed,
        "num_threads": threads,
    }

    def predict(objective, train_y, valid_y, **extra):
        booster = train(
            {**params, "objective": objective, "metric": "rmse", **extra},
            Dataset(xtr, label=train_y),
            num_boost_round=500,
            valid_sets=[Dataset(xva, label=valid_y)],
            callbacks=[early_stopping(50, verbose=False)],
        )
        return booster.predict(xte)

    if task == "land":
        prob = predict(
            "multiclass", np.searchsorted(CLASSES, ytr), np.searchsorted(CLASSES, yva),
            metric="multi_logloss", num_class=len(CLASSES),
        )
        labels = CLASSES[prob.argmax(axis=1)]
        xfit, yfit = np.vstack([xtr, xva]), np.concatenate([ytr, yva])
        scaler = StandardScaler().fit(xfit)
        clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
        clf.fit(scaler.transform(xfit), yfit)
        linear = clf.predict(scaler.transform(xte))
        return {
            "accuracy": accuracy_score(yte, labels),
            "balanced_accuracy": balanced_accuracy_score(yte, labels),
            "macro_f1": f1_score(yte, labels, average="macro", zero_division=0),
            "linear_macro_f1": f1_score(yte, linear, average="macro", zero_division=0),
        }

    log_r2 = None
    if task == "day-share":
        pred = predict("regression", ytr, yva)
    else:
        pred_log = np.expm1(predict("regression", np.log1p(ytr), np.log1p(yva))).clip(min=0)
        if task == "house":
            pred = pred_log
        else:
            pred = predict("tweedie", ytr, yva, tweedie_variance_power=1.5).clip(min=0)
            log_r2 = r2_score(np.log1p(yte), np.log1p(pred_log))
    result = {
        "r2": r2_score(yte, pred),
        "rmse": np.sqrt(mean_squared_error(yte, pred)),
        "mae": mean_absolute_error(yte, pred),
        "spearman": spearmanr(yte, pred).statistic,
    }
    if log_r2 is not None:
        result["log_r2"] = log_r2
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--embeddings", type=Path)
    source.add_argument("--raw", action="store_true", help="Use the historical positional raw-feature baseline")
    parser.add_argument("--readout", default="h_fused")
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    parser.add_argument("--seeds", type=int, nargs="+", default=range(42, 47))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "results/evaluation")
    args = parser.parse_args()
    ids, h = load_inputs(args)
    rows = []
    for task, (frame, target) in make_tasks().items():
        if task not in args.tasks:
            continue
        x, y = align(ids, h, frame, target)
        print(f"{task}: {len(y)} aligned grid cells", flush=True)
        for seed in args.seeds:
            rows.extend(
                {"task": task, "seed": seed, "metric": key, "value": value}
                for key, value in score(task, x, y, seed, args.threads).items()
            )
    folds = pd.DataFrame(rows)
    summary = folds.groupby(["task", "metric"])["value"].agg(["mean", "std"]).reset_index()
    args.out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.out / "folds.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
