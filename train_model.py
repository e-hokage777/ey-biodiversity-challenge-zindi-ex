import gc
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.spatial import cKDTree
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


SEED = 2026
DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)
SUBMISSION_DIR = Path("submissions")
SUBMISSION_DIR.mkdir(exist_ok=True)


CLIMATE_VARS = [
    "aet",
    "def",
    "pdsi",
    "pet",
    "ppt",
    "q",
    "soil",
    "srad",
    "swe",
    "tmax",
    "tmin",
    "vap",
    "vpd",
    "ws",
]


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def optimize_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    best_thr, best_score = 0.5, -1.0
    for thr in np.linspace(0.05, 0.95, 901):
        score = f1_score(y_true, proba >= thr)
        if score > best_score:
            best_thr, best_score = float(thr), float(score)
    return best_thr, best_score


def add_geo_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    lat = out["Latitude"].astype(float)
    lon = out["Longitude"].astype(float)
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)

    out["lat"] = lat
    out["lon"] = lon
    out["lat_abs"] = np.abs(lat)
    out["lat2"] = lat**2
    out["lon2"] = lon**2
    out["lat_lon"] = lat * lon
    out["sin_lat"] = np.sin(lat_rad)
    out["cos_lat"] = np.cos(lat_rad)
    out["sin_lon"] = np.sin(lon_rad)
    out["cos_lon"] = np.cos(lon_rad)

    # A few hand-built anchors covering the southeastern Australia extent.
    anchors = {
        "sydney": (-33.8688, 151.2093),
        "melbourne": (-37.8136, 144.9631),
        "canberra": (-35.2809, 149.1300),
        "albury": (-36.0737, 146.9135),
        "gippsland": (-38.1900, 147.0600),
        "blue_mountains": (-33.7000, 150.3000),
        "victoria_highlands": (-37.0000, 145.8000),
    }
    for name, (alat, alon) in anchors.items():
        out[f"dist_{name}"] = haversine_km(lat, lon, alat, alon)
    return out


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def build_climate_cache() -> pd.DataFrame:
    cache_path = OUTPUT_DIR / "climate_grid_features_v2.pkl"
    if cache_path.exists():
        return pd.read_pickle(cache_path)

    usecols = ["time", "lat", "lon"] + CLIMATE_VARS
    dtypes = {col: "float32" for col in ["lat", "lon"] + CLIMATE_VARS}
    climate = pd.read_csv(DATA_DIR / "features_dataset.csv", usecols=usecols, dtype=dtypes)
    climate["time"] = pd.to_datetime(climate["time"])
    climate["month"] = climate["time"].dt.month.astype("int8")
    climate["year"] = climate["time"].dt.year.astype("int16")
    climate["season"] = ((climate["month"] % 12) // 3).astype("int8")

    pieces = []
    base_agg = climate.groupby(["lat", "lon"], sort=False)[CLIMATE_VARS].agg(
        ["mean", "std", "min", "max", "median"]
    )
    base_agg.columns = [f"{var}_{stat}" for var, stat in base_agg.columns]
    pieces.append(base_agg)

    for season in range(4):
        part = climate.loc[climate["season"] == season].groupby(["lat", "lon"], sort=False)[CLIMATE_VARS].agg(
            ["mean", "std", "min", "max"]
        )
        part.columns = [f"{var}_season{season}_{stat}" for var, stat in part.columns]
        pieces.append(part)

    for month in sorted(climate["month"].unique()):
        part = climate.loc[climate["month"] == month].groupby(["lat", "lon"], sort=False)[CLIMATE_VARS].agg(
            ["mean", "std", "min", "max"]
        )
        part.columns = [f"{var}_m{int(month):02d}_{stat}" for var, stat in part.columns]
        pieces.append(part)

    for year in sorted(climate["year"].unique()):
        part = climate.loc[climate["year"] == year].groupby(["lat", "lon"], sort=False)[CLIMATE_VARS].agg(
            ["mean", "std", "min", "max"]
        )
        part.columns = [f"{var}_y{int(year)}_{stat}" for var, stat in part.columns]
        pieces.append(part)

    warm_months = [10, 11, 12, 1, 2, 3]
    cool_months = [4, 5, 6, 7, 8, 9]
    for name, months in [("warm", warm_months), ("cool", cool_months)]:
        part = climate.loc[climate["month"].isin(months)].groupby(["lat", "lon"], sort=False)[CLIMATE_VARS].agg(
            ["mean", "std", "min", "max"]
        )
        part.columns = [f"{var}_{name}_{stat}" for var, stat in part.columns]
        pieces.append(part)

    # Rolling summaries preserve short-term climate context without keeping all
    # monthly rows. They are calculated per grid cell on the chronological series.
    climate = climate.sort_values(["lat", "lon", "time"])
    indexed = climate.set_index(["lat", "lon", "time"])
    for window in [3, 6, 12]:
        rolled = (
            indexed.groupby(level=[0, 1])[CLIMATE_VARS]
            .rolling(window=window, min_periods=2)
            .mean()
            .groupby(level=[0, 1])
            .agg(["mean", "std", "min", "max"])
        )
        rolled.columns = [f"{var}_roll{window}_{stat}" for var, stat in rolled.columns]
        pieces.append(rolled)

    # Simple temporal shape features: first/last year shift and average monthly
    # slope. These help tree models separate stable habitat from changing climate.
    year_means = climate.groupby(["lat", "lon", "year"], sort=False)[CLIMATE_VARS].mean().unstack("year")
    years = sorted(climate["year"].unique())
    if len(years) >= 2:
        year_delta = pd.DataFrame(index=year_means.index)
        for var in CLIMATE_VARS:
            year_delta[f"{var}_year_delta"] = year_means[(var, years[-1])] - year_means[(var, years[0])]
        pieces.append(year_delta)

    month_num = (climate["year"].astype("int16") - climate["year"].min()) * 12 + climate["month"].astype("int8")
    climate["month_num"] = month_num.astype("float32")
    t_centered = climate["month_num"] - climate["month_num"].mean()
    t_var = float((t_centered**2).mean())
    slope_df = pd.DataFrame(index=base_agg.index)
    for var in CLIMATE_VARS:
        climate[f"{var}_tx"] = climate[var] * t_centered
        cov = climate.groupby(["lat", "lon"], sort=False)[f"{var}_tx"].mean()
        slope_df[f"{var}_slope"] = cov / t_var
    pieces.append(slope_df)

    # Derived biologically meaningful climate dynamics.
    derived = pd.DataFrame(index=base_agg.index)
    grouped = climate.groupby(["lat", "lon"], sort=False)
    derived["temp_range_mean"] = grouped.apply(lambda g: (g["tmax"] - g["tmin"]).mean(), include_groups=False)
    derived["temp_range_max"] = grouped.apply(lambda g: (g["tmax"] - g["tmin"]).max(), include_groups=False)
    derived["water_balance_mean"] = grouped.apply(lambda g: (g["ppt"] - g["pet"]).mean(), include_groups=False)
    derived["water_balance_min"] = grouped.apply(lambda g: (g["ppt"] - g["pet"]).min(), include_groups=False)
    derived["dry_months_mean"] = grouped.apply(lambda g: (g["ppt"] < g["pet"]).mean(), include_groups=False)
    derived["hot_months_mean"] = grouped.apply(lambda g: (g["tmax"] >= 30).mean(), include_groups=False)
    derived["cold_months_mean"] = grouped.apply(lambda g: (g["tmin"] <= 5).mean(), include_groups=False)
    pieces.append(derived)

    last = climate.loc[climate["time"] == climate["time"].max()].set_index(["lat", "lon"])[CLIMATE_VARS]
    last.columns = [f"{c}_last" for c in last.columns]
    pieces.append(last)

    first = climate.loc[climate["time"] == climate["time"].min()].set_index(["lat", "lon"])[CLIMATE_VARS]
    first.columns = [f"{c}_first" for c in first.columns]
    trend = last.join(first)
    for var in CLIMATE_VARS:
        trend[f"{var}_delta"] = trend[f"{var}_last"] - trend[f"{var}_first"]
    pieces.append(trend[[f"{var}_delta" for var in CLIMATE_VARS]])

    grid = pd.concat(pieces, axis=1).reset_index()
    grid = grid.replace([np.inf, -np.inf], np.nan).fillna(0)
    for col in grid.columns:
        if col not in {"lat", "lon"}:
            grid[col] = grid[col].astype("float32")
    grid.to_pickle(cache_path)
    del climate
    gc.collect()
    return grid


def attach_nearest_climate(points: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    tree = cKDTree(grid[["lat", "lon"]].to_numpy())
    dist, idx = tree.query(points[["Latitude", "Longitude"]].to_numpy(), k=1)
    matched = grid.iloc[idx].reset_index(drop=True).copy()
    matched = matched.add_prefix("clim_")
    matched["clim_grid_dist"] = dist.astype("float32")
    return pd.concat([points.reset_index(drop=True), matched], axis=1)


def make_spatial_oof_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_coords = train_df[["Latitude", "Longitude"]].to_numpy()
    test_coords = test_df[["Latitude", "Longitude"]].to_numpy()
    feature_cols = []

    tr_spatial = pd.DataFrame(index=train_df.index)
    te_spatial = pd.DataFrame(index=test_df.index)

    # Label-density features. For training rows these are out-of-fold, so the
    # validation row's own target is never used to create its features.
    for k in [3, 5, 9, 15, 25, 41, 65, 101]:
        name = f"knn_label_mean_{k}"
        tr_spatial[name] = 0.0
        te_vals = []
        for fit_idx, val_idx in splits:
            tree = cKDTree(train_coords[fit_idx])
            kk = min(k, len(fit_idx))
            dist, nn = tree.query(train_coords[val_idx], k=kk)
            if kk == 1:
                nn = nn[:, None]
            tr_spatial.loc[val_idx, name] = y[fit_idx][nn].mean(axis=1)
        tree = cKDTree(train_coords)
        kk = min(k, len(train_coords))
        dist, nn = tree.query(test_coords, k=kk)
        if kk == 1:
            nn = nn[:, None]
        te_spatial[name] = y[nn].mean(axis=1)
        te_vals.append(name)
        feature_cols.append(name)

    # Distance to nearest positives/negatives and local class balance.
    for cls in [0, 1]:
        name = f"dist_nearest_class_{cls}"
        tr_spatial[name] = 0.0
        cls_coords_full = train_coords[y == cls]
        te_spatial[name] = cKDTree(cls_coords_full).query(test_coords, k=1)[0]
        for fit_idx, val_idx in splits:
            cls_coords = train_coords[fit_idx][y[fit_idx] == cls]
            tr_spatial.loc[val_idx, name] = cKDTree(cls_coords).query(train_coords[val_idx], k=1)[0]
        feature_cols.append(name)

    for k in [5, 15, 31]:
        name = f"knn_distance_mean_{k}"
        tree = cKDTree(train_coords)
        dist, _ = tree.query(test_coords, k=min(k, len(train_coords)))
        te_spatial[name] = np.mean(dist, axis=1)
        tr_spatial[name] = 0.0
        for fit_idx, val_idx in splits:
            tree = cKDTree(train_coords[fit_idx])
            dist, _ = tree.query(train_coords[val_idx], k=min(k, len(fit_idx)))
            tr_spatial.loc[val_idx, name] = np.mean(dist, axis=1)
        feature_cols.append(name)

    return tr_spatial[feature_cols], te_spatial[feature_cols]


def build_features() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, pd.Series]:
    train = pd.read_csv(DATA_DIR / "Training_Data.csv")
    test = pd.read_csv(DATA_DIR / "Test.csv")
    y = train["Occurrence Status"].astype(int).to_numpy()
    test_ids = test["ID"].copy()

    grid = build_climate_cache()
    train_base = attach_nearest_climate(train.drop(columns=["Occurrence Status"]), grid)
    test_base = attach_nearest_climate(test, grid)

    train_base = add_geo_features(train_base)
    test_base = add_geo_features(test_base)

    split_seed = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(split_seed.split(train_base, y))
    tr_spatial, te_spatial = make_spatial_oof_features(train, test, y, splits)

    train_feat = pd.concat([train_base, tr_spatial], axis=1)
    test_feat = pd.concat([test_base, te_spatial], axis=1)

    drop_cols = ["ID"]
    train_feat = train_feat.drop(columns=drop_cols)
    test_feat = test_feat.drop(columns=drop_cols)

    train_feat.columns = train_feat.columns.str.replace(r"[^A-Za-z0-9_]+", "_", regex=True)
    test_feat.columns = test_feat.columns.str.replace(r"[^A-Za-z0-9_]+", "_", regex=True)
    return train_feat, test_feat, y, test_ids


def fit_predict_model(name: str, model_factory, X: pd.DataFrame, y: np.ndarray, X_test: pd.DataFrame):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X), dtype="float64")
    test_pred = np.zeros(len(X_test), dtype="float64")
    scores = []

    for fold, (fit_idx, val_idx) in enumerate(cv.split(X, y), 1):
        model = model_factory(fold)
        model.fit(X.iloc[fit_idx], y[fit_idx])
        val_pred = model.predict_proba(X.iloc[val_idx])[:, 1]
        oof[val_idx] = val_pred
        test_pred += model.predict_proba(X_test)[:, 1] / cv.get_n_splits()
        thr, score = optimize_threshold(y[val_idx], val_pred)
        scores.append(score)
        print(f"{name} fold {fold:02d}: best_f1={score:.5f} thr={thr:.3f}")

    thr, score = optimize_threshold(y, oof)
    print(f"{name} OOF: f1={score:.5f} thr={thr:.3f}; fold_mean={np.mean(scores):.5f}", flush=True)
    return oof, test_pred, {"name": name, "oof_f1": score, "threshold": thr, "fold_mean": float(np.mean(scores))}


def main() -> None:
    seed_everything()
    X, X_test, y, test_ids = build_features()
    print(f"Feature matrix: train={X.shape}, test={X_test.shape}, positives={y.mean():.4f}")

    xgb_params = dict(
        n_estimators=550,
        max_depth=3,
        learning_rate=0.025,
        subsample=0.86,
        colsample_bytree=0.78,
        min_child_weight=4,
        reg_alpha=0.05,
        reg_lambda=2.2,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
    )

    models = [
        (
            "catboost",
            lambda fold: CatBoostClassifier(
                iterations=800,
                depth=5,
                learning_rate=0.025,
                l2_leaf_reg=8.0,
                loss_function="Logloss",
                eval_metric="F1",
                random_seed=SEED + fold,
                verbose=False,
                allow_writing_files=False,
                thread_count=-1,
            ),
        ),
        ("xgboost", lambda fold: XGBClassifier(**{**xgb_params, "random_state": SEED + fold})),
        (
            "extra_trees",
            lambda fold: ExtraTreesClassifier(
                n_estimators=650,
                max_features=0.55,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=SEED + fold,
                n_jobs=-1,
            ),
        ),
    ]

    all_oof = []
    all_test = []
    reports = []
    for name, factory in models:
        oof, pred, report = fit_predict_model(name, factory, X, y, X_test)
        all_oof.append(oof)
        all_test.append(pred)
        reports.append(report)

    # A probability-space KNN is a strong spatial smoother for this challenge.
    scaler = StandardScaler()
    coord_cols = ["Latitude", "Longitude", "lat", "lon", "clim_lat", "clim_lon"]
    knn_cols = [c for c in coord_cols if c in X.columns]
    X_knn = scaler.fit_transform(X[knn_cols])
    X_test_knn = scaler.transform(X_test[knn_cols])
    knn_oof = np.zeros(len(X))
    knn_test = np.zeros(len(X_test))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fit_idx, val_idx in cv.split(X_knn, y):
        knn = KNeighborsClassifier(n_neighbors=21, weights="distance", p=1)
        knn.fit(X_knn[fit_idx], y[fit_idx])
        knn_oof[val_idx] = knn.predict_proba(X_knn[val_idx])[:, 1]
        knn_test += knn.predict_proba(X_test_knn)[:, 1] / cv.get_n_splits()
    thr, score = optimize_threshold(y, knn_oof)
    reports.append({"name": "coord_knn", "oof_f1": score, "threshold": thr})
    all_oof.append(knn_oof)
    all_test.append(knn_test)
    print(f"coord_knn OOF: f1={score:.5f} thr={thr:.3f}")

    oof_stack = np.vstack(all_oof)
    test_stack = np.vstack(all_test)

    best = {"score": -1.0, "weights": None, "threshold": None}
    rng = np.random.default_rng(SEED)
    candidates = [np.ones(len(all_oof)) / len(all_oof)]
    candidates += [np.eye(len(all_oof))[i] for i in range(len(all_oof))]
    for _ in range(2500):
        w = rng.dirichlet(np.ones(len(all_oof)))
        candidates.append(w)
    for w in candidates:
        blend_oof = np.average(oof_stack, axis=0, weights=w)
        thr, score = optimize_threshold(y, blend_oof)
        if score > best["score"]:
            best = {"score": float(score), "weights": w.tolist(), "threshold": float(thr)}

    blend_test = np.average(test_stack, axis=0, weights=np.array(best["weights"]))
    print("Best blend:", best)

    submission = pd.DataFrame({"ID": test_ids, "Target": (blend_test >= best["threshold"]).astype(int)})
    submission.to_csv(SUBMISSION_DIR / "submission_best_blend.csv", index=False)

    # Also save less threshold-aggressive variants for leaderboard probing.
    for delta in [-0.05, -0.025, 0.025, 0.05]:
        thr2 = min(0.95, max(0.05, best["threshold"] + delta))
        sub = pd.DataFrame({"ID": test_ids, "Target": (blend_test >= thr2).astype(int)})
        sub.to_csv(SUBMISSION_DIR / f"submission_blend_thr_{thr2:.3f}.csv", index=False)

    pd.DataFrame({"ID": test_ids, "Target": blend_test}).to_csv(OUTPUT_DIR / "test_probabilities.csv", index=False)
    pd.DataFrame({"y": y, "oof": np.average(oof_stack, axis=0, weights=np.array(best["weights"]))}).to_csv(
        OUTPUT_DIR / "oof_predictions.csv", index=False
    )
    with open(OUTPUT_DIR / "training_report.json", "w", encoding="utf-8") as f:
        json.dump({"models": reports, "blend": best}, f, indent=2)

    print(submission["Target"].value_counts().to_string())
    print(f"Wrote {SUBMISSION_DIR / 'submission_best_blend.csv'}")


if __name__ == "__main__":
    main()
