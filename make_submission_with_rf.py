from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from xgboost import XGBClassifier

from train_model import SEED, build_features


SUBMISSION_DIR = Path("submissions")
SUBMISSION_DIR.mkdir(exist_ok=True)


def main() -> None:
    X, X_test, y, test_ids = build_features()
    print(f"Feature matrix: train={X.shape}, test={X_test.shape}", flush=True)

    models = [
        (
            "extra_trees",
            0.42,
            ExtraTreesClassifier(
                n_estimators=900,
                max_features=0.55,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
        (
            "random_forest",
            0.25,
            RandomForestClassifier(
                n_estimators=800,
                max_features=0.45,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                random_state=SEED + 17,
                n_jobs=-1,
            ),
        ),
        (
            "xgboost",
            0.20,
            XGBClassifier(
                n_estimators=700,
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
                random_state=SEED + 23,
                n_jobs=-1,
            ),
        ),
        (
            "catboost",
            0.13,
            CatBoostClassifier(
                iterations=900,
                depth=5,
                learning_rate=0.025,
                l2_leaf_reg=8.0,
                loss_function="Logloss",
                eval_metric="F1",
                random_seed=SEED + 31,
                verbose=False,
                allow_writing_files=False,
                thread_count=-1,
            ),
        ),
    ]

    blend = np.zeros(len(X_test), dtype="float64")
    for name, weight, model in models:
        print(f"Fitting {name}...", flush=True)
        model.fit(X, y)
        pred = model.predict_proba(X_test)[:, 1]
        pd.DataFrame({"ID": test_ids, "Target": pred}).to_csv(
            SUBMISSION_DIR / f"rfblend_{name}_probabilities.csv",
            index=False,
        )
        blend += weight * pred

    pd.DataFrame({"ID": test_ids, "Target": blend}).to_csv(
        SUBMISSION_DIR / "rfblend_test_probabilities.csv",
        index=False,
    )

    thresholds = [0.338, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    print("threshold_file,positives,zeros", flush=True)
    for threshold in thresholds:
        sub = pd.DataFrame({"ID": test_ids, "Target": (blend >= threshold).astype(int)})
        path = SUBMISSION_DIR / f"submission_rfblend_thr_{threshold:.3f}.csv"
        sub.to_csv(path, index=False)
        print(f"{path.name},{int(sub['Target'].sum())},{int((sub['Target'] == 0).sum())}", flush=True)

    best = pd.DataFrame({"ID": test_ids, "Target": (blend >= 0.50).astype(int)})
    best.to_csv(SUBMISSION_DIR / "submission_rfblend.csv", index=False)
    print(f"Wrote {SUBMISSION_DIR / 'submission_rfblend.csv'}", flush=True)


if __name__ == "__main__":
    main()
