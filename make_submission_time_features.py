from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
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
            0.55,
            ExtraTreesClassifier(
                n_estimators=900,
                max_features=0.45,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=SEED + 101,
                n_jobs=-1,
            ),
        ),
        (
            "xgboost",
            0.25,
            XGBClassifier(
                n_estimators=750,
                max_depth=3,
                learning_rate=0.022,
                subsample=0.86,
                colsample_bytree=0.55,
                min_child_weight=4,
                reg_alpha=0.10,
                reg_lambda=2.5,
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=SEED + 103,
                n_jobs=-1,
            ),
        ),
        (
            "catboost",
            0.20,
            CatBoostClassifier(
                iterations=950,
                depth=5,
                learning_rate=0.023,
                l2_leaf_reg=9.0,
                random_strength=0.8,
                bagging_temperature=0.4,
                loss_function="Logloss",
                eval_metric="F1",
                random_seed=SEED + 107,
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
            SUBMISSION_DIR / f"timev2_{name}_probabilities.csv",
            index=False,
        )
        blend += weight * pred

    pd.DataFrame({"ID": test_ids, "Target": blend}).to_csv(
        SUBMISSION_DIR / "timev2_test_probabilities.csv",
        index=False,
    )

    thresholds = [0.338, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    print("threshold_file,positives,zeros", flush=True)
    for threshold in thresholds:
        sub = pd.DataFrame({"ID": test_ids, "Target": (blend >= threshold).astype(int)})
        path = SUBMISSION_DIR / f"submission_timev2_thr_{threshold:.3f}.csv"
        sub.to_csv(path, index=False)
        print(f"{path.name},{int(sub['Target'].sum())},{int((sub['Target'] == 0).sum())}", flush=True)

    best = pd.DataFrame({"ID": test_ids, "Target": (blend >= 0.50).astype(int)})
    best.to_csv(SUBMISSION_DIR / "submission_timev2.csv", index=False)
    print(f"Wrote {SUBMISSION_DIR / 'submission_timev2.csv'}", flush=True)


if __name__ == "__main__":
    main()
