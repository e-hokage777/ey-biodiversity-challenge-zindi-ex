from pathlib import Path

import pandas as pd


def main() -> None:
    out_dir = Path("submissions")
    make_sweep(
        out_dir / "test_probabilities.csv",
        out_dir,
        "submission_blend",
        [
            0.425,
            0.45,
            0.475,
            0.50,
            0.525,
            0.55,
            0.575,
            0.60,
            0.625,
            0.65,
            0.675,
            0.70,
        ],
    )
    make_sweep(
        out_dir / "timev2_test_probabilities.csv",
        out_dir,
        "submission_timev2",
        [
            0.625,
            0.735,
            0.74,
            0.745,
            0.755,
            0.76,
            0.765,
            0.675,
            0.70,
            0.725,
            0.75,
            0.775,
            0.80,
            0.825,
            0.85,
        ],
    )


def make_sweep(probability_path: Path, out_dir: Path, prefix: str, thresholds: list[float]) -> None:
    probs = pd.read_csv(probability_path)
    print(f"\n{probability_path.name}")
    print("threshold_file,positives,zeros")
    for threshold in thresholds:
        sub = pd.DataFrame(
            {
                "ID": probs["ID"],
                "Target": (probs["Target"] >= threshold).astype(int),
            }
        )
        path = out_dir / f"{prefix}_thr_{threshold:.3f}.csv"
        sub.to_csv(path, index=False)
        print(f"{path.name},{int(sub['Target'].sum())},{int((sub['Target'] == 0).sum())}")


def old_main() -> None:
    out_dir = Path("submissions")
    probs = pd.read_csv(out_dir / "test_probabilities.csv")
    thresholds = [
        0.425,
        0.45,
        0.475,
        0.50,
        0.525,
        0.55,
        0.575,
        0.60,
        0.625,
        0.65,
        0.675,
        0.70,
    ]

    print("threshold_file,positives,zeros")
    for threshold in thresholds:
        sub = pd.DataFrame(
            {
                "ID": probs["ID"],
                "Target": (probs["Target"] >= threshold).astype(int),
            }
        )
        path = out_dir / f"submission_blend_thr_{threshold:.3f}.csv"
        sub.to_csv(path, index=False)
        print(f"{path.name},{int(sub['Target'].sum())},{int((sub['Target'] == 0).sum())}")


if __name__ == "__main__":
    main()
