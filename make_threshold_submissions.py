from pathlib import Path

import pandas as pd


def main() -> None:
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
