"""Plot exposure and recovery responses using automatic shrinkage LDA."""
import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler, normalize

from figure_fingerprint_pca import (
    DATA_PATH, ROOT, configure_plot_style, get_gas_colors, get_gas_order,
    parse_ppm, save_standalone_projection,
)

# Time from exposure onset, in seconds. Purge starts at 60 s.
WINDOWS = [(10, 20), (25, 35), (50, 60), (60, 70), (90, 100), (165, 175)]


def relative_responses(df: pd.DataFrame, reference_s: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Return run metadata and unnormalized relative responses in interval order."""
    sensors = sorted(df.filter(regex=r"^s\d{2}$").columns)
    runs = df[["run_id", "gas_name"]].drop_duplicates().copy()
    runs["ppm"] = runs.run_id.map(parse_ppm)
    runs = runs.sort_values(["gas_name", "ppm", "run_id"]).reset_index(drop=True)
    if not runs.run_id.is_unique or runs.isna().any().any():
        raise ValueError("Each run needs a single gas label and a concentration.")
    time_ms = df.time - df.t_exposure_start_ms

    def mean_response(start: int, end: int) -> np.ndarray:
        rows = df.loc[time_ms.between(start * 1000, end * 1000)]
        means = rows.groupby("run_id")[sensors].mean().reindex(runs.run_id)
        if means.isna().any().any():
            raise ValueError(f"Missing sensor data in the {start}–{end} s window.")
        return means.to_numpy()

    reference = mean_response(0, reference_s)
    if np.any(reference == 0):
        raise ValueError("Relative response requires a nonzero reference for every channel.")
    relative = np.hstack([(mean_response(a, b) - reference) / reference for a, b in WINDOWS])
    return runs, relative


def fit_projection(runs: pd.DataFrame, relative: np.ndarray) -> pd.DataFrame:
    # Normalize each entire run, then standardize each sensor-window feature.
    runs = runs.copy()
    features = StandardScaler().fit_transform(normalize(relative))
    lda = LinearDiscriminantAnalysis(n_components=2, solver="eigen", shrinkage="auto")
    runs[["LD1", "LD2"]] = lda.fit_transform(features, runs.gas_name.to_numpy())
    # With automatic shrinkage the first two ratios can sum to more than one.
    # Preserve the fitted coordinates and omit misleading axis percentages.
    print("Raw LDA ratios:", lda.explained_variance_ratio_)
    return runs


def project_responses(df: pd.DataFrame, reference_s: int = 10) -> pd.DataFrame:
    return fit_projection(*relative_responses(df, reference_s))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DATA_PATH)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "figure")
    args = parser.parse_args()
    runs = project_responses(pd.read_csv(args.csv))
    order = get_gas_order(sorted(runs.gas_name.unique()))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    target = args.out_dir / "figure_shrinkage_lda_only"
    configure_plot_style()
    # The figure/ reference uses regular Nimbus Roman for formula subscripts.
    mpl.rcParams["mathtext.rm"] = "Nimbus Roman:weight=normal"
    mpl.rcParams["mathtext.it"] = "Nimbus Roman:italic:weight=normal"
    axes = ("LD1", "LD2")
    save_standalone_projection(
        runs, axes, axes, order, get_gas_colors(order), target, integer_y_ticks=True
    )
    runs.to_csv(args.out_dir / "shrinkage_lda_scores.csv", index=False)
    print(f"Saved {target} as PNG and PDF ({len(runs)} runs)")


if __name__ == "__main__":
    main()
