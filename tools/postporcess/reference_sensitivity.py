"""Measure reference-window effects on response size and the fitted LDA display."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from figure_shrinkage_lda import DATA_PATH, ROOT, WINDOWS, fit_projection, relative_responses


def main():
    df = pd.read_csv(DATA_PATH)
    elapsed = df.time - df.t_exposure_start_ms
    rows = []
    distances = {}
    short = None
    for w in (2, 5, 10):
        runs, responses = relative_responses(df, reference_s=w)
        counts = df.loc[elapsed.between(0, 1000 * w)].groupby("run_id").size()
        magnitude = 100 * np.abs(responses.reshape(len(runs), len(WINDOWS), -1))
        late = magnitude[:, WINDOWS.index((50, 60)), :]
        scores = fit_projection(runs, responses)
        distances[w] = pdist(scores[["LD1", "LD2"]])
        if short is None:
            short = late
        rows.append(dict(reference_s=w, min_samples=counts.min(), max_samples=counts.max(),
                         late_mean_pct=late.mean(), late_median_pct=np.median(late),
                         all_median_pct=np.median(magnitude),
                         late_smaller_than_2s=(late < short).sum()))

    for row in rows:
        row["lda_distance_rho_vs_10s"] = spearmanr(distances[row["reference_s"]], distances[10]).statistic
    summary = pd.DataFrame(rows)
    out = ROOT / "outputs/reference"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "response.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
