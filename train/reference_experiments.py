"""Reproduce the classification tables in both appendices from the bundled data."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baseline_run_window_pipeline_rf import (
    Config, evaluate_frames, pick_val_runs, stratified_run_splits,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/reference"
SENSORS = [f"s{i:02}" for i in range(1, 17)]


def prepare_frames(df, condition, seconds):
    """Transform raw measurements within each run, before interpolation."""
    if condition == "A":
        return df
    if condition not in ("B", "C") or seconds not in (2, 5, 10):
        raise ValueError("Invalid condition or post-onset interval")
    elapsed = df.time - df.t_exposure_start_ms
    rows = df.loc[elapsed.between(0, 1000 * seconds)]
    means = rows.groupby("run_id")[SENSORS].mean()
    ref = means.reindex(df.run_id).to_numpy()
    if not np.isfinite(ref).all() or (ref <= 0).any():
        raise ValueError("Every run and channel needs a finite positive reference")
    frames = df.copy()
    frames[SENSORS] = (df[SENSORS].to_numpy() - ref) / ref if condition == "B" else ref
    return frames


# Zero denotes that A uses no reference. C is also checked with one vector per run.
CONDITIONS = [("A", 0), ("B", 2), ("B", 5), ("B", 10), ("C", 10), ("C_unique", 10)]


def save_partitions(df, cfg):
    runs = df[["run_id", "gas_name"]].drop_duplicates()
    splits = stratified_run_splits(runs, "gas_name", "run_id", cfg)
    rows = []
    for i, (pool, test) in enumerate(splits, 1):
        train, val = pick_val_runs(pool, runs, "gas_name", "run_id", cfg.seed + i)
        if len(set(train + val + test)) != 40 or (len(train), len(val), len(test)) != (24, 8, 8):
            raise ValueError(f"Unexpected run partition in split {i}")
        for part, ids in [("train", train), ("validation", val), ("test", test)]:
            rows.extend(dict(split=i, partition=part, run_id=rid) for rid in ids)
    pd.DataFrame(rows).to_csv(OUT / "partitions.csv", index=False)


def result_dir(condition, seconds):
    return OUT / ("C10_unique" if condition == "C_unique" else f"{condition}{seconds}")


def collect_results():
    summaries, scores = [], []
    for condition, seconds in CONDITIONS:
        folder = result_dir(condition, seconds)
        metrics = pd.read_csv(folder / "metrics_summary.csv")
        runs = metrics.loc[metrics.level == "run"]
        by_split = pd.read_csv(folder / "run_metrics_by_split.csv")
        if not by_split.groupby("model").split.nunique().eq(5).all():
            raise ValueError(f"Incomplete splits in {folder}")
        summaries.append(runs.assign(condition=condition, reference_s=seconds))
        scores.append(by_split.assign(condition=condition, reference_s=seconds))
    pd.concat(summaries).to_csv(OUT / "classification.csv", index=False)
    pd.concat(scores).to_csv(OUT / "run_metrics_by_split.csv", index=False)


def main():
    torch.set_num_threads(4)
    df = pd.read_csv(ROOT / "data/all_gases_framewise.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    save_partitions(df, Config())
    for condition, seconds in CONDITIONS:
        print(f"Condition {condition}, reference {seconds} s", flush=True)
        mode = {"C": "window", "C_unique": "run"}.get(condition)
        frames = prepare_frames(df, "C" if mode else condition, seconds)
        cfg = Config(device="cpu", use_deep=mode != "run")
        evaluate_frames(frames, str(result_dir(condition, seconds)), cfg,
                        reference_only=mode, save_plots=False)
    collect_results()


if __name__ == "__main__":
    main()
