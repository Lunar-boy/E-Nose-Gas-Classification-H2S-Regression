#!/usr/bin/env python3
"""Generate the H2S MAE versus RMSE decision plot."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.ticker import FormatStrFormatter

from mpl_nimbus_roman import set_global_font


CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "baseline_comparison.csv")
OUT_PNG = "fig_h2s_regression_main4_v3.png"

NAME_ABBREV = {
    "HistGradientBoosting": "HGB",
    "RandomForest": "RF",
    "SVR": "SVR",
    "ElasticNet": "EN",
    "Ridge": "Ridge",
    "CalibResidual_Ridge": "CR-Ridge",
    "Baseline_Isotonic": "Iso",
    "Baseline_Calibration": "Calib",
    "Baseline_Constant": "Const",
}


def warn(msg: str) -> None:
    print(f"Warning: {msg}", file=sys.stderr)


def load_data(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if "model_name" not in df.columns:
        raise ValueError("Missing required column: model_name")
    if "scheme" in df.columns:
        schemes = df["scheme"].dropna().astype(str).unique().tolist()
        if "within_conc" in schemes:
            df = df[df["scheme"] == "within_conc"].copy()
        elif schemes:
            warn(f"'within_conc' scheme not found; using scheme='{schemes[0]}'.")
            df = df[df["scheme"] == schemes[0]].copy()
        else:
            warn("Scheme column is empty; using full table.")
    else:
        warn("No 'scheme' column found; using full table.")
    return df


def coerce_numeric(df: pd.DataFrame, cols: list[str]) -> None:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")


def pick_best_mae(df: pd.DataFrame, used: set[str]) -> tuple[str | None, pd.Series | None]:
    sorted_df = df.sort_values("global_mae_log", ascending=True, na_position="last")
    for _, row in sorted_df.iterrows():
        name = str(row["model_name"])
        if name not in used:
            return name, row
    return None, None


def pick_best_r2(df: pd.DataFrame, used: set[str]) -> tuple[str | None, pd.Series | None]:
    sorted_df = df.sort_values(
        ["global_r2", "global_rmse_log", "global_mae_log"],
        ascending=[False, True, True],
        na_position="last",
    )
    for _, row in sorted_df.iterrows():
        name = str(row["model_name"])
        if name not in used:
            return name, row
    return None, None


def pick_best_linear(df: pd.DataFrame, used: set[str]) -> tuple[str | None, pd.Series | None, str | None]:
    candidates = df[df["model_name"].isin(["Ridge", "ElasticNet"])]
    if candidates.empty:
        candidates = df[df["model_name"].str.contains("ridge|elastic", case=False, na=False)]
        if candidates.empty:
            return None, None, "No Ridge/ElasticNet found; falling back."
    candidates = candidates.sort_values("global_mae_log", ascending=True, na_position="last")
    for _, row in candidates.iterrows():
        name = str(row["model_name"])
        if name not in used:
            return name, row, None
    return None, None, "Ridge/ElasticNet already selected; falling back."


def pick_constant(df: pd.DataFrame, used: set[str]) -> tuple[str | None, pd.Series | None, str | None]:
    candidates = df[df["model_name"] == "Baseline_Constant"]
    if candidates.empty:
        candidates = df[df["model_name"].str.contains("constant", case=False, na=False)]
    if candidates.empty:
        candidates = df[df["model_name"].str.contains("baseline", case=False, na=False)]
    if candidates.empty:
        return None, None, "Baseline_Constant not found; falling back to worst model."
    candidates = candidates.sort_values("global_mae_log", ascending=False, na_position="last")
    for _, row in candidates.iterrows():
        name = str(row["model_name"])
        if name not in used:
            return name, row, None
    return None, None, "Baseline_Constant already selected; falling back."


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_linewidth(2)
        ax.spines[side].set_color("#333333")
    ax.tick_params(axis="both", which="major", width=2, length=3, color="#333333")
    ax.tick_params(axis="both", which="minor", width=2, color="#333333")
    ax.tick_params(top=False, right=False, labeltop=False, labelright=False)


def apply_bold_text(ax: plt.Axes) -> None:
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")
    for text in ax.texts:
        text.set_fontweight("bold")
    legend = ax.get_legend()
    if legend is not None:
        for txt in legend.get_texts():
            txt.set_fontweight("bold")
        title = legend.get_title()
        if title is not None:
            title.set_fontweight("bold")
        frame = legend.get_frame()
        if frame is not None and frame.get_visible():
            frame.set_linewidth(2)


def style_colorbar(cbar, right_ticks: bool = False) -> None:
    cbar.outline.set_linewidth(2)
    cbar.ax.tick_params(axis="both", which="major", width=2)
    cbar.ax.tick_params(axis="both", which="minor", width=2)
    if right_ticks:
        cbar.ax.yaxis.set_ticks_position("right")
        cbar.ax.tick_params(axis="y", right=True, left=False, labelright=True, labelleft=False)
    cbar.ax.yaxis.label.set_fontweight("bold")
    cbar.ax.xaxis.label.set_fontweight("bold")
    for tick in cbar.ax.get_xticklabels() + cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")
    for spine in cbar.ax.spines.values():
        spine.set_linewidth(2)


def main() -> None:
    df = load_data(CSV_PATH)
    coerce_numeric(df, ["global_mae_log", "global_rmse_log", "global_r2"])
    if df.empty:
        raise ValueError("No rows available after filtering; cannot plot.")
    df = df.dropna(subset=["global_mae_log", "global_rmse_log"]).copy()
    if df.empty:
        raise ValueError("No rows contain both MAE and RMSE values.")

    df_sorted = df.sort_values("global_mae_log", ascending=True).reset_index(drop=True)
    used: set[str] = set()
    selected: list[str] = []
    for picker in (pick_best_mae, pick_best_r2):
        name, _ = picker(df_sorted, used)
        if name:
            selected.append(name)
            used.add(name)
    linear_name, _, _ = pick_best_linear(df_sorted, used)
    if linear_name:
        selected.append(linear_name)
        used.add(linear_name)
    constant_name, _, _ = pick_constant(df_sorted, used)
    if constant_name:
        selected.append(constant_name)
    target_count = min(4, len(df_sorted))
    for name in df_sorted["model_name"].astype(str):
        if len(selected) >= target_count:
            break
        if name not in selected:
            selected.append(name)

    matplotlib.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 15,
        "axes.labelsize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "font.family": "DejaVu Sans",
    })
    set_global_font()

    # Match the reference image's wide 2048:986 aspect ratio.
    fig, ax = plt.subplots(figsize=(10.8, 5.2), dpi=150)
    mae_color, context_color = "#4C72B0", "#9A9A9A"
    is_highlight = df_sorted["model_name"].isin(selected)
    ax.scatter(df_sorted.loc[~is_highlight, "global_mae_log"],
               df_sorted.loc[~is_highlight, "global_rmse_log"],
               s=58, color=context_color, alpha=0.2, edgecolors="none", zorder=1)

    highlight_df = df_sorted[df_sorted["model_name"].isin(selected)].copy()
    r2_vals = highlight_df["global_r2"].to_numpy(dtype=float)
    if np.all(np.isnan(r2_vals)):
        highlight_colors, r2_norm = [mae_color] * len(highlight_df), None
    else:
        r2_min, r2_max = np.nanmin(r2_vals), np.nanmax(r2_vals)
        if r2_min == r2_max:
            r2_min, r2_max = r2_min - 1e-6, r2_max + 1e-6
        r2_norm = colors.Normalize(vmin=r2_min, vmax=r2_max)
        highlight_colors = matplotlib.colormaps["viridis"](r2_norm(r2_vals))
    ax.scatter(highlight_df["global_mae_log"], highlight_df["global_rmse_log"],
               s=128, color=highlight_colors, edgecolor="#333333", linewidth=0.4, zorder=3)

    all_x = df_sorted["global_mae_log"].to_numpy(dtype=float)
    all_y = df_sorted["global_rmse_log"].to_numpy(dtype=float)
    xy_min = np.nanmin([np.nanmin(all_x), np.nanmin(all_y)])
    xy_max = np.nanmax([np.nanmax(all_x), np.nanmax(all_y)])
    xy_pad = 0.08 * (xy_max - xy_min) if xy_max > xy_min else 0.1
    ax.set_xlim(xy_min - xy_pad, xy_max + xy_pad)
    ax.set_ylim(xy_min - xy_pad, xy_max + xy_pad)
    line = np.linspace(xy_min - xy_pad, xy_max + xy_pad, 100)
    ax.plot(line, line, linestyle="--", color="#666666", lw=0.6, alpha=0.6, zorder=2)
    for _, row in highlight_df.iterrows():
        model_name = str(row["model_name"])
        ax.annotate(NAME_ABBREV.get(model_name, model_name),
                    (row["global_mae_log"], row["global_rmse_log"]),
                    xytext=(5, 5), textcoords="offset points", ha="left", va="bottom",
                    fontsize=22, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="#444444", lw=0.4, shrinkA=0, shrinkB=2))

    ax.set_xlabel("Mean Absolute Error (log$_{10}$ ppm)", fontweight="bold")
    ax.set_ylabel("Root Mean Square Error (log$_{10}$ ppm)", fontweight="bold")
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_title(r"$\mathrm{H_2S}$ Concentration Prediction: MAE vs. RMSE", fontweight="bold", pad=12)
    style_axes(ax)
    apply_bold_text(ax)
    if r2_norm is not None:
        mappable = cm.ScalarMappable(norm=r2_norm, cmap=matplotlib.colormaps["viridis"])
        mappable.set_array([])
        cbar = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(r"$\mathbf{R^2}$", fontweight="bold", fontsize=14, rotation=270, labelpad=14)
        style_colorbar(cbar, right_ticks=True)
        cbar.ax.tick_params(labelsize=12)

    fig.savefig(OUT_PNG, dpi=650, bbox_inches="tight")
    print(f"Saved MAE decision plot: {OUT_PNG}")
    plt.close(fig)

if __name__ == "__main__":
    main()
