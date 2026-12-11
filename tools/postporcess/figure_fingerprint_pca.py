#!/usr/bin/env python3
"""
Generate fingerprint heatmap + lollipop strip and PCA or LDA scatter plot from run-level features.
"""
import argparse
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from mpl_nimbus_roman import set_global_font

try:
    from sklearn.decomposition import PCA  # type: ignore
    from sklearn.metrics import silhouette_score  # type: ignore
    from sklearn.preprocessing import StandardScaler  # type: ignore
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "all_gases_framewise.csv"

BASE_GAS_COLORS = {
    "NO": "#0000F0",
    "NH3": "#700070",
    "SO2": "#F0A000",
    "H2S": "#F0F000",
    # additional vivid, harmonized colors
    "C2H6O": "#00B0F0",
    "H2": "#00C000",
    "NO2": "#F00000",
    "PH3": "#C000F0",
}

FALLBACK_COLORS = [
    "#00A0A0",  # teal
    "#A000A0",  # magenta
    "#A0A000",  # olive
    "#00A000",  # green
    "#A00000",  # dark red
    "#000000",  # black
]

CHEM_FORMULA_RE = re.compile(r"\b(?!PC\d+\b)(?=[A-Za-z0-9]*\d)(?:[A-Z][a-z]?\d*)+\b")


@dataclass
class VariantResult:
    name: str
    score: float
    evr_sum: float
    silhouette: float
    pca: object
    X_pca: np.ndarray
    scaler: object
    features: np.ndarray
    feature_names: List[str]


def build_colormap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "red_white_green",
        ["#D00000", "#FFFFFF", "#00A000"],
        N=256,
    )


def fmt_formula(text: str, math_wrapped: Optional[bool] = None) -> str:
    s0 = str(text).strip()
    if math_wrapped is None:
        math_wrapped = "$" in s0

    if math_wrapped:
        direct_map = {
            "H2S": r"H_{2}S",
            "C2H6O": r"C_{2}H_{6}O",
        }
    else:
        direct_map = {
            "H2S": r"H$_2$S",
            "C2H6O": r"C$_2$H$_6$O",
        }

    for raw, repl in direct_map.items():
        s0 = re.sub(rf"\b{re.escape(raw)}\b", repl, s0)

    def _format_token(match: re.Match[str]) -> str:
        token = match.group(0)
        if math_wrapped:
            return re.sub(r"(\d+)", lambda d: f"_{{{d.group(1)}}}", token)
        return re.sub(
            r"(\d+)",
            lambda d: f"$_{d.group(1)}$" if len(d.group(1)) == 1 else f"$_{{{d.group(1)}}}$",
            token,
        )

    return CHEM_FORMULA_RE.sub(_format_token, s0)


def format_chemical_formula(text: str) -> str:
    return fmt_formula(text)


def parse_ppm(run_id: str) -> float:
    match = re.search(r"ppm(\d+)", str(run_id))
    return float(match.group(1)) if match else np.nan


class SimpleScaler:
    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "SimpleScaler":
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class SimplePCA:
    def __init__(self, n_components: int = 2) -> None:
        self.n_components = n_components
        self.components_: Optional[np.ndarray] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "SimplePCA":
        self.mean_ = X.mean(axis=0, keepdims=True)
        X_centered = X - self.mean_
        _, s, vt = np.linalg.svd(X_centered, full_matrices=False)
        components = vt[: self.n_components]
        n_samples = X.shape[0]
        explained_variance = (s**2) / max(n_samples - 1, 1)
        total_variance = explained_variance.sum()
        if total_variance == 0:
            total_variance = 1.0
        evr = explained_variance[: self.n_components] / total_variance
        self.components_ = components
        self.explained_variance_ratio_ = evr
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.components_ is not None
        assert self.mean_ is not None
        X_centered = X - self.mean_
        return X_centered @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def silhouette_score_simple(X: np.ndarray, labels: np.ndarray) -> float:
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or X.shape[0] < 3:
        return 0.0
    diffs = X[:, None, :] - X[None, :, :]
    dist = np.sqrt((diffs**2).sum(axis=2))
    scores = []
    for i in range(X.shape[0]):
        same = labels == labels[i]
        same[i] = False
        if same.any():
            a = dist[i, same].mean()
        else:
            a = 0.0
        b = np.inf
        for lbl in unique_labels:
            if lbl == labels[i]:
                continue
            mask = labels == lbl
            if mask.any():
                b = min(b, dist[i, mask].mean())
        denom = max(a, b)
        if denom == 0 or np.isinf(b):
            scores.append(0.0)
        else:
            scores.append((b - a) / denom)
    return float(np.mean(scores))


def compute_run_features(df: pd.DataFrame, sensors: List[str]) -> pd.DataFrame:
    rows = []
    for run_id, g in df.groupby("run_id", sort=False):
        g = g.sort_values("t_rel")
        t_rel = g["t_rel"].to_numpy()
        t_sec = t_rel / 1000.0
        gas = g["gas_name"].iloc[0]
        ppm = g["ppm"].iloc[0]

        mask_baseline = (t_rel >= 0) & (t_rel <= 10_000)
        mask_sat = (t_rel >= 50_000) & (t_rel <= 60_000)
        mask_auc = (t_rel >= 0) & (t_rel <= 60_000)

        row: Dict[str, float] = {
            "run_id": run_id,
            "gas_name": gas,
            "ppm": ppm,
        }

        for s in sensors:
            y = g[s].to_numpy()
            if mask_baseline.any():
                baseline = y[mask_baseline].mean()
            else:
                baseline = np.nan
            y_diff = y - baseline

            sat = y_diff[mask_sat].mean() if mask_sat.any() else np.nan
            if mask_auc.any():
                auc = np.trapezoid(y_diff[mask_auc], t_sec[mask_auc])
                dmax = np.max(y_diff[mask_auc])
            else:
                auc = np.nan
                dmax = np.nan

            if mask_baseline.sum() >= 2:
                slope = np.polyfit(t_sec[mask_baseline], y_diff[mask_baseline], 1)[0]
            else:
                slope = np.nan

            row[f"sat_{s}"] = sat
            row[f"auc_{s}"] = auc
            row[f"slope_{s}"] = slope
            row[f"dmax_{s}"] = dmax

        rows.append(row)

    run_df = pd.DataFrame(rows)
    run_df = run_df.dropna(axis=0)
    return run_df


def get_gas_order(unique_gases: List[str]) -> List[str]:
    base_order = ["NO", "NH3", "SO2", "H2S"]
    ordered = [g for g in base_order if g in unique_gases]
    remaining = sorted([g for g in unique_gases if g not in ordered])
    return ordered + remaining


def get_gas_colors(unique_gases: List[str]) -> Dict[str, str]:
    colors = dict(BASE_GAS_COLORS)
    fallback_iter = iter(FALLBACK_COLORS)
    for gas in unique_gases:
        if gas not in colors:
            try:
                colors[gas] = next(fallback_iter)
            except StopIteration:
                colors[gas] = "#333333"
    return colors


def saturation_auc_columns(sensors: List[str]) -> List[str]:
    return [f"{stat}_{sensor}" for stat in ("sat", "auc") for sensor in sensors]


def select_variant(
    run_df: pd.DataFrame,
    sensors: List[str],
    gas_labels: np.ndarray,
    lambda_sil: float = 0.25,
) -> VariantResult:
    variants = {
        "sat+auc+slope": (
            [f"sat_{s}" for s in sensors]
            + [f"auc_{s}" for s in sensors]
            + [f"slope_{s}" for s in sensors]
        ),
        "dmax+auc+slope": (
            [f"dmax_{s}" for s in sensors]
            + [f"auc_{s}" for s in sensors]
            + [f"slope_{s}" for s in sensors]
        ),
        "sat+auc": saturation_auc_columns(sensors),
    }

    best: Optional[VariantResult] = None

    for name, cols in variants.items():
        X = run_df[cols].to_numpy(dtype=float)
        if SKLEARN_AVAILABLE:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            pca = PCA(n_components=2, random_state=0)
            X_pca = pca.fit_transform(X_scaled)
            evr_sum = float(pca.explained_variance_ratio_.sum())
        else:
            scaler = SimpleScaler()
            X_scaled = scaler.fit_transform(X)
            pca = SimplePCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)
            evr_sum = float(np.sum(pca.explained_variance_ratio_))

        sil = 0.0
        if len(np.unique(gas_labels)) > 1 and X_pca.shape[0] >= 3:
            try:
                if SKLEARN_AVAILABLE:
                    sil = float(silhouette_score(X_pca, gas_labels))
                else:
                    sil = float(silhouette_score_simple(X_pca, gas_labels))
            except Exception:
                sil = 0.0

        score = evr_sum + lambda_sil * sil
        result = VariantResult(
            name=name,
            score=score,
            evr_sum=evr_sum,
            silhouette=sil,
            pca=pca,
            X_pca=X_pca,
            scaler=scaler,
            features=X_scaled,
            feature_names=cols,
        )

        if best is None or result.score > best.score:
            best = result

    assert best is not None
    print(
        f"Selected variant: {best.name} | EVR sum={best.evr_sum:.3f} "
        f"| silhouette={best.silhouette:.3f} | score={best.score:.3f}"
    )
    return best


def build_heatmap_matrix(
    run_df: pd.DataFrame,
    sensors: List[str],
    ordered_run_ids: List[str],
) -> Tuple[np.ndarray, List[str]]:
    feature_cols = (
        [f"auc_{s}" for s in sensors]
        + [f"slope_{s}" for s in sensors]
        + [f"sat_{s}" for s in sensors]
    )
    heat_df = run_df.set_index("run_id").loc[ordered_run_ids, feature_cols]
    matrix = heat_df.to_numpy().T

    row_mean = matrix.mean(axis=1, keepdims=True)
    row_std = matrix.std(axis=1, keepdims=True)
    row_std[row_std == 0] = 1.0
    z = (matrix - row_mean) / row_std
    z = np.clip(z, -2, 2)
    return z, feature_cols


def size_for_ppm(ppm: float) -> float:
    return 20 + 5 * ppm


def set_thick_axes(ax: mpl.axes.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(3)
        spine.set_color("0.2")
    ax.tick_params(axis="both", which="major", width=3)
    ax.tick_params(axis="both", which="minor", width=3)


def apply_bold_text(ax: mpl.axes.Axes) -> None:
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
            frame.set_linewidth(3)


def style_colorbar(cbar: mpl.colorbar.Colorbar) -> None:
    cbar.outline.set_linewidth(3)
    cbar.ax.tick_params(axis="both", which="major", width=3)
    cbar.ax.tick_params(axis="both", which="minor", width=3)
    cbar.ax.yaxis.label.set_fontweight("bold")
    cbar.ax.xaxis.label.set_fontweight("bold")
    for tick in cbar.ax.get_xticklabels() + cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")
    for spine in cbar.ax.spines.values():
        spine.set_linewidth(3)


def project_runs(
    run_df: pd.DataFrame, sensors: List[str], method: str
) -> Tuple[pd.DataFrame, Tuple[str, str], np.ndarray]:
    """Return one row per run, with unscaled inputs and the two projection scores."""
    labels = run_df["gas_name"].to_numpy()
    if method == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        # Match the published PCA inputs. Concentration only controls marker size.
        columns = saturation_auc_columns(sensors)
        features = StandardScaler().fit_transform(run_df[columns].to_numpy(dtype=float))
        model = LinearDiscriminantAnalysis(n_components=2, solver="svd")
        scores = model.fit_transform(features, labels)
        axes = ("LD1", "LD2")
    else:
        best = select_variant(run_df, sensors, labels)
        columns = best.feature_names
        model = best.pca
        scores = model.transform(best.features)
        axes = ("PC1", "PC2")

    result = run_df[["run_id", "gas_name", "ppm", *columns]].copy()
    result[list(axes)] = scores
    return result, axes, model.explained_variance_ratio_


def configure_plot_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "axes.linewidth": 0.8,
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
        }
    )
    set_global_font()


def save_standalone_projection(
    projection: pd.DataFrame,
    axes: Tuple[str, str],
    axis_labels: Tuple[str, str],
    gas_order: List[str],
    gas_colors: Dict[str, str],
    standalone: Path,
    extra_em: float = 0.0,
    *,
    integer_y_ticks: bool = False,
) -> None:
    """Save a gas projection using the standalone PCA layout."""
    x_col, y_col = axes
    x_label, y_label = axis_labels
    # Standalone scatter plot
    fig_only, ax_only = plt.subplots(figsize=(22, 13))

    # Scatter plot
    for gas in gas_order:
        subset = projection[projection["gas_name"] == gas]

        ax_only.scatter(
            subset[x_col],
            subset[y_col],
            s=[5 * size_for_ppm(v) for v in subset["ppm"]],
            c=gas_colors.get(gas, "#333333"),
            alpha=0.75,
            edgecolor="none",
            label=gas,
        )

    # Zero reference lines
    ax_only.axhline(
        0,
        color="0.7",
        lw=0.8,
        zorder=0,
    )
    ax_only.axvline(
        0,
        color="0.7",
        lw=0.8,
        zorder=0,
    )

    # Axis labels
    ax_only.set_xlabel(
        x_label,
        fontsize=37,
        fontweight="bold",
        labelpad=22
    )

    ax_only.set_ylabel(
        y_label,
        fontsize=37,
        fontweight="bold",
        labelpad=20
    )

    # Gas legend
    gas_handles_only = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=gas_colors[g],
            label=format_chemical_formula(g),
            markersize=14,
        )
        for g in gas_order
    ]

    gas_legend_only = ax_only.legend(
        handles=gas_handles_only,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=min(8, len(gas_handles_only)),
        frameon=False,
        fontsize=30,
        handletextpad=0.4,
        columnspacing=1.2,
    )

    ax_only.add_artist(gas_legend_only)
    gas_legend_only.set_in_layout(True)
    # ppm-size legend
    size_levels = [1, 5, 10, 20, 50]

    size_handles_only = [
        plt.scatter(
            [],
            [],
            s=4*size_for_ppm(v),
            color="0.5",
            alpha=0.7,
            label=str(v),
        )
        for v in size_levels
    ]

    size_legend_only = ax_only.legend(
        handles=size_handles_only,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.35),
        ncol=len(size_levels),
        frameon=False,
        fontsize=35,
        handletextpad=0.6,
        columnspacing=1.2,
    )

    # Border
    for spine in ax_only.spines.values():
        spine.set_linewidth(5)
        spine.set_color("0.2")

    # Ticks
    ax_only.tick_params(
        axis="both",
        which="major",
        width=5,
        length=10,
        labelsize=36,
        pad=11,
    )

    if integer_y_ticks:
        ax_only.yaxis.set_major_locator(mpl.ticker.MultipleLocator(2))

    # Bold tick labels
    for label in (
        ax_only.get_xticklabels()
        + ax_only.get_yticklabels()
    ):
        label.set_fontweight("bold")

    # Bold legends
    for legend in [gas_legend_only, size_legend_only]:
        for text in legend.get_texts():
            text.set_fontweight("bold")

    # Give the bottom legend enough room
    fig_only.subplots_adjust(
        left=0.12 + extra_em * 36 / (72 * fig_only.get_figwidth()),
        right=0.97,
        top=0.82,
        bottom=0.3,
    )

    fig_only.savefig(
        standalone.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
        bbox_extra_artists=(gas_legend_only, size_legend_only),
    )

    fig_only.savefig(
        standalone.with_suffix(".pdf"),
        bbox_inches="tight",
        bbox_extra_artists=(gas_legend_only, size_legend_only),
    )

    plt.close(fig_only)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("pca", "lda"), default="pca")
    parser.add_argument("--csv", type=Path, default=DATA_PATH)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "result")
    args = parser.parse_args()
    method = args.method
    figures = args.out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    standalone = figures / f"figure_{method}_only"
    combined = figures / f"figure_fingerprint_{method}"

    configure_plot_style()

    df = pd.read_csv(args.csv)
    sensors = [c for c in df.columns if re.match(r"s\d{2}$", c)]
    sensors = sorted(sensors)

    df["ppm"] = df["run_id"].apply(parse_ppm)
    df["t_rel"] = df["time"] - df["t_exposure_start_ms"]

    run_df = compute_run_features(df, sensors)
    run_df = run_df.sort_values(["gas_name", "ppm", "run_id"]).reset_index(drop=True)

    unique_gases = sorted(run_df["gas_name"].unique())
    gas_order = get_gas_order(unique_gases)
    gas_colors = get_gas_colors(unique_gases)

    ordered_run_ids: List[str] = []
    gas_group_bounds: List[Tuple[str, int, int]] = []
    for gas in gas_order:
        subset = run_df[run_df["gas_name"] == gas].sort_values(["ppm", "run_id"])
        start = len(ordered_run_ids)
        ordered_run_ids.extend(subset["run_id"].tolist())
        end = len(ordered_run_ids)
        if end > start:
            gas_group_bounds.append((gas, start, end))

    heat_z, _ = build_heatmap_matrix(run_df, sensors, ordered_run_ids)

    ordered_df = run_df.set_index("run_id").loc[ordered_run_ids].reset_index()
    gas_labels = ordered_df["gas_name"].to_numpy()
    ppm_values = ordered_df["ppm"].to_numpy()

    projection, (x_col, y_col), ratios = project_runs(run_df, sensors, method)
    projection.to_csv(args.out_dir / f"{method}_scores.csv", index=False)
    x_label = f"{x_col} ({ratios[0]:.2%})"
    y_label = f"{y_col} ({ratios[1]:.2%})"
    print(f"{len(projection)} runs, {len(gas_order)} gases | {x_label}, {y_label}")

    # Reserve half an em per extra digit in the y ticks (e.g. −100 vs −2).
    # This keeps tight exports the same width as the reference PCA figures.
    extra_digits = max(0, len(str(int(projection[y_col].abs().max()))) - 1)
    extra_em = extra_digits * 0.5

    save_standalone_projection(
        projection, (x_col, y_col), (x_label, y_label), gas_order, gas_colors, standalone, extra_em
    )

    # Use the same ordering for plotting
    projection = projection.set_index("run_id").loc[ordered_run_ids].reset_index()

    # Figure layout
    fig = plt.figure(figsize=(12.5, 8.5), constrained_layout=False)
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.15, 1.0],
        left=0.08 + extra_em * 14 / (72 * fig.get_figwidth()),
        right=0.98,
        top=0.98,
        bottom=0.08,
        hspace=0.28,
    )
    top = mpl.gridspec.GridSpecFromSubplotSpec(
        2,
        2,
        subplot_spec=outer[0],
        height_ratios=[6, 2],
        width_ratios=[1.0, 0.025],
        hspace=0.12,
        wspace=0.02,
    )

    ax_heat = fig.add_subplot(top[0, 0])
    ax_cbar = fig.add_subplot(top[0, 1])
    ax_lolli = fig.add_subplot(top[1, 0], sharex=ax_heat)
    ax_lolli.set_xlim(ax_heat.get_xlim())
    ax_projection = fig.add_subplot(outer[1])

    pos_a = ax_heat.get_position()
    pos_b = ax_projection.get_position()
    panel_x = pos_a.x0 - 0.02
    fig.text(panel_x, pos_a.y1 + 0.005, "(a)", ha="right", va="bottom", fontsize=11, fontweight="bold")
    fig.text(panel_x, pos_b.y1 + 0.005, "(b)", ha="right", va="bottom", fontsize=11, fontweight="bold")

    cmap = build_colormap()
    im = ax_heat.imshow(
        heat_z,
        aspect="auto",
        cmap=cmap,
        vmin=-2,
        vmax=2,
        interpolation="nearest",
    )

    ax_heat.set_yticks([])
    ax_heat.set_ylabel("response feature", labelpad=10, fontweight="bold")
    ax_heat.set_xticks([])

    # Gas group separators and labels
    for gas, start, end in gas_group_bounds:
        if start > 0:
            ax_heat.axvline(start - 0.5, color="0.7", lw=0.8)
        center = (start + end - 1) / 2
        ax_heat.text(
            center,
            1.02,
            format_chemical_formula(gas),
            transform=ax_heat.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Colorbar
    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_label("transformed response", fontweight="bold")
    cbar.set_ticks([-2, -1, 0, 1, 2])
    ax_cbar.yaxis.tick_right()
    ax_cbar.yaxis.set_label_position("right")

    # Lollipop strip
    x = np.arange(len(ordered_run_ids))
    y_max = max(55, np.nanmax(ppm_values) * 1.1)
    ax_lolli.set_ylim(0, y_max)
    ax_lolli.set_xlim(-0.5, len(x) - 0.5)
    ax_heat.set_xlim(-0.5, len(x) - 0.5)

    # Vertical guide lines to align dots with heatmap columns
    ax_lolli.vlines(x, 0, y_max, color="0.9", lw=0.4, zorder=0)
    ax_lolli.vlines(x, 0, ppm_values, color="0.6", lw=0.8, zorder=1)
    for xi, ppm, gas in zip(x, ppm_values, gas_labels):
        ax_lolli.scatter(
            xi,
            ppm,
            s=30,
            color=gas_colors.get(gas, "#333333"),
            edgecolor="none",
            zorder=3,
        )
    ax_lolli.set_ylabel("ppm", fontweight="bold")
    ax_lolli.set_yticks([0, 10, 20, 50])
    ax_lolli.set_xticks([])

    # Scatter plot
    for gas in gas_order:
        subset = projection[projection["gas_name"] == gas]
        ax_projection.scatter(
            subset[x_col],
            subset[y_col],
            s=[size_for_ppm(v) for v in subset["ppm"]],
            c=gas_colors.get(gas, "#333333"),
            alpha=0.75,
            edgecolor="none",
            label=gas,
        )

    ax_projection.axhline(0, color="0.7", lw=0.8, zorder=0)
    ax_projection.axvline(0, color="0.7", lw=0.8, zorder=0)

    ax_projection.set_xlabel(x_label, fontweight="bold",fontsize=15)
    ax_projection.set_ylabel(y_label, fontweight="bold",fontsize=15)

    # Legends
    gas_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=gas_colors[g],
            label=format_chemical_formula(g),
            markersize=6,
        )
        for g in gas_order
    ]
    gas_legend = ax_projection.legend(
        handles=gas_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.17),
        ncol=min(8, max(1, len(gas_handles))),
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.2,
        fontsize=14,
    )
    ax_projection.add_artist(gas_legend)

    size_levels = [1, 5, 10, 20, 50]
    size_handles = [
        plt.scatter([], [], s=size_for_ppm(v), color="0.5", alpha=0.7, label=str(v))
        for v in size_levels
    ]
    size_legend = ax_projection.legend(
        handles=size_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.37),
        ncol=len(size_levels),
        frameon=False,
        handletextpad=0.6,
        columnspacing=1.2,
        fontsize=14,
    )

    for ax in [ax_heat, ax_lolli, ax_cbar]:
        set_thick_axes(ax)
        apply_bold_text(ax)
    for spine in ax_projection.spines.values():
        spine.set_linewidth(5)
        spine.set_color("0.2")

    ax_projection.tick_params(
        axis="both",
        which="major",
        width=3,
        length=3,
        labelsize=14,
    )

    ax_projection.tick_params(
        axis="both",
        which="minor",
        width=3
    )
    apply_bold_text(ax_projection)

    for txt in fig.texts:
        txt.set_fontweight("bold")
    style_colorbar(cbar)
    for legend in [gas_legend, size_legend]:
        for txt in legend.get_texts():
            txt.set_fontweight("bold")
            txt.set_fontsize(txt.get_fontsize() + 1)
        title = legend.get_title()
        if title is not None:
            title.set_fontweight("bold")
            title.set_fontsize(title.get_fontsize() + 1)
        frame = legend.get_frame()
        if frame is not None and frame.get_visible():
            frame.set_linewidth(3)

    fig.savefig(combined.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(combined.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {standalone} and {combined} as PNG and PDF")


if __name__ == "__main__":
    main()
