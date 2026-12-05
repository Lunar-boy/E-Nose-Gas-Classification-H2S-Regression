#!/usr/bin/env python3
"""
Render KNN and RF confusion-matrix heatmaps as a PNG panel.
python3 plot_confmats_5baselines_rasterpanels.py --input_dir outputs_baseline/
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib import cm as mcm
from mpl_nimbus_roman import set_global_font


MODELS = ["KNN", "RF"]
CHEM_FORMULA_RE = re.compile(r"\b(?!PC\d+\b)(?=[A-Za-z0-9]*\d)(?:[A-Z][a-z]?\d*)+\b")
CELL_ANNOTATION_FONT_SIZE = 10
COLORBAR_TEXT_SIZE_DELTA_PT = 3


def fmt_formula(text: str, math_wrapped: bool | None = None) -> str:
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


def set_thick_axes(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(1.8)
    ax.tick_params(axis="both", which="major", width=1.8)
    ax.tick_params(axis="both", which="minor", width=1.8)


def apply_bold_text(ax: plt.Axes) -> None:
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")
    for text in ax.texts:
        text.set_fontweight("bold")
def style_colorbar(cbar: mpl.colorbar.Colorbar) -> None:
    cbar.outline.set_linewidth(1.8)
    cbar.ax.tick_params(axis="both", which="major", width=1.8)
    cbar.ax.tick_params(axis="both", which="minor", width=1.8)
    cbar.ax.yaxis.label.set_fontweight("bold")
    cbar.ax.xaxis.label.set_fontweight("bold")
    for tick in cbar.ax.get_xticklabels() + cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")
    for spine in cbar.ax.spines.values():
        spine.set_linewidth(1.8)


def _is_non_numeric_series(s: pd.Series) -> bool:
    try:
        pd.to_numeric(s)
        return False
    except Exception:
        return True


def _are_numeric_df(df: pd.DataFrame) -> bool:
    try:
        pd.to_numeric(df.stack(), errors="raise")
        return True
    except Exception:
        return False


def find_confmat_file(input_dir: Path, model: str) -> Path:
    expected = f"confmat_{model}_run_row_normalized.csv"
    exact = list(input_dir.rglob(expected))
    if exact:
        return exact[0]

    candidates = []
    for path in input_dir.rglob("*.csv"):
        name = path.name.lower()
        if model.lower() in name and ("confmat" in name or "confusion" in name) and "run" in name and "row" in name and "normalized" in name:
            candidates.append(path)

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) > 1:
        msg = [f"Ambiguous match for {model}. Found multiple candidates:"]
        msg += [f"  - {p}" for p in candidates]
        raise FileNotFoundError("\n".join(msg))

    msg = [f"Missing confusion-matrix CSV for {model}."]
    if candidates:
        msg.append("Candidates:")
        msg += [f"  - {p}" for p in candidates]
    raise FileNotFoundError("\n".join(msg))


def load_confmat(path: Path):
    df = pd.read_csv(path)

    # Handle common index-column patterns
    if df.columns[0].lower().startswith("unnamed"):
        df = df.set_index(df.columns[0])
    elif df.shape[1] == df.shape[0] + 1:
        first_col = df.iloc[:, 0]
        rest = df.iloc[:, 1:]
        if _is_non_numeric_series(first_col) and _are_numeric_df(rest):
            df = df.set_index(df.columns[0])
    elif df.columns[0].lower() in ("class", "label", "labels", "true", "true_class"):
        df = df.set_index(df.columns[0])

    # Extract labels
    x_labels = list(df.columns)
    if isinstance(df.index, pd.RangeIndex) and df.index.name is None:
        if df.shape[0] == df.shape[1]:
            y_labels = list(df.columns)
        else:
            y_labels = list(df.index)
    else:
        y_labels = list(df.index)

    # Numeric matrix
    numeric_df = df.apply(pd.to_numeric, errors="coerce")
    if numeric_df.isna().any().any():
        numeric_df = numeric_df.fillna(0.0)

    M = numeric_df.to_numpy(dtype=float)
    return M, x_labels, y_labels


def normalize_rows_to_percent(M: np.ndarray, label: str) -> np.ndarray:
    M = M.astype(float)
    n_classes = M.shape[0]

    max_val = np.nanmax(M)
    if max_val <= 1.0 + 1e-6:
        M = M * 100.0
    else:
        row_sums = M.sum(axis=1)
        tol = 1e-2 * n_classes
        if max_val <= 100.0 + 1e-6 and np.all(np.abs(row_sums - 100.0) <= tol):
            pass
        else:
            row_sum = M.sum(axis=1, keepdims=True)
            M = np.divide(M, row_sum, out=np.zeros_like(M), where=row_sum != 0) * 100.0

    row_sums_after = M.sum(axis=1)
    print(f"[{label}] value range after normalization: min={np.min(M):.2f}, max={np.max(M):.2f}")
    print(
        f"[{label}] row-sum stats after normalization: min={row_sums_after.min():.2f}, "
        f"mean={row_sums_after.mean():.2f}, max={row_sums_after.max():.2f}"
    )

    return M


def plot_confmats_raster_panels(mats, labels_x, labels_y, out_png: Path, norm, cmap):
    n_classes = max(m.shape[0] for m in mats)
    w_each = max(2.8, 0.35 * n_classes + 1.0)
    h = max(2.6, 0.35 * n_classes + 1.0)
    figsize = (len(mats) * w_each, h)

    fig, axes = plt.subplots(1, len(mats), figsize=figsize, constrained_layout=True)
    fig.patch.set_facecolor("white")
    if len(mats) == 1:
        axes = [axes]

    for idx, (ax, M, title, xlab, ylab) in enumerate(zip(axes, mats, MODELS, labels_x, labels_y)):
        ax.set_facecolor("white")
        ax.imshow(M, cmap=cmap, norm=norm, interpolation="nearest", resample=False, origin="upper", aspect="equal")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(np.arange(len(xlab)))
        ax.set_yticks(np.arange(len(ylab)))
        ax.set_xticklabels([fmt_formula(str(label)) for label in xlab], rotation=45, ha="right")
        ax.set_yticklabels([fmt_formula(str(label)) for label in ylab])
        if idx > 0:
            ax.tick_params(labelleft=False)
        ax.xaxis.label.set_fontsize(ax.xaxis.label.get_fontsize() + 2)
        ax.yaxis.label.set_fontsize(ax.yaxis.label.get_fontsize() + 2)
        ax.title.set_fontsize(ax.title.get_fontsize() + 2)
        for tick in ax.get_xticklabels():
            tick.set_fontsize(tick.get_fontsize() + 2)
        for tick in ax.get_yticklabels():
            tick.set_fontsize(tick.get_fontsize() + 2)

        if M.shape[0] <= 15:
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    val = M[i, j]
                    color = "white" if i == j else "black"
                    ax.text(
                        j,
                        i,
                        f"{val:.0f}",
                        ha="center",
                        va="center",
                        color=color,
                        fontsize=CELL_ANNOTATION_FONT_SIZE,
                        fontweight="bold",
                    )
        set_thick_axes(ax)
        apply_bold_text(ax)

    sm = mcm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    # Match the colorbar to the eight heatmap channel rows, excluding labels.
    fig.canvas.draw()
    # Freeze the constrained layout so saving cannot move the heatmaps away
    # from the manually positioned colorbar.
    fig.set_layout_engine(None)
    right_edge = max(ax.get_position().x1 for ax in axes)
    heatmap_bounds = []
    for ax, M in zip(axes, mats):
        # imshow's data rectangle excludes any extra axes margins; use the
        # displayed image extent so the colorbar covers channel rows only.
        _, y0_data = ax.transData.transform((-0.5, M.shape[0] - 0.5))
        _, y1_data = ax.transData.transform((M.shape[1] - 0.5, -0.5))
        heatmap_bounds.append((y0_data / fig.bbox.height, y1_data / fig.bbox.height))
    y0 = min(bounds[0] for bounds in heatmap_bounds)
    y1 = max(bounds[1] for bounds in heatmap_bounds)
    cbar_ax = fig.add_axes([right_edge + 0.025, y0, 0.035, y1 - y0])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Normalized Accuracy (%)", fontweight="bold", color="black", rotation=270, labelpad=8)
    cbar.ax.yaxis.label.set_fontsize(cbar.ax.yaxis.label.get_fontsize() + COLORBAR_TEXT_SIZE_DELTA_PT)
    cbar.ax.set_facecolor("white")
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontsize(tick.get_fontsize() + 1 + COLORBAR_TEXT_SIZE_DELTA_PT)
    style_colorbar(cbar)
    fig.supxlabel("True Class", color="black", fontsize=14, y=-0.02)
    fig.supylabel("Predicted Class", color="black", fontsize=14)
    for txt in fig.texts:
        txt.set_fontweight("bold")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, format="png", dpi=600, bbox_inches="tight", transparent=False, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Render KNN and RF confusion matrices to PNG.")
    parser.add_argument("--input_dir", required=True, help="Root directory to search for confusion-matrix CSVs.")
    parser.add_argument("--out_png", default="confmats_KNN_RF.png", help="Output PNG path (600 dpi).")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"Input directory not found: {input_dir}", file=sys.stderr)
        sys.exit(1)

    out_png = Path(args.out_png)
    mats = []
    labels_x = []
    labels_y = []

    norm = mcolors.Normalize(vmin=0, vmax=100)
    cmap = mcolors.LinearSegmentedColormap.from_list("white_blue", ["#ffffff", "#0000ff"], N=256)

    for model in MODELS:
        try:
            path = find_confmat_file(input_dir, model)
        except FileNotFoundError as e:
            print(str(e), file=sys.stderr)
            sys.exit(1)

        print(f"Using {model} CSV: {path}")
        M, xlab, ylab = load_confmat(path)
        M = normalize_rows_to_percent(M, model)

        mats.append(M)
        labels_x.append(xlab)
        labels_y.append(ylab)

    plot_confmats_raster_panels(mats, labels_x, labels_y, out_png, norm, cmap)

    print(f"Saved PNG: {out_png} ({out_png.stat().st_size} bytes)")


if __name__ == "__main__":
    mpl.rcParams.update({
        "font.size": 9,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })
    set_global_font()
    main()
