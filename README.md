# E-Nose Gas Classification & H2S Regression

This repo contains analysis scripts for an electronic-nose (16-sensor) dataset. There are two main tracks:

- Multi-gas classification on run/window features (baseline classical + deep models).
- H2S concentration regression with diagnostic-first baselines and model comparisons.

Most scripts are designed as standalone entry points that read CSV/text files and write figures/CSVs to an output directory.

## Contents

- `run_h2s_concentration_regression.py`: end-to-end H2S regression pipeline (feature extraction, LOCO + within-concentration evaluation, diagnostics, model artifacts).
- `fig_h2s_regression_main4.py`: builds the main H2S regression figure (4 representative models) from `baseline_comparison.csv`.
- `baseline_run_window_pipeline_rf.py`: run-level split, windowed augmentation, SVM/KNN/RF + optional CNN/LSTM baselines for multi-gas classification.
- `figure_fingerprint_pca.py` draws a fingerprint heatmap and a PCA or LDA scatter plot from run-level features.
- `plot_metrics_summary.py`: publication-quality metrics summary heatmaps.
- `plot_confmats_5baselines_rasterpanels.py`: rasterized confusion-matrix panels with vector text.
- `tools/`: small data preparation and visualization utilities.

## Environment

Install Python dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

Notes:
- Install PyTorch before importing the classification pipeline, including for classical-only runs.
- Many scripts use absolute default paths (see “Paths & data locations”). Override them or edit the constants for your environment.

## H2S concentration regression

### Expected input

`run_h2s_concentration_regression.py` expects a directory of `*ppm.txt` files. Each file should contain:

- Column 0: time (ms or s)
- Columns 1..K: sensor resistance values (K sensors)
- Filename contains `XXppm` (e.g., `H2S_10ppm.txt`) so the ppm can be parsed

### Run

```bash
python train/run_h2s_concentration_regression.py \
  --data_dir /path/to/h2s_txt \
  --out_dir /path/to/results_h2s_regression \
  --exposure_s 60 \
  --purge_s 120 \
  --n_cycles 10
```

Outputs (written to `--out_dir`):

- `dataset_cycles.csv`: per-cycle features and targets
- `metrics.csv`: global metrics for LOCO + within-concentration schemes
- `fold_predictions.csv`: per-sample predictions for all models
- `per_concentration_errors.csv`: MAE by true concentration
- `baseline_comparison.csv`: baseline vs ML comparisons
- `feature_monotonicity.csv`: Spearman monotonicity per feature
- `diagnostics_dose_response.png`
- `diagnostics_parity_log.png`
- `diagnostics_residuals_by_conc.png`
- `best_model.joblib`
- `feature_schema.json`


### Main H2S regression figure

Run `python fig_h2s_regression_main4.py` from the repository root to redraw the [log-concentration error plot](result/figures/fig_h2s_regression_main4_v3.png) from the [stored regression summary](data/baseline_comparison.csv).

## Reproduce the classification results

The [metrics table](result/metrics_summary.csv) reports means and sample standard deviations across five stratified run-level shuffle splits. Each repeat assigns three runs per gas to training, one to validation and one to testing. All five models fit on 24 runs. Only CNN and LSTM use the eight validation runs for early stopping. The 40 test appearances cover 27 distinct runs. Each gas has only one recording file, so these splits evaluate within-file prediction. The CNN achieved run accuracy **0.8250 ± 0.0685** and macro-F1 **0.7708 ± 0.0859**. The [confusion matrices](result/) pool predictions across splits, with true classes in rows and predictions in columns.

![Run-level means and standard deviations for the five classifiers](result/figures/metrics_summary_viz.png)

The bundled input `data/all_gases_framewise.csv` contains timestamps (`time`), 16 sensor channels, gas labels (`gas_id` and `gas_name`), `run_id`, `t_exposure_start_ms`, and `t_exposure_end_ms`. The pipeline writes summary statistics, confusion matrices and common misclassifications to `--outdir`.

Use Python 3.12.3 with the versions in `requirements.txt`. The reference run used Linux x86-64, PyTorch 2.14.1 on CPU with four threads, and seed 42. CPU kernels and library versions can affect training and early stopping. Run these commands from the repository root to keep new outputs separate from the published results.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python train/baseline_run_window_pipeline_rf.py \
  --csv data/all_gases_framewise.csv --outdir outputs_baseline \
  --phase_mode 3phase --seed 42 --device cpu
python plot_metrics_summary.py --csv outputs_baseline/metrics_summary.csv \
  --out_dir outputs_baseline --include-knn
python plot_confmats_5baselines_rasterpanels.py --input_dir outputs_baseline \
  --out_png outputs_baseline/confmats_KNN_RF.png
```

The classical models use six statistics per channel (96 features). The CNN and LSTM use resampled 253 × 16 sequences. The [CNN run confusion matrix](result/figures/confmat_CNN_run.png) has 33 correct predictions across 40 test appearances.

## Exposure fingerprints, PCA and LDA

Run either command from the repository root. Each writes PNG and PDF figures to `result/figures/` and a score table to `result/`. Use `--csv` to change the input or `--out-dir` to save a separate run. Install Nimbus Roman to match the published figures.

```bash
python tools/postporcess/figure_fingerprint_pca.py --method pca
python tools/postporcess/figure_fingerprint_pca.py --method lda
```

The [heatmap](result/figures/figure_fingerprint_pca.png) uses AUC, initial slope and saturation response (48 features). The script compares three standardized feature sets using the explained variance of PC1 and PC2 plus 0.25 times the silhouette coefficient computed with gas labels. The selected [PCA plot](result/figures/figure_pca_only.png) uses saturation response and AUC (32 features). PC1 and PC2 explain 84.03% and 12.02% of the variance. [PCA data](result/pca_scores.csv) include the selected features before standardization and both component scores for each run.

The [LDA plot](result/figures/figure_lda_only.png) and [combined figure](result/figures/figure_fingerprint_lda.png) use the same colors for gas types and marker sizes for concentrations in ppm. Linear discriminant analysis uses the same 32 standardized features as the published PCA plot and fits all 40 runs using gas type as the class label. LD1 and LD2 account for 94.53% and 5.02% of the discriminative variance. These percentages describe the fitted projection and do not measure predictive accuracy. Some points overlap. The [LDA table](result/lda_scores.csv) lists every run, its unscaled features and its two scores.

### Exploratory analysis of exposure and recovery with shrinkage LDA

Run `python tools/postporcess/figure_shrinkage_lda.py` to recreate the [standalone plot](figure/figure_shrinkage_lda_only.png), [vector PDF](figure/figure_shrinkage_lda_only.pdf) and [run scores](figure/shrinkage_lda_scores.csv). The plot follows the layout of `figure/figure_pca_only.pdf`.

The supervised projection uses all 40 runs and their gas labels for exploratory visualization. It provides no independent test of gas selectivity. Each run uses the first 10 seconds after exposure onset as a reference. This interval can already contain a sensor response. For each sensor, the script computes the relative change in mean resistance over 10–20, 25–35, 50–60, 60–70, 90–100 and 165–175 seconds after exposure begins. It L2-normalizes each 96-element response vector, standardizes each feature across runs and fits LDA with automatic shrinkage and the eigenvalue solver. The two reported ratios sum to more than 100% on this dataset, so the axes show LD1 and LD2 without percentages.

## Reference-window sensitivity and input ablation

The [paper](E_Nose.pdf) and [LaTeX source](E_Nose_Rewritten.tex) report the additional experiments in Appendices A and B. From the repository root, run

```bash
OPENBLAS_NUM_THREADS=1 python tools/postporcess/reference_sensitivity.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python train/reference_experiments.py
```

The scripts write to `outputs/reference/`. The [response summary](result/reference/response.csv) compares 0–2, 0–5 and 0–10 s references. It reports absolute relative responses in percent and rank correlations of pairwise distances in the fitted LDA plots. The [classification summary](result/reference/classification.csv), [scores by split](result/reference/run_metrics_by_split.csv) and [run assignments](result/reference/partitions.csv) use the same five splits as the main classifiers.

| Condition | Input |
| --- | --- |
| A | Raw resistance. A reference duration of zero in the CSV means no normalization. |
| B | Per-channel relative response `(R - R0) / R0` before windowing, with 2, 5 or 10 s references. |
| C | The 16 reference values from 0–10 s repeated for each window and held constant over time for CNN and LSTM. |
| C_unique | A check of C with one vector per run for KNN, RF and SVM. |

RF correctly classified all 40 test appearances from reference values alone, including in the one-vector check. The reference can encode file-specific offsets and early gas responses. Their contributions cannot be separated with one recording per gas.

## Tools

Utilities under `tools/` help with data preparation and inspection:

- `tools/fuse_data.py`: add metadata columns to per-gas files.
- `tools/fuse_csv.py`: merge per-gas CSVs into `all_gases_framewise.csv`.
- `tools/plot_16_sensors.py`: quick 16-sensor time-series plots.
- `tools/plot_16_sensors_skip_flush600s.py`: same as above with initial flush trimming.
- `tools/drop_flush_prefix.py`: drop initial flush seconds from a raw file.
- `tools/trim_tail.py`: truncate a file to a target duration.
- `tools/strip_time00.py`: fix time tokens with leading zeros.
- `tools/test_csv.py`: sanity-check run-level stratified split counts.

## Paths & data locations

Several scripts use absolute default paths under `/home/chunzhi/Desktop/nose/Network/...`. If you run elsewhere:

1. Pass CLI arguments where available (recommended).
2. Otherwise edit the constants at the top of the script.

## Repro tips

- Set `--seed` on the pipelines for repeatable splits and model behavior.
- For LOCO evaluation in H2S regression, per-fold R² is invalid (targets are constant per fold). The pipeline computes global metrics on concatenated predictions instead.

## License

MIT
