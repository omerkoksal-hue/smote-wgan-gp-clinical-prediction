# SMOTE and WGAN-GP in clinical prediction: a leakage-controlled benchmark

Code, data files and result files for:

> O. Koksal, "Evaluation protocol, not augmentation, drives apparent gains: SMOTE and WGAN-GP in clinical prediction," manuscript, 2026.

The study compares no augmentation, SMOTE and WGAN-GP with five classifiers (logistic regression, SVM, random forest, XGBoost, LightGBM) in 15 x 3-fold nested cross-validation. Two evaluation protocols are run on the same outer folds. A further experiment thins the positive class to create more severe imbalance.

An earlier conference study (MLAIA 2026) covered the Pima Indians Diabetes data only; its code is at https://github.com/okoksal/data_augmentation_diabetes_dataset.

## Folder contents

| Path | Content |
|---|---|
| `imbalanced_v12_inner_cv.py` | Main protocol: every selection step uses an inner five-fold cross-validation |
| `imbalanced_v12_legacy_v9.py` | Comparison protocol (single hold-out split; the earlier protocol of the conference paper) |
| `imbalance_experiment_v12.py` | Controlled imbalance experiment; calls the main protocol unchanged |
| `nested_cv_statistical_analysis_v12.py` | Nadeau-Bengio, Wilcoxon, Friedman and bootstrap analyses with Holm adjustment |
| `calibration_analysis_v12.py` | Mean predicted risk, calibration intercept and slope, Brier score |
| `protocol_comparison_figures_v12.py` | Comparison of the two protocols; Figs. 1 and 3 |
| `threshold_imbalance_analysis_v12.py` | Default and tuned thresholds, thinned datasets; Fig. 2 |
| `reproduce_analyses.py` | Regenerates `results/` from `runs/` |
| `make_heart_cleveland.py` | Builds `heart_cleveland.csv` from the UCI file |
| `test_*.py` | Unit tests |
| `runs/` | Outputs of the benchmark runs: per-fold results, outer-test predictions, run manifests, logs |
| `results/` | Statistical and calibration analyses, figures |

Diagnostic plots written by the benchmark scripts are not stored. Local folder paths were removed from the logs.

## Runs

| Folder | Protocol | Data |
|---|---|---|
| `run_20261214_223909` | Main | All three datasets |
| `run_20261215_111808` | Comparison | All three datasets |
| `run_20261215_162000` | Main, zeros not treated as missing | PID |
| `imbalance_20261223_235200` | Main | PID thinned to 5:1 and 10:1 |
| `imbalance_20261224_103331` | Main | Heart disease thinned to 5:1; WDBC thinned to 5:1 and 10:1 |

## Installation

Python 3.11, CPU only:

```
pip install -r requirements.txt
python -m pytest
```

Results, in particular those of WGAN-GP and XGBoost, can change with library versions.

## Reproducing the results

**Analyses only** (a few minutes, from the stored run outputs):

```
python reproduce_analyses.py
```

**Full benchmark** (times are from a CPU-only virtual machine):

```
python imbalanced_v12_inner_cv.py --deterministic --save-predictions              # about 12 h
python imbalanced_v12_legacy_v9.py --deterministic                                # about 5 h
python imbalanced_v12_inner_cv.py --datasets pima --no-impute --deterministic     # about 4 h
python imbalance_experiment_v12.py --deterministic --plan pima:5 pima:10          # about 8 h
python imbalance_experiment_v12.py --deterministic --plan heart:5 breast_cancer:5 breast_cancer:10   # about 12 h
```

New runs are written to `runs/<name>_<date>_<time>/`. The run `imbalance_20261223_235200` was written by an earlier version of the script and has no `dataset` column; the analysis script handles both formats. In `config.jtxt` of the second imbalance run, `data_md5` is a checksum of the loaded table, not of the CSV file.

An interrupted imbalance experiment continues with `--resume <run folder>`.

## Data

| File | Source | Rows (negative / positive) | MD5 |
|---|---|---|---|
| `diabetes.csv` | Pima Indians Diabetes, public copy from github.com/jbrownlee/Datasets | 768 (500 / 268) | `f8183aa843a1f37607d7bc1131626f1b` |
| `heart_cleveland.csv` | UCI Heart Disease, `processed.cleveland.data`; six rows with missing values removed | 297 (160 / 137) | `27d1212464d3494a17b4eb40583b499b` |
| `breast_cancer.csv` | Breast Cancer Wisconsin (Diagnostic) | 569 (357 / 212) | `302d2ae7ad430a4ae5e6ea0e6a5eab8f` |

The `heart.csv` file distributed on Kaggle is not used: its outcome is reversed relative to the UCI file, and missing values are coded as ordinary categories. The data files belong to their original providers and are not covered by the MIT license of the code; please cite the original sources.

## Citation

This release (v1.0.0) is archived at Zenodo: https://doi.org/10.5281/zenodo.25807022

See [`CITATION.cff`](CITATION.cff). GitHub shows it under "Cite this repository".

## License

The code is available under the [MIT License](LICENSE).

## Notes on names

`pima`, `heart` and `breast_cancer` in file names correspond to PID, Heart disease and WDBC in the paper. "Legacy" and "v9" in file names refer to the comparison protocol.
