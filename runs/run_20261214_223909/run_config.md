# Run manifest: imbalanced_v12_inner_cv.py

- **Started:** 2026-12-14 22:39:09
- **Finished:** 2026-12-15 10:33:16
- **Total elapsed:** 714.1 min (11:54:07)
- **Device used for WGAN-GP:** cpu

## CLI arguments used

- `--datasets`: `None`
- `--deterministic`: `True`
- `--inner-folds`: `5`
- `--n-repeats`: `15`
- `--n-splits`: `3`
- `--no-impute`: `False`
- `--output-root`: `None`
- `--save-predictions`: `True`
- `--search-iter`: `5`
- `--seed`: `42`

## Data files (MD5)

- pima: `diabetes.csv` md5 `f8183aa843a1f37607d7bc1131626f1b`
- heart: `heart_cleveland.csv` md5 `27d1212464d3494a17b4eb40583b499b`
- breast_cancer: `breast_cancer.csv` md5 `302d2ae7ad430a4ae5e6ea0e6a5eab8f`

## Library versions

- python: `3.11.17`
- torch: `2.14.1+cpu`
- scikit-learn: `1.9.1`
- imbalanced-learn: `0.14.2`
- xgboost: `3.2.0`
- lightgbm: `4.6.0`
- pandas: `3.0.6`
- numpy: `2.4.6`
- scipy: `1.17.1`

## Hyperparameter search spaces (classical models)

- Randomized candidate search: `n_iter=5` candidates per outer fold/model/augmentation, scored by pooled out-of-fold PR-AUC over an inner `5`-fold CV (augmentation fitted on each inner-train part only; scoring on real inner-val rows only)
  - **LightGBM**: `{'n_estimators': [100, 200], 'learning_rate': [0.01, 0.05, 0.1], 'num_leaves': [15, 31]}`
  - **XGBoost**: `{'n_estimators': [100, 200], 'learning_rate': [0.01, 0.05, 0.1], 'max_depth': [3, 4, 6]}`
  - **RF**: `{'n_estimators': [100, 200, 300], 'max_depth': [None, 10, 20], 'min_samples_leaf': [1, 2, 4]}`
  - **SVM**: `{'estimator__C': [0.1, 1, 10], 'estimator__gamma': ['scale', 'auto']}`
  - **LR**: `{'C': [0.01, 0.1, 1, 10]}`

## WGAN-GP search space (per outer fold; selected by pooled inner-CV out-of-fold PR-AUC)

- `{'learning_rate': 0.0001, 'epochs': 500, 'batch_size': 32}`
- `{'learning_rate': 0.0002, 'epochs': 500, 'batch_size': 32}`
- `{'learning_rate': 0.0002, 'epochs': 800, 'batch_size': 64}`
- `{'learning_rate': 0.0001, 'epochs': 800, 'batch_size': 64}`

## Per-dataset results

### Pima Indians Diabetes

- Rows: 768
- Zero-as-missing imputed columns: `['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']`
- WGAN-GP per-fold config selection counts: `{'lr0.0002_ep500_bs32': 14, 'lr0.0002_ep800_bs64': 11, 'lr0.0001_ep800_bs64': 11, 'lr0.0001_ep500_bs32': 9}`
- WGAN-GP synthetic QC: 0/8 feature(s) flagged (mean over per-fold generators: >5% synthetic values outside the real min/max range) -- see `pima_wgan_gp_synthetic_qc.csv`
- Best combo: **RF + wgan_gp** (F1=0.688, AUC=0.829)
- Illustrative-split Brier score: 0.1629
- Elapsed: 239.5 min

### Heart Disease (UCI)

- Rows: 297
- Zero-as-missing imputed columns: `none`
- WGAN-GP per-fold config selection counts: `{'lr0.0002_ep800_bs64': 20, 'lr0.0002_ep500_bs32': 10, 'lr0.0001_ep800_bs64': 9, 'lr0.0001_ep500_bs32': 6}`
- WGAN-GP synthetic QC: 7/13 feature(s) flagged (mean over per-fold generators: >5% synthetic values outside the real min/max range) -- see `heart_wgan_gp_synthetic_qc.csv`
- Best combo: **LR + smote** (F1=0.808, AUC=0.905)
- Illustrative-split Brier score: 0.0948
- Elapsed: 233.7 min

### Breast Cancer Wisconsin

- Rows: 569
- Zero-as-missing imputed columns: `none`
- WGAN-GP per-fold config selection counts: `{'lr0.0002_ep800_bs64': 24, 'lr0.0001_ep800_bs64': 10, 'lr0.0001_ep500_bs32': 6, 'lr0.0002_ep500_bs32': 5}`
- WGAN-GP synthetic QC: 2/30 feature(s) flagged (mean over per-fold generators: >5% synthetic values outside the real min/max range) -- see `breast_cancer_wgan_gp_synthetic_qc.csv`
- Best combo: **LR + none** (F1=0.965, AUC=0.994)
- Illustrative-split Brier score: 0.0213
- Elapsed: 241.0 min

## Documented methodological limitations

- Inner CV: 5-fold stratified CV inside every outer-train set; its pooled out-of-fold predictions drive WGAN-GP config selection, classifier hyperparameter selection and the F1-optimal decision threshold. The final model is refit on the whole (augmented) outer-train set; its WGAN-GP is a different random draw than the inner ones, so a small probability-scale mismatch between threshold and final model can remain (see the `collapsed`, `oof_pos_rate` and `test_pos_rate` columns).
- WGAN-GP's latent_dim is fixed at 16 and not searched; the 4 candidate configs are scored with a fixed default LightGBM, not with each final classifier.
- The classifier hyperparameter search samples n_iter candidates from small grids (not exhaustive) and scores PR-AUC, not the F1 at the final threshold.
- The 45 outer folds come from repeated stratified k-fold CV over the same dataset and are correlated, not independent -- relevant if p-values from the companion statistical-analysis script are reported (see its own REPEATED_CV_CAVEAT).
