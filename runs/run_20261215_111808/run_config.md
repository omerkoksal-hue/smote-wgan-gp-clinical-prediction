# Run manifest: imbalanced_v12_legacy_v9.py

- **Started:** 2026-12-15 11:18:08
- **Finished:** 2026-12-15 16:05:11
- **Total elapsed:** 287.0 min (4:47:02)
- **Device used for WGAN-GP:** cpu

## CLI arguments used

- `--datasets`: `None`
- `--deterministic`: `True`
- `--n-repeats`: `15`
- `--n-splits`: `3`
- `--no-impute`: `False`
- `--output-root`: `None`
- `--search-cv`: `3`
- `--search-iter`: `5`
- `--seed`: `42`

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

- RandomizedSearchCV: `n_iter=5`, `cv=3` (per fold, per model)
  - **LightGBM**: `{'n_estimators': [100, 200], 'learning_rate': [0.01, 0.05, 0.1], 'num_leaves': [15, 31]}`
  - **XGBoost**: `{'n_estimators': [100, 200], 'learning_rate': [0.01, 0.05, 0.1], 'max_depth': [3, 4, 6]}`
  - **RF**: `{'n_estimators': [100, 200, 300], 'max_depth': [None, 10, 20], 'min_samples_leaf': [1, 2, 4]}`
  - **SVM**: `{'estimator__C': [0.1, 1, 10], 'estimator__gamma': ['scale', 'auto']}`
  - **LR**: `{'C': [0.01, 0.1, 1, 10]}`

## WGAN-GP search space (per outer fold; selected on inner-val by PR-AUC)

- `{'learning_rate': 0.0001, 'epochs': 500, 'batch_size': 32}`
- `{'learning_rate': 0.0002, 'epochs': 500, 'batch_size': 32}`
- `{'learning_rate': 0.0002, 'epochs': 800, 'batch_size': 64}`
- `{'learning_rate': 0.0001, 'epochs': 800, 'batch_size': 64}`

## Per-dataset results

### Pima Indians Diabetes

- Rows: 768
- Zero-as-missing imputed columns: `['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']`
- WGAN-GP per-fold config selection counts: `{'lr0.0002_ep500_bs32': 16, 'lr0.0001_ep500_bs32': 13, 'lr0.0002_ep800_bs64': 10, 'lr0.0001_ep800_bs64': 6}`
- WGAN-GP synthetic QC: 0/8 feature(s) flagged (mean over per-fold generators: >5% synthetic values outside the real min/max range) -- see `pima_wgan_gp_synthetic_qc.csv`
- Best combo: **RF + none** (F1=0.676, AUC=0.832)
- Illustrative-split Brier score: 0.1651
- Elapsed: 96.8 min

### Heart Disease (UCI)

- Rows: 297
- Zero-as-missing imputed columns: `none`
- WGAN-GP per-fold config selection counts: `{'lr0.0002_ep500_bs32': 17, 'lr0.0001_ep500_bs32': 11, 'lr0.0002_ep800_bs64': 11, 'lr0.0001_ep800_bs64': 6}`
- WGAN-GP synthetic QC: 7/13 feature(s) flagged (mean over per-fold generators: >5% synthetic values outside the real min/max range) -- see `heart_wgan_gp_synthetic_qc.csv`
- Best combo: **RF + none** (F1=0.792, AUC=0.906)
- Illustrative-split Brier score: 0.1050
- Elapsed: 92.1 min

### Breast Cancer Wisconsin

- Rows: 569
- Zero-as-missing imputed columns: `none`
- WGAN-GP per-fold config selection counts: `{'lr0.0002_ep800_bs64': 18, 'lr0.0001_ep500_bs32': 14, 'lr0.0001_ep800_bs64': 7, 'lr0.0002_ep500_bs32': 6}`
- WGAN-GP synthetic QC: 0/30 feature(s) flagged (mean over per-fold generators: >5% synthetic values outside the real min/max range) -- see `breast_cancer_wgan_gp_synthetic_qc.csv`
- Best combo: **SVM + none** (F1=0.954, AUC=0.994)
- Illustrative-split Brier score: 0.0253
- Elapsed: 98.1 min

## Documented methodological limitations

- Threshold selection uses a single inner-train/inner-val split per outer fold, not a full inner k-fold, to keep WGAN-GP training cost manageable.
- WGAN-GP's hyperparameters (learning_rate/epochs/batch_size) are selected PER outer fold from 4 candidates on that fold's inner-val split (PR-AUC, fixed LightGBM scorer); latent_dim is fixed at 16 and not searched. The inner-val split is thus used both for config selection and for threshold selection.
- Augmentation (SMOTE / WGAN-GP) is applied BEFORE the classical models' RandomizedSearchCV cuts its own CV folds, so that search's validation folds contain synthetic samples (outer-test is never touched, but search scores are optimistic for the augmented conditions).
- The threshold is chosen with the inner model and applied to a different outer model (different hyperparameters / GAN draw).
- The 45 outer folds come from repeated stratified k-fold CV over the same dataset and are correlated, not independent -- relevant if p-values from the companion statistical-analysis script are reported (see its own REPEATED_CV_CAVEAT).
