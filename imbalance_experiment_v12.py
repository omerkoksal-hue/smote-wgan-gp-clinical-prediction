"""
imbalance_experiment_v12.py -- controlled class-imbalance experiment.

Question: does the effect of SMOTE / WGAN-GP change when the imbalance becomes severe and everything
else stays the same? All patients without the outcome are kept; patients with the outcome are randomly
removed until the requested imbalance ratio (without : with outcome) is reached.

    dataset          ratio   patients with the outcome left
    pima             5:1     100       10:1   50
    breast_cancer    5:1      71       10:1   36
    heart            5:1      32       (10:1 would leave 16 and is not allowed, see MIN_POSITIVES)

The evaluation is the MAIN protocol of imbalanced_v12_inner_cv.py: run_nested_cv() is imported and
called unchanged (same classifiers, grids, WGAN-GP candidates, inner 5-fold CV and threshold rule).

Design
  * 15 repeats x stratified 3-fold CV = 45 outer folds per dataset and ratio, as in the main analysis.
  * Every repeat uses a NEW random subset of the patients with the outcome, so the results do not depend
    on one lucky or unlucky subset.
  * Subsets are nested: the patients used at 10:1 are part of those used at 5:1 in the same repeat.
  * After every repeat the results are written to disk. If the run stops, start it again with the same
    command plus --resume <run folder>; finished repeats are skipped.

Usage (about 4 hours per dataset:ratio pair on the CPU VM):
    python imbalance_experiment_v12.py --deterministic --plan pima:5 pima:10
    python imbalance_experiment_v12.py --deterministic --plan heart:5 breast_cancer:5 breast_cancer:10
Resume (same --plan):
    python imbalance_experiment_v12.py --deterministic --plan ... --resume runs/imbalance_YYYYMMDD_HHMMSS
"""
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch

import imbalanced_v12_inner_cv as M

AUGMENTATIONS = ['none', 'smote', 'wgan_gp']
MIN_POSITIVES = 30          # fixed before the run: at least 10 patients with the outcome per outer test fold


def model_builders():
    """Same builders as run_benchmark_for_dataset() in imbalanced_v12_inner_cv.py."""
    return {
        'LightGBM': lambda seed: M.lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05,
                                                      random_state=seed, verbosity=-1),
        'XGBoost': lambda seed: M.XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=4,
                                                random_state=seed, eval_metric='logloss'),
        'RF': lambda seed: M.RandomForestClassifier(n_estimators=200, max_depth=None,
                                                    random_state=seed, n_jobs=-1),
        'SVM': lambda seed: M.CalibratedClassifierCV(
            M.SVC(kernel='rbf', probability=False, random_state=seed), cv=3, method='sigmoid'),
        'LR': lambda seed: M.LogisticRegression(max_iter=1000, random_state=seed),
    }


def thin_positives(y, ratio, repeat, seed):
    """Row indices (sorted) of all negatives plus round(n_neg / ratio) positives.

    The permutation depends only on (seed, repeat), so a higher ratio takes a subset of a lower one."""
    y = np.asarray(y)
    neg, pos = np.where(y == 0)[0], np.where(y == 1)[0]
    n_pos = int(round(len(neg) / ratio))
    if n_pos > len(pos):
        raise ValueError(f'Ratio {ratio} needs {n_pos} positives, only {len(pos)} available.')
    if n_pos < MIN_POSITIVES:
        raise ValueError(f'Ratio {ratio} would leave {n_pos} positives; the minimum is {MIN_POSITIVES}.')
    order = np.random.RandomState(seed + 7919 * (repeat + 1)).permutation(pos)
    return np.sort(np.concatenate([neg, order[:n_pos]]))


def run_repeat(X, y, dataset, ratio, repeat, seed, builders, impute_cols):
    """One repeat (3 outer folds) -> (results, predictions, qc)."""
    rows = thin_positives(y, ratio, repeat, seed)
    Xs, ys = X.iloc[rows], y.iloc[rows]
    sink = []
    # base_seed differs by 1000 between repeats, so fold seeds (base_seed + 1..3) never collide.
    res, qc = M.run_nested_cv(Xs, ys, builders, AUGMENTATIONS, n_splits=3, n_repeats=1,
                              inner_folds=M.INNER_FOLDS, base_seed=seed + 1000 * repeat,
                              wgan_gp_search_space=M.WGAN_GP_SEARCH_SPACE,
                              impute_zero_col_indices=impute_cols, feature_names=X.columns.tolist(),
                              search_n_iter=M.N_SEARCH_ITER, prediction_sink=sink)
    pred = pd.concat(sink, ignore_index=True)
    pred['row'] = rows[pred['row'].values]        # back to row numbers of the loaded data
    for d in (res, pred, qc):
        if d is not None:
            d['fold'] += 3 * repeat               # 1..45 over all repeats
            d.insert(0, 'repeat', repeat)
            d.insert(0, 'imbalance_ratio', ratio)
            d.insert(0, 'dataset', dataset)
    return res, pred, qc


def atomic_csv(df, path):
    tmp = path + '.tmp'
    df.to_csv(tmp, index=False, compression='gzip' if path.endswith('.gz') else None)
    os.replace(tmp, path)


def parse_plan(items):
    plan = []
    for it in items:
        key, _, ratio = it.partition(':')
        if key not in M.DATASETS or not ratio:
            sys.exit(f'[STOP] {it!r} is not DATASET:RATIO with a dataset from {list(M.DATASETS)}.')
        plan.append((key, float(ratio)))
    return plan


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--plan', nargs='+', required=True, metavar='DATASET:RATIO',
                    help='for example: heart:5 breast_cancer:5 breast_cancer:10')
    ap.add_argument('--repeats', type=int, default=15)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--deterministic', action='store_true')
    ap.add_argument('--resume', default=None, help='existing run folder to continue')
    ap.add_argument('--output-root', default=os.path.join(M.DATA_DIR, 'runs'))
    return ap.parse_args(argv)


def main():
    a = parse_args()
    if a.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    plan = parse_plan(a.plan)
    keys = list(dict.fromkeys(k for k, _ in plan))
    data = {k: M.DATASETS[k]['loader']() for k in keys}
    for k, r in plan:
        thin_positives(data[k][1], r, 0, a.seed)      # stops here if a ratio is not possible
    config = {'plan': [f'{k}:{r:g}' for k, r in plan], 'seed': a.seed, 'deterministic': a.deterministic,
              'data_md5': {k: hashlib.md5(pd.util.hash_pandas_object(data[k][0].assign(_y=data[k][1].values), index=False)
                                          .values.tobytes()).hexdigest() for k in keys},
              'versions': M._library_versions(), 'device': str(M.DEVICE)}
    if a.resume:
        run_dir = os.path.abspath(a.resume)
        cfg = os.path.join(run_dir, 'config.jtxt')
        if not os.path.exists(cfg):             # run folder created before the rename
            cfg = os.path.join(run_dir, 'config.json')
        old = json.load(open(cfg, encoding='utf-8'))
        changed = [k for k in config if old.get(k) != config[k]]
        if changed:
            sys.exit(f'[STOP] Cannot resume: {changed} differ from the original run in {run_dir}.')
    else:
        run_dir = os.path.join(a.output_root, 'imbalance_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
        os.makedirs(run_dir)
        with open(os.path.join(run_dir, 'config.jtxt'), 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
    parts = os.path.join(run_dir, 'parts')
    os.makedirs(parts, exist_ok=True)
    log = open(os.path.join(run_dir, 'run.log'), 'a', encoding='utf-8')
    sys.stdout, sys.stderr = M._Tee(sys.__stdout__, log), M._Tee(sys.__stderr__, log)
    print(f"[INFO] {datetime.now():%Y-%m-%d %H:%M:%S} run folder: {os.path.basename(run_dir)} | config: {config}")

    impute = {k: [data[k][0].columns.get_loc(c) for c in (M.DATASETS[k].get('zero_as_missing_columns') or [])] for k in keys}
    for k, r in plan:
        yy = data[k][1].values[thin_positives(data[k][1], r, 0, a.seed)]
        print(f'[INFO] {k} {r:g}:1 -> {int((yy == 0).sum())} without and {int(yy.sum())} with the outcome')
    todo = [(d, r, k) for d, r in plan for k in range(a.repeats)]
    durations = []
    for i, (ds, ratio, k) in enumerate(todo, 1):
        stem = os.path.join(parts, f'{ds}_ir{ratio:g}_rep{k:02d}')
        if os.path.exists(stem + '_done'):
            print(f'[SKIP] {ds} {ratio:g}:1 repeat {k + 1}/{a.repeats} is already finished')
            continue
        t = time.time()
        res, pred, qc = run_repeat(*data[ds], ds, ratio, k, a.seed, model_builders(), impute[ds])
        atomic_csv(res, stem + '_results.csv')
        atomic_csv(pred, stem + '_predictions.csv.gz')
        if qc is not None:
            atomic_csv(qc, stem + '_qc.csv')
        open(stem + '_done', 'w').close()
        durations.append((time.time() - t) / 60)
        left = np.mean(durations) * (len(todo) - i)
        print(f'[DONE] {ds} {ratio:g}:1 repeat {k + 1}/{a.repeats} in {durations[-1]:.1f} min | about {left / 60:.1f} h left')

    def collect(suffix):
        files = [os.path.join(parts, f'{d}_ir{r:g}_rep{k:02d}{suffix}') for d, r, k in todo]
        return pd.concat([pd.read_csv(f) for f in files if os.path.exists(f)], ignore_index=True)
    atomic_csv(collect('_results.csv'), os.path.join(run_dir, 'imbalance_results.csv'))
    atomic_csv(collect('_predictions.csv.gz'), os.path.join(run_dir, 'imbalance_predictions.csv.gz'))
    atomic_csv(collect('_qc.csv'), os.path.join(run_dir, 'imbalance_wgan_gp_qc.csv'))
    print(f"[OK] {datetime.now():%Y-%m-%d %H:%M:%S} finished. Results are in {os.path.basename(run_dir)}")


if __name__ == '__main__':
    main()
