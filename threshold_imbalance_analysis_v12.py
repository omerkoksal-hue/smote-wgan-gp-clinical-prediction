"""
threshold_imbalance_analysis_v12.py -- post hoc analyses for the journal paper.

(A) Default vs tuned threshold: F1 contrasts at 0.5 and at the tuned threshold, from the outer-test
    predictions of the main run (three datasets). No model is refitted.
(B) Controlled imbalance: the same contrasts, PR-AUC and mean predicted risk for the thinned datasets
    (one or more output folders of imbalance_experiment_v12.py), next to the full data. Also draws Fig. 2.

Usage:
    python threshold_imbalance_analysis_v12.py runs/run_20261214_223909 [--imbalance runs/imbalance_... [runs/imbalance_... ...]] [--outdir post_hoc_v12]

Holm adjustment: within the 15 within-classifier contrasts of each dataset (or ratio) and threshold rule.
"""
import argparse
import os
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

import nested_cv_statistical_analysis_v12 as N

MODELS = ['LR', 'SVM', 'RF', 'XGBoost', 'LightGBM']
RATIO = 0.5          # n_test / n_train of 3-fold CV


def fold_metrics(pred):
    """fold x (metric, model, augmentation) table."""
    rows = []
    for (f, m, a), g in pred.groupby(['fold', 'model', 'augmentation']):
        y, p = g.y_true.values, g.prob.values
        rows.append(dict(fold=f, model=m, augmentation=a,
                         f1_default=f1_score(y, p >= 0.5, zero_division=0),
                         f1_tuned=f1_score(y, p >= g.threshold.iloc[0], zero_division=0),
                         pr_auc=average_precision_score(y, p), auc_roc=roc_auc_score(y, p),
                         recall_default=(p[y == 1] >= 0.5).mean(), risk_gap=p.mean() - y.mean()))
    return pd.DataFrame(rows).pivot(index='fold', columns=['model', 'augmentation'])


def contrasts(T, label, n_boot):
    out = []
    for metric in ['f1_default', 'f1_tuned', 'pr_auc', 'auc_roc', 'recall_default', 'risk_gap']:
        block, rng = [], np.random.RandomState(0)
        for m in MODELS:
            for x, y in N.AUG_PAIRS:
                a, b = T[(metric, m, x)], T[(metric, m, y)]
                s = N.paired_summary((a - b).values, (T.index.values - 1) // 3, RATIO, rng, n_boot)
                block.append(dict(data=label, metric=metric, model=m, contrast=f'{x} - {y}', mean_a=a.mean(), mean_b=b.mean(), **s))
        block = pd.DataFrame(block)
        block['p_holm_nb'] = N.holm(block.p_nadeau_bengio)
        block['p_holm_repeat'] = N.holm(block.p_wilcoxon_repeat)
        out.append(block)
    return pd.concat(out, ignore_index=True)


def summary(C):
    rows = []
    for (d, metric, c), g in C[C.contrast.str.endswith('none')].groupby(['data', 'metric', 'contrast'], sort=False):
        rows.append(dict(data=d, metric=metric, contrast=c, mean_none=g.mean_b.mean(), mean_diff=g.mean_diff.mean(),
                         min_diff=g.mean_diff.min(), max_diff=g.mean_diff.max(), n_positive=int((g.mean_diff > 0).sum()),
                         nb_ci_lo_min=g.ci_nb_lo.min(), nb_ci_hi_max=g.ci_nb_hi.max(),
                         n_sig_nb=int((g.p_nadeau_bengio < .05).sum()), n_sig_nb_holm=int((g.p_holm_nb < .05).sum()),
                         n_sig_repeat_holm=int((g.p_holm_repeat < .05).sum())))
    return pd.DataFrame(rows)


def fig3(C, outdir):
    """Mean effect of each method vs no augmentation, by dataset (rows) and imbalance ratio (thin lines: classifiers)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [('PID', ['PID 1.87:1', 'PID 5:1', 'PID 10:1'], ['1.87:1', '5:1', '10:1']),
            ('Heart disease', ['Heart disease', 'Heart disease 5:1'], ['1.17:1', '5:1']),
            ('WDBC', ['WDBC', 'WDBC 5:1', 'WDBC 10:1'], ['1.68:1', '5:1', '10:1'])]
    panels = [('f1_default', 'F1 at threshold 0.5', 'ΔF1'), ('f1_tuned', 'F1 at tuned threshold', 'ΔF1'),
              ('risk_gap', 'Mean predicted risk', 'Δ mean predicted risk')]
    fig, axes = plt.subplots(3, 3, figsize=(7.1, 6.0), sharey=True)
    for i, (name, data, ticks) in enumerate(rows):
        for j, (metric, title, ylab) in enumerate(panels):
            ax = axes[i, j]
            ax.axhline(0, color='#999999', lw=.8)
            for aug, lab, col, mk in (('smote', 'SMOTE', '#2a78d6', 'o'), ('wgan_gp', 'WGAN-GP', '#eb6834', 's')):
                g = C[(C.metric == metric) & (C.contrast == f'{aug} - none')]
                t = g.pivot(index='data', columns='model', values='mean_diff').loc[data]
                ax.plot(range(len(data)), t.values, color=col, lw=.8, alpha=.35)
                ax.plot(range(len(data)), t.mean(axis=1), color=col, lw=2.2, marker=mk, ms=5.5, label=lab)
            ax.set_title(f'({"abcdefghi"[3 * i + j]}) {name}: {title[0].lower() + title[1:] if metric == "risk_gap" else title}', fontsize=8)
            ax.set_ylabel(ylab, fontsize=8)
            ax.set_xlim(-.2, 2.2)
            ax.set_xticks(range(len(data)), ticks)
            if i == 2:
                ax.set_xlabel('Imbalance ratio', fontsize=8.5)
            ax.tick_params(labelsize=8, labelleft=True)
            ax.yaxis.set_major_formatter(lambda v, _: f'{v:.1f}'.replace('-', '−'))
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
    axes[0, 1].legend(frameon=False, fontsize=8.5, loc='upper left')
    fig.tight_layout(w_pad=1.2, h_pad=1.2)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(outdir, f'Fig2.{ext}'), dpi=400, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('main_run')
    ap.add_argument('--imbalance', nargs='+', default=[], help='one or more imbalance run folders')
    ap.add_argument('--outdir', default='post_hoc_v12')
    ap.add_argument('--n-boot', type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    parts = []
    for key, label in (('pima', 'PID 1.87:1'), ('heart', 'Heart disease'), ('breast_cancer', 'WDBC')):
        pred = pd.read_csv(os.path.join(a.main_run, f'{key}_outer_test_predictions.csv.gz'))
        parts.append(contrasts(fold_metrics(pred), label, a.n_boot))
    names = {'pima': 'PID', 'heart': 'Heart disease', 'breast_cancer': 'WDBC'}
    for folder in a.imbalance:
        pred = pd.read_csv(os.path.join(folder, 'imbalance_predictions.csv.gz'))
        if 'dataset' not in pred:            # the first run (PID only) was written without this column
            pred['dataset'] = 'pima'
        for (key, r), g in pred.groupby(['dataset', 'imbalance_ratio']):
            if g.repeat.nunique() < 2:
                print(f'[WARN] {key} {r:g}:1 has only one finished repeat; skipped')
                continue
            parts.append(contrasts(fold_metrics(g), f'{names[key]} {r:g}:1', a.n_boot))
    C = pd.concat(parts, ignore_index=True)
    S = summary(C)
    C.to_csv(os.path.join(a.outdir, 'post_hoc_contrasts.csv'), index=False)
    S.to_csv(os.path.join(a.outdir, 'post_hoc_summary.csv'), index=False)
    if {'PID 5:1', 'PID 10:1', 'Heart disease 5:1', 'WDBC 5:1', 'WDBC 10:1'} <= set(C.data):
        fig3(C, a.outdir)
    pd.set_option('display.width', 220, 'display.max_columns', 30)
    print(S.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
