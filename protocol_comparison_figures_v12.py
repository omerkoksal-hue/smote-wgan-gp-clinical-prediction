"""
protocol_comparison_figures_v12.py

Compares the main protocol (imbalanced_v12_inner_cv.py) with the comparison protocol
(imbalanced_v12_legacy_v9.py) on the same outer folds, and draws Fig. 1 and Fig. 3.

Usage:
    python protocol_comparison_figures_v12.py <main_run_dir> <comparison_run_dir> [--outdir protocol_v12]

Writes: protocol_summary.csv (Table 5), protocol_cells.csv (Table S8), protocol_contrasts.csv (Table S9),
        sensitivity_no_collapse.csv, Fig1.pdf/png, Fig3.pdf/png
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy import stats

DATASETS = [('pima', 'PID'), ('heart', 'Heart disease'), ('breast_cancer', 'WDBC')]
PREVALENCE = {'pima': 268 / 768, 'heart': 137 / 297, 'breast_cancer': 212 / 569}
MODELS = ['LR', 'SVM', 'RF', 'XGBoost', 'LightGBM']
AUGS = ['none', 'smote', 'wgan_gp']
PAIRS = [('smote', 'none'), ('wgan_gp', 'none'), ('wgan_gp', 'smote')]
N_SPLITS = 3


def load(run_dir, key):
    d = pd.read_csv(os.path.join(run_dir, f'{key}_nested_cv_detailed_results.csv'))
    p = PREVALENCE[key]  # outer folds are stratified, so prevalence is the same up to rounding
    rate = d.recall * p + (1 - d.specificity) * (1 - p)
    d['collapsed'] = (rate > 0.97) | (rate < 0.03)
    return d


def wide(d, col='f1'):
    return d.pivot(index='fold', columns=['model', 'augmentation'], values=col).sort_index()


def repeat_means(x):
    return pd.Series(np.asarray(x)).groupby(np.arange(len(x)) // N_SPLITS).mean()


def nadeau_bengio_p(diff, ratio=1 / (N_SPLITS - 1)):
    diff = np.asarray(diff)
    se = np.sqrt(diff.var(ddof=1) * (1 / len(diff) + ratio))
    return 2 * stats.t.sf(abs(diff.mean() / se), len(diff) - 1)


def compare(main_dir, comp_dir):
    summary, cells, contrasts, sens = [], [], [], []
    for key, name in DATASETS:
        a, b = load(main_dir, key), load(comp_dir, key)
        A, B, TA, TB = wide(a), wide(b), wide(a, 'threshold'), wide(b, 'threshold')
        ok = ~wide(b, 'collapsed').astype(bool)
        for m in MODELS:
            for g in AUGS:
                c = (m, g)
                cells.append(dict(dataset=name, model=m, augmentation=g, f1_main=A[c].mean(), f1_comparison=B[c].mean(),
                                  difference=(A[c] - B[c]).mean(),
                                  p_wilcoxon_repeat=stats.wilcoxon(repeat_means(A[c] - B[c])).pvalue,
                                  sd_f1_main=A[c].std(), sd_f1_comparison=B[c].std(),
                                  sd_thr_main=TA[c].std(), sd_thr_comparison=TB[c].std(),
                                  difference_no_collapse=(A[c] - B[c])[ok[c]].mean()))
            for x, y in PAIRS:
                da, db = A[(m, x)] - A[(m, y)], B[(m, x)] - B[(m, y)]
                keep = ok[(m, x)] & ok[(m, y)]
                contrasts.append(dict(dataset=name, model=m, contrast=f'{x} - {y}', d_main=da.mean(), d_comparison=db.mean(),
                                      p_nb_comparison=nadeau_bengio_p(db),
                                      p_wilcoxon_repeat_comparison=stats.wilcoxon(repeat_means(db)).pvalue,
                                      p_wilcoxon_fold_main=stats.wilcoxon(da).pvalue,
                                      p_wilcoxon_fold_comparison=stats.wilcoxon(db).pvalue,
                                      d_main_no_collapse=da[keep].mean(), d_comparison_no_collapse=db[keep].mean()))
        for label, d, F, T in (('main', a, A, TA), ('comparison', b, B, TB)):
            t = d.threshold
            summary.append(dict(dataset=name, protocol=label, mean_f1=F.mean().mean(), mean_sd_f1=F.std().mean(),
                                mean_sd_threshold=T.std().mean(), pct_extreme_threshold=100 * ((t < .1) | (t > .9)).mean(),
                                collapsed=int(d.collapsed.sum()), best=' + '.join(F.mean().idxmax())))
    summary, cells, contrasts = map(pd.DataFrame, (summary, cells, contrasts))
    for tag, sfx in (('all cells', ''), ('without collapsed cells', '_no_collapse')):
        x, y = contrasts['d_main' + sfx], contrasts['d_comparison' + sfx]
        sens.append(dict(analysis=tag, cells_lower=int((cells['difference' + sfx] > 0).sum()), same_sign=int((x * y > 0).sum()),
                         correlation=np.corrcoef(x, y)[0, 1], mean_abs_main=x.abs().mean(), mean_abs_comparison=y.abs().mean()))
    return summary, cells, contrasts, pd.DataFrame(sens)


def save(fig, outdir, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(outdir, f'{name}.{ext}'), dpi=400, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def fig1(outdir):
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    def box(x, y, w, h, text, fc='white', bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fc, ec='#666666', lw=1.1))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=8.2, weight='bold' if bold else 'normal', linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color='#666666', lw=1.1, shrinkA=0, shrinkB=0))

    box(16, 91, 68, 8.5, 'Dataset → stratified 3-fold CV × 15 repeats = 45 outer folds\n(same folds in both protocols)', '#f0f0f0', True)
    heads = [('Main protocol\n(leakage-controlled, nested)', '#cde2fb'), ('Comparison protocol\n(earlier pipeline)', '#fde3d5')]
    steps = [['Outer training set:\nimputation and scaling fitted once',
              'Inner stratified 5-fold CV;\naugmentation fitted on\ninner training splits only',
              'WGAN-GP setting and hyperparameters\nby PR-AUC, threshold by F1, from pooled\nout-of-fold predictions (real patients)',
              'Final model: selected settings refitted on\nthe augmented outer training set\n(21 generator trainings per outer fold)'],
             ['Outer training set:\nimputation and scaling fitted once',
              'One stratified\n75/25 hold-out split',
              'WGAN-GP setting by PR-AUC on hold-out;\nhyperparameters by F1 search on augmented\n75% (synthetic records in validation)',
              'Threshold from the 75% model applied to a\nfinal model from a second F1 search on the\naugmented outer training set']]
    ys, hs = [64, 48.5, 33, 16.5], [8, 12, 12, 12]
    for k, x in enumerate((1, 51.5)):
        cx = x + 23.75
        box(x, 76, 47.5, 8, heads[k][0], heads[k][1], True)
        arrow(35 if k == 0 else 65, 91, cx, 84.3)
        top = 76
        for y, h, t in zip(ys, hs, steps[k]):
            arrow(cx, top, cx, y + h + .3)
            box(x, y, 47.5, h, t)
            top = y
        arrow(cx, top, 40 if k == 0 else 60, 9.4)
    box(20, 1, 60, 8, 'Score once on the outer test fold\n(F1, recall, specificity, AUC-ROC, PR-AUC, Brier)', '#f0f0f0')
    save(fig, outdir, 'Fig1')


def fig2(con, outdir, lim=0.032):
    assert con[['d_main', 'd_comparison']].abs().values.max() < lim, 'a contrast falls outside the axes'
    style = {'PID': ('o', '#2a78d6'), 'Heart disease': ('s', '#eb6834'), 'WDBC': ('^', '#1baf7a')}
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.fill_between([-lim, 0], 0, lim, color='#f0f0f0', lw=0)
    ax.fill_between([0, lim], -lim, 0, color='#f0f0f0', lw=0)
    ax.axhline(0, color='#999999', lw=.8)
    ax.axvline(0, color='#999999', lw=.8)
    ax.plot([-lim, lim], [-lim, lim], '--', color='#999999', lw=1)
    sig = (con.p_wilcoxon_fold_main < .05) | (con.p_wilcoxon_fold_comparison < .05)
    for name, (mk, col) in style.items():
        g = con[con.dataset == name]
        s = sig[g.index]
        ax.scatter(g.d_main[~s], g.d_comparison[~s], marker=mk, s=30, c=col, ec='white', lw=.6, zorder=3, label=name)
        ax.scatter(g.d_main[s], g.d_comparison[s], marker=mk, s=62, c=col, ec='black', lw=1.4, zorder=4)
    ax.scatter([], [], marker='o', s=62, fc='none', ec='black', lw=1.4, label='p < 0.05 (fold level,\nunadjusted) in either protocol')
    ax.text(-lim * .94, lim * .9, 'opposite sign', color='#666666', fontsize=8.5)
    ax.text(lim * .94, -lim * .95, 'opposite sign', color='#666666', fontsize=8.5, ha='right')
    ax.text(lim * .74, lim * .9, 'y = x', color='#666666', fontsize=8.5, ha='right')
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel='ΔF1, main protocol', ylabel='ΔF1, comparison protocol', aspect='equal')
    ticks = [-.03, -.02, -.01, 0, .01, .02, .03]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.2f}'.replace('-', '−'))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.tick_params(labelsize=8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8.5)
    save(fig, outdir, 'Fig3')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('main_run')
    ap.add_argument('comparison_run')
    ap.add_argument('--outdir', default='protocol_v12')
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    summary, cells, contrasts, sens = compare(a.main_run, a.comparison_run)
    for name, df in (('protocol_summary', summary), ('protocol_cells', cells), ('protocol_contrasts', contrasts), ('sensitivity_no_collapse', sens)):
        df.to_csv(os.path.join(a.outdir, name + '.csv'), index=False)
    fig1(a.outdir)
    fig2(contrasts, a.outdir)
    pd.set_option('display.width', 200)
    print(summary.round(3).to_string(index=False))
    print(sens.round(4).to_string(index=False))
