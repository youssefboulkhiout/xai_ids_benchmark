"""Statistics added in the first revision of JISAS-D-26-07854.

Friedman / Nemenyi tests on macro-F1 with the critical-difference diagram,
family-level comparisons, the shot-budget test, the XAI audit and the paired
SHAP-vs-LIME tests.

Usage:
    python revision_statistics.py ALL_Results.csv            (first-version file)
    python revision_statistics.py ALL_Results_seeds.csv      (revised code, several seeds)
Writes CD_Diagram_MacroF1.pdf.
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import studentized_range

FAM = {'DT': 'ML', 'RF': 'ML', 'XGBoost': 'ML', 'LightGBM': 'ML', 'CatBoost': 'ML',
       'LSTM': 'DL', 'CNN': 'DL', 'ResNet': 'DL', 'DenseNet': 'DL', 'Transformer': 'DL'}
META = ['Reptile', 'MAML', 'FOMAML', 'Meta-SGD', 'ANIL', 'BOIL', 'ProtoNet']
ML = ['DT', 'RF', 'XGBoost', 'LightGBM', 'CatBoost']


def load_results(path):
    """Read a results CSV, split "Model (K-shot)" names, average over seeds and
    add the model family (ML / DL / Meta)."""
    d = pd.read_csv(path)
    d['model'] = d.model.astype(str).str.strip()
    if 'shot' not in d.columns:   # results of the revised code: "MAML (5-shot)", several seeds
        ex = d.model.str.extract(r'^(.*?)\s*\((\d+)-shot\)$')
        d['shot'] = ex[1].fillna('-'); d['model'] = ex[0].fillna(d.model)
    d['shot'] = d.shot.astype(str).str.strip()
    if 'seed' in d.columns:       # average over seeds before the dataset-level tests
        print('seeds:', sorted(d.seed.unique()))
        d = d.groupby(['dataset', 'model', 'shot'], as_index=False).mean(numeric_only=True)
    d['fam'] = d.model.map(FAM).fillna('Meta')
    return d


def detection_tests(d):
    """Friedman / Nemenyi on macro-F1 (meta-learners at K=20) and family tests.
    Returns the mean ranks R, the number of models k and the critical difference."""
    print('== Detection: Friedman / Nemenyi on macro-F1 (meta at K=20) ==')
    sel = d[(d.shot == '-') | (d.shot == '20')]
    P = sel.pivot_table(index='dataset', columns='model', values='f1_score')
    print(stats.friedmanchisquare(*[P[c] for c in P.columns]))
    R = P.rank(axis=1, ascending=False).mean().sort_values(); print(R.round(2).to_string())
    k, N = P.shape[1], P.shape[0]
    cd = studentized_range.ppf(.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
    print('CD =', round(cd, 2))
    fb = d.groupby(['dataset', 'fam']).f1_score.max().unstack(); print(fb.round(4))
    print('family Friedman', stats.friedmanchisquare(fb.ML, fb.DL, fb.Meta))
    print('ML vs DL', stats.mannwhitneyu(sel[sel.fam == 'ML'].f1_score, sel[sel.fam == 'DL'].f1_score))
    print('DL vs Meta', stats.mannwhitneyu(sel[sel.fam == 'DL'].f1_score, sel[sel.fam == 'Meta'].f1_score))
    return R, k, cd


def shot_budget(d):
    """Friedman test over K = 5, 10, 20 for the meta-learners of each dataset."""
    print('== Shot budget ==')
    for ds in d.dataset.unique():
        t = d[(d.fam == 'Meta') & (d.dataset == ds)].pivot_table(index='model', columns='shot', values='f1_score')
        print(ds, 'Friedman p=%.3f' % stats.friedmanchisquare(t['5'], t['10'], t['20']).pvalue)
    print('median SD over K', d[d.fam == 'Meta'].groupby(['dataset', 'model']).f1_score.std().median().round(4))


def compare_shap_lime(sub, m, s, lab):
    """Paired SHAP-vs-LIME comparison of metric m ('<': lower is better, '>': higher)."""
    a, b = sub['shap_' + m], sub['lime_' + m]; w = ((a < b) if s == '<' else (a > b)).sum(); n = len(sub)
    print(f'{lab:6s} {m:17s} n={n:3d} SHAP better={100*w/n:5.1f}%  sign p={stats.binomtest(int(w),n).pvalue:.2g}  Wilcoxon p={stats.wilcoxon(a,b).pvalue:.2g}  med {a.median():.3g} vs {b.median():.3g}')


def xai_audit(d):
    """Degenerate-record audit and SHAP-vs-LIME tests on the valid records."""
    print('== XAI audit ==')
    deg = (d.shap_fidelity == 0) & (d.shap_sparsity == 0)
    print('degenerate SHAP records:', d[deg][['dataset', 'model']].values.tolist())
    print('meta records with SHAP stability==0:', ((d.fam == 'Meta') & (d.shap_stability == 0)).sum(), '/', (d.fam == 'Meta').sum())
    print('max |comprehensiveness|', d[['shap_comprehensiveness', 'lime_comprehensiveness']].abs().max().max())
    v = d[~deg]
    for m, s in [('fidelity', '<'), ('sparsity', '>')]:
        compare_shap_lime(v, m, s, 'all')
        for f in ['ML', 'DL', 'Meta']: compare_shap_lime(v[v.fam == f], m, s, f)
    for m, s in [('infidelity', '<'), ('stability', '<'), ('sufficiency', '<'), ('comprehensiveness', '>')]:
        sub = v[v.fam != 'Meta']; compare_shap_lime(sub, m, s, 'ML+DL')
        for f in ['ML', 'DL']: compare_shap_lime(sub[sub.fam == f], m, s, f)
    print('FA %.3f  rho %.3f  rho>0 p=%.2g' % (v.feature_agreement.mean(), v.rank_correlation.mean(), stats.wilcoxon(v.rank_correlation).pvalue))
    print(v.groupby('dataset')[['feature_agreement', 'rank_correlation']].mean().round(2))


def plot_cd_diagram(R, k, cd, path='CD_Diagram_MacroF1.pdf'):
    """Critical-difference diagram of the mean ranks R (k models)."""
    col = lambda m: '#1f4e9c' if m in ML else ('#c0392b' if m in META else '#2e7d32')
    lab = {'DT': 'Decision Tree', 'RF': 'Random Forest'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})
    fig, ax = plt.subplots(figsize=(7.2, 2.5)); ax.set_xlim(.5, k + .5); ax.set_ylim(0, 1.2); ax.axis('off')
    ax.plot([1, k], [1, 1], 'k', lw=1)
    for t in range(1, k + 1):
        ax.plot([t, t], [1, 1.03], 'k', lw=.8); ax.text(t, 1.06, str(t), ha='center', va='bottom', fontsize=7)
    h = int(np.ceil(k / 2))
    for i, (m, r) in enumerate(R.items()):
        nm = lab.get(m, m) + (r'$_{20}$' if m in META else ''); left = i < h; y = .9 - (i if left else i - h) * .105
        ax.plot([r, r], [1, y], color=col(m), lw=.8); ax.plot([r, .9 if left else k + .1], [y, y], color=col(m), lw=.8)
        ax.text(.85 if left else k + .15, y, f'{nm} ({r:.1f})' if left else f'({r:.1f}) {nm}',
                ha='right' if left else 'left', va='center', color=col(m))
    ax.plot([1, 1 + cd], [1.13, 1.13], 'k', lw=2); ax.text(1 + cd / 2, 1.15, f'CD = {cd:.2f}', ha='center', va='bottom', fontsize=7)
    fig.subplots_adjust(left=.17, right=.83, top=.95, bottom=.02); fig.savefig(path)


def main(argv=None):
    argv = sys.argv if argv is None else argv
    d = load_results(argv[1] if len(argv) > 1 else 'ALL_Results_seeds.csv')
    R, k, cd = detection_tests(d)
    shot_budget(d)
    xai_audit(d)
    plot_cd_diagram(R, k, cd)


if __name__ == '__main__':
    main()
