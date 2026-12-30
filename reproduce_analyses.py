"""
reproduce_analyses.py -- regenerates everything in results/ from the stored run outputs in runs/.
No model is refitted; it takes a few minutes.

Usage: python reproduce_analyses.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = 'runs/run_20261214_223909'            # main protocol, three datasets
COMPARISON = 'runs/run_20261215_111808'      # comparison protocol, three datasets
NO_IMPUTATION = 'runs/run_20261215_162000'   # main protocol, PID, zeros not treated as missing
IMBALANCE = ['runs/imbalance_20261223_235200', 'runs/imbalance_20261224_103331']   # thinned datasets
N_BOOT = '2000'                              # as in the paper


def run(*args):
    print('>', ' '.join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=HERE, check=True, stdout=subprocess.DEVNULL)


def statistics(run_dir, key, name):
    run('nested_cv_statistical_analysis_v12.py', f'{run_dir}/{key}_nested_cv_detailed_results.csv',
        '--outdir', f'results/statistics_{name}/{key}', '--n-boot', N_BOOT)


for key in ('pima', 'heart', 'breast_cancer'):
    statistics(MAIN, key, 'main')
    statistics(COMPARISON, key, 'comparison')
    run('calibration_analysis_v12.py', f'{MAIN}/{key}_outer_test_predictions.csv.gz',
        '--outdir', f'results/calibration_main/{key}')
statistics(NO_IMPUTATION, 'pima', 'no_imputation')
run('protocol_comparison_figures_v12.py', MAIN, COMPARISON, '--outdir', 'results/protocol_comparison')
run('threshold_imbalance_analysis_v12.py', MAIN, '--imbalance', *IMBALANCE, '--outdir', 'results/post_hoc')
