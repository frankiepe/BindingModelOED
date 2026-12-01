import os
import sys
top_level_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, top_level_dir)
from methods import sweeps
import pandas as pd
import numpy as np
from scipy.linalg import solve
import skfda
import argparse
import ast
from matplotlib import pyplot as plt

parser = argparse.ArgumentParser(description='Spline fitting')
parser.add_argument('-i', type=str, required=True, help='Input folder')
parser.add_argument('-o', type=str, required=True, help='Output folder')
parser.add_argument('-l', type=float, default=5, help='Smoothing parameter lambda')
parser.add_argument('-d', type=str, help='drug compound')
args = parser.parse_args()

sections = {'quinidine': [570, 5000, 5000, 442, 5000, 5000],
            'diltiazem': [398, 5000, 5000, 421, 5000, 5000],
            'chlorpromazine': [340, 5000, 5000, 302, 5000, 5000],
            'verapamil': [202, 5000, 4999, 235, 5000, 5000],
            'bepridil': [4999, 170, 4635, 4998, 175, 4976],
            'terfenadine': [175, 5000, 5000, 191, 5000, 5000]}

def main(input, output, lambda_):
    df_all = pd.read_csv(f"{input}/control.csv")

    secs = sections[args.d]
    total_len = np.sum(secs)
    cumul = np.cumsum(secs)
    swps = 6
    n_order = 4
    all_ = []

    # Fit splines
    for i in range(swps):
        for j, k in enumerate(cumul):
            if j == 0:
                df_rep = df_all[(df_all['t'] >= total_len * i) & (df_all['t'] < (total_len * i + k))][['t', 'x']]
                knots = np.arange(total_len * i, total_len * i + k + secs[j]/2, secs[j]/2)
            else:
                df_rep = df_all[(df_all['t'] >= total_len * i + cumul[j-1]) & (df_all['t'] < (total_len * i + k))][['t', 'x']]
                knots = np.arange(total_len * i + cumul[j-1], total_len * i + k + secs[j]/2, secs[j]/2)
            bsplines = skfda.representation.basis.BSplineBasis(knots=knots, order=n_order)
            phi = np.array(bsplines(df_rep['t'].values)).T[0]

            # calculate penalty matrix
            operator = skfda.misc.operators.LinearDifferentialOperator(2)
            regularization = skfda.misc.regularization.L2Regularization(operator)
            r = regularization.penalty_matrix(bsplines)

            m = solve(phi.T @ phi + lambda_ * r, phi.T)
            c_hat = m @ df_rep['x'].values
            x_hat = phi @ c_hat

            all_.extend(x_hat)

    # Save output
    while len(all_) < len(df_all['t']):
        last = all_[-1]
        all_.append(last)
    plt.plot(df_all['x'])
    plt.plot(all_)
    plt.savefig(f"{output}/spline_fit.png")
    pd.DataFrame(all_).to_csv(f"{output}/control_fit.csv", index=False)

if __name__ == "__main__":
    main(args.i, args.o, float(args.l))
