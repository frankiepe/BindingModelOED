import os
import sys
top_level_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, top_level_dir)
import pints
from methods import steps, beattie_pars, kemp_pars
import methods.boundaries as boundaries
import methods.classes as classes
import methods.parameters as parameters
import numpy as np
import argparse
import csv
import pandas as pd
import ast
import math
import glob
import re
import pickle

def parse_list_of_lists(s):
    try:
        # Convert the string representation of the list to an actual list
        return ast.literal_eval(s)
    except Exception as e:
        raise argparse.ArgumentTypeError(f"Invalid list of lists: {s}") from e

### Define Parser
# Check input arguments
parser = argparse.ArgumentParser(description='Fit models to data.')
parser.add_argument('-r', '--repeats', type = int,
        help='Number of optimisation runs from different initial guesses')
parser.add_argument('-m', '--model', type = str, help='Binding model for optimisation')
parser.add_argument('-p', '--params', type= str, help='hERG model parameters')
parser.add_argument('-j', type=str, nargs='*', help='data sets')
parser.add_argument('-v', '--protocols', type=str, nargs='*', help='Voltage protocols')
parser.add_argument('-o', '--outputs', type=str, nargs='*', help='Output folders')
parser.add_argument('-t', type=float, nargs='*', help='Max times')
parser.add_argument('-b', type=parse_list_of_lists, nargs='*', help='Protocol window(s) of interest')
parser.add_argument('-c', type = str, help='Drug compound string')
parser.add_argument('-w', type = int, nargs='*', help='Number of protocol sweeps')
parser.add_argument('-e', type = int, help='Holding potential')
args = parser.parse_args()

def approx_hessian_logspace(f, phi_hat, h=1e-5):
    """
    Approximate the Hessian via finite differences.

    Parameters:
        f : log-likelihood function
        phi_hat : log-transformed MLE
        h : finite diff step size (in log-space)

    Returns:
        H : approx hessian
    """
    phi_hat = np.asarray(phi_hat)
    n = phi_hat.size
    H = np.zeros((n, n))

    def g(phi_):
        theta = np.exp(phi_)  # Convert back to original space
        return f(theta)

    for i in range(n):
        for j in range(n):
            ei = np.zeros(n)
            ej = np.zeros(n)
            ei[i] = 1
            ej[j] = 1

            if i == j:
                fpp = g(phi_hat + h * ei)
                fmm = g(phi_hat - h * ei)
                f0 = g(phi_hat)
                H[i, i] = (fpp - 2 * f0 + fmm) / h**2
            else:
                fpp = g(phi_hat + h * ei + h * ej)
                fpm = g(phi_hat + h * ei - h * ej)
                fmp = g(phi_hat - h * ei + h * ej)
                fmm = g(phi_hat - h * ei - h * ej)
                H[i, j] = (fpp - fpm - fmp + fmm) / (4 * h**2)

    return H

def get_pars(model_num):
    ### Set individual errors and weights
    likelihoods = []
    for conc in concs:
        # Create forward models
        if herg_model != 'kemp':
            model1 = classes.ConcatMilnesModel(f'm{model_num}', protocol1, times1,
                                          win1, conc, param_dict_all[f'data 1'], sweeps = sweeps_all[0])
            model2 = classes.ConcatMilnesModel(f'm{model_num}', protocol2, times2,
                                          win2, conc, param_dict_all[f'data 2'], sweeps = sweeps_all[1], v_hold = args.e)
            model3 = classes.ConcatMilnesModel(f'm{model_num}', protocol3, times3,
                                          win3, conc, param_dict_all[f'data 3'], sweeps = sweeps_all[2], v_hold = args.e)
        else:
            model1 = classes.ConcatMilnesModel(f'kemp-m{model_num}', protocol1, times1,
                                          win1, conc, param_dict_all[f'data 1'], sweeps = sweeps_all[0])
            model2 = classes.ConcatMilnesModel(f'kemp-m{model_num}', protocol2, times2,
                                          win2, conc, param_dict_all[f'data 2'], sweeps = sweeps_all[1], v_hold = args.e)
            model2 = classes.ConcatMilnesModel(f'kemp-m{model_num}', protocol3, times3,
                                          win3, conc, param_dict_all[f'data 3'], sweeps = sweeps_all[2], v_hold = args.e)
        # Load data
        u1 = np.loadtxt(
            f'{outdir1}/{conc}nM_block.csv',
            delimiter=',',
            skiprows=1
        )
        concat_time1 = u1[:, 0]
        concat_data1 = u1[:, 1]

        # Load data
        u2 = np.loadtxt(
            f'{outdir2}/{conc}nM_block.csv',
            delimiter=',',
            skiprows=1
        )
        concat_time2 = u2[:, 0]
        concat_data2 = u2[:, 1]

        # Load data
        u3 = np.loadtxt(
            f'{outdir3}/{conc}nM_block.csv',
            delimiter=',',
            skiprows=1
        )
        concat_time3 = u3[:, 0]
        concat_data3 = u3[:, 1]

        # Create single output problem
        problem1 = pints.SingleOutputProblem(model1, concat_time1, concat_data1)
        problem2 = pints.SingleOutputProblem(model2, concat_time2, concat_data2)
        problem3 = pints.SingleOutputProblem(model3, concat_time3, concat_data3)
        likelihoods.append(classes.NormalRatioLogLikelihood(problem1, mu_y1))
        likelihoods.append(classes.NormalRatioLogLikelihood(problem2, mu_y2))
        likelihoods.append(classes.NormalRatioLogLikelihood(problem3, mu_y3))

    if len(likelihoods) > 1:
        f = pints.SumOfIndependentLogPDFs(likelihoods)
    else:
        f = likelihoods[0]
    bounds = boundaries.Boundaries(model_num, fix_hill=False, likelihood=True)

    # Fix random seed for reproducibility
    np.random.seed(10)
    # Transformation
    if model_num in ['12', '13']:
        #fix sigma
        transform = pints.ComposedTransformation(
            pints.LogTransformation(f.n_parameters() - 2),
            pints.IdentityTransformation(1),
            pints.LogTransformation(1),
        )
    else:
        transform = pints.LogTransformation(f.n_parameters())
    params, scores, hessians = [], [], []
    for i in range(repeats):
        q0 = bounds.sample()
        while math.isnan(f(q0)) or math.isinf(f(q0)):
            q0 = bounds.sample()
            print(f'resample evaluation: {f(q0)}')
        # Create optimiser
        print('into optimiser')
        print(f'q0: {q0}')
        print(f'f(q0): {f(q0)}')
        opt = pints.OptimisationController(
                f, q0, boundaries=bounds, transformation=transform, method=pints.CMAES)
        opt.set_max_iterations(None)
        opt.set_max_unchanged_iterations(iterations=200, threshold=1e-2)
        # Run optimisation
        try:
            with np.errstate(all='ignore'): # Tell numpy not to issue warnings
                p, s = opt.run()
                params.append(p)
                scores.append(s)
                hessians.append(approx_hessian_logspace(f, np.log(p)))
        except ValueError:
            import traceback
            traceback.print_exc()
    return params, scores, hessians

if __name__ == "__main__":
    ### Set drug, concentrations, and no. repeats
    repeats = args.repeats
    model_num = args.model
    herg_model = args.params
    prots = args.protocols
    outputs = args.outputs
    max_times = args.t
    bounds_all = args.b
    datasets = args.j
    sweeps_all = args.w

    if args.c == 'bepridil':
        concs = [30, 100, 300]
    elif args.c == 'quinidine':
        concs = [150, 500, 1500]
    elif args.c == 'verapamil':
        concs = [100, 300, 1000]
    elif args.c == 'diltiazem':
        concs = [3000, 10000, 30000]
    elif args.c == 'chlorpromazine':
        concs = [150, 500, 1500]
    elif args.c == 'DMSO':
        concs = [0]

    param_dict_all = {}
    i = 1
    # collect candidate files
    for dataset in datasets:
        files = glob.glob(f"outputs/{dataset}/herg_fitting_output/*_output_{herg_model}_herg_fit.txt")
        best_file = None
        best_value = float("inf")
        best_array = None

        for f in files:
            with open(f, "r") as fh:
                lines = [line.strip() for line in fh if line.strip()]
                value_line = lines[-1]

                # parse the scalar
                value = float(value_line)

            with open(f, "r", encoding='utf-8') as fh:
                content = fh.read()

            # Find all bracketed blocks (allowing newlines inside) and take the last one
            matches = list(re.finditer(r'\[.*?\]', content, flags=re.DOTALL))
            if not matches:
                raise ValueError(f"No bracketed array found in {path}")

            last_match = matches[-1]
            array_text = last_match.group(0)
            cleaned = re.sub(r'[\[\],]', ' ', array_text).strip()
            arr = np.fromstring(cleaned, sep=' ')

            # update if this is the best one
            if value < best_value:
                best_value = value
                best_file = f
                best_array = arr

        print('best herg:')
        # build dictionary

        if herg_model != 'kemp':
            param_dict = dict(zip(beattie_pars, best_array))
        else:
            param_dict = dict(zip(kemp_pars, best_array))
        print(param_dict)
        with open(f'{outputs[2]}/herg_pars_{herg_model}_all{i}.pickle', 'wb') as f:
            pickle.dump(param_dict, f, pickle.HIGHEST_PROTOCOL)
        param_dict_all[f'data {i}'] = param_dict
        i+=1

    ### Set protocol, outdir and sweep window
    protocol1 = prots[0]
    protocol2 = prots[1]
    protocol3 = prots[2]
    outdir1 = outputs[0]
    outdir2 = outputs[1]
    outdir3 = outputs[2]
    times1 = np.arange(0, max_times[0], steps)
    times2 = np.arange(0, max_times[1], steps)
    times3 = np.arange(0, max_times[2], steps)
    conditions1 = []
    conditions2 = []
    conditions3 = []
    for b in bounds_all[0]:
        conditions1.append(((times1 >= b[0]) & (times1 < b[-1])))
    for b in bounds_all[1]:
        conditions2.append(((times2 >= b[0]) & (times2 < b[-1])))
    for b in bounds_all[2]:
        conditions3.append(((times3 >= b[0]) & (times3 < b[-1])))
    win1 = np.zeros_like(conditions1[0], dtype=bool)
    win2 = np.zeros_like(conditions2[0], dtype=bool)
    win3 = np.zeros_like(conditions3[0], dtype=bool)
    for condition in conditions1:
        win1 |= condition
    for condition in conditions2:
        win2 |= condition
    for condition in conditions3:
        win3 |= condition

    # read fitted splines
    dfy1 = pd.read_csv(f"{outdir1}/control_fit.csv")
    mu_y1 = np.array(dfy1['0'])

    dfy2 = pd.read_csv(f"{outdir2}/control_fit.csv")
    mu_y2 = np.array(dfy2['0'])

    dfy3 = pd.read_csv(f"{outdir3}/control_fit.csv")
    mu_y3 = np.array(dfy3['0'])

    # fit model
    pars, sc, hessians = get_pars(model_num)
    print(f'{model_num}: {pars}, {sc}, {hessians}')
    print(args)
    savedir = outdir3 + "/fits_all"
    if not os.path.exists(savedir):
        os.makedirs(savedir)
    with open(f"{savedir}/{model_num}_fit_{len(win3[(win3 == True)])}_points_{herg_model}.csv", 'w') as f:
        f.write('"rep","pars","score"')
        f.write("\n")
        writer = csv.writer(f)
        writer.writerows(zip(np.arange(1, repeats+1, 1), pars, sc))
    with open(f"{savedir}/{model_num}_hess_{len(win3[(win3 == True)])}_points_{herg_model}.csv", 'w') as f:
        f.write('"rep","hessian"')
        f.write("\n")
        writer = csv.writer(f)
        writer.writerows(zip(np.arange(1, repeats+1, 1), hessians))
