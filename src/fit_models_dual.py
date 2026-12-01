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
parser.add_argument('-j', type = str, help='data set 1')
parser.add_argument('-k', type = str, help='data set 2')
parser.add_argument('-v', '--protocol1', type = str, help='Voltage protocol 1')
parser.add_argument('-x', '--protocol2', type = str, help='Voltage protocol 2')
parser.add_argument('-o', '--output1', type = str, help='Output folder 1')
parser.add_argument('-z', '--output2', type = str, help='Output folder 2')
parser.add_argument('-t', type=float, default=15e3, help='Max time 1')
parser.add_argument('-a', type=float, default=15e3, help='Max time 2')
parser.add_argument('-b', type=parse_list_of_lists, default="[[1e3, 11e3]]", help='Protocol window(s) of interest 1')
parser.add_argument('-d', type=parse_list_of_lists, default="[[1e3, 11e3]]", help='Protocol window(s) of interest 2')
parser.add_argument('-c', type = str, help='Drug compound string')
parser.add_argument('-w', type = int, help='Number of protocol sweeps 1')
parser.add_argument('-y', type = int, help='Number of protocol sweeps 2')
parser.add_argument('-e', type = int, default = -80, help='Holding potential 1')
parser.add_argument('-i', type = int, default = -80, help='Holding potential 2')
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
    for conc1, conc2 in zip(concs1, concs2):
        # Create forward models
        if herg_model != 'kemp':
            model1 = classes.ConcatMilnesModel(f'm{model_num}', protocol1, times1,
                                          win1, conc1, param_dict1, sweeps = sweeps1)
            model2 = classes.ConcatMilnesModel(f'm{model_num}', protocol2, times2,
                                          win2, conc2, param_dict2, sweeps = sweeps2, v_hold = args.i)
        else:
            model1 = classes.ConcatMilnesModel(f'kemp-m{model_num}', protocol1, times1,
                                          win1, conc1, param_dict1, sweeps = sweeps1)
            model2 = classes.ConcatMilnesModel(f'kemp-m{model_num}', protocol2, times2,
                                          win2, conc2, param_dict2, sweeps = sweeps2, v_hold = args.i)
        # Load data
        u1 = np.loadtxt(
            f'{outdir1}/{conc1}nM_block.csv',
            delimiter=',',
            skiprows=1
        )
        concat_time1 = u1[:, 0]
        concat_milnes1 = u1[:, 1]

        # Load data
        u2 = np.loadtxt(
            f'{outdir2}/{conc2}nM_block.csv',
            delimiter=',',
            skiprows=1
        )
        concat_time2 = u2[:, 0]
        concat_milnes2 = u2[:, 1]

        # Create single output problem
        problem1 = pints.SingleOutputProblem(model1, concat_time1, concat_milnes1)
        problem2 = pints.SingleOutputProblem(model2, concat_time2, concat_milnes2)
        likelihoods.append(classes.NormalRatioLogLikelihood(problem1, mu_y1))
        likelihoods.append(classes.NormalRatioLogLikelihood(problem2, mu_y2))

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
    prot1 = args.protocol1
    prot2 = args.protocol2
    output1 = args.output1
    output2 = args.output2
    max_time1 = args.t
    max_time2 = args.a
    bounds1 = args.b
    bounds2 = args.d
    dataset1 = args.j
    dataset2 = args.k
    sweeps1 = args.w
    sweeps2 = args.y

    if args.c == 'bepridil':
        concs1 = [30, 100, 300]
        concs2 = [30, 100, 300]
    elif args.c == 'quinidine':
        concs1 = [150, 500, 1500]
        concs2 = [150, 500, 1500]
    elif args.c == 'terfenadine':
        concs1 = [30, 100, 300]
        concs2 = [30, 100, 300]
    elif args.c == 'verapamil':
        concs1 = [100, 300, 1000]
        concs2 = [100, 300, 1000]
    elif args.c == 'diltiazem':
        concs1 = [3000, 10000, 30000]
        concs2 = [3000, 10000, 30000]
    elif args.c == 'chlorpromazine':
        concs1 = [150, 500, 1500]
        concs2 = [150, 500, 1500]
    elif args.c == 'DMSO':
        concs1 = [0]
        concs2 = [0]

    # collect candidate files
    files1 = glob.glob(f"outputs/{dataset1}/herg_fitting_output/*_output_{herg_model}_herg_fit.txt")
    files2 = glob.glob(f"outputs/{dataset2}/herg_fitting_output/*_output_{herg_model}_herg_fit.txt")

    best_file1 = None
    best_value1 = float("inf")
    best_array1 = None
    best_file2 = None
    best_value2 = float("inf")
    best_array2 = None

    for f in files1:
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
        if value < best_value1:
            best_value1 = value
            best_file1 = f
            best_array1 = arr

    print('best herg:')
    # build dictionary

    if herg_model != 'kemp':
        param_dict1 = dict(zip(beattie_pars, best_array1))
    else:
        param_dict1 = dict(zip(kemp_pars, best_array1))
    print(param_dict1)
    with open(f'{output2}/herg_pars_{herg_model}_dual1.pickle', 'wb') as f:
        pickle.dump(param_dict1, f, pickle.HIGHEST_PROTOCOL)

    for f in files2:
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
        if value < best_value2:
            best_value2 = value
            best_file2 = f
            best_array2 = arr

    print('best herg:')
    # build dictionary

    if herg_model != 'kemp':
        param_dict2 = dict(zip(beattie_pars, best_array2))
    else:
        param_dict2 = dict(zip(kemp_pars, best_array2))
    print(param_dict2)
    with open(f'{output2}/herg_pars_{herg_model}_dual2.pickle', 'wb') as f:
        pickle.dump(param_dict2, f, pickle.HIGHEST_PROTOCOL)

    ### Set protocol, outdir and sweep window
    protocol1 = prot1
    protocol2 = prot2
    outdir1 = output1
    outdir2 = output2
    times1 = np.arange(0, max_time1, steps)
    times2 = np.arange(0, max_time2, steps)
    conditions1 = []
    conditions2 = []
    for b in bounds1:
        conditions1.append(((times1 >= b[0]) & (times1 < b[-1])))
    for b in bounds2:
        conditions2.append(((times2 >= b[0]) & (times2 < b[-1])))
    win1 = np.zeros_like(conditions1[0], dtype=bool)
    win2 = np.zeros_like(conditions2[0], dtype=bool)
    for condition in conditions1:
        win1 |= condition
    for condition in conditions2:
        win2 |= condition

    # read fitted splines
    dfy1 = pd.read_csv(f"{outdir1}/control_fit.csv")
    mu_y1 = np.array(dfy1['0'])

    dfy2 = pd.read_csv(f"{outdir2}/control_fit.csv")
    mu_y2 = np.array(dfy2['0'])

    # fit model
    pars, sc, hessians = get_pars(model_num)
    print(f'{model_num}: {pars}, {sc}, {hessians}')
    print(args)
    savedir = outdir2 + "/fits_dual"
    if not os.path.exists(savedir):
        os.makedirs(savedir)
    with open(f"{savedir}/{model_num}_fit_{len(win2[(win2 == True)])}_points_{herg_model}.csv", 'w') as f:
        f.write('"rep","pars","score"')
        f.write("\n")
        writer = csv.writer(f)
        writer.writerows(zip(np.arange(1, repeats+1, 1), pars, sc))
    with open(f"{savedir}/{model_num}_hess_{len(win2[(win2 == True)])}_points_{herg_model}.csv", 'w') as f:
        f.write('"rep","hessian"')
        f.write("\n")
        writer = csv.writer(f)
        writer.writerows(zip(np.arange(1, repeats+1, 1), hessians))
