import os
import sys
top_level_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, top_level_dir)
import pints
from methods import steps, beattie_pars, kemp_pars, v_hold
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
parser.add_argument('-j', type = str, help='data set')
parser.add_argument('-v', '--protocol', type = str, help='Voltage protocol')
parser.add_argument('-o', '--output', type = str, help='Output folder')
parser.add_argument('-t', type=float, default=15e3, help='Max time')
parser.add_argument('-b', type=parse_list_of_lists, default="[[1e3, 11e3]]", help='Protocol window(s) of interest')
parser.add_argument('-c', type = str, help='Drug compound string')
parser.add_argument('-w', type = int, help='Number of protocol sweeps')
parser.add_argument('-e', type = int, default = -80, help='Holding potential')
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
            model = classes.ConcatMilnesModel(f'm{model_num}', protocol, times,
                                          win, conc, param_dict, sweeps = sweeps, v_hold = args.e)
        else:
            model = classes.ConcatMilnesModel(f'kemp-m{model_num}', protocol, times,
                                          win, conc, param_dict, sweeps = sweeps, v_hold = args.e)
        # Load data
        u = np.loadtxt(
            f'{outdir}/{conc}nM_block.csv',
            delimiter=',',
            skiprows=1
        )
        concat_time = u[:, 0]
        concat_milnes = u[:, 1]
        # Create single output problem
        problem = pints.SingleOutputProblem(model, concat_time, concat_milnes)
        likelihoods.append(classes.NormalRatioLogLikelihood(problem, mu_y))

    if len(likelihoods) > 1:
        f = pints.SumOfIndependentLogPDFs(likelihoods)
    else:
        f = likelihoods[0]
    bounds = boundaries.Boundaries(model_num, fix_hill=False, likelihood=True)

    # Fix random seed for reproducibility
    np.random.seed(10)
    # Transformation
    if model_num in ['12', '13']:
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
    prot = args.protocol
    output = args.output
    max_time = args.t
    bounds = args.b
    dataset = args.j
    sweeps = args.w

    if args.c == 'bepridil':
        concs = [30, 100, 300]
    elif args.c == 'quinidine':
        concs = [150, 500, 1500]
    elif args.c == 'terfenadine':
        concs = [30, 100, 300] #depends on experiment
    elif args.c == 'verapamil':
        concs = [100, 300, 1000]
    elif args.c == 'diltiazem':
        concs = [3000, 10000, 30000]
    elif args.c == 'chlorpromazine':
        concs = [150, 500, 1500]
    elif args.c == 'DMSO':
        concs = [0]
    # collect candidate files (adjust the pattern if needed)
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

    import numpy.core
    sys.modules['numpy._core'] = numpy.core
    sys.modules['numpy._core.numeric'] = numpy.core.numeric
    import pickle

    with open(f'{output}/herg_pars_{herg_model}.pickle', 'wb') as f:
        pickle.dump(param_dict, f, pickle.HIGHEST_PROTOCOL)

    ### Set protocol, outdir and sweep window
    protocol = prot
    outdir = output
    times = np.arange(0, max_time, steps)
    conditions = []
    for b in bounds:
        conditions.append(((times >= b[0]) & (times < b[-1])))
    win = np.zeros_like(conditions[0], dtype=bool)
    for condition in conditions:
        win |= condition

    # read fitted splines
    dfy = pd.read_csv(f"{outdir}/control_fit.csv")
    mu_y = np.array(dfy['0'])

    # fit model
    pars, sc, hessians = get_pars(model_num)
    print(f'{model_num}: {pars}, {sc}, {hessians}')
    print(args)
    savedir = outdir + "/fits"
    if not os.path.exists(savedir):
        os.makedirs(savedir)
    with open(f"{savedir}/{model_num}_fit_{len(win[(win == True)])}_points_{herg_model}.csv", 'w') as f:
        f.write('"rep","pars","score"')
        f.write("\n")
        writer = csv.writer(f)
        writer.writerows(zip(np.arange(1, repeats+1, 1), pars, sc))
    with open(f"{savedir}/{model_num}_hess_{len(win[(win == True)])}_points_{herg_model}.csv", 'w') as f:
        f.write('"rep","hessian"')
        f.write("\n")
        writer = csv.writer(f)
        writer.writerows(zip(np.arange(1, repeats+1, 1), hessians))
