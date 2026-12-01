# import modules
import os
import sys
top_level_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, top_level_dir)
from methods import steps, all_model_nums
import methods.funcs as funcs
import methods.classes as classes
import methods.parameters as parameters
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import matplotlib.gridspec as gridspec
import argparse
import ast
from scipy import signal
import pickle
import matplotlib as mpl
mpl.rcParams['agg.path.chunksize'] = 10000

def parse_list_of_lists(s):
    try:
        # Convert the string representation of the list to an actual list
        return ast.literal_eval(s)
    except Exception as e:
        raise argparse.ArgumentTypeError(f"Invalid list of lists: {s}") from e

parser = argparse.ArgumentParser(description='Plot fits and log-likelihoods')
parser.add_argument('-m', type=str, required=True, help='Model numbers')
parser.add_argument('-p', type=str, required=True, help='Protocol file name')
parser.add_argument('-t', type=float, required=True, help='Max time')
parser.add_argument('-b', type=parse_list_of_lists, required=True, help='Protocol window(s) of interest')
parser.add_argument('-e', type=str, required=True, help='hERG model parameters')
parser.add_argument('-o', type=str, required=True, help='output folder for synthetic data')
parser.add_argument('-c', action='store_true', help='enable parameter and log-likelihood comparison plots')
parser.add_argument('-d', type=str, help='drug compound')
parser.add_argument('-s', type=int, default=10, help='no. of sweeps')
parser.add_argument('-f', action='store_true', help='enable dual fit plotting')
args = parser.parse_args()

nesting = {'6': ['3','4'],
           '7': ['1','2','2i'],
           '8': ['3'],
           '9': ['4','5','5i'],
           '10': ['6', '8', '9'],
           '11': ['1'],
           '12': ['13']}

def main(model_nums, prot, max_time, bounds, herg, output_folder, swps):

    # define simulation time
    times = np.arange(0, max_time, steps)
    conditions = []
    for b in bounds:
        conditions.append((times >= b[0]) & (times < b[-1]))

    length = 0
    wins = np.zeros_like(conditions[0], dtype=bool)
    for condition in conditions:
        wins |= condition
        length += len(times[condition])

    # get fitted drug-binding parameters
    drug_fit_pars = {}
    drug_fit_score = []
    drug_fit_score_dict = {}
    for j, m in enumerate(model_nums):
        if args.f:
            df = pd.read_csv(f'{output_folder}/fits_dual/{model_nums[j]}_fit_{length}_points_{herg}.csv')
        else:
            df = pd.read_csv(f'{output_folder}/fits/{model_nums[j]}_fit_{length}_points_{herg}.csv')
        parstring = df.loc[df['score'].idxmax()]['pars']
        cleaned_string = parstring.replace("[", "").replace("]", "").replace("\n", "").strip()
        parlist = [float(i) for i in cleaned_string.split(" ") if i]
        drug_fit_pars[m] = parlist
        drug_fit_score.append(max(df['score']))
        drug_fit_score_dict[m] = max(df['score'])

    nesting_pass = True
    for m in nesting:
        for m_n in nesting[m]:
            if drug_fit_score_dict[m]+2e3 < drug_fit_score_dict[m_n]:
                nesting_pass = False

    # get model output for fitted parameters
    Zfit_all = {}
    for m in all_model_nums:
        if m in model_nums:
            drug_vals = drug_fit_pars[m]
            Z_fit = {}
            for conc in concs:
                dfconc = pd.read_csv(f"{output_folder}/{conc}nM_block.csv")
                if herg != 'kemp':
                    model = classes.ConcatMilnesModel(f'm{m}', prot, times,
                                                wins, conc, param_dict, sweeps = swps, v_hold = -90)
                else:
                    model = classes.ConcatMilnesModel(f'kemp-m{m}', prot, times,
                                                wins, conc, param_dict, sweeps = swps, v_hold = -90)

                Z_fit[conc] = model.simulate(drug_vals, dfconc['time'])
            Zfit_all[m] = Z_fit

    for j, m in enumerate(all_model_nums):
        if m in model_nums:
            print(f'plotting model {m} fit')
            fig, ax = plt.subplots(figsize=(14, 7))
            for conc, col in zip(concs, colrs):
                dfconc = pd.read_csv(f"{output_folder}/{conc}nM_block.csv")
                ax.plot(dfconc['time'], dfconc['current'], alpha = 0.2, linewidth = 0.1, color = col)
                ax.plot(dfconc['time'], Zfit_all[m][conc], alpha = 0.8, color = col)
            ax.set_ylim(top = 2, bottom = -0.5)
            ax.set_yticks(np.array([-0.5,0,0.5,1,1.5,2]))
            ax.set_title(f'    Model {m}', fontsize = 10)
            ax.set_xlabel('    Pulse', fontsize = 10)
            ax.set_ylabel('Proportion\n open', fontsize = 10)
            if args.f:
                plt.savefig(f"{output_folder}/model_fits_{m}_{herg}_dual.png", dpi=600, bbox_inches='tight')
            else:
                plt.savefig(f"{output_folder}/model_fits_{m}_{herg}.png", dpi=600, bbox_inches='tight')

    if args.c:
        # plot log-likelihoods
        fig, ax = plt.subplots(figsize=(7, 2))
        ax.scatter(all_model_nums,drug_fit_score,marker = 'x',color = '#1E152A')
        ax.set_ylabel('Maximised log-likelihood',fontsize=10)
        ax.set_xlabel('Fitted model',fontsize=10)
        ax.axhline(np.max(drug_fit_score)-10000, color = 'g', linestyle = '--', alpha = 0.5, label = '$10^4$ below max.')
        ax.axhline(np.max(drug_fit_score)-100000, color = 'r', linestyle = '--', alpha = 0.5, label = '$10^5$ below max.')
        ax.tick_params(axis='both', which='major', labelsize=8.5)
        ax.set_title(f'Optimised Protocol (nesting check = {nesting_pass})', fontsize=10)
        plt.legend(fontsize=7)
        if args.f:
            plt.savefig(f"{output_folder}/loglikelihoods_{herg}_dual.png", dpi=600, bbox_inches='tight')
        else:
            plt.savefig(f"{output_folder}/loglikelihoods_{herg}.png", dpi=600, bbox_inches='tight')

if __name__ == "__main__":
    if args.d == 'bepridil':
        concs = [30, 100, 300]
    elif args.d == 'quinidine':
        concs = [150, 500, 1500]
    elif args.d == 'terfenadine':
        concs = [60, 200, 600]
    elif args.d == 'verapamil':
        concs = [100, 300, 1000]
    elif args.d == 'diltiazem':
        concs = [3000, 10000, 30000]
    elif args.d == 'chlorpromazine':
        concs = [150, 500, 1500]
    elif args.d == 'DMSO':
        concs = [1]
    colrs = [f'C{i}' for i in range(len(concs))]
    m_list = ast.literal_eval(args.m)

    if args.f:
        #load pickled herg pars dict
        with open(f'{args.o}/herg_pars_{args.e}_dual2.pickle', 'rb') as f:
            param_dict = pickle.load(f)
    else:
        #load pickled herg pars dict
        with open(f'{args.o}/herg_pars_{args.e}.pickle', 'rb') as f:
            param_dict = pickle.load(f)

    main(m_list, args.p, args.t, args.b, args.e, args.o, args.s)
