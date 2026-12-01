# import modules
import os
import sys
import argparse
import numpy as np
from matplotlib import pyplot as plt
top_level_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, top_level_dir)
from methods import all_model_nums
import methods.classes as classes
import pandas as pd
import pints
import glob
import pickle

# For a given drug, this script plots a 3x4 heatmap for each fitted binding model
# Rows are Fits (Milnes, Optprot, Both)
# Columns are Predictions (Milnes, MilnesSigmaFix, Optprot, OptprotSigmaFix)

#TODO generalise for drug
fit_folders = {'Milnes': ['outputs/20250801_MA_FP_RT_fast/quinidine', 'fits'],
               'OptProt': ['outputs/20251001_MA_FP_RT/quinidine', 'fits'],
               'Both': ['outputs/20251001_MA_FP_RT/quinidine', 'fits_dual']}

#TODO generalise for drug
protocols = {'Milnes': 'protocols/Milnes_16102024_MA1_FP_RT.mmt',
             'OptProt': 'protocols/optprot_quinidine.mmt'}

sweeps = {'Milnes': 10,
          'OptProt': 6}

v_hold = {'Milnes': -80,
          'OptProt': -90}

max_time = {'Milnes': {'diltiazem': 25350,
                       'chlorpromazine': 25350,
                       'quinidine': 25350,
                       'terfenadine': 25350,
                       'bepridil': 25350,
                       'verapamil': 25350},
           'OptProt': {'diltiazem': 56819,
                       'chlorpromazine': 56642,
                       'quinidine': 57012,
                       'terfenadine': 56336,
                       'bepridil': 55953,
                       'verapamil': 56436}}

#TODO generalise by drug
bounds_all = {'Milnes': [[1350, 11350]],
            'OptProt': [[1000, 11570], [32570, 43012]]}

concs_all = {'diltiazem': [3000,10000,30000],
             'chlorpromazine':[150,500,1500],
             'quinidine': [150,500,1500],
             'terfenadine': [30,100,300],
             'bepridil':[30,100,300],
             'verapamil': [100,300,1000]}

parser = argparse.ArgumentParser(description='Plot heatmap of log-likelihoods')
parser.add_argument('-d', type=str, required=True, help='drug compound')
parser.add_argument('-e', type=str, default='2025_Frankie_staircase_25C', help='herg model')
#parser.add_argument('-o', type=str, required=True, help='output folder for synthetic data')
args = parser.parse_args()

def get_pars(drug, models, herg, prot='Milnes'):
    '''
    Inputs:
    - drug: str representing drug compound of interest
    - models: list of binding model indexes
    - prot: protocol corresponding to fit
    Outputs:
    - pars: dictionary indexed by model number of best fitted binding model parameters
    '''
    pars = {}
    for j, m in enumerate(models):
        df = pd.read_csv(glob.glob(f'{fit_folders[prot][0]}/{fit_folders[prot][1]}/{models[j]}_fit_*_points_{herg}.csv')[0])
        parstring = df.loc[df['score'].idxmax()]['pars']
        cleaned_string = parstring.replace("[", "").replace("]", "").replace("\n", "").strip()
        parlist = [float(i) for i in cleaned_string.split(" ") if i]
        pars[m] = parlist
    return pars

def get_llhood(model_num, pars, herg, prot='Milnes', sigma_fix = None):
    '''
    Inputs:
    - model_num: str object of binding model number
    - pars: list of fitted parameters
    - herg: str for underlying herg model
    - prot: str of protocol we wish to evaluate the log-likelihood over
    - sigma_fix: boolean dictating whether the value of sigma should be considered fixed
    Outputs:
    - llhood: float of the log-likelihood value
    '''
    if sigma_fix is not None:
        with open(f'{fit_folders[prot][0]}/sigma_est.txt') as f:
            sigma_fix = float(f.read())

    dfy = pd.read_csv(f"{fit_folders[prot][0]}/control_fit.csv")
    mu_y = np.array(dfy['0'])

    with open(f'{fit_folders[prot][0]}/herg_pars_{herg}.pickle', 'rb') as f:
        param_dict = pickle.load(f)

    likelihoods = []
    for conc in concs:
        # Get data
        u = np.loadtxt(
            f'{fit_folders[prot][0]}/{conc}nM_block.csv',
            delimiter=',',
            skiprows=1
        )
        t_data = u[:, 0]
        z_data = u[:, 1]

        times = np.arange(0, max_time[prot][drug], 0.5)

        conditions = []
        for b in bounds_all[prot]:
            conditions.append(((times >= b[0]) & (times < b[-1])))
        win = np.zeros_like(conditions[0], dtype=bool)
        for condition in conditions:
            win |= condition

        # Create forward models
        if herg != 'kemp':
            model = classes.ConcatMilnesModel(f'm{model_num}', protocols[prot], times,
                                             win, conc, param_dict, sweeps = sweeps[prot], v_hold = v_hold[prot])
        else:
            model = classes.ConcatMilnesModel(f'kemp-m{model_num}', protocols[prot], times,
                                             win, conc, param_dict, sweeps = sweeps[prot], v_hold = v_hold[prot])

        # Create single output problem
        problem = pints.SingleOutputProblem(model, t_data, z_data)
        likelihoods.append(classes.NormalRatioLogLikelihood(problem, mu_y, sigma_fix = sigma_fix))

    if len(likelihoods) > 1:
        f = pints.SumOfIndependentLogPDFs(likelihoods)
    else:
        f = likelihoods[0]

    llhood = f(pars)
    return llhood

if __name__ == "__main__":
    # read arguments and define list of models
    drug = args.d
    herg = args.e
    #output_folder = args.o
    models = all_model_nums
    concs = concs_all[drug]

    # get fitted parameters for each protocol
    milnes_pars = get_pars(drug, models, herg, prot='Milnes')
    optprot_pars = get_pars(drug, models, herg, prot='OptProt')
    both_pars = get_pars(drug, models, herg, prot='Both')

    all_heatmaps = []

    # for each model get log-likelihoods based on pars
    for m in all_model_nums:
        # get model-specific parameters
        milnes_m = milnes_pars[m]
        optprot_m = optprot_pars[m]
        both_m = both_pars[m]

        heatmap_d = np.zeros((3,4))
        # for each protocol calculate the log-likelihood for each prediction column
        for i, p in enumerate([milnes_m, optprot_m, both_m]):
            milnes_pred = get_llhood(m, p, herg, prot='Milnes', sigma_fix = None)
            milnes_pred_sigmafix = get_llhood(m, p, herg, prot='Milnes', sigma_fix = True)
            optprot_pred = get_llhood(m, p, herg, prot='OptProt', sigma_fix = None)
            optprot_pred_sigmafix = get_llhood(m, p, herg, prot='OptProt', sigma_fix = True)
            heatmap_d[i,:] = [milnes_pred, milnes_pred_sigmafix, optprot_pred, optprot_pred_sigmafix]
        all_heatmaps.append(heatmap_d)

    # plot 3x4 matrix as heatmap
    min_val = np.min(all_heatmaps)
    max_val = np.max(all_heatmaps)
    for i, m in enumerate(all_model_nums):
        fig,ax = plt.subplots()
        cax1 = ax.imshow(all_heatmaps[i], cmap='viridis', interpolation='nearest', vmin = min_val, vmax = max_val)
        cb1 = fig.colorbar(cax1)
        cb1.ax.tick_params(labelsize=10)

        # Add labels
        ax.set_ylabel('Data Fitted', fontsize = 10)
        ax.set_title('Prediction vs. Fit', fontsize = 10)
        ax.set_xlabel('Protocol Prediction', fontsize = 10)
        ax.set_xticks(np.arange(0,4,1),['Milnes', 'Milnes (sigma fix)', 'Opt Prot', 'Opt Prot (sigma fix)'])
        ax.set_yticks(np.arange(0,3,1),['Milnes', 'Opt Prot', 'Both'])

        # Loop over data dimensions and create text annotations.
        for j in range(np.shape(all_heatmaps[i])[0]):
            for k in range(np.shape(all_heatmaps[i])[1]):
                text = ax.text(k, j, "{:.2e}".format(all_heatmaps[i][j, k]),
                       ha="center", va="center", color="w")

        plt.tight_layout()
        plt.savefig(f'outputs/heatmap_model_{m}.png')
