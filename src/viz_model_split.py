# import modules
import os
import sys
import re
top_level_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, top_level_dir)
from methods import steps, all_model_nums
import methods.funcs as funcs
import numpy as np
import pandas as pd
import argparse
import ast
import myokit
from matplotlib import pyplot as plt
import pickle
import glob
from decimal import Decimal

parser = argparse.ArgumentParser(description='Plot fits and log-likelihoods')
parser.add_argument('-m', type=str, required=True, help='Model numbers')
parser.add_argument('-e', type=str, required=True, help='hERG model parameters')
parser.add_argument('-o', type=str, required=True, help='output folder for synthetic data')
parser.add_argument('-c', type=str, help='drug compound')
args = parser.parse_args()

colors = [
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#d62728",  # red
    "#9467bd",  # purple
    "#8c564b",  # brown
    "#e377c2",  # pink
    "#7f7f7f",  # gray
    "#bcbd22",  # yellow-green
    "#17becf",  # cyan
    "#aec7e8",  # light blue
    "#ffbb78",  # light orange
    "#98df8a",  # light green
    "#ff9896",  # light red
    "#c5b0d5",  # light purple
]

def main(model_nums, bounds, herg, output_folder):
    # get fitted drug-binding parameters
    drug_fit_pars = {}
    for j, m in enumerate(model_nums):
        csv_file  = glob.glob(f'{output_folder}/fits_dual/{model_nums[j]}_fit_*_points_{herg}.csv')[0]
        fitted_pars, _ = funcs.get_fitted_pars(csv_file)
        drug_fit_pars[m] = fitted_pars

    # get model output for fitted parameters
    synth_Zfit_all = {}
    synth_Xfit_all = {}
    all_traces = []
    for m in all_model_nums:
        if m in model_nums:
            drug_vals = drug_fit_pars[m]
            _, _, _, synth_Xfit_win, _, synth_Zfit_win, ts, _ = funcs.generate_data(herg, drug_vals, protocol_file, 0, times, bounds, m, concs, param_dict, notrecord=20000)
            synth_Zfit_all[m] = synth_Zfit_win
            synth_Xfit_all[m] = synth_Xfit_win
            trace_m = []
            for c in concs:
                trace_m = np.append(trace_m, synth_Xfit_win[c])
            all_traces.append(trace_m)

    ssq = [sum((m-n)**2) for i,m in enumerate(all_traces) for j,n in enumerate(all_traces) if i < j]
    ts = protocol.log_for_times(np.arange(0, max_time, steps))
    vs = protocol.value_at_times(np.arange(0, max_time, steps))
    fig, ax = plt.subplots(figsize = (5,3))
    ax.plot(ts['time'], vs)
    ax.axhline(0, color = 'k', linestyle = '--', alpha = 0.3)
    ax.set_ylim(bottom = -120, top = 80)
    ax.set_xlim(left = 0, right = np.max(ts['time']))
    ax.set_title(f"Log-likelihood = {'%.2E' % Decimal(np.median(ssq))}")
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Voltage (mV)')
    plt.tight_layout()
    plt.savefig(f'{args.o}/opt_prot_output/{protocol_file.split("/")[-1].split(".")[0]}.png')

    fig, axes = plt.subplots(len(concs), 1, figsize = (10, 6))
    for m,col in zip(synth_Xfit_all, colors):
        for i, c in enumerate(concs):
            model_trace = synth_Xfit_all[m][c]
            axes[i].plot(np.arange(0, int(len(model_trace)/2), 0.5), model_trace, color=col, label=f'Model {m}', alpha=0.65)
            if i == 2:
                axes[i].set_xlabel('Concatenated time (ms)')
    for i, c in enumerate(concs):
        axes[i].set_title(f'{c}nM {args.c}')
        axes[i].set_ylabel('Current (pA)')
        axes[i].axhline(0, color = 'k', linestyle = '--', alpha = 0.3)
        axes[i].set_xlim(left = 0, right = int(len(model_trace)/2))
    plt.suptitle(f'Model currents')
    axes[0].legend(bbox_to_anchor=(0., 1.4, 1., .102), loc='lower left',
                      ncols=3, mode="expand", borderaxespad=0., fontsize=10)
    plt.tight_layout()
    plt.savefig(f'{args.o}/opt_prot_output/{protocol_file.split("/")[-1].split(".")[0]}_model_split.png', dpi=200)

    fig, axes = plt.subplots(len(concs), 1, figsize = (18, 8))

    #plot data beneath (edit 14/10/25)
    #for i, c in enumerate(concs):
    #    df = pd.read_csv(f'data/{args.c}{c}.csv')
    #    axes[i].plot(df['0'], color='k', linewidth = 0.5, label=f'Data')

    for m,col in zip(synth_Zfit_all, colors):
        for i, c in enumerate(concs):
            model_trace = synth_Zfit_all[m][c]
            axes[i].plot(model_trace, color=col, label=f'Model {m}', alpha=0.8)
            axes[i].set_title(f'{c}nM {args.c}')
            axes[i].set_ylim(bottom=-0.5,top=2.5)
            axes[i].axhline(0, color = 'k', linestyle = '--')
            axes[i].axhline(1, color = 'k', linestyle = '--')
    plt.suptitle(f'Model blocks')
    axes[0].legend(bbox_to_anchor=(0., 1.4, 1., .102), loc='lower left',
                      ncols=3, mode="expand", borderaxespad=0., fontsize=9)
    plt.tight_layout()
    plt.savefig(f'{args.o}/opt_prot_output/{protocol_file.split("/")[-1].split(".")[0]}_model_split_open_prop.png', dpi=200)

if __name__ == "__main__":
    if args.c == 'verapamil':
        concs=[100,300,1000]
    elif args.c == 'bepridil':
        concs=[30,100,300]
    elif args.c == 'terfenadine':
        concs=[30,100,300]
    elif args.c == 'quinidine':
        concs=[150,500,1500]
    elif args.c == 'diltiazem':
        concs=[3000,10000,30000]
    elif args.c == 'chlorpromazine':
        concs=[150,500,1500]
    m_list = ast.literal_eval(args.m)

    m_str = ''
    for m in m_list:
        m_str+='_'
        m_str+=m

    #load pickled herg pars dict
    with open(f'{args.o}/herg_pars_{args.e}_dual2.pickle', 'rb') as f:
        param_dict = pickle.load(f)

    best_idx = None
    best_val = float("inf")

    for i in range(1, 21):
        filename = f"{args.o}/opt_prot_output/opt_out_{i}_output_{args.e}.txt"
        with open(filename, "r") as f:
            for line in f:
                if line.strip().startswith("Final objective cost:"):
                    # extract objective
                    match = re.search(r"Final objective cost:\s*([-\d\.eE]+)", line)
                    if match:
                        val = float(match.group(1))
                        if val < best_val:
                            best_val = val
                            best_idx = i
                    break

    print(f"Lowest objective cost: {best_val} at index {best_idx}")
    #for i in range(1, 21):
    i = best_idx
    protocol_file = f'{args.o}/opt_prot_output/opt_prot_{i}_{args.e}.mmt'
    protocol = myokit.load_protocol(protocol_file)
    max_time = protocol.characteristic_time()
    times = np.arange(0, max_time, steps)

    with open(f"{args.o}/opt_prot_output/prot_details_{i}_{args.e}.csv", "r") as f:
       win1 = f.readline().strip()
       win2 = f.readline().strip()

    bounds=ast.literal_eval(f'[[{win1}],[{win2}]]')
    main(m_list, bounds, args.e, args.o)

    '''
    ### comparison with manually designed protocol
    protocol_file = 'protocols/gary_manual.mmt'
    protocol = myokit.load_protocol(protocol_file)
    max_time = protocol.characteristic_time()
    times = np.arange(0, max_time, steps)
    bounds=ast.literal_eval(f'[[1000,1700],[2700,3400]]')
    main(m_list, bounds, args.e, args.o)

    ### comparison with baseline Milnes protocol
    protocol_file = 'protocols/Milnes_16102024_MA1_FP_RT.mmt'
    protocol = myokit.load_protocol(protocol_file)
    max_time = protocol.characteristic_time()
    times = np.arange(0, max_time, steps)
    bounds=ast.literal_eval(f'[[1350,11350]]')
    main(m_list, bounds, args.e, args.o)

    ### comparison with di Veroli protocol
    protocol_file = 'protocols/diVeroli.mmt'
    protocol = myokit.load_protocol(protocol_file)
    max_time = protocol.characteristic_time()
    times = np.arange(0, max_time, steps)
    bounds=ast.literal_eval(f'[[1000,7405]]')
    main(m_list, bounds, args.e, args.o)
    '''
