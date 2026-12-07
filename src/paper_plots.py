# import modules
import os
import sys
top_level_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, top_level_dir)
import methods.funcs as funcs
import methods.classes as classes
from methods import steps
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import argparse
import ast
import pickle
import glob
import pints
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec

def parse_list_of_lists(s):
    try:
        # Convert the string representation of the list to an actual list
        return ast.literal_eval(s)
    except Exception as e:
        raise argparse.ArgumentTypeError(f"Invalid list of lists: {s}") from e

concs_all = {'diltiazem': [3000,10000,30000],
             'chlorpromazine':[150,500,1500],
             'quinidine': [150,500,1500],
             'bepridil': [30,100,300],
             'verapamil': [100,300,1000]}

_pars_index = {
    '1': {'kon_o': 0, 'koff_o': 1, 'kon_i': 0, 'koff_i': 1, 'hill': 2},
    '2': {'kon_o': 0, 'koff_o': 1, 'kon_i': 'NA', 'koff_i': 'NA', 'hill': 2},
    '2i': {'kon_o': 'NA', 'koff_o': 'NA', 'kon_i': 0, 'koff_i': 1, 'hill': 2},
    '3': {'kon_o': 0, 'koff_o': 1, 'kon_i': 0, 'koff_i': 1, 'hill': 2},
    '4': {'kon_o': 0, 'koff_o': 1, 'kon_i': 0, 'koff_i': 1, 'hill': 2},
    '5': {'kon_o': 0, 'koff_o': 1, 'kon_i': 'NA', 'koff_i': 'NA', 'hill': 2},
    '5i': {'kon_o': 'NA', 'koff_o': 'NA', 'kon_i': 0, 'koff_i': 1, 'hill': 2},
    '6': {'kon_o': 0, 'koff_o': 1, 'kon_i': 0, 'koff_i': 1, 'hill': 3},
    '6f': {'kon_o': 0, 'koff_o': 1, 'kon_i': 0, 'koff_i': 1, 'hill': 4},
    '7': {'kon_o': 0, 'koff_o': 1, 'kon_i': 2, 'koff_i': 3, 'hill': 4},
    '8': {'kon_o': 0, 'koff_o': 1, 'kon_i': 2, 'koff_i': 'MR', 'hill': 3},
    '9': {'kon_o': 0, 'koff_o': 1, 'kon_i': 2, 'koff_i': 'MR', 'hill': 3},
    '10': {'kon_o': 0, 'koff_o': 1, 'kon_i': 2, 'koff_i': 'MR', 'hill': 4},
    '10f': {'kon_o': 0, 'koff_o': 1, 'kon_i': 2, 'koff_i': 'MR', 'hill': 5},
    '11': {'kon_o': 0, 'koff_o': 1, 'kon_i': 0, 'koff_i': 1, 'hill': 4},
    '12': {'kon_o': 0, 'koff_o': 1, 'kon_i': 0, 'koff_i': 1, 'hill': 3},
    '13': {'kon_o': 0, 'koff_o': 1, 'kon_i': 0, 'koff_i': 1, 'hill': 2}
}

colrs = [
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
]

datasets = ['Milnes', 'Opt Prot', 'Opt Prot 2']

parser = argparse.ArgumentParser(description='Plot fits and log-likelihoods')
parser.add_argument('-m', type=str, required=True, help='Model numbers')
parser.add_argument('-p', type=str, nargs='*', required=True, help='Protocol 1 file names')
parser.add_argument('-t', type=float, nargs='*', required=True, help='Max times')
parser.add_argument('-b', type=parse_list_of_lists, nargs='*', required=True, help='Protocol 1 window(s) of interest')
parser.add_argument('-e', type=str, required=True, help='hERG model parameters')
parser.add_argument('-o', type=str, nargs='*', required=True, help='output folders for synthetic data')
parser.add_argument('-d', type=str, help='drug compound')
parser.add_argument('-s', type=int, nargs='*', help='no. of sweeps')
args = parser.parse_args()

def main(model_num, prots, max_times, bounds, herg, output_folders, swps):

    mu_ys = []
    fitted_pars_full = []
    """
    for output_folder in output_folders:
        # get mu_y for each dataset
        dfy = pd.read_csv(f"{output_folder}/control_fit.csv")
        mu_y = np.array(dfy['0'])
        mu_ys.append(mu_y)

        # get fitted parameters and log-likelihood for Milnes protocol (prot1)
        csv_file  = glob.glob(f'{output_folder}/fits/{model_num}_fit_*_points_{herg}.csv')[0]
        fitted_pars, _ = funcs.get_fitted_pars(csv_file)
        fitted_pars_full.append(fitted_pars)

    # get fitted parameters and log-likelihood for dual fit
    csv_file_dual  = glob.glob(f'{output_folders[1]}/fits_dual/{model_num}_fit_*_points_{herg}.csv')[0]
    fitted_pars_dual, _ = funcs.get_fitted_pars(csv_file_dual)
    fitted_pars_full.append(fitted_pars_dual)
    """

    # get fitted parameters and log-likelihood for all fit
    csv_file_all  = glob.glob(f'{output_folders[2]}/fits_all/{model_num}_fit_*_points_{herg}.csv')[0]
    fitted_pars_all, _ = funcs.get_fitted_pars(csv_file_all)
    fitted_pars_full.append(fitted_pars_all)

    # get data for Milnes, Opt Prot, and Opt Prot2 protocols
    data1 = {}
    data2 = {}
    data3 = {}
    for conc in concs:
        data1[conc] = pd.read_csv(f"{output_folders[0]}/{conc}nM_block.csv")
        data2[conc] = pd.read_csv(f"{output_folders[1]}/{conc}nM_block.csv")
        data3[conc] = pd.read_csv(f"{output_folders[2]}/{conc}nM_block.csv")

    # get times and windows for each protocol
    times1 = np.arange(0, max_times[0], steps)
    times2 = np.arange(0, max_times[1], steps)
    times3 = np.arange(0, max_times[2], steps)
    conditions1 = []
    conditions2 = []
    conditions3 = []
    for b in bounds[0]:
        conditions1.append((times1 >= b[0]) & (times1 < b[-1]))
    for b in bounds[1]:
        conditions2.append((times2 >= b[0]) & (times2 < b[-1]))
    for b in bounds[2]:
        conditions3.append((times3 >= b[0]) & (times3 < b[-1]))
    wins1 = np.zeros_like(conditions1[0], dtype=bool)
    wins2 = np.zeros_like(conditions2[0], dtype=bool)
    wins3 = np.zeros_like(conditions3[0], dtype=bool)
    for condition in conditions1:
        wins1 |= condition
    for condition in conditions2:
        wins2 |= condition
    for condition in conditions3:
        wins3 |= condition

    # get model predicitions and all llhoods for each protocol, parameter set, and concentration
    herg_ind = 0
    Z_pred_all = []
    llhood_all = []
    for prot, times, wins, swps, data, v_hold, mu_y in zip(prots,[times1,times2,times3],[wins1,wins2,wins3],swps,[data1,data2,data3],[-80,-90,-90],mu_ys):
        for pars in fitted_pars_full:
            Z_pred = {}
            likelihoods = []
            for conc in concs:
                model = classes.ConcatMilnesModel(f'm{model_num}', prot, times, wins, conc, param_dicts[herg_ind], sweeps = swps, v_hold = v_hold)
                Z_pred[conc] = model.simulate(pars, data[conc]['time'])
                # Create single output problem
                problem = pints.SingleOutputProblem(model, data[conc]['time'], data[conc]['current'])
                likelihoods.append(classes.NormalRatioLogLikelihood(problem, mu_y))
            if len(likelihoods) > 1:
                f = pints.SumOfIndependentLogPDFs(likelihoods)
            else:
                f = likelihoods[0]
            llhood_all.append(f(pars))
            Z_pred_all.append(Z_pred)
            herg_ind+=1

    tcs_o = []
    binfs_o = []
    tcs_i = []
    binfs_i = []
    tcs_oi = []
    binfs_oi = []
    tcs_11 = []
    binfs_11 = []
    for pars in fitted_pars_full:
        kon_o_ind = _pars_index[model_num]['kon_o']
        koff_o_ind = _pars_index[model_num]['koff_o']
        kon_i_ind = _pars_index[model_num]['kon_i']
        koff_i_ind = _pars_index[model_num]['koff_i']
        hill_ind = _pars_index[model_num]['hill']
        # get kon (open)
        if kon_o_ind == 'NA':
            kon_o = 'NA'
        else:
            kon_o = pars[kon_o_ind]
        # get koff (open)
        if koff_o_ind == 'NA':
            koff_o = 'NA'
        else:
            koff_o = pars[koff_o_ind]
        # get kon (inactive)
        if kon_i_ind == 'NA':
            kon_i = 'NA'
        else:
            kon_i = pars[kon_i_ind]
        # get koff (inactive)
        if koff_i_ind == 'NA':
            koff_i = 'NA'
        elif koff_i_ind == 'MR':
            koff_i = kon_i*koff_o/kon_o
        else:
            koff_i = pars[koff_i_ind]
        # get hill
        hill = pars[hill_ind]

        if model_num == '12':
            kon_o = pars[kon_o_ind]*pars[1]/(D**hill+pars[2])
            kon_i = pars[kon_i_ind]*pars[1]/(D**hill+pars[2])

        if model_num == '11':
            ku = pars[2]
            kt = pars[3]
            tc_11 = 1/(ku+kt)
            binf_11 = ku/(ku+kt)
            tcs_11.append(tc_11)
            binfs_11.append(binf_11)

        if (kon_o_ind == kon_i_ind) and (koff_o_ind == koff_i_ind):
            tc = 1/(kon_o+koff_o)
            binf = (koff_o/kon_o)/((D**hill)+(koff_o/kon_o))
            tcs_oi.append(tc)
            binfs_oi.append(binf)
        else:
            if 'NA' not in [kon_o, koff_o]:
                tc_o = 1/(kon_o+koff_o)
                binf_o = (koff_o/kon_o)/((D**hill)+(koff_o/kon_o))
            else:
                tc_o = -100
                binf_o = -100
            if 'NA' not in [kon_i, koff_i]:
                tc_i = 1/(kon_i+koff_i)
                binf_i = (koff_i/kon_i)/((D**hill)+(koff_i/kon_i))
            else:
                tc_i = -100
                binf_i = -100
            tcs_o.append(tc_o)
            tcs_i.append(tc_i)
            binfs_o.append(binf_o)
            binfs_i.append(binf_i)

    return llhood_all, Z_pred_all, data1, data2, data3, tcs_o, tcs_i, binfs_o, binfs_i, tcs_oi, binfs_oi, tcs_11, binfs_11

if __name__ == "__main__":
    concs = concs_all[args.d]
    D = concs[1]
    colrs = [f'C{i}' for i in range(len(concs))]
    m_list = ast.literal_eval(args.m)

    param_dicts = []
    for i in range(len(args.o)):
        for outdir in args.o:
            with open(f'{outdir}/herg_pars_{args.e}.pickle', 'rb') as f:
                param_dict = pickle.load(f)
            param_dicts.append(param_dict)

        with open(f'{args.o[2]}/herg_pars_{args.e}_all{i+1}.pickle', 'rb') as f:
            param_dict_all = pickle.load(f)
        param_dicts.append(param_dict_all) #dual
        param_dicts.append(param_dict_all) #all

    all_llhoods = {}
    all_Z_pred = {}
    all_tcs_o = {}
    all_tcs_i = {}
    all_tcs_oi = {}
    all_tcs_11 = {}
    all_binfs_o = {}
    all_binfs_i = {}
    all_binfs_oi = {}
    all_binfs_11 = {}
    print('Getting data etc.')
    for m in m_list:
        print(m)
        llhoods_model, Z_pred_model, data1, data2, data3, tcs_o_model, tcs_i_model, binfs_o_model, binfs_i_model, tcs_oi_model, binfs_oi_model, tcs_11_model, binfs_11_model = main(
            m, args.p, args.t, args.b, args.e, args.o, args.s)
        all_llhoods[m] = llhoods_model
        all_Z_pred[m] = Z_pred_model
        all_tcs_o[m] = tcs_o_model
        all_tcs_i[m] = tcs_i_model
        all_tcs_oi[m] = tcs_oi_model
        all_tcs_11[m] = tcs_11_model
        all_binfs_o[m] = binfs_o_model
        all_binfs_i[m] = binfs_i_model
        all_binfs_oi[m] = binfs_oi_model
        all_binfs_11[m] = binfs_11_model

    # now we have a list of 6 dictionaries for each combo of protocol and fitted pars
    # and a list of log-likelihoods
    print('Plotting...')
    fig = plt.figure(figsize=(7.2, 7.2))
    #fig = plt.figure(figsize=(7.2, 5.78))
    gs = gridspec.GridSpec(4, 1, height_ratios=[1, 1, 1, 0.65])
    #gs = gridspec.GridSpec(3, 2, height_ratios=[1, 1, 0.65])

    # First row: axis spanning both columns
    ax1 = fig.add_subplot(gs[0, :])

    # Second row: axis spanning both columns
    ax2 = fig.add_subplot(gs[1, :])

    # Third row: one axis per column
    ax3 = fig.add_subplot(gs[2, :])
    ax4 = fig.add_subplot(gs[3, :])
    #ax3 = fig.add_subplot(gs[2, 0])
    #ax4 = fig.add_subplot(gs[2, 1])

    ### ax1: milnes fits ###
    # plot milnes data
    for conc, col in zip(concs, colrs):
        ax1.plot(data1[conc]['time'], data1[conc]['current'], color = col, alpha = 0.4, linewidth = 0.05)
        #ax1.plot(data2[conc]['time'], data2[conc]['current'], color = col, alpha = 0.4, linewidth = 0.05)
    # plot model (all) fits to milnes data
    i = 0 
    for m in m_list:
        for conc, col in zip(concs, colrs):
            if i < 3:
                ax1.plot(data1[conc]['time'], all_Z_pred[m][0][conc], color = col, alpha = 0.75, linewidth = 0.5, label = f'{conc}nM')
                #ax1.plot(data2[conc]['time'], all_Z_pred[m][8][conc], color = col, alpha = 0.75, linewidth = 0.5, label = f'{conc}nM')
                i += 1
            else:
                ax1.plot(data1[conc]['time'], all_Z_pred[m][0][conc], color = col, alpha = 0.75, linewidth = 0.5)
                #ax1.plot(data2[conc]['time'], all_Z_pred[m][8][conc], color = col, alpha = 0.75, linewidth = 0.5)

    ### ax2: all fits cf. opt prot data ###
    # plot optprot data
    for conc, col in zip(concs, colrs):
        ax2.plot(data2[conc]['time'], data2[conc]['current'], color = col, alpha = 0.4, linewidth = 0.05)
        #ax2.plot(data3[conc]['time'], data3[conc]['current'], color = col, alpha = 0.4, linewidth = 0.05)
    # plot model (all) fits to optprot data
    for m in m_list:
        for conc, col in zip(concs, colrs):
            ax2.plot(data2[conc]['time'], all_Z_pred[m][1][conc], color = col, alpha = 0.75, linewidth = 0.5)
            #ax2.plot(data3[conc]['time'], all_Z_pred[m][13][conc], color = col, alpha = 0.75, linewidth = 0.5)

    ### ax3: all fits cf. opt prot 2 data ###
    # plot optprot data
    for conc, col in zip(concs, colrs):
        ax3.plot(data3[conc]['time'], data3[conc]['current'], color = col, alpha = 0.4, linewidth = 0.05)
    # plot model (all) fits to optprot 2 data
    for m in m_list:
        for conc, col in zip(concs, colrs):
            ax3.plot(data3[conc]['time'], all_Z_pred[m][2][conc], color = col, alpha = 0.75, linewidth = 0.5)
        
    ### ax3: milnes fit llhoods ###
    milnes_llhoods = []
    for i, m in enumerate(m_list):
        ax3.scatter([i], [all_llhoods[m][0]], marker = 'x', color = 'k', alpha = 0.8)
        #ax3.scatter([i], [all_llhoods[m][8]], marker = 'x', color = 'k', alpha = 0.8)
        #milnes_llhoods.append(all_llhoods[m][0])
    #ax3.scatter([np.argmax(milnes_llhoods)], [max(milnes_llhoods)], marker = 'x', color = 'r')
    # emphasise best model fit
    #for conc in concs1:
    #    ax1.plot(data1[conc]['time'], all_Z_pred[m_list[np.argmax(milnes_llhoods)]][0][conc], color = 'r', alpha = 0.8, linewidth = 0.9, linestyle = '--')

    ### ax4: optprot1/2+milnes fit llhoods ###
    full_llhoods = []
    for i, m in enumerate(m_list):
        ax4.scatter([i], [all_llhoods[m][0]+all_llhoods[m][1]+all_llhoods[m][2]], marker = 'x', color = 'k', alpha = 0.8)
        #ax4.scatter([i], [all_llhoods[m][13]], marker = 'x', color = 'k', alpha = 0.8)
        #full_llhoods.append(all_llhoods[m][4]+all_llhoods[m][9]+all_llhoods[m][14])
    #ax4.scatter([np.argmax(dual_llhoods)], [max(dual_llhoods)], marker = 'x', color = 'r')
    # emphasise best model fit
    #for conc in concs2:
    #    ax2.plot(data2[conc]['time'], all_Z_pred[m_list[np.argmax(dual_llhoods)]][5][conc], color = 'r', alpha = 0.8, linewidth = 0.9, linestyle = '--')

    ax1.set_title('All fit (under Milnes protocol)', fontsize=12.5)
    #ax1.set_title('Dual fit Milnes+OptProt1 (under OptProt1)', fontsize=12.5)
    ax2.set_title('All fit (under 1st optimised protocol)', fontsize=12.5)
    #ax2.set_title('Dual fit Milnes+OptProt1 (under OptProt2)', fontsize=12.5)
    ax3.set_title('All fit (under 2nd optimised protocol)', fontsize=12.5)
    #ax3.set_title('Dual fit Milnes+OptProt1 (under OptProt1)', fontsize=12.5)
    ax4.set_title('All fits', fontsize=12.5)
    #ax4.set_title('Dual fit Milnes+OptProt1 (under OptProt2)', fontsize=12.5)

    for ax in [ax1,ax2,ax3]:
        ax.set_ylim(-0.2, 1.2)
        ax.set_ylabel('Prop. open', fontsize=11)
        ax.set_xlabel('Sweep', fontsize=11)
        ax.axhline(0, linestyle = '--', alpha = 0.8, color = 'k')
        ax.axhline(1, linestyle = '--', alpha = 0.8, color = 'k')
        ax.set_yticks(np.array([0,0.5,1.0]))

    ax1.set_xticks(np.arange(5000, 100000, 10000), labels=np.arange(1,11,1))
    ax1.set_xlim(0, 100000)

    len2 = len(data2[conc]['time'])/2
    ax2.set_xticks(np.arange(len2/(args.s[1]*2), len2, len2/args.s[1]), labels=np.arange(1,7,1))
    ax2.set_xlim(0, len2)

    len3 = len(data3[conc]['time'])/2
    ax3.set_xticks(np.arange(len3/(args.s[2]*2), len3, len3/args.s[2]), labels=np.arange(1,7,1))
    ax3.set_xlim(0, len3)

    for ax in [ax4]:
        ax.set_xticks(np.arange(0, len(m_list), 1), labels = m_list)
    #ax.set_ylim(80000, 1.5e6) #bepridil
    #ax.set_ylim(0.75e6, 2.5e6) #quinidine
    #ax.set_ylim(0, 1.5e6) #verapamil
    #ax.set_ylim(0, 2.5e6) #diltiazem
    #ax.set_ylim(0.75e6, 2.6e6) #chlorpromazine
        ax.set_ylabel('$log(L)$', fontsize=11)
        ax.set_xlabel('Model', fontsize=11)

    # add legend
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.2), ncol=3, fontsize = 10)

    plt.tight_layout()
    #plt.savefig(f"{args.o[2]}/paperplot_{args.e}_{args.d}_dualMilnesOptProt1.png", dpi=250, bbox_inches='tight')
    plt.savefig(f"{args.o[2]}/paperplot_{args.e}_{args.d}_allfit.png", dpi=250, bbox_inches='tight')

    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2,2, figsize=(7.2,4.4))
    #fig, ((ax1, ax2)) = plt.subplots(2,1, figsize=(7.2,5.2))

    ### ax1: dual fits to milnes data ###
    # plot milnes data
    for conc1, col in zip(concs1, colrs):
        ax1.plot(data1[conc1]['time'], data1[conc1]['current'], color = col, alpha = 0.4, linewidth = 0.05)
    # plot dual fits to milnes data
    for m in m_list:
        for conc, col in zip(concs1, colrs):
            if m in ['6','7','8','2i']:
                ax1.plot(data1[conc]['time'], all_Z_pred[m][2][conc], color = col, alpha = 0.85, linewidth = 0.6, linestyle = '--')
            else:
                ax1.plot(data1[conc]['time'], all_Z_pred[m][2][conc], color = col, alpha = 0.85, linewidth = 0.6)
    
    ### ax2: dual fits to opt prot data ###
    # plot optprot data
    for conc2, col in zip(concs2, colrs):
        ax2.plot(data2[conc2]['time'], data2[conc2]['current'], color = col, alpha = 0.4, linewidth = 0.05)
    # plot dual fits to optprot data
    i = 0
    for m in m_list:
        for conc, col in zip(concs2, colrs):
            if m in ['6','7','8','2i']:
                ax2.plot(data2[conc]['time'], all_Z_pred[m][5][conc], color = col, alpha = 0.85, linewidth = 0.6, linestyle = '--', )
            else:
                if i < 3:
                    ax2.plot(data2[conc]['time'], all_Z_pred[m][5][conc], color = col, alpha = 0.85, linewidth = 0.6, label = f'{conc}nM')
                    i+=1
                else:
                    ax2.plot(data2[conc]['time'], all_Z_pred[m][5][conc], color = col, alpha = 0.85, linewidth = 0.6)
        
    ax1.set_title('Dual fits (under Milnes protocol)', fontsize=12.5)
    ax2.set_title('Dual fits (under optimised protocol)', fontsize=12.5)

    ax1.set_xticks(np.arange(5000, 100000, 10000), labels=np.arange(1,11,1))
    ax1.set_xlim(0, 100000)
    #ax1.plot([-10],[-10], color = 'grey', linewidth = 0.6, label = 'Model 11 - Trapping')
    #ax1.plot([-10],[-10], color = 'grey', linewidth = 0.6, linestyle = '--', label = 'Model 7 - Non-trapping')

    len2 = len(data2[conc]['time'])/2
    ax2.set_xticks(np.arange(len2/(args.s2*2), len2, len2/args.s2), labels=np.arange(1,7,1))
    ax2.set_xlim(0, len2)

    ### ax3: optimised protocol fits to milnes data ###
    # plot milnes data
    for conc1, col in zip(concs1, colrs):
        ax3.plot(data1[conc1]['time'], data1[conc1]['current'], color = col, alpha = 0.4, linewidth = 0.05)
    # plot optprot fit to milnes data
    for m in m_list:
        for conc, col in zip(concs1, colrs):
            #if m == '7':
            #    ax3.plot(data1[conc]['time'], all_Z_pred[m][1][conc], color = col, alpha = 0.85, linewidth = 0.6, linestyle = '--')
            #else:
            ax3.plot(data1[conc]['time'], all_Z_pred[m][1][conc], color = col, alpha = 0.85, linewidth = 0.6)
    
    ### ax4: milnes fits to opt prot data ###
    # plot optprot data
    for conc2, col in zip(concs2, colrs):
        ax4.plot(data2[conc2]['time'], data2[conc2]['current'], color = col, alpha = 0.4, linewidth = 0.05)
    # plot milnes fit to optprot data
    for m in m_list:
        for conc, col in zip(concs2, colrs):
            #if m == '7':
            #    ax4.plot(data2[conc]['time'], all_Z_pred[m][5][conc], color = col, alpha = 0.85, linewidth = 0.6, linestyle = '--' )
            #else:
            ax4.plot(data2[conc]['time'], all_Z_pred[m][3][conc], color = col, alpha = 0.85, linewidth = 0.6)
        
    ax3.set_title('Optimised protocol fits, Milnes predictions', fontsize=11.5)
    ax4.set_title('Milnes fits, optimised protocol predictions', fontsize=11.5)

    for ax in [ax1,ax2,ax3,ax4]:
        ax.set_ylim(-0.2, 1.2)
        ax.set_ylabel('Prop. open', fontsize=11)
        ax.set_xlabel('Sweep', fontsize=11)
        ax.axhline(0, linestyle = '--', alpha = 0.8, color = 'k')
        ax.axhline(1, linestyle = '--', alpha = 0.8, color = 'k')
        ax.set_yticks(np.array([0,0.5,1.0]))

    ax3.set_xticks(np.arange(5000, 100000, 10000), labels=np.arange(1,11,1))
    ax3.set_xlim(0, 100000)

    ax4.set_xticks(np.arange(len2/(args.s2*2), len2, len2/args.s2), labels=np.arange(1,7,1))
    ax4.set_xlim(0, len2)

    #ax1.legend(loc='lower right', bbox_to_anchor = [1, 1.03], fontsize = 8)

    # 1. Grab the handles and labels specifically from the top-right axis
    handles, labels = ax2.get_legend_handles_labels()

    fig.legend(
        handles=handles, 
        labels=labels, 
        loc='lower center',       # Anchor the bottom of the legend
        bbox_to_anchor=(0.5, 0.93), # Place anchor at 50% width, 93% height of figure
        ncol=3,
        frameon=True
    )

    # --- Adjusting Layout to Prevent Overlap ---
    plt.tight_layout()

    # Push the top edge of the subplots down to 0.85 (85% of figure height)
    # This creates a dedicated whitespace "gutter" at the top for the legend
    fig.subplots_adjust(top=0.85)
    
    plt.savefig(f"{args.o2}/thesisplot_{args.e}_{args.d}_subset.png", dpi=250, bbox_inches='tight')
    """
    """
    for m in m_list:
        print(f'Model: {m}')
        # creating grid for subplots
        fig = plt.figure()
        fig.set_figheight(12)
        fig.set_figwidth(6)

        ax1 = plt.subplot2grid(shape=(3, 3), loc=(0, 0), colspan=3)
        ax2 = plt.subplot2grid(shape=(3, 3), loc=(1, 0), colspan=1)
        ax3 = plt.subplot2grid(shape=(3, 3), loc=(1, 2), rowspan=2)
        ax4 = plt.subplot2grid((3, 3), (2, 0))
        ax5 = plt.subplot2grid((3, 3), (2, 1), colspan=1)

        # creating grid for subplots
        fig = plt.figure()
        fig.set_figheight(10)
        fig.set_figwidth(18)

        ax1 = plt.subplot2grid(shape=(4, 12), loc=(0, 0), colspan=5)
        ax2 = plt.subplot2grid(shape=(4, 12), loc=(0, 5), colspan=1)
        ax3 = plt.subplot2grid(shape=(4, 12), loc=(1, 0), colspan=5)
        ax4 = plt.subplot2grid(shape=(4, 12), loc=(1, 5), colspan=1)

        ax5 = plt.subplot2grid(shape=(4, 12), loc=(0, 6), colspan=5)
        ax6 = plt.subplot2grid(shape=(4, 12), loc=(0, 11), colspan=1)
        ax7 = plt.subplot2grid(shape=(4, 12), loc=(1, 6), colspan=5)
        ax8 = plt.subplot2grid(shape=(4, 12), loc=(1, 11), colspan=1)

        ax9 = plt.subplot2grid(shape=(4, 12), loc=(2, 0), colspan=5)
        ax10 = plt.subplot2grid(shape=(4, 12), loc=(2, 5), colspan=1)
        ax11 = plt.subplot2grid(shape=(4, 12), loc=(3, 0), colspan=5)
        ax12 = plt.subplot2grid(shape=(4, 12), loc=(3, 5), colspan=1)

        ax13 = plt.subplot2grid(shape=(4, 12), loc=(2, 6), colspan=6, rowspan = 2)

        ax1.set_title('Milnes fit')
        ax2.set_title('$log(L)$')

        ax3.set_title('Milnes fit, optimised protocol prediction')
        ax4.set_title('$log(L)$')

        ax5.set_title('Optimised protocol fit, Milnes prediction')
        ax6.set_title('$log(L)$')

        ax7.set_title('Optimised protocol fit')
        ax8.set_title('$log(L)$')

        ax9.set_title('Fit both datasets, Milnes prediction')
        ax10.set_title('$log(L)$')

        ax11.set_title('Fit both datasets, optimised protocol prediction')
        ax12.set_title('$log(L)$')

        ax13.set_title('Time constant vs. steady state')
        ax13.grid(visible=True)

        # plot likelihoods
        for ax,l,ind in zip([ax2, ax6, ax10, ax4, ax8, ax12], all_llhoods[m], np.arange(0, 6, 1)):
            for model in all_llhoods:
                ax.scatter([1], [all_llhoods[model][ind]], marker = 'x', color = 'k', alpha = 0.2)
            ax.scatter([1], [l], marker = 'x', color = 'r', alpha = 0.9)
            ax.set_xticks([])

        # plot data
        for conc1, conc2, col in zip(concs1, concs2, colrs):
            for ax in [ax1, ax5, ax9]:
                ax.plot(data1[conc1]['time'], data1[conc1]['current'], color = col, alpha = 0.2, linewidth = 0.1)
            for ax in [ax3, ax7, ax11]:
                ax.plot(data2[conc2]['time'], data2[conc2]['current'], color = col, alpha = 0.2, linewidth = 0.1)

        # plot model output
        for z, ax in zip(all_Z_pred[m][:3], [ax1, ax5, ax9]):
            for conc, col in zip(concs1, colrs):
                ax.plot(data1[conc]['time'], z[conc], color = col, alpha = 0.85)

        for z, ax in zip(all_Z_pred[m][3:], [ax3, ax7, ax11]):
            for conc, col in zip(concs2, colrs):
                ax.plot(data2[conc]['time'], z[conc], color = col, alpha = 0.85)

        for ax in [ax1,ax3,ax5,ax7,ax9,ax11]:
            ax.set_ylim(-0.2, 1.2)
            ax.set_ylabel('Proportion open', fontsize=10)
            ax.set_xlabel('Sweep')
            ax.axhline(0, linestyle = '--', alpha = 0.8, color = 'k')
            ax.axhline(1, linestyle = '--', alpha = 0.8, color = 'k')
            ax.set_yticks(np.array([0,0.2,0.4,0.6,0.8,1.0]))

        for ax in [ax1, ax5, ax9]:
            ax.set_xticks(np.arange(5000, 100000, 10000), labels=np.arange(1,11,1))
            ax.set_xlim(0, 100000)

        len2 = len(data2[conc]['time'])/2
        for ax in [ax3, ax7, ax11]:
            ax.set_xticks(np.arange(len2/(args.s2*2), len2, len2/args.s2), labels=np.arange(1,7,1))
            ax.set_xlim(0, len2)

        # plot tau vs. binf plot
        for j, k in enumerate(datasets):
            for model in all_binfs_o:
                if all_binfs_o[model] != []:
                    ax13.scatter(all_binfs_i[model][j], all_tcs_i[model][j], marker = 'x', color = 'k', alpha = 0.2, s = 120)
                    ax13.scatter(all_binfs_o[model][j], all_tcs_o[model][j], marker = 'o', color = 'k', alpha = 0.2, s = 120)
                else:
                    ax13.scatter(all_binfs_oi[model][j], all_tcs_oi[model][j], marker = '^', color = 'k', alpha = 0.2, s = 120)

        #for j, k in enumerate(datasets):
        #    ax13.scatter(all_binfs_11['11'][j], all_tcs_11['11'][j], marker = 'v', color = 'k', alpha = 0.2, s = 120)

        for j, k in enumerate(datasets):
            if all_binfs_o[m] != []:
                ax13.scatter(all_binfs_i[m][j], all_tcs_i[m][j], marker = 'x', color = colrs[j], alpha = 0.8, s = 120)
                ax13.scatter(all_binfs_o[m][j], all_tcs_o[m][j], marker = 'o', color = colrs[j], alpha = 0.8, s = 120)
            else:
                ax13.scatter(all_binfs_oi[m][j], all_tcs_oi[m][j], marker = '^', color = colrs[j], alpha = 0.8, s = 120)

        if m == '11':
            for j, k in enumerate(datasets):
                ax13.scatter(all_binfs_11[m][j], all_tcs_11[m][j], marker = 'v', color = colrs[j], alpha = 0.8, s = 120)

        ax13.axhline(100, color = 'k', linestyle = '--', alpha = 0.5)
        ax13.axhline(10000, color = 'k', linestyle = '--', alpha = 0.5)
        ax13.axhline(250000, color = 'k', linestyle = '--', alpha = 0.5)
        ax13.text(0.005, 100, "0.1s", ha='left', va='bottom', fontsize=8)
        ax13.text(0.005, 10000, "Milnes sweep", ha='left', va='bottom', fontsize=8)
        ax13.text(0.005, 250000, "Milnes exp.", ha='left', va='bottom', fontsize=8)

        ax13.set_yscale('log')
        ax13.set_xlim(left = 0, right = 1)
        #ax13.set_ylim(bottom = 1e2, top = 1e7)
        ax13.set_ylabel('$\\tau$ (ms)', fontsize=12)
        ax13.set_xlabel('$b_{\\infty}$')

        color_handles = [
            Line2D([0], [0], marker='o', color='w', label=data,
                markerfacecolor=col, markersize=8)
            for data, col in zip(['Milnes', 'Optimised protocol', 'Both'],colrs)
        ]

        marker_handles = [
            Line2D([0], [0], marker='o', color='k', label='Open', markersize=8),
            Line2D([0], [0], marker='x', color='k', label='Inactive', markersize=8),
            Line2D([0], [0], marker='^', color='k', label='Open and inactive', markersize=8),
            Line2D([0], [0], marker='v', color='k', label='Model 11 trapping', markersize=8),
        ]

        # Add the legends to the plot
        legend1 = ax13.legend(handles=color_handles, title='Data fit', loc = 'upper right')
        ax13.add_artist(legend1)

        legend2 = ax13.legend(handles=marker_handles, title='Binding', loc = 'lower right')

        ax13.grid(visible=True, alpha = 0.2)
        plt.suptitle(f'Model {m}', fontsize = 16)
        plt.tight_layout()
        plt.savefig(f"{args.o2}/full_plot_{args.e}_{m}.png", dpi=300, bbox_inches='tight')
        """

