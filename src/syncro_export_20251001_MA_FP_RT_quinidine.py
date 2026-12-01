### Import modules
import os
import sys
top_level_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, top_level_dir)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from syncropatch_export.syncropatch_export.trace import Trace as tr
from pcpostprocess.pcpostprocess import leak_correct as lc
import pickle
import csv
import argparse
import skfda
from scipy.linalg import solve
from sklearn.linear_model import LinearRegression
from scipy.optimize import minimize

parser = argparse.ArgumentParser(description='Fitting synthetic data')
parser.add_argument('-o', type=str, required=True, help='output folder for synthetic data')
parser.add_argument('-d', type=str, required=True, help='drug compound string')
parser.add_argument('-n', action='store_true', help='load in new syncropatch data and export to pickle')
args = parser.parse_args()

concs_all = {'diltiazem': [3000,10000,30000],
             'chlorpromazine':[150,500,1500],
             'quinidine': [150,500,1500],
             'DMSO': [0]}

cols_all = {'diltiazem': [['02','03','04'],['05','06'],['07','08']],
            'chlorpromazine': [['10','11','12'],['13','14'],['15','16']],
            'quinidine': [['18','19','20'],['21','22'],['23','24']],
            'DMSO': [['01','09','17']]}

def fit_splines(t, x, n_order = 4, lambda_ = 5, knots = 6):

    knots = np.arange(min(t), max(t)+1, (max(t)-min(t))/(knots-1))

    bsplines = skfda.representation.basis.BSplineBasis(knots=knots, order=n_order)
    phi = np.array(bsplines(t)).T[0]

    # calculate penalty matrix
    operator = skfda.misc.operators.LinearDifferentialOperator(2)
    regularization = skfda.misc.regularization.L2Regularization(operator)
    r = regularization.penalty_matrix(bsplines)

    m = solve(phi.T @ phi + lambda_ * r, phi.T)
    c_hat = m @ x
    x_hat = phi @ c_hat

    return x_hat

def fit_lin_reg(t, x):
    model = LinearRegression()

    # Fit the model to the data
    model.fit(t, np.array(x))

    # Predict using the model
    x_pred = model.predict(t)

    return model.coef_[0], x_pred

def fit_log_model(t, I):
    # define the model
    def model(theta):
        A = theta[0]
        B = theta[1]
        tau = theta[2]
        I_hat = A * np.exp(-t/tau) + B
        return np.sum((I_hat-I)**2)

    # choose a t0 (depending on section length)
    if len(t)>=1000:
        t0 = len(t)*0.2
    else:
        t0 = 10000 # will force a linear model for small sections (#TODO)
    popt = minimize(model, x0 = [I[0]-I[-1], I[-1], t0])
    A, b, tau = popt.x
    return A, b, tau

def main(output_folder, drug, concs, cols):
    pulse1 = [2000, 23140]
    pulse2 = [65140, 86024]
    flat_win = [0, 800]
    sweeps_oi = [3, 4, 5, 6, 7, 8, 9]

    ### additional manual QC
    wells_filt = ['F17','N17','A18','I19','O19','E21','O21','C22','G22','K23','G24']

    sections = [570, 5000, 5000, 442, 5000, 5000]
    total_len=np.sum(sections)
    cumul = np.cumsum(sections)

    # get DMSO block for normalisation
    curr_conc_DMSO = {}
    for well in currents.keys():
        if (well[1:] in ['17']) and (well in pass_list) and (well not in wells_filt):
            curr_conc_DMSO[well] = {}
            final_c = []
            (b1i, b2i), ilki_fb = lc.fit_linear_leak(currents_fb[well][0], voltages, ts, 1000, 1800)
            curr_conc_DMSO[well][0] = currents_fb[well][0]-ilki_fb
            for i in sweeps_oi:
                (b1i, b2i), ilki = lc.fit_linear_leak(currents[well][i], voltages, ts, 1000, 1800)
                curr_conc_DMSO[well][i] = currents[well][i]-ilki
    lc_fb_all = []
    j = 0
    for well in list(curr_conc_DMSO.keys()):
        t_last = 0
        j+=1
        fb = curr_conc_DMSO[well][0]
        control1 = curr_conc_DMSO[well][3][pulse1[0]:pulse1[1]]\
                - fb[pulse1[0]:pulse1[1]]
        control2 = curr_conc_DMSO[well][3][pulse2[0]:pulse2[1]]\
                - fb[pulse2[0]:pulse2[1]]
        controls = []
        lc_fbs = []
        timesall = []
        for i in sweeps_oi[1:]:
            times1 = [t + t_last - ts[pulse1[0]] for t in ts[pulse1[0]:pulse1[1]]]
            times2 = [t + times1[-1] - ts[pulse2[0]] for t in ts[pulse2[0]:pulse2[1]]]
            lc_fb_sweep1 = list((curr_conc_DMSO[well][i][pulse1[0]:pulse1[1]] - fb[pulse1[0]:pulse1[1]])/control1)
            lc_fb_sweep2 = list((curr_conc_DMSO[well][i][pulse2[0]:pulse2[1]] - fb[pulse2[0]:pulse2[1]])/control2)
            lc_fbs += lc_fb_sweep1
            lc_fbs += lc_fb_sweep2
            timesall += times1
            timesall += times2
            t_last = times2[-1] + 0.5
        lc_fb_all.append(lc_fbs)
    log_fit = []
    for i in range(len(sweeps_oi[1:])):
        for j, k in enumerate(cumul):
            if j == 0:
                A, b, tau = fit_log_model(np.array(timesall[0:(2*k)]), np.average(lc_fb_all, axis=0)[(i*total_len*2):(2*k+i*total_len*2)])
                log_fit += list(A * np.exp(-np.array(timesall[0:(2*k)])/tau) + b)
            else:
                A, b, tau = fit_log_model(np.array(timesall[0:(2*k-2*cumul[j-1])]), np.average(lc_fb_all, axis=0)[(2*cumul[j-1]+i*total_len*2):(2*k+i*total_len*2)])
                log_fit += list(A * np.exp(-np.array(timesall[0:(2*k-2*cumul[j-1])])/tau) + b)
    sigs_all = []
    for c_j, conc in enumerate(concs):
            ### leak correct
            col = cols[c_j]
            curr_conc = {}
            gradcall = {}
            for well in currents.keys():
                if well[1:] in col and well in pass_list:
                    curr_conc[well] = {}
                    final_c = []
                    (b1i, b2i), ilki_fb = lc.fit_linear_leak(currents_fb[well][0], voltages, ts, 1000, 1800)
                    curr_conc[well][0] = currents_fb[well][0]-ilki_fb
                    for i in sweeps_oi:
                        (b1i, b2i), ilki = lc.fit_linear_leak(currents[well][i], voltages, ts, 1000, 1800)
                        curr_conc[well][i] = currents[well][i]-ilki
            fig,ax=plt.subplots(figsize = (10, 4))
            lc_fb_all = []
            lc_fb_full_all = []
            controls_all = []
            j = 0
            for well in list(curr_conc.keys()):
                if well not in wells_filt:
                    t_last = 0
                    t_last_full = 0
                    j+=1
                    fb = curr_conc[well][0]
                    flat_bit = curr_conc[well][3][flat_win[0]:flat_win[1]] - fb[flat_win[0]:flat_win[1]]
                    control1 = curr_conc[well][3][pulse1[0]:pulse1[1]] - fb[pulse1[0]:pulse1[1]]
                    control2 = curr_conc[well][3][pulse2[0]:pulse2[1]] - fb[pulse2[0]:pulse2[1]]
                    controls = []
                    lc_fbs = []
                    lc_fb_full = []
                    timesall = []
                    timesall_full = []
                    for i in sweeps_oi[1:]:
                        times1 = [t + t_last - ts[pulse1[0]] for t in ts[pulse1[0]:pulse1[1]]]
                        times2 = [t + times1[-1] + 0.5 - ts[pulse2[0]] for t in ts[pulse2[0]:pulse2[1]]]
                        lc_fb_sweep1 = (curr_conc[well][i][pulse1[0]:pulse1[1]] - fb[pulse1[0]:pulse1[1]])/control1
                        lc_fb_sweep2 = (curr_conc[well][i][pulse2[0]:pulse2[1]] - fb[pulse2[0]:pulse2[1]])/control2
                        lc_fb_full += list((curr_conc[well][i] - fb)/(curr_conc[well][3]-fb))
                        lc_fbs += list(lc_fb_sweep1)
                        lc_fbs += list(lc_fb_sweep2)
                        controls += list(control1)
                        controls += list(control2)
                        timesall += times1
                        timesall += times2
                        timesall_full += [t + t_last_full for t in ts]
                        t_last_full = timesall_full[-1] + 0.5
                        t_last = times2[-1] + 0.5
                    lc_fb_all.append(lc_fbs)
                    lc_fb_full_all.append(lc_fb_full)
                    controls_all.append(controls)
                    sigs_all.append(np.sqrt(np.var(flat_bit)))

            ax.plot(timesall, np.average(lc_fb_all, axis=0), linewidth = 0.01)
            ax.set_ylabel('prop. open')
            ax.set_ylim(bottom = -2, top = 3)
            ax.axhline(0, color = 'k', linestyle = '--', linewidth = 0.5, alpha = 0.5)
            ax.set_title(f'{conc}nM {drug} sweeps 1-6 ({np.shape(lc_fb_all)[0]} wells)')
            fig.suptitle('Leak-corrected data w/ full block subtraction', fontsize=20)
            plt.tight_layout()
            plt.savefig(f'{output_folder}/{conc}nM_block.png')
            with open(f"{output_folder}/{conc}nM_block.csv", 'w') as f:
                f.write('"time","current"')
                f.write("\n")
                writer = csv.writer(f)
                writer.writerows(zip(timesall, np.average(lc_fb_all, axis=0)))

            with open(f"{output_folder}/{conc}nM_block_full.csv", 'w') as f:
                f.write('"time","current"')
                f.write("\n")
                writer = csv.writer(f)
                writer.writerows(zip(timesall_full, np.average(lc_fb_full_all, axis=0)))

            # save control data for splinefitting
            dictY = {'t': timesall, 'x':  np.average(controls_all, axis=0)}
            pd.DataFrame(dictY).to_csv(f"{output_folder}/control.csv", index=False)

            # plot and save normalised block
            fig,ax=plt.subplots(figsize = (10, 4))
            ax.plot(timesall, np.average(lc_fb_all, axis=0)/log_fit, linewidth = 0.01)
            ax.set_ylabel('prop. open')
            ax.set_ylim(bottom = -2, top = 3)
            ax.axhline(0, color = 'k', linestyle = '--', linewidth = 0.5, alpha = 0.5)
            ax.set_title(f'Normalised {conc}nM {drug} sweeps 1-6 ({np.shape(lc_fb_all)[0]} wells)')
            fig.suptitle('Leak-corrected data w/ full block subtraction and DMSO normalisation', fontsize=20)
            plt.tight_layout()
            plt.savefig(f'{output_folder}/{conc}nM_block_norm.png')

            with open(f"{output_folder}/{conc}nM_block_norm.csv", 'w') as f:
                f.write('"time","current"')
                f.write("\n")
                writer = csv.writer(f)
                writer.writerows(zip(timesall, np.average(lc_fb_all, axis=0)/log_fit))
    sigma_est = np.average(sigs_all)
    with open(f"{output_folder}/sigma_est.txt",'w') as fout:
        fout.write(str(sigma_est))


if __name__ == "__main__":
    drug = args.d
    new_data=args.n
    output_folder = args.o
    concs = concs_all[drug]
    cols = cols_all[drug]
    colrs = [f'C{i}' for i in range(len(concs))]
    input_folder="data/Frankie_Drug_Specific_Oct_2025/251001/20251001_MA_hERG_RT_Quinidine_optprot_Frankie18T48087"

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    if not os.path.exists(f"{output_folder}/fitting_output"):
        os.makedirs(f"{output_folder}/fitting_output")

    if not os.path.exists(f"{output_folder}/fitting_output_dual"):
        os.makedirs(f"{output_folder}/fitting_output_dual")

    # control and drug sweeps
    filepath = f"{input_folder}/{drug}_optprot_200925_17.28.59/"
    json_file = f"{drug}_optprot_200925_17.28.59"
    staircase_filepath = f"{input_folder}/Staircaserampx1_2kHz_17.28.07/"
    staircase_json_file = "Staircaserampx1_2kHz_17.28.07"
    test_trace = tr(filepath, json_file)
    staircase_test_trace = tr(staircase_filepath, staircase_json_file)
    voltages = test_trace.get_voltage()
    ts = test_trace.get_times()
    staircase_voltages = staircase_test_trace.get_voltage()
    staircase_ts = staircase_test_trace.get_times()

    # full block
    filepath_fb = f"{input_folder}/{drug}_optprot_200925_17.48.11/"
    json_file_fb = f"{drug}_optprot_200925_17.48.11"
    test_trace_fb = tr(filepath_fb, json_file_fb)

    if new_data:
        currents = test_trace.get_all_traces(leakcorrect=False)
        staircase_currents = staircase_test_trace.get_all_traces(leakcorrect=False)
        with open(f'{input_folder}/{json_file}.pickle', 'wb') as handle:
            pickle.dump(currents, handle, protocol=pickle.HIGHEST_PROTOCOL)
        with open(f'{input_folder}/{staircase_json_file}.pickle', 'wb') as handle:
            pickle.dump(staircase_currents, handle, protocol=pickle.HIGHEST_PROTOCOL)
        currents_fb = test_trace_fb.get_all_traces(leakcorrect=False)
        with open(f'{input_folder}/{json_file_fb}.pickle', 'wb') as handle:
            pickle.dump(currents_fb, handle, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        try:
            with open(f'{input_folder}/{json_file}.pickle', 'rb') as handle:
                currents = pickle.load(handle)
            with open(f'{input_folder}/{staircase_json_file}.pickle', 'rb') as handle:
                staircase_currents = pickle.load(handle)
            with open(f'{input_folder}/{json_file_fb}.pickle', 'rb') as handle:
                currents_fb = pickle.load(handle)
        except:
            print("Pickle file not found, try using argument '-n' to load new data")

    # QC
    with open(f'{input_folder}/selected-20251001_MA_hERG_RT_Quinidine_optprot_Frankie18T48087.txt', 'r') as file:
        pass_list = [line.strip() for line in file]

    main(output_folder, drug, concs, cols)
