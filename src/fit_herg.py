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
import pints
import myokit
import myokit.lib.markov as markov

parser = argparse.ArgumentParser(description='Fitting synthetic data')
parser.add_argument('-o', type=str, required=True, help='output folder for synthetic data')
parser.add_argument('-r', type=int, required=True, help='fitting repeat number')
parser.add_argument('-m', type=str, required=True, help='herg model')
args = parser.parse_args()

def run_sim(sim1, sim2, current, times, analytical = False):
    for s in [sim1, sim2]:
        if not analytical:
            s.set_time(0)
        s.reset()
    sim1.pre(10e3)
    sim2.set_state(sim1.state())
    if not analytical:
        d = sim2.run(np.max(times) + 0.02,
                            log_times = times,
                            log = [
                                current,
                                ],
                            ).npview()
    else:
        d = sim2.run(np.max(times) + 0.02,
                            log_times = times,
                            ).npview()
    return d

# PINTS model
class ControlModel(pints.ForwardModel):
    """A PINTS model simulating concatenated Milnes protocol."""
    def __init__(self, protocol, pars=[], herg='2025_Frankie_staircase_25C'):
        if herg_model != 'kemp':
            self._model = myokit.load_model('methods/models/lei-2019-m1.mmt')
        else:
            self._model = myokit.load_model('methods/models/kemp-2021-m1.mmt')
        self._model.get('membrane.V').set_label('membrane_potential')
        self._m = markov.LinearModel.from_component(
            self._model.get('ikr'),
            current='ikr.IKr',
        )
        self._pars = pars
        self._protocol = protocol

    def n_parameters(self):
        return len(pars)

    def simulate(self, parameters, times):
        sim1 = markov.AnalyticalSimulation(self._m, protocol_pp)
        sim2 = markov.AnalyticalSimulation(self._m, self._protocol)
        for par, val in zip(self._pars, parameters):
            sim1.set_constant(par, val)
            sim2.set_constant(par, val)
        d = run_sim(sim1, sim2, 'ikr.IKr', times, analytical = True)
        return d['ikr.IKr']

def main(output, q0, pars, well):
    # load staircase trace and postprocess
    (b1i, b2i), ilki_fb = lc.fit_linear_leak(staircase_currents_fb[well][0], staircase_voltages, staircase_ts, staircase_lk_ramp[0], staircase_lk_ramp[1])
    st_fb = staircase_currents_fb[well][0]-ilki_fb
    # calculate leak based on first staircase sweep
    (b1i, b2i), ilki = lc.fit_linear_leak(staircase_currents[well][0], staircase_voltages, staircase_ts, staircase_lk_ramp[0], staircase_lk_ramp[1])
    data_staircase = staircase_currents[well][0]-ilki-st_fb

    # load milnes trace and postprocess
    (b1i, b2i), ilki_fb = lc.fit_linear_leak(milnes_currents_fb[well][0], milnes_voltages, milnes_ts, milnes_lk_ramp[0], milnes_lk_ramp[1])
    ms_fb = milnes_currents_fb[well][0]-ilki_fb
    # calculate leak based on last milnes control sweep
    (b1i, b2i), ilki = lc.fit_linear_leak(milnes_currents[well][6], milnes_voltages, milnes_ts, milnes_lk_ramp[0], milnes_lk_ramp[1])
    data_milnes = milnes_currents[well][6]-ilki-ms_fb

    # Create single output problem
    problem_staircase = pints.SingleOutputProblem(ControlModel(protocol=protocol_staircase, pars=pars), staircase_ts, data_staircase)
    ### uncomment for dual-fitting to Milnes and Staircase data
    #problem_milnes = pints.SingleOutputProblem(ControlModel(protocol=protocol_milnes, pars=pars), milnes_ts, data_milnes)
    #f = pints.SumOfErrors([pints.RootMeanSquaredError(problem_staircase), pints.RootMeanSquaredError(problem_milnes)])
    f = pints.RootMeanSquaredError(problem_staircase)

    # fix seed for reproducibility
    np.random.seed(args.r)

    a1, a2 = 1e-7, 1e3
    b1, b2 = 1e-7, 0.4
    g1, g2 = 10, 200

    if herg_model != 'kemp':
        lower = [a1, b1, a1, b1, a1, b1, a1, b1, g1]
        upper = [a2, b2, a2, b2, a2, b2, a2, b2, g2]
    else:
        lower = [a1, b1, a1, b1, a1, b1, a1, b1, a1, b1, a1, b1, g1]
        upper = [a2, b2, a2, b2, a2, b2, a2, b2, a2, b2, a2, b2, g2]

    boundaries = pints.RectangularBoundaries(lower, upper)

    # Choose a slightly random starting point
    s=0
    while s==0:
        x0 = q0 * 2**np.random.normal(0, 1, len(q0))
        if boundaries.check(x0):
            opt = pints.OptimisationController(
                f, x0, transformation = pints.LogTransformation(len(pars)), method=pints.CMAES, boundaries=pints.RectangularBoundaries(lower,upper))
            opt.set_max_iterations(None)
            opt.set_max_unchanged_iterations(iterations=200, threshold=1e-3)

            # Run optimisation
            try:
                with np.errstate(all='ignore'): # Tell numpy not to issue warnings
                    p, s = opt.run()
            except ValueError:
                import traceback
                traceback.print_exc()

    print(p)
    print(s)
    fig,ax = plt.subplots(figsize=(10,4))
    ax.plot(staircase_ts, data_staircase, label = 'data')
    ax.plot(staircase_ts, ControlModel(protocol=protocol_staircase,pars=pars).simulate(p, staircase_ts), label = 'fit')
    plt.legend()
    plt.savefig(f"{output_folder}/herg_fitting_output/staircase_fit_{herg_model}_{args.r}.png")

    fig,ax = plt.subplots(figsize=(10,4))
    ax.plot(milnes_ts, data_milnes, label = 'data')
    ax.plot(milnes_ts, ControlModel(protocol=protocol_milnes,pars=pars).simulate(p, milnes_ts), label = 'fit')
    plt.legend()
    plt.savefig(f"{output_folder}/herg_fitting_output/milnes_fit_{herg_model}_{args.r}.png")

if __name__ == "__main__":
    output_folder = args.o
    herg_model = args.m
    d_batch = output_folder.split("/")[-1]
    d_folders = {'20250801_MA_FP_RT_fast': '20250801_MA_hERG_RT_Frankie_18T49780',
                 '20250801_MA_FP_RT_slow': '20250801_MA_hERG_RT_Frankie18T49809'}

    d_wells = {'20250801_MA_FP_RT_fast': 'L11',
                 '20250801_MA_FP_RT_slow': 'O22'}

    d_times_c = {'staircase': {'20250801_MA_FP_RT_fast': '11.16.29',
                               '20250801_MA_FP_RT_slow': '12.01.36'},
                 'milnes': {'20250801_MA_FP_RT_fast': '11.17.21',
                            '20250801_MA_FP_RT_slow': '12.02.28'}}

    d_times_fb = {'staircase': {'20250801_MA_FP_RT_fast': '11.35.02',
                               '20250801_MA_FP_RT_slow': '12.20.09'},
                 'milnes': {'20250801_MA_FP_RT_fast': '11.32.12',
                            '20250801_MA_FP_RT_slow': '12.17.19'}}

    staircase_protocol = 'Staircaserampx1_2kHz'
    milnes_protocol = 'milnes_protocol'
    path_to_data=f"data/Frankie_FastSlowDrugsMilnes_July_2025/{d_folders[d_batch]}/"
    well=d_wells[d_batch]

    if herg_model != 'kemp':
        q0=[0.0765e-3, 9.05e-2, 2.84e-5, 4.74e-2, 1.03e-1, 2.13e-2, 0.801e-2, 2.96e-2, 31]
        pars = ['ikr.p1', 'ikr.p2', 'ikr.p3', 'ikr.p4', 'ikr.p5', 'ikr.p6', 'ikr.p7', 'ikr.p8', 'ikr.p9']
    else:
        q0=[0.0765e-3, 9.05e-2, 2.84e-5, 4.74e-2, 1.03e-1, 2.13e-2, 0.801e-2, 2.96e-2, 1.03e-1, 2.13e-2, 0.801e-2, 2.96e-2, 31]
        pars = ['ikr.p1', 'ikr.p2', 'ikr.p3', 'ikr.p4', 'ikr.p5', 'ikr.p6', 'ikr.p7', 'ikr.p8', 'ikr.p9', 'ikr.p10', 'ikr.p11', 'ikr.p12', 'ikr.p13']

    staircase_lk_ramp = [600, 1400]
    milnes_lk_ramp = [1700, 2500]
    protocol_pp = myokit.pacing.constant(-80)
    protocol_staircase = myokit.load_protocol('protocols/staircase_protocol.mmt')
    protocol_milnes = myokit.load_protocol('protocols/Milnes_16102024_MA1_FP_RT.mmt')

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    if not os.path.exists(f"{output_folder}/herg_fitting_output"):
        os.makedirs(f"{output_folder}/herg_fitting_output")

    # control sweeps
    staircase_filepath = f"{path_to_data}{staircase_protocol}_{d_times_c['staircase'][d_batch]}/"
    staircase_json_file = f"{staircase_protocol}_{d_times_c['staircase'][d_batch]}"
    staircase_test_trace = tr(staircase_filepath, staircase_json_file)

    milnes_filepath = f"{path_to_data}{milnes_protocol}_{d_times_c['milnes'][d_batch]}/"
    milnes_json_file = f"{milnes_protocol}_{d_times_c['milnes'][d_batch]}"
    milnes_test_trace = tr(milnes_filepath, milnes_json_file)

    # full block sweeps
    staircase_filepath_fb = f"{path_to_data}{staircase_protocol}_{d_times_fb['staircase'][d_batch]}/"
    staircase_json_file_fb = f"{staircase_protocol}_{d_times_fb['staircase'][d_batch]}"
    staircase_test_trace_fb = tr(staircase_filepath_fb, staircase_json_file_fb)

    milnes_filepath_fb = f"{path_to_data}{milnes_protocol}_{d_times_fb['milnes'][d_batch]}/"
    milnes_json_file_fb = f"{milnes_protocol}_{d_times_fb['milnes'][d_batch]}"
    milnes_test_trace_fb = tr(milnes_filepath_fb, milnes_json_file_fb)

    # voltages and times
    staircase_voltages = staircase_test_trace.get_voltage()
    staircase_ts = staircase_test_trace.get_times()

    milnes_voltages = milnes_test_trace.get_voltage()
    milnes_ts = milnes_test_trace.get_times()

    try:
        with open(f'{path_to_data}{staircase_json_file}.pickle', 'rb') as handle:
            staircase_currents = pickle.load(handle)

        with open(f'{path_to_data}{milnes_json_file}.pickle', 'rb') as handle:
            milnes_currents = pickle.load(handle)

        with open(f'{path_to_data}{staircase_json_file_fb}.pickle', 'rb') as handle:
            staircase_currents_fb = pickle.load(handle)

        with open(f'{path_to_data}{milnes_json_file_fb}.pickle', 'rb') as handle:
            milnes_currents_fb = pickle.load(handle)
    except:
        print("Pickle file not found, try using argument '-n' to load new data")

    main(output_folder, q0, pars, well)

