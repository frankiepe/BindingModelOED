import pandas as pd
import numpy as np
from . import sweeps, steps, T_default
from .models import Model
import myokit

### Function for generating synthetic data
def generate_data(herg_model, drug_vals, prot, sd, times, bounds, m_sel, concs, param_dict, notrecord=0):
    '''
    function for generating synthetic data
    '''
    if prot == 'protocols/Milnes_16102024_MA1_FP_RT.mmt':
        swps = sweeps
    else:
        swps = 6

    # define protocol
    protocol = myokit.load_protocol(prot)

    # define simulation time
    wins = []
    for b in bounds:
        wins.append((times >= b[0]) & (times < b[-1]))

    # initialise synth data dict
    synth_X_win = {}
    synth_X = {}

    # set random seed
    np.random.seed(10)

    # loop through concs
    for conc in concs:
        # initialise list for data
        X = []
        Y = []
        X_full = []
        Y_full = []

        # load model (TODO currently hardcoded based on which model)
        if herg_model != 'kemp':
            ### currently using -90mV holding potential
            model = Model(f'm{m_sel}',
                            protocol,
                            parameters=['binding'],
                            analytical=True,
                            v_hold=-90)

            # set hERG model parameters
            model.set_fix_parameters(param_dict)
        elif herg_model == 'kemp':
            ### currently using -90mV holding potential
            model = Model(f'kemp-m{m_sel}',
                            protocol,
                            parameters=['binding'],
                            analytical=True,
                            v_hold=-90)
            # set hERG model parameters
            model.set_fix_parameters(param_dict)
        # fix kt if necessary
        if m_sel in ['12', '13']:
            model.fix_kt()

        # run control
        model.set_dose(0.0)
        model.set_temperature(T_default)
        z = np.ones(model.n_parameters())
        control = model.simulate(z, times)
        if sd != 0:
            control = control + np.random.normal(0,sd,len(control))

        # run drug sweep
        model.set_dose(conc)
        after = model.simulate(drug_vals[:-1], times)

        if sd != 0:
            after = after + np.random.normal(0,sd,len(after))

        for win in wins:
            Y = np.append(Y, control[win])
            X = np.append(X, after[win])

        if notrecord != 0:
            Y_full = np.append(Y_full, control[:-notrecord])
            X_full = np.append(X_full, after[:-notrecord])
        else:
            Y_full = np.append(Y_full, control)
            X_full = np.append(X_full, after)

        # run multiple sweeps
        for i in range(1, swps):
            after = model.simulate(drug_vals[:-1], times, reset = False)
            if sd != 0:
                after = after + np.random.normal(0,sd,len(after))
            for win in wins:
                X = np.append(X, after[win])
                Y = np.append(Y, control[win])
            if notrecord != 0:
                Y_full = np.append(Y_full, control[:-notrecord])
                X_full = np.append(X_full, after[:-notrecord])
            else:
                Y_full = np.append(Y_full, control)
                X_full = np.append(X_full, after)

        synth_X_win[conc] = X
        synth_Y_win = Y
        synth_X[conc] = X_full
        synth_Y = Y_full

    synth_Z = {}
    synth_Z_win = {}
    for conc in concs:
        synth_Z[conc] = synth_X[conc]/synth_Y
        synth_Z_win[conc] = synth_X_win[conc]/synth_Y_win

    ts = np.arange(0, len(synth_Y)*steps, 10)
    ts_win = np.arange(0, len(synth_Y_win)*steps, 10)

    return synth_X, synth_Y, synth_Z, synth_X_win, synth_Y_win, synth_Z_win, ts, ts_win

### Function for extracting protocol steps
def get_steps(v_steps, t_steps, pars):
    '''
    loops through the two arrays v_steps and t_steps,
    looks for the cases where there is a nan, and populates
    this instance (in a copy) with the next parameter in the pars array
    '''
    v_st = np.copy(v_steps)
    t_st = np.copy(t_steps)
    v_nan = (i for i, v in enumerate(v_steps) if np.isnan(v))
    t_nan = (i for i, t in enumerate(t_steps) if np.isnan(t))
    for p_i in pars:
        try:
            v_ind = next(v_nan)
            v_st[v_ind] = p_i
        except:
            try:
                t_ind = next(t_nan)
                t_st[t_ind] = p_i
            except:
                print("mismatch between voltages/steps to optimise and p0")
    return v_st, t_st

### Function for creating protocols
def create_protocol(v_steps, t_steps):
    '''
    creates a myokit protocol with steps 
    to voltages (v_steps) at times (t_steps)
    '''
    if len(v_steps) != len(t_steps):
        print("Invalid protocol")
        return None
    else:
        prot = myokit.Protocol()
        for v,t in zip(v_steps, t_steps):
            prot.add_step(v, t)
    return prot

### Function for getting model outputs
def model_outputs(model_pars, herg_model, prot, times, concs, param_dict, wins = [1e3, 11e3]):
    '''
    function to generate model output during the protocol optimisation step
    '''
    model_out = {}
    swps = 5
    win_1 = (times >= wins[0][0]) & (times < wins[0][1])
    win_2 = (times >= wins[1][0]) & (times < wins[1][1])
    for m in model_pars:
        binding_params = model_pars[m]
        model_out[m] = {}
        for conc in concs:
            if (herg_model != 'kemp'):
                ### currently using -90mV holding potential
                model = Model(f'm{m}',
                                prot,
                                parameters=['binding'],
                                analytical=True,
                                v_hold=-90)
                # set hERG model parameters
                model.set_fix_parameters(param_dict)
            else:
                ### currently using -90mV holding potential
                model = Model(f'kemp-m{m}',
                                prot,
                                parameters=['binding'],
                                analytical=True,
                                v_hold=-90)
                # set hERG model parameters
                model.set_fix_parameters(param_dict)
            # fix kt if necessary
            if m in ['12', '13']:
                model.fix_kt()
            try:
                model_milnes = []
                model.set_dose(conc)
                model.set_temperature(T_default)
                after = model.simulate(binding_params, times)
                model_milnes = np.append(model_milnes, after[win_1])
                model_milnes = np.append(model_milnes, after[win_2])
                for i in range(swps-1):
                    after = model.simulate(binding_params, times, reset=False)
                    model_milnes = np.append(model_milnes, after[win_1])
                    model_milnes = np.append(model_milnes, after[win_2])
                model_out[m][conc] = model_milnes
            except:
                model_out[m][conc] = np.ones(times.shape) * float('inf')
    return model_out

# Function that returns the best-fit model parameters and log-likleihood
def get_fitted_pars(csv_file):
    df = pd.read_csv(csv_file)
    parstring = df.loc[df['score'].idxmax()]['pars']
    cleaned_string = parstring.replace("[", "").replace("]", "").replace("\n", "").strip()
    fitted_pars = [float(i) for i in cleaned_string.split(" ") if i]
    max_llhood = max(df['score'])
    return fitted_pars, max_llhood
