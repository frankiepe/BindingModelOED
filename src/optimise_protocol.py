# import modules
import os
import sys
top_level_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, top_level_dir)
from methods import steps, sd
import methods.funcs as funcs
import methods.parameters as parameters
import pints
import numpy as np
import pandas as pd
import argparse
import ast
import myokit
import csv
from scipy import special
import pickle
from scipy.spatial.distance import pdist

parser = argparse.ArgumentParser(description='Plot fits and log-likelihoods')
parser.add_argument('-m', type=str, required=True, help='Model numbers')
parser.add_argument('-t', type=float, default=15e3, help='Max time')
parser.add_argument('-b', type=list, default=[[1e3, 11e3]], help='Protocol window(s) of interest')
parser.add_argument('-e', type=str, required=True, help='hERG model parameters')
parser.add_argument('-o', type=str, required=True, help='output folder for synthetic data')
parser.add_argument('-c', type=str, help='drug compound')
parser.add_argument('-n', type=int, help='repeat no.')
args = parser.parse_args()

def get_opt_prot(model_pars, herg, v_steps, t_steps, p0, CMAES_pop = 9, max_iter = 1000, alt_protocol = None):

    class DrugBind(object):
        '''
        For some input parameter set p (defining voltages and times), this class creates a protocol, 
        generates synthetic open proportion data under that protocol, and then calculates the (normal ratio) 
        likelihood ratio between a set of models. It then takes the median of these and uses this as the objective 
        for optimising the protocol.
        '''
        def __init__(self, p, printing = False):
            self.pars = p
            self.printing = printing

        def __call__(self, p):
            self.pars = p
            # create protocol based on p
            self.v_st, self.t_st = funcs.get_steps(v_steps, t_steps, self.pars[:len(self.pars)//2+1])
            # fix length of last step of alternate pulse
            self.v_st_alt, self.t_st_alt = funcs.get_steps(v_steps, t_steps[:-1], self.pars[len(self.pars)//2+1:])
            prot = funcs.create_protocol(list(self.v_st) + list(self.v_st_alt), list(self.t_st) + list(self.t_st_alt) + [14000])
            # generate model output under the new protocol
            model_out = funcs.model_outputs(model_pars, herg, prot, times = np.arange(0, np.sum(self.t_st) + np.sum(self.t_st_alt) + 14000, steps), concs = concs,
                                            param_dict = param_dict, wins = [[1e3, np.sum(self.t_st[:4])],[np.sum(self.t_st)+1e3, np.sum(self.t_st)+np.sum(self.t_st_alt[:4])]])
            ### loop through models and concentrations to get traces
            all_traces = [np.hstack([model_out[m][c] for c in concs]) for m in model_out]
            ssq = pdist(np.stack(all_traces), metric='sqeuclidean')
            if self.printing:
                pairs = [f'{m}, {n}' for i,m in enumerate(m_list) for j,n in enumerate(m_list) if i < j]
                print(f'median pair: {pairs[np.argsort(ssq)[len(ssq)//2]]}')
                print(f'max pair: {pairs[np.argsort(ssq)[-1]]}')
                print(f'min pair: {pairs[np.argsort(ssq)[0]]}')
                print(f'obj: {np.median(ssq)}')
            out = -np.median(ssq)
            return out

        def n_parameters(self):
            return len(self.pars)

    # define bounds for protocol parameters
    # voltage bounds (mV):
    lower_v = [-120]*v_steps.count(np.nan)
    upper_v = [50]*v_steps.count(np.nan)
    # voltage step length bounds (ms):
    lower_t_p = [20]*(t_steps.count(np.nan)-1)
    upper_t_p = [5000]*(t_steps.count(np.nan)-1)
    # interpulse interval length bounds (ms):
    lower_t_i = [50]
    upper_t_i = [20000]

    boundaries = pints.RectangularBoundaries(lower_v + lower_t_p + lower_t_i + lower_v + lower_t_p,
                                             upper_v + upper_t_p + upper_t_i + upper_v + upper_t_p)
    transformation = pints.RectangularBoundariesTransformation(boundaries)

    # define initial standard deviation around voltages and times during optimisation
    step_v = [10]*v_steps.count(np.nan)
    step_t = [20]*t_steps.count(np.nan)

    design = DrugBind(p0+alt_protocol)

    # Fix random seed for reproducibility
    np.random.seed(args.n)

    # Loop through 2000 boundary samples and select the best
    # to use as initialisation
    score = float('inf')
    for i in range(0,2000):
        if i % 200 == 1:
            print(f'Iteration {i}, current best score: {score}')
        q0 = boundaries.sample()[0]
        try:
            temp = design(q0)
            #print(f'temp score: {temp}')
            if temp < score:
                score = temp
                q0save = q0
        except Exception as e:
            print(f"An error occurred: {e}")

    print(f'Best score after random sampling: {score}')
    # Define optimiser
    optimiser = pints.CMAES
    design = DrugBind(p0+alt_protocol)
    opt = pints.OptimisationController(
          design,
          q0save,
          sigma0=step_v+step_t+step_v+step_t[:-1],
          transformation=transformation,
          method=optimiser)
    opt.optimiser().set_population_size(CMAES_pop)
    opt.set_max_iterations(max_iter)
    opt.set_max_unchanged_iterations(iterations=200, threshold=1e0)
    opt.set_parallel(-1)

    # Run optimisation
    try:
        # Tell numpy not to issue warnings
        with np.errstate(all='ignore'):
            p, s = opt.run()
            design = DrugBind(p0+alt_protocol, printing=True)
            design(p)
            return p, s
    except ValueError:
        import traceback
        traceback.print_exc()
        raise RuntimeError('Not here...')

def main(model_nums, max_time, bounds, herg, output_folder):
    # initialisation protocol parameters
    v_steps = [-90, np.nan, np.nan, np.nan, -90]
    t_steps = [1000, np.nan, np.nan, np.nan, np.nan]
    p0_1 = [0, 0, 0, 3340, 3330, 3330, 14000]
    p0_2 = [0, 0, 0, 3340, 3330, 3330]

    # define simulation time
    times = np.arange(0, max_time, steps)
    wins = []
    for b in bounds:
        wins.append((times >= b[0]) & (times < b[-1]))

    length = 0
    for win in wins:
       length += len(times[win])

    # get fitted drug-binding parameters
    drug_fit_pars = {}
    for j, m in enumerate(model_nums):
        df = pd.read_csv(f'{output_folder}/fits/{model_nums[j]}_fit_{length}_points_{herg}.csv')
        parstring = df.loc[df['score'].idxmax()]['pars']
        cleaned_string = parstring.replace("[", "").replace("]", "").replace("\n", "").strip()
        parlist = [float(i) for i in cleaned_string.split(" ") if i]
        drug_fit_pars[m] = parlist

    # perform optimisation
    p_out, cost = get_opt_prot(drug_fit_pars, herg, v_steps, t_steps, p0_1, CMAES_pop = 9, max_iter = 1000, alt_protocol = p0_2)
    print(f'Final objective cost: {cost}')
    print(f'Final optimised params: {p_out}')

    vsteps_all = [-90, np.nan, np.nan, np.nan, -90, -90, np.nan, np.nan, np.nan, -90]
    tsteps_all = [1000, np.nan, np.nan, np.nan, np.nan, 1000, np.nan, np.nan, np.nan, 14000]
    p_ordered = list(p_out[:3]) + list(p_out[7:10]) + list(p_out[3:7]) + list(p_out[10:])
    vst,tst = funcs.get_steps(vsteps_all, tsteps_all, p_ordered)
    prot_full = funcs.create_protocol(vst, tst)
    myokit.save(filename = f'{output_folder}/opt_prot_output/opt_prot_{args.n}_{herg}.mmt', protocol = prot_full)

    # save length and alternate window
    full_dur = sum(tst)
    win = [1000, sum(tst[:4])]
    alt_win = [sum(tst[:6]), sum(tst[:-1])]
    t_steps = [tst[1], tst[2], tst[3], tst[6], tst[7], tst[8]]

    # write to CSV
    with open(f'{output_folder}/opt_prot_output/prot_details_{args.n}_{herg}.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(win)
        writer.writerow(alt_win)
        writer.writerow([full_dur])
        writer.writerow(t_steps)
        writer.writerow([cost])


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
    #load pickled herg pars dict
    with open(f'{args.o}/herg_pars_{args.e}.pickle', 'rb') as f:
        param_dict = pickle.load(f)

    main(m_list, args.t, args.b, args.e, args.o)
