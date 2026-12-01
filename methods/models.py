import os
import numpy as np
import pints
import myokit
import myokit.lib.markov as markov

###############################################################################
## Defining Model
###############################################################################

from . import DIR_METHOD
from . import concentrations
from . import t_hold, v_hold
from .parameters import _model_current, _model_dose, _model_conductance
from .parameters import _model_binding
from . import prepare

#_time_units = 'ms'
#_voltage_units = 'mV'
#_current_units = 'A/F'
#_concentration_units = 'mM'
#_capacitance_units = 'pF'
#_compound_concentration_units = 'nM'

# Model files
_model_dir = os.path.join(DIR_METHOD, 'models')
_model_files = {
    'm0a': 'lei-2019-m0a.mmt',
    'm0b': 'lei-2019-m0b.mmt',
    'm1': 'lei-2019-m1.mmt',
    'm2': 'lei-2019-m2.mmt',
    'm2i': 'lei-2019-m2i.mmt',
    'm3': 'lei-2019-m3.mmt',
    'm4': 'lei-2019-m4.mmt',
    'm5': 'lei-2019-m5.mmt',
    'm5i': 'lei-2019-m5i.mmt',
    'm6': 'lei-2019-m6.mmt',
    'm6f': 'lei-2019-m6f.mmt',
    'm7': 'lei-2019-m7.mmt',
    'm8': 'lei-2019-m8.mmt',
    'm9': 'lei-2019-m9.mmt',
    'm10': 'lei-2019-m10.mmt',
    'm10f': 'lei-2019-m10f.mmt',
    'm11': 'lei-2019-m11.mmt',
    'm12': 'lei-2019-m12.mmt',  # Li et al. 2017 binding model
    'm13': 'lei-2019-m13.mmt',
    'kemp-m1': 'kemp-2021-m1.mmt',
    'kemp-m2': 'kemp-2021-m2.mmt',
    'kemp-m2i': 'kemp-2021-m2i.mmt',
    'kemp-m3': 'kemp-2021-m3.mmt',
    'kemp-m4': 'kemp-2021-m4.mmt',
    'kemp-m5': 'kemp-2021-m5.mmt',
    'kemp-m5i': 'kemp-2021-m5i.mmt',
    'kemp-m6': 'kemp-2021-m6.mmt',
    'kemp-m7': 'kemp-2021-m7.mmt',
    'kemp-m8': 'kemp-2021-m8.mmt',
    'kemp-m9': 'kemp-2021-m9.mmt',
    'kemp-m10': 'kemp-2021-m10.mmt',
    'kemp-m11': 'kemp-2021-m11.mmt',
    'kemp-m12': 'kemp-2021-m12.mmt',  # Li et al. 2017 binding model
    'kemp-m13': 'kemp-2021-m13.mmt'
}


def mmt(model):
    """
    Takes a short name (e.g. "m1") and returns the path to its .mmt file.
    """
    return os.path.join(_model_dir, _model_files[model])


#
# Create ForwardModel
#
class Model(pints.ForwardModel):

    def __init__(self, model_name, protocol_def, useFilterCap=False,
                 parameters=['conductance', 'binding'], analytical=False, v_hold=v_hold):
        # model_name: model name that matches those in _model_files.
        # protocol_def: func take model as arg and return tuple
        #               (modified model, step)
        #               or
        #               str to a file name contains protocol time series.
        # useFilterCap: apply capacitive filtering if True.
        # parameters: a list that sets parameters of the model, choices:
        #             ['conductance', 'kinetics', 'binding'].
        # analytical: if True, use analytical solver, only works for step
        #             functions.

        # Load model
        model = myokit.load_model(mmt(model_name))
        self._model_name = model_name
        self._current = _model_current[model_name]

        # Parameters
        model_parameters = []
        self._conductance = _model_conductance[model_name]
        self._binding = _model_binding[model_name]
        if 'conductance' in parameters:
            model_parameters += self._conductance
        if 'binding' in parameters:
            model_parameters += self._binding
        self.set_parameters(model_parameters)

        # Dose
        #self._dose_idx = model.get(_model_dose[model_name]).indice()
        self._model_dose = _model_dose[model_name]

        # 0. Clamp concentrations
        for var, value in concentrations.items():
            var = model.labelx(var)
            #model.convert_units(var, _concentration_units)
            var.clamp(value)

        self.useFilterCap = useFilterCap
        self.analytical = analytical
        if not self.analytical:
            # 1. Create holding protocol
            protocol = myokit.pacing.constant(v_hold)
            self.simulation1 = myokit.Simulation(model, protocol)

            # 2. Create specified protocol
            if type(protocol_def) is str:
                # NOTE: Do not use the mmt version here!
                # mmt version contains the holding step too.
                d = myokit.DataLog.load_csv(protocol_def).npview()
                self.simulation2 = myokit.Simulation(model)
                self.simulation2.set_fixed_form_protocol(
                    d['time'] * 1e3,  # s -> ms
                    d['voltage']  # mV
                )
                if self.useFilterCap:
                    raise ValueError('Cannot use capacitance filtering with'
                                     + ' the given format of protocol_def')
            elif type(protocol_def) is dict:
                self.simulation2 = myokit.Simulation(model)
                self.simulation2.set_fixed_form_protocol(
                    protocol_def['time'],  # ms
                    protocol_def['voltage']  # mV
                )
            else:
                if self.useFilterCap:
                    model, steps, fcap = protocol_def(model, self.useFilterCap)
                    self.fcap = fcap
                else:
                    model, steps = protocol_def(model)
                protocol = myokit.Protocol()
                for f, t in steps:
                    protocol.add_step(f, t)

                self.simulation2 = myokit.Simulation(model, protocol)

            self.simulation2.set_tolerance(1e-8, 1e-10)
            self.simulation2.set_max_step_size(1e-2)
        else:
            if type(protocol_def) is str:
                self.p = myokit.load_protocol(protocol_def)
            else:
                self.p = protocol_def
            if not isinstance(self.p, myokit.Protocol):
                raise ValueError(
                    'Analytical simulation can only be used with'
                    + ' myokit.Protocol')
            model.get('membrane.V').set_label('membrane_potential')
            if self._model_name[0] == 'm':
                self.m = markov.LinearModel.from_component(
                    #model.get('ikr'),
                    model.get(self._current.split('.')[0]),
                    parameters=self.PARAM + [self._model_dose] + ['physical_constants.T', 'ikr.p1', 'ikr.p2', 'ikr.p3', 'ikr.p4',
                                                                'ikr.p5', 'ikr.p6', 'ikr.p7', 'ikr.p8', 'ikr.p9'],
                    current=self._current,
                )
            elif self._model_name[0] == 'k':
                self.m = markov.LinearModel.from_component(
                    #model.get('ikr'),
                    model.get(self._current.split('.')[0]),
                    parameters=self.PARAM + [self._model_dose] + ['physical_constants.T', 'ikr.p1', 'ikr.p2', 'ikr.p3', 'ikr.p4',
                                                                'ikr.p5', 'ikr.p6', 'ikr.p7', 'ikr.p8', 'ikr.p9', 'ikr.p10', 'ikr.p11', 'ikr.p12', 'ikr.p13'],
                    current=self._current,
                )
            else:
                self.m = markov.LinearModel.from_component(
                    #model.get('ikr'),
                    model.get(self._current.split('.')[0]),
                    parameters=self.PARAM + [self._model_dose] + ['physical_constants.T'],
                    current=self._current,
                )

            # 1. Create holding protocol
            self.p0 = myokit.pacing.constant(v_hold)
            self.simulation1 = markov.AnalyticalSimulation(self.m, self.p0)

            # 2. Create specified protocol
            self.simulation2 = markov.AnalyticalSimulation(self.m, self.p)

        self.init_state = self.simulation1.state()
        self.set_fix_parameters({})

    def n_parameters(self):
        # n_parameters() method for PINTS
        return len(self.PARAM)

    def simulate(self, parameters, times, extra_log=[], reset=True):
        # simulate() method for PINTS
        if self.analytical:
            # Parameters can only set once; need to recreate simulation obj
            self.simulation1 = markov.AnalyticalSimulation(self.m, self.p0)
            self.simulation2 = markov.AnalyticalSimulation(self.m, self.p)

        # Update fix parameters
        self._set_fix_parameters(self._fix_parameters)

        # Update model parameters
        for i, name in enumerate(self.PARAM):
            self.simulation1.set_constant(name, parameters[i])
            self.simulation2.set_constant(name, parameters[i])

        # Reset to ensure each simulate has same init condition
        if not self.analytical:
            self.simulation1.set_time(0)
            self.simulation2.set_time(0)
        if reset:
            self.simulation1.reset()
            self.simulation2.reset()
            self.simulation1.set_state(self.init_state)
            self.simulation2.set_state(self.init_state)
            self._update_dose()  # set after state in case D is state
            self._update_temperature()
            self.pre_state = None
        else:
            self.simulation1.reset()
            self.simulation2.reset()
            self._update_dose()  # set before state in case pre_state has D
            self._update_temperature()
            self.simulation1.set_state(self.pre_state)
            self.simulation2.set_state(self.pre_state)

        # Run!
        try:
            # only prepace in the first sweep
            if reset:
                self.simulation1.pre(t_hold)
                self.simulation2.set_state(self.simulation1.state())
            if not self.analytical:
                d = self.simulation2.run(np.max(times) + 0.02,
                    log_times = times,
                    log = [
                           self._current,
                          ] + extra_log,
                    ).npview()
                #self.simulation1.set_state(self.simulation2.state())
            else:
                d = self.simulation2.run(np.max(times) + 0.02,
                    log_times = times,
                    ).npview()
            self.pre_state = self.simulation2.state()
        except (myokit.SimulationError, ValueError):
            self.pre_state = np.copy(self.init_state)
            return np.ones(times.shape) * float('inf')

        # Apply capacitance filter and return
        if self.useFilterCap:
            d[self._current] = d[self._current] * self.fcap(times)

        if len(extra_log) > 0:
            return d
        return d[self._current]

    def voltage(self, times):
        # Return voltage protocol

        # Update fix parameters
        self._set_fix_parameters(self._fix_parameters)

        # Run
        #self.simulation1.reset()
        #self.simulation2.reset()
        #self.simulation1.set_state(self.init_state)
        #self.simulation2.set_state(self.init_state)
        self.simulation1.set_time(0)
        self.simulation2.set_time(0)
        s1 = self.simulation1.state()
        s2 = self.simulation2.state()
        try:
            self.simulation1.pre(t_hold)
            self.simulation2.set_state(self.simulation1.state())
            d = self.simulation2.run(np.max(times) + 0.02, 
                log_times = times, 
                log = ['membrane.V'],
                ).npview()
        except myokit.SimulationError:
            self.simulation1.set_state(s1)
            self.simulation2.set_state(s2)
            return float('inf')
        # Return
        self.simulation1.set_time(0)
        self.simulation2.set_time(0)
        self.simulation1.set_state(s1)
        self.simulation2.set_state(s2)
        return d['membrane.V']

    def cap_filter(self, times):
        if self.useFilterCap:
            return self.fcap(times)
        else:
            return None

    def set_parameters(self, p):
        # return the name of the parameters
        self.PARAM = p

    def fix_hill(self):
        # If True, exclude the Hill coefficient from the fitting parameters.
        hills = ['.hill']  #, '.n']
        x = []
        for i, p in enumerate(self.PARAM):
            for h in hills:
                if h in p:
                    x.append(i)
        if len(x) == 1:
            #print(f'Old parameters: {self.PARAM}')
            self.PARAM.pop(x[0])
            #print(f'New parameters: {self.PARAM}')
        else:
            raise ValueError(f'Ambigous parameter name to find the Hill'\
                    ' coefficient {self.PARAM}')

    def fix_kt(self):
        # If True, exclude the parameter kt from the fitting parameters.
        kts = ['.kt']
        x = []
        for i, p in enumerate(self.PARAM):
            for k in kts:
                if k in p:
                    x.append(i)
        if len(x) == 1:
            #print(f'Old parameters: {self.PARAM}')
            self.PARAM.pop(x[0])
            #print(f'New parameters: {self.PARAM}')
        else:
            raise ValueError(f'Ambigous parameter name to find the parameter'\
                    ' kt {self.PARAM}')

    def parameters(self):
        # return the name of the parameters
        return self.PARAM

    def set_temperature(self, value):
        # Set simulation temperature (K)
        self._temp = float(value)
        self._update_temperature()
        #try:
        #    self._set_fix_parameters({'physical_constants.T': value})
        #except KeyError:
        #    self._set_fix_parameters({'nernst.T': value})

    def _update_temperature(self):
        self._set_fix_parameters({'physical_constants.T': self._temp})

    def set_dose(self, value):
        # Set dose concentration (nM)
        self._dose = float(value)
        self._update_dose()

    def _update_dose(self):
        # Update dose concentration (nM) internally
        try:
            assert(self._dose >= 0)
        except NameError:
            raise ValueError('Please set dose value with method `set_dose()`')
        '''
        s1 = self.simulation1.state()
        s1[self._dose_idx] = self._dose
        self.simulation1.set_state(s1)

        s2 = self.simulation2.state()
        s2[self._dose_idx] = self._dose
        self.simulation2.set_state(s2)
        '''
        self._set_fix_parameters({self._model_dose: self._dose})

    def set_fix_parameters(self, parameters):
        # Set/update parameters to a fixed value
        self._fix_parameters = parameters

    def _set_fix_parameters(self, parameters):
        # Call to set parameters to a fixed value
        for p in parameters.keys():
            self.simulation1.set_constant(p, parameters[p])
            self.simulation2.set_constant(p, parameters[p])

    def name(self):
        # name
        return self._model_name

    def change_protocol(self, protocol_def):
        # Update protocol
        if self.analytical:
            if type(protocol_def) is str:
                self.p = myokit.load_protocol(protocol_def)
            else:
                self.p = protocol_def
            if not isinstance(self.p, myokit.Protocol):
                raise ValueError(
                    'Analytical simulation can only be used with'
                    + ' myokit.Protocol')
            self.simulation2 = markov.AnalyticalSimulation(self.m, self.p)
        else:
            print("Needs to be analytical sim to change protocol")
