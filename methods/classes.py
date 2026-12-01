import pints
import numpy as np
from scipy import special
from .models import Model
from . import sweeps, T_default, v_hold

### Define normal ratio likelihood
class NormalRatioLogLikelihood(pints.ProblemLogLikelihood):
    '''
    Calculates the normal ratio log-likelihood for a given parameter set x and some 
    data assumed to be the ratio of two normal random variables.
    Requires some approximation of the control (i.e. spline fit) mu_y.
    '''
    def __init__(self, problem, mu_y, sigma_fix = None):
        super(NormalRatioLogLikelihood, self).__init__(problem)

        # Get number of times, number of outputs
        self._nt = len(self._times)
        self._no = problem.n_outputs()

        # Get control spline fit
        self._mu_y = mu_y

        # Save sigma_fix
        self._sigma_fix = sigma_fix

        # Add parameters to problem
        if self._sigma_fix is not None:
            self._n_parameters = problem.n_parameters()
        else:
            self._n_parameters = problem.n_parameters() + self._no

    def __call__(self, x):
        if self._sigma_fix is not None:
            sigma = self._sigma_fix
            beta = self._problem.evaluate(x) # evaluate the model
        else:
            sigma = np.asarray(x[-self._no:])
            beta = self._problem.evaluate(x[:-self._no]) # evaluate the model
            if any(sigma <= 0): #require positive standard deviation (sd)
                return -np.inf
        # assume sd is the same for both control and drug sweeps
        sigma_x = sigma
        sigma_y = sigma
        rho = sigma_x/sigma_y
        delta = sigma_y/self._mu_y  #mu_y spline fit to control
        z = self._values # get the data
        # calculate pdf and return the sum of log(pdf)
        q = (1+beta*rho**2*z)/(delta*np.sqrt(1+rho**2*z**2))

        pdf = rho/(np.pi*(1+(rho**2)*(z**2)))*(np.exp(-(rho**2*beta**2+1)/(2*(delta**2))) + np.sqrt(np.pi/2)*q*special.erf(q/np.sqrt(2))*np.exp(-rho**2*(z-beta)**2/(2*(delta**2)*(1+rho**2*z**2))))

        #catch overflow errors
        pdf[pdf == 0] = np.nextafter(0, 1)
        return np.sum(np.log(pdf))

### Define PINTS Model
class ConcatMilnesModel(pints.ForwardModel):
    """A PINTS model simulating concatenated protocol."""
    def __init__(self, model, protocol, times, win, conc, param_dict, sweeps=sweeps, v_hold=v_hold):
        self._model = Model(model,
                            protocol,
                            parameters=['binding'],
                            analytical=True,
                            v_hold=v_hold)
        # TODO currently hardcoded to get model number
        if model.split("-")[0] != 'kemp':
            model_num = model[1:]
        else:
            model_num = model.split("-")[1][1:]
        if model_num in ['12', '13']:
            self._model.fix_kt()
        self._win = win
        self._conc = conc
        self._model_name = model
        self.n_pulses = sweeps
        self._times = times
        # Simulate dose free (control)
        self._model.set_dose(0)
        self._model.set_temperature(T_default)
        self._model.set_fix_parameters(param_dict)
        # Initialise control
        self._z = np.ones(self._model.n_parameters())
        self._before = self._model.simulate(self._z, self._times)[self._win]

    def n_parameters(self):
        return self._model.n_parameters()

    def simulate(self, parameters, times):
        # Set concentration
        self._model.set_dose(self._conc)
        try:
            # Loop and append proportion open model output for each pulse
            out = []
            after = self._model.simulate(parameters, self._times)
            out = np.append(out, after[self._win] / self._before)
            for i in range(self.n_pulses - 1):
                after = self._model.simulate(parameters, self._times, reset=False)
                out = np.append(out, after[self._win] / self._before)
        except:
            out = np.ones(times.shape) * float('inf')
        assert(len(out) == len(times))
        return out
