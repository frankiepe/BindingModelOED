import os
import numpy as np
from . import DIR_METHOD

#
# Model parameters
#

# voltage: mV
# current: pA
# time: ms
# drug concentration: nM

#
# Model variables
#

_model_current = {
    'm0a': 'ikr.IKr',
    'm0b': 'ikr.IKr',
    'm1': 'ikr.IKr',
    'm2': 'ikr.IKr',
    'm2i': 'ikr.IKr',
    'm3': 'ikr.IKr',
    'm4': 'ikr.IKr',
    'm5': 'ikr.IKr',
    'm5i': 'ikr.IKr',
    'm6': 'ikr.IKr',
    'm6f': 'ikr.IKr',
    'm7': 'ikr.IKr',
    'm8': 'ikr.IKr',
    'm9': 'ikr.IKr',
    'm10': 'ikr.IKr',
    'm10f': 'ikr.IKr',
    'm11': 'ikr.IKr',
    'm12': 'ikr.IKr',  # Li et al. binding model
    'm13': 'ikr.IKr',
    'kemp-m1': 'ikr.IKr',
    'kemp-m2': 'ikr.IKr',
    'kemp-m2i': 'ikr.IKr',
    'kemp-m3': 'ikr.IKr',
    'kemp-m4': 'ikr.IKr',
    'kemp-m5': 'ikr.IKr',
    'kemp-m5i': 'ikr.IKr',
    'kemp-m6': 'ikr.IKr',
    'kemp-m7': 'ikr.IKr',
    'kemp-m8': 'ikr.IKr',
    'kemp-m9': 'ikr.IKr',
    'kemp-m10': 'ikr.IKr',
    'kemp-m11': 'ikr.IKr',
    'kemp-m12': 'ikr.IKr',
    'kemp-m13': 'ikr.IKr',
}

_model_dose = {
    'm0a': 'ikr.D',
    'm0b': 'ikr.D',
    'm1': 'ikr.D',
    'm2': 'ikr.D',
    'm2i': 'ikr.D',
    'm3': 'ikr.D',
    'm4': 'ikr.D',
    'm5': 'ikr.D',
    'm5i': 'ikr.D',
    'm6': 'ikr.D',
    'm6f': 'ikr.D',
    'm7': 'ikr.D',
    'm8': 'ikr.D',
    'm9': 'ikr.D',
    'm10': 'ikr.D',
    'm10f': 'ikr.D',
    'm11': 'ikr.D',
    'm12': 'ikr.D',  # Li et al. binding model
    'm13': 'ikr.D',
    'kemp-m1': 'ikr.D',
    'kemp-m2': 'ikr.D',
    'kemp-m2i': 'ikr.D',
    'kemp-m3': 'ikr.D',
    'kemp-m4': 'ikr.D',
    'kemp-m5': 'ikr.D',
    'kemp-m5i': 'ikr.D',
    'kemp-m6': 'ikr.D',
    'kemp-m7': 'ikr.D',
    'kemp-m8': 'ikr.D',
    'kemp-m9': 'ikr.D',
    'kemp-m10': 'ikr.D',
    'kemp-m11': 'ikr.D',
    'kemp-m12': 'ikr.D',
    'kemp-m13': 'ikr.D',
}

_model_conductance = {
    'm0a': ['ikr.p9'],
    'm0b': ['ikr.p9'],
    'm1': ['ikr.p9'],
    'm2': ['ikr.p9'],
    'm2i': ['ikr.p9'],
    'm3': ['ikr.p9'],
    'm4': ['ikr.p9'],
    'm5': ['ikr.p9'],
    'm5i': ['ikr.p9'],
    'm6': ['ikr.p9'],
    'm6f': ['ikr.p9'],
    'm7': ['ikr.p9'],
    'm8': ['ikr.p9'],
    'm9': ['ikr.p9'],
    'm10': ['ikr.p9'],
    'm10f': ['ikr.p9'],
    'm11': ['ikr.p9'],
    'm12': ['ikr.p9'],  # Li et al. binding model
    'm13': ['ikr.p9'],
    'kemp-m1': ['ikr.p13'],
    'kemp-m2': ['ikr.p13'],
    'kemp-m2i': ['ikr.p13'],
    'kemp-m3': ['ikr.p13'],
    'kemp-m4': ['ikr.p13'],
    'kemp-m5': ['ikr.p13'],
    'kemp-m5i': ['ikr.p13'],
    'kemp-m6': ['ikr.p13'],
    'kemp-m7': ['ikr.p13'],
    'kemp-m8': ['ikr.p13'],
    'kemp-m9': ['ikr.p13'],
    'kemp-m10': ['ikr.p13'],
    'kemp-m11': ['ikr.p13'],
    'kemp-m12': ['ikr.p13'],
    'kemp-m13': ['ikr.p13'],
}



kinetics_lei = ['ikr.p1', 'ikr.p2', 'ikr.p3', 'ikr.p4', 'ikr.p5', 'ikr.p6',
                'ikr.p7', 'ikr.p8']

kinetics_kemp = ['ikr.p1', 'ikr.p2', 'ikr.p3', 'ikr.p4', 'ikr.p5', 'ikr.p6',
                'ikr.p7', 'ikr.p8', 'ikr.p9', 'ikr.p10', 'ikr.p11', 'ikr.p12']

_model_kinetics = {
    'm0a': kinetics_lei,
    'm0b': kinetics_lei,
    'm1': kinetics_lei,
    'm2': kinetics_lei,
    'm2i': kinetics_lei,
    'm3': kinetics_lei,
    'm4': kinetics_lei,
    'm5': kinetics_lei,
    'm5i': kinetics_lei,
    'm6': kinetics_lei,
    'm6f': kinetics_lei,
    'm7': kinetics_lei,
    'm8': kinetics_lei,
    'm9': kinetics_lei,
    'm10': kinetics_lei,
    'm10f': kinetics_lei,
    'm11': kinetics_lei,
    'm12': kinetics_lei,  # Li et al. binding model
    'm13': kinetics_lei,
    'kemp-m1': kinetics_kemp,
    'kemp-m2': kinetics_kemp,
    'kemp-m2i': kinetics_kemp,
    'kemp-m3': kinetics_kemp,
    'kemp-m4': kinetics_kemp,
    'kemp-m5': kinetics_kemp,
    'kemp-m5i': kinetics_kemp,
    'kemp-m6': kinetics_kemp,
    'kemp-m7': kinetics_kemp,
    'kemp-m8': kinetics_kemp,
    'kemp-m9': kinetics_kemp,
    'kemp-m10': kinetics_kemp,
    'kemp-m11': kinetics_kemp,
    'kemp-m12': kinetics_kemp,
    'kemp-m13': kinetics_kemp,
}

_model_binding = {
    'm0a': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'm0b': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'm1': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'm2': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'm2i': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'm3': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'm4': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'm5': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'm5i': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'm6': ['ikr.kon', 'ikr.koff', 'ikr.k2f', 'ikr.hill'],
    'm6f': ['ikr.kon', 'ikr.koff', 'ikr.f1', 'ikr.f2', 'ikr.hill'],
    'm7': ['ikr.kon_o', 'ikr.koff_o', 'ikr.kon_i', 'ikr.koff_i', 'ikr.hill'],
    'm8': ['ikr.kon_o', 'ikr.koff_o', 'ikr.kon_i', 'ikr.hill'],
    'm9': ['ikr.kon_o', 'ikr.koff_o', 'ikr.kon_i', 'ikr.hill'],
    'm10': ['ikr.kon_o', 'ikr.koff_o', 'ikr.kon_i', 'ikr.k2f', 'ikr.hill'],
    'm10f': ['ikr.kon_o', 'ikr.koff_o', 'ikr.kon_i', 'ikr.f1', 'ikr.f2', 'ikr.hill'],
    'm11': ['ikr.kon', 'ikr.koff', 'ikr.ku', 'ikr.kt', 'ikr.hill'],
    'm12': ['ikr.kt', 'ikr.kmax', 'ikr.ku', 'ikr.halfmax', 'ikr.hill',
            'ikr.vhalf'],
    'm13': ['ikr.kt', 'ikr.kforward', 'ikr.ku', 'ikr.hill', 'ikr.vhalf'],
    'kemp-m1': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'kemp-m2': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'kemp-m2i': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'kemp-m3': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'kemp-m4': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'kemp-m5': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'kemp-m5i': ['ikr.kon', 'ikr.koff', 'ikr.hill'],
    'kemp-m6': ['ikr.kon', 'ikr.koff', 'ikr.k2f', 'ikr.hill'],
    'kemp-m7': ['ikr.kon_o', 'ikr.koff_o', 'ikr.kon_i', 'ikr.koff_i', 'ikr.hill'],
    'kemp-m8': ['ikr.kon_o', 'ikr.koff_o', 'ikr.kon_i', 'ikr.hill'],
    'kemp-m9': ['ikr.kon_o', 'ikr.koff_o', 'ikr.kon_i', 'ikr.hill'],
    'kemp-m10': ['ikr.kon_o', 'ikr.koff_o', 'ikr.kon_i', 'ikr.k2f', 'ikr.hill'],
    'kemp-m11': ['ikr.kon', 'ikr.koff', 'ikr.ku', 'ikr.kt', 'ikr.hill'],
    'kemp-m12': ['ikr.kt', 'ikr.kmax', 'ikr.ku', 'ikr.halfmax', 'ikr.hill',
            'ikr.vhalf'],
    'kemp-m13': ['ikr.kt', 'ikr.kforward', 'ikr.ku', 'ikr.hill', 'ikr.vhalf'],
}


