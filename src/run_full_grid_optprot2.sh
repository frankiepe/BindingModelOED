#!/bin/bash

dataset='20260824_MA_FP_RT'

herg='2025_Frankie_staircase_25C'

# loop drugs
for i in {diltiazem,chlorpromazine,bepridil}
do
    # fit herg model
    #sbatch src/batch_fit_herg_optprot2.sh "$i" "$dataset" "$herg"
    sbatch src/data_proc_optprot2.sh "$i" "$dataset" "$herg"
done
