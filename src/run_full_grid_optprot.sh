#!/bin/bash

### fast drugs
#dataset='20251111_MA_FP_RT'

herg='2025_Frankie_staircase_25C'
#herg='kemp'

# loop drugs
#for i in {diltiazem,chlorpromazine}
#do
    # fit herg model
    #sbatch src/batch_fit_herg_optprot.sh "$i" "$dataset" "$herg"
#    sbatch src/data_proc_optprot.sh "$i" "$dataset" "$herg"
#done



### slow drugs
dataset='20251110_MA_FP_RT'

# fit herg model
#sbatch src/batch_fit_herg.sh ${herg} ${dataset}

# loop drugs
#for i in {bepridil,verapamil}
#do
    #sbatch src/batch_fit_herg_optprot.sh "$i" "$dataset" "$herg"
#    sbatch src/data_proc_optprot.sh "$i" "$dataset" "$herg"
#done
