#!/bin/bash

### fast drugs
dataset='20250801_MA_FP_RT_fast'

herg='2025_Frankie_staircase_25C'
#herg='kemp'

# fit herg model
sbatch src/batch_fit_herg.sh ${herg} ${dataset}

# loop drugs
#for i in {quinidine,diltiazem,chlorpromazine}
#do
#    sbatch src/data_proc.sh "$i" "$dataset" "$herg"
#done

### slow drugs
dataset='20250801_MA_FP_RT_slow'

# fit herg model
sbatch src/batch_fit_herg.sh ${herg} ${dataset}

# loop drugs
#for i in {bepridil,verapamil,terfenadine}
#do
#    sbatch src/data_proc.sh "$i" "$dataset" "$herg"
#done
