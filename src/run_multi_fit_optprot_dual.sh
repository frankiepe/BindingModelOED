#!/bin/bash
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=750m
#SBATCH --time=36:00:00
#SBATCH --array=1-15

module use $HOME/.local/easybuild/modules/all
module load gcc-uoneasy/12.3.0
module load SUNDIALS/6.6.0-foss-2023a
module load anaconda-uoneasy/2023.09-0
source ~/.bashrc
conda activate env

# Define windows by compound
declare -A wins_all
wins_all["quinidine"]="[[1000,11570],[32570,43012]]"
wins_all["diltiazem"]="[[1000,11398],[32398,42819]]"
wins_all["chlorpromazine"]="[[1000,11340],[32340,42642]]"
wins_all["verapamil"]="[[1000,11201],[32201,42436]]"
wins_all["bepridil"]="[[1000,10804],[31804,41953]]"
wins_all["terfenadine"]="[[1000,11175],[32175,42366]]"

# Define max protocol time
declare -A ttime_all
ttime_all["quinidine"]=57012
ttime_all["diltiazem"]=56819
ttime_all["chlorpromazine"]=56642
ttime_all["verapamil"]=56436
ttime_all["bepridil"]=55953
ttime_all["terfenadine"]=56366

dir2=$1
compound=$2
repeats=$3
herg_pars=$4
data_set=$5
shift 5
models=("$@")

dir1=outputs/20250801_MA_FP_RT_slow/${compound}
data_set1=20250801_MA_FP_RT_slow
data_set2=${data_set}/${compound}
protocol1=protocols/Milnes_16102024_MA1_FP_RT.mmt
protocol2=protocols/optprot_${compound}.mmt

# Define protocol details
wins_str1="[[1350,11350]]"
ttime1=25350

# Define protocol details
wins_str2="${wins_all[$compound]}"
ttime2=${ttime_all[$compound]}

python -u src/fit_models_dual.py -r ${repeats} -m ${models[SLURM_ARRAY_TASK_ID-1]} -j ${data_set1} -k ${data_set2} -p ${herg_pars} -v ${protocol1} -x ${protocol2} -o ${dir1} -z ${dir2} -c ${compound} -t $ttime1 -a $ttime2 -b "$wins_str1" -d "$wins_str2" -w 10 -y 6 -i -90\
> ${dir2}/fitting_output_dual/model_${models[SLURM_ARRAY_TASK_ID-1]}_output_${herg_pars}.txt
