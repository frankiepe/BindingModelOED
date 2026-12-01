#!/bin/bash
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=2g
#SBATCH --time=48:00:00
#SBATCH --array=1-15

module use $HOME/.local/easybuild/modules/all
module load gcc-uoneasy/12.3.0
module load SUNDIALS/6.6.0-foss-2023a
module load anaconda-uoneasy/2023.09-0
source ~/.bashrc
conda activate env

# Define windows by compound
declare -A wins_all1
wins_all1["quinidine"]="[[1000,11570],[32570,43012]]"
wins_all1["diltiazem"]="[[1000,11398],[32398,42819]]"
wins_all1["chlorpromazine"]="[[1000,11340],[32340,42642]]"
wins_all1["verapamil"]="[[1000,11201],[32201,42436]]"
wins_all1["bepridil"]="[[1000,10804],[31804,41953]]"
wins_all1["terfenadine"]="[[1000,11175],[32175,42366]]"

# Define max protocol time
declare -A ttime_all1
ttime_all1["quinidine"]=57012
ttime_all1["diltiazem"]=56819
ttime_all1["chlorpromazine"]=56642
ttime_all1["verapamil"]=56436
ttime_all1["bepridil"]=55953
ttime_all1["terfenadine"]=56366

# Define windows by compound
declare -A wins_all2
wins_all2["quinidine"]="[[1000,16000],[17050,32019]]"
wins_all2["diltiazem"]="[[1000,16000],[17050,32050]]"
wins_all2["chlorpromazine"]="[[1000,8006],[29006,39130]]"
wins_all2["verapamil"]="[[1000,11414],[12465,27462]]"
wins_all2["bepridil"]="[[1000,16000],[17050,32050]]"

# Define max protocol time
declare -A ttime_all2
ttime_all2["quinidine"]=46019
ttime_all2["diltiazem"]=46050
ttime_all2["chlorpromazine"]=53130
ttime_all2["verapamil"]=41462
ttime_all2["bepridil"]=46050

dir2=$1
compound=$2
repeats=$3
herg_pars=$4
data_set=$5
shift 5
models=("$@")

dir_milnes=outputs/20250801_MA_FP_RT_fast/${compound}
dir1=outputs/20251111_MA_FP_RT/${compound}

data_set_milnes=20250801_MA_FP_RT_fast
data_set1=20251111_MA_FP_RT/${compound}
data_set2=${data_set}/${compound}

protocol_milnes=protocols/Milnes_16102024_MA1_FP_RT.mmt
protocol1=protocols/optprot_${compound}.mmt
protocol2=protocols/${compound}_optprot_281125.mmt

# Define protocol details
wins_str_milnes="[[1350,11350]]"
ttime_milnes=25350

# Define protocol details
wins_str1="${wins_all1[$compound]}"
ttime1=${ttime_all1[$compound]}

# Define protocol details
wins_str2="${wins_all2[$compound]}"
ttime2=${ttime_all2[$compound]}

python -u src/fit_models_all.py -r ${repeats} -m ${models[SLURM_ARRAY_TASK_ID-1]} -j ${data_set_milnes} ${data_set1} ${data_set2} -p ${herg_pars} -v ${protocol_milnes} ${protocol1} ${protocol2} -o ${dir_milnes} ${dir1} ${dir2} -c ${compound} -t $ttime_milnes $ttime1 $ttime2 -b "$wins_str_milnes" "$wins_str1" "$wins_str2" -w 10 6 6 -e -90\
> ${dir2}/fitting_output_all/model_${models[SLURM_ARRAY_TASK_ID-1]}_output_${herg_pars}.txt
