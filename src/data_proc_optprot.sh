#!/bin/bash
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=2g
#SBATCH --time=00:15:00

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

# Get drug and plate
compound=$1
dataset=$2
herg=$3

wins_str="${wins_all[$compound]}"
ttime=${ttime_all[$compound]}

# Set output directory
dir="outputs/${dataset}/${compound}"

# Load in real data and save
#python src/syncro_export_${dataset}_${compound}.py -o ${dir} -d ${compound}

# Fit splines to control sweeps
#echo "Fitting splines..."
#python src/fit_spline_optprot.py -i ${dir} -o ${dir} -l 5e10 -d ${compound}

### use -l 5e10 for Milnes

# Function to check if job is still running
is_job_running() {
    squeue -j $JOB_ID > /dev/null 2>&1
    return $?
}

# Define models and fitting reps
models="['1','2','2i','3','4','5','5i','6','7','8','9','10','11','12','13']"
fit_reps=10

# Convert models string for bash looping
models_bash=(${models//[\[\]\'\,]/ })

if [ ! -d ${dir}/fitting_output ]; then
    mkdir ${dir}/fitting_output
fi

# Fit models to synthetic data
#JOB_ID1=$(sbatch src/run_multi_fit_optprot.sh ${dir} ${compound} ${fit_reps} ${herg} ${dataset} "${models_bash[@]}" | awk '{print $5}')

if [ ! -d ${dir}/fitting_output_dual ]; then
    mkdir ${dir}/fitting_output_dual
fi

# Dual Milnes and optprot fit
#JOB_ID2=$(sbatch src/run_multi_fit_optprot_dual.sh ${dir} ${compound} ${fit_reps} ${herg} ${dataset} "${models_bash[@]}" | awk '{print $5}')

# Wait for the job to complete
#while is_job_running; do
#    echo "Waiting for fitting job $JOB_ID to complete..."
#    sleep 60
#done

#python src/post_fit_plot_optprot.py -m ${models} -p "protocols/optprot_${compound}.mmt" -t $ttime -b "$wins_str" -o "${dir}" -e ${herg} -d ${compound} -s 6 -c

# Plot dual and optprot fit
#python src/post_fit_plot_optprot.py -m ${models} -p "protocols/optprot_${compound}.mmt" -t $ttime -b "$wins_str" -o "${dir}" -e ${herg} -d ${compound} -s 6 -c -f

#sbatch src/run_multi_opt.sh ${dir} ${compound} ${herg} ${models}

#python src/viz_model_split.py -m ${models} -o "${dir}" -e ${herg} -c ${compound}

#python src/post_fit_plot_full.py -m ${models} -p1 ${prot1} -p2 ${prot2} -t1 $ttime1 -t2 $ttime2 -b1 "$wins_str1" -b2 "$wins_str2" -o1 "${dir1}" -o2 "${dir2}" -e ${herg} -d ${compound} -s1 10 -s2 6

models="['6','7','10','11']"
items=$(echo "$models" | tr -d "[]'" | tr ',' ' ')

# Convert to array
read -r -a arr <<< "$items"

# Loop through all pairs (i < j)
#for ((i=0; i<${#arr[@]}; i++)); do
#    for ((j=i+1; j<${#arr[@]}; j++)); do
#        model_sub="['${arr[i]}','${arr[j]}']"
#        sbatch src/run_multi_opt.sh ${dir} ${compound} ${herg} ${model_sub}
#    done
#done

# Loop through all pairs (i < j)
#for ((i=0; i<${#arr[@]}; i++)); do
#    for ((j=i+1; j<${#arr[@]}; j++)); do
#        model_sub="['${arr[i]}','${arr[j]}']"
#        python src/viz_model_split.py -m ${model_sub} -o "${dir}" -e ${herg} -c ${compound}
#    done
#done

