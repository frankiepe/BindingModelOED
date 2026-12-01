#!/bin/bash
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=5g
#SBATCH --time=00:10:00

module use $HOME/.local/easybuild/modules/all
module load gcc-uoneasy/12.3.0
module load SUNDIALS/6.6.0-foss-2023a
module load anaconda-uoneasy/2023.09-0
source ~/.bashrc
conda activate env

# Get drug and plate
compound=$1
dataset=$2
herg=$3

# Set output directory
dir="outputs/${dataset}/${compound}"

# Load in real data and save
python src/syncro_export_${dataset}.py -o ${dir} -d ${compound}

# Fit splines to control sweeps
#echo "Fitting splines..."
#python src/fit_spline.py -i ${dir} -o ${dir} -l 5e10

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

# Fit models to synthetic data
#JOB_ID=$(sbatch src/run_multi_fit.sh ${dir} ${compound} ${fit_reps} ${herg} ${dataset} "${models_bash[@]}" | awk '{print $5}')

# Wait for the job to complete
#while is_job_running; do
#    echo "Waiting for fitting job $JOB_ID to complete..."
#    sleep 60
#done

ttime=25350
wins_str="[[1350,11350]]"
#python src/post_fit_plot.py -m ${models} -p "protocols/Milnes_16102024_MA1_FP_RT.mmt" -t $ttime -b "$wins_str" -o "${dir}" -e ${herg} -d ${compound} -c

#dual fit post plot
#python src/post_fit_plot.py -m ${models} -p "protocols/Milnes_16102024_MA1_FP_RT.mmt" -t $ttime -b "$wins_str" -o "${dir}" -e ${herg} -d ${compound} -c -a "20251001_MA_FP_RT"

# Fit models to synthetic data
#sbatch src/run_multi_opt.sh ${dir} ${compound} ${herg} ${models}

#python src/viz_model_split.py -m ${models} -o "${dir}" -e ${herg} -c ${compound}
