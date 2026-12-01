#!/bin/bash
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=1g
#SBATCH --time=00:10:00
#SBATCH --array=1-10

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

dir="outputs/${dataset}"
# Create directory if necessary
if [ ! -d ${dir} ]; then
    mkdir ${dir}
fi

dir="outputs/${dataset}/${compound}"
# Create directories if necessary
if [ ! -d ${dir} ]; then
    mkdir ${dir}
fi

if [ ! -d ${dir}/herg_fitting_output ]; then
    mkdir ${dir}/herg_fitting_output
fi

python -u src/fit_herg_optprot2.py -m ${herg} -r ${SLURM_ARRAY_TASK_ID} -o ${dir} -c ${compound} > ${dir}/herg_fitting_output/${SLURM_ARRAY_TASK_ID}_output_${herg}_herg_fit.txt
