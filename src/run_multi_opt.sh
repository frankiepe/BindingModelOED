#!/bin/bash
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=500m
#SBATCH --time=48:00:00
#SBATCH --array=1-20

module use $HOME/.local/easybuild/modules/all
module load gcc-uoneasy/12.3.0
module load SUNDIALS/6.6.0-foss-2023a
module load anaconda-uoneasy/2023.09-0
source ~/.bashrc
conda activate env

dir=$1
compound=$2
herg_pars=$3
models=$4

m_list=$(echo "$models" | tr -d "[]'" | tr ',' ' ')

m_str=""
for m in $m_list; do
    m_str="${m_str}_$m"
done

if [ ! -d ${dir}/opt_prot_output${m_str} ]; then
    mkdir ${dir}/opt_prot_output${m_str}
fi

python -u src/optimise_protocol_optprot.py -m ${models} -o ${dir} -e ${herg_pars} -c ${compound} -n $SLURM_ARRAY_TASK_ID > ${dir}/opt_prot_output${m_str}/opt_out_${SLURM_ARRAY_TASK_ID}_output_${herg_pars}.txt
