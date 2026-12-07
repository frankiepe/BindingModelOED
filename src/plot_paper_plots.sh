compound="quinidine"
herg='2025_Frankie_staircase_25C'
dataset1='20250801_MA_FP_RT_fast'
dataset2='20251117_MA_FP_RT'
dataset3='20260824_MA_FP_RT'

#module use $HOME/.local/easybuild/modules/all
#module load gcc-uoneasy/12.3.0
#module load SUNDIALS/6.6.0-foss-2023a
#module load anaconda-uoneasy/2023.09-0
#source ~/.bashrc
#conda activate env

module purge
module load apps/binapps/conda/miniforge3/26.3.2-3
conda activate myenv

dir1="outputs/${dataset1}/${compound}"
dir2="outputs/${dataset2}/${compound}"
dir3="outputs/${dataset3}/${compound}"

#models="['1','2','2i','3','4','5','5i','6','7','8','9','10','11','12','13']"
models="['1','2i','6f','7','8','10f','11']"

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

wins_str_milnes="[[1350,11350]]"
ttime_milnes=25350

wins_str1="${wins_all1[$compound]}"
ttime1=${ttime_all1[$compound]}

wins_str2="${wins_all2[$compound]}"
ttime2=${ttime_all2[$compound]}

prot_milnes="protocols/Milnes_16102024_MA1_FP_RT.mmt"
prot1="protocols/optprot_${compound}.mmt"
prot2="protocols/${compound}_optprot_281125.mmt"

python src/paper_plots.py -m ${models} -p ${prot_milnes} ${prot1} ${prot2} -t $ttime_milnes $ttime1 $ttime2 -b "$wins_str_milnes" "$wins_str1" "$wins_str2" -o "${dir1}"\
    "${dir2}" "${dir3}" -e ${herg} -d ${compound} -s 10 6 6
