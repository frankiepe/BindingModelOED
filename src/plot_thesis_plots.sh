compound="quinidine"
herg='2025_Frankie_staircase_25C'
dataset1='20250801_MA_FP_RT_fast'
dataset2='20251117_MA_FP_RT'

module use $HOME/.local/easybuild/modules/all
module load gcc-uoneasy/12.3.0
module load SUNDIALS/6.6.0-foss-2023a
module load anaconda-uoneasy/2023.09-0
source ~/.bashrc
conda activate env

dir1="outputs/${dataset1}/${compound}"
dir2="outputs/${dataset2}/${compound}"

#models="['1','2','2i','3','4','5','5i','6','7','8','9','10','11','12','13']"
models="['2','4','5','5i','9','12','13']"

ttime1=25350
wins_str1="[[1350,11350]]"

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

wins_str2="${wins_all[$compound]}"
ttime2=${ttime_all[$compound]}

prot1="protocols/Milnes_16102024_MA1_FP_RT.mmt"
prot2="protocols/optprot_quinidine.mmt"

python src/thesis_plots.py -m ${models} -p1 ${prot1} -p2 ${prot2} -t1 $ttime1 -t2 $ttime2 -b1 "$wins_str1" -b2 "$wins_str2" -o1 "${dir1}" -o2 "${dir2}" -e ${herg} -d ${compound} -s1 10 -s2 6
