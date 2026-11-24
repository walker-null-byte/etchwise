#!/bin/sh
cd "$(dirname "$0")/../../spice"
python3 run_sweep.py --set main --jobs 7 > ../out/sim/sweep_lim24.log 2>&1
python3 run_sweep.py --set phases --jobs 7 > ../out/sim/sweep_phases.log 2>&1
JOBS=7 sh run_func.sh
python3 run_sweep.py --set maxr --jobs 7 > ../out/sim/sweep_maxr.log 2>&1
echo CHAIN_DONE > ../out/sim/chain.done
