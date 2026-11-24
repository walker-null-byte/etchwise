#!/bin/sh
cd "$(dirname "$0")"
until [ -f chain.done ]; do sleep 20; done
cd ../../spice && python3 run_sweep.py --set strap --jobs 7 > ../out/sim/sweep_strap.log 2>&1
echo done > ../out/sim/chain2.done
