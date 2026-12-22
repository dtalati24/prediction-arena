#!/bin/bash
# Every run of one population: rerun.sh <seed> <pop|pop_watch|fee|smoke>. Results in runs/, logs in logs/.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs; seed=$1 kind=$2
run() { n=$(echo "$*" | tr ' ' '_'); python -W ignore -u -m arena.$* > "logs/$n.log" 2>&1 && echo "done $*" || { echo "FAILED $*"; tail -5 "logs/$n.log"; touch failed; }; }
[ $seed = 0 ] && name=$kind || name=${kind}_seed$seed
case $kind in
  smoke)  # the whole chain on tiny runs, for mistakes only
    name=pop_watch_seed99
    run evolve --seed 99 --watchers --gens 10
    for k in pop snaps; do cp runs/${k}_watch_seed99_g10.npz runs/${k}_watch_seed99.npz; done
    run ppo train $name --iters 2
    run decay run $name --lock --plant 10 --versions frozen --watch-step 0.02 --replay 2 --gens 6 &
    run decay run $name --lock --gens 6 & run hunt $name & wait
    run decay report; run ppo report ;;
  fee) run evolve --seed $seed --fee 0.002 --gens 300 & run evolve --seed $seed --fee 0.01 --gens 300 & wait ;;
  pop) run evolve --seed $seed; run ppo train $name; run decay run $name ;;
  pop_watch)
    run evolve --seed $seed --watchers; run ppo train $name
    for k in 0.02 0.1; do run decay run $name --lock --plant 10 --versions frozen --watch-step $k --replay 10 & done
    run decay run $name & run decay run $name --lock & wait; run hunt $name ;;
esac
[ ! -f failed ]
