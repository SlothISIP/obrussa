#!/bin/bash
# M-0b official data (docs/orders/m0b-scale-order.md §9): the cells of the scale ladder, one stage at a time.
#   bash scripts/m0b_ladder.sh <stage>            stage: s1 (25 and 100 runs), s2 (250), s3 (500), s4 (1000)
#   bash scripts/m0b_ladder.sh measure <stage>    the baselines on every cell of the stage, one after the other (idle machine)
#   bash scripts/m0b_ladder.sh singles            every candidate of the seed-9 cells of 25 and 100 runs and of f5-n250-s9 alone, through the kernel
#   bash scripts/m0b_ladder.sh verify             the kernel's AssignCheck on the BK and B* assignments of the cells of 25 and 100 runs and of f5-n250-s9
# A cell F N S is generated (ship_run.py gen), its candidate pool is built in shards (m0b_pool.py), and its near pair table is built
# in shards with 200 audited omitted pairs (m0b_table.py). Cells of one wave run at the same time; waves run one after the other.
# Nothing is overwritten: an existing step output stops that cell (the tools refuse), and the cell is reported as failed.
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
export SHIP_ROOT=build/m0b
LOGS=build/m0b-logs
mkdir -p "$LOGS" "$SHIP_ROOT"
FAMS="f1 f2 f3 f4 f5"

# cell <family> <runs> <seed> <pool shards> <pool parallel> <table shards> <table parallel> [dense]
cell() {
  local F=$1 N=$2 SEED=$3 PS=$4 PP=$5 TS=$6 TP=$7 DENSE=$8
  local S=$F-n$N-s$SEED L=$LOGS/$F-n$N-s$SEED.log
  { echo "== gen $(date +%T)"
    python -u scripts/ship_run.py gen "$S" --family "$F" --runs "$N" --seed "$SEED" &&
    { echo "== pool $(date +%T)"
      python -u scripts/m0b_pool.py "$S" l2 --k 4 --lanes 2 --window 1500 --shards "$PS" --parallel "$PP"; } &&
    { echo "== table $(date +%T)"
      python -u scripts/m0b_table.py "$S" l2 n1 --shards "$TS" --parallel "$TP" --audit 200; } &&
    { if [ "$DENSE" = dense ]; then
        echo "== dense $(date +%T)"
        python -u scripts/m0b_table.py "$S" l2 d1 --shards "$TS" --parallel "$TP" --dense &&
        python -u scripts/m0b_table.py compare "$SHIP_ROOT/$S/table.n1.json" "$SHIP_ROOT/$S/table.d1.json"
      fi; } &&
    echo "== done $(date +%T)" || echo "== FAILED $(date +%T)"; } > "$L" 2>&1
}

stage_s1() {
  for SEED in 9 10 11; do                      # 25 runs: five cells at once, three pool shards each (the dense check on seed 9)
    for F in $FAMS; do
      if [ "$SEED" = 9 ]; then cell $F 25 $SEED 3 3 6 3 dense & else cell $F 25 $SEED 3 3 6 3 & fi
    done
    if [ "$SEED" = 9 ]; then cell f3 25 8 3 3 6 3 & fi      # the prototype's cell again (the reproduction, not an instance)
    wait
  done
  for SEED in 9 10; do                         # 100 runs: two cells at once, eight shards each
    set -- $FAMS
    while [ $# -gt 0 ]; do
      cell $1 100 $SEED 8 8 32 8 &
      if [ $# -gt 1 ]; then cell $2 100 $SEED 8 8 32 8 & fi
      wait
      shift; [ $# -gt 0 ] && shift
    done
  done
}

stage_s2() { for F in $FAMS; do cell $F 250 9 48 16 64 16; done; }
stage_s3() { for F in f1 f3 f5; do cell $F 500 9 96 16 192 16; done; }
stage_s4() { cell f5 1000 9 192 16 384 16; }

cells_of() {
  case $1 in
    s1) for SEED in 9 10 11; do for F in $FAMS; do echo $F-n25-s$SEED; done; done
        for SEED in 9 10; do for F in $FAMS; do echo $F-n100-s$SEED; done; done ;;
    s2) for F in $FAMS; do echo $F-n250-s9; done ;;
    s3) for F in f1 f3 f5; do echo $F-n500-s9; done ;;
    s4) echo f5-n1000-s9 ;;
  esac
}

# the cells the kernel is asked about: every cell of 25 and 100 runs, and one of 250
verify_cells() { cells_of s1; echo f5-n250-s9; }
singles_cells() { for F in $FAMS; do echo $F-n25-s9; done; for F in $FAMS; do echo $F-n100-s9; done; echo f5-n250-s9; }

# at most 8 background jobs at a time
throttle() { while [ "$(jobs -r | wc -l)" -ge 8 ]; do sleep 5; done; }

case $1 in
  s1|s2|s3|s4) stage_$1; echo "stage $1 done $(date +%T)" > "$LOGS/ladder.$1.done" ;;
  measure)
    for S in $(cells_of $2); do
      tasklist | grep -qi "obrussa-kernel.exe" && { echo "a kernel process is running: not measuring $S"; exit 1; }
      python -u scripts/m0b_run.py methods "$S" l2 n1 m1 > "$LOGS/run-$S.log" 2>&1
      tail -n 1 "$LOGS/run-$S.log"
    done ;;
  singles)
    for S in $(singles_cells); do
      throttle
      python -u scripts/s1b_singles.py "$S" l2 s1 > "$LOGS/singles-$S.log" 2>&1 &
    done
    wait ;;
  verify)
    for S in $(verify_cells); do
      throttle
      python -u scripts/m0b_run.py verify "$S" l2 n1 m1 > "$LOGS/verify-$S.log" 2>&1 &
    done
    wait ;;
  *) sed -n 2,10p "$0"; exit 2 ;;
esac
