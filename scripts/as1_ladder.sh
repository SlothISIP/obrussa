#!/bin/bash
# M-1b official data (docs/orders/m1b-data-order.md §9): the cells of the frozen assignment data, one stage at a time.
#   bash scripts/as1_ladder.sh <stage>          stage: fit25 val25 fit100 val100 test25 test100 test250 test500
#   bash scripts/as1_ladder.sh label <stage>    the baselines and the best known assignment on every cell of a fit or val stage,
#                                               one after the other (idle machine; the budgets are wall seconds)
#   bash scripts/as1_ladder.sh proto            the prototype of the order: f1-n25-s0 in build/as1-proto, two pool and four table shards
# A cell F N S is generated (ship_run.py gen; a test cell with --open-heldout), its candidate pool is built in shards
# (m0b_pool.py, k 4, lanes 2, window 1500) and its near pair table in shards with 200 audited omitted pairs (m0b_table.py).
# The cells of a stage are `python rl/as1.py cells <split> <runs>`; at most C of them run at the same time.
# Nothing is overwritten: an existing step output stops that cell (the tools refuse), and the cell is reported as failed.
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
export SHIP_ROOT=build/as1
LOGS=build/as1-logs
mkdir -p "$LOGS" "$SHIP_ROOT"
LOGPFX=

# cell <name> <family> <runs> <seed> <flag> <pool shards> <pool parallel> <table shards> <table parallel>
cell() {
  local S=$1 F=$2 N=$3 SEED=$4 FLAG=$5 PS=$6 PP=$7 TS=$8 TP=$9 L=$LOGS/$LOGPFX$1.log
  { echo "== gen $(date +%T)"
    python -u scripts/ship_run.py gen "$S" --family "$F" --runs "$N" --seed "$SEED" $FLAG &&
    { echo "== pool $(date +%T)"
      python -u scripts/m0b_pool.py "$S" l2 --k 4 --lanes 2 --window 1500 --shards "$PS" --parallel "$PP"; } &&
    { echo "== table $(date +%T)"
      python -u scripts/m0b_table.py "$S" l2 n1 --shards "$TS" --parallel "$TP" --audit 200; } &&
    echo "== done $(date +%T)" || echo "== FAILED $(date +%T)"; } > "$L" 2>&1
}

# stage <split> <runs> <concurrent cells> <pool shards> <pool parallel> <table shards> <table parallel>
stage() {
  local SPLIT=$1 N=$2 C=$3 FLAG=""
  [ "$SPLIT" = test ] && FLAG="--open-heldout"
  python rl/as1.py cells "$SPLIT" "$N" | tr -d '\r' | while read -r S F R SEED SP; do
    while [ "$(jobs -r | wc -l)" -ge "$C" ]; do sleep 5; done
    cell "$S" "$F" "$R" "$SEED" "$FLAG" "$4" "$5" "$6" "$7" &
  done
  wait
}

case $1 in
  fit25)   stage fit 25 6 3 3 6 3 ;;
  val25)   stage val 25 6 3 3 6 3 ;;
  test25)  stage test 25 6 3 3 6 3 ;;
  fit100)  stage fit 100 2 8 8 32 8 ;;
  val100)  stage val 100 2 8 8 32 8 ;;
  test100) stage test 100 2 8 8 32 8 ;;
  test250) stage test 250 1 48 16 64 16 ;;
  test500) stage test 500 1 96 16 192 16 ;;
  proto)
    export SHIP_ROOT=build/as1-proto
    LOGPFX=proto-
    mkdir -p "$SHIP_ROOT"
    cell f1-n25-s0 f1 25 0 "" 2 2 4 4 ;;
  label)
    case $2 in
      fit25) SPLIT=fit; N=25 ;; val25) SPLIT=val; N=25 ;; fit100) SPLIT=fit; N=100 ;; val100) SPLIT=val; N=100 ;;
      *) echo "label: fit25 val25 fit100 val100"; exit 2 ;;
    esac
    for S in $(python rl/as1.py cells "$SPLIT" "$N" | tr -d '\r' | cut -d' ' -f1); do
      tasklist | grep -qi "obrussa-kernel.exe" && { echo "a kernel process is running: not measuring $S"; exit 1; }
      python -u scripts/m0b_run.py methods "$S" l2 n1 a1 > "$LOGS/label-$S.log" 2>&1
    done ;;
  *) sed -n 2,10p "$0"; exit 2 ;;
esac
[ "$1" = label ] && echo "label $2 done $(date +%T)" > "$LOGS/label.$2.done" || echo "stage $1 done $(date +%T)" > "$LOGS/ladder.$1.done"
