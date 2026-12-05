#!/bin/bash
# M-3f data (docs/orders/m3f-scale-order.md §1): one 1000-run design cell, f5-n1000-s20, the only cell the headroom measurement needs.
# Seed 20 is a new dev seed the order declares (not in bench/ship/families.json, which a test pins); nothing sealed is touched.
#   bash scripts/m3f_ladder.sh s20      f5 x 1000 runs x seed 20
# Same steps and settings as scripts/m3e_ladder.sh (ship_run.py gen -> m0b_pool.py k 4, lanes 2, window 1500 -> m0b_table.py with 200 audited
# omitted pairs), with the shard counts of the 1000-run projection of docs/orders/m0b-scale-order.md §1.5 (pool 192, table 384).
# PAR (default 14) caps the parallel shard processes. Nothing is overwritten: an existing step output stops the cell.
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
export SHIP_ROOT=build/m3f
LOGS=build/m3f-logs
PAR=${PAR:-14}
mkdir -p "$LOGS" "$SHIP_ROOT"

# cell <family> <runs> <seed> <pool shards> <pool parallel> <table shards> <table parallel>
cell() {
  local F=$1 N=$2 SEED=$3 PS=$4 PP=$5 TS=$6 TP=$7
  local S=$F-n$N-s$SEED L=$LOGS/$F-n$N-s$SEED.log
  { echo "== gen $(date +%T)"
    python -u scripts/ship_run.py gen "$S" --family "$F" --runs "$N" --seed "$SEED" &&
    { echo "== pool $(date +%T)"
      python -u scripts/m0b_pool.py "$S" l2 --k 4 --lanes 2 --window 1500 --shards "$PS" --parallel "$PP"; } &&
    { echo "== table $(date +%T)"
      python -u scripts/m0b_table.py "$S" l2 n1 --shards "$TS" --parallel "$TP" --audit 200; } &&
    echo "== done $(date +%T)" || echo "== FAILED $(date +%T)"; } > "$L" 2>&1
}

case $1 in
  s20) cell f5 1000 20 192 "$PAR" 384 "$PAR"; echo "cell f5-n1000-s20 done $(date +%T)" > "$LOGS/ladder.s20.done" ;;
  *) sed -n 2,8p "$0"; exit 2 ;;
esac
