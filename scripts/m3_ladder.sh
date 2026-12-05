#!/bin/bash
# M-3a data (docs/m3-lns-prep.md §5): the fresh dev cells for the 250- and 500-run scales, seed 10 (the seed-9 cells of M-0b were
# read for the design of M-3a and are spent). One stage at a time, one cell at a time, the shard settings of the M-1b test cells.
#   bash scripts/m3_ladder.sh d250    f1..f5-n250-s10
#   bash scripts/m3_ladder.sh d500    f1, f3, f5-n500-s10 (the families of the M-0b 500-run cells)
# A cell F N S is generated (ship_run.py gen), its candidate pool is built in shards (m0b_pool.py, k 4, lanes 2, window 1500) and its
# near pair table in shards with 200 audited omitted pairs (m0b_table.py), exactly as scripts/m0b_ladder.sh does for the dev cells.
# Nothing is overwritten: an existing step output stops that cell (the tools refuse), and the cell is reported as failed.
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
export SHIP_ROOT=build/m3
LOGS=build/m3-logs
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
  d250) for F in f1 f2 f3 f4 f5; do cell $F 250 10 48 16 64 16; done ;;
  d500) for F in f1 f3 f5; do cell $F 500 10 96 16 192 16; done ;;
  *) sed -n 2,7p "$0"; exit 2 ;;
esac
echo "stage $1 done $(date +%T)" > "$LOGS/ladder.$1.done"
