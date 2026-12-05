#!/bin/bash
# M-3b data (docs/orders/m3b-ladder-order.md §1.3): the fresh 500-run dev cells of seeds 8 and 11 (f1, f3, f5), the evaluation set of
# the ladder gate G3b''. The seed-9 and seed-10 cells are spent (M-3a design and read) and serve for tuning and training only.
#   bash scripts/m3b_ladder.sh d500s8     f1, f3, f5 x 500 runs x seed 8
#   bash scripts/m3b_ladder.sh d500s11    f1, f3, f5 x 500 runs x seed 11
# A cell F N S is generated (ship_run.py gen), its candidate pool is built in shards (m0b_pool.py, k 4, lanes 2, window 1500) and its
# near pair table in shards with 200 audited omitted pairs (m0b_table.py), exactly as scripts/m3_ladder.sh does for the seed-10 cells.
# PAR (default 12) caps the parallel shard processes so that the tuning and the log collection of the same round can run beside the build.
# Nothing is overwritten: an existing step output stops that cell (the tools refuse), and the cell is reported as failed.
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
export SHIP_ROOT=build/m3b
LOGS=build/m3b-logs
PAR=${PAR:-12}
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
  d500s8)  for F in f1 f3 f5; do cell $F 500 8 96 $PAR 192 $PAR; done ;;
  d500s11) for F in f1 f3 f5; do cell $F 500 11 96 $PAR 192 $PAR; done ;;
  *) sed -n 2,8p "$0"; exit 2 ;;
esac
echo "stage $1 done $(date +%T)" > "$LOGS/ladder.$1.done"
