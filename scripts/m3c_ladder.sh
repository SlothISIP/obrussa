#!/bin/bash
# M-3c data (docs/orders/m3c-learning-order.md §1.3): the fresh 500-run dev cells of seeds 12-15 (f1, f3, f5), the evaluation set of the
# next learning gate. Seeds 12-15 are not in bench/ship/families.json (the registry file is pinned by a test and is left as it is); the
# order declares them as new dev seeds. Nothing sealed is touched: families.guard only refuses the held-out seeds 100-105.
#   bash scripts/m3c_ladder.sh d500s12    f1, f3, f5 x 500 runs x seed 12   (likewise d500s13, d500s14, d500s15)
#   bash scripts/m3c_ladder.sh all        the four stages one after the other
# A cell F N S is generated (ship_run.py gen), its candidate pool is built in shards (m0b_pool.py, k 4, lanes 2, window 1500) and its
# near pair table in shards with 200 audited omitted pairs (m0b_table.py), exactly as scripts/m3b_ladder.sh does.
# PAR (default 12) caps the parallel shard processes so that design work of the same round can run beside the build.
# Nothing is overwritten: an existing step output stops that cell (the tools refuse), and the cell is reported as failed.
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
export SHIP_ROOT=build/m3c
LOGS=build/m3c-logs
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

stage() {
  local SEED=$1
  for F in f1 f3 f5; do cell $F 500 "$SEED" 96 $PAR 192 $PAR; done
  echo "stage d500s$SEED done $(date +%T)" > "$LOGS/ladder.d500s$SEED.done"
}

case $1 in
  d500s12|d500s13|d500s14|d500s15) stage "${1#d500s}" ;;
  all) for S in 12 13 14 15; do stage $S; done ;;
  *) sed -n 2,9p "$0"; exit 2 ;;
esac
