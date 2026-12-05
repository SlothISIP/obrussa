#!/bin/bash
# M-3e: rebuild one fresh dev cell whose first build failed (docs/orders/m3e-potential-order.md section 1). Same three steps and the same
# settings as the `cell` function of scripts/m3e_ladder.sh (copied, because that script may be running and must not be edited).
#   bash scripts/m3e_redo.sh f1 16        f1 x 500 runs x seed 16
# PAR (default 6) caps the parallel shard processes. The tools refuse to overwrite: the failed attempt's directory and log were moved to
# build/m3e-failed by hand before this is run.
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
export SHIP_ROOT=build/m3e
LOGS=build/m3e-logs
PAR=${PAR:-6}
F=$1 SEED=$2 N=500
[ -n "$F" ] && [ -n "$SEED" ] || { sed -n 2,6p "$0"; exit 2; }
S=$F-n$N-s$SEED L=$LOGS/$F-n$N-s$SEED.log
[ ! -e "$L" ] || { echo "exists: $L"; exit 1; }
{ echo "== gen $(date +%T)"
  python -u scripts/ship_run.py gen "$S" --family "$F" --runs "$N" --seed "$SEED" &&
  { echo "== pool $(date +%T)"
    python -u scripts/m0b_pool.py "$S" l2 --k 4 --lanes 2 --window 1500 --shards 96 --parallel "$PAR"; } &&
  { echo "== table $(date +%T)"
    python -u scripts/m0b_table.py "$S" l2 n1 --shards 192 --parallel "$PAR" --audit 200; } &&
  echo "== done $(date +%T)" || echo "== FAILED $(date +%T)"; } > "$L" 2>&1
