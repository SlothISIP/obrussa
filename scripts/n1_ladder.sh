#!/bin/bash
# N-1 official measurement (docs/orders/n1-slots-order.md §3): the union pools and near tables of the 25 labelled M-0b cells,
# then the arms and the generation rules on an idle machine, the kernel's check of two cells, the gates.
#   bash scripts/n1_ladder.sh build      stage + union pool u1 + near table v1 of every cell, one cell after the other
#   bash scripts/n1_ladder.sh measure    check, ceil and tgen of every cell, one cell after the other (nothing else running)
#   bash scripts/n1_ladder.sh verify <cell> [<cell>]   the kernel's AssignCheck (D6) on the cells the order names
#   bash scripts/n1_ladder.sh gate       G-N1 and G-N2 over the 25 cells -> $LOGS/gate.u1.json
# Nothing is overwritten: the tools refuse an existing output; build and measure skip a cell whose log ends in "== done" and
# stop at a cell whose log is there without it (a failed or killed step: look at it first); verify and gate refuse their log.
# The kernel is the copy in $OBRUSSA_KERNEL_EXE (set it: a build of build/kernel must not change the exe under a long run).
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
export N1_ROOT=${N1_ROOT:-build/n1}
export SHIP_ROOT=$N1_ROOT
LOGS=${N1_LOGS:-build/n1-logs}
mkdir -p "$LOGS" "$N1_ROOT"
[ -n "$OBRUSSA_KERNEL_EXE" ] || { echo "set OBRUSSA_KERNEL_EXE to a copy of the kernel"; exit 1; }
FAMS="f1 f2 f3 f4 f5"
ksha() { sha256sum < "$OBRUSSA_KERNEL_EXE" | cut -d" " -f1; }   # from stdin: a path with backslashes is not escaped
PYV=$(python -c 'import sys, ortools; print(sys.executable, ortools.__version__)') ||
  { echo "the python on PATH ($(command -v python)) has no ortools"; exit 1; }
echo "== $1 $(date '+%F %T') kernel $(ksha) python $PYV"

cells() {
  for S in 9 10 11; do for F in $FAMS; do echo $F-n25-s$S; done; done
  for S in 9 10; do for F in $FAMS; do echo $F-n100-s$S; done; done
}

no_kernel() { ! tasklist 2>/dev/null | grep -qi "obrussa-kernel"; }

# state <log>: absent, done (its last line is "== done ...") or other
state() {
  [ -e "$1" ] || { echo absent; return; }
  tail -1 "$1" | grep -q '^== done' && echo done || echo other
}

# build_cell <cell> <pool shards> <table shards> <parallel>: the pool tool deals run i to shard i % shards and clamps the
# shards to the runs, so 32 (128) shards give a 25 (100) run cell one run per shard; the table spreads the rows of a
# redundancy group over 16 shards (--split-groups, docs/orders/n1-slots-order.md §2.4)
build_cell() {
  local C=$1 PS=$2 TS=$3 P=$4 L=$LOGS/$1.build.log
  { echo "== kernel $(ksha)"
    echo "== stage $(date '+%F %T')"
    python -u scripts/n1_arms.py stage "$C" &&
    { echo "== pool $(date '+%F %T')"
      python -u scripts/m0b_pool.py "$C" u1 --k 4 --lanes 3 --window 1500 --layers 1 --pipe-lanes 1 \
        --shards "$PS" --parallel "$P"; } &&
    { echo "== table $(date '+%F %T')"
      python -u scripts/m0b_table.py "$C" u1 v1 --shards "$TS" --parallel "$P" --audit 200 --split-groups 16; } &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

# measure_cell <cell> <tl>
measure_cell() {
  local C=$1 TL=$2 L=$LOGS/$1.measure.log
  { echo "== kernel $(ksha)"
    echo "== check $(date '+%F %T')"
    python -u scripts/n1_arms.py check "$C" u1 v1 &&
    { echo "== ceil $(date '+%F %T')"
      python -u scripts/n1_arms.py ceil "$C" u1 v1 --tl "$TL" --workers 8 --seed 1; } &&
    { echo "== tgen $(date '+%F %T')"
      python -u scripts/n1_arms.py tgen "$C" u1 v1 --tl "$TL" --workers 8 --det 30 --rounds 6 --seed 1; } &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

case $1 in
  build)
    for C in $(cells); do
      case $(state "$LOGS/$C.build.log") in
        done) echo "$C built before"; continue ;;
        other) echo "$LOGS/$C.build.log is there and not done: look at it first"; exit 1 ;;
      esac
      case $C in
        *-n25-*) build_cell "$C" 32 32 16 ;;
        *) build_cell "$C" 128 128 16 ;;
      esac
      echo "$C $(tail -1 "$LOGS/$C.build.log")"
      [ "$(state "$LOGS/$C.build.log")" = done ] || exit 1
    done
    echo "build done $(date '+%F %T')" >> "$LOGS/build.done" ;;
  measure)
    for C in $(cells); do
      [ "$(state "$LOGS/$C.build.log")" = done ] || { echo "$C is not built"; exit 1; }
    done
    for C in $(cells); do
      case $(state "$LOGS/$C.measure.log") in
        done) echo "$C measured before"; continue ;;
        other) echo "$LOGS/$C.measure.log is there and not done: look at it first"; exit 1 ;;
      esac
      no_kernel || { echo "a kernel process is running: not measuring $C"; exit 1; }
      case $C in
        *-n25-*) measure_cell "$C" 120 ;;
        *) measure_cell "$C" 600 ;;
      esac
      echo "$C $(tail -1 "$LOGS/$C.measure.log")"
      [ "$(state "$LOGS/$C.measure.log")" = done ] || exit 1
    done
    echo "measure done $(date '+%F %T')" >> "$LOGS/measure.done" ;;
  verify)
    shift
    for C in "$@"; do
      L=$LOGS/$C.verify.log
      [ -e "$L" ] && { echo "exists: $L"; exit 1; }
      { echo "== verify $(date '+%F %T')"
        python -u scripts/n1_arms.py verify "$C" u1 v1 --random 4 --seed 1 &&
        echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
      echo "$C $(tail -1 "$L")"
    done ;;
  gate)
    G=$LOGS/gate.u1.json
    [ -e "$G" ] && { echo "exists: $G"; exit 1; }
    out=$(python -u scripts/n1_arms.py gate u1 $(cells)) || { echo "gate FAILED"; exit 1; }
    printf '%s\n' "$out" > "$G" && cat "$G" ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac
