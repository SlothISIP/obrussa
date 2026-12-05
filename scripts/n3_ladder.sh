#!/bin/bash
# N-3 official measurement (docs/orders/n3-geo-order.md §3): the orders of PF-G, CG-G and OM-G on the 25 cells of N-1
# (make: deterministic, so J cells at a time), the geometric verdict against N-1's table (check: deterministic, J at a time),
# make again on two cells (repeat), the readings one cell after the other on an idle machine (read), the gate.
#   bash scripts/n3_ladder.sh make [J]                 make of every cell, J at a time (default 6), the 100-run cells first
#   bash scripts/n3_ladder.sh check [J]                check of every cell, J at a time (default 6), the 100-run cells first
#   bash scripts/n3_ladder.sh repeat <cell> [<cell>]   make again on the cells the order names, one after the other
#   bash scripts/n3_ladder.sh read                     read of every cell, one after the other (nothing else running)
#   bash scripts/n3_ladder.sh gate                     G-N4, G-N4p, G-N4z and G-geo over the 25 cells -> $LOGS/gate.u1.json
# Nothing is overwritten: the tool refuses an existing output; make, check and read skip a cell whose log ends in "== done"
# and stop at a cell whose log is there without it (a failed or killed step: look at it first); repeat and gate refuse their
# log. Reads $N1_ROOT (default build/n1), $M0B_ROOT (default build/m0b) and $N2_ROOT (N-2's outputs, default build/n2),
# writes $N3_ROOT (default build/n3) and $N3_LOGS (default build/n3-logs). No kernel: the tool reads N-1's pools and tables.
cd "$(dirname "$0")/.." || exit 1
export N1_ROOT=${N1_ROOT:-build/n1}
export M0B_ROOT=${M0B_ROOT:-build/m0b}
export N2_ROOT=${N2_ROOT:-build/n2}
export N3_ROOT=${N3_ROOT:-build/n3}
LOGS=${N3_LOGS:-build/n3-logs}
mkdir -p "$LOGS" "$N3_ROOT"
FAMS="f1 f2 f3 f4 f5"
PYV=$(python -c 'import sys, numpy, ortools, scipy; print(sys.executable, numpy.__version__, ortools.__version__, scipy.__version__)') ||
  { echo "the python on PATH ($(command -v python)) has no numpy, ortools or scipy"; exit 1; }
SRC=$(sha256sum < scripts/n3_geo.py | cut -c1-16)     # from stdin: a path with backslashes is not escaped
N2SRC=$(sha256sum < scripts/n2_gen.py | cut -c1-16)
echo "== $1 $(date '+%F %T') python $PYV n3_geo $SRC n2_gen $N2SRC"

cells() {
  for S in 9 10 11; do for F in $FAMS; do echo $F-n25-s$S; done; done
  for S in 9 10; do for F in $FAMS; do echo $F-n100-s$S; done; done
}

# state <log>: absent, done (its last line is "== done ...") or other
state() {
  [ -e "$1" ] || { echo absent; return; }
  tail -1 "$1" | grep -q '^== done' && echo done || echo other
}

# busy: another python or a kernel is running (the readings have wall limits on 8 workers)
busy() { tasklist 2>/dev/null | grep -qiE "^(python|obrussa-kernel)"; }

# step_cell <step> <cell> [args]: one step of one cell into its log
step_cell() {
  local S=$1 C=$2 L=$LOGS/$2.$1.log
  shift 2
  { echo "== n3_geo $SRC n2_gen $N2SRC"
    echo "== $S $(date '+%F %T')"
    python -u scripts/n3_geo.py "$S" "$C" "$@" &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

# parallel <step> <J>: the step on every cell, J at a time, the 100-run cells first
parallel() {
  local S=$1 J=$2 todo=() bad=0
  for C in $(cells | grep n100) $(cells | grep n25); do
    case $(state "$LOGS/$C.$S.log") in
      done) echo "$C: $S before"; continue ;;
      other) echo "$LOGS/$C.$S.log is there and not done: look at it first"; exit 1 ;;
    esac
    todo+=("$C")
  done
  for C in "${todo[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do wait -n; done
    step_cell "$S" "$C" &
  done
  wait
  for C in $(cells); do
    echo "$C $(tail -1 "$LOGS/$C.$S.log")"
    [ "$(state "$LOGS/$C.$S.log")" = done ] || bad=1
  done
  [ $bad = 0 ] || exit 1
  echo "$S done $(date '+%F %T')" >> "$LOGS/$S.done"
}

case $1 in
  make) parallel make "${2:-6}" ;;
  check) parallel check "${2:-6}" ;;
  repeat)
    shift
    for C in "$@"; do
      L=$LOGS/$C.repeat.log
      [ -e "$L" ] && { echo "exists: $L"; exit 1; }
      [ "$(state "$LOGS/$C.make.log")" = done ] || { echo "$C is not made"; exit 1; }
      step_cell repeat "$C"
      echo "$C $(tail -1 "$L")"
    done ;;
  read)
    for C in $(cells); do
      [ "$(state "$LOGS/$C.make.log")" = done ] || { echo "$C is not made"; exit 1; }
    done
    for C in $(cells); do
      case $(state "$LOGS/$C.read.log") in
        done) echo "$C read before"; continue ;;
        other) echo "$LOGS/$C.read.log is there and not done: look at it first"; exit 1 ;;
      esac
      busy && { echo "another python or a kernel is running: not reading $C"; exit 1; }
      case $C in
        *-n25-*) step_cell read "$C" --tl 120 --workers 8 --seed 1 ;;
        *) step_cell read "$C" --tl 600 --workers 8 --seed 1 ;;
      esac
      echo "$C $(tail -1 "$LOGS/$C.read.log")"
      [ "$(state "$LOGS/$C.read.log")" = done ] || exit 1
    done
    echo "read done $(date '+%F %T')" >> "$LOGS/read.done" ;;
  gate)
    G=$LOGS/gate.u1.json
    [ -e "$G" ] && { echo "exists: $G"; exit 1; }
    for C in $(cells); do
      for S in read check; do
        [ "$(state "$LOGS/$C.$S.log")" = done ] || { echo "$C: no $S"; exit 1; }
      done
    done
    out=$(python -u scripts/n3_geo.py gate $(cells)) || { echo "gate FAILED"; exit 1; }
    printf '%s\n' "$out" > "$G" && cat "$G" ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
