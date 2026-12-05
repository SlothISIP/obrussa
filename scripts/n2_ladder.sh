#!/bin/bash
# N-2 official measurement (docs/orders/n2-rivals-order.md §3): the orders of T4 and the three rivals on the 25 cells of N-1
# (make: deterministic, so J cells at a time), make again on two cells (repeat), the readings one cell after the other on an
# idle machine (read), the gate.
#   bash scripts/n2_ladder.sh make [J]                 make of every cell, J at a time (default 6), the 100-run cells first
#   bash scripts/n2_ladder.sh repeat <cell> [<cell>]   make again on the cells the order names, one after the other
#   bash scripts/n2_ladder.sh read                     read of every cell, one after the other (nothing else running)
#   bash scripts/n2_ladder.sh gate                     G-N3 and G-N3z over the 25 cells -> $LOGS/gate.u1.json
#   bash scripts/n2_ladder.sh prior                    after the gate, reported only: the prior's counts and the subset
#                                                      property on the 25 cells -> $LOGS/prior.u1.json
# Nothing is overwritten: the tool refuses an existing output; make and read skip a cell whose log ends in "== done" and stop
# at a cell whose log is there without it (a failed or killed step: look at it first); repeat, gate and prior refuse their log.
# Reads $N1_ROOT (default build/n1) and $M0B_ROOT (default build/m0b), writes $N2_ROOT (default build/n2) and $N2_LOGS
# (default build/n2-logs). No kernel: the tool reads N-1's pools and tables.
cd "$(dirname "$0")/.." || exit 1
export N1_ROOT=${N1_ROOT:-build/n1}
export M0B_ROOT=${M0B_ROOT:-build/m0b}
export N2_ROOT=${N2_ROOT:-build/n2}
LOGS=${N2_LOGS:-build/n2-logs}
mkdir -p "$LOGS" "$N2_ROOT"
FAMS="f1 f2 f3 f4 f5"
PYV=$(python -c 'import sys, ortools, scipy; print(sys.executable, ortools.__version__, scipy.__version__)') ||
  { echo "the python on PATH ($(command -v python)) has no ortools or scipy"; exit 1; }
SRC=$(sha256sum < scripts/n2_gen.py | cut -c1-16)     # from stdin: a path with backslashes is not escaped
echo "== $1 $(date '+%F %T') python $PYV n2_gen $SRC"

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

make_cell() {
  local C=$1 L=$LOGS/$1.make.log
  { echo "== n2_gen $SRC"
    echo "== make $(date '+%F %T')"
    python -u scripts/n2_gen.py make "$C" &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

# read_cell <cell> <tl>
read_cell() {
  local C=$1 TL=$2 L=$LOGS/$1.read.log
  { echo "== n2_gen $SRC"
    echo "== read $(date '+%F %T')"
    python -u scripts/n2_gen.py read "$C" --tl "$TL" --workers 8 --seed 1 &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

case $1 in
  make)
    J=${2:-6}
    todo=()
    for C in $(cells | grep n100) $(cells | grep n25); do
      case $(state "$LOGS/$C.make.log") in
        done) echo "$C made before"; continue ;;
        other) echo "$LOGS/$C.make.log is there and not done: look at it first"; exit 1 ;;
      esac
      todo+=("$C")
    done
    for C in "${todo[@]}"; do
      while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do wait -n; done
      make_cell "$C" &
    done
    wait
    bad=0
    for C in $(cells); do
      echo "$C $(tail -1 "$LOGS/$C.make.log")"
      [ "$(state "$LOGS/$C.make.log")" = done ] || bad=1
    done
    [ $bad = 0 ] || exit 1
    echo "make done $(date '+%F %T')" >> "$LOGS/make.done" ;;
  repeat)
    shift
    for C in "$@"; do
      L=$LOGS/$C.repeat.log
      [ -e "$L" ] && { echo "exists: $L"; exit 1; }
      [ "$(state "$LOGS/$C.make.log")" = done ] || { echo "$C is not made"; exit 1; }
      { echo "== n2_gen $SRC"
        echo "== repeat $(date '+%F %T')"
        python -u scripts/n2_gen.py repeat "$C" &&
        echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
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
        *-n25-*) read_cell "$C" 120 ;;
        *) read_cell "$C" 600 ;;
      esac
      echo "$C $(tail -1 "$LOGS/$C.read.log")"
      [ "$(state "$LOGS/$C.read.log")" = done ] || exit 1
    done
    echo "read done $(date '+%F %T')" >> "$LOGS/read.done" ;;
  gate)
    G=$LOGS/gate.u1.json
    [ -e "$G" ] && { echo "exists: $G"; exit 1; }
    out=$(python -u scripts/n2_gen.py gate $(cells)) || { echo "gate FAILED"; exit 1; }
    printf '%s\n' "$out" > "$G" && cat "$G" ;;
  prior)
    G=$LOGS/prior.u1.json
    [ -e "$G" ] && { echo "exists: $G"; exit 1; }
    [ -e "$LOGS/gate.u1.json" ] || { echo "no gate yet: the prior of the 25 cells is read after the gate"; exit 1; }
    args=()
    for C in $(cells); do args+=("$N1_ROOT" "$M0B_ROOT" "$C"); done
    out=$(python -u scripts/n2_gen.py prior "${args[@]}") || { echo "prior FAILED"; exit 1; }
    printf '%s\n' "$out" > "$G" && python -c 'import json, sys; d = json.load(open(sys.argv[1]))
print(json.dumps({"same_as_frozen": d["same_as_frozen"], "broken": sum(c["broken"] for c in d["cells"]),
                  "no_parent": sum(c["no_parent"] for c in d["cells"])}))' "$G" ;;
  *) sed -n '2,14p' "$0"; exit 1 ;;
esac
