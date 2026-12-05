#!/bin/bash
# N-7 official measurement (docs/orders/n7-room250-order.md §3): the union pool and table of the five 250-run M-0b dev cells,
# N-1's, N-2's and N-3's tools unchanged, the gates and the row, a report-only read of the frozen model, the kernel check.
#   bash scripts/n7_ladder.sh build                 pool and table of every cell, one after the other, the prototype's cell first
#   bash scripts/n7_ladder.sh measure               check, ceil and tgen of every cell, one after the other
#   bash scripts/n7_ladder.sh n2make|n3make|n3check [J]   N-2's make, N-3's make and check, J at a time (default 5)
#   bash scripts/n7_ladder.sh n2read|n3read         the readings, one cell after the other on an idle machine
#   bash scripts/n7_ladder.sh gates                 G-N1, G-N2, G-N3, G-N3z, G-N4, G-N4p, G-N4z, G-geo -> $LOGS/gate.n{1,2,3}.json, row.json
#   bash scripts/n7_ladder.sh omlmake [J]           the frozen arms' make, report only (after gates)
#   bash scripts/n7_ladder.sh omlread               their readings, one after the other
#   bash scripts/n7_ladder.sh omlgate               n4_learn's gate, report only -> $LOGS/gate.oml.json
#   bash scripts/n7_ladder.sh verify                the kernel's AssignCheck on ALL's best and B's best of the prototype's cell
#   bash scripts/n7_ladder.sh repro                 the official outputs of the prototype's cell against the prototype's
# Nothing is overwritten: a step skips a cell whose log ends in "== done" and stops at a cell whose log is there without it
# (a failed or killed step: look at it first). Roots under $N7_BASE (default build/n7), logs in $N7_LOGS (default build/n7-logs),
# build/m0b is read only.
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
B=${N7_BASE:-build/n7}
export M0B_ROOT=${M0B_ROOT:-build/m0b} N1_ROOT=$B/n1 N2_ROOT=$B/n2 N3_ROOT=$B/n3 N4_ROOT=$B/n4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
LOGS=${N7_LOGS:-build/n7-logs}
KERNEL_SHA=08db094d267c9d71
mkdir -p "$LOGS" "$N1_ROOT" "$N2_ROOT" "$N3_ROOT" "$N4_ROOT"
FAMS="f1 f2 f3 f4 f5"
ksha() { [ -n "$OBRUSSA_KERNEL_EXE" ] && [ -f "$OBRUSSA_KERNEL_EXE" ] && sha256sum < "$OBRUSSA_KERNEL_EXE" | cut -c1-16 || echo none; }
case $1 in
  build|verify) [ "$(ksha)" = "$KERNEL_SHA" ] || { echo "OBRUSSA_KERNEL_EXE is not the copy of the kernel $KERNEL_SHA"; exit 1; } ;;
esac
PYV=$(python -c 'import sys, numpy, ortools, scipy; print(sys.executable, numpy.__version__, ortools.__version__, scipy.__version__)') ||
  { echo "the python on PATH ($(command -v python)) has no numpy, ortools or scipy"; exit 1; }
src() { [ -f "scripts/$1" ] && sha256sum < "scripts/$1" | cut -c1-16 || echo none; }
SRCS="m0b_pool $(src m0b_pool.py) m0b_table $(src m0b_table.py) m0b_run $(src m0b_run.py) n1_arms $(src n1_arms.py)"
SRCS="$SRCS n2_gen $(src n2_gen.py) n3_geo $(src n3_geo.py) n4_learn $(src n4_learn.py) n5_heldout $(src n5_heldout.py) n7_room $(src n7_room.py)"
echo "== $1 $(date '+%F %T') kernel $(ksha) python $PYV $SRCS"

cells() { for F in $FAMS; do echo $F-n250-s9; done; }
PROTO=f2-n250-s9

# state <log>: absent, done (its last line is "== done ...") or other
state() {
  [ -e "$1" ] || { echo absent; return; }
  tail -1 "$1" | grep -q '^== done' && echo done || echo other
}

# busy: another python or a kernel is running (the readings have wall limits on 8 workers)
busy() { tasklist 2>/dev/null | grep -qiE "^(python|obrussa-kernel)"; }

# build_cell <cell>: N-1's build_cell, 256 shards (the pool and the table of a 250-run cell in pieces that stay small)
build_cell() {
  local C=$1 L=$LOGS/$1.build.log
  { echo "== kernel $(ksha) $SRCS"
    echo "== stage $(date '+%F %T')"
    python -u scripts/n1_arms.py stage "$C" &&
    { echo "== pool $(date '+%F %T')"
      SHIP_ROOT=$N1_ROOT python -u scripts/m0b_pool.py "$C" u1 --k 4 --lanes 3 --window 1500 --layers 1 --pipe-lanes 1 \
        --shards 256 --parallel 16; } &&
    { echo "== table $(date '+%F %T')"
      SHIP_ROOT=$N1_ROOT python -u scripts/m0b_table.py "$C" u1 v1 --shards 256 --parallel 16 --audit 200 --split-groups 16; } &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

measure_cell() {
  local C=$1 L=$LOGS/$1.measure.log
  { echo "== $SRCS"
    echo "== check $(date '+%F %T')"
    python -u scripts/n1_arms.py check "$C" u1 v1 &&
    { echo "== ceil $(date '+%F %T')"
      python -u scripts/n1_arms.py ceil "$C" u1 v1 --tl 600 --workers 8 --seed 1; } &&
    { echo "== tgen $(date '+%F %T')"
      python -u scripts/n1_arms.py tgen "$C" u1 v1 --tl 600 --workers 8 --det 30 --rounds 6 --seed 1; } &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

# tool_cell <log step> <script and subcommand> <cell> [args]
tool_cell() {
  local S=$1 T=$2 TS=$3 C=$4 L=$LOGS/$4.$1.log
  shift 4
  { echo "== $T $(src "$T.py")"
    echo "== $S $(date '+%F %T')"
    python -u "scripts/$T.py" "$TS" "$C" "$@" &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

# serial_steps <step> <function>: one cell after the other; a cell done before is skipped, a cell not done stops
serial_steps() {
  local S=$1 F=$2 C
  shift 2
  for C in "$@"; do
    case $(state "$LOGS/$C.$S.log") in
      done) echo "$C: $S before"; continue ;;
      other) echo "$LOGS/$C.$S.log is there and not done: look at it first"; exit 1 ;;
    esac
    "$F" "$C"
    echo "$C $(tail -1 "$LOGS/$C.$S.log")"
    [ "$(state "$LOGS/$C.$S.log")" = done ] || exit 1
  done
  echo "$S done $(date '+%F %T')" >> "$LOGS/$S.done"
}

# parallel <step> <J> <function>: the step on every cell, J at a time
parallel() {
  local S=$1 J=$2 F=$3 todo=() bad=0 C
  for C in $(cells); do
    case $(state "$LOGS/$C.$S.log") in
      done) echo "$C: $S before"; continue ;;
      other) echo "$LOGS/$C.$S.log is there and not done: look at it first"; exit 1 ;;
    esac
    todo+=("$C")
  done
  for C in "${todo[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do wait -n; done
    "$F" "$C" &
  done
  wait
  for C in $(cells); do
    echo "$C $(tail -1 "$LOGS/$C.$S.log")"
    [ "$(state "$LOGS/$C.$S.log")" = done ] || bad=1
  done
  [ $bad = 0 ] || exit 1
  echo "$S done $(date '+%F %T')" >> "$LOGS/$S.done"
}

idle() { busy && { echo "another python or a kernel is running: not reading $1"; exit 1; }; return 0; }
n2make() { tool_cell n2make n2_gen make "$1"; }
n3make() { tool_cell n3make n3_geo make "$1"; }
n3check() { tool_cell n3check n3_geo check "$1"; }
omlmake() { tool_cell omlmake n7_room make "$1"; }
n2read() { idle "$1"; tool_cell n2read n2_gen read "$1" --tl 600 --workers 8 --seed 1; }
n3read() { idle "$1"; tool_cell n3read n3_geo read "$1" --tl 600 --workers 8 --seed 1; }
omlread() { idle "$1"; tool_cell omlread n7_room read "$1" --tl 600 --workers 8 --seed 1; }

# once <file> <command...>: one JSON line into file (refuses an existing one)
once() {
  local P=$1
  shift
  [ -e "$P" ] && { echo "exists: $P"; exit 1; }
  local out
  out=$("$@") || { echo "FAILED: $*"; printf '%s\n' "$out"; exit 1; }
  printf '%s\n' "$out" > "$P" && cat "$P"
}

case $1 in
  build)
    { serial_steps build build_cell $PROTO; python -u scripts/n7_room.py repro $PROTO; } || exit 1
    serial_steps build build_cell $(cells | grep -v "^$PROTO$") ;;
  measure) serial_steps measure measure_cell $(cells) ;;
  n2make) parallel n2make "${2:-5}" n2make ;;
  n3make) parallel n3make "${2:-5}" n3make ;;
  n3check) parallel n3check "${2:-5}" n3check ;;
  n2read) serial_steps n2read n2read $(cells) ;;
  n3read) serial_steps n3read n3read $(cells) ;;
  gates)
    once "$LOGS/gate.n1.json" python -u scripts/n1_arms.py gate u1 $(cells)
    once "$LOGS/gate.n2.json" python -u scripts/n2_gen.py gate $(cells)
    once "$LOGS/gate.n3.json" python -u scripts/n3_geo.py gate $(cells)
    once "$LOGS/row.json" python -u scripts/n7_room.py row "$LOGS/gate.n1.json" "$LOGS/gate.n2.json" "$LOGS/gate.n3.json" ;;
  omlmake) [ -e "$LOGS/row.json" ] || { echo "no row yet: the frozen arms are made after the gates"; exit 1; }
    parallel omlmake "${2:-5}" omlmake ;;
  omlread) serial_steps omlread omlread $(cells) ;;
  omlgate) once "$LOGS/gate.oml.json" python -u scripts/n7_room.py oml ;;
  verify)
    L=$LOGS/$PROTO.verify.log
    [ -e "$L" ] && { echo "exists: $L"; exit 1; }
    busy && { echo "another python or a kernel is running: not verifying"; exit 1; }
    { echo "== $SRCS"
      echo "== verify $(date '+%F %T')"
      python -u scripts/n1_arms.py verify "$PROTO" u1 v1 --random 0 --seed 1 &&
      echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
    tail -2 "$L" | cut -c1-400 ;;
  repro) once "$LOGS/repro.json" python -u scripts/n7_room.py repro $PROTO ;;
  *) sed -n '2,16p' "$0"; exit 1 ;;
esac
