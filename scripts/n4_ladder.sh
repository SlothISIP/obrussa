#!/bin/bash
# N-4 official measurement (docs/orders/n4-learn-order.md §3): ten fresh 100-run cells (f1-f5 x seeds 21, 22) built the
# way M-0b and N-1 built theirs, N-1's, N-2's and N-3's measurements on them with their tools unchanged, the non-learned
# gate (scripts/n3_geo.py gate: G-N4p), then the learned arm (scripts/n4_learn.py) when the order lets it be read.
#   bash scripts/n4_ladder.sh m0b              per cell, two at a time: M-0b's cell (gen, pool l2, near table n1)
#   bash scripts/n4_ladder.sh build            per cell, one at a time: N-1's cell (stage, union pool u1, near table v1)
#   bash scripts/n4_ladder.sh measure          per cell, one at a time, idle machine: M-0b's methods (m1), N-1's check, ceil, tgen
#   bash scripts/n4_ladder.sh n2make [J]       N-2's make (J at a time, default 5), n2read: its readings one at a time
#   bash scripts/n4_ladder.sh n3make [J]       N-3's make, n3check [J] its verdicts against the table, n3read its readings
#   bash scripts/n4_ladder.sh gateA            G-N4, G-N4p, G-N4z and G-geo over the ten cells -> $LOGS/gate.n3.json
#   bash scripts/n4_ladder.sh lmake [J]        the learned arm's make (J at a time), lread its readings one at a time,
#   bash scripts/n4_ladder.sh lrepeat <c> <c>  lrepeat its make again on the cells the order names, gateB G-N5 -> $LOGS/gate.n4.json
# The dev steps (order §3.3-§3.5) on N-1's 25 dev cells, whose roots are the official ones (build/m0b, n1, n2, n3; read only)
# and N-4's outputs $N4_DEV (default build/n4-dev); numpy has one thread, n4_train's OpenMP two:
#   bash scripts/n4_ladder.sh pairs [J]        n4_learn pairs on the 25 dev cells (J at a time, default 2)
#   bash scripts/n4_ladder.sh loco             n4_train loco (the 20 fold models), then n4_learn loco (their log loss, the grid)
#   bash scripts/n4_ladder.sh final            n4_train final (the grid's model on the 25 dev cells)
#   bash scripts/n4_ladder.sh goffmake [J]     n4_learn make on the 10 dev 100-run cells (J at a time, default 2)
#   bash scripts/n4_ladder.sh goffrepeat       n4_learn repeat f5-n100-s10
#   bash scripts/n4_ladder.sh goffread         n4_learn read on the 10 dev 100-run cells, one at a time, idle machine
#   bash scripts/n4_ladder.sh goffgate         n4_learn goff: G-off and the freeze (rl/data/n4) -> $LOGS/goff.out.json
# Nothing is overwritten: the tools refuse an existing output; every step skips a cell whose log ends in "== done" and stops
# at a cell whose log is there without it (a failed or killed step: look at it first); lrepeat and the gates refuse their log.
# The roots are $N4_BASE/{m0b,n1,n2,n3,n4} (default build/n4) and the logs $N4_LOGS (default build/n4-logs). The kernel is
# the copy in $OBRUSSA_KERNEL_EXE (m0b and build need it): a build of build/kernel must not change the exe under a long run.
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
B=${N4_BASE:-build/n4}
export M0B_ROOT=$B/m0b N1_ROOT=$B/n1 N2_ROOT=$B/n2 N3_ROOT=$B/n3 N4_ROOT=$B/n4
LOGS=${N4_LOGS:-build/n4-logs}
mkdir -p "$LOGS" "$M0B_ROOT" "$N1_ROOT" "$N2_ROOT" "$N3_ROOT" "$N4_ROOT"
FAMS="f1 f2 f3 f4 f5"
LIST=cells                                  # the cells serial, parallel and need go over
ksha() { [ -n "$OBRUSSA_KERNEL_EXE" ] && sha256sum < "$OBRUSSA_KERNEL_EXE" | cut -d" " -f1 || echo none; }   # from stdin
case $1 in
  m0b|build) [ -n "$OBRUSSA_KERNEL_EXE" ] && [ -f "$OBRUSSA_KERNEL_EXE" ] || { echo "set OBRUSSA_KERNEL_EXE to a copy of the kernel"; exit 1; } ;;
esac
PYV=$(python -c 'import sys, numpy, ortools, scipy; print(sys.executable, numpy.__version__, ortools.__version__, scipy.__version__)') ||
  { echo "the python on PATH ($(command -v python)) has no numpy, ortools or scipy"; exit 1; }
src() { [ -f "scripts/$1" ] && sha256sum < "scripts/$1" | cut -c1-16 || echo none; }
SRCS="ship_run $(src ship_run.py) m0b_pool $(src m0b_pool.py) m0b_table $(src m0b_table.py) m0b_run $(src m0b_run.py)"
SRCS="$SRCS n1_arms $(src n1_arms.py) n2_gen $(src n2_gen.py) n3_geo $(src n3_geo.py) n4_learn $(src n4_learn.py) n4_train $(src n4_train.py)"
echo "== $1 $(date '+%F %T') kernel $(ksha) python $PYV $SRCS"

cells() { for S in 21 22; do for F in $FAMS; do echo $F-n100-s$S; done; done; }
dev100() { for S in 9 10; do for F in $FAMS; do echo $F-n100-s$S; done; done; }
dev25() { for S in 9 10 11; do for F in $FAMS; do echo $F-n25-s$S; done; done; dev100; }     # n4_learn's DEV25 order

# dev_roots: the dev steps read the official roots and write $N4_DEV
dev_roots() {
  export M0B_ROOT=build/m0b N1_ROOT=build/n1 N2_ROOT=build/n2 N3_ROOT=build/n3 N4_ROOT=${N4_DEV:-build/n4-dev}
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  mkdir -p "$N4_ROOT"
  echo "== dev roots M0B $M0B_ROOT N1 $N1_ROOT N2 $N2_ROOT N3 $N3_ROOT N4 $N4_ROOT"
}

# state <log>: absent, done (its last line is "== done ...") or other
state() {
  [ -e "$1" ] || { echo absent; return; }
  tail -1 "$1" | grep -q '^== done' && echo done || echo other
}

# busy: another python or a kernel is running (the readings have wall limits on 8 workers, M-0b's methods wall budgets)
busy() { tasklist 2>/dev/null | grep -qiE "^(python|obrussa-kernel)"; }

# m0b_cell <cell>: scripts/m0b_ladder.sh's cell() for a 100-run cell (8 pool shards, 32 table shards, 8 at a time, 200 audited)
m0b_cell() {
  local C=$1 F=${1%%-*} S=${1##*-s} L=$LOGS/$1.m0b.log
  { echo "== kernel $(ksha)"
    echo "== gen $(date '+%F %T')"
    SHIP_ROOT=$M0B_ROOT python -u scripts/ship_run.py gen "$C" --family "$F" --runs 100 --seed "$S" &&
    { echo "== pool $(date '+%F %T')"
      SHIP_ROOT=$M0B_ROOT python -u scripts/m0b_pool.py "$C" l2 --k 4 --lanes 2 --window 1500 --shards 8 --parallel 8; } &&
    { echo "== table $(date '+%F %T')"
      SHIP_ROOT=$M0B_ROOT python -u scripts/m0b_table.py "$C" l2 n1 --shards 32 --parallel 8 --audit 200; } &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

# n1_cell <cell>: scripts/n1_ladder.sh's build_cell for a 100-run cell (128 shards, 16 at a time, groups over 16 shards)
n1_cell() {
  local C=$1 L=$LOGS/$1.build.log
  { echo "== kernel $(ksha)"
    echo "== stage $(date '+%F %T')"
    python -u scripts/n1_arms.py stage "$C" &&
    { echo "== pool $(date '+%F %T')"
      SHIP_ROOT=$N1_ROOT python -u scripts/m0b_pool.py "$C" u1 --k 4 --lanes 3 --window 1500 --layers 1 --pipe-lanes 1 \
        --shards 128 --parallel 16; } &&
    { echo "== table $(date '+%F %T')"
      SHIP_ROOT=$N1_ROOT python -u scripts/m0b_table.py "$C" u1 v1 --shards 128 --parallel 16 --audit 200 --split-groups 16; } &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

# measure_cell <cell>: M-0b's methods (scripts/m0b_ladder.sh measure), then scripts/n1_ladder.sh's measure_cell (tl 600)
measure_cell() {
  local C=$1 L=$LOGS/$1.measure.log
  { echo "== kernel $(ksha)"
    echo "== methods $(date '+%F %T')"
    SHIP_ROOT=$M0B_ROOT python -u scripts/m0b_run.py methods "$C" l2 n1 m1 &&
    { echo "== check $(date '+%F %T')"
      python -u scripts/n1_arms.py check "$C" u1 v1; } &&
    { echo "== ceil $(date '+%F %T')"
      python -u scripts/n1_arms.py ceil "$C" u1 v1 --tl 600 --workers 8 --seed 1; } &&
    { echo "== tgen $(date '+%F %T')"
      python -u scripts/n1_arms.py tgen "$C" u1 v1 --tl 600 --workers 8 --det 30 --rounds 6 --seed 1; } &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

# tool_cell <log step> <tool> <tool step> <cell> [args]: one step of N-2's, N-3's or the learned arm's tool on one cell
tool_cell() {
  local S=$1 T=$2 TS=$3 C=$4 L=$LOGS/$4.$1.log
  shift 4
  { echo "== $T $(src "$T.py")"
    echo "== $TS $(date '+%F %T')"
    python -u "scripts/$T.py" "$TS" "$C" "$@" &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

# serial <step> <fn>: <fn> <cell> on every cell, one after the other
serial() {
  local S=$1 FN=$2
  for C in $($LIST); do
    case $(state "$LOGS/$C.$S.log") in
      done) echo "$C: $S before"; continue ;;
      other) echo "$LOGS/$C.$S.log is there and not done: look at it first"; exit 1 ;;
    esac
    "$FN" "$C"
    echo "$C $(tail -1 "$LOGS/$C.$S.log")"
    [ "$(state "$LOGS/$C.$S.log")" = done ] || exit 1
  done
  echo "$S done $(date '+%F %T')" >> "$LOGS/$S.done"
}

# parallel <step> <J> <fn>: <fn> <cell> on every cell, J at a time (deterministic steps only)
parallel() {
  local S=$1 J=$2 FN=$3 todo=() bad=0
  for C in $($LIST); do
    case $(state "$LOGS/$C.$S.log") in
      done) echo "$C: $S before"; continue ;;
      other) echo "$LOGS/$C.$S.log is there and not done: look at it first"; exit 1 ;;
    esac
    todo+=("$C")
  done
  for C in "${todo[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do wait -n; done
    "$FN" "$C" &
  done
  wait
  for C in $($LIST); do
    echo "$C $(tail -1 "$LOGS/$C.$S.log")"
    [ "$(state "$LOGS/$C.$S.log")" = done ] || bad=1
  done
  [ $bad = 0 ] || exit 1
  echo "$S done $(date '+%F %T')" >> "$LOGS/$S.done"
}

# need <step>: every cell's <step> log is done
need() {
  for C in $($LIST); do
    [ "$(state "$LOGS/$C.$1.log")" = done ] || { echo "$C: no $1"; exit 1; }
  done
}

# idle <cell>: nothing else may run while a step with wall limits does (the step's own python is not started yet)
idle() { busy && { echo "another python or a kernel is running: not starting $1"; exit 1; }; return 0; }

measure_idle() { idle "$1"; measure_cell "$1"; }
n2make() { tool_cell n2make n2_gen make "$1"; }
n2read() { idle "$1"; tool_cell n2read n2_gen read "$1" --tl 600 --workers 8 --seed 1; }
n3make() { tool_cell n3make n3_geo make "$1"; }
n3check() { tool_cell n3check n3_geo check "$1"; }
n3read() { idle "$1"; tool_cell n3read n3_geo read "$1" --tl 600 --workers 8 --seed 1; }
lmake() { tool_cell lmake n4_learn make "$1"; }
lread() { idle "$1"; tool_cell lread n4_learn read "$1" --tl 600 --workers 8 --seed 1; }
pairs() { tool_cell pairs n4_learn pairs "$1"; }
goffmake() { tool_cell goffmake n4_learn make "$1"; }
goffread() { idle "$1"; tool_cell goffread n4_learn read "$1" --tl 600 --workers 8 --seed 1; }
loco_both() { python -u scripts/n4_train.py loco && python -u scripts/n4_learn.py loco; }

# once <step> <command...>: a dev step that is not per cell -> $LOGS/dev.<step>.log (skipped when done, stops when not)
once() {
  local S=$1 L=$LOGS/dev.$1.log
  shift
  case $(state "$L") in
    done) echo "$S before"; return 0 ;;
    other) echo "$L is there and not done: look at it first"; exit 1 ;;
  esac
  { echo "== n4_learn $(src n4_learn.py) n4_train $(src n4_train.py)"
    echo "== $S $(date '+%F %T')"
    "$@" && echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
  echo "$S $(tail -1 "$L")"
  [ "$(state "$L")" = done ] || exit 1
}

# done_once <step>: the dev step's log is done
done_once() { [ "$(state "$LOGS/dev.$1.log")" = done ] || { echo "no $1"; exit 1; }; }

case $1 in
  m0b)
    set -- $(cells)
    while [ $# -gt 0 ]; do                 # two cells at a time, eight shards each (M-0b's stage s1 for 100 runs)
      todo=()
      for C in "$1" "${2:-}"; do
        [ -n "$C" ] || continue
        case $(state "$LOGS/$C.m0b.log") in
          done) echo "$C: m0b before" ;;
          other) echo "$LOGS/$C.m0b.log is there and not done: look at it first"; exit 1 ;;
          absent) todo+=("$C") ;;
        esac
      done
      for C in "${todo[@]}"; do m0b_cell "$C" & done
      wait
      for C in "${todo[@]}"; do
        echo "$C $(tail -1 "$LOGS/$C.m0b.log")"
        [ "$(state "$LOGS/$C.m0b.log")" = done ] || exit 1
      done
      shift; [ $# -gt 0 ] && shift
    done
    echo "m0b done $(date '+%F %T')" >> "$LOGS/m0b.done" ;;
  build) need m0b; serial build n1_cell ;;
  measure) need build; serial measure measure_idle ;;
  n2make) need measure; parallel n2make "${2:-5}" n2make ;;
  n2read) need n2make; serial n2read n2read ;;
  n3make) need n2make; parallel n3make "${2:-5}" n3make ;;
  n3check) need measure; parallel n3check "${2:-5}" n3check ;;
  n3read) need n3make; serial n3read n3read ;;
  gateA)
    G=$LOGS/gate.n3.json
    [ -e "$G" ] && { echo "exists: $G"; exit 1; }
    need n2read; need n3read; need n3check
    out=$(python -u scripts/n3_geo.py gate $(cells)) || { echo "gateA FAILED"; exit 1; }
    printf '%s\n' "$out" > "$G" && cat "$G" ;;
  lmake) [ -e "$LOGS/gate.n3.json" ] || { echo "no gateA yet: the learned arm is made after it"; exit 1; }
         python -u scripts/n4_learn.py ready "$LOGS/gate.n3.json" || exit 1      # G-N4p passed, G-off passed, the model frozen
         parallel lmake "${2:-5}" lmake ;;
  lread) need lmake; serial lread lread ;;
  lrepeat)
    shift
    for C in "$@"; do
      L=$LOGS/$C.lrepeat.log
      [ -e "$L" ] && { echo "exists: $L"; exit 1; }
      [ "$(state "$LOGS/$C.lmake.log")" = done ] || { echo "$C is not made"; exit 1; }
      tool_cell lrepeat n4_learn repeat "$C"
      echo "$C $(tail -1 "$L")"
    done ;;
  gateB)
    G=$LOGS/gate.n4.json
    [ -e "$G" ] && { echo "exists: $G"; exit 1; }
    need lread
    out=$(python -u scripts/n4_learn.py gate $(cells)) || { echo "gateB FAILED"; exit 1; }
    printf '%s\n' "$out" > "$G" && cat "$G" ;;
  pairs) dev_roots; LIST=dev25; parallel pairs "${2:-2}" pairs ;;
  loco) dev_roots; LIST=dev25; need pairs; once loco loco_both ;;
  final) dev_roots; done_once loco; once final python -u scripts/n4_train.py final ;;
  goffmake) dev_roots; LIST=dev100; done_once loco; parallel goffmake "${2:-2}" goffmake ;;
  goffrepeat)
    dev_roots; LIST=dev100; need goffmake
    L=$LOGS/f5-n100-s10.goffrepeat.log
    [ -e "$L" ] && { echo "exists: $L"; exit 1; }
    tool_cell goffrepeat n4_learn repeat f5-n100-s10
    echo "f5-n100-s10 $(tail -1 "$L")"
    [ "$(state "$L")" = done ] || exit 1 ;;
  goffread) dev_roots; LIST=dev100; need goffmake; serial goffread goffread ;;
  goffgate)
    dev_roots; LIST=dev100; need goffread; done_once final
    G=$LOGS/goff.out.json
    [ -e "$G" ] && { echo "exists: $G"; exit 1; }
    out=$(python -u scripts/n4_learn.py goff) || { echo "goffgate FAILED"; exit 1; }
    printf '%s\n' "$out" > "$G" && cat "$G" ;;
  *) sed -n '2,25p' "$0"; exit 1 ;;
esac; exit     # on the line of esac: bash reads a script as it runs it, and an edit of this file under a step of hours
               # (the m0b step of 2026-11-05) would otherwise be read past the old end when the step is over
