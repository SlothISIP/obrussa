#!/bin/bash
# N-5 official measurement (docs/orders/n5-heldout-order.md §3): N-4's frozen generator read once on the twelve sealed
# held-out 100-run cells of M-1b (f6, f7, f8 x seeds 100-103), copied byte for byte from build/as1 (read only), with N-1's,
# N-2's, N-3's and N-4's tools unchanged; scripts/n5_heldout.py adds the reproduction, the copy, ready, the gate's row and
# the pair model's diagnostic.
#   bash scripts/n5_ladder.sh repro            idle machine, before any held-out file is opened: N-4's gate recounted and
#                                              f2-n100-s21 made and read again into $N5_BASE/repro -> $LOGS/repro.log
#   bash scripts/n5_ladder.sh copy             per cell, one at a time: build/as1's files the manifest lists -> $M0B_ROOT
#   bash scripts/n5_ladder.sh build            per cell, one at a time: N-1's cell (stage, union pool u1, near table v1)
#   bash scripts/n5_ladder.sh measure          per cell, one at a time, idle machine: M-0b's methods (m1), N-1's check, ceil, tgen
#   bash scripts/n5_ladder.sh n2make [J]       N-2's make (J at a time, default 5), n2read: its readings one at a time
#   bash scripts/n5_ladder.sh n3make [J]       N-3's make, n3check [J] its verdicts against the table, n3read its readings
#   bash scripts/n5_ladder.sh gateA            G-N4, G-N4p, G-N4z and G-geo over the twelve cells -> $LOGS/gate.n3.json
#   bash scripts/n5_ladder.sh lmake [J]        ready (G-geo, the recounts, the pinned frozen files), then the arms' make
#   bash scripts/n5_ladder.sh lrepeat          the make again on the three cells of seed 100, three at a time
#   bash scripts/n5_ladder.sh lread            the arms' readings one at a time, idle machine (after lrepeat)
#   bash scripts/n5_ladder.sh gateB            G-N6, the room and the decision row -> $LOGS/gate.n5.json
#   bash scripts/n5_ladder.sh verify           idle machine: the kernel check of the cell of the most d -> $LOGS/verify.log
#   bash scripts/n5_ladder.sh hpairs [J]       after verify: the pair model's diagnostic per cell (J at a time, default 2),
#                                              then their sum -> $LOGS/pairs.n5.json
# Nothing is overwritten: the tools refuse an existing output; every step skips a cell whose log ends in "== done" and stops
# at a cell whose log is there without it (a failed or killed step: look at it first); repro, lrepeat, verify and the gates
# refuse their log. The roots are $N5_BASE/{m0b,n1,n2,n3,n4} (default build/n5) and the logs $N5_LOGS (default
# build/n5-logs). The kernel is the copy in $OBRUSSA_KERNEL_EXE (build and verify need it).
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
B=${N5_BASE:-build/n5}
export M0B_ROOT=$B/m0b N1_ROOT=$B/n1 N2_ROOT=$B/n2 N3_ROOT=$B/n3 N4_ROOT=$B/n4
LOGS=${N5_LOGS:-build/n5-logs}
mkdir -p "$LOGS" "$M0B_ROOT" "$N1_ROOT" "$N2_ROOT" "$N3_ROOT" "$N4_ROOT"
FAMS="f6 f7 f8"
REPEAT="f6-n100-s100 f7-n100-s100 f8-n100-s100"
LIST=cells                                  # the cells serial, parallel and need go over
ksha() { [ -n "$OBRUSSA_KERNEL_EXE" ] && sha256sum < "$OBRUSSA_KERNEL_EXE" | cut -d" " -f1 || echo none; }   # from stdin
case $1 in
  build|verify) [ -n "$OBRUSSA_KERNEL_EXE" ] && [ -f "$OBRUSSA_KERNEL_EXE" ] || { echo "set OBRUSSA_KERNEL_EXE to a copy of the kernel"; exit 1; } ;;
esac
PYV=$(python -c 'import sys, numpy, ortools, scipy; print(sys.executable, numpy.__version__, ortools.__version__, scipy.__version__)') ||
  { echo "the python on PATH ($(command -v python)) has no numpy, ortools or scipy"; exit 1; }
src() { [ -f "scripts/$1" ] && sha256sum < "scripts/$1" | cut -c1-16 || echo none; }
SRCS="ship_run $(src ship_run.py) m0b_pool $(src m0b_pool.py) m0b_table $(src m0b_table.py) m0b_run $(src m0b_run.py)"
SRCS="$SRCS n1_arms $(src n1_arms.py) n2_gen $(src n2_gen.py) n3_geo $(src n3_geo.py) n4_learn $(src n4_learn.py)"
SRCS="$SRCS n4_train $(src n4_train.py) n5_heldout $(src n5_heldout.py)"
echo "== $1 $(date '+%F %T') kernel $(ksha) python $PYV $SRCS"

cells() { for S in 100 101 102 103; do for F in $FAMS; do echo $F-n100-s$S; done; done; }

# state <log>: absent, done (its last line is "== done ...") or other
state() {
  [ -e "$1" ] || { echo absent; return; }
  tail -1 "$1" | grep -q '^== done' && echo done || echo other
}

# ended <log>: its last line is "== done ..." or "== FAILED ..."
ended() { [ -e "$1" ] && tail -1 "$1" | grep -qE '^== (done|FAILED)'; }

# busy: another python or a kernel is running (the readings have wall limits on 8 workers, M-0b's methods wall budgets)
busy() { tasklist 2>/dev/null | grep -qiE "^(python|obrussa-kernel)"; }

# committed <file...>: every file is tracked and as in HEAD (the held-out files are opened only by committed tools)
committed() { git ls-files --error-unmatch "$@" >/dev/null 2>&1 && git diff --quiet HEAD -- "$@"; }
N5_FILES="scripts/n5_heldout.py scripts/n5_ladder.sh scripts/n5_detach.ps1 scripts/n5_mutants.py tests/test_n5_heldout.py"
N5_FILES="$N5_FILES docs/orders/n5-heldout-order.md"

# n1_cell <cell>: scripts/n4_ladder.sh's n1_cell (128 shards, 16 at a time, groups over 16 shards)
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

# measure_cell <cell>: scripts/n4_ladder.sh's measure_cell (M-0b's methods m1, N-1's check, ceil and tgen at tl 600)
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

# tool_cell <log step> <tool> <tool step> <cell> [args]: one step of a tool on one cell -> $LOGS/<cell>.<log step>.log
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

# idle <what>: nothing else may run while a step with wall limits does (the step's own python is not started yet)
idle() { busy && { echo "another python or a kernel is running: not starting $1"; exit 1; }; return 0; }

hcopy() { tool_cell copy n5_heldout copy "$1"; }
measure_idle() { idle "$1"; measure_cell "$1"; }
n2make() { tool_cell n2make n2_gen make "$1"; }
n2read() { idle "$1"; tool_cell n2read n2_gen read "$1" --tl 600 --workers 8 --seed 1; }
n3make() { tool_cell n3make n3_geo make "$1"; }
n3check() { tool_cell n3check n3_geo check "$1"; }
n3read() { idle "$1"; tool_cell n3read n3_geo read "$1" --tl 600 --workers 8 --seed 1; }
lmake() { tool_cell lmake n5_heldout make "$1"; }
lread() { idle "$1"; tool_cell lread n5_heldout read "$1" --tl 600 --workers 8 --seed 1; }
hpairs() { tool_cell hpairs n5_heldout pairs "$1" "$LOGS/gate.n5.json"; }

case $1 in
  repro)
    L=$LOGS/repro.log
    [ -e "$L" ] && { echo "exists: $L"; exit 1; }
    idle repro
    { echo "== n5_heldout $(src n5_heldout.py) n4_learn $(src n4_learn.py)"
      echo "== repro $(date '+%F %T')"
      N4_ROOT=$B/repro python -u scripts/n5_heldout.py repro f2-n100-s21 build/n4 build/n4-logs --tl 600 --workers 8 --seed 1 &&
      echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
    echo "repro $(tail -1 "$L")"
    [ "$(state "$L")" = done ] || exit 1 ;;
  copy)
    [ "$(state "$LOGS/repro.log")" = done ] || { echo "no reproduction of N-4 yet: the held-out cells are opened after it"; exit 1; }
    committed $N5_FILES || { echo "N-5's tools are not committed as in the tree"; exit 1; }
    serial copy hcopy ;;
  build) need copy; serial build n1_cell ;;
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
  lmake) [ -e "$LOGS/gate.n3.json" ] || { echo "no gateA yet: the arms are made after it"; exit 1; }
         python -u scripts/n5_heldout.py ready "$LOGS/gate.n3.json" || exit 1    # G-geo passed, the frozen files pinned
         parallel lmake "${2:-5}" lmake ;;
  lrepeat)
    need lmake
    for C in $REPEAT; do
      [ -e "$LOGS/$C.lrepeat.log" ] && { echo "exists: $LOGS/$C.lrepeat.log"; exit 1; }
    done
    for C in $REPEAT; do tool_cell lrepeat n5_heldout repeat "$C" & done
    wait
    bad=0
    for C in $REPEAT; do
      echo "$C $(tail -1 "$LOGS/$C.lrepeat.log")"
      [ "$(state "$LOGS/$C.lrepeat.log")" = done ] || bad=1
    done
    [ $bad = 0 ] || exit 1
    echo "lrepeat done $(date '+%F %T')" >> "$LOGS/lrepeat.done" ;;
  lread)
    need lmake
    for C in $REPEAT; do
      [ "$(state "$LOGS/$C.lrepeat.log")" = done ] || { echo "$C: no lrepeat (the readings come after the repeats)"; exit 1; }
    done
    serial lread lread ;;
  gateB)
    G=$LOGS/gate.n5.json
    [ -e "$G" ] && { echo "exists: $G"; exit 1; }
    need lread
    out=$(python -u scripts/n5_heldout.py gate) || { echo "gateB FAILED"; exit 1; }
    printf '%s\n' "$out" > "$G" && cat "$G" ;;
  verify)
    G=$LOGS/gate.n5.json L=$LOGS/verify.log
    [ -e "$G" ] || { echo "no gateB yet: the kernel check comes after it"; exit 1; }
    [ -e "$L" ] && { echo "exists: $L"; exit 1; }
    idle verify
    { echo "== kernel $(ksha)"
      echo "== n5_heldout $(src n5_heldout.py) n4_learn $(src n4_learn.py)"
      echo "== verify $(date '+%F %T')"
      python -u scripts/n5_heldout.py verify "$G" &&
      echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
    echo "verify $(tail -1 "$L")"
    [ "$(state "$L")" = done ] || exit 1 ;;
  hpairs)
    P=$LOGS/pairs.n5.json
    [ -e "$P" ] && { echo "exists: $P"; exit 1; }
    ended "$LOGS/verify.log" || { echo "no kernel check yet: the diagnostic comes after it"; exit 1; }
    parallel hpairs "${2:-2}" hpairs
    out=$(python -u scripts/n5_heldout.py pairsum "$LOGS/gate.n5.json") || { echo "pairsum FAILED"; exit 1; }
    printf '%s\n' "$out" > "$P" && cat "$P" ;;
  *) sed -n '2,24p' "$0"; exit 1 ;;
esac; exit     # on the line of esac: bash reads a script as it runs it, and an edit of this file under a step of hours
               # would otherwise be read past the old end when the step is over (N-4's m0b step of 2026-11-05)
