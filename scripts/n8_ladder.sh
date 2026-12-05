#!/bin/bash
# N-8 official measurement (docs/orders/n8-learn250-order.md §3): the pair-verdict model learned again with N-7's five
# 250-run cells, gated offline on them (G-off) and frozen; then five fresh 250-run cells (f1-f5 x seed 24) built the way
# M-0b, N-1 and N-7 built theirs, the non-learned room on them (stage A) and one read of the frozen model (stage B).
# Dev steps (roots: build/m0b and $N8_DEV = build/n7 read only, outputs in $N8_BASE/n8):
#   bash scripts/n8_ladder.sh pairs [J]        n8_learn pairs on N-7's five cells (J at a time, default 2)
#   bash scripts/n8_ladder.sh train            n8_train loco (the fold models), then n8_learn loco (their log loss, the grid)
#   bash scripts/n8_ladder.sh final            n8_train final (the grid's model on the thirty cells)
#   bash scripts/n8_ladder.sh devmake [J]      n8_learn make on the five (each with its fold's model), devread: the readings
#   bash scripts/n8_ladder.sh goff             n8_learn goff: G-off and the freeze (rl/data/n8) -> $LOGS/goff.json
# Fresh steps (roots $N8_BASE/{m0b,n1,n2,n3}; the fresh cells are built only after goff passes):
#   bash scripts/n8_ladder.sh m0b              M-0b's cell, one at a time (gen, pool l2, near table n1)
#   bash scripts/n8_ladder.sh build            N-1's cell, one at a time (stage, union pool u1, table v1; 256 shards)
#   bash scripts/n8_ladder.sh measure          one at a time, idle machine: M-0b's methods (m1), N-1's check, ceil --b-bk, tgen
#   bash scripts/n8_ladder.sh n2make|n3make|n3check [J]   N-2's make, N-3's make and check, J at a time (default 5)
#   bash scripts/n8_ladder.sh repeatA          N-2's and N-3's repeat on the prototype cell: the makes are deterministic
#   bash scripts/n8_ladder.sh n2read|n3read    the readings, one cell after the other on an idle machine
#   bash scripts/n8_ladder.sh gates            G-N1..G-geo -> $LOGS/gate.n{1,2,3}.json, n8_learn ready -> $LOGS/ready.json
#   bash scripts/n8_ladder.sh make [J]         the frozen model's make (only when ready.json is ready), repeatB, read, gate
#   bash scripts/n8_ladder.sh old [J]          N-4's frozen model, make; oldread, oldgate (report only)
#   bash scripts/n8_ladder.sh verify           the kernel's AssignCheck on f2-n250-s24 (OM-L's 2 b* and best10's)
# Nothing is overwritten: a step skips a cell whose log ends in "== done" and stops at a cell whose log is there without it
# (a failed or killed step: look at it first); the gates refuse their files. Logs in $N8_LOGS (default build/n8-logs).
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
B=${N8_BASE:-build/n8}
export N8_BASE=$B
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
LOGS=${N8_LOGS:-build/n8-logs}
KERNEL_SHA=08db094d267c9d71
mkdir -p "$LOGS"
FAMS="f1 f2 f3 f4 f5"
LIST=cells
ksha() { [ -n "$OBRUSSA_KERNEL_EXE" ] && [ -f "$OBRUSSA_KERNEL_EXE" ] && sha256sum < "$OBRUSSA_KERNEL_EXE" | cut -c1-16 || echo none; }
case $1 in
  m0b|build|verify) [ "$(ksha)" = "$KERNEL_SHA" ] || { echo "OBRUSSA_KERNEL_EXE is not the copy of the kernel $KERNEL_SHA"; exit 1; } ;;
esac
PYV=$(python -c 'import sys, numpy, ortools, scipy, sklearn; print(sys.executable, numpy.__version__, ortools.__version__, scipy.__version__, sklearn.__version__)') ||
  { echo "the python on PATH ($(command -v python)) has no numpy, ortools, scipy or sklearn"; exit 1; }
src() { [ -f "scripts/$1" ] && sha256sum < "scripts/$1" | cut -c1-16 || echo none; }
SRCS="ship_run $(src ship_run.py) m0b_pool $(src m0b_pool.py) m0b_table $(src m0b_table.py) m0b_run $(src m0b_run.py)"
SRCS="$SRCS n1_arms $(src n1_arms.py) n2_gen $(src n2_gen.py) n3_geo $(src n3_geo.py) n4_learn $(src n4_learn.py) n4_train $(src n4_train.py)"
SRCS="$SRCS n5_heldout $(src n5_heldout.py) n8_learn $(src n8_learn.py) n8_train $(src n8_train.py)"
echo "== $1 $(date '+%F %T') kernel $(ksha) python $PYV $SRCS"

cells() { for F in $FAMS; do echo $F-n250-s24; done; }
dev() { for F in $FAMS; do echo $F-n250-s9; done; }
PROTO=f2-n250-s24

# the roots: a dev step reads N-7's (and M-0b's) cells, a fresh step its own
dev_roots() { export M0B_ROOT=build/m0b N1_ROOT=${N8_DEV:-build/n7}/n1 N2_ROOT=${N8_DEV:-build/n7}/n2 N3_ROOT=${N8_DEV:-build/n7}/n3; LIST=dev; }
fresh_roots() { export M0B_ROOT=$B/m0b N1_ROOT=$B/n1 N2_ROOT=$B/n2 N3_ROOT=$B/n3; mkdir -p "$M0B_ROOT" "$N1_ROOT" "$N2_ROOT" "$N3_ROOT"; }

state() {
  [ -e "$1" ] || { echo absent; return; }
  tail -1 "$1" | grep -q '^== done' && echo done || echo other
}
busy() { tasklist 2>/dev/null | grep -qiE "^(python|obrussa-kernel)"; }
idle() { busy && { echo "another python or a kernel is running: not starting $1"; exit 1; }; return 0; }

# m0b_cell <cell>: M-0b's 250-run cell (scripts/m0b_ladder.sh: 48 pool shards, 64 table shards, 16 at a time, 200 audited)
m0b_cell() {
  local C=$1 F=${1%%-*} S=${1##*-s} L=$LOGS/$1.m0b.log
  { echo "== kernel $(ksha)"
    echo "== gen $(date '+%F %T')"
    SHIP_ROOT=$M0B_ROOT python -u scripts/ship_run.py gen "$C" --family "$F" --runs 250 --seed "$S" &&
    { echo "== pool $(date '+%F %T')"
      SHIP_ROOT=$M0B_ROOT python -u scripts/m0b_pool.py "$C" l2 --k 4 --lanes 2 --window 1500 --shards 48 --parallel 16; } &&
    { echo "== table $(date '+%F %T')"
      SHIP_ROOT=$M0B_ROOT python -u scripts/m0b_table.py "$C" l2 n1 --shards 64 --parallel 16 --audit 200; } &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

# build_cell <cell>: N-7's build_cell (256 shards)
build_cell() {
  local C=$1 L=$LOGS/$1.build.log
  { echo "== kernel $(ksha)"
    echo "== stage $(date '+%F %T')"
    python -u scripts/n1_arms.py stage "$C" &&
    { echo "== pool $(date '+%F %T')"
      SHIP_ROOT=$N1_ROOT python -u scripts/m0b_pool.py "$C" u1 --k 4 --lanes 3 --window 1500 --layers 1 --pipe-lanes 1 \
        --shards 256 --parallel 16; } &&
    { echo "== table $(date '+%F %T')"
      SHIP_ROOT=$N1_ROOT python -u scripts/m0b_table.py "$C" u1 v1 --shards 256 --parallel 16 --audit 200 --split-groups 16; } &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

# measure_cell <cell>: M-0b's methods, then N-7's measure_cell with ceil --b-bk (the generators start at the frozen BK)
measure_cell() {
  local C=$1 L=$LOGS/$1.measure.log
  idle "$C"
  { echo "== kernel $(ksha)"
    echo "== methods $(date '+%F %T')"
    SHIP_ROOT=$M0B_ROOT python -u scripts/m0b_run.py methods "$C" l2 n1 m1 &&
    { echo "== check $(date '+%F %T')"
      python -u scripts/n1_arms.py check "$C" u1 v1; } &&
    { echo "== ceil $(date '+%F %T')"
      python -u scripts/n1_arms.py ceil "$C" u1 v1 --tl 600 --workers 8 --seed 1 --b-bk; } &&
    { echo "== tgen $(date '+%F %T')"
      python -u scripts/n1_arms.py tgen "$C" u1 v1 --tl 600 --workers 8 --det 30 --rounds 6 --seed 1; } &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

# tool_cell <log step> <tool> <tool args...> <cell> [args]: one step of a tool on one cell
tool_cell() {
  local S=$1 T=$2 TS=$3 C=$4 L=$LOGS/$4.$1.log
  shift 4
  { echo "== $T $(src "$T.py")"
    echo "== $S $(date '+%F %T')"
    python -u "scripts/$T.py" $TS "$C" "$@" &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

serial() {
  local S=$1 FN=$2 C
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

parallel() {
  local S=$1 J=$2 FN=$3 todo=() bad=0 C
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

need() { for C in $($LIST); do [ "$(state "$LOGS/$C.$1.log")" = done ] || { echo "$C: no $1"; exit 1; }; done; }

# once_log <step> <command...>: a step that is not per cell -> $LOGS/<step>.log
once_log() {
  local S=$1 L=$LOGS/$1.log
  shift
  case $(state "$L") in
    done) echo "$S before"; return 0 ;;
    other) echo "$L is there and not done: look at it first"; exit 1 ;;
  esac
  { echo "== $SRCS"
    echo "== $S $(date '+%F %T')"
    "$@" && echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
  echo "$S $(tail -1 "$L")"
  [ "$(state "$L")" = done ] || exit 1
}

# once <file> <command...>: one JSON line into file (refuses an existing one); the exit code is kept
once() {
  local P=$1 out rc
  shift
  [ -e "$P" ] && { echo "exists: $P"; exit 1; }
  out=$("$@"); rc=$?
  printf '%s\n' "$out" > "$P" && cat "$P"
  return $rc
}

pairs() { tool_cell pairs n8_learn pairs "$1"; }
devmake() { tool_cell devmake n8_learn make "$1"; }
devread() { idle "$1"; tool_cell devread n8_learn read "$1" --tl 600 --workers 8 --seed 1; }
n2make() { tool_cell n2make n2_gen make "$1"; }
n3make() { tool_cell n3make n3_geo make "$1"; }
n3check() { tool_cell n3check n3_geo check "$1"; }
n2read() { idle "$1"; tool_cell n2read n2_gen read "$1" --tl 600 --workers 8 --seed 1; }
n3read() { idle "$1"; tool_cell n3read n3_geo read "$1" --tl 600 --workers 8 --seed 1; }
lmake() { tool_cell lmake n8_learn make "$1"; }
lread() { idle "$1"; tool_cell lread n8_learn read "$1" --tl 600 --workers 8 --seed 1; }
oldmake() { tool_cell oldmake n8_learn "old make" "$1"; }
oldread() { idle "$1"; tool_cell oldread n8_learn "old read" "$1" --tl 600 --workers 8 --seed 1; }
train_both() { python -u scripts/n8_train.py loco && python -u scripts/n8_learn.py loco; }
ready() { [ -e "$LOGS/ready.json" ] && python -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['ready'] else 1)" "$LOGS/ready.json" ||
  { echo "not ready: $LOGS/ready.json"; exit 1; }; }
# repeat_one <log step> <tool> <tool step>: the prototype cell's make again (the tools write *.repeat.* and exit 1 when it differs)
repeat_one() {
  local L=$LOGS/$PROTO.$1.log
  [ -e "$L" ] && { echo "exists: $L"; exit 1; }
  tool_cell "$1" "$2" "$3" "$PROTO"
  echo "$PROTO $1 $(tail -1 "$L")"
  [ "$(state "$L")" = done ] || exit 1
}

case $1 in
  pairs) dev_roots; parallel pairs "${2:-2}" pairs ;;
  train) dev_roots; need pairs; once_log dev.train train_both ;;
  final) dev_roots; [ "$(state "$LOGS/dev.train.log")" = done ] || { echo "no train"; exit 1; }
         once_log dev.final python -u scripts/n8_train.py final ;;
  devmake) dev_roots; [ "$(state "$LOGS/dev.train.log")" = done ] || { echo "no train"; exit 1; }; parallel devmake "${2:-2}" devmake ;;
  devread) dev_roots; need devmake; serial devread devread ;;
  goff) dev_roots; need devread; [ "$(state "$LOGS/dev.final.log")" = done ] || { echo "no final"; exit 1; }
        once "$LOGS/goff.json" python -u scripts/n8_learn.py goff ;;
  m0b) [ -e "$LOGS/goff.json" ] || { echo "no goff yet: the fresh cells are built after it"; exit 1; }
       python -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['pass'] else 1)" "$LOGS/goff.json" ||
         { echo "G-off did not pass: no fresh cells (order §3)"; exit 1; }
       fresh_roots; serial m0b m0b_cell ;;
  build) fresh_roots; need m0b; serial build build_cell ;;
  measure) fresh_roots; need build; serial measure measure_cell ;;
  n2make) fresh_roots; need measure; parallel n2make "${2:-5}" n2make ;;
  n3make) fresh_roots; need n2make; parallel n3make "${2:-5}" n3make ;;
  n3check) fresh_roots; need measure; parallel n3check "${2:-5}" n3check ;;
  repeatA) fresh_roots; need n3make; repeat_one n2repeat n2_gen repeat; repeat_one n3repeat n3_geo repeat ;;
  n2read) fresh_roots; need n2make; serial n2read n2read ;;
  n3read) fresh_roots; need n3make; serial n3read n3read ;;
  gates) fresh_roots; need n2read; need n3read; need n3check
    once "$LOGS/gate.n1.json" python -u scripts/n1_arms.py gate u1 $(cells) || exit 1
    once "$LOGS/gate.n2.json" python -u scripts/n2_gen.py gate $(cells) || exit 1
    once "$LOGS/gate.n3.json" python -u scripts/n3_geo.py gate $(cells) || exit 1
    once "$LOGS/ready.json" python -u scripts/n8_learn.py ready "$LOGS/gate.n1.json" "$LOGS/gate.n3.json" ;;
  make) fresh_roots; ready; parallel lmake "${2:-5}" lmake ;;
  repeatB) fresh_roots; need lmake; repeat_one lrepeat n8_learn repeat ;;
  read) fresh_roots; need lmake; serial lread lread ;;
  gate) fresh_roots; need lread; once "$LOGS/gate.n8.json" python -u scripts/n8_learn.py gate ;;
  old) fresh_roots; [ -e "$LOGS/gate.n8.json" ] || { echo "no gate yet: N-4's model is read after it"; exit 1; }
       parallel oldmake "${2:-5}" oldmake ;;
  oldread) fresh_roots; need oldmake; serial oldread oldread ;;
  oldgate) fresh_roots; need oldread; once "$LOGS/gate.old.json" python -u scripts/n8_learn.py oldgate ;;
  verify) fresh_roots
    L=$LOGS/$PROTO.verify.log
    [ -e "$L" ] && { echo "exists: $L"; exit 1; }
    need lread; busy && { echo "another python or a kernel is running: not verifying"; exit 1; }
    tool_cell verify n8_learn verify "$PROTO"
    tail -2 "$L" | cut -c1-400 ;;
  *) sed -n '2,22p' "$0"; exit 1 ;;
esac
