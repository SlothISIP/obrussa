#!/bin/bash
# N-6 official measurement (docs/orders/n6-demand-order.md §3): N-4's learned generator (OM-L, the frozen pair-verdict model
# pq-d246dac3f9fb9b33) makes on demand through scripts/n6_demand.py on the 22 opened 100-run cells (N-4's ten fresh cells
# from build/n4, N-5's twelve held-out cells from build/n5; both read only), then the demo cell f1-n100-s23 is built fresh
# and made, read, verified, realized and checked with the kernel alone (no union pool).
#   bash scripts/n6_ladder.sh stage            per cell, one at a time: the scene files copied into $N6_ROOT/<cell>
#   bash scripts/n6_ladder.sh umake [J]        uL, uG (u1 mode, N-1's pool; J cells at a time, default 8)
#   bash scripts/n6_ladder.sh smake [J]        sL, sG (real mode, N-1's pool; J at a time, default 8)
#   bash scripts/n6_ladder.sh rmake            rL (real mode, the kernel builds what is made), one cell at a time, idle machine
#   bash scripts/n6_ladder.sh check            G-E and G-K per cell (a check that does not hold is done: the gate counts it)
#   bash scripts/n6_ladder.sh read             rL, sL, sG, pub, pubG at b_r per cell, one at a time, idle machine
#   bash scripts/n6_ladder.sh gate             G-E and G-K over the 22 cells and the report -> $N6_ROOT/gate.json
#   bash scripts/n6_ladder.sh dbuild           idle machine: the demo cell's M-0b cell (gen, pool l2, near table n1, methods m1)
#                                              in $N6_ROOT/m0b, as scripts/n4_ladder.sh's m0b and measure steps
#   bash scripts/n6_ladder.sh demo             idle machine: the demo cell's stage, rL's and rG's makes and reads (rG is
#                                              report only), then rL's verify, realize and the saved file's check (they open
#                                              the staged document, so they come after both makes), the demo's steps
#   bash scripts/n6_ladder.sh decide           the decision row -> $N6_ROOT/decision.json
# Nothing is overwritten: the tools refuse an existing output; a per-cell step skips a cell whose log ends in "== done" and
# stops at a cell whose log is there without it (a failed or killed step: look at it first); gate, dbuild, demo and decide
# refuse their log. A check, the gate, a verify, a realize, a saved file's check, the demo and decide end 1 when what they
# judge does not hold: that is done when they wrote their file. The roots are $N6_ROOT (default build/n6) and the logs
# $N6_LOGS (default build/n6-logs). The kernel is the copy in $OBRUSSA_KERNEL_EXE (rmake, dbuild and demo need it).
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
export N6_ROOT=${N6_ROOT:-build/n6}
LOGS=${N6_LOGS:-build/n6-logs}
mkdir -p "$LOGS" "$N6_ROOT"
DEMO=f1-n100-s23
READ_ARGS="--tl 600 --workers 8 --seed 1"
LIST=cells                                  # the cells serial, parallel and need go over
ksha() { [ -n "$OBRUSSA_KERNEL_EXE" ] && sha256sum < "$OBRUSSA_KERNEL_EXE" | cut -d" " -f1 || echo none; }   # from stdin
case $1 in
  rmake|dbuild|demo) [ -n "$OBRUSSA_KERNEL_EXE" ] && [ -f "$OBRUSSA_KERNEL_EXE" ] || { echo "set OBRUSSA_KERNEL_EXE to a copy of the kernel"; exit 1; } ;;
esac
PYV=$(python -c 'import sys, numpy, ortools, scipy, sklearn; print(sys.executable, numpy.__version__, ortools.__version__, scipy.__version__, sklearn.__version__)') ||
  { echo "the python on PATH ($(command -v python)) has no numpy, ortools, scipy or sklearn"; exit 1; }
src() { [ -f "scripts/$1" ] && sha256sum < "scripts/$1" | cut -c1-16 || echo none; }
SRCS="ship_run $(src ship_run.py) m0b_pool $(src m0b_pool.py) m0b_table $(src m0b_table.py) m0b_run $(src m0b_run.py)"
SRCS="$SRCS n1_arms $(src n1_arms.py) n2_gen $(src n2_gen.py) n3_geo $(src n3_geo.py) n4_learn $(src n4_learn.py)"
SRCS="$SRCS n5_heldout $(src n5_heldout.py) n6_demand $(src n6_demand.py) z_demo_realize $(src z_demo_realize.py)"
echo "== $1 $(date '+%F %T') kernel $(ksha) python $PYV $SRCS"

cells() {
  for S in 21 22; do for F in f1 f2 f3 f4 f5; do echo $F-n100-s$S; done; done
  for S in 100 101 102 103; do for F in f6 f7 f8; do echo $F-n100-s$S; done; done
}

# state <log>: absent, done (its last line is "== done ...") or other
state() {
  [ -e "$1" ] || { echo absent; return; }
  tail -1 "$1" | grep -q '^== done' && echo done || echo other
}

# busy: another python or a kernel is running (the kernel's verifier and the readings have wall limits)
busy() { tasklist 2>/dev/null | grep -qiE "^(python|obrussa-kernel)"; }

# committed <file...>: every file is tracked and as in HEAD (the measurement runs committed tools and the committed kernel)
committed() { git ls-files --error-unmatch "$@" >/dev/null 2>&1 && git diff --quiet HEAD -- "$@"; }
N6_FILES="scripts/n6_demand.py scripts/n6_ladder.sh scripts/n6_detach.ps1 scripts/n6_mutants.py tests/test_n6_demand.py"
N6_FILES="$N6_FILES docs/orders/n6-demand-order.md kernel/src/session.cpp tests/test_traynet.cpp"

# wrote <rc> <file>: the step ended 0, or 1 for what it judges not holding, and wrote its file
wrote() { [ "$1" -le 1 ] && [ -e "$2" ]; }

# runs_cell <log step> <cell> <tool step> "<args>" <run...>: n6_demand.py <tool step> <cell> <run> <args>, run by run
runs_cell() {
  local S=$1 C=$2 TS=$3 X=$4 L=$LOGS/$2.$1.log ok=1
  shift 4
  { echo "== kernel $(ksha) n6_demand $(src n6_demand.py) n4_learn $(src n4_learn.py)"
    for R in "$@"; do
      echo "== $TS $R $(date '+%F %T')"
      python -u scripts/n6_demand.py "$TS" "$C" "$R" $X || { ok=0; break; }
    done
    [ $ok = 1 ] && echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

# judged <log step> <file> <cmd...>: a step that ends 1 when what it judges does not hold (done when it wrote <file>, which
# must not be there before)
judged() {
  local S=$1 L=$LOGS/$1.log F=$2 rc
  shift 2
  { echo "== kernel $(ksha) n6_demand $(src n6_demand.py)"
    echo "== $S $(date '+%F %T')"
    if [ -e "$F" ]; then
      echo "exists: $F"; echo "== FAILED $(date '+%F %T')"
    else
      "$@"; rc=$?
      wrote $rc "$F" && echo "== done rc $rc $(date '+%F %T')" || echo "== FAILED rc $rc $(date '+%F %T')"
    fi; } > "$L" 2>&1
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

# once <log>: a step of one log refuses it
once() { [ -e "$1" ] && { echo "exists: $1"; exit 1; }; return 0; }

# stage_cell <cell>: n6_demand.py stage <cell> (no run)
stage_cell() {
  local C=$1 L=$LOGS/$1.stage.log
  { echo "== n6_demand $(src n6_demand.py)"
    echo "== stage $(date '+%F %T')"
    python -u scripts/n6_demand.py stage "$C" &&
    echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}
umake() { runs_cell umake "$1" make "" uL uG; }
smake() { runs_cell smake "$1" make "" sL sG; }
rmake() { idle "$1"; runs_cell rmake "$1" make "" rL; }
check() { judged "$1.check" "$N6_ROOT/$1/n6.check.json" python -u scripts/n6_demand.py check "$1"; }
read_() { idle "$1"; runs_cell read "$1" read "$READ_ARGS" rL sL sG pub pubG; }

# saved <file.obrussa>: the saved file opened by a fresh kernel, every run verified (z_demo_realize.py --check)
saved() {
  [ -e "$1.check.json" ] && { echo "exists: $1.check.json"; return 1; }
  python -u scripts/z_demo_realize.py --check "$1"; wrote $? "$1.check.json"
}

case $1 in
  stage) committed $N6_FILES || { echo "N-6's tools and kernel are not committed as in the tree"; exit 1; }
         serial stage stage_cell ;;
  umake) need stage; parallel umake "${2:-8}" umake ;;
  smake) need stage; parallel smake "${2:-8}" smake ;;
  rmake) need smake; serial rmake rmake ;;
  check) need umake; need smake; need rmake; serial check check ;;
  read) need check; serial read read_ ;;
  gate)
    L=$LOGS/gate.log
    once "$L"
    need read
    judged gate "$N6_ROOT/gate.json" python -u scripts/n6_demand.py gate
    echo "gate $(tail -1 "$L")"
    [ "$(state "$L")" = done ] || exit 1 ;;
  dbuild)
    L=$LOGS/dbuild.log
    once "$L"
    [ "$(state "$LOGS/gate.log")" = done ] || { echo "no gate yet: the demo cell is built after it"; exit 1; }
    committed $N6_FILES || { echo "N-6's tools and kernel are not committed as in the tree"; exit 1; }
    idle dbuild
    { echo "== kernel $(ksha)"
      echo "== gen $(date '+%F %T')"
      SHIP_ROOT=$N6_ROOT/m0b python -u scripts/ship_run.py gen "$DEMO" --family f1 --runs 100 --seed 23 &&
      { echo "== pool $(date '+%F %T')"
        SHIP_ROOT=$N6_ROOT/m0b python -u scripts/m0b_pool.py "$DEMO" l2 --k 4 --lanes 2 --window 1500 --shards 8 --parallel 8; } &&
      { echo "== table $(date '+%F %T')"
        SHIP_ROOT=$N6_ROOT/m0b python -u scripts/m0b_table.py "$DEMO" l2 n1 --shards 32 --parallel 8 --audit 200; } &&
      { echo "== methods $(date '+%F %T')"
        SHIP_ROOT=$N6_ROOT/m0b python -u scripts/m0b_run.py methods "$DEMO" l2 n1 m1; } &&
      echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
    echo "dbuild $(tail -1 "$L")"
    [ "$(state "$L")" = done ] || exit 1 ;;
  demo)
    L=$LOGS/demo.log
    once "$L"
    [ "$(state "$LOGS/dbuild.log")" = done ] || { echo "no dbuild yet: the demo cell is not built"; exit 1; }
    committed $N6_FILES || { echo "N-6's tools and kernel are not committed as in the tree"; exit 1; }
    idle demo
    DS=$N6_ROOT/demo/$DEMO.rL.obrussa
    { echo "== kernel $(ksha)"
      echo "== n6_demand $(src n6_demand.py) n4_learn $(src n4_learn.py) z_demo_realize $(src z_demo_realize.py)"
      echo "== stage $(date '+%F %T')"
      python -u scripts/n6_demand.py stage "$DEMO" &&
      { echo "== make rL $(date '+%F %T')"
        python -u scripts/n6_demand.py make "$DEMO" rL; } &&
      { echo "== make rG $(date '+%F %T')"
        python -u scripts/n6_demand.py make "$DEMO" rG; } &&
      { echo "== read rL $(date '+%F %T')"
        python -u scripts/n6_demand.py read "$DEMO" rL $READ_ARGS; } &&
      { echo "== read rG $(date '+%F %T')"
        python -u scripts/n6_demand.py read "$DEMO" rG $READ_ARGS; } &&
      { echo "== verify rL $(date '+%F %T')"
        python -u scripts/n6_demand.py verify "$DEMO" rL; wrote $? "$N6_ROOT/$DEMO/n6.verify.rL.json"; } &&
      { echo "== realize rL $(date '+%F %T')"
        python -u scripts/z_demo_realize.py "$N6_ROOT" "$DEMO" rL oml "$DS" --pool rL --recheck; wrote $? "$DS.json"; } &&
      { echo "== saved rL $(date '+%F %T')"
        saved "$DS"; } &&
      { echo "== demo rL $(date '+%F %T')"
        python -u scripts/n6_demand.py demo "$DEMO" rL; wrote $? "$N6_ROOT/$DEMO/demo.rL.json"; } &&
      echo "== done $(date '+%F %T')" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
    echo "demo $(tail -1 "$L")"
    [ "$(state "$L")" = done ] || exit 1 ;;
  decide)
    L=$LOGS/decide.log
    once "$L"
    [ "$(state "$LOGS/demo.log")" = done ] || { echo "no demo yet: the row needs it"; exit 1; }
    judged decide "$N6_ROOT/decision.json" python -u scripts/n6_demand.py decide
    echo "decide $(tail -1 "$L")"
    [ "$(state "$L")" = done ] || exit 1 ;;
  *) sed -n '2,23p' "$0"; exit 1 ;;
esac; exit     # on the line of esac: bash reads a script as it runs it, and an edit of this file under a step of hours
               # would otherwise be read past the old end when the step is over (N-4's m0b step of 2026-11-05)
