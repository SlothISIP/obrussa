#!/bin/bash
# RV (docs/orders/rv-scale500-order.md §2): N-1's union pool u1 and table v1 of M-0b's three open 500-run dev cells, with
# N-7's tools, arguments and kernel copy unchanged, then N-1's check and ceiling.
#   bash scripts/rv_ladder.sh build     stage, pool and table of every cell, one after the other: f1, f5, f3
#   bash scripts/rv_ladder.sh measure   check and ceil of every cell, one after the other, on an idle machine
#   bash scripts/rv_ladder.sh status    the last line of every cell's logs
# Nothing is overwritten: a step skips a cell whose log ends in "== done" and stops at a cell whose log is there without it
# (a failed or killed step: look at it first). After every cell the build checks S1 (n_timeout 0, audit failures 0, a
# candidate for every run) and before every cell S2 (the first cell took at most 32 h) and S3 (the build so far took at
# most 130 h); it stops when one fails. Roots under $RV_BASE (default build/rv), logs in $RV_LOGS (default build/rv-logs),
# build/m0b is read only.
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
B=${RV_BASE:-build/rv}
export M0B_ROOT=build/m0b N1_ROOT=$B/n1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
LOGS=${RV_LOGS:-build/rv-logs}
KERNEL_SHA=08db094d267c9d71
CELLS="f1-n500-s9 f5-n500-s9 f3-n500-s9"
FIRST=f1-n500-s9
S2_H=32
S3_H=130
ksha() { [ -n "$OBRUSSA_KERNEL_EXE" ] && [ -f "$OBRUSSA_KERNEL_EXE" ] && sha256sum < "$OBRUSSA_KERNEL_EXE" | cut -c1-16 || echo none; }
src() { [ -f "scripts/$1" ] && sha256sum < "scripts/$1" | cut -c1-16 || echo none; }
SRCS="m0b_pool $(src m0b_pool.py) m0b_table $(src m0b_table.py) m0b_run $(src m0b_run.py) n1_arms $(src n1_arms.py) ship_run $(src ship_run.py)"
case $1 in
  build|measure)
    [ "$(ksha)" = "$KERNEL_SHA" ] || { echo "OBRUSSA_KERNEL_EXE is not the copy of the kernel $KERNEL_SHA"; exit 1; }
    [ -z "$(git status --porcelain)" ] || { echo "the tree is not clean"; exit 1; } ;;
esac
PYV=$(python -c 'import sys, numpy, ortools, scipy; print(sys.executable, numpy.__version__, ortools.__version__, scipy.__version__)') ||
  { echo "the python on PATH ($(command -v python)) has no numpy, ortools or scipy"; exit 1; }
echo "== $1 $(date '+%F %T') head $(git rev-parse --short HEAD) kernel $(ksha) python $PYV $SRCS"

# state <log>: absent, done (its last line is "== done ...") or other
state() {
  [ -e "$1" ] || { echo absent; return; }
  tail -1 "$1" | grep -q '^== done' && echo done || echo other
}

# busy: another python or a kernel is running
busy() { tasklist 2>/dev/null | grep -qiE "^(python|obrussa-kernel)"; }

# secs <log>: seconds from its "== stage" line to its "== done" line (their last field is an epoch)
secs() { awk '/^== stage /{s=$NF} /^== done /{d=$NF} END{if (s != "" && d != "") print d - s}' "$1"; }

# build_cell <cell>: N-1's build_cell with N-7's arguments (256 shards, 16 in parallel)
build_cell() {
  local C=$1 L=$LOGS/$1.build.log
  { echo "== head $(git rev-parse HEAD) kernel $(ksha) $SRCS"
    echo "== stage $(date '+%F %T') $(date +%s)"
    python -u scripts/n1_arms.py stage "$C" &&
    { echo "== pool $(date '+%F %T') $(date +%s)"
      SHIP_ROOT=$N1_ROOT python -u scripts/m0b_pool.py "$C" u1 --k 4 --lanes 3 --window 1500 --layers 1 --pipe-lanes 1 \
        --shards 256 --parallel 16; } &&
    { echo "== table $(date '+%F %T') $(date +%s)"
      SHIP_ROOT=$N1_ROOT python -u scripts/m0b_table.py "$C" u1 v1 --shards 256 --parallel 16 --audit 200 --split-groups 16; } &&
    echo "== done $(date '+%F %T') $(date +%s)" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

# s1 <cell>: the S1 checks of a built cell (prints one JSON line, fails when one does not hold)
s1() {
  python - "$N1_ROOT/$1" <<'EOF'
import json, sys
d = sys.argv[1]
p = json.load(open(d + "/pool.u1.json", encoding="utf-8"))
t = json.load(open(d + "/table.v1.json", encoding="utf-8"))
runs = len(p["pairs"])
covered = len({c["pair"] for c in p["cands"]})
a = t["audit"]
out = {"runs": runs, "covered": covered, "cands": len(p["cands"]), "rows": t["rows"], "n_timeout": t["n_timeout"],
       "audit": [a["asked"], a["n_fail"], a["n_timeout"]]}
print(json.dumps(out))
sys.exit(0 if covered == runs and t["n_timeout"] == 0 and a["n_fail"] == 0 and a["n_timeout"] == 0 else 1)
EOF
}

build_all() {
  local start=$LOGS/build.start C now t0 f1s
  mkdir -p "$LOGS" "$N1_ROOT"
  [ -e "$start" ] || date +%s > "$start"
  for C in $CELLS; do
    case $(state "$LOGS/$C.build.log") in
      done) echo "$C: build before"; continue ;;
      other) echo "$LOGS/$C.build.log is there and not done: look at it first"; exit 1 ;;
    esac
    now=$(date +%s); t0=$(cat "$start")
    if [ $((now - t0)) -gt $((S3_H * 3600)) ]; then
      echo "S3: the build has taken $((now - t0)) s, more than $S3_H h: not starting $C"; exit 3
    fi
    if [ "$C" != "$FIRST" ]; then
      f1s=$(secs "$LOGS/$FIRST.build.log")
      if [ -z "$f1s" ] || [ "$f1s" -gt $((S2_H * 3600)) ]; then
        echo "S2: $FIRST took ${f1s:-?} s, more than $S2_H h: not starting $C"; exit 2
      fi
    fi
    build_cell "$C"
    echo "$C $(tail -1 "$LOGS/$C.build.log") $(secs "$LOGS/$C.build.log") s"
    [ "$(state "$LOGS/$C.build.log")" = done ] || exit 1
    s1 "$C" > "$LOGS/$C.s1.json" || { echo "S1: $C $(cat "$LOGS/$C.s1.json")"; exit 4; }
    echo "$C s1 $(cat "$LOGS/$C.s1.json")"
  done
  echo "build done $(date '+%F %T')" >> "$LOGS/build.done"
}

measure_cell() {
  local C=$1 L=$LOGS/$1.measure.log
  { echo "== head $(git rev-parse HEAD) $SRCS"
    echo "== check $(date '+%F %T') $(date +%s)"
    python -u scripts/n1_arms.py check "$C" u1 v1 &&
    { echo "== ceil $(date '+%F %T') $(date +%s)"
      python -u scripts/n1_arms.py ceil "$C" u1 v1 --tl 600 --workers 8 --seed 1; } &&
    echo "== done $(date '+%F %T') $(date +%s)" || echo "== FAILED $(date '+%F %T')"; } > "$L" 2>&1
}

measure_all() {
  local C
  for C in $CELLS; do
    [ "$(state "$LOGS/$C.build.log")" = done ] || { echo "$C is not built"; exit 1; }
  done
  for C in $CELLS; do
    case $(state "$LOGS/$C.measure.log") in
      done) echo "$C: measure before"; continue ;;
      other) echo "$LOGS/$C.measure.log is there and not done: look at it first"; exit 1 ;;
    esac
    busy && { echo "another python or a kernel is running: not measuring $C"; exit 1; }
    measure_cell "$C"
    echo "$C $(tail -1 "$LOGS/$C.measure.log")"
    [ "$(state "$LOGS/$C.measure.log")" = done ] || exit 1
  done
  echo "measure done $(date '+%F %T')" >> "$LOGS/measure.done"
}

case $1 in
  build) build_all ;;
  measure) measure_all ;;
  status) for C in $CELLS; do for S in build measure; do
            [ -e "$LOGS/$C.$S.log" ] && echo "$C $S: $(grep '^== ' "$LOGS/$C.$S.log" | tail -1)"; done; done ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
