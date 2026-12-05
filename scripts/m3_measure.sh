#!/bin/bash
# M-3a official runs (docs/orders/m3a-lns-order.md §9), one stage at a time, on an idle machine, one process at a time.
#   bash scripts/m3_measure.sh check                    the idle-machine and cell-integrity checks (D1, D2)
#   bash scripts/m3_measure.sh base                     the eleven baselines and BK on the eight fresh cells of seed 10 (m0b_run.py methods, name m1)
#   bash scripts/m3_measure.sh tune <scale>             the tuning grid on the spent cells of a scale (100, 250, 500) -> build/m3-tune/<scale>.jsonl
#   bash scripts/m3_measure.sh read <scale>             the frozen configuration (rl/data/m3a/config.json) on the fresh cells of 250 or 500 runs, and
#                                                       on the 100-run validation cells (name m3a, files under build/m3-reads)
#   bash scripts/m3_measure.sh bk2                      CP-SAT with 8 workers hinted with the LNS runs, on the fresh cells whose BK is not proved
#   bash scripts/m3_measure.sh verify <cell>...         the kernel's AssignCheck on the LNS assignments of fresh cells (build/m3)
#   bash scripts/m3_measure.sh gate                     G1b restated with LNS (build/m3-reads/g1bp.fresh.json, build/m3-reads/g1bp.val100.json)
# Every timed stage refuses to start while a kernel process or another measurement is running. Nothing is overwritten (the tools refuse).
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
LOGS=build/m3-logs
TUNE=build/m3-tune
READS=build/m3-reads
mkdir -p "$LOGS" "$TUNE" "$READS"
FAMS="f1 f2 f3 f4 f5"
CONFIG=rl/data/m3a/config.json

fresh_cells() { for F in $FAMS; do echo build/m3:$F-n250-s10; done; for F in f1 f3 f5; do echo build/m3:$F-n500-s10; done; }
cells_of() {
  case $1 in
    100) for F in $FAMS; do for S in 0 1 2; do echo build/as1:$F-n100-s$S; done; done ;;
    250) for F in $FAMS; do echo build/m0b:$F-n250-s9; done ;;
    500) for F in f1 f3 f5; do echo build/m0b:$F-n500-s9; done ;;
    f250) for F in $FAMS; do echo build/m3:$F-n250-s10; done ;;
    f500) for F in f1 f3 f5; do echo build/m3:$F-n500-s10; done ;;
    v100) for F in $FAMS; do for S in 6 7; do echo build/as1:$F-n100-s$S; done; done ;;
  esac
}
idle() {
  tasklist | grep -qi "obrussa-kernel.exe" && { echo "a kernel process is running: not measuring"; exit 1; }
  tasklist | grep -qi "python.exe" && { echo "a python process is running: not measuring"; exit 1; }
  return 0
}
cfg() { python -c "import json,sys; c=json.load(open('$CONFIG'))['$1']; print(c['mode'], c['k'])"; }

case $1 in
  check)
    idle
    for C in $(fresh_cells); do
      R=${C%%:*}; N=${C##*:}
      tail -n 1 "$LOGS/$N.log" | grep -q "== done" || { echo "cell $N is not done"; exit 1; }
      grep -c "^WARN" "$LOGS/$N.log" | grep -qx 0 || { echo "cell $N has WARN lines"; exit 1; }
    done
    echo "fresh cells done: $(fresh_cells | wc -l)"
    python -u scripts/m3_run.py check $(fresh_cells) ;;
  base)
    idle
    for C in $(fresh_cells); do
      R=${C%%:*}; N=${C##*:}
      SHIP_ROOT=$R python -u scripts/m0b_run.py methods "$N" l2 n1 m1 > "$LOGS/run-$N.log" 2>&1
      tail -n 1 "$LOGS/run-$N.log"
    done ;;
  tune)
    idle
    case $2 in
      100) KS=20,30,45 ;; 250) KS=30,45,70 ;; 500) KS=40,60,90 ;;
      *) sed -n 2,12p "$0"; exit 2 ;;
    esac
    ARGS=$(for C in $(cells_of $2); do echo -n "$C "; done)
    python -u scripts/m3_run.py tune "$TUNE/$2.jsonl" $ARGS --modes rand,mix,blk --ks $KS --seeds 1,2 > "$LOGS/tune-$2.log" 2>&1
    python -u scripts/m3_run.py select "$TUNE/$2.jsonl" | tee "$TUNE/$2.select.txt" ;;
  read)
    idle
    read MODE K <<< "$(cfg $2)"
    case $2 in
      100) CELLS=$(cells_of v100); LONG=0; REP=1 ;;
      250) CELLS=$(cells_of f250); LONG=10; REP=3 ;;
      500) CELLS=$(cells_of f500); LONG=10; REP=3 ;;
      *) sed -n 2,12p "$0"; exit 2 ;;
    esac
    for C in $CELLS; do
      R=${C%%:*}; N=${C##*:}
      python -u scripts/m3_run.py read "$R" "$N" m3a --mode "$MODE" --k "$K" --repeats $REP --long $LONG --out "$READS" > "$LOGS/read-$N.log" 2>&1
      tail -n 4 "$LOGS/read-$N.log"
    done ;;
  bk2)
    idle
    for C in $(cells_of f250) $(cells_of f500); do
      R=${C%%:*}; N=${C##*:}
      P=$(python -c "import json; r=json.load(open('$R/$N/m0b.m1.json')); print(int(r['bk']['proved_optimal'])); ")
      if [ "$P" = 1 ]; then echo "$N: BK proved, no second CP-SAT"; continue; fi
      T=$(python -c "import json; r=json.load(open('$R/$N/m0b.m1.json')); print(int(max(60, 2.0*r['runs'])))")
      python -u scripts/m3_run.py bk2 "$R" "$N" m3a --time "$T" --out "$READS" > "$LOGS/bk2-$N.log" 2>&1
      tail -n 1 "$LOGS/bk2-$N.log"
    done ;;
  verify)
    idle
    shift
    for N in "$@"; do
      SHIP_ROOT=build/m3 python -u scripts/m3_run.py verify build/m3 "$N" m3a --out "$READS" > "$LOGS/verify-$N.log" 2>&1
      tail -n 1 "$LOGS/verify-$N.log"
    done ;;
  gate)
    python -u scripts/m3_run.py gate "$READS/g1bp.fresh.json" --set fresh build/m3 m1 "$READS" m3a | tee "$LOGS/gate-fresh.txt"
    python -u scripts/m3_run.py gate "$READS/g1bp.val100.json" --set val100 build/as1 a1 "$READS" m3a | tee "$LOGS/gate-val100.txt" ;;
  *) sed -n 2,12p "$0"; exit 2 ;;
esac
