#!/bin/bash
# M-3d stage runner (docs/orders/m3d-screen-order.md section 9). One stage at a time; the tools refuse to overwrite.
#   bash scripts/m3d_measure.sh replay        step 4: the replay of the twelve spent 500-run cells, four processes of three cells -> build/m3d-groups
#   bash scripts/m3d_measure.sh manifest      the manifest of build/m3d-groups (refuses an existing build/m3d-groups.manifest.json)
#   bash scripts/m3d_measure.sh determinism   D2: the same states replayed again on three cells (no sub-solves)
#   bash scripts/m3d_measure.sh select        D4/D5: the leave-one-out table, the costs, G-off, the final H3 -> build/m3d-reads/goff.json + build/m3d/h3-final.json
#   bash scripts/m3d_measure.sh freeze        rl/data/m3d from goff.json (refused unless a gate passed); commit it before any read
#   bash scripts/m3d_measure.sh check         D3: the twelve judging cells are done and intact (no kernel or python process may run)
#   bash scripts/m3d_measure.sh read          the frozen configuration on the twelve judging cells, one read per cell -> build/m3d-reads
#   bash scripts/m3d_measure.sh gate          G3d, G3e and the report items -> build/m3d-reads/g3d.json
#   SHIP_ROOT=build/m3c bash scripts/m3d_measure.sh verify <cell>     the kernel's AssignCheck on the arms' assignments of one judging cell (seed 1)
# A cell file that exists stops that process (the tool refuses). Logs: build/m3d-logs/<stage>.<n>.log.
# The timed stages (read, verify) refuse to start while a kernel process or another python process is running.
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=build/m3d-groups
GROUPS_DIR=build/m3c-groups
LOGS=build/m3d-logs
READS=build/m3d-reads
WEIGHTS=build/m3d/h3-final.json
FROZEN=rl/data/m3d
mkdir -p "$LOGS" "$READS" build/m3d

judging_cells() { for S in 12 13 14 15; do for F in f1 f3 f5; do echo build/m3c:$F-n500-s$S; done; done; }
idle() {
  tasklist | grep -qi "obrussa-kernel.exe" && { echo "a kernel process is running: not measuring"; exit 1; }
  tasklist | grep -qi "python.exe" && { echo "a python process is running: not measuring"; exit 1; }
  return 0
}

case $1 in
  replay)
    python -u scripts/m3d_groups.py replay $OUT $GROUPS_DIR build/m0b:f1-n500-s9 build/m0b:f3-n500-s9 build/m0b:f5-n500-s9 > $LOGS/replay.1.log 2>&1 &
    python -u scripts/m3d_groups.py replay $OUT $GROUPS_DIR build/m3:f1-n500-s10 build/m3:f3-n500-s10 build/m3:f5-n500-s10 > $LOGS/replay.2.log 2>&1 &
    python -u scripts/m3d_groups.py replay $OUT $GROUPS_DIR build/m3b:f1-n500-s8 build/m3b:f3-n500-s8 build/m3b:f5-n500-s8 > $LOGS/replay.3.log 2>&1 &
    python -u scripts/m3d_groups.py replay $OUT $GROUPS_DIR build/m3b:f1-n500-s11 build/m3b:f3-n500-s11 build/m3b:f5-n500-s11 > $LOGS/replay.4.log 2>&1 &
    wait
    echo "replay done $(date +%T)" > $LOGS/replay.done
    ;;
  manifest) python scripts/m3d_groups.py manifest $OUT build/m3d-groups.manifest.json ;;
  determinism)
    for x in build/m0b:f1-n500-s9 build/m3:f3-n500-s10 build/m3b:f5-n500-s11; do
      python -u scripts/m3d_groups.py determinism $OUT $GROUPS_DIR $x --only-t 40,200 || exit 1
    done
    ;;
  select)
    python -u scripts/m3d_run.py select --groups $OUT --manifest build/m3d-groups.manifest.json --out "$READS/goff.json" --weights-out "$WEIGHTS" 2>&1 | tee "$LOGS/select.log" ;;
  freeze)
    python -u scripts/m3d_run.py freeze --goff "$READS/goff.json" --h3 "$WEIGHTS" --manifest build/m3d-groups.manifest.json --out "$FROZEN" ;;
  check)
    idle
    for C in $(judging_cells); do
      N=${C##*:}
      tail -n 1 "build/m3c-logs/$N.log" | grep -q "== done" || { echo "cell $N is not done"; exit 1; }
      ! grep -q "^WARN" "build/m3c-logs/$N.log" || { echo "cell $N has WARN lines"; exit 1; }
    done
    echo "judging cells done: $(judging_cells | wc -l)"
    python -u scripts/m3d_run.py check $(judging_cells) ;;
  read)
    idle
    for C in $(judging_cells); do
      R=${C%%:*}; N=${C##*:}
      python -u scripts/m3d_run.py read "$R" "$N" m3d --out "$READS" > "$LOGS/read-$N.log" 2>&1
      tail -n 6 "$LOGS/read-$N.log"
    done ;;
  gate)
    python -u scripts/m3d_run.py gate "$READS/g3d.json" --root build/m3c --reads "$READS" --name m3d | tee "$LOGS/gate.txt" ;;
  verify)
    idle
    shift
    for N in "$@"; do
      python -u scripts/m3d_run.py verify build/m3c "$N" m3d --out "$READS" --gate "$READS/g3d.json" > "$LOGS/verify-$N.log" 2>&1
      tail -n 1 "$LOGS/verify-$N.log"
    done ;;
  *) sed -n 2,14p "$0"; exit 2 ;;
esac
