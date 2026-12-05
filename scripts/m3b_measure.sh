#!/bin/bash
# M-3b official runs (docs/orders/m3b-ladder-order.md §9), one stage at a time. The timed stages (read, verify) refuse to start while a
# kernel process or another python process is running; logs and tune may run beside the cell build (the order's §1.5).
#   bash scripts/m3b_measure.sh check            the idle-machine and cell-integrity checks of the six fresh cells (D1, D3)
#   bash scripts/m3b_measure.sh d2               D2: the fast sub-model gives the old sub-model's solutions on the six spent cells (speed >= x1.8)
#   bash scripts/m3b_measure.sh logs             the training logs: B1, k 60, six spent cells x seeds 11-34 (four processes) -> build/m3b-samples
#   bash scripts/m3b_measure.sh prep             the trainer's data from the logs (ds.<cell>.npz, prep.json; exit 3 = stop S9)
#   bash scripts/m3b_measure.sh cv               the trainer's cross-validation (GPU): grid d 16/32 x T 1/2, 30 epochs, one cell left out -> build/m3b-samples/cv.json
#   bash scripts/m3b_measure.sh cvselect         the pre-registered pick from that table -> build/m3b-samples/cv.select.json
#   bash scripts/m3b_measure.sh final <d> <T> <epochs>   the pick trained on all six cells -> build/m3b-samples/ls-final.json (the freeze commit renames it to its model id)
#   bash scripts/m3b_measure.sh tune             B2 on the spent cells (k 60, 90 x N 8, 32, 128, 512 x seeds 1, 2) -> build/m3b-tune/b2.jsonl
#   bash scripts/m3b_measure.sh read             the frozen configuration (rl/data/m3b) on the six fresh cells, one read per cell -> build/m3b-reads
#   bash scripts/m3b_measure.sh gate             G3b'' and the ladder -> build/m3b-reads/g3bpp.json
#   bash scripts/m3b_measure.sh verify <cell>    the kernel's AssignCheck on the B2 and L assignments of one fresh cell (seed 1)
# Nothing is overwritten (the tools refuse).
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
LOGS=build/m3b-logs
TUNE=build/m3b-tune
READS=build/m3b-reads
SAMPLES=build/m3b-samples
DS="$SAMPLES/ds.f1-n500-s9.npz $SAMPLES/ds.f3-n500-s9.npz $SAMPLES/ds.f5-n500-s9.npz $SAMPLES/ds.f1-n500-s10.npz $SAMPLES/ds.f3-n500-s10.npz $SAMPLES/ds.f5-n500-s10.npz"
mkdir -p "$LOGS" "$TUNE" "$READS" "$SAMPLES"

spent_cells() { for F in f1 f3 f5; do echo build/m0b:$F-n500-s9; done; for F in f1 f3 f5; do echo build/m3:$F-n500-s10; done; }
fresh_cells() { for S in 8 11; do for F in f1 f3 f5; do echo build/m3b:$F-n500-s$S; done; done; }
idle() {
  tasklist | grep -qi "obrussa-kernel.exe" && { echo "a kernel process is running: not measuring"; exit 1; }
  tasklist | grep -qi "python.exe" && { echo "a python process is running: not measuring"; exit 1; }
  return 0
}

case $1 in
  check)
    idle
    for C in $(fresh_cells); do
      N=${C##*:}
      tail -n 1 "$LOGS/$N.log" | grep -q "== done" || { echo "cell $N is not done"; exit 1; }
      ! grep -q "^WARN" "$LOGS/$N.log" || { echo "cell $N has WARN lines"; exit 1; }
    done
    echo "fresh cells done: $(fresh_cells | wc -l)"
    python -u scripts/m3b_run.py check $(fresh_cells) ;;
  d2)
    python -u scripts/m3b_run.py d2 "$LOGS/d2.json" $(spent_cells) 2>&1 | tee "$LOGS/d2.log" ;;
  logs)
    python -u scripts/m3b_run.py logs $(spent_cells) --seeds 11-34 --parallel 4 --out "$SAMPLES" 2>&1 | tee "$LOGS/logs.log" ;;
  prep)
    python -u scripts/m3b_run.py prep $(spent_cells) --samples "$SAMPLES" --seeds 11-34 2>&1 | tee "$LOGS/prep.log" ;;
  cv)
    python -u rl/ls_train.py cv --data $DS --out "$SAMPLES/cv.json" --grid 16:1,16:2,32:1,32:2 --epochs 30 2>&1 | tee "$LOGS/cv.log" ;;
  cvselect)
    python -u scripts/m3b_run.py cvselect "$SAMPLES/cv.json" --out "$SAMPLES/cv.select.json" 2>&1 | tee "$LOGS/cvselect.txt" ;;
  final)
    D=${2:?d}; T=${3:?T}; E=${4:?epochs}
    python -u rl/ls_train.py final --data $DS --d "$D" --T "$T" --epochs "$E" --out "$SAMPLES/ls-final.json" --log "$SAMPLES/ls-final.log.json" 2>&1 | tee "$LOGS/final.log" ;;
  tune)
    python -u scripts/m3b_run.py tune "$TUNE/b2.jsonl" $(spent_cells) --ks 60,90 --ns 8,32,128,512 --seeds 1,2 > "$LOGS/tune.log" 2>&1
    python -u scripts/m3b_run.py select "$TUNE/b2.jsonl" | tee "$TUNE/b2.select.txt" ;;
  read)
    idle
    for C in $(fresh_cells); do
      R=${C%%:*}; N=${C##*:}
      python -u scripts/m3b_run.py read "$R" "$N" m3b --out "$READS" > "$LOGS/read-$N.log" 2>&1
      tail -n 6 "$LOGS/read-$N.log"
    done ;;
  gate)
    python -u scripts/m3b_run.py gate "$READS/g3bpp.json" --root build/m3b --reads "$READS" --name m3b | tee "$LOGS/gate.txt" ;;
  verify)
    idle
    shift
    for N in "$@"; do
      SHIP_ROOT=build/m3b python -u scripts/m3b_run.py verify build/m3b "$N" m3b --out "$READS" > "$LOGS/verify-$N.log" 2>&1
      tail -n 1 "$LOGS/verify-$N.log"
    done ;;
  *) sed -n 2,18p "$0"; exit 2 ;;
esac
