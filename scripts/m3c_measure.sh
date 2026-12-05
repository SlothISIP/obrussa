#!/bin/bash
# M-3c official runs (docs/orders/m3c-learning-order.md section 9), one stage at a time. The timed stages (read, verify) refuse to start while
# a kernel process or another python process is running; the data and training stages may run beside the cell build (section 5, D1).
#   bash scripts/m3c_measure.sh check             D3: the twelve fresh cells are done and intact (no kernel or python process may run)
#   bash scripts/m3c_measure.sh analyse           D2 report: the positives by band and the proxy gain of the references (build/m3c-groups)
#   bash scripts/m3c_measure.sh cv                the 6-fold grid L16c0 L16c1 L32c0 L32c1 H, 40 epochs (torch, GPU) -> build/m3c-train/cv.json + cv/
#   bash scripts/m3c_measure.sh select            the pre-registered pick and G-off (numpy) -> build/m3c-reads/goff.json
#   bash scripts/m3c_measure.sh bce               the comparison arm (pointwise loss, the chosen d and cp): its cv table, then its report
#   bash scripts/m3c_measure.sh final             H2 and the chosen L2 on all twelve cells, the best epochs of goff.json -> build/m3c-train/*-final.json
#   bash scripts/m3c_measure.sh parity            D4 c: torch against numpy on 200 random pairs for both final models (exit 3 above 1e-4)
#   bash scripts/m3c_measure.sh freeze            rl/data/m3c from the final models (refused unless G-off passed); commit it before any read
#   bash scripts/m3c_measure.sh read              the frozen configuration on the twelve fresh cells, one read per cell -> build/m3c-reads
#   bash scripts/m3c_measure.sh gate              G3c and the report items -> build/m3c-reads/g3c.json
#   bash scripts/m3c_measure.sh verify <cell>     the kernel's AssignCheck on the B2 and M assignments of one fresh cell (seed 1)
# Nothing is overwritten (the tools refuse).
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
LOGS=build/m3c-logs
TRAIN=build/m3c-train
READS=build/m3c-reads
GROUPS_DIR=build/m3c-groups
FROZEN=rl/data/m3c
mkdir -p "$LOGS" "$TRAIN" "$READS"

# the fixed cell order of the folds (section 4.3): m0b s9, m3 s10, m3b s8, m3b s11, each f1 f3 f5
group_files() { for R in m0b:9 m3:10 m3b:8 m3b:11; do for F in f1 f3 f5; do echo "$GROUPS_DIR/${R%%:*}.$F-n500-s${R##*:}.npz"; done; done; }
fresh_cells() { for S in 12 13 14 15; do for F in f1 f3 f5; do echo build/m3c:$F-n500-s$S; done; done; }
idle() {
  tasklist | grep -qi "obrussa-kernel.exe" && { echo "a kernel process is running: not measuring"; exit 1; }
  tasklist | grep -qi "python.exe" && { echo "a python process is running: not measuring"; exit 1; }
  return 0
}
goff() { python -X utf8 -c "import json,sys; g=json.load(open('$READS/goff.json')); print($1)"; }

case $1 in
  check)
    idle
    for C in $(fresh_cells); do
      N=${C##*:}
      tail -n 1 "$LOGS/$N.log" | grep -q "== done" || { echo "cell $N is not done"; exit 1; }
      ! grep -q "^WARN" "$LOGS/$N.log" || { echo "cell $N has WARN lines"; exit 1; }
    done
    echo "fresh cells done: $(fresh_cells | wc -l)"
    python -u scripts/m3c_run.py check $(fresh_cells) ;;
  analyse)
    python -u scripts/m3c_groups.py analyse "$GROUPS_DIR" 2>&1 | tee "$LOGS/analyse.log" ;;
  cv)
    python -u rl/ls2_train.py cv --data $(group_files) --out "$TRAIN/cv.json" --dir "$TRAIN/cv" --epochs 40 2>&1 | tee "$LOGS/cv.log" ;;
  select)
    python -u scripts/m3c_run.py select "$TRAIN/cv.json" --dir "$TRAIN/cv" --groups "$GROUPS_DIR" --out "$READS/goff.json" 2>&1 | tee "$LOGS/select.log" ;;
  bce)
    L2CFG=$(goff "g['l2_config']")
    CFG="B${L2CFG#L}"                                  # L16c1 -> B16c1: the same d and profile switch, the pointwise loss
    python -u rl/ls2_train.py cv --data $(group_files) --out "$TRAIN/cv-bce.json" --dir "$TRAIN/cv-bce" --configs "$CFG" --epochs 40 2>&1 | tee "$LOGS/cv-bce.log"
    python -u scripts/m3c_run.py bce "$TRAIN/cv-bce.json" --dir "$TRAIN/cv-bce" --groups "$GROUPS_DIR" --goff "$READS/goff.json" --out "$READS/bce.json" 2>&1 | tee "$LOGS/bce.log" ;;
  final)
    L2CFG=$(goff "g['l2_config']")
    E_H=$(goff "g['configs']['H']['best_epoch']")
    E_L=$(goff "g['configs'][g['l2_config']]['best_epoch']")
    echo "H2: config H, $E_H epochs; L2: config $L2CFG, $E_L epochs"
    python -u rl/ls2_train.py final --data $(group_files) --config H --epochs "$E_H" --out "$TRAIN/h2-final.json" --log "$TRAIN/h2-final.log.json" 2>&1 | tee "$LOGS/final-h2.log"
    python -u rl/ls2_train.py final --data $(group_files) --config "$L2CFG" --epochs "$E_L" --out "$TRAIN/l2-final.json" --log "$TRAIN/l2-final.log.json" 2>&1 | tee "$LOGS/final-l2.log" ;;
  parity)
    python -u scripts/m3c_run.py parity "$(group_files | head -n 1)" "$TRAIN/h2-final.json" "$TRAIN/l2-final.json" --pairs 200 2>&1 | tee "$LOGS/parity.log" ;;
  freeze)
    python -u scripts/m3c_run.py freeze --goff "$READS/goff.json" --h2 "$TRAIN/h2-final.json" --h2-log "$TRAIN/h2-final.log.json" \
      --l2 "$TRAIN/l2-final.json" --l2-log "$TRAIN/l2-final.log.json" --cv "$TRAIN/cv.json" --manifest build/m3c-groups.manifest.json --out "$FROZEN" ;;
  read)
    idle
    for C in $(fresh_cells); do
      R=${C%%:*}; N=${C##*:}
      python -u scripts/m3c_run.py read "$R" "$N" m3c --out "$READS" > "$LOGS/read-$N.log" 2>&1
      tail -n 6 "$LOGS/read-$N.log"
    done ;;
  gate)
    python -u scripts/m3c_run.py gate "$READS/g3c.json" --root build/m3c --reads "$READS" --name m3c | tee "$LOGS/gate.txt" ;;
  verify)
    idle
    shift
    for N in "$@"; do
      SHIP_ROOT=build/m3c python -u scripts/m3c_run.py verify build/m3c "$N" m3c --out "$READS" --gate "$READS/g3c.json" > "$LOGS/verify-$N.log" 2>&1
      tail -n 1 "$LOGS/verify-$N.log"
    done ;;
  *) sed -n 2,20p "$0"; exit 2 ;;
esac
