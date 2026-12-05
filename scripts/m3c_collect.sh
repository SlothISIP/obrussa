#!/bin/bash
# M-3c step 5 (docs/orders/m3c-learning-order.md section 4.3): the groups of the twelve spent 500-run cells, four processes of three cells.
#   bash scripts/m3c_collect.sh run      collect (seeds 21, 22; 400 iterations; 64 neighbourhoods per state) into build/m3c-groups
#   bash scripts/m3c_collect.sh manifest the manifest of build/m3c-groups (refuses an existing build/m3c-groups.manifest.json)
# A cell file that exists stops that process (the tool refuses). Logs: build/m3c-logs/collect.<n>.log.
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.deps/occt/Library/bin:$PATH"
OUT=build/m3c-groups
LOGS=build/m3c-logs
mkdir -p "$LOGS"
case $1 in
  run)
    python -u scripts/m3c_groups.py collect $OUT build/m0b:f1-n500-s9 build/m0b:f3-n500-s9 build/m0b:f5-n500-s9 > $LOGS/collect.1.log 2>&1 &
    python -u scripts/m3c_groups.py collect $OUT build/m3:f1-n500-s10 build/m3:f3-n500-s10 build/m3:f5-n500-s10 > $LOGS/collect.2.log 2>&1 &
    python -u scripts/m3c_groups.py collect $OUT build/m3b:f1-n500-s8 build/m3b:f3-n500-s8 build/m3b:f5-n500-s8 > $LOGS/collect.3.log 2>&1 &
    python -u scripts/m3c_groups.py collect $OUT build/m3b:f1-n500-s11 build/m3b:f3-n500-s11 build/m3b:f5-n500-s11 > $LOGS/collect.4.log 2>&1 &
    wait
    echo "collect done $(date +%T)" > $LOGS/collect.done
    ;;
  manifest) python scripts/m3c_groups.py manifest $OUT build/m3c-groups.manifest.json ;;
  *) sed -n 2,5p "$0"; exit 2 ;;
esac
