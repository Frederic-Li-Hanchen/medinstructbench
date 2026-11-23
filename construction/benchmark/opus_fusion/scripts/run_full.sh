#!/bin/bash
# Run from the benchmark/ folder with ANTHROPIC_API_KEY and/or GEMINI_API_KEY set.
# Full Opus fusion run: build -> submit -> poll until every chunk ended -> fetch -> summarize.
# Usage: bash run_full.sh RUN_NAME
RUN=${1:-fusion}
PY=${PY:-python3}
S=opus_fusion/scripts/opus_fuse.py
$PY $S build --run $RUN --workers 4 && $PY $S submit --run $RUN || exit 1
while true; do
  out=$($PY $S poll --run $RUN); echo "$(date +%H:%M) $out" | tr '\n' ' '; echo
  n=$(grep -c '^chunk' <<<"$out"); e=$(grep -c ': ended' <<<"$out")
  [ "$n" -gt 0 ] && [ "$n" -eq "$e" ] && break
  sleep 300
done
$PY $S fetch --run $RUN && python3 $S summarize --run $RUN
find opus_fusion -name __pycache__ -exec rm -rf {} + 2>/dev/null
echo ALL_DONE
