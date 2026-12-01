#!/bin/bash
# Run from the benchmark/ folder with ANTHROPIC_API_KEY and/or GEMINI_API_KEY set.
# Recaption pipeline for the re-timed steps:
#   Opus recaption batch: build -> submit -> poll until ended -> fetch
#   (failed samples get one retry batch)
#   then the Gemini caption-only judge batch on the new captions: build -> submit -> poll -> fetch -> summarize.
# Writes stage markers to opus_fusion/logs/recaption_status.txt. Usage: bash run_recaption.sh [RUN]
RUN=${1:-recaption}
JRUN=recaption_judge
STATUS=opus_fusion/logs/recaption_status.txt
mark() { echo "$(date '+%F %H:%M') $*" >> $STATUS; echo "== $*"; }
PY=${PY:-python3}
S=opus_fusion/scripts/opus_recaption.py
JS=gemini_judge/scripts/judge_recaption.py

opus_batch() {   # $1 = run name, rest = selection args
  local r=$1; shift
  $PY $S build --run $r --workers 2 "$@" && $PY $S submit --run $r || return 1
  while true; do
    out=$($PY $S poll --run $r); echo "$(date +%H:%M) $out" | tr '\n' ' '; echo
    n=$(grep -c '^chunk' <<<"$out"); e=$(grep -c ': ended' <<<"$out")
    [ "$n" -gt 0 ] && [ "$n" -eq "$e" ] && break
    sleep 300
  done
  $PY $S fetch --run $r
}

mark "opus recaption: start ($RUN)"
opus_batch $RUN || { mark "opus recaption: FAILED to build/submit"; own; exit 1; }
RUNS=$RUN
if [ -s opus_fusion/runs/$RUN/failed_ids.txt ]; then
  mark "opus recaption: retry $(tr ',' '\n' < opus_fusion/runs/$RUN/failed_ids.txt | wc -l) failed samples"
  opus_batch ${RUN}_retry --ids-file opus_fusion/runs/$RUN/failed_ids.txt && RUNS=$RUN,${RUN}_retry
fi
own
mark "opus recaption: DONE ($RUNS)"

mark "gemini judge: start ($JRUN)"
python3 $JS build --run $JRUN --recap-runs $RUNS --workers 2 && python3 $JS submit --run $JRUN || { mark "gemini judge: FAILED to build/submit"; own; exit 1; }
while true; do
  out=$(python3 $JS poll --run $JRUN); echo "$(date +%H:%M) $out" | tr '\n' ' '; echo
  grep -q '^all ended' <<<"$out" && break
  sleep 300
done
python3 $JS fetch --run $JRUN
own
find opus_fusion gemini_judge -name __pycache__ -exec rm -rf {} + 2>/dev/null
mark "gemini judge: DONE"
echo ALL_DONE
