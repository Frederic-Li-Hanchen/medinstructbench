#!/bin/bash
# Run from the benchmark/ folder with ANTHROPIC_API_KEY and/or GEMINI_API_KEY set.
# Feedback round: Opus rewrites the captions the Gemini judge rated minor or fail, with the judge's
# problem and suggested caption; then Gemini rejudges only those captions.
STATUS=opus_fusion/logs/recaption_status.txt
mark() { echo "$(date '+%F %H:%M') $*" >> $STATUS; echo "== $*"; }
PY=${PY:-python3}
S=opus_fusion/scripts/opus_recaption.py
JS=gemini_judge/scripts/judge_recaption.py
FB="--base-runs recaption,recaption_retry --feedback gemini_judge/runs/recaption_judge/judgments_all.json"
RUN=recaption_feedback; JRUN=recaption_judge_feedback

mark "opus fix: start ($RUN)"
$PY $S build --run $RUN --workers 2 $FB && $PY $S submit --run $RUN || { mark "opus fix: FAILED to build/submit"; own; exit 1; }
while true; do
  out=$($PY $S poll --run $RUN); echo "$(date +%H:%M) $out" | tr '\n' ' '; echo
  n=$(grep -c '^chunk' <<<"$out"); e=$(grep -c ': ended' <<<"$out"); [ "$n" -gt 0 ] && [ "$n" -eq "$e" ] && break
  sleep 180
done
$PY $S fetch --run $RUN $FB
own
mark "opus fix: DONE"

mark "gemini rejudge: start ($JRUN)"
python3 $JS build --run $JRUN --recap-runs recaption,recaption_retry,$RUN --judge-run $RUN --workers 2 && python3 $JS submit --run $JRUN \
  || { mark "gemini rejudge: FAILED to build/submit"; own; exit 1; }
while true; do
  out=$(python3 $JS poll --run $JRUN); echo "$(date +%H:%M) $out" | tr '\n' ' '; echo
  grep -q '^all ended' <<<"$out" && break
  sleep 180
done
python3 $JS fetch --run $JRUN --recap-runs recaption,recaption_retry,$RUN --judge-run $RUN
own
find opus_fusion gemini_judge -name __pycache__ -exec rm -rf {} + 2>/dev/null
mark "gemini rejudge: DONE"
echo ALL_DONE
