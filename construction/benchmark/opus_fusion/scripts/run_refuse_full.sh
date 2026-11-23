#!/bin/bash
# Run from the benchmark/ folder with ANTHROPIC_API_KEY and/or GEMINI_API_KEY set.
# Full re-fusion with the fresh judgment, Batch APIs throughout:
# Opus re-fuses every major sample -> one-step results re-fused once more (still one step: dropped) -> merge ->
# Gemini judges the re-fused samples fresh -> one retry of invalid or failed answers -> aggregate. Stops there.
# Usage: bash run_refuse_full.sh RUN       (outputs RUN, RUN_onestep, RUN_merged; judge runs RUN_rejudge[_retry])
RUN=${1:-refusion}; M=${RUN}_merged; JR=${RUN}_rejudge
B=$(pwd); S=$B/opus_fusion/scripts
PY=${PY:-python3}

opus_wait() {
  for i in $(seq 1 600); do
    out=$($PY $S/opus_refuse.py poll --run "$1"); echo "$(date +%H:%M) $out" | tr '\n' ' '; echo
    n=$(grep -c '^chunk' <<<"$out"); e=$(grep -c ': ended' <<<"$out")
    [ "$n" -gt 0 ] && [ "$n" -eq "$e" ] && return 0
    sleep 300
  done
  return 1
}
gemini_wait() {
  for i in $(seq 1 600); do
    out=$(python3 judge_gemini.py poll --run "$1"); echo "$(date +%H:%M) $out" | tr '\n' ' '; echo
    [ "$(tail -1 <<<"$out")" = "all ended" ] && return 0
    sleep 300
  done
  return 1
}

cd $S || exit 1
$PY opus_refuse.py build --run $RUN --workers 4 && $PY opus_refuse.py submit --run $RUN || exit 1
opus_wait $RUN || { echo "$RUN did not end"; exit 1; }
$PY opus_refuse.py fetch --run $RUN && python3 opus_refuse.py summarize --run $RUN
(cd $B && bash $S/run_refuse_onestep.sh $RUN $M) || exit 1

cd $B/gemini_judge/scripts || exit 1
export JUDGE_FUSION_RUN=$M
python3 judge_gemini.py build --run $JR --ids-file $B/opus_fusion/runs/$M/refused_ids.txt --workers 4 \
  && python3 judge_gemini.py submit --run $JR || exit 1
gemini_wait $JR || { echo "$JR did not end"; exit 1; }
python3 judge_gemini.py fetch --run $JR
python3 aggregate.py --run $JR
if [ -s ../runs/$JR/retry_ids.txt ]; then
  python3 judge_gemini.py build --run ${JR}_retry --ids-file ../runs/$JR/retry_ids.txt --workers 4 \
    && python3 judge_gemini.py submit --run ${JR}_retry && gemini_wait ${JR}_retry \
    && python3 judge_gemini.py fetch --run ${JR}_retry && python3 aggregate.py --run $JR --retry-run ${JR}_retry
fi
find $B/gemini_judge $B/opus_fusion $B/candidates/scripts -name __pycache__ -exec rm -rf {} + 2>/dev/null
echo ALL_DONE
