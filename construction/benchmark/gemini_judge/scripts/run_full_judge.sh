#!/bin/bash
# Run from the benchmark/ folder with ANTHROPIC_API_KEY and/or GEMINI_API_KEY set.
# Full judge run: build -> submit -> poll -> fetch -> aggregate -> one retry of invalid or failed
# samples -> aggregate. Stops there: re-fusion and the fresh judgment are separate steps.
# Usage: bash run_full_judge.sh RUN_NAME
RUN=${1:-full}
cd gemini_judge/scripts || exit 1

wait_for() {
  for i in $(seq 1 600); do                 # a batch job expires after 48 h
    out=$(python3 judge_gemini.py poll --run "$1"); echo "$(date +%H:%M) $out" | tr '\n' ' '; echo
    [ "$(tail -1 <<<"$out")" = "all ended" ] && return 0
    sleep 300
  done
  return 1
}

python3 judge_gemini.py build --run "$RUN" --workers 4 && python3 judge_gemini.py submit --run "$RUN" || exit 1
wait_for "$RUN" || { echo "$RUN did not end"; exit 1; }
python3 judge_gemini.py fetch --run "$RUN"
python3 aggregate.py --run "$RUN"
if [ -s "../runs/$RUN/retry_ids.txt" ]; then
  R="${RUN}_retry"
  python3 judge_gemini.py build --run "$R" --ids-file "../runs/$RUN/retry_ids.txt" --workers 4 && python3 judge_gemini.py submit --run "$R" \
    && wait_for "$R" && python3 judge_gemini.py fetch --run "$R" && python3 aggregate.py --run "$RUN" --retry-run "$R"
fi
find gemini_judge opus_fusion common candidates/scripts -name __pycache__ -exec rm -rf {} + 2>/dev/null
echo ALL_DONE
