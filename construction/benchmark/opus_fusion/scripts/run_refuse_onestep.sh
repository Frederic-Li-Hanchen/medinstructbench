#!/bin/bash
# Run from the benchmark/ folder with ANTHROPIC_API_KEY and/or GEMINI_API_KEY set.
# One-step rule for a re-fusion run: re-fuse its one-step results once more, merge both runs,
# and judge the samples that now have steps. Usage: bash run_refuse_onestep.sh RUN MERGED_OUT
RUN=$1; OUT=$2; R2=${RUN}_onestep
B=$(pwd)
cd $B/opus_fusion/scripts || exit 1
PY=${PY:-python3}
python3 opus_refuse.py onestep --run $RUN
IDS=$(cat $B/opus_fusion/runs/$RUN/one_step_ids.txt)
if [ -n "$IDS" ]; then
  $PY opus_refuse.py build --run $R2 --ids "$IDS" --workers 2 && $PY opus_refuse.py submit --run $R2 || exit 1
  for i in $(seq 1 600); do
    out=$($PY opus_refuse.py poll --run $R2); echo "$(date +%H:%M) $out"
    n=$(grep -c '^chunk' <<<"$out"); e=$(grep -c ': ended' <<<"$out")
    [ "$n" -gt 0 ] && [ "$n" -eq "$e" ] && break
    sleep 60
  done
  $PY opus_refuse.py fetch --run $R2
  python3 opus_refuse.py merge --run $RUN,$R2 --out $OUT || exit 1
else
  python3 opus_refuse.py merge --run $RUN --out $OUT || exit 1
fi
find $B/opus_fusion $B/candidates/scripts -name __pycache__ -exec rm -rf {} + 2>/dev/null
echo ONESTEP_DONE
