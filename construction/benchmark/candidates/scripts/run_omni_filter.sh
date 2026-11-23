#!/bin/bash
# Run from the benchmark/ folder (local vLLM, no API key needed).
# Qwen3-Omni candidate filter (step definition, full audio, GPU temperature guard).
# Both sets in sequence; resumable (finished samples are skipped on restart).
set -u
S=candidates/scripts
L=$(pwd)/candidates/logs/omni_filter; mkdir -p $L
cd $S
for set in threeann fourth; do
  echo "[$(date)] START $set"
  python3 omni_filter.py --set $set >> $L/judge_$set.log 2>&1
  echo "[$(date)] EXIT $set code=$?"
done
echo "[$(date)] OMNI_DONE"
