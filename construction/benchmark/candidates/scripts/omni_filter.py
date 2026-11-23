"""
Qwen3-Omni candidate filter under the step definition.

Watches the answer-segment clip (video + FULL audio) and accepts or rejects the
candidate boundaries proposed by the three automatic signals (transcript /
DINOv3 / V-JEPA2), clustered at 2 s (candidates/candidates_{set}.json). The output
is the Qwen3-Omni candidate set used by the fusion.

Notes:
  * Step definition: read verbatim from protocol/step_definition.md.
  * Full audio: Qwen3-Omni's HF processor truncates audio to 30 s unless it is
    called with `truncation=False`. vLLM's LLM.generate already passes
    truncation=False in its tokenization kwargs (entrypoints/utils.py
    _validate_truncation_size), so the whole audio track is used;
    `--check-audio` verifies it by comparing vLLM's prompt length with the HF
    processor's full-audio and 30 s-audio token counts.
  * Frame budget: at most --max-frames frames per clip (fps lowered for long
    segments); a request that still does not fit is retried at half the fps,
    then a quarter.
  * GPU temperature guard: before each batch, wait while the GPU or its memory
    is above the limits.
Candidates are shown as times/windows only (no sources, no counts), the
model may ACCEPT (adjust <= 1 s) or REJECT, never insert; neutral prompt;
Qwen3-Omni-30B-A3B-Thinking, temperature 0.6, top_p 0.95, max_tokens 12288,
seed 1234.

Output: candidates/omni_kept_{set}/sample_{sid}.json (+ raw/), resumable.

Usage:
  python3 omni_filter.py --check-audio                 # one long clip: audio tokens with/without the fix
  python3 omni_filter.py --set fourth --limit 4        # smoke test
  python3 omni_filter.py --set threeann ; --set fourth # full run
"""

import argparse
import json
import os
import re
import subprocess
import time

os.environ.setdefault("VLLM_USE_V1", "0")
os.environ.setdefault("HF_HOME", "hf_cache")
os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")

FUSION = "Fusion"
MODEL_PATH = "Qwen/Qwen3-Omni-30B-A3B-Thinking"
STEP_DEFINITION = open("protocol/step_definition.md").read().strip()

SYSTEM_PROMPT = (
    "You are an expert Medical Video Data Creator. You are given a medical "
    "instructional video segment (with audio) and a list of CANDIDATE step "
    "boundary times. Your job is to decide which candidates are real step "
    "boundaries, using what you actually see and hear in the video as the "
    "final authority."
)

USER_PROMPT = """You are deciding the step boundaries for this medical instructional video segment.

**Question the video answers:** "{question}"
**Answer segment:** {seg_start} to {seg_end}

{step_definition}

**Candidate boundary times to examine:**
{candidate_block}

**How to read a candidate:**
- `t` is the time (or the small time WINDOW) at which a possible boundary was flagged. It marks a time to EXAMINE. A real boundary, if there is one, may sit up to ~2 seconds away from the flagged time.

**Your task:**
1. Watch and listen to the segment.
2. The video and its audio are the GROUND TRUTH. The candidates are hypotheses to be verified: accept a candidate only if a new step begins there under the definition above - where the next step first appears, whether it is spoken, shown as on-screen text, or performed.
3. For each candidate, decide ACCEPT or REJECT on its own merits, independently of the other candidates. There is no target number of boundaries to accept or reject.
4. You may adjust an accepted boundary by up to 1 second from its candidate time, to where the next step first appears.
5. You MUST NOT invent boundaries that are far from every candidate. Every boundary you output must correspond to one accepted candidate (optionally adjusted by <= 1s).
6. Do not output the segment start or end themselves -- only the INTERIOR boundaries between steps.

Do all of your reasoning first. Then output ONLY valid JSON in exactly this format, with no free text inside the JSON:

{{
  "boundaries": [
    {{"t": "MM:SS", "from_candidate": "<the candidate t you accepted>"}}
  ]
}}"""


def build_candidate_block(cands):
    """Times only -- source provenance is withheld so the judge verifies each
    candidate against the video independently."""
    if not cands:
        return "(no candidates proposed)"
    return "\n".join(f"- t: {c['t']}" for c in cands)


def extract_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE).strip()
    s, e = text.find("{"), text.rfind("}")
    if s == -1 or e == -1:
        raise ValueError(f"no JSON found in: {text[:200]!r}")
    return json.loads(text[s:e + 1])


def mmss_to_sec(s):
    s = s.strip()
    if "-" in s:
        s = s.split("-")[0].strip()
    m, sec = s.split(":")
    return int(m) * 60 + int(sec)


def gpu_temps():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,temperature.memory",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        g, m = [int(x) for x in out.strip().split(",")[:2]]
        return g, m
    except Exception:
        return None, None


def wait_cool(max_gpu, max_mem, resume_gpu, resume_mem):
    g, m = gpu_temps()
    if g is None or (g < max_gpu and m < max_mem):
        return
    print(f"[guard] GPU {g} C / memory {m} C: pausing until <= {resume_gpu}/{resume_mem} C", flush=True)
    while True:
        time.sleep(60)
        g, m = gpu_temps()
        if g is None or (g <= resume_gpu and m <= resume_mem):
            print(f"[guard] resumed at GPU {g} C / memory {m} C", flush=True)
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["fourth", "threeann"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="", help="comma-separated sample ids (tests)")
    ap.add_argument("--check-audio", action="store_true")
    ap.add_argument("--max-model-len", type=int, default=40960)
    ap.add_argument("--max-num-seqs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--gpu-mem-util", type=float, default=0.86)
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--max-frames", type=int, default=256)
    ap.add_argument("--max-pixels", type=int, default=0,
                    help="cap pixels per frame (e.g. 112896 = 448x252) for clips that do not fit; "
                         "0 = native resolution. Used for the retry pass of skipped samples "
                         "(portrait 448x796 clips).")
    ap.add_argument("--max-gpu-temp", type=int, default=83)
    ap.add_argument("--max-mem-temp", type=int, default=92)
    ap.add_argument("--resume-gpu-temp", type=int, default=72)
    ap.add_argument("--resume-mem-temp", type=int, default=82)
    args = ap.parse_args()

    import torch
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from qwen_omni_utils import process_mm_info

    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    llm = LLM(model=MODEL_PATH, trust_remote_code=True, gpu_memory_utilization=args.gpu_mem_util,
              tensor_parallel_size=torch.cuda.device_count(), limit_mm_per_prompt={"video": 1, "audio": 1},
              max_num_seqs=args.max_num_seqs, max_model_len=args.max_model_len,
              max_num_batched_tokens=args.max_model_len, seed=1234)
    sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=args.max_tokens)

    def build_req(rec, clip, fps_scale=1.0):
        user = USER_PROMPT.format(question=rec["question"], seg_start=rec["segment_start"],
                                  seg_end=rec["segment_end"], step_definition=STEP_DEFINITION,
                                  candidate_block=build_candidate_block(rec["candidates"]))
        dur = max(rec["segment_end_sec"] - rec["segment_start_sec"], 1.0)
        fps = min(2.0, args.max_frames / dur) * fps_scale
        video_item = {"type": "video", "video": clip, "fps": fps}
        if args.max_pixels:
            video_item["max_pixels"] = args.max_pixels
        messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                    {"role": "user", "content": [video_item,
                                                 {"type": "text", "text": user}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        audios, images, videos = process_mm_info(messages, use_audio_in_video=True)
        # vLLM's generate() adds truncation=False itself -> the whole audio track
        return {"prompt": text, "multi_modal_data": {"video": videos, **({"audio": audios} if audios else {})},
                "mm_processor_kwargs": {"use_audio_in_video": True}}, fps

    if args.check_audio:
        cands = json.load(open(f"{FUSION}/candidates_threeann.json"))
        sid, rec = max(((s, r) for s, r in cands.items()
                        if os.path.exists(f"{FUSION}/segment_clips/threeann/sample_{s}.mp4")
                        and 60 <= r["segment_end_sec"] - r["segment_start_sec"] <= 120),
                       key=lambda x: x[1]["segment_end_sec"] - x[1]["segment_start_sec"])
        clip = f"{FUSION}/segment_clips/threeann/sample_{sid}.mp4"
        req, fps = build_req(rec, clip)
        n_vllm = len(llm.generate([req], sampling_params=SamplingParams(temperature=0, max_tokens=1))[0].prompt_token_ids)
        d = req["multi_modal_data"]
        n_hf = {}
        for trunc in (True, False):
            enc = processor(text=req["prompt"], audio=d.get("audio"), videos=d["video"], return_tensors="pt",
                            padding=True, use_audio_in_video=True, truncation=trunc)
            n_hf[trunc] = enc["input_ids"].shape[1]
        dur = rec["segment_end_sec"] - rec["segment_start_sec"] + 2
        verdict = "FULL AUDIO" if abs(n_vllm - n_hf[False]) < abs(n_vllm - n_hf[True]) else "AUDIO CUT AT 30 s"
        print(f"[check-audio] sample {sid}, clip ~{dur:.0f} s: vLLM prompt tokens={n_vllm} | HF processor "
              f"full audio={n_hf[False]}, 30 s audio={n_hf[True]} -> {verdict}", flush=True)
        return

    cands = json.load(open(f"{FUSION}/candidates_{args.set}.json"))
    clip_dir, out_dir = f"{FUSION}/segment_clips/{args.set}", f"{FUSION}/omni_kept_{args.set}"
    raw_dir = f"{out_dir}/raw"
    os.makedirs(raw_dir, exist_ok=True)
    want = {x.strip() for x in args.ids.split(",") if x.strip()}
    todo = []
    for sid, rec in sorted(cands.items(), key=lambda x: int(x[0])):
        if want and sid not in want:
            continue
        if os.path.exists(f"{out_dir}/sample_{sid}.json"):
            continue
        clip = f"{clip_dir}/sample_{sid}.mp4"
        if os.path.exists(clip):
            todo.append((sid, rec, clip))
    if args.limit:
        todo = todo[:args.limit]
    print(f"{args.set}: {len(todo)} samples to judge", flush=True)

    def save(sid, rec, raw, finish, fps):
        json.dump({"sample_id": int(sid), "raw": raw, "finish_reason": finish, "fps": fps},
                  open(f"{raw_dir}/sample_{sid}_raw.json", "w"), indent=1)
        # a reasoning trace cut off by max_tokens has no </think>; any JSON in it is a
        # draft from inside the reasoning, not the answer -> fail, so it is retried
        if finish == "length" or "</think>" not in raw:
            raise ValueError(f"answer incomplete (finish_reason={finish}, no closing </think>)")
        parsed = extract_json(raw)
        lo, hi = rec["segment_start_sec"], rec["segment_end_sec"]
        bounds = []
        for b in parsed.get("boundaries", []):
            try:
                t = mmss_to_sec(b["t"])
            except Exception:
                continue
            if lo < t < hi:
                bounds.append({"t_sec": t, "t": b["t"], "from_candidate": b.get("from_candidate")})
        bounds.sort(key=lambda x: x["t_sec"])
        json.dump({"sample_id": int(sid), "question": rec["question"], "segment_start": rec["segment_start"],
                   "segment_end": rec["segment_end"], "n_candidates": len(rec["candidates"]),
                   "fps": fps, "boundaries": bounds}, open(f"{out_dir}/sample_{sid}.json", "w"), indent=1)

    n_ok = n_err = 0
    t0 = time.time()
    for start in range(0, len(todo), args.batch):
        wait_cool(args.max_gpu_temp, args.max_mem_temp, args.resume_gpu_temp, args.resume_mem_temp)
        chunk = todo[start:start + args.batch]
        reqs, keep = [], []
        for sid, rec, clip in chunk:
            try:
                req, fps = build_req(rec, clip)
                reqs.append(req); keep.append((sid, rec, clip, fps))
            except Exception as e:
                n_err += 1; print(f"sample {sid}: BUILD ERROR {type(e).__name__}: {str(e)[:120]}", flush=True)
        if not reqs:
            continue
        try:
            outs = llm.generate(reqs, sampling_params=sp)
        except Exception as e:
            print(f"batch @{start}: {type(e).__name__}: {str(e)[:120]} -- retrying singly", flush=True)
            outs = []
            for (sid, rec, clip, fps), r in zip(keep, reqs):
                o = None
                for scale in (1.0, 0.5, 0.25):           # too long: halve the fps, then again
                    try:
                        rr, f = (r, fps) if scale == 1.0 else build_req(rec, clip, fps_scale=scale)
                        o = llm.generate([rr], sampling_params=sp)[0]
                        if scale != 1.0:
                            print(f"  sample {sid}: fitted at fps {f:.2f}", flush=True)
                        keep[keep.index((sid, rec, clip, fps))] = (sid, rec, clip, f)
                        break
                    except Exception as e2:
                        err = e2
                if o is None:
                    n_err += 1; print(f"  sample {sid}: SKIP {type(err).__name__}: {str(err)[:110]}", flush=True)
                outs.append(o)
        for (sid, rec, clip, fps), o in zip(keep, outs):
            if o is None:
                continue
            try:
                save(sid, rec, o.outputs[0].text, o.outputs[0].finish_reason, fps); n_ok += 1
            except Exception as e:
                n_err += 1; print(f"sample {sid}: ERROR {type(e).__name__}: {str(e)[:160]}", flush=True)
        done = start + len(chunk)
        g, m = gpu_temps()
        print(f"[{done}/{len(todo)}] ok={n_ok} err={n_err} rate={done / max(time.time() - t0, 1e-9) * 3600:.0f}/h "
              f"gpu={g}C mem={m}C", flush=True)
    print(f"done: {n_ok} ok, {n_err} errors -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
