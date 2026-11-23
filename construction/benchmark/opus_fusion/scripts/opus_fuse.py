"""
Step-boundary fusion with Claude Opus 5.5 under the step definition.

For every
sample with candidates, Opus sees the answer segment (frames at 1 fps, each
labelled with its time, plus the time-stamped transcript of the segment, both
cut exactly to the segment) and the candidate boundary TIMES - blind
to which source proposed each one, which would bias the decision - and in one
call decides the final interior boundaries under STEP_DEFINITION (read
verbatim from protocol/step_definition.md) and captions every step
(the training-corpus caption rules, adapted to the step definition; see CAPTION_RULES).

Candidates depend on how much human evidence the tier has (Opus is not told
the tier), clustered at 2 s, width-constrained:
  tier A    truth-discovery consensus of 3 annotators + candidates kept by Qwen3-Omni
            (candidates/omni_kept_*)
  tier B/C  every annotator's boundaries + the vote rule on the raw signals
            (a raw cluster supported by >= 2 of transcript / DINOv3 / V-JEPA2,
            or by the transcript)
  tier D    all raw signal clusters (no human annotation)
Raw clusters come from candidates/candidates_*.json; `transcript` is the Qwen3.5
transcript segmentation (speech-only adaptation of the definition).

Per boundary Opus returns:
  candidate_ids    the candidate(s) supporting it ([] when inserted)
  origin           candidate | inserted
  insert_reason    why a boundary no candidate proposed was inserted
                   (spoken_instruction, on_screen_instruction, performed_action,
                   side_or_item_change, repetition_interrupted, other), or
                   not_inserted
  onset_modality   what marks the start: spoken | on_screen_text | performed
  step_caption     caption of the step that begins here
  evidence         what is heard (quoted) or seen at that time
plus `first_step_caption`, and per rejected candidate a short reason code -
so every candidate's fate is auditable.

Model settings as in the judge: claude-opus-5-5, adaptive thinking (always on)
with display "summarized", effort high, structured outputs, cached system
prompt, Message Batches API (50%). No server-side refusal fallback (not
available on batches; a refusal is recorded).

Commands (only test / submit / poll / fetch call the API):
  render   --ids 3143            write the exact prompt + candidate list to opus_fusion/render/
  estimate                       projected tokens and cost
  test     --run NAME --ids ...  a few samples live (streaming)
  build    --run NAME [--ids ... | --ids-file F | --pilot-per-tier N]
  submit / poll / fetch --run NAME
  summarize --run NAME           insertion, onset-modality and per-source statistics,
                                 validity flags, caption length, tier-A agreement
                                 with the consensus
  leakcheck --run NAME           captions using words said just outside the segment
                                 and not inside it -> runs/NAME/caption_leaks.json

"""

import argparse
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent                 # opus_fusion/scripts
B = HERE.parent.parent                                 # benchmark/ root
sys.path.insert(0, str(B / "common"))
sys.path.insert(0, str(B / "common"))
import tiers as G             # noqa: E402  (tiers, time parsing)
import media as J             # noqa: E402  (frames, batch helpers)

STEP_DEFINITION = (B / "protocol/step_definition.md").read_text().strip()
BENCH = B / "data/samples.json"
MANIFESTS = [B / "set_A/manifest.json", B / "set_BCD/manifest.json"]
REFERENCES = [B / "set_A/references.json", B / "set_BCD/visual_change/references.json"]
SETS = ("threeann", "fourth")
RAW_CANDIDATES = {s: B / f"candidates/candidates_{s}.json" for s in SETS}     # raw signal clusters
OMNI = {s: B / f"candidates/omni_kept_{s}" for s in SETS}                  # candidates kept by Qwen3-Omni
OUT = HERE.parent                                      # opus_fusion
RUNS = OUT / "runs"
LINE_SEC = 4.0            # longest transcript line: a word's time is then within +-2 s of its line (scoring tolerance)
SENTENCE_END = (".", "?", "!", ";", ":")
LEAK_WINDOW = 20          # leak check: speech this close outside the segment
LEAK_MIN = 2              # leak check: words a caption must share only with that speech
LEAK_STOP = set("""about after again also back been before both could each does done down even from have here
into just keep like make more most much once only other over same side some such take than that their them then
there these they this those through time very want were what when where which while will with would your""".split())

# Training-corpus caption rules (training_data/SFT_data_generation/generate_steps_healthvidqa.py), verbatim except the
# clause after ";" in the first rule (steps may be spoken or on-screen text only) and the third rule
# (rule 7 of the step definition merges parameters and tips into their action step)
CAPTION_RULES = """   - Ensure the caption matches the action shown *exactly* in that time range; if the instruction is only spoken or shown as on-screen text, caption that instruction.
   - Use clear, concise, **imperative natural language** with correct health/medical terminology where applicable.
   - Caption the instruction itself in one succinct imperative sentence. Explanations, reasons or contextual information may be left out."""

MODEL = "claude-opus-5-5"
EFFORT = "high"
MAX_TOKENS = 32000
CLUSTER_TOL = 2.0
MAX_ADJUST = 2.0          # how far a boundary may sit from the candidate window it cites (= scoring tolerance)

SEGMENT_ONLY = """The frames and the transcript are cut exactly to the segment, and nothing outside it is given. The transcript is built from word-level timestamps and printed in lines of at most about 4 seconds, so a sentence may continue on the next line. A line that starts or ends with "..." was cut at a segment edge in mid-sentence."""

INSERT_REASONS = [
    ("not_inserted", "The boundary comes from a cited candidate."),
    ("spoken_instruction", "A new instruction is first spoken here (narration giving an instruction)."),
    ("on_screen_instruction", "A new instruction first appears here as on-screen text."),
    ("performed_action", "A new action begins on screen here."),
    ("side_or_item_change", "The same action moves to another body side or item."),
    ("repetition_interrupted", "A run of repetitions is interrupted by another action, or resumes after one."),
    ("other", "Another reason; explain in `evidence`."),
]
ONSET = [("spoken", "the instruction is first spoken"),
         ("on_screen_text", "the instruction first appears as on-screen text"),
         ("performed", "the action is first performed")]
REJECT_REASONS = [
    ("same_step", "The same instruction continues on both sides."),
    ("not_an_instruction", "Only talk or text that gives no new instruction begins here."),
    ("repetition", "It splits repetitions that the definition counts as one step."),
    ("duplicate", "A nearby candidate marks the same transition and is cited instead."),
    ("onset_elsewhere", f"It marks a real transition, but the next step first appears more than {MAX_ADJUST:g} seconds away; the boundary is inserted at that first appearance."),
    ("no_transition", "Nothing changes here."),
    ("other", "Another reason."),
]

# Kept for documentation only; NOT shown to the model.
SOURCE_DESC = """- `consensus`: one human reference, estimated from three human annotators' boundaries (tier A).
- `annotator`: individual human annotation(s) (tiers B/C).
- `omni`: Qwen3-Omni's selection among the raw signals under the step definition (tier A).
- `transcript`, `dinov3`, `vjepa2`: raw signals - Qwen3.5 transcript segmentation, DINOv3 and
  V-JEPA2 visual change detection (vote rule in tiers B/C, all of them in tier D)."""


def labels_md(pairs):
    return "\n".join(f"- `{n}`: {d}" for n, d in pairs)


SYSTEM_PROMPT = f"""You are producing the ground-truth steps for a benchmark of medical instructional videos: the step boundaries and a caption for every step.

Each sample is a question and the segment of a video that answers it. You receive the segment as frames sampled at 1 frame per second, each labelled with its time in the full video, together with a time-stamped transcript of the speech in the segment. {SEGMENT_ONLY} Treat the frames and the transcript together as the video. You also receive candidate boundary times. Decide the final step boundaries of the segment under the step definition below, using what the video shows and says as the final authority, then caption each step. Times are absolute positions in the full video, written MM:SS.

## The step definition

{STEP_DEFINITION}

## The candidates

Each candidate has an id and a time, or a short time window where a boundary was flagged. Which source proposed a candidate is deliberately not shown: judge each one only by what the video shows and says at that time.

The candidates are hypotheses: accept or reject each one under the definition above. A candidate may mark a real transition at a slightly different time from where the next step first appears (when it is first announced or spoken, first shown as on-screen text, or first performed). Then place the boundary at that first appearance, up to {MAX_ADJUST:g} seconds from the candidate's time or window, and cite the candidate.

## What to return

Return every interior boundary (not the segment start or end), in time order. For each:
- `t`: the boundary time, MM:SS.
- `candidate_ids`: the id(s) of the candidate(s) this boundary corresponds to; an empty list if no candidate proposed it.
- `origin`: `candidate` when it corresponds to a cited candidate, `inserted` when no candidate proposed it.
- `insert_reason`:
{labels_md(INSERT_REASONS)}
- `onset_modality`: what marks the start of the step that begins here:
{labels_md(ONSET)}
- `step_caption`: the caption of the step that begins at this boundary and runs to the next boundary (or to the segment end).
- `evidence`: what is heard (quote the words) or seen at that time.

Insert a boundary wherever the definition requires one and no candidate is near it. Then list each candidate you did not use, with a reason:
{labels_md(REJECT_REASONS)}

`first_step_caption` is the caption of the first step, from the segment start to the first boundary (or to the segment end if there is no boundary). In `note`, give one or two sentences on anything a reviewer should know.

## Captions

**Caption Generation**:
{CAPTION_RULES}"""


USER_TEMPLATE = """**Question the video answers:** "{question}"
**Answer segment:** {seg_start} to {seg_end}. The frames above cover it at 1 frame per second.

**Candidate boundaries:**
{candidate_block}

**Time-stamped transcript of the speech in the segment:**
{transcript}

Decide the step boundaries of this segment under the step definition, caption every step, and account for every candidate."""


def output_schema():
    enum = lambda pairs: {"type": "string", "enum": [n for n, _ in pairs]}
    s = {"type": "string"}
    boundary = {
        "type": "object",
        "properties": {
            "t": s,
            "candidate_ids": {"type": "array", "items": {"type": "integer"}},
            "origin": {"type": "string", "enum": ["candidate", "inserted"]},
            "insert_reason": enum(INSERT_REASONS),
            "onset_modality": enum(ONSET),
            "step_caption": s,
            "evidence": s,
        },
        "required": ["t", "candidate_ids", "origin", "insert_reason", "onset_modality", "step_caption", "evidence"],
        "additionalProperties": False,
    }
    rejected = {
        "type": "object",
        "properties": {"candidate_id": {"type": "integer"}, "reason": enum(REJECT_REASONS)},
        "required": ["candidate_id", "reason"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "first_step_caption": s,
            "boundaries": {"type": "array", "items": boundary},
            "rejected_candidates": {"type": "array", "items": rejected},
            "note": s,
        },
        "required": ["first_step_caption", "boundaries", "rejected_candidates", "note"],
        "additionalProperties": False,
    }


# ---------------------------------------------------------------------------
# candidates
# ---------------------------------------------------------------------------
_SRC = {}


def sources():
    if not _SRC:
        man = {str(s["sample_id"]): s for p in MANIFESTS for s in json.load(open(p))}
        refs = {}
        for p in REFERENCES:
            for sid, e in json.load(open(p)).items():
                refs.setdefault(sid, e)
        raw, omni = {}, {}
        for s in SETS:
            raw.update(json.load(open(RAW_CANDIDATES[s])))
            for p in OMNI[s].glob("sample_*.json"):
                d = json.load(open(p))
                omni[str(d["sample_id"])] = [float(b["t_sec"]) for b in d["boundaries"]]
        _SRC.update(man=man, refs=refs, raw=raw, omni=omni, bench=json.load(open(BENCH)))
    return _SRC


def raw_clusters(sid, vote_only):
    """Raw signal clusters as (time points, signals). vote_only: >= 2 signals or the transcript."""
    out = []
    for c in sources()["raw"].get(sid, {}).get("candidates", []):
        sup = c["support"]
        if vote_only and not (len(sup) >= 2 or "transcript" in sup):
            continue
        ends = sorted({float(G.parse(x)) for x in c["t"].split("-")})
        out.append((ends, sup))
    return out


def build_candidates(sid):
    S = sources()
    s, ref = S["man"][sid], S["refs"].get(sid, {})
    lo, hi = s["answer_start_second"], s["answer_end_second"]
    tier = G.TIER_OF_GROUP.get(s["annotator_group"], "?")
    pool = []                                           # (time, source key)
    if tier == "A":
        if ref.get("gold") is None:
            raise RuntimeError(f"tier-A sample {sid} has no consensus")
        pool += [(float(x), "consensus") for x in ref["gold"]]
        pool += [(t, "omni") for t in S["omni"].get(sid, [])]
    else:
        for a, bs in (ref.get("human") or {}).items():
            pool += [(float(x), f"human:{a}") for x in bs]
        for ends, sup in raw_clusters(sid, vote_only=tier != "D"):
            pool += [(t, k) for t in ends for k in sup]   # a window keeps both ends

    pool = sorted((t, k) for t, k in pool if lo < t < hi)
    clusters, cur = [], []
    for t, k in pool:                                   # width-constrained, no chaining
        if cur and t - cur[0][0] > CLUSTER_TOL:
            clusters.append(cur); cur = []
        cur.append((t, k))
    if cur:
        clusters.append(cur)
    cands = []
    for i, cl in enumerate(clusters, 1):
        times = sorted(t for t, _ in cl)
        keys = {k for _, k in cl}
        annots = sorted(k.split(":", 1)[1] for k in keys if k.startswith("human:"))
        srcl = sorted(k for k in keys if not k.startswith("human:")) + (["annotator"] if annots else [])
        a, b = J.mmss(times[0]), J.mmss(times[-1])
        c = {"id": i, "t": a if a == b else f"{a}-{b}", "lo": int(round(times[0])), "hi": int(round(times[-1])),
             "sources": sorted(srcl)}
        if annots:
            c["annotators"] = annots
        cands.append(c)
    return {"sample_id": sid, "tier": tier, "question": s["question"], "lo": lo, "hi": hi,
            "video_id": S["bench"][sid]["video_id"], "candidates": cands}


def speech_words(video_id):
    """All timed words of a video in order, or None without a transcript."""
    for d in J.TRANSCRIPTS:
        p = d / f"{video_id}.json"
        if p.exists():
            break
    else:
        return None
    try:
        return [w for s in json.load(open(p))["segments"] for w in s["words"]]
    except Exception:
        return None


def in_span(w, lo, hi):
    return lo <= (w["start"] + w["end"]) / 2 < hi


def transcript_text(video_id, lo, hi):
    """The speech in [lo, hi), cut by word time, in lines ending at a sentence end or after LINE_SEC."""
    words = speech_words(video_id)
    if words is None:
        return "(transcript unavailable)"
    idx = [i for i, w in enumerate(words) if in_span(w, lo, hi)]
    if not idx:
        return "(no speech in the segment)"
    lines, cur = [], []
    for i in idx:
        if cur and words[i]["end"] - cur[0]["start"] > LINE_SEC:
            lines.append(cur)
            cur = []
        cur.append(words[i])
        if i == idx[-1] or words[i]["word"].endswith(SENTENCE_END):
            lines.append(cur)
            cur = []
    text = [" ".join(w["word"] for w in ln) for ln in lines]
    if idx[0] > 0 and not words[idx[0] - 1]["word"].endswith(SENTENCE_END):
        text[0] = "... " + text[0]
    if idx[-1] < len(words) - 1 and not words[idx[-1]]["word"].endswith(SENTENCE_END):
        text[-1] += " ..."
    return "\n".join(f"[{J.mmss(max(ln[0]['start'], lo))}-{J.mmss(min(ln[-1]['end'], hi))}] {t}"
                     for ln, t in zip(lines, text))


def content_words(text):
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 4} - LEAK_STOP


def caption_leaks(captions, video_id, lo, hi):
    """{caption index: words said just outside the segment and not inside it}. An upper estimate:
    such a word may also be shown on screen, so a hit is something to check, not an error."""
    words = speech_words(video_id) or []
    inside = content_words(" ".join(w["word"] for w in words if in_span(w, lo, hi)))
    near = content_words(" ".join(w["word"] for w in words if in_span(w, lo - LEAK_WINDOW, hi + LEAK_WINDOW)))
    leaks = {k: sorted(content_words(c) & (near - inside)) for k, c in enumerate(captions)}
    return {k: v for k, v in leaks.items() if len(v) >= LEAK_MIN}


def segment_frames(sid, tier, lo, hi, width):
    """The padded segment clip's frames that lie inside the segment."""
    frames = J.extract_frames(J.clip_path({"sample_id": int(sid), "tier": tier}),
                              max(0.0, lo - J.CLIP_PAD), hi - lo, width)
    return [f for f in frames if lo <= f[0] < hi]


def candidate_block(cands):
    if not cands:
        return "(no candidates)"
    # times only: sources and annotator ids stay in the request metadata
    # for analysis, never in the prompt (they bias the decision)
    out = [f"- C{c['id']}: {c['t']}" for c in cands]
    return "\n".join(out) + "\n(Cite candidates by their number: C3 is candidate_id 3.)"


# ---------------------------------------------------------------------------
# request
# ---------------------------------------------------------------------------
def build_params(sid, effort=EFFORT, width=J.FRAME_WIDTH, keep=False):
    rec = build_candidates(sid)
    lo, hi = rec["lo"], rec["hi"]
    frames = segment_frames(sid, rec["tier"], lo, hi, width)
    if not frames:
        raise RuntimeError("no decodable frames")
    content = []
    for t, data in frames:
        content.append({"type": "text", "text": f"Frame at {J.mmss(t)}:"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": J.base64.standard_b64encode(data).decode()}})
    content.append({"type": "text", "text": USER_TEMPLATE.format(
        question=rec["question"], seg_start=J.mmss(lo), seg_end=J.mmss(hi),
        candidate_block=candidate_block(rec["candidates"]),
        transcript=transcript_text(rec["video_id"], lo, hi))})
    params = {
        "model": MODEL, "max_tokens": MAX_TOKENS,
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": output_schema()}},
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": content}],
    }
    meta = {"n_frames": len(frames), "n_candidates": len(rec["candidates"]), "tier": rec["tier"],
            "lo": lo, "hi": hi, "candidates": rec["candidates"], "video_id": rec["video_id"]}
    return (params, meta, frames) if keep else (params, meta)


def select(args):
    S = sources()
    have = sorted((sid for sid in S["man"] if build_candidates(sid)["candidates"]), key=int)
    if args.ids:
        want = [x.strip() for x in args.ids.split(",") if x.strip()]
    elif args.ids_file:
        want = [x for x in Path(args.ids_file).read_text().replace(",", "\n").split() if x]
    elif args.pilot_per_tier:
        rng = random.Random(args.seed)
        want = []
        for tier in "ABCD":
            pool = [s for s in have if G.TIER_OF_GROUP.get(S["man"][s]["annotator_group"]) == tier]
            want += rng.sample(pool, min(args.pilot_per_tier, len(pool)))
    else:
        want = have
    missing = [s for s in want if s not in S["man"]]
    if missing:
        raise SystemExit(f"unknown sample ids: {missing[:10]}")
    return sorted(set(want), key=int)


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def sec(t):
    try:
        m, s = str(t).strip().split(":")
        return int(m) * 60 + int(s)
    except ValueError:
        return None


def validate(fusion, meta):
    """Flags only; nothing is dropped here. Returns (boundaries with t_sec, flags)."""
    flags, out = [], []
    cands = {c["id"]: c for c in meta["candidates"]}
    prev = None
    for b in fusion["boundaries"]:
        t = sec(b["t"])
        f = []
        if t is None or not (meta["lo"] < t < meta["hi"]):
            f.append("outside_segment")
        if prev is not None and t is not None and t <= prev:
            f.append("not_increasing")
        if b["origin"] == "candidate":
            if not b["candidate_ids"]:
                f.append("candidate_without_id")
            for cid in b["candidate_ids"]:
                c = cands.get(cid)
                if c is None:
                    f.append("unknown_candidate")
                elif t is not None and not (c["lo"] - MAX_ADJUST <= t <= c["hi"] + MAX_ADJUST):
                    f.append("far_from_cited_candidate")
            if b["insert_reason"] != "not_inserted":
                f.append("reason_on_candidate")
        else:
            if b["candidate_ids"]:
                f.append("inserted_with_ids")
            if b["insert_reason"] == "not_inserted":
                f.append("inserted_without_reason")
        out.append(dict(b, t_sec=t, flags=sorted(set(f))))
        flags += f
        prev = t if t is not None else prev
    used = {cid for b in fusion["boundaries"] for cid in b["candidate_ids"]}
    rej = {r["candidate_id"] for r in fusion["rejected_candidates"]}
    unaccounted = sorted(set(cands) - used - rej)
    if unaccounted:
        flags.append("unaccounted_candidates")
    if not fusion["first_step_caption"].strip() or any(not b["step_caption"].strip() for b in fusion["boundaries"]):
        flags.append("empty_caption")
    if caption_leaks([fusion["first_step_caption"]] + [b["step_caption"] for b in fusion["boundaries"]],
                     meta["video_id"], meta["lo"], meta["hi"]):
        flags.append("caption_speech_outside_segment")
    return out, sorted(set(flags)), unaccounted


def steps_of(first_caption, bounds, meta):
    """The step timeline: segment start, boundaries, segment end, each step with its caption."""
    marks = [meta["lo"]] + [b["t_sec"] for b in bounds] + [meta["hi"]]
    caps = [first_caption] + [b["step_caption"] for b in bounds]
    return [{"step_start": marks[i], "step_end": marks[i + 1], "step_start_mmss": J.mmss(marks[i]),
             "step_end_mmss": J.mmss(marks[i + 1]), "step_caption": caps[i]} for i in range(len(caps))]


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def save_result(run_dir, sid, status, msg=None, error=None, meta=None):
    res = {"sample_id": int(sid), "status": status}
    if msg is not None:
        text = "".join(b.text for b in msg.content if b.type == "text")
        res.update(model=msg.model, stop_reason=msg.stop_reason, usage=J._dump(msg.usage),
                   stop_details=J._dump(getattr(msg, "stop_details", None)),
                   thinking_summary="\n".join(b.thinking for b in msg.content if b.type == "thinking" and b.thinking),
                   raw_text=text)
        if msg.stop_reason == "refusal":
            res["status"] = "refusal"
        elif msg.stop_reason == "max_tokens":
            res["status"] = "max_tokens"
        else:
            try:
                fusion = json.loads(text)
                bounds, flags, unacc = validate(fusion, meta)
                res.update(fusion=dict(fusion, boundaries=bounds), flags=flags, unaccounted_candidates=unacc,
                           steps=steps_of(fusion["first_step_caption"], bounds, meta))
            except Exception as e:
                res.update(status="parse_error", error=f"{type(e).__name__}: {e}")
    if error is not None:
        res["error"] = error
    res["tier"] = (meta or {}).get("tier", "?")
    res["candidates"] = (meta or {}).get("candidates", [])
    d = run_dir / "results"
    d.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(d / f"sample_{sid}.json", "w"), indent=1, ensure_ascii=False)
    return res["status"]


def batch_dir(run):
    # batch JSONL files are large: set BATCH_ROOT to keep them on another disk
    if os.environ.get("BATCH_ROOT"):
        return Path(os.environ["BATCH_ROOT"]) / "opus_fusion" / run / "batches"
    return RUNS / run / "batches"


def cmd_render(a):
    d = OUT / "render"; d.mkdir(parents=True, exist_ok=True)
    (d / "system_prompt.md").write_text(SYSTEM_PROMPT)
    (d / "output_schema.json").write_text(json.dumps(output_schema(), indent=1))
    for sid in select(a):
        params, meta, frames = build_params(sid, a.effort, a.frame_width, keep=True)
        (d / f"sample_{sid}.md").write_text(
            f"# Sample {sid} (tier {meta['tier']})\n\n{meta['n_frames']} labelled frames "
            f"({J.mmss(frames[0][0])} to {J.mmss(frames[-1][0])}), then:\n\n"
            f"{params['messages'][0]['content'][-1]['text']}\n\n"
            "---\n## Candidate sources (for review only, NOT in the prompt)\n\n"
            + "\n".join(f"- C{c['id']} {c['t']}: {', '.join(c['sources'])}" for c in meta["candidates"]) + "\n")
        print(f"sample {sid}: {meta['n_candidates']} candidates, {meta['n_frames']} frames -> {d}/sample_{sid}.md")
    print(f"system prompt -> {d}/system_prompt.md")


def cmd_estimate(a):
    S = sources()
    ids = select(a)
    per_frame = -(-a.frame_width // 28) * -(-int(a.frame_width * 9 / 16) // 28)
    tin = sum(min(J.MAX_FRAMES, S["man"][s]["answer_end_second"] - S["man"][s]["answer_start_second"])
              * (per_frame + 8) + len(SYSTEM_PROMPT) // 4 + 1800 for s in ids)
    tout = len(ids) * a.out_tokens
    print(f"samples {len(ids)} | input ~{tin/1e6:.1f} MTok | output ~{tout/1e6:.1f} MTok (assumed {a.out_tokens}/sample)")
    print(f"projected Batch API cost ~${tin/1e6*J.PRICE_IN + tout/1e6*J.PRICE_OUT:,.0f}")


def cmd_test(a):
    run = RUNS / a.run
    client = J._client()
    for sid in select(a):
        params, meta = build_params(sid, a.effort, a.frame_width)
        with client.messages.stream(**params) as stream:
            msg = stream.get_final_message()
        st = save_result(run, sid, "succeeded", msg=msg, meta=meta)
        print(f"sample {sid}: {st} | in {msg.usage.input_tokens} out {msg.usage.output_tokens}")
    print(f"-> {run}/results")


def cmd_build(a):
    ids = select(a)
    run = RUNS / a.run; run.mkdir(parents=True, exist_ok=True)
    bdir = Path(a.batch_dir) if a.batch_dir else batch_dir(a.run)
    if bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True)
    json.dump({"model": MODEL, "effort": a.effort, "frame_width": a.frame_width, "n": len(ids),
               "batch_dir": str(bdir), "step_definition": "protocol/step_definition.md"},
              open(run / "config.json", "w"), indent=1)
    (run / "system_prompt.md").write_text(SYSTEM_PROMPT)
    (run / "ids.txt").write_text(",".join(ids))
    sources()                                       # load once before the workers start
    chunks, cur, size, metas, n_err = [], [], 0, {}, 0

    def flush():
        nonlocal cur, size
        if cur:
            p = bdir / f"chunk_{len(chunks):03d}.jsonl"
            p.write_text("".join(cur))
            chunks.append({"chunk": len(chunks), "path": str(p), "n": len(cur)})
            cur, size = [], 0

    with ThreadPoolExecutor(max_workers=a.workers) as ex:      # bounded: 12-core host
        futs = {ex.submit(build_params, sid, a.effort, a.frame_width): sid for sid in ids}
        for k, fut in enumerate(as_completed(futs), 1):
            sid = futs[fut]
            try:
                params, meta = fut.result()
                line = json.dumps({"custom_id": f"sample_{sid}", "params": params}) + "\n"
                if cur and (len(cur) >= J.MAX_BATCH_REQUESTS or size + len(line) > J.MAX_BATCH_BYTES):
                    flush()
                cur.append(line); size += len(line); metas[sid] = meta
            except Exception as e:
                n_err += 1
                print(f"  sample {sid}: ERROR {type(e).__name__}: {str(e)[:150]}")
            if k % 100 == 0:
                print(f"  built {k}/{len(ids)}", flush=True)
    flush()
    json.dump({"chunks": chunks, "batches": []}, open(run / "batch_manifest.json", "w"), indent=1)
    json.dump(metas, open(run / "request_meta.json", "w"))
    print(f"built {len(metas)} requests in {len(chunks)} chunk(s), {n_err} errors -> {bdir}")


def cmd_submit(a):
    run = RUNS / a.run
    m = json.load(open(run / "batch_manifest.json"))
    client = J._client()
    done = {b["chunk"] for b in m["batches"]}
    for ch in m["chunks"]:
        if ch["chunk"] in done:
            continue
        reqs = [json.loads(l) for l in open(ch["path"])]
        batch = client.messages.batches.create(requests=reqs)
        m["batches"].append({"chunk": ch["chunk"], "batch_id": batch.id, "status": batch.processing_status})
        json.dump(m, open(run / "batch_manifest.json", "w"), indent=1)
        print(f"chunk {ch['chunk']}: {batch.id} ({len(reqs)} requests)")


def cmd_poll(a):
    run = RUNS / a.run
    m = json.load(open(run / "batch_manifest.json"))
    client = J._client()
    for b in m["batches"]:
        r = client.messages.batches.retrieve(b["batch_id"])
        b["status"] = r.processing_status
        c = r.request_counts
        print(f"chunk {b['chunk']}: {r.processing_status} | processing {c.processing} succeeded {c.succeeded} "
              f"errored {c.errored} expired {c.expired} canceled {c.canceled}")
    json.dump(m, open(run / "batch_manifest.json", "w"), indent=1)


def cmd_fetch(a):
    run = RUNS / a.run
    m = json.load(open(run / "batch_manifest.json"))
    metas = json.load(open(run / "request_meta.json"))
    client = J._client()
    tally, failed = Counter(), []
    for b in m["batches"]:
        if b.get("status") != "ended":
            print(f"chunk {b['chunk']}: not ended ({b.get('status')}) - run poll first"); continue
        for r in client.messages.batches.results(b["batch_id"]):
            sid = r.custom_id.replace("sample_", "")
            if r.result.type == "succeeded":
                st = save_result(run, sid, "succeeded", msg=r.result.message, meta=metas.get(sid))
            else:
                st = save_result(run, sid, r.result.type, error=J._dump(getattr(r.result, "error", None)),
                                 meta=metas.get(sid))
            tally[st] += 1
            if st != "succeeded":
                failed.append(sid)
    (run / "failed_ids.txt").write_text(",".join(sorted(failed, key=int)))
    print(f"results: {dict(tally)} -> {run}/results")


def cmd_summarize(a):
    run = RUNS / a.run
    res = [json.load(open(p)) for p in sorted((run / "results").glob("sample_*.json"))]
    ok = [r for r in res if r["status"] == "succeeded"]
    B_ = [b for r in ok for b in r["fusion"]["boundaries"]]
    L = [f"# Opus fusion - run `{a.run}`\n",
         f"Samples {len(res)}: {dict(Counter(r['status'] for r in res))}\n",
         f"Boundaries {len(B_)} ({len(B_) / max(len(ok), 1):.2f}/sample)\n"]
    L.append("- origin: " + ", ".join(f"{k} {v}" for k, v in Counter(b["origin"] for b in B_).most_common()))
    L.append("- insert_reason (inserted only): " + ", ".join(
        f"{k} {v}" for k, v in Counter(b["insert_reason"] for b in B_ if b["origin"] == "inserted").most_common()))
    L.append("- onset_modality: " + ", ".join(f"{k} {v}" for k, v in Counter(b["onset_modality"] for b in B_).most_common()))
    L.append("- rejected candidates by reason: " + ", ".join(
        f"{k} {v}" for k, v in Counter(x["reason"] for r in ok for x in r["fusion"]["rejected_candidates"]).most_common()))
    keep = defaultdict(lambda: [0, 0])
    for r in ok:
        used = {cid for b in r["fusion"]["boundaries"] for cid in b["candidate_ids"]}
        for c in r["candidates"]:
            for s in c["sources"]:
                keep[s][0] += 1; keep[s][1] += c["id"] in used
    L.append("- candidates used, by source: " + ", ".join(
        f"{s} {100 * k / n:.0f}% of {n}" for s, (n, k) in sorted(keep.items())))
    L.append("- validity flags: " + (", ".join(f"{k} {v}" for k, v in Counter(f for r in ok for f in r["flags"]).most_common()) or "none"))
    words = [len(st["step_caption"].split()) for r in ok for st in r["steps"]]
    if words:
        L.append(f"- captions: {len(words)}, {sum(words) / len(words):.1f} words on average, "
                 f"median {sorted(words)[len(words) // 2]}")
    by_tier = defaultdict(list)
    for r in ok:
        by_tier[r.get("tier", "?")].append(len(r["steps"]))
    L.append("- steps per sample by tier: " + ", ".join(
        f"{t} {sum(v) / len(v):.2f} (n={len(v)})" for t, v in sorted(by_tier.items())))
    L.append(f"- samples with no boundary (one step): {sum(1 for r in ok if not r['fusion']['boundaries'])}")
    refs = sources()["refs"]
    tA = [(sorted(b["t_sec"] for b in r["fusion"]["boundaries"] if b["t_sec"] is not None), refs[str(r["sample_id"])]["gold"])
          for r in ok if refs.get(str(r["sample_id"]), {}).get("gold")]
    if tA:
        sys.path.insert(0, str(B / "set_BCD/visual_change/scripts"))
        import eval_boundaries as E  # noqa: E402
        for tol in (2.0, 3.0):
            m = [E.match_f1(p, g, tol) for p, g in tA]
            L.append(f"- tier A vs consensus @{tol:g}s (n={len(tA)}): P {sum(x[0] for x in m)/len(m):.3f} "
                     f"R {sum(x[1] for x in m)/len(m):.3f} F1 {sum(x[2] for x in m)/len(m):.3f}")
    u = Counter()
    for r in ok:
        for k, v in (r.get("usage") or {}).items():
            if isinstance(v, int):
                u[k] += v
    if u:
        L.append(f"- tokens: input {u['input_tokens']:,}, output {u['output_tokens']:,} "
                 f"(~${u['input_tokens']/1e6*J.PRICE_IN + u['output_tokens']/1e6*J.PRICE_OUT:,.2f} at batch prices)")
    (run / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def cmd_leakcheck(a):
    run = RUNS / a.run
    bench = sources()["bench"]
    hits, n, n_caps = {}, 0, 0
    for p in sorted((run / "results").glob("sample_*.json")):
        r = json.load(open(p))
        if r["status"] != "succeeded" or len(r["steps"]) < 2:
            continue
        n += 1
        leaks = caption_leaks([st["step_caption"] for st in r["steps"]], bench[str(r["sample_id"])]["video_id"],
                              r["steps"][0]["step_start"], r["steps"][-1]["step_end"])
        if leaks:
            hits[r["sample_id"]] = {k + 1: {"caption": r["steps"][k]["step_caption"], "words": v} for k, v in leaks.items()}
            n_caps += len(leaks)
    json.dump(hits, open(run / "caption_leaks.json", "w"), indent=1, ensure_ascii=False)
    print(f"{a.run}: {len(hits)} of {n} samples, {n_caps} captions -> {run}/caption_leaks.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def sel(p):
        p.add_argument("--ids", default=""); p.add_argument("--ids-file", default="")
        p.add_argument("--pilot-per-tier", type=int, default=0); p.add_argument("--seed", type=int, default=0)
        p.add_argument("--effort", default=EFFORT, choices=["low", "medium", "high", "xhigh", "max"])
        p.add_argument("--frame-width", type=int, default=J.FRAME_WIDTH)

    p = sub.add_parser("render"); sel(p)
    p = sub.add_parser("estimate"); sel(p); p.add_argument("--out-tokens", type=int, default=3500)
    p = sub.add_parser("test"); sel(p); p.add_argument("--run", required=True)
    p = sub.add_parser("build"); sel(p); p.add_argument("--run", required=True)
    p.add_argument("--workers", type=int, default=5); p.add_argument("--batch-dir", default="")
    for name in ("submit", "poll", "fetch", "summarize", "leakcheck"):
        sub.add_parser(name).add_argument("--run", required=True)
    a = ap.parse_args()
    {"render": cmd_render, "estimate": cmd_estimate, "test": cmd_test, "build": cmd_build, "submit": cmd_submit,
     "poll": cmd_poll, "fetch": cmd_fetch, "summarize": cmd_summarize, "leakcheck": cmd_leakcheck}[a.cmd](a)


if __name__ == "__main__":
    main()
