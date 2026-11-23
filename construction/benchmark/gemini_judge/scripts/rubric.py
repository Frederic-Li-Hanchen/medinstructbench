"""
The review rubric -- the single source of truth for BOTH the Gemini judge
(judge_gemini.py) and the human reviewers (`python3 rubric.py --guideline`
writes protocol/human_review_guideline.md), so the two apply the same rubrics
and the same ratings.

The 7 step rules and 3 caption rules are grouped
into 5 rubrics, because 10 rules are too many for human reviewers. The rule texts
are imported verbatim from opus_fuse.py and printed once, before any check, so every
check can use all of them; each rubric names its rules. Each rubric is rated 2 / 1 / 0
with its own definitions. The demonstration check comes first, and `no` skips the
rubrics. A caption may leave out actions, details or tips: only what it states
is judged. No worked examples are given. S6 is not printed or rated: the steps tile by
construction.

The judge lists problems with their severity and gives no rating: aggregate.py calculates
2 / 1 / 0 from the list by the definitions here, and humans rate with the numbers. All rubrics
are required; the code ignores them when demonstration = no.

The return of one movement (raise then lower) is part of one step; two different actions
alternating stay separate steps, as S3 says.

aggregate.py checks each answer against this file (rule cited, rule quote,
evidence time, rating consistent with the problems) and computes the decision
from the ratings.
"""

import importlib.util
import re
from pathlib import Path

B = Path(__file__).resolve().parents[2]             # benchmark/ root


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_fuse = _load(B / "opus_fusion/scripts/opus_fuse.py", "opus_fuse")

TIMING_TOLERANCE_SEC = 2
MANY_SMALL = 3             # this many small problems in one rubric rate it 0
MIN_QUOTE_WORDS = 3


# ---- verbatim rule texts (imported, never retyped) ---------------------------
def _parse_rules():
    head, body = _fuse.STEP_DEFINITION.split("\n\n", 1)
    rules = {f"S{m[1]}": m[2].strip() for m in re.finditer(r"(?ms)^(\d)\. (.*?)(?=^\d\. |\Z)", body)}
    assert sorted(rules) == [f"S{k}" for k in range(1, 8)], sorted(rules)
    caps = re.findall(r"(?m)^   - (.*)$", _fuse.CAPTION_RULES)
    assert len(caps) == 3, caps
    rules.update({f"C{k}": c for k, c in enumerate(caps, 1)})
    title, sides, repeats, interrupted = rules["S3"].split("\n")
    assert all(x.startswith("   - ") for x in (sides, repeats, interrupted))
    return head, rules, "\n".join((title, sides, interrupted)), "\n".join((title, repeats))


STEP_HEAD, RULES, _S3_SEPARATE, _S3_ONE_STEP = _parse_rules()

RUBRICS = [
    {"id": "step_completeness", "name": "Step Completeness",
     "question": "Does every distinct instruction have its own step?",
     "applies": "S1, S2, S3 (a different side or item; interrupted repetitions), S4",
     "scope": "Content that S3 (uninterrupted repetitions) or S7 says is not a separate step needs no step of its own. "
              "The return of one movement (lowering after raising, straightening after bending) is part of that "
              "movement's step.",
     "rules": {"S1": RULES["S1"], "S2": RULES["S2"], "S3": _S3_SEPARATE, "S4": RULES["S4"]},
     "good": "Every distinct instruction in the segment has its own step.",
     "small": "closely related actions of one task share a step.",
     "serious": "a distinct exercise, task, body side or item has no step of its own.",
     "location": "step", "fix": "the time the missing step starts (MM:SS)", "fix_time": True,
     "no_evidence_time": True},             # the fix carries the time
    {"id": "step_validity", "name": "Step Validity",
     "question": "Is every step a real instruction, not a tip, parameter or repetition split off?",
     "applies": "S3 (uninterrupted repetitions), S7",
     "scope": "An instruction that is only spoken or shown as on-screen text is a real step (S4).",
     "rules": {"S3": _S3_ONE_STEP, "S7": RULES["S7"]},
     "good": "Every step gives a new instruction.",
     "small": "a tip, warning, condition, parameter, optional alternative, or the return of a movement is split off "
              "from its instruction.",
     "serious": "a run of identical repetitions is divided into several steps, or a step gives no instruction at all.",
     "location": "boundary", "fix": "which boundary to remove, in a few words", "fix_time": False},
    {"id": "boundary_timing", "name": "Boundary Timing",
     "question": f"Does each step start when it first appears, within about {TIMING_TOLERANCE_SEC} seconds?",
     "applies": "S5", "scope": "",
     "rules": {"S5": RULES["S5"]},
     "good": f"Every boundary is within about {TIMING_TOLERANCE_SEC} seconds of the first appearance of its step.",
     "small": f"a boundary is more than about {TIMING_TOLERANCE_SEC} seconds off, and each instruction is still in "
              "its own step.",
     "serious": "a boundary is so far off that an instruction falls in a neighbouring step's time range.",
     "location": "boundary", "fix": "the time the step first appears (MM:SS)", "fix_time": True},
    {"id": "caption_accuracy", "name": "Caption Accuracy",
     "question": "Is what each caption states right for its own time range?",
     "applies": "C1", "scope": "",
     "rules": {"C1": RULES["C1"]},
     "good": "Everything each caption states is shown or said in its own time range. An action or position that is "
             "present in the time range counts as shown, even if it began earlier. A caption may leave out actions, "
             "details or tips: what it leaves out is not a problem.",
     "small": "a stated detail is imprecise, and the instruction is right.",
     "serious": "a caption states a wrong action, side, body part or number, or something not shown or said in its "
                "own time range.",
     "location": "step", "fix": "a corrected caption", "fix_time": False,
     "no_evidence_time": True},             # full run: 48 answers named the caption's words but no time
    {"id": "caption_form", "name": "Caption Form",
     "question": "Is each caption one clear, imperative sentence with correct terms?",
     "applies": "C2, C3", "scope": "",
     "rules": {"C2": RULES["C2"], "C3": RULES["C3"]},
     "good": "Each caption is one clear, imperative sentence with correct terms. It may keep or leave out reasons, "
             "details and parameters. A caption is not wordy just because it keeps them.",
     "small": "a caption is wordy, awkward or not imperative, and still understandable.",
     "serious": "a caption gives no instruction, or uses a misleading medical term.",
     "location": "step", "fix": "a corrected caption", "fix_time": False, "no_evidence_time": True},   # about the wording
]
BY_ID = {r["id"]: r for r in RUBRICS}
RUBRIC_IDS = [r["id"] for r in RUBRICS]
assert {x for r in RUBRICS for x in r["rules"]} == set(RULES) - {"S6"}     # every rule but S6 belongs to a rubric
SKIP_RUBRICS = "no"        # with this demonstration answer the rubrics are not rated

DEMONSTRATION = {
    "question": "Is the procedure demonstrated anywhere in the segment? A single step may be only spoken or shown as "
                "text (S4), but a segment with no demonstration at all is not usable.",
    "labels": [("yes", "At least part of the segment shows it being performed (people, hands, equipment, or an "
                       "animation)."),
               ("no", "Only slides, on-screen text, or talking, throughout the segment."),
               ("unsure", "The video does not let you decide.")],
}


def rating_of(problems):
    """The rating the definitions give for a list of problems."""
    if not problems:
        return 2
    many = len(problems) >= MANY_SMALL
    return 0 if many or any(p["severity"] == "serious" for p in problems) else 1


def flatten(j):
    """All problems of a judgment, each with its rubric and location kind."""
    return [dict(p, rubric=rid, location=BY_ID[rid]["location"])
            for rid in RUBRIC_IDS if rid in j for p in j[rid]["problems"]]


# ---- rendering -------------------------------------------------------------
def _rubric_card(k, r, h, numbers):
    scope = f" {r['scope']}" if r["scope"] else ""
    head = f"""{h} Rubric {k}: {r['name']}

**{r['question']}**

Rules: {r['applies']}.{scope}
"""
    if numbers:                             # humans rate
        return f"""{head}
Rating:
- `2`: {r['good']}
- `1`: 1 or {MANY_SMALL - 1} small problems. Small: {r['small']}
- `0`: Any serious problem, or {MANY_SMALL} or more small problems. Serious: {r['serious']}"""
    return f"""{head}
- No problem: {r['good']}
- `small` problem: {r['small']}
- `serious` problem: {r['serious']}"""


def render_rules(heading_level=2):
    """All the rules, verbatim, each once: identical text for the judge and for humans."""
    h = "#" * heading_level
    steps = "\n".join(f"{x}. {RULES[x]}" for x in sorted(RULES) if x[0] == "S" and x != "S6")
    caps = "\n".join(f"{x}. {RULES[x]}" for x in sorted(RULES) if x[0] == "C")
    return f"""{h} The step rules

{STEP_HEAD}

{steps}

{h} The caption rules

{caps}"""


def render_cards(heading_level=3, numbers=False):
    """The demonstration check and the 5 rubrics: the same definitions for the judge (problems) and humans (ratings)."""
    h = "#" * heading_level
    demo = "\n".join(f"- `{n}`: {d}" for n, d in DEMONSTRATION["labels"])
    cards = "\n\n".join(_rubric_card(k, r, h, numbers) for k, r in enumerate(RUBRICS, 1))
    return f"""{h} First: the demonstration check

**{DEMONSTRATION['question']}**

{demo}

{cards}"""


def render_answer_md(heading_level=2):
    """How the judge answers."""
    h = "#" * heading_level
    fixes = "\n".join(f"  - {r['name']}: {r['fix']}" for r in RUBRICS)
    where = "\n".join(f"  - {r['name']}: the {r['location']} number" for r in RUBRICS)
    return f"""{h} How to judge

Judge only against the rules above. Anything those rules and the definitions in the rubrics do not name is not a problem, however much you would prefer it otherwise. A sample that breaks a rule has a problem, however consistently it does so across the segment.

Answer the demonstration check first. If the answer is `{SKIP_RUBRICS}`, stop there: give every rubric an empty problem list, and say why in `note`. Otherwise take the rubrics one by one, in order. For each rubric, go through all the steps or boundaries of the sample against the rules it names, and list the problems; leave the list empty if there are none. Report each problem under one rubric only.

Each problem has:
- `rule`: the rule it breaks, one of those this rubric names
- `rule_quote`: the words of that rule that it breaks, copied exactly, at least {MIN_QUOTE_WORDS} words. If you cannot quote a rule for it, it is not a problem.
- `location_id`:
{where}
- `severity`: `small` or `serious`, as defined in this rubric
- `evidence`: what is heard (quote the words) or seen, and when (MM:SS)
- `suggested_fix`:
{fixes}

In `note`, give one or two sentences on the main problems, or on why the rubrics were skipped."""


# ---- output schema (structured outputs) ------------------------------------
def output_schema():
    """JSON schema for the judge's answer (Gemini `responseJsonSchema`), in judging order: the demonstration check,
    then each rubric's problems, then the note. Quotes and times are checked, and ratings calculated, in aggregate.py."""
    s = {"type": "string"}

    def rubric(r):
        problem = {"type": "object",
                   "properties": {"rule": {"type": "string", "enum": list(r["rules"])}, "rule_quote": s,
                                  "location_id": {"type": "integer"},
                                  "severity": {"type": "string", "enum": ["small", "serious"]},
                                  "evidence": s, "suggested_fix": s},
                   "required": ["rule", "rule_quote", "location_id", "severity", "evidence", "suggested_fix"]}
        return {"type": "object", "properties": {"problems": {"type": "array", "items": problem}},
                "required": ["problems"]}

    props = {"demonstration": {"type": "string", "enum": [n for n, _ in DEMONSTRATION["labels"]]}}
    props.update({r["id"]: rubric(r) for r in RUBRICS})
    props["note"] = s
    return {"type": "object", "properties": props, "required": list(props)}


# ---- human guideline -------------------------------------------------------
def render_guideline():
    return f"""# Human review guideline

Generated from `gemini_judge/scripts/rubric.py`, the same rubrics and ratings the LLM judge
(Gemini 3.1 Pro) applies. Do not edit this file by hand; edit `rubric.py` and regenerate
(`python3 rubric.py --guideline`).

## What you review

Each sample is a question, the segment of a video selected as its answer, and a proposed division of
that segment into steps, each with a one-sentence caption. An *interior boundary* is the time where one
step ends and the next begins. Watch the segment **with audio**: a step may be only spoken or shown as
on-screen text. You do not see which model proposed the steps.

## How to review

Read the rules, then answer the demonstration check. If it is `no`, stop: the sample is proposed for
rejection. Otherwise rate the rubrics one by one, in order. Whenever a rating is below 2, note where the
problem is and how to fix it.

{render_rules(2)}

## The checks

{render_cards(3, numbers=True)}
"""


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--guideline", action="store_true", help="write protocol/human_review_guideline.md")
    ap.add_argument("--schema", action="store_true", help="print the output JSON schema")
    a = ap.parse_args()
    if a.guideline:
        p = Path(__file__).resolve().parents[2] / "protocol/human_review_guideline.md"
        p.write_text(render_guideline())
        print(f"-> {p}")
    elif a.schema:
        print(json.dumps(output_schema(), indent=1))
    else:
        print(render_rules() + "\n\n" + render_cards() + "\n\n" + render_answer_md())
