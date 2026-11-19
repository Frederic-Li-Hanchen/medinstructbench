"""Prompt of the paper (system + user message), shared by training, inference and the baselines.

Modalities: "av" (audio and video), "a" (audio only), "v" (video only), and "t" (timestamped
transcript, used by the ASR + LLM cascade baselines). The clip bounds passed to user_prompt are
the ones the model sees: in the paper, clip-relative ("00:00" to the clip duration), with the
predicted timestamps shifted back to video time after parsing.
"""

MODALITIES = ("av", "a", "v", "t")

_SYSTEM_HEAD = (
    "You are an expert Health & Medical Video Data Creator. Your task is to generate the \"Ground Truth\" "
    "step segmentation (timelines and captions) for health-related instructional videos.\n\n"
)
_SYSTEM_TAIL = """

**Output Schema:**
You must output ONLY valid JSON in the exact format below. Do not include markdown formatting, code fences, or any commentary outside the JSON.

{
  "steps_list": [
    {
      "step_caption": "string",
      "step_caption_start": "MM:SS",
      "step_caption_end": "MM:SS"
    }
  ]
}"""
_SYSTEM_SOURCE = {
    "av": "You analyze the video BOTH visually AND acoustically. The video clip you receive is the "
          "absolute source of truth for both step content and step timing.",
    "a":  "You analyze the audio track of the video acoustically; you do not see the video frames. The "
          "audio clip you receive is the absolute source of truth for both step content and step timing.",
    "v":  "You analyze the video visually; you do not hear its audio track. The video clip you receive "
          "is the absolute source of truth for both step content and step timing.",
    "t":  "You analyze a timestamped transcript of the video's speech; you neither see nor hear the "
          "video. The transcript you receive is the absolute source of truth for both step content and "
          "step timing.",
}

# User-message templates per modality ({question}, {segment_start}, {segment_end}).
_USER = {
    "av": """\
Instruction:
Your goal is to generate a comprehensive, step-by-step guide to answer the question: **"{question}"**.
You must perform a multi-step analysis to derive the Ground Truth from the provided video. Analyze the video clip BOTH visually AND acoustically.

**Input Context:**
1. **The Question:** "{question}"
2. **Video Clip:** A pre-trimmed clip that runs from {segment_start} to {segment_end}. This entire clip is the relevant segment — there is no preamble before it and no postscript after it. The first frame is {segment_start} and the last frame is {segment_end}. The video clip is the **Absolute Source of Truth** for content and timing. Do NOT reference any time outside [{segment_start}, {segment_end}].

**Execution Workflow:**
1. **Video Verification:** Watch the entire video clip from {segment_start} to {segment_end}. Identify where step transitions occur to answer the question.
2. **Caption Generation:** Generate the step caption for each verified step segment.
   - Ensure the caption matches the action shown *exactly* in that time range; if the instruction is only spoken or shown as on-screen text, caption that instruction.
   - Use clear, concise, **imperative natural language** with correct health/medical terminology where applicable.
   - Caption the instruction itself in **one succinct imperative sentence**. Explanations, reasons or contextual information may be left out.

**Definition of a "Well-Formed Step" (apply strictly):**
A step is one instruction of the procedure: it directs one sub-goal and can be stated as a **single, clear, imperative sentence**.
1. **Atomic Instruction:** Each step is exactly ONE instruction. If a time range contains actions that would each need their own imperative sentence, they are SEPARATE steps — split them, even if each is brief or they are closely related.
2. **Do Not Merge Distinct Instructions:** Never bundle multiple distinct instructions into one step, and never skip a distinct instruction because it is short.
3. **Repetitions, Sides and Items:**
   - Performing the same action on a DIFFERENT body side or a DIFFERENT item (the other leg, the other arm, the next strap, the next finger) is a SEPARATE step.
   - Uninterrupted, consecutive repetitions of the identical action in place (breathing cycles, a continuous run of compressions, repeated stirring) are ONE step.
   - If a repetition sequence is interrupted by any other action, the interruption and the resumed repetitions are SEPARATE steps.
4. **Any Modality Counts:** An instruction of the procedure is a step whether it is performed on screen, spoken, or shown as on-screen text.
5. **Step Onset:** A step begins at the **first** moment it appears in any modality — when it is first announced or spoken, first shown as on-screen text, or first performed, whichever comes earliest. It ends where the next step begins.
6. **Strict Continuity:**
   - Start time of Step N must EXACTLY equal end time of Step N-1 (no gaps, no overlaps).
   - First step MUST start exactly at {segment_start}.
   - Last step MUST end exactly at {segment_end}.
7. **Content That Is Not a Step:** Speech or on-screen text that does not provide any new instruction is NOT a separate step. This includes explanations, reasons, tips, warnings, conditions ("if it hurts, ..."), optional alternatives ("you can also ..."), and parameters for the current instruction (how long to hold, how many repetitions). It belongs to the step it refers to. An optional alternative becomes its own step only if it is also carried out as a separate action. Content not related to any action (a greeting, an introduction, a closing remark) belongs to the step that follows it, or to the last step at the end of the clip.

Produce output EXACTLY in the defined JSON structure.""",
    "a": """\
Instruction:
Your goal is to generate a comprehensive, step-by-step guide to answer the question: **"{question}"**.
You must perform a multi-step analysis to derive the Ground Truth from the provided audio. Analyze the audio clip acoustically.

**Input Context:**
1. **The Question:** "{question}"
2. **Audio Clip:** A pre-trimmed clip of the video's audio track that runs from {segment_start} to {segment_end}. This entire clip is the relevant segment — there is no preamble before it and no postscript after it. The clip starts at {segment_start} and ends at {segment_end}. The audio clip is the **Absolute Source of Truth** for content and timing. Do NOT reference any time outside [{segment_start}, {segment_end}].

**Execution Workflow:**
1. **Audio Verification:** Listen to the entire audio clip from {segment_start} to {segment_end}. Identify where step transitions occur to answer the question.
2. **Caption Generation:** Generate the step caption for each verified step segment.
   - Ensure the caption matches the instruction given *exactly* in that time range.
   - Use clear, concise, **imperative natural language** with correct health/medical terminology where applicable.
   - Caption the instruction itself in **one succinct imperative sentence**. Explanations, reasons or contextual information may be left out.

**Definition of a "Well-Formed Step" (apply strictly):**
A step is one instruction of the procedure: it directs one sub-goal and can be stated as a **single, clear, imperative sentence**.
1. **Atomic Instruction:** Each step is exactly ONE instruction. If a time range contains actions that would each need their own imperative sentence, they are SEPARATE steps — split them, even if each is brief or they are closely related.
2. **Do Not Merge Distinct Instructions:** Never bundle multiple distinct instructions into one step, and never skip a distinct instruction because it is short.
3. **Repetitions, Sides and Items:**
   - Performing the same action on a DIFFERENT body side or a DIFFERENT item (the other leg, the other arm, the next strap, the next finger) is a SEPARATE step.
   - Uninterrupted, consecutive repetitions of the identical action in place (breathing cycles, a continuous run of compressions, repeated stirring) are ONE step.
   - If a repetition sequence is interrupted by any other action, the interruption and the resumed repetitions are SEPARATE steps.
4. **Spoken Instructions Count:** An instruction of the procedure is a step as soon as it is spoken, even if it is not described as being performed.
5. **Step Onset:** A step begins at the **first** moment it is announced or spoken. It ends where the next step begins.
6. **Strict Continuity:**
   - Start time of Step N must EXACTLY equal end time of Step N-1 (no gaps, no overlaps).
   - First step MUST start exactly at {segment_start}.
   - Last step MUST end exactly at {segment_end}.
7. **Content That Is Not a Step:** Speech that does not provide any new instruction is NOT a separate step. This includes explanations, reasons, tips, warnings, conditions ("if it hurts, ..."), optional alternatives ("you can also ..."), and parameters for the current instruction (how long to hold, how many repetitions). It belongs to the step it refers to. An optional alternative becomes its own step only if it is also carried out as a separate action. Content not related to any action (a greeting, an introduction, a closing remark) belongs to the step that follows it, or to the last step at the end of the clip.

Produce output EXACTLY in the defined JSON structure.""",
    "v": """\
Instruction:
Your goal is to generate a comprehensive, step-by-step guide to answer the question: **"{question}"**.
You must perform a multi-step analysis to derive the Ground Truth from the provided video. Analyze the video clip visually.

**Input Context:**
1. **The Question:** "{question}"
2. **Video Clip:** A pre-trimmed clip that runs from {segment_start} to {segment_end}. This entire clip is the relevant segment — there is no preamble before it and no postscript after it. The first frame is {segment_start} and the last frame is {segment_end}. The video clip is the **Absolute Source of Truth** for content and timing. Do NOT reference any time outside [{segment_start}, {segment_end}].

**Execution Workflow:**
1. **Video Verification:** Watch the entire video clip from {segment_start} to {segment_end}. Identify where step transitions occur to answer the question.
2. **Caption Generation:** Generate the step caption for each verified step segment.
   - Ensure the caption matches the action shown *exactly* in that time range; if the instruction is only shown as on-screen text, caption that instruction.
   - Use clear, concise, **imperative natural language** with correct health/medical terminology where applicable.
   - Caption the instruction itself in **one succinct imperative sentence**. Explanations, reasons or contextual information may be left out.

**Definition of a "Well-Formed Step" (apply strictly):**
A step is one instruction of the procedure: it directs one sub-goal and can be stated as a **single, clear, imperative sentence**.
1. **Atomic Instruction:** Each step is exactly ONE instruction. If a time range contains actions that would each need their own imperative sentence, they are SEPARATE steps — split them, even if each is brief or they are closely related.
2. **Do Not Merge Distinct Instructions:** Never bundle multiple distinct instructions into one step, and never skip a distinct instruction because it is short.
3. **Repetitions, Sides and Items:**
   - Performing the same action on a DIFFERENT body side or a DIFFERENT item (the other leg, the other arm, the next strap, the next finger) is a SEPARATE step.
   - Uninterrupted, consecutive repetitions of the identical action in place (breathing cycles, a continuous run of compressions, repeated stirring) are ONE step.
   - If a repetition sequence is interrupted by any other action, the interruption and the resumed repetitions are SEPARATE steps.
4. **On-Screen Text Counts:** An instruction of the procedure is a step whether it is performed on screen or shown as on-screen text.
5. **Step Onset:** A step begins at the **first** moment it appears on screen — when it is first shown as on-screen text or first performed, whichever comes earliest. It ends where the next step begins.
6. **Strict Continuity:**
   - Start time of Step N must EXACTLY equal end time of Step N-1 (no gaps, no overlaps).
   - First step MUST start exactly at {segment_start}.
   - Last step MUST end exactly at {segment_end}.
7. **Content That Is Not a Step:** On-screen text that does not provide any new instruction is NOT a separate step. This includes explanations, reasons, tips, warnings, conditions ("if it hurts, ..."), optional alternatives ("you can also ..."), and parameters for the current instruction (how long to hold, how many repetitions). It belongs to the step it refers to. An optional alternative becomes its own step only if it is also carried out as a separate action. Content not related to any action (a title, an introduction, a closing scene) belongs to the step that follows it, or to the last step at the end of the clip.

Produce output EXACTLY in the defined JSON structure.""",
}
# Transcript modality ("t", ASR + LLM cascade): the audio template, with the input described as a
# transcript; the transcript itself is inserted after the input context.
_TRANSCRIPT_EDITS = [
    ("derive the Ground Truth from the provided audio. Analyze the audio clip acoustically.",
     "derive the Ground Truth from the provided transcript. Analyze the timestamped transcript of the clip."),
    ("2. **Audio Clip:** A pre-trimmed clip of the video's audio track that runs from {segment_start} to "
     "{segment_end}.",
     "2. **Transcript:** A timestamped transcript of the speech in a pre-trimmed clip that runs from "
     "{segment_start} to {segment_end}, given below. Timestamps are relative to the start of the clip."),
    (" The clip starts at {segment_start} and ends at {segment_end}. The audio clip is the",
     " The transcript is the"),
    ("1. **Audio Verification:** Listen to the entire audio clip from",
     "1. **Transcript Verification:** Read the entire transcript from"),
]


def system_prompt(modality: str) -> str:
    """System message for a modality."""
    if modality not in MODALITIES:
        raise ValueError(f"modality must be one of {MODALITIES}")
    return _SYSTEM_HEAD + _SYSTEM_SOURCE[modality] + _SYSTEM_TAIL


def user_prompt(question: str, segment_start: str, segment_end: str, modality: str,
                transcript: str | None = None) -> str:
    """User message for one clip. `transcript` is required for (and only used by) modality "t"."""
    if modality not in MODALITIES:
        raise ValueError(f"modality must be one of {MODALITIES}")
    if modality == "t":
        if transcript is None:
            raise ValueError('modality "t" needs a transcript')
        template = _USER["a"]
        for old, new in _TRANSCRIPT_EDITS:
            assert template.count(old) == 1, old
            template = template.replace(old, new)
        template = template.replace("\n\n**Execution Workflow:**",
                                    "{context_block}\n\n**Execution Workflow:**", 1)
        context_block = f"\n\nTranscript:\n{transcript}"
    else:
        template = _USER[modality]
        context_block = ""
    return template.format(question=question, segment_start=segment_start,
                           segment_end=segment_end, context_block=context_block)
