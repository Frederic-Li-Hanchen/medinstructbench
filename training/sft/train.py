"""
SFT (supervised fine-tuning) of Qwen2.5-Omni on MedInstruct10K.

Trains the model to produce the ground-truth steps (JSON, clip-relative timestamps) for a clip
and its question. The merged SFT model is the initial policy and reference model of GRPO.

Usage (the paper's runs used 3 GPUs; see training/README.md):

    torchrun --nproc_per_node=3 training/sft/train.py training/configs/sft_7b_av.yaml \\
        --model_name_or_path <Qwen2.5-Omni-7B> --output_dir runs/sft_7b_av

A YAML file given as first argument provides the arguments; command-line arguments after it
override them. After training, merge the adapter with training/merge_lora.py.
"""

from __future__ import annotations

import logging
import sys
import warnings

# ── Suppress noisy recurring warnings (same as grpo/train.py) ────────────────
logging.getLogger("root").addFilter(
    type("_F", (logging.Filter,), {
        "filter": lambda self, r: "System prompt modified" not in r.getMessage()
    })()
)
warnings.filterwarnings("ignore", message=".*PySoundFile failed.*")
warnings.filterwarnings("ignore", category=FutureWarning, module="librosa")
# ─────────────────────────────────────────────────────────────────────────────

# ── Monkey-patch: disable decord so qwen_omni_utils always uses the torchvision
# backend.  decord ships with its own bundled FFmpeg; installing system ffmpeg
# (needed by audioread) causes an ABI mismatch that produces garbage stream
# counts (st_nb = -1128613112) and crashes video reading on the cluster. ──────
sys.modules.setdefault("decord", None)  # type: ignore[arg-type]
# ─────────────────────────────────────────────────────────────────────────────

# ── Retry monkey-patch for PyAV VideoFrame.reformat (swscaler EAGAIN) ──────────
# FFmpeg 6.1+ colour-space init signals EAGAIN; PyAV treats it as fatal.
# VideoFrame is a Cython extension type on some PyAV versions and does not allow
# attribute assignment → catch TypeError and skip the patch safely.
try:
    import time as _time
    import av.video.frame as _avvf

    _orig_reformat = _avvf.VideoFrame.reformat

    def _safe_reformat(self, *args, **kwargs):
        for _i in range(10):
            try:
                return _orig_reformat(self, *args, **kwargs)
            except BlockingIOError:
                if _i == 9:
                    raise
                _time.sleep(0.05 * (2 ** _i))

    _avvf.VideoFrame.reformat = _safe_reformat
except (ImportError, TypeError):
    pass
# ─────────────────────────────────────────────────────────────────────────────

# ── Monkey-patch: Qwen2_5OmniAudioEncoder crashes on empty audio ─────────────
# Same two-part fix as in grpo/train.py — see that file for details.
import torch.nn.functional as _F
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniAudioEncoder,
)

_orig_get_feat_lengths = Qwen2_5OmniAudioEncoder._get_feat_extract_output_lengths

def _safe_get_feat_extract_output_lengths(self, input_lengths):
    input_lengths = input_lengths.clamp(min=self.n_window * 2)
    return _orig_get_feat_lengths(self, input_lengths)

Qwen2_5OmniAudioEncoder._get_feat_extract_output_lengths = _safe_get_feat_extract_output_lengths

_orig_audio_encoder_forward = Qwen2_5OmniAudioEncoder.forward

def _safe_audio_encoder_forward(self, input_features, feature_lens=None, aftercnn_lens=None, **kwargs):
    if feature_lens is not None:
        min_feat  = self.n_window * 2
        min_after = self.n_window
        time_dim  = input_features.shape[1]   # dim 1 = T on 2D (n_mels, T) tensor
        if time_dim < min_feat:
            input_features = _F.pad(input_features, (0, min_feat - time_dim))
        feature_lens = feature_lens.clamp(min=min_feat)
        if aftercnn_lens is not None:
            aftercnn_lens = aftercnn_lens.clamp(min=min_after)
    return _orig_audio_encoder_forward(
        self, input_features,
        feature_lens=feature_lens, aftercnn_lens=aftercnn_lens, **kwargs,
    )

Qwen2_5OmniAudioEncoder.forward = _safe_audio_encoder_forward
# ─────────────────────────────────────────────────────────────────────────────

# ── Monkey-patch: Qwen2_5OmniTalkerConfig is missing pad_token_id in some
# transformers versions; patch before any other import triggers the class. ──
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
    Qwen2_5OmniTalkerConfig,
)
_orig_talker_init = Qwen2_5OmniTalkerConfig.__init__
def _patched_talker_init(self, *args, **kwargs):
    _orig_talker_init(self, *args, **kwargs)
    if not hasattr(self, "pad_token_id"):
        self.pad_token_id = None
Qwen2_5OmniTalkerConfig.__init__ = _patched_talker_init
# ─────────────────────────────────────────────────────────────────────────────

import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    HfArgumentParser,
    Qwen2_5OmniForConditionalGeneration,
    Qwen2_5OmniProcessor,
    Trainer,
    TrainingArguments,
)

# ---------------------------------------------------------------------------
# Path setup — allow imports from training/
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config_args import parse_with_yaml  # noqa: E402
from dataset import (  # noqa: E402
    DEFAULT_TRAIN_GT_DIR,
    DEFAULT_VIDEO_DIRS,
    StepDataset,
    _find_frames_dir,
    _sec_to_mmss,
    _ts_to_sec,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ScriptArgs:
    # ---- Model ----
    model_name_or_path: str = field(
        metadata={"help": "Path or HF hub ID of the base Qwen2.5-Omni model."}
    )
    attn_implementation: str = field(
        default="flash_attention_2",
        metadata={"help": "'flash_attention_2' (default) or 'sdpa'."},
    )
    # ---- LoRA (LLM backbone) ----
    lora_rank: int = field(
        default=64,
        metadata={"help": "LoRA rank for LLM backbone. Set to 0 to disable LoRA (full fine-tuning)."},
    )
    lora_alpha: int = field(
        default=64,
        metadata={"help": "LoRA alpha (scaling factor) for LLM backbone."},
    )
    lora_dropout: float = field(
        default=0.05,
        metadata={"help": "LoRA dropout probability."},
    )
    # ---- LoRA (audio tower — Config B) ----
    audio_lora_rank: int = field(
        default=0,
        metadata={
            "help": "LoRA rank for the audio tower. 0 = keep audio tower frozen (Config A). "
                    "The paper uses 64 for A+V and A (Config B), 0 for V (Config A). "
                    "Requires freeze_audio_encoder=False."
        },
    )
    audio_lora_alpha: int = field(
        default=0,
        metadata={"help": "LoRA alpha for the audio tower. 0 = 2 × audio_lora_rank."},
    )
    audio_lr_ratio: float = field(
        default=0.1,
        metadata={
            "help": "Learning-rate multiplier applied to audio-tower LoRA parameters. "
                    "Default 0.1 → audio tower LR = learning_rate × 0.1, protecting "
                    "against catastrophic forgetting of Whisper ASR representations. "
                    "Only used when audio_lora_rank > 0."
        },
    )
    audio_proj_lora: bool = field(
        default=False,
        metadata={
            "help": "Include thinker.audio_tower.proj (the 1280→2048 linear projector) in "
                    "audio LoRA targets. Requires audio_lora_rank > 0. Config C variant."
        },
    )
    # ---- Data ----
    train_gt_dir: str = field(
        default=DEFAULT_TRAIN_GT_DIR,
        metadata={"help": "Directory with ground-truth training JSON files."},
    )
    eval_gt_dir: str = field(
        default="",
        metadata={"help": "Directory with ground-truth eval JSON files (empty = no evaluation; "
                          "evaluation only logs a loss and does not affect training)."},
    )
    video_dirs: str = field(
        default="",
        metadata={"help": "Colon-separated video directories (empty = use defaults)."},
    )
    modal_type: str = field(
        default="av",
        metadata={"help": "'av' (audio-visual), 'v' (video-only), 'a' (audio-only)."},
    )
    video_fps: float = field(
        default=0.2,
        metadata={"help": "Frames per second sampled from each video clip."},
    )
    max_train_samples: int = field(
        default=0,
        metadata={"help": "Cap on training set size (0 = no limit)."},
    )
    max_eval_samples: int = field(
        default=0,
        metadata={"help": "Cap on eval set size (0 = no limit)."},
    )
    max_segment_duration: float = field(
        default=0.0,
        metadata={"help": "Skip clips longer than this many seconds (0 = no limit)."},
    )
    max_end_overshoot: float = field(
        default=2.0,
        metadata={"help": "Clamp segments ending up to this many seconds after the audio track "
                          "(label rounding) instead of skipping them (0 = skip them)."},
    )
    frames_dir: str = field(
        default="data/frames",
        metadata={
            "help": "Base directory of pre-extracted frames "
                    "(see preprocessing/extract_frames.py). "
                    "Set to '' to disable and always read from video files."
        },
    )
    max_prompt_len: int = field(
        default=32768,
        metadata={"help": "Skip samples whose tokenised prompt exceeds this length."},
    )
    # ---- Encoder freezing ----
    freeze_vision_encoder: bool = field(
        default=True,
        metadata={"help": "Freeze the vision encoder (recommended — saves memory)."},
    )
    freeze_audio_encoder: bool = field(
        default=True,
        metadata={"help": "Freeze the audio encoder (recommended — saves memory)."},
    )
    # ---- Logging ----


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def _steps_to_clip_relative_json(steps_list: list[dict], segment_start_sec: float) -> str:
    """
    Convert absolute ground-truth timestamps to clip-relative (starting at 00:00)
    and serialise as the JSON string the model is expected to produce.

    The prompt already uses clip-relative timestamps, so the completion must
    match the same coordinate system.
    """
    clip_steps = []
    for step in steps_list:
        start_abs = _ts_to_sec(step["step_caption_start"])
        end_abs = _ts_to_sec(step["step_caption_end"])
        clip_steps.append(
            {
                "step_caption": step["step_caption"],
                "step_caption_start": _sec_to_mmss(max(0.0, start_abs - segment_start_sec)),
                "step_caption_end": _sec_to_mmss(max(0.0, end_abs - segment_start_sec)),
            }
        )
    return json.dumps({"steps_list": clip_steps})


class SftDataset(StepDataset):
    """
    Extends StepDataset with a `completion` field — the JSON string
    the model should learn to produce for each sample.
    """

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = super().__getitem__(idx)
        sample["completion"] = _steps_to_clip_relative_json(
            sample["solution"], sample["segment_start_sec"]
        )
        return sample


def sft_collate_fn(batch: list[dict]) -> dict[str, list]:
    """Pass-through collator: keeps every field as a list of length batch_size."""
    keys = batch[0].keys()
    return {k: [item[k] for item in batch] for k in keys}


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class SftTrainer(Trainer):
    """
    HuggingFace Trainer subclass for SFT on MedInstruct10K.

    compute_loss:
      1. Process the user conversation → prompt tensors.
      2. Tokenise the target completion string (clip-relative JSON).
      3. Concatenate prompt + completion tokens (same structure as GRPO
         _build_full_inputs).
      4. Run thinker.forward() with a forward_pre_hook on lm_head that slices
         hidden states to completion positions only — avoids the 4–5 GiB OOM
         that the full (seq_len, vocab_size) logit tensor would cause on long
         video prompts.
      5. Compute cross-entropy loss against the completion token ids.
    """

    def __init__(
        self,
        processor: Qwen2_5OmniProcessor,
        model: torch.nn.Module,
        args: TrainingArguments,
        train_dataset=None,
        eval_dataset=None,
        max_prompt_len: int = 32768,
        frames_dir: str = "data/frames",
        audio_lr_ratio: float = 1.0,
    ) -> None:
        args.remove_unused_columns = False

        super().__init__(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=sft_collate_fn,
        )

        self.processor = processor
        self._max_prompt_len = max_prompt_len
        self._frames_base = Path(frames_dir) if frames_dir else None
        self._audio_lr_ratio = audio_lr_ratio

        # EOS token appended to each completion so the model learns to stop.
        tok = processor.tokenizer
        self._eos_token: str = tok.eos_token or "<|im_end|>"

    # ------------------------------------------------------------------
    # Evaluation step — reuse compute_loss to avoid PEFT forward issue
    # ------------------------------------------------------------------

    def prediction_step(
        self,
        model: torch.nn.Module,
        inputs: dict[str, list],
        prediction_loss_only: bool,
        ignore_keys=None,
    ):
        # The default prediction_step calls model(**inputs) directly, which
        # bypasses compute_loss and hits PEFT's BaseTuner.forward → calls
        # .forward() on an inner module that has no forward implemented.
        # Reusing compute_loss keeps the same processing pipeline for eval.
        with torch.no_grad():
            loss = self.compute_loss(model, inputs)
        return (loss.detach(), None, None)

    # ------------------------------------------------------------------
    # Optimizer — separate LR for audio tower (Config B)
    # ------------------------------------------------------------------

    def create_optimizer(self):
        """
        When audio_lr_ratio < 1.0 (Config B), assign audio-tower LoRA parameters
        a lower learning rate than the LLM LoRA parameters to protect Whisper's
        pre-trained ASR representations from catastrophic forgetting.
        Falls back to the default Trainer optimizer when ratio == 1.0 (Config A).
        """
        if self._audio_lr_ratio == 1.0:
            return super().create_optimizer()

        from torch.optim import AdamW

        base_lr  = self.args.learning_rate
        audio_lr = base_lr * self._audio_lr_ratio
        wd       = self.args.weight_decay

        # Parameters excluded from weight decay: biases and all parameters
        # belonging to LayerNorm modules (get_parameter_names was removed in
        # transformers 5.x, so we replicate the logic inline).
        no_decay_names = set()
        for mod_name, mod in self.model.named_modules():
            if isinstance(mod, torch.nn.LayerNorm):
                for param_name, _ in mod.named_parameters(recurse=False):
                    no_decay_names.add(f"{mod_name}.{param_name}" if mod_name else param_name)

        audio_decay, audio_nodecay = [], []
        other_decay, other_nodecay = [], []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            is_audio  = "audio_tower" in name
            is_no_dec = name in no_decay_names or name.endswith(".bias")
            if is_audio:
                (audio_nodecay if is_no_dec else audio_decay).append(param)
            else:
                (other_nodecay if is_no_dec else other_decay).append(param)

        param_groups = [
            {"params": other_decay,  "lr": base_lr,  "weight_decay": wd},
            {"params": other_nodecay, "lr": base_lr,  "weight_decay": 0.0},
            {"params": audio_decay,  "lr": audio_lr, "weight_decay": wd},
            {"params": audio_nodecay, "lr": audio_lr, "weight_decay": 0.0},
        ]
        param_groups = [g for g in param_groups if g["params"]]

        logger.info(
            "Optimizer: LLM LoRA lr=%.2e | audio tower LoRA lr=%.2e (ratio=%.2f)",
            base_lr, audio_lr, self._audio_lr_ratio,
        )
        self.optimizer = AdamW(param_groups)
        return self.optimizer

    # ------------------------------------------------------------------
    # Core training step
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, list],
        return_outputs: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        conversation   = inputs["conversation"][0]
        completion_str = inputs["completion"][0]
        use_aiv        = inputs["use_audio_in_video"][0]

        # ---- 1. Process prompt ----
        # Catch video-reading failures (e.g. swscaler EAGAIN for clips whose
        # pre-extracted frames are missing) and skip the sample rather than crash.
        try:
            prompt_inputs = self._process_conversation(conversation, use_aiv)
        except (ValueError, BlockingIOError) as exc:
            logger.warning(
                f"Skipping sample — video processing failed "
                f"({type(exc).__name__}: {exc}). "
                f"video_id={inputs.get('video_id', ['?'])[0]}"
            )
            # Must return a loss CONNECTED to model parameters so that DeepSpeed /
            # NCCL gradient-reduction hooks still fire on every rank.  A bare
            # tensor(0.0) with no computation graph leaves the other GPU hanging on
            # allreduce, causing a 10-minute NCCL watchdog timeout.
            return sum(0.0 * p.sum() for p in model.parameters() if p.requires_grad)

        prompt_len    = prompt_inputs["input_ids"].shape[1]

        # Guard against OOM on very long video prompts
        if prompt_len > self._max_prompt_len:
            logger.warning(
                f"Skipping sample (prompt_len={prompt_len} > {self._max_prompt_len}). "
                f"video_id={inputs.get('video_id', ['?'])[0]}"
            )
            return sum(0.0 * p.sum() for p in model.parameters() if p.requires_grad)

        # ---- 2. Tokenise completion (text-only) ----
        # Append the end-of-turn token so the model learns to stop correctly.
        completion_with_eos = completion_str + self._eos_token
        device = prompt_inputs["input_ids"].device
        completion_ids = torch.tensor(
            [self.processor.tokenizer.encode(completion_with_eos, add_special_tokens=False)],
            device=device,
            dtype=torch.long,
        )  # (1, L_c)

        # ---- 3. Build full sequence (prompt + completion) ----
        L_c      = completion_ids.shape[1]
        full_ids = torch.cat([prompt_inputs["input_ids"], completion_ids], dim=1)
        full_mask = torch.cat(
            [
                prompt_inputs["attention_mask"],
                torch.ones(1, L_c, dtype=torch.long, device=device),
            ],
            dim=1,
        )
        full_inputs = dict(prompt_inputs)
        full_inputs["input_ids"]      = full_ids
        full_inputs["attention_mask"] = full_mask

        # ---- 4. Forward with lm_head hook (completion slice only) ----
        # The hook slices hidden_states to positions [prompt_len-1 : prompt_len-1+L_c]
        # before lm_head, so logits has shape (1, L_c, vocab_size) instead of
        # (1, full_seq_len, vocab_size) — avoids the ~5 GiB OOM on long prompts.
        thinker     = self.accelerator.unwrap_model(model).thinker
        compl_start = prompt_len - 1
        handle = thinker.lm_head.register_forward_pre_hook(
            self._lm_head_slice_hook(compl_start, L_c)
        )
        try:
            logits = thinker(**full_inputs, use_audio_in_video=use_aiv).logits
            # logits: (1, L_c, vocab_size)
            # logits[0, j] is computed from hidden_states[compl_start + j]
            # and should predict token completion_ids[0, j].
        except (IndexError, RuntimeError) as exc:
            # Audio tower crash: clip audio is shorter than the encoder's minimum
            # chunk length (n_window * 2 frames).  Qwen2.5-Omni's chunking code
            # produces an empty chunk_lengths tensor and then tries to index [0],
            # raising IndexError.  Skip the sample with the NCCL-safe zero-grad
            # return so all ranks stay in sync on allreduce.
            logger.warning(
                "Skipping sample — forward pass failed "
                "(%s: %s). video_id=%s",
                type(exc).__name__, exc,
                inputs.get("video_id", ["?"])[0],
            )
            return sum(0.0 * p.sum() for p in model.parameters() if p.requires_grad)
        finally:
            handle.remove()

        # ---- 5. Cross-entropy loss ----
        loss = F.cross_entropy(
            logits.view(-1, logits.shape[-1]),   # (L_c, vocab_size)
            completion_ids.view(-1),              # (L_c,)
        )
        return loss

    # ------------------------------------------------------------------
    # Helpers (mirror the GRPO trainer)
    # ------------------------------------------------------------------

    @staticmethod
    def _lm_head_slice_hook(compl_start: int, compl_len: int):
        """
        forward_pre_hook that slices hidden states to completion positions
        before lm_head.  Identical to GrpoTrainer._lm_head_completion_hook.
        """
        def hook(module, args):
            hidden = args[0]
            return (hidden[:, compl_start : compl_start + compl_len, :],)
        return hook

    def _substitute_preextracted_frames(
        self,
        conversation: list[dict],
        use_audio_in_video: bool,
    ) -> tuple[list[dict], bool]:
        """
        For each video element whose frames are pre-extracted on disk, replace
        the video file path with a PIL image list.

        For "av" mode (use_audio_in_video=True), audio can no longer be
        extracted from a PIL list, so a separate audio content block is
        inserted and use_audio_in_video is set to False.

        Returns the (possibly modified) conversation and updated flag.
        """
        import copy
        new_conv = copy.deepcopy(conversation)
        substituted = False

        for msg in new_conv:
            content = msg.get("content") or []
            new_content = []
            audio_inserts = []  # (index, audio_elem) to insert after substitution

            for i, elem in enumerate(content):
                if elem.get("type") != "video" or not isinstance(elem.get("video"), str):
                    new_content.append(elem)
                    continue

                video_path = elem["video"]
                start_sec = elem.get("video_start")
                end_sec = elem.get("video_end")

                if start_sec is None or end_sec is None:
                    new_content.append(elem)
                    continue

                frames = self._load_preextracted_frames(video_path, start_sec, end_sec)
                if frames is None:
                    new_content.append(elem)
                    continue

                # Replace video path with PIL image list; strip file-only fields.
                new_elem = {"type": "video", "video": frames}
                new_content.append(new_elem)
                substituted = True

                # For av mode: preserve audio via a separate content block.
                if use_audio_in_video:
                    audio_inserts.append({
                        "type": "audio",
                        "audio": video_path,
                        "audio_start": start_sec,
                        "audio_end": end_sec,
                    })

            # Insert audio blocks right after the (last) video element.
            for audio_elem in audio_inserts:
                new_content.append(audio_elem)

            msg["content"] = new_content

        if substituted and use_audio_in_video:
            use_audio_in_video = False  # audio handled via separate block above

        return new_conv, use_audio_in_video

    def _load_preextracted_frames(
        self, video_path: str, start_sec: float, end_sec: float
    ) -> list | None:
        """Return a list of PIL Images if pre-extracted frames exist, else None."""
        if self._frames_base is None:
            return None
        from PIL import Image as _Image
        frames_dir = _find_frames_dir(self._frames_base, video_path, start_sec, end_sec)
        if frames_dir is None:
            return None
        frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
        if not frame_paths:
            return None
        return [_Image.open(p) for p in frame_paths]

    def _process_conversation(
        self,
        conversation: list[dict],
        use_audio_in_video: bool,
    ) -> dict[str, torch.Tensor]:
        """Process a user conversation into model input tensors (prompt only).

        If pre-extracted frames are available for a video element, replaces the
        video file path with the PIL image list so qwen_omni_utils never calls
        the swscaler-based video decoding path.  Audio is kept as a separate
        content block so the Whisper encoder still receives clip audio.
        """
        from qwen_omni_utils import process_mm_info

        # Substitute pre-extracted frames where available
        conversation, use_audio_in_video = self._substitute_preextracted_frames(
            conversation, use_audio_in_video
        )

        text = self.processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        audios, images, videos = process_mm_info(
            conversation, use_audio_in_video=use_audio_in_video
        )
        inputs = self.processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=use_audio_in_video,
        )
        device = next(self.model.parameters()).device
        dtype = next(
            (p.dtype for p in self.model.parameters() if p.is_floating_point()),
            torch.bfloat16,
        )
        return {
            k: v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device)
            for k, v in inputs.items()
        }


# ---------------------------------------------------------------------------
# Model setup helpers
# ---------------------------------------------------------------------------

def _resolve_video_dirs(video_dirs_str: str) -> list[str]:
    if video_dirs_str:
        return video_dirs_str.split(":")
    return DEFAULT_VIDEO_DIRS


def _build_lora_config(args: ScriptArgs):
    if args.lora_rank == 0:
        return None
    from peft import LoraConfig, TaskType

    # LLM backbone: attention + MLP projections in all transformer layers.
    llm_pattern = r"thinker\.model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"

    if args.audio_lora_rank > 0:
        # Config B/C: also adapt the audio tower attention projections.
        # The audio tower (Whisper-based) uses out_proj not o_proj.
        audio_pattern = r"thinker\.audio_tower\.layers\.\d+\.self_attn\.(q|k|v|out)_proj"
        if args.audio_proj_lora:
            # Config C: also adapt the audio→LLM linear projector (1280→2048).
            audio_pattern = f"({audio_pattern}|thinker\\.audio_tower\\.proj)"
        # Combined regex matches either LLM or audio tower layers.
        target_modules = f"({llm_pattern}|{audio_pattern})"
        audio_alpha = args.audio_lora_alpha if args.audio_lora_alpha > 0 else 2 * args.audio_lora_rank
        # rank_pattern / alpha_pattern keys are matched via re.search against
        # the full adapter module name, so "audio_tower" selects all audio layers.
        rank_pattern  = {"audio_tower": args.audio_lora_rank}
        alpha_pattern = {"audio_tower": audio_alpha}
        config_label = "C" if args.audio_proj_lora else "B"
        proj_note = " + proj" if args.audio_proj_lora else ""
        logger.info(
            "Config %s: LLM LoRA rank=%d α=%d  |  audio tower%s LoRA rank=%d α=%d  (lr×%.2f)",
            config_label, args.lora_rank, args.lora_alpha,
            proj_note, args.audio_lora_rank, audio_alpha, args.audio_lr_ratio,
        )
    else:
        # Config A: LLM only.
        target_modules = llm_pattern
        rank_pattern   = {}
        alpha_pattern  = {}
        logger.info("Config A: LLM LoRA rank=%d α=%d, audio tower frozen", args.lora_rank, args.lora_alpha)

    return LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules,
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
    )


def freeze_encoders(model, vision: bool = True, audio: bool = True) -> None:
    thinker = model.thinker if hasattr(model, "thinker") else model
    if vision and hasattr(thinker, "visual"):
        for p in thinker.visual.parameters():
            p.requires_grad_(False)
    if audio and hasattr(thinker, "audio_tower"):
        for p in thinker.audio_tower.parameters():
            p.requires_grad_(False)


# ---------------------------------------------------------------------------
# Setup logging redirect (mirrors GRPO train script)
# ---------------------------------------------------------------------------

def _setup_log_redirect(output_dir: str) -> None:
    """Tee stdout+stderr to output_dir/train.log (overwrite on each run).

    Carriage-return overwrite sequences (\\r) from tqdm are passed to the
    terminal as-is but stripped from the log file so that each progress bar
    produces a single clean line rather than hundreds of partial overwrites.
    """
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "train.log")
    log_file = open(log_path, "w", encoding="utf-8")  # "w" = overwrite each run

    class _Tee:
        def __init__(self, real_stream, lf):
            self._real = real_stream
            self._log  = lf
            self._log_buf = ""   # accumulates until a real newline

        def write(self, data):
            self._real.write(data)
            # Buffer data; keep only the content after the last \r so that
            # intermediate tqdm overwrites don't create spurious log lines.
            self._log_buf += data
            while "\n" in self._log_buf:
                line, self._log_buf = self._log_buf.split("\n", 1)
                clean = line.split("\r")[-1]
                if clean:
                    self._log.write(clean + "\n")
                    self._log.flush()

        def flush(self):
            self._real.flush()
            if self._log_buf:
                clean = self._log_buf.split("\r")[-1]
                if clean:
                    self._log.write(clean)
                self._log_buf = ""
            self._log.flush()

        def fileno(self):
            return self._real.fileno()

        def isatty(self):
            return False

    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)
    print(f"Logging stdout+stderr to {log_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    parser = HfArgumentParser((ScriptArgs, TrainingArguments))
    script_args, training_args = parse_with_yaml(parser)

    _setup_log_redirect(training_args.output_dir)

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=logging.INFO,
    )

    # ---- Model ----
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        script_args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=script_args.attn_implementation,
    )
    model.disable_talker()

    model.speaker_map.setdefault("Chelsie", None)

    # ---- Processor ----
    processor = Qwen2_5OmniProcessor.from_pretrained(script_args.model_name_or_path)

    # ---- LoRA ----
    peft_config = _build_lora_config(script_args)
    if peft_config is not None:
        from peft import get_peft_model
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    # Audio encoder is frozen unless audio LoRA is requested (Config B).
    # When audio_lora_rank > 0, PEFT will inject LoRA adapters into the audio
    # tower, so the encoder must remain unfrozen for those adapters to receive
    # gradients.  freeze_audio_encoder is ignored in that case.
    freeze_audio = script_args.freeze_audio_encoder and script_args.audio_lora_rank == 0
    freeze_encoders(
        model,
        vision=script_args.freeze_vision_encoder,
        audio=freeze_audio,
    )

    # ---- Datasets ----
    _max_seg_dur = script_args.max_segment_duration or None
    video_dirs   = _resolve_video_dirs(script_args.video_dirs)

    # Frames are substituted by the trainer (_process_conversation), not by the dataset: in SFT
    # the audio block of A+V inputs comes after the text, as in the paper's runs.
    train_ds = SftDataset(
        gt_dir=script_args.train_gt_dir,
        video_dirs=video_dirs,
        modal_type=script_args.modal_type,
        max_samples=script_args.max_train_samples or None,
        video_fps=script_args.video_fps,
        max_segment_duration=_max_seg_dur,
        max_end_overshoot=script_args.max_end_overshoot,
    )
    eval_ds = SftDataset(
        gt_dir=script_args.eval_gt_dir,
        video_dirs=video_dirs,
        modal_type=script_args.modal_type,
        max_samples=script_args.max_eval_samples or None,
        video_fps=script_args.video_fps,
        max_segment_duration=_max_seg_dur,
        max_end_overshoot=script_args.max_end_overshoot,
    ) if script_args.eval_gt_dir else None

    # ---- Trainer ----
    audio_lr_ratio = script_args.audio_lr_ratio if script_args.audio_lora_rank > 0 else 1.0
    trainer = SftTrainer(
        processor=processor,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        max_prompt_len=script_args.max_prompt_len,
        frames_dir=script_args.frames_dir,
        audio_lr_ratio=audio_lr_ratio,
    )

    trainer.train()
    trainer.save_model(training_args.output_dir)
    processor.save_pretrained(training_args.output_dir)
    logger.info("Training complete. Model saved to %s", training_args.output_dir)


if __name__ == "__main__":
    main()
