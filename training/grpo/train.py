"""
GRPO training entry point: multi-step localisation and captioning with Qwen2.5-Omni.

Adapts the Time-R1 training pipeline (https://github.com/xiaomi-research/time-r1)
to Qwen2.5-Omni (audio+video) and the multi-step localisation task.

Usage (the paper's runs used 3 GPUs; see training/README.md):

    torchrun --nproc_per_node=3 training/grpo/train.py training/configs/grpo_7b_av.yaml \\
        --model_name_or_path runs/sft_7b_av_merged --output_dir runs/grpo_7b_av

A YAML file given as first argument provides the arguments; command-line arguments after it
override them. The model is the merged SFT model of the same modality.

Reward options (the paper's values are the defaults):
    --iou_mode plain | v2_linear | v2_exp      boundary penalty of the IoU reward
    --matching hungarian | sequential          step matching of the IoU reward
    --caption_metric rouge_l | embedding       caption reward
    --iou_weight / --caption_weight / --count_weight   reward weights (0.7 / 0.2 / 0.1)
"""

from __future__ import annotations

import logging
import sys
import warnings

# ── Suppress noisy recurring warnings ────────────────────────────────────────
# 1. "System prompt modified" — fired every generate() call; harmless for
#    text-only training (we never use audio output / the talker).
# 2. "PySoundFile failed. Trying audioread instead." — expected fallback for
#    MP4 containers; the audio encoder monkey-patch handles empty-waveform edge
#    cases so the fallback is safe.
# 3. FutureWarning from librosa.core.audio.__audioread_load — deprecated but
#    functional; will be cleaned up when librosa >= 1.0 ships.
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

# ── Monkey-patch: PyAV's VideoFrame.reformat raises BlockingIOError (EAGAIN)
# when the new libswscale graph API (FFmpeg 6.1+) signals "retry" during colour-
# space initialisation.  PyAV treats EAGAIN as a fatal error instead of retrying.
# Patch reformat to retry transparently with exponential back-off. ─────────────
import time as _time
import av.video.frame as _avvf
import av.error as _averror

_orig_reformat = _avvf.VideoFrame.reformat

def _safe_reformat(self, *args, **kwargs):
    for _i in range(10):
        try:
            return _orig_reformat(self, *args, **kwargs)
        except _averror.BlockingIOError:
            if _i == 9:
                raise
            _time.sleep(0.05 * (2 ** _i))

_avvf.VideoFrame.reformat = _safe_reformat
# ─────────────────────────────────────────────────────────────────────────────

# ── Monkey-patch: Qwen2_5OmniAudioEncoder crashes on empty audio ─────────────
# When audio loading silently falls back from PySoundFile to audioread and
# produces an empty waveform, the Mel spectrogram has 0 time frames.
# Three cascading failures:
#   1. chunk_lengths[tail_chunk_index] → IndexError (OOB on empty tensor)
#   2. input_features.split([n_window*2], dim=1) → RuntimeError (split sum ≠ 0)
#   3. get_audio_features() calls _get_feat_extract_output_lengths(0) → computes
#      audio_output_lengths=0 before the encoder runs, then checks that the
#      encoder's actual output matches → ValueError because the padded encoder
#      produces non-zero output but the pre-computed length still says 0.
#
# Two patches are needed:
#   A. _get_feat_extract_output_lengths: clamp input_lengths before the length
#      formula so that audio_output_lengths is consistent with what the encoder
#      actually produces after padding.
#   B. audio_tower.forward: pad input_features (2D, shape (n_mels, T)) and
#      clamp feature_lens / aftercnn_lens so the encoder can process empty audio.
#      input_features arrives as 2D (n_mels, total_valid_T) — dim 1 is T.
#      Use a 2-element pad tuple (0, pad_amount) to pad only dim -1 (T).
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

import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Must be set before CUDA allocator initialises (first tensor allocation).
# Reduces OOM errors from memory fragmentation on single-GPU runs by allowing
# PyTorch to return unused segments back to CUDA and reuse them across
# differently-sized allocations.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Imports from training/grpo/ and training/
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import (
    HfArgumentParser,
    Qwen2_5OmniForConditionalGeneration,
    Qwen2_5OmniProcessor,
    set_seed,
)

from config_args import parse_with_yaml
from dataset import (
    DEFAULT_TRAIN_GT_DIR,
    DEFAULT_VIDEO_DIRS,
    StepDataset,
)
from trainer import GrpoConfig, GrpoTrainer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Script-level arguments (model path, data paths, LoRA rank, etc.)
# ---------------------------------------------------------------------------

@dataclass
class ScriptArgs:
    """Arguments that are not part of TrainingArguments / GrpoConfig."""

    model_name_or_path: str = field(
        metadata={"help": "Path or HuggingFace ID of the Qwen2.5-Omni checkpoint."}
    )

    # ---- Data ----
    train_gt_dir: str = field(
        default=DEFAULT_TRAIN_GT_DIR,
        metadata={"help": "Directory containing per-sample ground-truth JSON files (train)."},
    )
    eval_gt_dir: str = field(
        default="",
        metadata={"help": "Directory containing per-sample ground-truth JSON files (eval; "
                          "empty = none, as in the paper)."},
    )
    video_dirs: str = field(
        default="",
        metadata={
            "help": (
                "Colon-separated list of directories to search for video files. "
                "Defaults to data/videos."
            )
        },
    )
    modal_type: str = field(
        default="av",
        metadata={"help": "Input modality: 'av' | 'v' | 'a'."},
    )
    video_fps: float = field(
        default=0.2,
        metadata={
            "help": (
                "Frames per second sampled from each video clip. "
                "Audio coverage is independent — the full clip audio is always "
                "passed to the Whisper encoder regardless of this value. "
                "Default 0.2 (1 frame per 5s) keeps video tokens manageable on "
                "a single GPU; use 2.0 for the default qwen_omni_utils behaviour."
            )
        },
    )
    max_train_samples: int = field(
        default=0,
        metadata={"help": "Limit training set size (0 = no limit; useful for debug runs)."},
    )
    max_eval_samples: int = field(
        default=0,
        metadata={"help": "Limit eval set size (0 = no limit)."},
    )
    max_segment_duration: float = field(
        default=0.0,
        metadata={
            "help": (
                "Skip samples whose video segment is longer than this many seconds "
                "(0 = no limit). Useful for debug runs on memory-constrained GPUs: "
                "short clips produce fewer tokens and avoid OOM. The paper uses 300 "
                "for A+V and V, and 0 for A."
            )
        },
    )
    max_end_overshoot: float = field(
        default=2.0,
        metadata={
            "help": (
                "Clamp segments ending up to this many seconds after the audio track "
                "(label rounding) to the track end instead of skipping them "
                "(0 = skip them)."
            )
        },
    )
    min_gt_steps: int = field(
        default=2,
        metadata={
            "help": (
                "Skip training samples whose ground truth has fewer steps "
                "(2 = drop single-step samples, as in the paper; 1 = keep all)."
            )
        },
    )
    frames_dir: str = field(
        default="data/frames",
        metadata={
            "help": (
                "Root directory of pre-extracted JPEG frames "
                "(preprocessing/extract_frames.py). "
                "When a segment's frames are found here, the video file is not read — "
                "eliminates the swscaler EAGAIN crash caused by io.read_video loading "
                "all frames before subsampling. Leave empty to always read from video files."
            )
        },
    )

    # ---- LoRA ----
    lora_rank: int = field(
        default=64,
        metadata={"help": "LoRA rank.  Set to 0 to disable LoRA (full fine-tuning)."},
    )
    lora_alpha: int = field(
        default=128,
        metadata={"help": "LoRA alpha (scaling factor = alpha / rank)."},
    )
    lora_dropout: float = field(
        default=0.05,
        metadata={"help": "LoRA dropout probability."},
    )

    # ---- Misc ----
    attn_implementation: str = field(
        default="flash_attention_2",
        metadata={"help": "'flash_attention_2' | 'sdpa' | 'eager'."},
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_lora_config(args: ScriptArgs):
    """Return a PEFT LoraConfig, or None if lora_rank == 0."""
    if args.lora_rank == 0:
        return None
    try:
        from peft import LoraConfig, TaskType
    except ImportError as exc:
        raise ImportError("Install peft: pip install peft") from exc

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        # Regex targeting only the LLM backbone (thinker.model.layers.*).
        # Passing a single string activates PEFT's re.fullmatch path, which
        # supports proper regex — glob "*" patterns are not supported by PEFT.
        target_modules=(
            r"thinker\.model\.layers\.\d+\."
            r"(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
        ),
        bias="none",
        modules_to_save=None,
    )


def _resolve_video_dirs(raw: str) -> list[str]:
    if raw:
        return [d.strip() for d in raw.split(":") if d.strip()]
    return DEFAULT_VIDEO_DIRS


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = HfArgumentParser((ScriptArgs, GrpoConfig))
    script_args, grpo_cfg = parse_with_yaml(parser)

    # Recorded on GrpoConfig for logging.
    grpo_cfg.modal_type = script_args.modal_type

    log_level = logging.INFO if grpo_cfg.local_rank in (-1, 0) else logging.WARNING
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        level=log_level,
    )
    # Tee stdout+stderr to output_dir/train.log (rank-0 only).
    # Using a stream tee rather than a logging FileHandler so that print()
    # calls, tqdm output, and HuggingFace warnings are all captured too.
    if grpo_cfg.local_rank in (-1, 0):
        Path(grpo_cfg.output_dir).mkdir(parents=True, exist_ok=True)
        _log_path = Path(grpo_cfg.output_dir) / "train.log"

        class _Tee:
            """Write to two streams simultaneously (line-buffered).

            Carriage-return overwrite sequences (\r) from tqdm are passed to
            the terminal as-is but stripped from the log file — otherwise every
            progress-bar tick produces a separate partial line in the file.
            Only the final newline-terminated line is written to the log.
            """
            def __init__(self, real_stream, log_file):
                self._real = real_stream
                self._log = log_file
                self._log_buf = ""   # accumulates until a real newline

            def write(self, data):
                self._real.write(data)
                # Buffer data; keep only the content after the last \r so that
                # intermediate tqdm overwrites don't create spurious log lines.
                self._log_buf += data
                while "\n" in self._log_buf:
                    line, self._log_buf = self._log_buf.split("\n", 1)
                    # A line may contain \r-separated overwrites; keep the last segment.
                    clean = line.split("\r")[-1]
                    if clean:
                        self._log.write(clean + "\n")
                        self._log.flush()

            def flush(self):
                self._real.flush()
                # Flush any unterminated partial line (e.g. input prompts).
                if self._log_buf:
                    clean = self._log_buf.split("\r")[-1]
                    if clean:
                        self._log.write(clean)
                    self._log_buf = ""
                self._log.flush()

            def fileno(self):        # needed by some libraries that call fileno()
                return self._real.fileno()
            def isatty(self):
                return False

        _log_file = open(_log_path, "w", encoding="utf-8")
        sys.stdout = _Tee(sys.__stdout__, _log_file)
        sys.stderr = _Tee(sys.__stderr__, _log_file)
        print(f"Logging stdout+stderr to {_log_path}")

    set_seed(grpo_cfg.seed)

    # ---- Model ----
    logger.info("Loading model from %s …", script_args.model_name_or_path)

    # Qwen2.5-Omni's from_pretrained override always tries to load spk_dict.pt
    # (TTS speaker dictionary) even when we immediately call disable_talker().
    # Create an empty one if missing so the load doesn't abort.
    _spk_dict_path = Path(script_args.model_name_or_path) / "spk_dict.pt"
    if not _spk_dict_path.exists():
        torch.save({}, _spk_dict_path)
        logger.info("Created empty spk_dict.pt (talker will be disabled right after loading).")

    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        script_args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=script_args.attn_implementation,
    )
    # Remove the talker (TTS decoder + vocoder) to save ~2 GB VRAM and prevent
    # accidental audio-output generation during rollouts.
    model.disable_talker()
    if grpo_cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    # The Qwen2.5-Omni generate() validates the `speaker` arg against speaker_map
    # unconditionally — even when return_audio=False and the talker is disabled.
    # Register the default speaker as a dummy entry so the check passes without
    # needing a real spk_dict.pt.  speaker_params is fetched but never consumed
    # when generate_audio=False.
    model.speaker_map.setdefault("Chelsie", None)

    # ---- Processor ----
    processor = Qwen2_5OmniProcessor.from_pretrained(script_args.model_name_or_path)

    # ---- Datasets ----
    video_dirs = _resolve_video_dirs(script_args.video_dirs)
    _max_seg_dur = script_args.max_segment_duration or None
    _frames_dir = script_args.frames_dir or None
    train_ds = StepDataset(
        gt_dir=script_args.train_gt_dir,
        video_dirs=video_dirs,
        modal_type=script_args.modal_type,
        max_samples=script_args.max_train_samples or None,
        video_fps=script_args.video_fps,
        max_segment_duration=_max_seg_dur,
        frames_dir=_frames_dir,
        max_end_overshoot=script_args.max_end_overshoot,
        min_gt_steps=script_args.min_gt_steps,
    )
    eval_ds = StepDataset(
        gt_dir=script_args.eval_gt_dir,
        video_dirs=video_dirs,
        modal_type=script_args.modal_type,
        max_samples=script_args.max_eval_samples or None,
        video_fps=script_args.video_fps,
        max_segment_duration=_max_seg_dur,
        frames_dir=_frames_dir,
        max_end_overshoot=script_args.max_end_overshoot,
    ) if script_args.eval_gt_dir else None

    # ---- LoRA ----
    peft_config = _build_lora_config(script_args)
    if peft_config is not None:
        logger.info(
            "LoRA enabled — rank=%d, alpha=%d, dropout=%.2f",
            script_args.lora_rank,
            script_args.lora_alpha,
            script_args.lora_dropout,
        )
    else:
        logger.info("LoRA disabled — full fine-tuning.")
        if grpo_cfg.beta > 0.0:
            logger.warning(
                "beta > 0 with full fine-tuning requires a separate reference model "
                "(not implemented). Setting beta=0."
            )
            grpo_cfg.beta = 0.0

    # ---- Trainer ----
    trainer = GrpoTrainer(
        model=model,
        processor=processor,
        args=grpo_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=peft_config,
    )

    # ---- Train ----
    logger.info("Starting GRPO training …")
    trainer.train()

    # ---- Save ----
    logger.info("Saving to %s …", grpo_cfg.output_dir)
    trainer.save_model(grpo_cfg.output_dir)
    processor.save_pretrained(grpo_cfg.output_dir)
    logger.info("Done.")


if __name__ == "__main__":
    main()
