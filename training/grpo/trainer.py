"""
GRPO trainer for multi-step localisation and captioning with Qwen2.5-Omni.

Adapted from Time-R1 (https://github.com/xiaomi-research/time-r1), which
extends ``transformers.Trainer`` with a custom ``compute_loss()`` that
implements the GRPO update rule directly.

Key design differences from Time-R1:
  - Target model: Qwen2.5-Omni (audio+video) instead of Qwen2.5-VL (video-only).
    Audio tensors are included in every forward pass.
  - Output format: multi-step JSON (``steps_list``) instead of a single timestamp.
    ``max_completion_length`` is therefore much larger (~4096 vs 200 tokens).
  - Reference model: LoRA adapter toggle (``model.disable_adapter()`` from PEFT)
    instead of a full frozen copy — saves ~50 % VRAM on a single GPU.
  - Reward functions: weighted sum of format, step IoU, caption, step-count and
    soft boundary Jaccard rewards, with configurable iou_mode / matching /
    caption_metric / bj_taus flags (unused components have weight 0).

Parameter naming (Qwen2.5-Omni-3B / 7B):
  ``thinker.audio_tower.*``   – Whisper-like audio encoder
  ``thinker.visual.blocks.*`` – ViT blocks
  ``thinker.visual.patch_embed.*`` – ViT patch embedding
  ``thinker.visual.merger.*`` – multimodal merger (kept trainable, like Time-R1)
  ``thinker.model.*``         – LLM backbone (LoRA applied here)
  ``talker.*``                – TTS decoder  (frozen; disable_talker() removes it)
  ``token2wav.*``             – vocoder      (frozen; disable_talker() removes it)
"""

from __future__ import annotations

import csv
import dataclasses
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from transformers import Trainer, TrainingArguments

from rewards import (
    REWARD_WEIGHTS,
    _parse_steps,
    format_reward,
    step_boundary_reward,
    step_caption_reward,
    step_count_reward,
    step_iou_reward,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ZeRO-3-safe skip loss
# ---------------------------------------------------------------------------

def _skip_loss(model: torch.nn.Module) -> torch.Tensor:
    """
    Zero-valued loss used when a training sample must be skipped.

    Touches all trainable parameters so their gradient hooks fire on every
    rank — this keeps all ranks in sync for NCCL allreduce (ZeRO-2 / DDP).

    IMPORTANT — ZeRO-3 limitation:
    Under ZeRO-3, different ranks process *different* samples, so only one
    rank may hit the skip path while others run a normal forward pass.  Any
    deviation from the normal forward-pass ALLGATHER sequence causes an NCCL
    deadlock (30+ min timeout).  Dataset-level validation
    (_audio_track_duration check in dataset.py) must be exhaustive enough that
    this path is never reached during normal ZeRO-3 training.  If it does fire,
    the run will crash — that is intentional: a fast crash is better than a
    silent hang.
    """
    return sum(0.0 * p.sum() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Collator
# ---------------------------------------------------------------------------

def grpo_collate_fn(batch: list[dict[str, Any]]) -> dict[str, list]:
    """
    Trivial collator: pack each field into a Python list.

    All tensorization is deferred to ``compute_loss`` where we have access to
    the processor and the model device.  This is necessary because multimodal
    inputs (video frames, audio waveforms) cannot be naively stacked.
    """
    return {key: [item[key] for item in batch] for key in batch[0]}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class GrpoConfig(TrainingArguments):
    """
    ``TrainingArguments`` extended with GRPO-specific hyperparameters.

    All standard HuggingFace training flags (lr, batch size, fp16/bf16,
    gradient accumulation, deepspeed, …) are inherited unchanged.
    """

    # ---- GRPO core ----
    num_generations: int = field(
        default=8,
        metadata={"help": "Number of completions to sample per prompt (G in the GRPO paper)."},
    )
    max_completion_length: int = field(
        default=4096,
        metadata={"help": "Maximum number of new tokens generated per completion."},
    )
    max_prompt_len: int = field(
        default=12288,
        metadata={
            "help": (
                "Maximum prompt length in tokens. Samples whose tokenised prompt "
                "exceeds this value are skipped (zero loss) to avoid OOM during "
                "the policy forward pass. Tune based on GPU memory."
            )
        },
    )
    beta: float = field(
        default=0.04,
        metadata={
            "help": (
                "KL-divergence coefficient (β). Set to 0 to disable the KL penalty "
                "and skip reference model forward passes entirely."
            )
        },
    )
    temperature: float = field(
        default=1.0,
        metadata={"help": "Sampling temperature for completion generation."},
    )

    # ---- Reward configuration ----
    iou_mode: str = field(
        default="v2_exp",
        metadata={"help": "'plain' | 'v2_linear' | 'v2_exp'  (see rewards.py)."},
    )
    iou_lambda: float = field(
        default=2.0,
        metadata={"help": "Exponential decay rate λ for iou_mode='v2_exp'."},
    )
    matching: str = field(
        default="hungarian",
        metadata={"help": "'hungarian' | 'sequential'  (step assignment strategy)."},
    )
    caption_metric: str = field(
        default="rouge_l",
        metadata={"help": "'rouge_l' | 'embedding'  (caption similarity metric)."},
    )
    bj_taus: list[float] = field(
        default_factory=lambda: [1.0, 2.0, 3.0, 4.0, 5.0],
        metadata={"help": "Tolerances τ (s) of the soft boundary Jaccard reward, equal weights."},
    )
    count_reward_mu: float = field(
        default=1.0,
        metadata={
            "help": (
                "Decay rate μ for the step-count reward "
                "exp(−μ · |n_pred − n_gt| / n_gt). "
                "Larger values penalise count mismatch more harshly."
            )
        },
    )

    # ---- Reward weights ----
    format_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for the format (valid JSON) reward component."},
    )
    iou_weight: float = field(
        default=1.0,
        metadata={"help": "Weight for the temporal IoU reward component."},
    )
    caption_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for the caption (ROUGE-L / embedding) reward component."},
    )
    count_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for the step-count reward component."},
    )
    boundary_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for the soft boundary Jaccard reward component."},
    )

    # ---- Diagnostics ----
    log_reward_variance: bool = field(
        default=False,
        metadata={
            "help": (
                "If True, append per-step reward statistics to "
                "'reward_variance.csv' in output_dir. Each row records "
                "step, sample_id, video_id, and the mean/std/max/min of the G "
                "completion rewards. Useful for post-hoc difficulty filtering."
            )
        },
    )

    # ---- Encoder freezing ----
    freeze_vision_encoder: bool = field(
        default=True,
        metadata={
            "help": (
                "Freeze thinker.visual.blocks and thinker.visual.patch_embed. "
                "thinker.visual.merger is kept trainable (following Time-R1). "
                "With LoRA this is already handled by PEFT; the flag adds an "
                "explicit guard for full fine-tuning."
            )
        },
    )
    freeze_audio_encoder: bool = field(
        default=True,
        metadata={"help": "Freeze thinker.audio_tower.*."},
    )


# ---------------------------------------------------------------------------
# Encoder-freezing helpers
# ---------------------------------------------------------------------------

def _freeze_params(model: torch.nn.Module, prefix_contains: list[str], keep_trainable: list[str]) -> int:
    """
    Freeze all parameters whose name contains any of ``prefix_contains``,
    except those whose name also contains any of ``keep_trainable``.

    Returns the number of frozen parameters.
    """
    n_frozen = 0
    for name, param in model.named_parameters():
        if any(p in name for p in prefix_contains) and not any(k in name for k in keep_trainable):
            param.requires_grad_(False)
            n_frozen += param.numel()
    return n_frozen


def freeze_encoders(model: torch.nn.Module, vision: bool = True, audio: bool = True) -> None:
    """
    Freeze vision / audio encoder parameters following the Time-R1 strategy:
      - Vision blocks + patch_embed  → frozen
      - Vision merger                → trainable (multimodal connector is task-relevant)
      - Audio tower                  → frozen
      - Talker + token2wav           → frozen (TTS, irrelevant for text generation)
    """
    n_total = sum(p.numel() for p in model.parameters())
    n_frozen = 0

    # Always freeze TTS components (never trained for text-only GRPO)
    n_frozen += _freeze_params(model, ["talker.", "token2wav."], keep_trainable=[])

    if vision:
        n_frozen += _freeze_params(
            model,
            prefix_contains=["thinker.visual.blocks", "thinker.visual.patch_embed"],
            keep_trainable=[],
        )

    if audio:
        n_frozen += _freeze_params(
            model,
            prefix_contains=["thinker.audio_tower."],
            keep_trainable=[],
        )

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Encoder freezing complete — frozen: %.1fM / total: %.1fM / trainable: %.1fM params",
        n_frozen / 1e6,
        n_total / 1e6,
        n_trainable / 1e6,
    )


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class GrpoTrainer(Trainer):
    """
    GRPO trainer for Qwen2.5-Omni on multi-step localisation and captioning.

    The standard ``transformers.Trainer`` training loop is reused as-is; only
    ``compute_loss`` is overridden to implement the GRPO objective.

    Args:
        model       : ``Qwen2_5OmniForConditionalGeneration`` instance.
                      Call ``model.disable_talker()`` *before* passing it here
                      to remove the TTS decoder and save ~2 GB VRAM.
        processor   : ``Qwen2_5OmniProcessor`` instance.
        args        : ``GrpoConfig`` instance (extends ``TrainingArguments``).
        train_dataset / eval_dataset : ``StepDataset`` instances.
        peft_config : Optional PEFT ``LoraConfig``.  When provided, LoRA adapters
                      are applied and the base model is used as the reference
                      (adapters toggled off via ``model.disable_adapter()``).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        processor,
        args: GrpoConfig,
        train_dataset,
        eval_dataset=None,
        peft_config=None,
    ) -> None:
        # Our dataset returns custom keys (conversation, solution, …) that are
        # consumed directly in compute_loss(), not by the model's forward().
        # Trainer's column-filtering logic would strip all of them and produce
        # an empty batch, so we disable it unconditionally.
        args.remove_unused_columns = False

        # Apply LoRA before passing to Trainer so Accelerator wraps the right object.
        if peft_config is not None:
            from peft import get_peft_model
            model = get_peft_model(model, peft_config)
            self._use_lora = True
            model.print_trainable_parameters()
        else:
            self._use_lora = False

        # Freeze encoders (guards against accidental full fine-tuning on encoders).
        freeze_encoders(model, vision=args.freeze_vision_encoder, audio=args.freeze_audio_encoder)

        super().__init__(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=grpo_collate_fn,
        )

        self.processor = processor

        # Cache GRPO hyperparameters for use in compute_loss (avoids repeated attr lookups).
        self._G = args.num_generations
        self._max_compl = args.max_completion_length
        self._beta = args.beta
        self._temperature = args.temperature
        self._iou_mode = args.iou_mode
        self._iou_lambda = args.iou_lambda
        self._matching = args.matching
        self._caption_metric = args.caption_metric
        self._count_reward_mu = args.count_reward_mu
        self._bj_taus = tuple(args.bj_taus)
        self._reward_weights = {
            "format":        args.format_weight,
            "step_iou":      args.iou_weight,
            "step_caption":  args.caption_weight,
            "step_count":    args.count_weight,
            "step_boundary": args.boundary_weight,
        }

        # EOS / PAD token ids for completion masking.
        self._eos_id = self.processor.tokenizer.eos_token_id
        self._pad_id = (
            self.processor.tokenizer.pad_token_id
            if self.processor.tokenizer.pad_token_id is not None
            else self._eos_id
        )

        # Optional per-step reward variance CSV (main process only).
        self._variance_csv_path: Path | None = (
            Path(args.output_dir) / "reward_variance.csv"
            if args.log_reward_variance else None
        )

    # ------------------------------------------------------------------
    # Eval override
    # ------------------------------------------------------------------

    def prediction_step(
        self,
        model: torch.nn.Module,
        inputs: dict,
        prediction_loss_only: bool,
        ignore_keys=None,
    ):
        """
        Override the default prediction_step to route through compute_loss.

        The default Trainer.prediction_step calls ``model(**inputs)`` directly,
        which fails for Qwen2.5-Omni under PEFT because the outer PeftModel
        does not implement forward().  Routing through compute_loss uses our
        custom GRPO objective (generate → reward → GRPO loss) instead.

        The returned loss is the mean GRPO loss over the G completions, which
        serves as the eval metric logged as ``eval_loss``.
        """
        with torch.no_grad():
            loss = self.compute_loss(model, inputs)
        return loss.detach(), None, None

    # ------------------------------------------------------------------
    # Input preparation override
    # ------------------------------------------------------------------

    def _prepare_inputs(self, inputs: dict) -> dict:
        """
        Skip Trainer's default _prepare_inputs logic.

        The default implementation moves tensors to the model device and then
        raises if the resulting dict is empty.  Our batch contains only Python
        objects (list-of-dicts, strings, floats) — no tensors — so the
        empty-batch check fires even though the batch is valid.

        Device placement is handled inside compute_loss → _process_conversation,
        so we can safely return the batch as-is.
        """
        return inputs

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
        """
        GRPO training step for a single prompt.

        ``inputs`` is a collated batch produced by ``grpo_collate_fn``.
        With ``per_device_train_batch_size=1`` (the only supported value),
        each list contains exactly one element.

        The step proceeds as follows:
          1. Process the conversation into model input tensors (prompt).
          2. Sample G completions from the policy model (no gradients).
          3. Decode completions to strings and compute rewards.
          4. Normalise rewards to group-relative advantages.
          5. For each completion, compute per-token log-probs (with gradients)
             and reference log-probs (no gradients, adapters disabled).
          6. Compute the GRPO loss and return.
        """
        # ### DEBUG: check that the batch is arriving intact
        # print('\n### DEBUG ###')
        # print("inputs keys:", list(inputs.keys()))
        # print('### END DEBUG ###\n')

        # ---- Unpack batch (always batch_size=1) ----
        conversation = inputs["conversation"][0]
        use_aiv = inputs["use_audio_in_video"][0]   # bool: audio-in-video flag
        gt_steps = inputs["solution"][0]            # list[dict]: ground-truth steps
        seg_dur = float(inputs["segment_duration"][0])
        seg_start_sec = float(inputs["segment_start_sec"][0])

        # ---- 1. Process conversation → prompt tensors ----
        # Wrap in try/except: video loading can fail for samples whose
        # pre-extracted frames are missing (falls back to io.read_video which
        # may return 0 frames → ValueError from smart_nframes).  Return safe
        # zero loss so all ranks stay in sync rather than crashing the run.
        try:
            prompt_inputs = self._process_conversation(conversation, use_aiv)
        except Exception as e:
            logger.warning(
                f"Skipping sample (video processing failed: {type(e).__name__}: {e}). "
                f"video_id={inputs.get('video_id', ['?'])[0]}"
            )
            return _skip_loss(model)

        prompt_len = prompt_inputs["input_ids"].shape[1]

        # Guard: skip samples whose prompt is too long to fit during the
        # gradient forward pass.  Long video segments can tokenise to 15-20k
        # tokens; the MLP intermediate activations scale with seq_len and OOM
        # before the loss is even computed.  Return zero loss so the step is
        # counted but produces no gradient update.
        max_prompt_len = getattr(self.args, "max_prompt_len", 12288)
        if prompt_len > max_prompt_len:
            logger.warning(
                f"Skipping sample (prompt_len={prompt_len} > max_prompt_len={max_prompt_len}). "
                f"video_id={inputs.get('video_id', ['?'])[0]}"
            )
            # Return a zero loss that still touches all trainable parameters so
            # gradient hooks fire on every rank — prevents NCCL allreduce timeout
            # when only some ranks skip a sample (same fix as SFT trainer).
            return _skip_loss(model)

        # ---- 2. Generate G completions (no grad) ----
        unwrapped = self.accelerator.unwrap_model(model)
        completion_ids_list: list[torch.Tensor] = []
        with torch.no_grad():
            for _ in range(self._G):
                cids = self._generate_one(unwrapped, prompt_inputs, prompt_len, use_aiv)
                completion_ids_list.append(cids)  # each: (1, L_c_g)

        # ---- 3. Decode and score ----
        completions = [
            self.processor.batch_decode(cids, skip_special_tokens=True)[0]
            for cids in completion_ids_list
        ]
        rewards, reward_components = self._compute_rewards(
            completions, gt_steps, seg_dur, seg_start_sec
        )  # (G,) on CPU, dict of per-component lists

        # ---- 4. Group-relative advantages ----
        rewards_dev = rewards.to(model.device if hasattr(model, "device")
                                 else next(model.parameters()).device)
        mean_r = rewards_dev.mean()
        std_r = rewards_dev.std()
        advantages = (rewards_dev - mean_r) / (std_r + 1e-4)  # (G,)

        # Release generation cache before the gradient-requiring forward passes.
        # KV cache, beam search buffers, and other no_grad allocations sit in
        # PyTorch's reserved-but-unallocated pool after generation; empty_cache()
        # returns them to CUDA so the policy forward has the full free budget.
        torch.cuda.empty_cache()

        # ---- 5 & 6. Per-completion GRPO loss ----
        losses: list[torch.Tensor] = []
        kl_means: list[float] = []  # per-completion mean per-token KL, for logging
        for g, (cids, adv) in enumerate(zip(completion_ids_list, advantages)):
            full_inputs, compl_mask = self._build_full_inputs(prompt_inputs, cids, prompt_len)

            # Policy log-probs (requires grad)
            policy_logps = self._get_per_token_logps(model, full_inputs, prompt_len, use_aiv)

            # Reference log-probs (no grad)
            if self._beta > 0.0:
                ref_logps = self._get_ref_logps(model, full_inputs, prompt_len, use_aiv)
                # Reverse KL, clipped to ≥ 0  (same as Time-R1)
                kl = torch.clamp(
                    torch.exp(ref_logps - policy_logps) - (ref_logps - policy_logps) - 1.0,
                    min=0.0,
                )
            else:
                kl = torch.zeros_like(policy_logps)

            # GRPO per-token loss (policy gradient with KL penalty)
            # exp(logps - logps.detach()) == 1 in value but carries the gradient
            per_tok = (
                torch.exp(policy_logps - policy_logps.detach()) * adv
                - self._beta * kl
            )
            loss_g = -(per_tok * compl_mask).sum() / (compl_mask.sum() + 1e-8)
            losses.append(loss_g)
            if self._beta > 0.0:
                kl_means.append(
                    ((kl.detach() * compl_mask).sum() / (compl_mask.sum() + 1e-8)).item()
                )

        loss = torch.stack(losses).mean()

        # ---- Logging ----
        self._log_step(
            rewards, completions, inputs,
            reward_components=reward_components,
            completion_ids_list=completion_ids_list,
            gt_steps=gt_steps,
            kl_means=kl_means,
        )

        return loss

    # ------------------------------------------------------------------
    # Processing helpers
    # ------------------------------------------------------------------

    def _process_conversation(
        self,
        conversation: list[dict],
        use_audio_in_video: bool,
    ) -> dict[str, torch.Tensor]:
        """
        Apply the Qwen2.5-Omni processor to a single conversation and return
        a dict of tensors on the model's device.
        """
        from qwen_omni_utils import process_mm_info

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
        # Move to model device and dtype.
        # For 4-bit QLoRA models, stored params are uint8 — use the first floating-point
        # param's dtype (LoRA adapters / norms are bf16) to get the correct compute dtype.
        device = next(self.model.parameters()).device
        dtype = next(
            (p.dtype for p in self.model.parameters() if p.is_floating_point()),
            torch.bfloat16,
        )
        return {
            k: v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device)
            for k, v in inputs.items()
        }

    def _generate_one(
        self,
        model: torch.nn.Module,
        prompt_inputs: dict[str, torch.Tensor],
        prompt_len: int,
        use_audio_in_video: bool,
    ) -> torch.Tensor:
        """
        Generate a single completion and return only the new token ids.

        Returns:
            Tensor of shape (1, L_c) containing completion token ids.
        """
        # Switch to eval mode for generation.  With gradient checkpointing enabled
        # the model forces use_cache=False when training=True, which disables the KV
        # cache.  Without a cache every decode step sees past_key_values=None →
        # get_rope_index is called with a single-token input_ids but a full-length
        # attention_mask → IndexError.  Eval mode re-enables the cache.
        # torch.no_grad() is already active at the call site so no gradients flow.
        model.eval()
        try:
            output = model.generate(
                **prompt_inputs,
                max_new_tokens=self._max_compl,
                do_sample=True,
                temperature=self._temperature,
                use_audio_in_video=use_audio_in_video,
                return_audio=False,
                pad_token_id=self._pad_id,
            )
        finally:
            model.train()
        return output[:, prompt_len:]  # strip prompt prefix

    def _build_full_inputs(
        self,
        prompt_inputs: dict[str, torch.Tensor],
        completion_ids: torch.Tensor,
        prompt_len: int,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """
        Concatenate completion token ids to the prompt inputs and build a
        per-token completion mask (1 = completion token, 0 = prompt token).

        Multimodal tensors (video frames, audio features, etc.) are carried
        over unchanged — they correspond to tokens in the prompt prefix and
        the model handles them correctly via its internal token-type routing.

        Returns:
            full_inputs  : dict with extended input_ids / attention_mask.
            compl_mask   : float tensor (1, L_c) that is 1 up to (and including)
                           the first EOS token in the completion, 0 thereafter.
        """
        device = completion_ids.device
        compl_len = completion_ids.shape[1]

        full_ids = torch.cat([prompt_inputs["input_ids"], completion_ids], dim=1)
        full_mask = torch.cat(
            [
                prompt_inputs["attention_mask"],
                torch.ones(1, compl_len, dtype=torch.long, device=device),
            ],
            dim=1,
        )

        full_inputs = dict(prompt_inputs)
        full_inputs["input_ids"] = full_ids
        full_inputs["attention_mask"] = full_mask

        # Completion mask: 1 from token 0 up to and including the first EOS.
        is_eos = (completion_ids == self._eos_id) | (completion_ids == self._pad_id)
        # cumsum <= 1 selects tokens before OR at the first EOS/pad
        compl_mask = (is_eos.float().cumsum(dim=1) <= 1).float()

        return full_inputs, compl_mask

    # ------------------------------------------------------------------
    # Log-probability helpers
    # ------------------------------------------------------------------

    def _logits_to_logps(
        self,
        logits: torch.Tensor,
        completion_ids: torch.Tensor,
        prompt_len: int,
    ) -> torch.Tensor:
        """
        Extract per-token log-probs for the completion tokens.

        Args:
            logits         : (1, L_p + L_c, V) — full sequence logits
            completion_ids : (1, L_c) — completion token ids
            prompt_len     : L_p

        Returns:
            (1, L_c) per-token log-probs
        """
        # Position i in logits predicts token i+1 (next-token objective).
        # Completion tokens start at position prompt_len in input_ids,
        # so they are predicted by logit positions prompt_len-1 … prompt_len+L_c-2.
        compl_logits = logits[:, prompt_len - 1 : prompt_len - 1 + completion_ids.shape[1], :]
        log_probs = compl_logits.log_softmax(dim=-1)
        return log_probs.gather(2, completion_ids.unsqueeze(-1)).squeeze(-1)

    @staticmethod
    def _lm_head_completion_hook(compl_start: int, compl_len: int):
        """
        Return a forward_pre_hook that slices the hidden states passed to
        lm_head down to the completion token positions only.

        Without this, lm_head materialises (1, seq_len, vocab_size) which is
        several GiB for long video prompts (e.g. 16 000 × 151 936 × 2 B ≈ 5 GiB).
        Slicing before the matmul reduces it to (1, L_c, vocab_size) — ~30×
        smaller — while the transformer backbone still attends over the full
        prompt context.
        """
        def hook(module, args):
            hidden = args[0]
            return (hidden[:, compl_start : compl_start + compl_len, :],)
        return hook

    def _thinker_completion_logps(
        self,
        thinker: torch.nn.Module,
        full_inputs: dict[str, torch.Tensor],
        completion_ids: torch.Tensor,
        prompt_len: int,
        use_audio_in_video: bool,
    ) -> torch.Tensor:
        """
        Run a thinker forward pass and return per-completion-token log-probs.

        Registers a lm_head pre-hook to materialise only the completion slice
        of the logit tensor instead of the full (seq_len, vocab_size) output.
        """
        L_c = completion_ids.shape[1]
        # Position prompt_len-1 predicts token prompt_len (the first completion token).
        compl_start = prompt_len - 1
        handle = thinker.lm_head.register_forward_pre_hook(
            self._lm_head_completion_hook(compl_start, L_c)
        )
        try:
            logits = thinker(**full_inputs, use_audio_in_video=use_audio_in_video).logits
            # logits is now (1, L_c, vocab_size) — already at completion positions
        finally:
            handle.remove()
        log_probs = logits.log_softmax(dim=-1)
        return log_probs.gather(2, completion_ids.unsqueeze(-1)).squeeze(-1)

    def _get_per_token_logps(
        self,
        model: torch.nn.Module,
        full_inputs: dict[str, torch.Tensor],
        prompt_len: int,
        use_audio_in_video: bool,
    ) -> torch.Tensor:
        """Policy model log-probs (with gradient)."""
        completion_ids = full_inputs["input_ids"][:, prompt_len:]
        # Qwen2_5OmniForConditionalGeneration does not implement forward() — it is
        # a Thinker+Talker orchestrator that only exposes generate().  Call the
        # thinker directly; the LoRA adapters live inside its sublayers so
        # gradients flow through them correctly.
        thinker = self.accelerator.unwrap_model(model).thinker
        return self._thinker_completion_logps(
            thinker, full_inputs, completion_ids, prompt_len, use_audio_in_video
        )

    def _get_ref_logps(
        self,
        model: torch.nn.Module,
        full_inputs: dict[str, torch.Tensor],
        prompt_len: int,
        use_audio_in_video: bool,
    ) -> torch.Tensor:
        """
        Reference model log-probs (no gradient).

        With LoRA: disables adapters so the frozen base model acts as the
        reference.  Without LoRA: uses the current model weights (equivalent
        to setting β=0 and should only be called if beta > 0 with LoRA).
        """
        completion_ids = full_inputs["input_ids"][:, prompt_len:]
        unwrapped = self.accelerator.unwrap_model(model)

        with torch.no_grad():
            if self._use_lora:
                with unwrapped.disable_adapter():
                    return self._thinker_completion_logps(
                        unwrapped.thinker, full_inputs, completion_ids, prompt_len, use_audio_in_video
                    )
            else:
                # No LoRA: reference == policy (KL = 0); caller should set beta=0.
                logger.warning_once(
                    "beta > 0 but no LoRA adapter found.  Reference == policy → KL = 0."
                )
                return self._thinker_completion_logps(
                    unwrapped.thinker, full_inputs, completion_ids, prompt_len, use_audio_in_video
                )

    # ------------------------------------------------------------------
    # Reward computation
    # ------------------------------------------------------------------

    def _compute_rewards(
        self,
        completions: list[str],
        gt_steps: list[dict],
        seg_dur: float,
        seg_start_sec: float,
    ) -> tuple[torch.Tensor, dict[str, list[float]]]:
        """
        Compute the weighted reward for each completion.

        Returns:
            (combined, components) — a CPU float tensor of shape (G,) and a dict
            mapping each reward name (format, step_iou, step_caption, step_count)
            to its unweighted per-completion values, for logging.
        """
        G = len(completions)
        solution = [gt_steps] * G
        seg_durs = [seg_dur] * G
        seg_starts = [seg_start_sec] * G

        fmt = format_reward(completions, solution)
        iou = step_iou_reward(
            completions, solution,
            iou_mode=self._iou_mode,
            matching=self._matching,
            iou_lambda=self._iou_lambda,
            segment_durations=seg_durs,
            segment_start_secs=seg_starts,
        )
        cap = step_caption_reward(
            completions, solution,
            matching=self._matching,
            caption_metric=self._caption_metric,
        )
        cnt = step_count_reward(
            completions, solution,
            count_reward_mu=self._count_reward_mu,
        )
        bnd = step_boundary_reward(
            completions, solution,
            bj_taus=self._bj_taus,
            segment_start_secs=seg_starts,
        )
        w = self._reward_weights
        combined = [
            w["format"] * f + w["step_iou"] * i + w["step_caption"] * c
            + w["step_count"] * n + w["step_boundary"] * b
            for f, i, c, n, b in zip(fmt, iou, cap, cnt, bnd)
        ]
        components = {"format": fmt, "step_iou": iou, "step_caption": cap, "step_count": cnt,
                      "step_boundary": bnd}
        return torch.tensor(combined, dtype=torch.float32), components

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_step(
        self,
        rewards: torch.Tensor,
        completions: list[str],
        inputs: dict[str, list],
        reward_components: dict[str, list[float]] | None = None,
        completion_ids_list: list[torch.Tensor] | None = None,
        gt_steps: list[dict] | None = None,
        kl_means: list[float] | None = None,
    ) -> None:
        """Log per-step statistics to the Trainer's log history.

        One step = one prompt with G rollouts (batch size 1), so ``reward/std``
        is the within-group std and ``reward/zero_std`` is a 0/1 flag; smoothed
        over steps it gives the fraction of groups with zero advantage (no
        gradient signal).
        """
        G = len(completions)
        n_valid = sum(
            1 for c in completions
            if c.strip().startswith("{") or c.strip().startswith("```")
        )
        reward_std = rewards.std().item()
        metrics = {
            "reward/mean": rewards.mean().item(),
            "reward/std": reward_std,
            "reward/max": rewards.max().item(),
            "reward/min": rewards.min().item(),
            "reward/zero_std": float(reward_std < 1e-6),
            "completions/valid_json_frac": n_valid / G,
            "completions/mean_length": sum(len(c) for c in completions) / G,
        }

        # Unweighted per-component rewards (mean over the G rollouts)
        if reward_components is not None:
            for name, vals in reward_components.items():
                metrics[f"reward/{name}"] = sum(vals) / len(vals)

        # Mean per-token KL to the reference (only when β > 0)
        if kl_means:
            metrics["kl/mean"] = sum(kl_means) / len(kl_means)

        # Completion length in tokens and truncation rate.  A completion is
        # truncated when it contains no EOS/pad token, i.e. generation stopped
        # at max_completion_length.
        if completion_ids_list is not None:
            n_tokens, n_trunc = [], 0
            for cids in completion_ids_list:
                is_end = ((cids[0] == self._eos_id) | (cids[0] == self._pad_id)).nonzero()
                if len(is_end) > 0:
                    n_tokens.append(int(is_end[0].item()))
                else:
                    n_tokens.append(int(cids.shape[1]))
                    n_trunc += 1
            metrics["completions/mean_tokens"] = sum(n_tokens) / G
            metrics["completions/truncated_frac"] = n_trunc / G

        # Step-count difference (n_pred − n_gt), over parseable completions only
        if gt_steps is not None:
            n_pred = [len(s) for s in (_parse_steps(c) for c in completions) if s is not None]
            if n_pred:
                metrics["steps/count_diff"] = sum(n_pred) / len(n_pred) - len(gt_steps)
                metrics["steps/pred_mean"] = sum(n_pred) / len(n_pred)
            metrics["steps/gt"] = float(len(gt_steps))
        # sample_id for traceability
        if "sample_id" in inputs:
            metrics["sample_id"] = inputs["sample_id"][0]
        self.log(metrics)

        # Per-step reward variance CSV (opt-in, main process only).
        if self._variance_csv_path is not None and self.is_world_process_zero():
            write_header = not self._variance_csv_path.exists()
            with self._variance_csv_path.open("a", newline="") as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow([
                        "step", "sample_id", "video_id",
                        "reward_mean", "reward_std", "reward_max", "reward_min",
                        "valid_json_frac", "mean_completion_len",
                    ])
                writer.writerow([
                    self.state.global_step,
                    inputs.get("sample_id", [""])[0],
                    inputs.get("video_id", [""])[0],
                    f"{metrics['reward/mean']:.6f}",
                    f"{metrics['reward/std']:.6f}",
                    f"{metrics['reward/max']:.6f}",
                    f"{metrics['reward/min']:.6f}",
                    f"{metrics['completions/valid_json_frac']:.4f}",
                    f"{metrics['completions/mean_length']:.1f}",
                ])
