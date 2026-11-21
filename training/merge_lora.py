"""
Merge a PEFT LoRA adapter (trained on Qwen2_5OmniForConditionalGeneration) into
the base model weights and save a standard HuggingFace checkpoint.

The merged SFT checkpoint is the starting point of GRPO training, so that
disable_adapter() on the new GRPO LoRA yields the SFT model as the KL reference
distribution, not the original base model. The merged GRPO checkpoint (SFT merged
model + GRPO adapter) is the model evaluated in the paper.

The SFT training scripts save adapters with weight keys in the FULL model
namespace (base_model.model.thinker.*) because they load
Qwen2_5OmniForConditionalGeneration.  This script merges in that same namespace
so the output is a valid Qwen2_5OmniForConditionalGeneration checkpoint.

Usage:
    python training/merge_lora.py --adapter_path runs/sft_7b_av \\
        --base_path <Qwen2.5-Omni-7B> --output_path runs/sft_7b_av_merged
    python training/merge_lora.py --adapter_path runs/grpo_7b_av \\
        --base_path runs/sft_7b_av_merged --output_path runs/grpo_7b_av_merged
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import torch

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


_PEFT_META = {"peft_type", "base_model_name_or_path", "revision", "auto_mapping"}


def lora_config_from_dict(adapter_cfg: dict):
    """LoraConfig of an adapter_config.json, tolerant of newer PEFT versions: fields unknown to the
    installed PEFT are dropped when unset (None, False or empty: the feature was not used, so the
    LoRA computation is unchanged); an unknown field that is set is an error."""
    import dataclasses
    from peft import LoraConfig

    known = {f.name for f in dataclasses.fields(LoraConfig)}
    kwargs, dropped = {}, []
    for k, v in adapter_cfg.items():
        if k in _PEFT_META:
            continue
        if k in known:
            kwargs[k] = v
        elif v in (None, False, "", [], {}):
            dropped.append(k)
        else:
            raise ValueError(f"adapter_config.json sets {k}={v!r}, which this PEFT version does not "
                             f"support: install the PEFT version the adapter was trained with")
    if dropped:
        logger.info("Ignored unset fields of a newer PEFT version: %s", ", ".join(dropped))
    return LoraConfig(**kwargs)


def merge(adapter_path: str, base_path: str, output_path: str) -> None:
    """Load base model, apply LoRA adapter, merge, and save."""
    from peft import get_peft_model, set_peft_model_state_dict
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    # Qwen2.5-Omni's from_pretrained requires spk_dict.pt (speaker data of the speech output,
    # unused here), which merged checkpoints do not contain: create an empty one, as
    # training/grpo/train.py does for its model.
    spk_dict = Path(base_path) / "spk_dict.pt"
    if Path(base_path).is_dir() and not spk_dict.exists():
        torch.save({}, spk_dict)
        logger.info("Created an empty %s.", spk_dict)

    logger.info("Loading base model from %s …", base_path)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        base_path,
        torch_dtype=torch.bfloat16,
        device_map="cpu",   # merge on CPU — no VRAM required
        low_cpu_mem_usage=True,
    )
    logger.info("Base model loaded.")

    # Resolve to absolute path and load adapter manually — some PEFT versions
    # reject local paths in PeftModel.from_pretrained with no filesystem fallback.
    adapter_path = str(Path(adapter_path).resolve())
    logger.info("Loading LoRA adapter from %s …", adapter_path)

    adapter_cfg_path = os.path.join(adapter_path, "adapter_config.json")
    if not os.path.isfile(adapter_cfg_path):
        raise FileNotFoundError(f"adapter_config.json not found at {adapter_path}")
    with open(adapter_cfg_path) as f:
        adapter_cfg = json.load(f)

    recorded_base = adapter_cfg.get("base_model_name_or_path", "")
    if recorded_base and not base_path.endswith(recorded_base.rstrip("/")):
        logger.warning(
            "adapter_config.json records base_model_name_or_path=%r "
            "but --base_path is %r — make sure these point to the same weights.",
            recorded_base,
            base_path,
        )

    lora_config = lora_config_from_dict(adapter_cfg)
    model = get_peft_model(model, lora_config)

    safetensors_path = os.path.join(adapter_path, "adapter_model.safetensors")
    bin_path = os.path.join(adapter_path, "adapter_model.bin")
    if os.path.isfile(safetensors_path):
        from safetensors.torch import load_file
        state_dict = load_file(safetensors_path)
    elif os.path.isfile(bin_path):
        state_dict = torch.load(bin_path, map_location="cpu")
    else:
        raise FileNotFoundError(f"No adapter weights (adapter_model.safetensors/.bin) in {adapter_path}")
    set_peft_model_state_dict(model, state_dict)
    logger.info("LoRA adapter loaded.  Merging …")

    model = model.merge_and_unload()
    logger.info("Merge complete.")

    Path(output_path).mkdir(parents=True, exist_ok=True)
    logger.info("Saving merged model to %s …", output_path)
    model.save_pretrained(output_path)

    logger.info("Saving processor …")
    processor = Qwen2_5OmniProcessor.from_pretrained(base_path)
    processor.save_pretrained(output_path)

    logger.info("Done.  Merged checkpoint saved to %s", output_path)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Total parameters: %.1fM", n_params / 1e6)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge a PEFT LoRA adapter into Qwen2.5-Omni base weights."
    )
    parser.add_argument(
        "--adapter_path", required=True,
        help="Path to the PEFT adapter checkpoint directory (contains adapter_config.json).",
    )
    parser.add_argument(
        "--base_path", required=True,
        help="Path to the base Qwen2.5-Omni HuggingFace model directory.",
    )
    parser.add_argument(
        "--output_path", required=True,
        help="Directory to save the merged checkpoint.",
    )
    args = parser.parse_args()
    merge(args.adapter_path, args.base_path, args.output_path)


if __name__ == "__main__":
    main()
