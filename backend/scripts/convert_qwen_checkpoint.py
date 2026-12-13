"""Training checkpoint -> app checkpoint (vision tower with merged LoRA, decoder, fusion).

docker compose --profile test run --rm --no-deps -v ./checkpoints/qwen:/out tests \
    python -m scripts.convert_qwen_checkpoint --checkpoint /out/qwen_seg_best_LoRA_deepstack.pth --out-dir /out
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open
import torch
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from app.qwen import CHECKPOINT_FORMAT, IMAGE_SIZE, PROCESSOR_FILE, DeepStackFusion, SegDecoder

BASE_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
VISUAL_PREFIXES = ("model.visual.", "visual.")
LORA_SUFFIXES = (".lora_A.weight", ".lora_B.weight")
LORA_SCALING = 2.0


def visual_key(key):
    marker = key.find("visual.")
    if marker < 0:
        raise ValueError(f"LoRA weight outside the vision tower: {key}")
    return key[marker + len("visual."):]


def merge_lora(visual, lora_state, scaling):
    merged = dict(visual)
    modules = set()
    for key in lora_state:
        if not key.endswith(LORA_SUFFIXES):
            raise ValueError(f"Unexpected LoRA entry: {key}")
        modules.add(key[:-len(".lora_A.weight")])
    for module in sorted(modules):
        down = lora_state.get(module + ".lora_A.weight")
        up = lora_state.get(module + ".lora_B.weight")
        if down is None or up is None:
            raise ValueError(f"Incomplete LoRA pair: {module}")
        target = visual_key(module) + ".weight"
        if target not in merged:
            raise ValueError(f"LoRA target missing from base weights: {target}")
        weight = merged[target]
        merged[target] = (weight.float() + scaling * (up.float() @ down.float())).to(weight.dtype)
    return merged, len(modules)


def base_visual_weights(base_model, revision):
    index_path = hf_hub_download(base_model, "model.safetensors.index.json", revision=revision)
    weight_map = json.loads(Path(index_path).read_text(encoding="utf-8"))["weight_map"]
    shards = {}
    for key, shard in weight_map.items():
        prefix = next((prefix for prefix in VISUAL_PREFIXES if key.startswith(prefix)), None)
        if prefix:
            shards.setdefault(shard, []).append((key, key[len(prefix):]))
    if not shards:
        raise ValueError("No vision tower weights found in the base model")
    visual = {}
    for shard, keys in sorted(shards.items()):
        print(f"Reading {len(keys)} vision tensors from {shard}")
        with safe_open(hf_hub_download(base_model, shard, revision=revision), framework="pt") as weights:
            for key, name in keys:
                visual[name] = weights.get_tensor(key)
    return visual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--output-name", default="qwen_seg.pth")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--revision")
    args = parser.parse_args()

    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    settings = source.get("config", {})
    if not settings.get("use_deepstack") or source.get("fusion") is None:
        raise SystemExit("Expected the DeepStack variant of train_qwen_seg_new.py")
    if settings.get("model_id", BASE_MODEL) != args.base_model:
        raise SystemExit(f"Checkpoint was trained on {settings['model_id']}, not {args.base_model}")

    vision_config = AutoConfig.from_pretrained(args.base_model, revision=args.revision).vision_config
    visual = base_visual_weights(args.base_model, args.revision)
    lora_state = source.get("lora_state") or {}
    if settings.get("use_lora") and not lora_state:
        raise SystemExit("Checkpoint declares LoRA but contains no LoRA weights")
    if lora_state:
        visual, merged = merge_lora(visual, lora_state, scaling=LORA_SCALING)
        print(f"Merged {merged} LoRA modules (r={settings.get('lora_r')}, alpha=2r)")

    Qwen3VLVisionModel(vision_config).load_state_dict(visual, strict=True)
    SegDecoder(vision_config.out_hidden_size).load_state_dict(source["decoder"], strict=True)
    DeepStackFusion(1 + len(vision_config.deepstack_visual_indexes)).load_state_dict(source["fusion"], strict=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(args.base_model, revision=args.revision).image_processor
    processor.save_pretrained(str(args.out_dir))
    print(f"Saved {type(processor).__name__} to {args.out_dir / PROCESSOR_FILE}")
    output = args.out_dir / args.output_name
    torch.save({
        "format": CHECKPOINT_FORMAT,
        "base_model": args.base_model,
        "image_size": IMAGE_SIZE,
        "vision_config": vision_config.to_dict(),
        "visual": {key: value.to(torch.bfloat16).contiguous() for key, value in visual.items()},
        "decoder": source["decoder"],
        "fusion": source["fusion"],
        "epoch": source.get("epoch"),
        "val_dice": source.get("val_dice"),
    }, output)
    print(f"Saved {output} ({output.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
