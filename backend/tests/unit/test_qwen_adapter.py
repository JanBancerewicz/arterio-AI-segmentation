import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_vl")

import numpy as np
from PIL import Image
from transformers import Qwen2VLImageProcessor
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from app.inference import ModelLoadError
from app.qwen import CHECKPOINT_FORMAT, IMAGE_SIZE, DeepStackFusion, QwenSegmenter, SegDecoder
from scripts.convert_qwen_checkpoint import merge_lora, visual_key

TINY_VISION = {"depth": 3, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 48,
               "num_position_embeddings": 64, "deepstack_visual_indexes": [0, 1, 2]}


def tiny_checkpoint(folder, **changes):
    torch.manual_seed(0)
    vision_config = Qwen3VLVisionConfig(**TINY_VISION)
    checkpoint = {
        "format": CHECKPOINT_FORMAT,
        "image_size": IMAGE_SIZE,
        "vision_config": vision_config.to_dict(),
        "visual": Qwen3VLVisionModel(vision_config).state_dict(),
        "decoder": SegDecoder(vision_config.out_hidden_size).state_dict(),
        "fusion": DeepStackFusion(4).state_dict(),
        **changes,
    }
    path = folder / "qwen_seg.pth"
    torch.save(checkpoint, path)
    Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2,
                          image_mean=[0.5] * 3, image_std=[0.5] * 3).save_pretrained(str(folder))
    return path


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return tiny_checkpoint(tmp_path_factory.mktemp("qwen"))


@pytest.fixture(scope="module")
def segmenter(checkpoint):
    return QwenSegmenter(checkpoint)


def test_missing_checkpoint(tmp_path):
    with pytest.raises(ModelLoadError):
        QwenSegmenter(tmp_path / "missing.pth")


def test_training_checkpoint_is_refused(tmp_path):
    path = tmp_path / "qwen_seg_best_LoRA_deepstack.pth"
    torch.save({"decoder": {}, "fusion": {}, "lora_state": {}, "config": {"use_lora": True}}, path)
    with pytest.raises(ModelLoadError, match="convert_qwen_checkpoint"):
        QwenSegmenter(path)


def test_other_input_size_is_refused(tmp_path):
    with pytest.raises(ModelLoadError, match="512x512"):
        QwenSegmenter(tiny_checkpoint(tmp_path, image_size=448))


def test_mismatched_vision_weights_are_refused(tmp_path):
    vision_config = Qwen3VLVisionConfig(**TINY_VISION)
    state = Qwen3VLVisionModel(vision_config).state_dict()
    state.pop(next(iter(state)))
    with pytest.raises(ModelLoadError):
        QwenSegmenter(tiny_checkpoint(tmp_path, visual=state))


def test_missing_image_processor_is_refused(tmp_path):
    path = tiny_checkpoint(tmp_path)
    (tmp_path / "preprocessor_config.json").unlink()
    with pytest.raises(ModelLoadError, match="processor"):
        QwenSegmenter(path)


def test_unexpected_image_processor_is_refused(tmp_path):
    path = tiny_checkpoint(tmp_path)
    processor_file = tmp_path / "preprocessor_config.json"
    settings = json.loads(processor_file.read_text(encoding="utf-8"))
    processor_file.write_text(json.dumps({**settings, "image_processor_type": "CLIPImageProcessor"}), encoding="utf-8")
    with pytest.raises(ModelLoadError, match="processor type"):
        QwenSegmenter(path)


def test_cuda_unavailable_is_load_error(checkpoint, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ModelLoadError, match="CUDA"):
        QwenSegmenter(checkpoint, device="cuda")


def test_preprocess_matches_training_grid(segmenter, tmp_path):
    path = tmp_path / "frame.png"
    Image.new("L", (700, 400), 90).save(path)
    (pixel_values, grid_thw), size = segmenter.preprocess(path)
    assert size == (700, 400)
    assert grid_thw.tolist() == [[1, 32, 32]]
    assert pixel_values.shape == (32 * 32, 3 * 2 * 16 * 16)


def test_preprocess_rejects_undecodable_file(segmenter, tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        segmenter.preprocess(path)


def test_prediction_is_binary_mask_in_original_size(segmenter, tmp_path):
    path = tmp_path / "frame.png"
    Image.new("L", (300, 260), 140).save(path)
    inputs, size = segmenter.preprocess(path)
    mask = segmenter.predict(inputs)
    assert mask.shape == (IMAGE_SIZE, IMAGE_SIZE) and mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 255}
    restored = segmenter.restore_mask(mask, size)
    assert restored.size == (300, 260)
    assert set(np.unique(np.asarray(restored))) <= {0, 255}


def test_visual_key_strips_peft_prefix():
    assert visual_key("base_model.model.model.visual.blocks.0.attn.qkv") == "blocks.0.attn.qkv"
    with pytest.raises(ValueError, match="outside"):
        visual_key("base_model.model.model.language_model.layers.0.mlp.up_proj")


def test_merge_lora_adds_scaled_low_rank_update():
    weight = torch.randn(6, 4)
    down, up = torch.randn(2, 4), torch.randn(6, 2)
    prefix = "base_model.model.model.visual.blocks.0.attn.qkv"
    merged, count = merge_lora({"blocks.0.attn.qkv.weight": weight, "blocks.0.attn.qkv.bias": torch.zeros(6)},
                               {prefix + ".lora_A.weight": down, prefix + ".lora_B.weight": up}, scaling=2.0)
    assert count == 1
    assert torch.allclose(merged["blocks.0.attn.qkv.weight"], weight + 2.0 * up @ down)
    assert torch.equal(merged["blocks.0.attn.qkv.bias"], torch.zeros(6))


def test_merge_lora_refuses_incomplete_or_foreign_weights():
    prefix = "base_model.model.model.visual.blocks.0.attn.qkv"
    with pytest.raises(ValueError, match="Incomplete"):
        merge_lora({"blocks.0.attn.qkv.weight": torch.zeros(2, 2)}, {prefix + ".lora_A.weight": torch.zeros(1, 2)}, 2.0)
    with pytest.raises(ValueError, match="missing"):
        merge_lora({}, {prefix + ".lora_A.weight": torch.zeros(1, 2), prefix + ".lora_B.weight": torch.zeros(2, 1)}, 2.0)
    with pytest.raises(ValueError, match="Unexpected"):
        merge_lora({}, {prefix + ".lora_embedding_A": torch.zeros(1)}, 2.0)
