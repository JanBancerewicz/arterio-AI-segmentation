"""Qwen3-VL adapter matching train_qwen_seg_new.py (LoRA, DeepStack) on the vision tower only."""
from functools import lru_cache
import json
from pathlib import Path

import cv2
from PIL import Image
import torch
from torch import nn
import transformers
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from .inference import ModelLoadError, OutOfMemoryError

IMAGE_SIZE = 512
CHECKPOINT_FORMAT = "arterio-qwen-seg/1"
PROCESSOR_FILE = "preprocessor_config.json"
PROCESSOR_TYPES = {"Qwen2VLImageProcessor", "Qwen2VLImageProcessorFast"}


class SegDecoder(nn.Module):
    def __init__(self, in_channels, base_channels=512):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        channels = [base_channels, 256, 128, 64, 32, 16]
        self.stages = nn.ModuleList(self.block(channels[i], channels[i + 1]) for i in range(len(channels) - 1))
        self.head = nn.Conv2d(channels[-1], 1, kernel_size=1)

    @staticmethod
    def block(in_channels, out_channels):
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.project(x)
        for stage in self.stages:
            x = stage(x)
        return self.head(x)


class DeepStackFusion(nn.Module):
    def __init__(self, n_sources):
        super().__init__()
        self.n_sources = n_sources
        self.logits = nn.Parameter(torch.zeros(n_sources))

    def forward(self, features):
        weights = torch.softmax(self.logits, dim=0)
        fused = weights[0] * features[0]
        for index in range(1, self.n_sources):
            fused = fused + weights[index] * features[index]
        return fused


def load_processor(folder):
    path = Path(folder) / PROCESSOR_FILE
    if not path.is_file():
        raise ModelLoadError("Missing Qwen image processor configuration next to the checkpoint")
    processor_type = json.loads(path.read_text(encoding="utf-8")).get("image_processor_type")
    if processor_type not in PROCESSOR_TYPES:
        raise ModelLoadError("Unexpected Qwen image processor type")
    return getattr(transformers, processor_type).from_pretrained(str(folder), local_files_only=True)


class QwenSegmenter:
    def __init__(self, checkpoint_path, device="cpu", threshold=0.5):
        self.threshold = threshold
        self.device = torch.device(device)
        try:
            if self.device.type == "cuda" and not torch.cuda.is_available():
                raise ModelLoadError("Configured CUDA device is unavailable")
            checkpoint_path = Path(checkpoint_path)
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if not isinstance(checkpoint, dict) or checkpoint.get("format") != CHECKPOINT_FORMAT:
                raise ModelLoadError("Expected a checkpoint produced by convert_qwen_checkpoint.py")
            vision_config = Qwen3VLVisionConfig(**checkpoint["vision_config"])
            self.grid = IMAGE_SIZE // vision_config.patch_size // vision_config.spatial_merge_size
            if checkpoint.get("image_size") != IMAGE_SIZE or self.grid * vision_config.patch_size * vision_config.spatial_merge_size != IMAGE_SIZE:
                raise ModelLoadError("Checkpoint must describe Qwen3-VL segmentation with 512x512 input")
            self.visual = Qwen3VLVisionModel(vision_config)
            self.visual.load_state_dict(checkpoint["visual"], strict=True)
            self.decoder = SegDecoder(vision_config.out_hidden_size)
            self.decoder.load_state_dict(checkpoint["decoder"], strict=True)
            self.fusion = DeepStackFusion(1 + len(vision_config.deepstack_visual_indexes))
            self.fusion.load_state_dict(checkpoint["fusion"], strict=True)
            self.processor = load_processor(checkpoint_path.parent)
            self.visual.to(self.device, dtype=torch.bfloat16).eval()
            self.decoder.to(self.device).eval()
            self.fusion.to(self.device).eval()
        except torch.cuda.OutOfMemoryError as exc:
            raise OutOfMemoryError("Insufficient GPU memory while loading Qwen") from exc
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError("Cannot load the configured Qwen checkpoint") from exc

    def preprocess(self, image_path):
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("Cannot decode inference input")
        size = (gray.shape[1], gray.shape[0])
        resized = cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        processed = self.processor(images=[Image.fromarray(rgb)], return_tensors="pt")
        grid_thw = processed["image_grid_thw"]
        merge = self.visual.config.spatial_merge_size
        if grid_thw.tolist() != [[1, self.grid * merge, self.grid * merge]]:
            raise ValueError("Unexpected Qwen patch grid")
        return (processed["pixel_values"], grid_thw), size

    def spatial(self, features):
        channels = features.shape[-1]
        return features.view(1, self.grid, self.grid, channels).permute(0, 3, 1, 2).contiguous()

    def predict(self, inputs):
        pixel_values, grid_thw = inputs
        try:
            with torch.inference_mode(), torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                last, deepstack = self.visual(hidden_states=pixel_values.to(self.device, dtype=torch.bfloat16),
                                              grid_thw=grid_thw.to(self.device))
                fused = self.fusion([self.spatial(features) for features in (last, *deepstack)])
                logits = self.decoder(fused.float())
            probabilities = logits.float().sigmoid()
            return (probabilities[0, 0] > self.threshold).to(torch.uint8).cpu().numpy() * 255
        except torch.cuda.OutOfMemoryError as exc:
            raise OutOfMemoryError("Insufficient GPU memory during Qwen inference") from exc

    @staticmethod
    def restore_mask(mask, size):
        return Image.fromarray(mask).resize(size, Image.Resampling.NEAREST)


@lru_cache(maxsize=1)
def get_segmenter(checkpoint_path, version, device, threshold):
    return QwenSegmenter(checkpoint_path, device=device, threshold=threshold)
