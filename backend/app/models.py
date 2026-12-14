from dataclasses import dataclass

from . import config

UNET_ID = "unet-resnet34"
QWEN_ID = "qwen3vl-lora-deepstack"
QWEN_PROCESSOR_FILE = "preprocessor_config.json"
NO_WEIGHTS = "Brak pliku z wagami — model niedostępny."


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    version: str
    description: str
    available: bool


def weighted_model(model_id, name, version, description, available):
    return ModelSpec(model_id, name, version,
                     description if available else f"{NO_WEIGHTS} {description}", available)


def catalogue():
    return [
        ModelSpec(config.MODEL_ID, "Progowanie jasności (tryb testowy)", "0.1.0",
                  "Prosta metoda bez modelu AI, do sprawdzenia działania aplikacji. "
                  "Wynik nie jest segmentacją naczyń.", True),
        weighted_model(UNET_ID, "U-Net (ResNet-34)", config.UNET_MODEL_VERSION,
                       "Segmentacja naczyń: U-Net, wejście 512×512, normalizacja ImageNet.",
                       config.UNET_CHECKPOINT_PATH.is_file()),
        weighted_model(QWEN_ID, "CAVIAR — Qwen3-VL-8B (LoRA, DeepStack)", config.QWEN_MODEL_VERSION,
                       "Segmentacja naczyń: enkoder wizyjny Qwen3-VL-8B z adapterami LoRA i dekoderem, wejście 512×512.",
                       config.QWEN_CHECKPOINT_PATH.is_file()
                       and (config.QWEN_CHECKPOINT_PATH.parent / QWEN_PROCESSOR_FILE).is_file()),
    ]


def find_model(model_id):
    return next((model for model in catalogue() if model.id == model_id), None)
