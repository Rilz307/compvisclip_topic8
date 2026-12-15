from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoConfig, CLIPProcessor, CLIPVisionModelWithProjection

from .config import ModelProfile


@dataclass
class LoadedModel:
    profile: ModelProfile
    processor: CLIPProcessor
    vision_model: CLIPVisionModelWithProjection
    device: torch.device
    dtype: torch.dtype


_model_cache: dict[str, LoadedModel] = {}
_cache_lock = threading.Lock()
_infer_lock = threading.Lock()


def get_infer_lock() -> threading.Lock:
    return _infer_lock


def resolve_device_dtype() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    return torch.device("cpu"), torch.float32


def load_vision_model(profile: ModelProfile) -> LoadedModel:
    """Muat CLIP vision+projection sekali per profil.

    Aplikasi memakai sisi vision saja; embedding teks disediakan sebagai artefak.
    """
    with _cache_lock:
        cached = _model_cache.get(profile.key)
        if cached is not None:
            return cached

        device, dtype = resolve_device_dtype()
        # CLIPProcessor memuat image processor + tokenizer config; kita hanya butuh image processor.
        processor = CLIPProcessor.from_pretrained(profile.checkpoint)

        # Kompatibilitas transformers: beberapa versi mengharapkan CLIPVisionConfig
        # (punya hidden_size) saat membangun CLIPVisionModelWithProjection, bukan CLIPConfig penuh.
        config = AutoConfig.from_pretrained(profile.checkpoint)
        vision_config = getattr(config, "vision_config", config)
        if getattr(vision_config, "projection_dim", None) is None and getattr(config, "projection_dim", None) is not None:
            vision_config.projection_dim = config.projection_dim

        try:
            vision_model = CLIPVisionModelWithProjection.from_pretrained(
                profile.checkpoint,
                config=vision_config,
                torch_dtype=dtype,
            )
        except Exception:
            # Fallback untuk versi/format config lain.
            vision_model = CLIPVisionModelWithProjection.from_pretrained(
                profile.checkpoint,
                torch_dtype=dtype,
            )
        vision_model.to(device)
        vision_model.eval()

        loaded = LoadedModel(
            profile=profile,
            processor=processor,
            vision_model=vision_model,
            device=device,
            dtype=dtype,
        )
        _model_cache[profile.key] = loaded
        return loaded


def model_runtime_info(loaded: LoadedModel) -> dict[str, Any]:
    return {
        "profile": loaded.profile.key,
        "checkpoint": loaded.profile.checkpoint,
        "device": str(loaded.device),
        "dtype": str(loaded.dtype).replace("torch.", ""),
    }
