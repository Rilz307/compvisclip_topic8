from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import (
    CLASSES,
    DEFAULT_LOGIT_SCALE,
    STAGE_DESCRIPTIONS,
    artifact_path_for_profile,
    get_profile,
)
from .imaging import load_image, make_tta_views
from .model import LoadedModel, get_infer_lock, load_vision_model

# Cache artefak embedding teks per (profile, path)
_artifact_cache: dict[tuple[str, str], dict[str, Any]] = {}


@dataclass
class PredictionResult:
    profile: str
    checkpoint: str
    stage: int
    stage_description: str
    classes: list[str]
    predicted_class: str
    predicted_index: int
    similarities: dict[str, float]
    probabilities: dict[str, float]
    margin: float
    logit_scale: float
    device: str
    dtype: str
    views_used: int
    fast_mode: bool
    per_view: list[dict[str, Any]]


def _load_embedding_artifact(profile_key: str) -> dict[str, Any]:
    path = artifact_path_for_profile(profile_key)
    cache_key = (profile_key, str(path.resolve()))
    if cache_key in _artifact_cache:
        return _artifact_cache[cache_key]
    if not path.exists():
        raise FileNotFoundError(
            f"Artefak embedding teks tidak ditemukan: {path}. "
            f"Jalankan: python scripts/build_class_embeddings.py --profile {profile_key}"
        )
    data = np.load(path, allow_pickle=False)
    classes = [str(x) for x in data["classes"].tolist()]
    if classes != CLASSES:
        raise ValueError(
            f"Urutan kelas di artefak ({classes}) tidak sama dengan config ({CLASSES})."
        )
    artifact = {
        "path": path,
        "classes": classes,
        "model": str(data["model"]),
        "logit_scale": float(data["logit_scale"]),
        "stage1": torch.from_numpy(data["stage1"]).float(),
        "stage2": torch.from_numpy(data["stage2"]).float(),
        "stage3": torch.from_numpy(data["stage3"]).float(),
    }
    # Validasi bentuk/norma ringan
    for s in ("stage1", "stage2", "stage3"):
        t = artifact[s]
        if t.shape != (len(CLASSES), t.shape[1]):
            raise ValueError(f"Bentuk {s} tidak valid: {tuple(t.shape)}")
        norms = torch.linalg.vector_norm(t, dim=-1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=1e-3):
            raise ValueError(f"Norma baris {s} tidak mendekati 1: {norms.tolist()}")
    _artifact_cache[cache_key] = artifact
    return artifact


def clear_artifact_cache() -> None:
    _artifact_cache.clear()


def artifact_status(profile_key: str) -> dict[str, Any]:
    path = artifact_path_for_profile(profile_key)
    info: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        return info
    try:
        art = _load_embedding_artifact(profile_key)
        info.update(
            {
                "model": art["model"],
                "logit_scale": art["logit_scale"],
                "dim": int(art["stage3"].shape[1]),
                "classes": art["classes"],
            }
        )
    except Exception as e:  # noqa: BLE001 - surface status to UI
        info["error"] = str(e)
    return info


def _embed_views(
    loaded: LoadedModel, views: list[Image.Image]
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Kembalikan (embedding gabungan [1,d], embedding per-view list of [1,d])."""
    processor = loaded.processor
    px = processor(images=views, return_tensors="pt")["pixel_values"].to(
        loaded.device, dtype=loaded.dtype
    )
    with torch.inference_mode():
        emb = F.normalize(loaded.vision_model(pixel_values=px).image_embeds.float(), dim=-1)
    per_view = [emb[i : i + 1] for i in range(emb.shape[0])]
    mean = F.normalize(emb.mean(dim=0, keepdim=True), dim=-1)
    return mean, per_view


def _score(image_emb: torch.Tensor, text_emb: torch.Tensor, logit_scale: float) -> dict[str, Any]:
    # image_emb: [1,d], text_emb: [3,d]
    # text embedding artefak tersimpan di CPU; pindahkan ke device image_emb (cuda/cpu).
    text_emb = text_emb.to(device=image_emb.device, dtype=image_emb.dtype)
    sims = (image_emb @ text_emb.T).squeeze(0).float()  # [3]
    probs = torch.softmax(torch.tensor(logit_scale, device=sims.device) * sims, dim=0)
    order = torch.argsort(sims, descending=True)
    top1 = float(sims[order[0]].item())
    top2 = float(sims[order[1]].item())
    pred_idx = int(order[0].item())
    return {
        "similarities": {CLASSES[i]: float(sims[i].item()) for i in range(len(CLASSES))},
        "probabilities": {CLASSES[i]: float(probs[i].item()) for i in range(len(CLASSES))},
        "predicted_index": pred_idx,
        "predicted_class": CLASSES[pred_idx],
        "margin": top1 - top2,
    }


def classify_image(
    image: Image.Image | str | Path,
    stage: int = 3,
    profile_key: str | None = None,
    fast_mode: bool = False,
    loaded_model: LoadedModel | None = None,
) -> PredictionResult:
    if stage not in (1, 2, 3):
        raise ValueError("stage harus 1, 2, atau 3")
    profile = get_profile(profile_key)
    artifact = _load_embedding_artifact(profile.key)

    if isinstance(image, (str, Path)):
        image = load_image(image)
    else:
        # Pastikan RGB (jaga-jaga kalau caller memberi PIL image mentah)
        image = image.convert("RGB")

    if stage == 3:
        views = [image] if fast_mode else make_tta_views(image)
    else:
        views = [image]

    if loaded_model is None:
        loaded_model = load_vision_model(profile)
    elif loaded_model.profile.key != profile.key:
        raise ValueError(
            f"loaded_model profil ({loaded_model.profile.key}) != diminta ({profile.key})"
        )

    text_emb = artifact[f"stage{stage}"]
    logit_scale = float(artifact.get("logit_scale", DEFAULT_LOGIT_SCALE))

    with get_infer_lock():
        mean_emb, per_view_embs = _embed_views(loaded_model, views)

    scored = _score(mean_emb, text_emb, logit_scale)
    per_view = []
    if stage == 3:
        view_names = ["original", "hflip", "crop_75", "crop_55"]
        if fast_mode:
            view_names = ["original (fast mode)"]
        for name, emb in zip(view_names, per_view_embs):
            v = _score(emb, text_emb, logit_scale)
            v["view"] = name
            per_view.append(v)

    return PredictionResult(
        profile=profile.key,
        checkpoint=profile.checkpoint,
        stage=stage,
        stage_description=STAGE_DESCRIPTIONS[stage],
        classes=list(CLASSES),
        predicted_class=scored["predicted_class"],
        predicted_index=scored["predicted_index"],
        similarities=scored["similarities"],
        probabilities=scored["probabilities"],
        margin=scored["margin"],
        logit_scale=logit_scale,
        device=str(loaded_model.device),
        dtype=str(loaded_model.dtype).replace("torch.", ""),
        views_used=len(views),
        fast_mode=bool(fast_mode) and stage == 3,
        per_view=per_view,
    )


def result_to_dict(result: PredictionResult) -> dict[str, Any]:
    return {
        "profile": result.profile,
        "checkpoint": result.checkpoint,
        "stage": result.stage,
        "stage_description": result.stage_description,
        "classes": result.classes,
        "predicted_class": result.predicted_class,
        "predicted_index": result.predicted_index,
        "similarities": result.similarities,
        "probabilities": result.probabilities,
        "margin": result.margin,
        "logit_scale": result.logit_scale,
        "device": result.device,
        "dtype": result.dtype,
        "views_used": result.views_used,
        "fast_mode": result.fast_mode,
        "per_view": result.per_view,
    }
