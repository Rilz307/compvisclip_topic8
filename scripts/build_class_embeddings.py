#!/usr/bin/env python3
"""Hitung embedding teks kelas (Tahap 1-3) dan simpan sebagai artefak .npz.

Contoh:
  python scripts/build_class_embeddings.py --profile research
  python scripts/build_class_embeddings.py --profile light
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.perahu_clip.config import CLASSES, PROMPTS, artifact_path_for_profile, get_profile


def encode_class_text_matrix(model: CLIPModel, tokenizer: CLIPTokenizer, prompts: dict[str, list[str]], device: torch.device) -> torch.Tensor:
    """Bangun matriks embedding teks [n_classes, d] untuk satu tahap.

    Prosedur (identik dengan spesifikasi penelitian):
    - untuk tiap kelas: tokenisasi semua prompt (padding=True, truncation=True, max_length=77)
    - ambil text_model(...).pooler_output
    - proyeksikan dengan text_projection
    - L2-normalize per prompt, rata-ratakan, normalisasi ulang
    - susun dengan urutan CLASSES
    """
    rows = []
    for cls in CLASSES:
        texts = prompts[cls]
        tokens = tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        tokens = {k: v.to(device) for k, v in tokens.items()}
        with torch.inference_mode():
            text_out = model.text_model(**tokens)
            pooled = text_out.pooler_output
            proj = model.text_projection(pooled)
            proj = F.normalize(proj.float(), dim=-1)
            mean = F.normalize(proj.mean(dim=0, keepdim=True), dim=-1)
        rows.append(mean.cpu())
    return torch.cat(rows, dim=0)


def build(profile_key: str, output: Path | None = None) -> Path:
    profile = get_profile(profile_key)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    print(f"[build] profile={profile.key} checkpoint={profile.checkpoint}")
    print(f"[build] device={device} dtype={dtype}")

    tokenizer = CLIPTokenizer.from_pretrained(profile.checkpoint)
    model = CLIPModel.from_pretrained(profile.checkpoint, torch_dtype=dtype)
    model.to(device)
    model.eval()

    logit_scale = float(model.logit_scale.exp().float().item())
    print(f"[build] logit_scale(exp)={logit_scale:.6f}")

    matrices = {}
    for stage in (1, 2, 3):
        mat = encode_class_text_matrix(model, tokenizer, PROMPTS[stage], device)
        norms = torch.linalg.vector_norm(mat, dim=-1)
        print(f"[build] stage{stage} shape={tuple(mat.shape)} norms={[round(float(x), 6) for x in norms]}")
        matrices[f"stage{stage}"] = mat.numpy().astype(np.float32)

    out = output or artifact_path_for_profile(profile.key)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        stage1=matrices["stage1"],
        stage2=matrices["stage2"],
        stage3=matrices["stage3"],
        classes=np.array(CLASSES),
        model=np.array(profile.checkpoint),
        logit_scale=np.array(logit_scale, dtype=np.float32),
    )
    print(f"[build] saved: {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="research", choices=["research", "light"])
    parser.add_argument("--output", default=None, help="Path output .npz (opsional)")
    args = parser.parse_args()
    out = Path(args.output) if args.output else None
    build(args.profile, out)


if __name__ == "__main__":
    main()
