#!/usr/bin/env python3
"""Unduh bobot model CLIP untuk mempercepat cold start (mis. saat Docker build).

Contoh:
  python scripts/prefetch_model.py --profile research
  python scripts/prefetch_model.py --profile all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from transformers import CLIPModel, CLIPProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.perahu_clip.config import PROFILES, get_profile


def prefetch(profile_key: str) -> None:
    profile = get_profile(profile_key)
    print(f"[prefetch] downloading {profile.key}: {profile.checkpoint}")
    CLIPProcessor.from_pretrained(profile.checkpoint)
    # Unduh full model agar build_class_embeddings.py juga bisa jalan offline.
    CLIPModel.from_pretrained(profile.checkpoint)
    print(f"[prefetch] done: {profile.key}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="research", choices=[*PROFILES.keys(), "all"])
    args = parser.parse_args()
    keys = list(PROFILES.keys()) if args.profile == "all" else [args.profile]
    for key in keys:
        prefetch(key)


if __name__ == "__main__":
    main()
