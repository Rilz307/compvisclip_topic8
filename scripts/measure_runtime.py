#!/usr/bin/env python3
"""Ukur waktu inferensi dan puncak memori (best-effort).

Contoh:
  python scripts/measure_runtime.py --profile research --image data/private/fixtures/contoh.jpg --repeat 5
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.perahu_clip.config import get_profile
from src.perahu_clip.imaging import load_image
from src.perahu_clip.inference import classify_image
from src.perahu_clip.model import load_vision_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="research", choices=["research", "light"])
    parser.add_argument("--image", required=True, help="Path gambar contoh")
    parser.add_argument("--stage", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()

    profile = get_profile(args.profile)
    image = load_image(args.image)

    print(f"profile={profile.key} checkpoint={profile.checkpoint} stage={args.stage}")
    print("loading model...")
    t0 = time.perf_counter()
    loaded = load_vision_model(profile)
    load_s = time.perf_counter() - t0
    print(f"model_load_s={load_s:.3f} device={loaded.device} dtype={loaded.dtype}")

    # warmup
    for _ in range(args.warmup):
        classify_image(image, stage=args.stage, profile_key=profile.key, loaded_model=loaded)

    # CPU memory (Python allocations) best-effort
    tracemalloc.start()
    times = []
    for _ in range(args.repeat):
        t1 = time.perf_counter()
        result = classify_image(image, stage=args.stage, profile_key=profile.key, loaded_model=loaded)
        times.append(time.perf_counter() - t1)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"predicted={result.predicted_class} margin={result.margin:.6f} views={result.views_used}")
    print(f"latency_s_mean={statistics.mean(times):.4f} median={statistics.median(times):.4f} min={min(times):.4f} max={max(times):.4f}")
    print(f"python_tracemalloc_peak_mb={peak / (1024*1024):.2f} (best-effort, bukan total RSS proses)")

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            print(f"cuda_max_memory_allocated_mb={torch.cuda.max_memory_allocated() / (1024*1024):.2f}")
    except Exception as e:  # noqa: BLE001
        print(f"cuda_memory_check_error={e}")


if __name__ == "__main__":
    main()
