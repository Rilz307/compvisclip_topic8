#!/usr/bin/env python3
"""Bangun referensi margin dari log prediksi notebook (file 2).

Input: 2_log_prediksi_lengkap.csv (privat, jangan di-commit).
       Dicari via --input, atau otomatis di PRIVATE_DATA_DIR.
Output: artifacts/margin_reference_research.json (tanpa path/nama file)

Referensi ini hanya untuk profil `research`, Tahap 3.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.perahu_clip.config import CLASSES, find_log_csv, margin_reference_path, resolve_private_data_dir

REQUIRED_COLS = [f"similarity_tahap_3_{c}" for c in CLASSES]


def build(input_csv: Path, output: Path) -> Path:
    if not input_csv.exists():
        raise FileNotFoundError(f"Input tidak ditemukan: {input_csv}")

    margins: list[float] = []
    with input_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Kolom wajib tidak ada: {missing}. Kolom tersedia: {reader.fieldnames}")
        for i, row in enumerate(reader, start=2):
            sims = []
            for c in CLASSES:
                raw = (row.get(f"similarity_tahap_3_{c}") or "").strip()
                if raw == "":
                    raise ValueError(f"Baris {i}: similarity_tahap_3_{c} kosong")
                val = float(raw)
                if not math.isfinite(val):
                    raise ValueError(f"Baris {i}: similarity_tahap_3_{c} tidak finite: {val}")
                sims.append(val)
            sims_sorted = sorted(sims)
            margins.append(sims_sorted[-1] - sims_sorted[-2])

    if not margins:
        raise ValueError("Tidak ada baris data yang terbaca")

    margins_sorted = sorted(margins)
    payload = {
        "profile": "research",
        "stage": 3,
        "n": len(margins_sorted),
        "margins_sorted": [round(m, 8) for m in margins_sorted],
        "note": (
            "Margin top1-top2 cosine similarity dari log penelitian (93 gambar, Tahap 3, "
            "profil research). Konteks deskriptif, bukan kalibrasi atau tingkat keyakinan. "
            "Tidak mengandung path atau nama file."
        ),
        "source_columns": REQUIRED_COLS,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"[margin] rows={len(margins_sorted)} min={margins_sorted[0]:.6f} max={margins_sorted[-1]:.6f}")
    print(f"[margin] saved: {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None, help="Path CSV log prediksi notebook (privat). Default: cari di PRIVATE_DATA_DIR")
    parser.add_argument("--output", default=str(margin_reference_path()), help="Path output JSON")
    args = parser.parse_args()

    if args.input:
        input_csv = Path(args.input)
    else:
        private_dir = resolve_private_data_dir()
        found = find_log_csv(private_dir)
        if not found:
            raise SystemExit(
                f"Tidak menemukan 2_log_prediksi_lengkap.csv di PRIVATE_DATA_DIR={private_dir}. "
                "Set PRIVATE_DATA_DIR atau beri --input."
            )
        input_csv = found
        print(f"[margin] input auto-detected: {input_csv}")

    build(input_csv, Path(args.output))


if __name__ == "__main__":
    main()
