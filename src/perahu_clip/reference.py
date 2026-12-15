from __future__ import annotations

import json
from typing import Any

from .config import margin_reference_path


_cache: dict[str, Any] | None = None
_cache_mtime: float | None = None


def load_margin_reference() -> dict[str, Any] | None:
    """Muat referensi margin (hasil turunan, tanpa path/nama file).

    Mengembalikan None jika file tidak ada atau tidak valid.
    """
    global _cache, _cache_mtime
    path = margin_reference_path()
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    if _cache is not None and _cache_mtime == mtime:
        return _cache
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    margins = data.get("margins_sorted")
    if not isinstance(margins, list) or not margins:
        return None
    _cache = data
    _cache_mtime = mtime
    return data


def margin_percentile(margin: float, reference: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Hitung persentil margin terhadap distribusi penelitian.

    Definisi: persentase margin penelitian yang <= margin ini.
    Ini konteks deskriptif, bukan kalibrasi atau tingkat keyakinan.
    """
    ref = reference or load_margin_reference()
    if not ref:
        return None
    margins = ref.get("margins_sorted")
    if not isinstance(margins, list) or not margins:
        return None
    # bisect-like count (margins_sorted ascending)
    count_le = 0
    for m in margins:
        if float(m) <= margin:
            count_le += 1
        else:
            break
    percentile = 100.0 * count_le / len(margins)
    return {
        "percentile": percentile,
        "n_reference": len(margins),
        "reference_profile": ref.get("profile"),
        "reference_stage": ref.get("stage"),
        "reference_note": ref.get("note"),
        "min": float(margins[0]),
        "max": float(margins[-1]),
    }
