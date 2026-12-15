import json

from src.perahu_clip.reference import margin_percentile


def test_margin_percentile_basic():
    ref = {"profile": "research", "stage": 3, "margins_sorted": [0.0, 0.1, 0.2, 0.3], "note": "x"}
    # <= 0.0 -> 1/4
    r = margin_percentile(0.0, ref)
    assert r["percentile"] == 25.0
    assert r["n_reference"] == 4
    # middle
    r = margin_percentile(0.15, ref)
    assert r["percentile"] == 50.0
    # above max
    r = margin_percentile(1.0, ref)
    assert r["percentile"] == 100.0
    # below min
    r = margin_percentile(-1.0, ref)
    assert r["percentile"] == 0.0


def test_margin_reference_artifact_if_present():
    # If the derived artifact exists, it must have safe structure (no filenames).
    from pathlib import Path

    p = Path("artifacts/margin_reference_research.json")
    if not p.exists():
        # optional artifact; absence is allowed
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["profile"] == "research"
    assert d["stage"] == 3
    assert isinstance(d["margins_sorted"], list)
    assert d["n"] == len(d["margins_sorted"])
    assert all(isinstance(x, (int, float)) for x in d["margins_sorted"])
    # sorted
    assert d["margins_sorted"] == sorted(d["margins_sorted"])
    # no obvious private markers
    s = json.dumps(d).lower()
    for bad in ["dataset_perahu", "whatsapp", "img-", "dcim", "/home/", "\\users\\"]:
        assert bad.lower() not in s
