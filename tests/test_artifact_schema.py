import numpy as np

from src.perahu_clip.config import CLASSES


def test_npz_schema_if_present():
    """Validate real artifact schema when present (no model needed)."""
    from pathlib import Path

    for profile in ("research", "light"):
        p = Path(f"artifacts/class_text_embeddings_{profile}.npz")
        if not p.exists():
            continue
        data = np.load(p, allow_pickle=False)
        for key in ("stage1", "stage2", "stage3", "classes", "model", "logit_scale"):
            assert key in data, f"missing {key} in {p}"
        classes = [str(x) for x in data["classes"].tolist()]
        assert classes == CLASSES
        for stage in ("stage1", "stage2", "stage3"):
            mat = data[stage]
            assert mat.shape[0] == 3
            assert mat.ndim == 2
            norms = np.linalg.norm(mat, axis=1)
            assert np.allclose(norms, 1.0, atol=1e-3), (stage, norms)
        assert float(data["logit_scale"]) > 0


def test_synthetic_npz_roundtrip(tmp_path):
    # Ensures our expected schema is coherent.
    classes = np.array(CLASSES)
    for d in (4, 8):
        mat = np.eye(3, d, dtype=np.float32)
        out = tmp_path / f"emb_{d}.npz"
        np.savez(out, stage1=mat, stage2=mat, stage3=mat, classes=classes, model="x", logit_scale=np.array(100.0, dtype=np.float32))
        data = np.load(out, allow_pickle=False)
        assert [str(x) for x in data["classes"].tolist()] == CLASSES
        assert data["stage3"].shape == (3, d)
