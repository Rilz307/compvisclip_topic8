from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Urutan kelas tetap (harus identik dengan notebook)
CLASSES: list[str] = ["katinting", "bagan", "koli-koli"]

# Prompt (salin persis dari notebook penelitian)
PROMPTS: dict[int, dict[str, list[str]]] = {
    1: {  # Tahap 1: raw local labels
        "katinting": ["katinting"],
        "bagan": ["bagan"],
        "koli-koli": ["koli-koli"],
    },
    2: {  # Tahap 2: template dasar
        "katinting": ["a photo of a katinting traditional wooden boat"],
        "bagan": ["a photo of a bagan traditional fishing boat"],
        "koli-koli": ["a photo of a koli-koli traditional wooden canoe"],
    },
    3: {  # Tahap 3: 6 prompt morfologi per kelas
        "koli-koli": [
            "a very small narrow traditional wooden canoe with both ends pointed (double-ended) and no flat stern",
            "a tiny wooden outrigger canoe with bamboo balance poles moored on a stone embankment",
            "a small narrow wooden rowboat with wooden paddles and no engine mount",
            "fishermen sitting inside a very small narrow wooden paddle canoe on open sea water",
            "a compact traditional coastal canoe with slim pointed bow and pointed stern",
            "a small hand-paddled wooden fishing skiff near the shore without a transom",
        ],
        "katinting": [
            "a long slender traditional Indonesian painted wooden boat with a flat square transom stern for mounting an engine",
            "an elongated narrow open-hull wooden plank boat with a flat rear engine mount and no outriggers",
            "a long skinny colorful wooden motorized fishing boat without a roof or cabin",
            "a very long narrow wooden fishing boat resting on a muddy shore at low tide, featuring a flat rear seat and motor bracket",
            "an open long narrow wooden boat with fishing nets inside floating on calm harbor water",
            "a slender Indonesian coastal wooden boat equipped with a small rear outboard motor on a flat stern",
        ],
        "bagan": [
            "a traditional Indonesian lift-net fishing boat with two tall masts and wide bamboo outrigger frames",
            "a fishing vessel with extensive horizontal bamboo lattice wings extending wide over the water",
            "a wooden boat with twin tall poles, dense rigging cables, and wide bamboo net frames on the sea",
            "an Indonesian bagan rambo fishing boat with wide bamboo scaffolding for hanging fishing nets",
            "a large winged bamboo frame structure mounted on a boat hull for night lift-net fishing",
            "a coastal fishing boat surrounded by wide horizontal bamboo poles and suspended nets",
        ],
    },
}

STAGE_DESCRIPTIONS: dict[int, str] = {
    1: "Tahap 1: raw local labels (1 prompt/kelas, 1 view)",
    2: "Tahap 2: template prompt dasar (1 prompt/kelas, 1 view)",
    3: "Tahap 3: ensemble 6 prompt morfologi + TTA 4 view (protokol penelitian)",
}

TTA_CROP_FRACTIONS: tuple[float, ...] = (0.75, 0.55)
# Default logit_scale CLIP (dipakai hanya jika artefak tidak menyediakan).
# Sumber kebenaran: nilai dari model/artefak (logit_scale.exp()).
DEFAULT_LOGIT_SCALE: float = 100.0

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
DATA_RESULTS_DIR = REPO_ROOT / "data" / "results"

# PRIVATE_DATA_DIR boleh menunjuk ke folder Drive asli atau symlink data/private.
# Default: data/private di dalam repo (biasanya symlink, di-gitignore).
PRIVATE_DATA_DIR = Path(os.getenv("PRIVATE_DATA_DIR", str(REPO_ROOT / "data" / "private"))).expanduser()
# Resolve for comparisons, but keep original for display.
try:
    PRIVATE_DATA_DIR_RESOLVED = PRIVATE_DATA_DIR.resolve()
except Exception:
    PRIVATE_DATA_DIR_RESOLVED = PRIVATE_DATA_DIR

MAX_UPLOAD_MB = 25
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic"}


@dataclass(frozen=True)
class ModelProfile:
    key: str
    checkpoint: str
    label: str
    note: str


PROFILES: dict[str, ModelProfile] = {
    "research": ModelProfile(
        key="research",
        checkpoint="openai/clip-vit-large-patch14-336",
        label="research (default) - openai/clip-vit-large-patch14-336",
        note=(
            "Checkpoint utama penelitian. Identik dengan konfigurasi yang dilaporkan "
            "(Tahap 3: 83,87% accuracy, 82,87% macro F1 pada 93 gambar)."
        ),
    ),
    "light": ModelProfile(
        key="light",
        checkpoint="openai/clip-vit-base-patch16",
        label="light - openai/clip-vit-base-patch16 (eksploratif)",
        note=(
            "Opsi praktis untuk hosting terbatas. Eksploratif, bukan hasil yang divalidasi. "
            "Pada grid eksploratif (tanpa seleksi, perbandingan ganda tidak dikoreksi) "
            "konfigurasi base-patch16 + TTA 4 view + Tahap 3 menghasilkan 88,17% accuracy "
            "(CI95 80,65-94,62) dan 88,13% macro F1, tetapi CI-nya tumpang tindih dengan "
            "model utama sehingga tidak boleh diklaim lebih baik. Embedding teks harus "
            "dihitung ulang untuk profil ini."
        ),
    ),
}


def get_profile(key: str | None = None) -> ModelProfile:
    selected = (key or os.getenv("MODEL_PROFILE") or "research").strip().lower()
    if selected not in PROFILES:
        valid = ", ".join(PROFILES)
        raise ValueError(f"MODEL_PROFILE tidak dikenal: {selected!r}. Pilihan: {valid}")
    return PROFILES[selected]


def artifact_path_for_profile(profile: str) -> Path:
    return ARTIFACTS_DIR / f"class_text_embeddings_{profile}.npz"


def margin_reference_path() -> Path:
    return ARTIFACTS_DIR / "margin_reference_research.json"


def resolve_private_data_dir() -> Path:
    """Lokasi data privat (read-only). Bisa folder asli atau symlink."""
    return Path(os.getenv("PRIVATE_DATA_DIR", str(REPO_ROOT / "data" / "private"))).expanduser()


def find_log_csv(private_dir: Path | None = None) -> Path | None:
    """Cari 2_log_prediksi_lengkap.csv di PRIVATE_DATA_DIR (rekursif ringan)."""
    base = private_dir or resolve_private_data_dir()
    candidates = [
        base / "2_log_prediksi_lengkap.csv",
        base / "hasil_eksperimen" / "2_log_prediksi_lengkap.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    # fallback: cari terbatas
    try:
        for p in base.rglob("2_log_prediksi_lengkap.csv"):
            return p
    except Exception:
        return None
    return None


def find_dataset_dir(private_dir: Path | None = None) -> Path | None:
    """Cari folder dataset_perahu yang berisi subfolder kelas."""
    base = private_dir or resolve_private_data_dir()
    candidates = [base, base / "dataset_perahu", base.parent / "dataset_perahu"]
    for c in candidates:
        if c.is_dir() and all((c / cls).is_dir() for cls in CLASSES):
            return c
    # fallback: cari direktori yang punya ketiga subfolder kelas
    try:
        for p in base.rglob("*"):
            if p.is_dir() and p.name == "dataset_perahu" and all((p / cls).is_dir() for cls in CLASSES):
                return p
    except Exception:
        return None
    return None
