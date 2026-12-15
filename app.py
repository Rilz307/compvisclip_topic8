"""Aplikasi Streamlit: klasifikasi zero-shot perahu tradisional Sulawesi Tenggara dengan CLIP."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.perahu_clip.config import (  # noqa: E402
    CLASSES,
    DATA_RESULTS_DIR,
    MAX_UPLOAD_MB,
    PROFILES,
    PROMPTS,
    STAGE_DESCRIPTIONS,
    get_profile,
)
from src.perahu_clip.imaging import load_image, make_thumbnail, make_tta_views  # noqa: E402
from src.perahu_clip.inference import artifact_status, classify_image  # noqa: E402
from src.perahu_clip.model import load_vision_model  # noqa: E402
from src.perahu_clip.reference import load_margin_reference, margin_percentile  # noqa: E402

APP_TITLE = "Klasifikasi Perahu Tradisional Sultra (CLIP Zero-Shot)"
DEFAULT_PROFILE = "research"
DISCLAIMER_SHORT = (
    "Model closed-set (3 kelas). Gambar non-perahu atau jenis perahu lain tetap "
    "dipaksa masuk salah satu dari tiga kelas."
)
STAGE_LABELS = {
    3: "Tahap 3 · ensemble prompt + TTA 4 view (default penelitian)",
    2: "Tahap 2 · template prompt dasar",
    1: "Tahap 1 · raw local labels",
}
VIEW_NAMES = ["original", "hflip", "crop 75%", "crop 55%"]
RESULT_FILES = (
    "1_ringkasan_metrik_inkremental.csv",
    "6_classification_report.csv",
    "10_bootstrap_ci_dan_delta.csv",
    "13_grid_konfigurasi_metrik.csv",
)


# ---------------------------------------------------------------------------
# Util
# ---------------------------------------------------------------------------


def _safe_read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _git_commit() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=REPO_ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            or "(tidak tersedia)"
        )
    except Exception:
        return "(bukan repo git / tidak tersedia)"


def _library_versions() -> pd.DataFrame:
    rows = []
    for name, module_name in [
        ("streamlit", "streamlit"),
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("Pillow", "PIL"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
    ]:
        try:
            module = __import__(module_name)
            version = getattr(module, "__version__", None)
            if version is None and name == "Pillow":
                from PIL import Image

                version = getattr(Image, "__version__", "unknown")
            rows.append({"Library": name, "Versi": str(version)})
        except Exception as exc:  # noqa: BLE001
            rows.append({"Library": name, "Versi": f"tidak tersedia ({exc.__class__.__name__})"})
    return pd.DataFrame(rows)


def _show_table(
    df: pd.DataFrame,
    rename: dict[str, str] | None = None,
    formats: dict[str, str] | None = None,
) -> None:
    """Tampilkan dataframe rapi; angka diformat 2 desimal secara default."""
    display = df.rename(columns=rename) if rename else df.copy()
    config: dict[str, Any] = {}
    for col in display.columns:
        if pd.api.types.is_numeric_dtype(display[col]) and not pd.api.types.is_bool_dtype(display[col]):
            config[col] = st.column_config.NumberColumn(format=(formats or {}).get(col, "%.2f"))
    st.dataframe(display, hide_index=True, width="stretch", column_config=config)


def _select_existing(df: pd.DataFrame, columns: list[str]) -> list[str]:
    return [c for c in columns if c in df.columns]


# ---------------------------------------------------------------------------
# Model cache + sidebar
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def cached_model(profile_key: str):
    return load_vision_model(get_profile(profile_key))


def _profile_selector() -> str:
    env_default = os.getenv("MODEL_PROFILE", DEFAULT_PROFILE).strip().lower()
    if env_default not in PROFILES:
        env_default = DEFAULT_PROFILE
    keys = list(PROFILES)
    selected = st.sidebar.selectbox(
        "Profil model",
        options=keys,
        index=keys.index(env_default),
        format_func=lambda key: PROFILES[key].label,
        help="Default mengikuti environment variable MODEL_PROFILE (atau research).",
    )
    with st.sidebar.expander("Tentang profil"):
        st.write(PROFILES[selected].note)
    return selected


def _render_artifact_status(profile_key: str) -> dict[str, Any]:
    art = artifact_status(profile_key)
    st.sidebar.subheader("Status artefak")
    if art.get("exists"):
        st.sidebar.success("Embedding teks siap")
        detail = [f"model `{art.get('model', '-')}`", f"dim {art.get('dim', '-')}"]
        if art.get("logit_scale") is not None:
            detail.append(f"logit_scale {art['logit_scale']:.4f}")
        st.sidebar.caption(" · ".join(detail))
        if art.get("error"):
            st.sidebar.error(art["error"])
    else:
        st.sidebar.error("Embedding teks belum dibangun")
        st.sidebar.code(
            f"python scripts/build_class_embeddings.py --profile {profile_key}",
            language="bash",
        )
    return art


def _render_sidebar() -> str:
    st.sidebar.markdown("## 🛶 Perahu Sultra CLIP")
    st.sidebar.caption("Klasifikasi zero-shot · 3 kelas")
    profile_key = _profile_selector()
    st.sidebar.divider()
    _render_artifact_status(profile_key)
    st.sidebar.divider()
    st.sidebar.caption("Gambar diproses di memori; tidak disimpan dan tidak dicatat.")
    return profile_key


def _inference_controls() -> tuple[int, bool]:
    st.sidebar.divider()
    st.sidebar.subheader("Inferensi")
    stage = st.sidebar.radio(
        "Tahap",
        options=[3, 2, 1],
        index=0,
        format_func=STAGE_LABELS.__getitem__,
    )
    st.sidebar.caption(STAGE_DESCRIPTIONS[stage])
    fast_mode = False
    if stage == 3:
        fast_mode = st.sidebar.checkbox(
            "Mode cepat (1 view)",
            value=False,
            help=(
                "Menyimpang dari protokol penelitian Tahap 3. Hanya memakai 1 view "
                "(gambar asli), tanpa TTA 4 view. Hasil dapat berbeda."
            ),
        )
        if fast_mode:
            st.sidebar.warning("Mode cepat menyimpang dari protokol penelitian.")
    else:
        st.sidebar.caption("Mode cepat hanya tersedia untuk Tahap 3.")
    return stage, fast_mode


# ---------------------------------------------------------------------------
# Halaman: Klasifikasi
# ---------------------------------------------------------------------------


def _render_reasoning(result) -> None:
    """Tampilkan secara konkret teks apa yang dibandingkan dengan gambar."""
    ranked = sorted(CLASSES, key=lambda c: result.similarities[c], reverse=True)
    top1, top2 = ranked[0], ranked[1]
    sim1, sim2 = result.similarities[top1], result.similarities[top2]
    gap = sim1 - sim2
    top_sim = sim1

    st.markdown("### Apa yang dibandingkan?")
    st.info(
        "Sisi teks CLIP di sini **tidak membuat caption** dan tidak menghasilkan kalimat bebas. "
        "Yang di-encode adalah daftar kalimat tetap di bawah ini. Cosine similarity adalah "
        "kemiripan antara vektor gambar dengan rata-rata embedding kalimat tiap kelas."
    )
    st.write(
        f"Cosine similarity gambar terhadap tiga wakil teks kelas: "
        f"**{ranked[0]}** {result.similarities[ranked[0]]:.4f}, "
        f"**{ranked[1]}** {result.similarities[ranked[1]]:.4f}, "
        f"**{ranked[2]}** {result.similarities[ranked[2]]:.4f}. "
        f"Tertinggi adalah **{top1}**, dengan selisih **{gap:.4f}** dari peringkat kedua **{top2}**."
    )

    if result.stage == 3 and result.per_view:
        votes: dict[str, int] = {}
        for item in result.per_view:
            votes[item["predicted_class"]] = votes.get(item["predicted_class"], 0) + 1
        vote_text = ", ".join(f"{c}: {votes[c]}/{len(result.per_view)}" for c in CLASSES if votes.get(c))
        st.caption(
            f"Prediksi per view (transparansi): {vote_text}. Keputusan akhir diambil dari "
            "embedding rata-rata view, **bukan** suara terbanyak per view."
        )

    n_prompts = len(PROMPTS[result.stage]["katinting"])
    st.caption(
        f"Tahap {result.stage}: {n_prompts} kalimat tetap per kelas. "
        "Pilih tab kelas untuk melihat kalimat yang di-encode sisi teks."
    )

    tabs = st.tabs(
        [f"{cls} · {result.similarities[cls]:.4f}" for cls in ranked]
    )
    for tab, cls in zip(tabs, ranked):
        with tab:
            rank = ranked.index(cls) + 1
            prompts = PROMPTS[result.stage][cls]
            st.markdown(
                f"**Cosine similarity: {result.similarities[cls]:.4f}** · "
                f"peringkat {rank} dari 3 · selisih ke peringkat 1: "
                f"{result.similarities[cls] - top_sim:.4f}"
            )
            st.write(
                f"Kelas ini diwakili oleh rata-rata embedding dari {len(prompts)} kalimat berikut:"
            )
            for i, prompt in enumerate(prompts, start=1):
                st.markdown(f"{i}. {prompt}")
            st.caption(
                "Kalimat di atas adalah konfigurasi tetap penelitian, bukan teks yang dihasilkan CLIP."
            )


def _render_prediction(result, image) -> None:
    st.divider()
    st.subheader("Hasil prediksi")
    st.caption(
        f"Profil `{result.profile}` · checkpoint `{result.checkpoint}` · "
        f"device `{result.device}` · dtype `{result.dtype}` · "
        f"logit_scale `{result.logit_scale:.4f}`"
    )
    if result.fast_mode:
        st.warning(
            "Mode cepat aktif (1 view). Ini menyimpang dari protokol penelitian Tahap 3; hasil dapat berbeda."
        )
    if result.predicted_class == "koli-koli":
        st.info(
            "Keterbatasan yang diketahui: pada evaluasi penelitian, 15 dari 31 gambar "
            "katinting diprediksi sebagai koli-koli (recall katinting Tahap 3 = 51,61%)."
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Kelas prediksi", result.predicted_class)
    m2.metric("Margin top-1 − top-2", f"{result.margin:.4f}")
    m3.metric("Similarity tertinggi", f"{max(result.similarities.values()):.4f}")
    m4.metric("Jumlah view", str(result.views_used))

    _render_reasoning(result)

    sim_df = pd.DataFrame(
        {"Kelas": CLASSES, "Cosine similarity": [result.similarities[c] for c in CLASSES]}
    ).sort_values("Cosine similarity", ascending=False, ignore_index=True)
    sim_df.insert(0, "Peringkat", range(1, len(sim_df) + 1))
    top_sim = float(sim_df["Cosine similarity"].iloc[0])
    sim_df["Selisih vs top-1"] = sim_df["Cosine similarity"] - top_sim
    prob_df = pd.DataFrame(
        {"Kelas": CLASSES, "Skor softmax": [result.probabilities[c] for c in CLASSES]}
    ).sort_values("Skor softmax", ascending=False, ignore_index=True)

    col_sim, col_prob = st.columns(2, gap="large")
    with col_sim:
        st.markdown("**Cosine similarity**")
        _show_table(
            sim_df,
            formats={"Peringkat": "%d", "Cosine similarity": "%.4f", "Selisih vs top-1": "%.4f"},
        )
        st.caption("Dasar keputusan: argmax cosine similarity. Selisih vs top-1 adalah jarak tiap kelas ke peringkat teratas.")
    with col_prob:
        st.markdown("**Skor softmax**")
        _show_table(prob_df, formats={"Skor softmax": "%.4f"})
        st.caption("Softmax(logit_scale × similarity) — **bukan** probabilitas terkalibrasi.")

    st.markdown("**Bar chart skor softmax**")
    chart_df = pd.DataFrame(
        {"Skor softmax": [result.probabilities[c] for c in CLASSES]}, index=CLASSES
    )
    st.bar_chart(chart_df)

    # Konteks persentil margin (hanya research + Tahap 3, bukan mode cepat)
    if result.profile == "research" and result.stage == 3:
        if result.fast_mode:
            st.caption(
                "Konteks persentil margin tidak ditampilkan pada mode cepat karena protokolnya "
                "berbeda dari penelitian."
            )
        else:
            pct = margin_percentile(result.margin, load_margin_reference())
            if pct:
                with st.container(border=True):
                    st.markdown("**Konteks margin (deskriptif)**")
                    st.write(
                        f"Margin ini berada pada persentil **{pct['percentile']:.1f}** dari "
                        f"{pct['n_reference']} gambar penelitian (Tahap 3, profil research; "
                        f"rentang {pct['min']:.4f}–{pct['max']:.4f})."
                    )
                    st.caption(
                        "Persentil margin adalah konteks deskriptif terhadap distribusi penelitian, "
                        "bukan kalibrasi dan bukan tingkat keyakinan."
                    )
            else:
                st.caption(
                    "Referensi margin penelitian belum tersedia (opsional). Bangun dengan "
                    "`scripts/build_margin_reference.py` dari data privat."
                )
    elif result.profile == "light":
        st.caption("Konteks persentil margin penelitian hanya berlaku untuk profil `research`.")

    # Transparansi per view (Tahap 3)
    if result.stage == 3 and result.per_view:
        st.markdown("**Prediksi per view (Tahap 3)**")
        rows = []
        for item in result.per_view:
            row: dict[str, Any] = {
                "View": item["view"],
                "Prediksi": item["predicted_class"],
                "Margin": item["margin"],
            }
            row.update({f"sim {c}": item["similarities"][c] for c in CLASSES})
            rows.append(row)
        formats = {"Margin": "%.4f", **{f"sim {c}": "%.4f" for c in CLASSES}}
        _show_table(pd.DataFrame(rows), formats=formats)
        st.caption(
            "Tiap baris adalah prediksi bila view tersebut berdiri sendiri. "
            "Prediksi akhir memakai embedding rata-rata view, bukan suara terbanyak."
        )

        if result.fast_mode:
            preview_views, preview_names = [image], ["original (fast mode)"]
            expander_title = "Pratinjau 1 view (mode cepat)"
        else:
            preview_views, preview_names = make_tta_views(image), VIEW_NAMES
            expander_title = "Pratinjau 4 view TTA (crop & mirror yang dipakai model)"
        with st.expander(expander_title):
            cols = st.columns(len(preview_views))
            for col, name, view_img in zip(cols, preview_names, preview_views):
                col.image(
                    make_thumbnail(view_img, 320),
                    caption=name,
                    width="stretch",
                )
            st.caption(
                "Pratinjau hanya untuk transparansi; inferensi memakai view resolusi asli sesuai pipeline."
            )


def page_klasifikasi(profile_key: str) -> None:
    st.title("Klasifikasi")
    st.caption(
        "Unggah foto perahu untuk klasifikasi zero-shot ke kelas katinting, bagan, atau koli-koli. "
        "Default: protokol penelitian Tahap 3."
    )
    st.warning(DISCLAIMER_SHORT, icon="⚠️")

    stage, fast_mode = _inference_controls()

    uploaded = st.file_uploader(
        "Unggah gambar perahu",
        type=["jpg", "jpeg", "png", "heic"],
        accept_multiple_files=False,
        help=(
            f"Maks {MAX_UPLOAD_MB} MB. Format: jpg, jpeg, png, heic. "
            "Gambar tidak disimpan dan tidak dicatat."
        ),
    )
    if uploaded is None:
        st.info("Belum ada gambar. Unggah file untuk memulai.")
        return

    size = getattr(uploaded, "size", None)
    if size is not None and size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"Ukuran file melebihi batas {MAX_UPLOAD_MB} MB.")
        return

    try:
        image = load_image(uploaded)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Gagal membaca gambar: {exc}")
        return

    art = artifact_status(profile_key)
    if not art.get("exists"):
        st.error(
            "Artefak embedding teks belum tersedia untuk profil ini. "
            "Lihat sidebar untuk perintah build."
        )
        return

    left, right = st.columns([1, 1.2], gap="large")
    with left:
        st.markdown("**Gambar input**")
        st.image(make_thumbnail(image, 720), width="stretch")
        st.caption("Thumbnail hanya untuk tampilan; inferensi memakai gambar asli.")
    with right:
        st.markdown("**Konfigurasi inferensi**")
        if stage == 3:
            views_desc = "1 view (mode cepat)" if fast_mode else "4 view TTA"
        else:
            views_desc = "1 view"
        config_df = pd.DataFrame(
            {
                "Pengaturan": ["Profil", "Tahap", "View", "Artefak"],
                "Nilai": [
                    profile_key,
                    f"Tahap {stage}",
                    views_desc,
                    f"{art.get('model', '-')} (dim {art.get('dim', '-')})",
                ],
            }
        )
        st.dataframe(config_df, hide_index=True, width="stretch")
        if fast_mode:
            st.warning(
                "Mode cepat aktif — menyimpang dari protokol penelitian Tahap 3; hasil dapat berbeda."
            )
        run = st.button("Jalankan klasifikasi", type="primary")

    if not run:
        return

    try:
        with st.spinner("Memuat model CLIP (sekali per profil)..."):
            loaded = cached_model(profile_key)
        with st.spinner("Menjalankan inferensi..."):
            result = classify_image(
                image=image,
                stage=stage,
                profile_key=profile_key,
                fast_mode=fast_mode,
                loaded_model=loaded,
            )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Inferensi gagal: {exc}")
        st.exception(exc)
        return

    _render_prediction(result, image)


# ---------------------------------------------------------------------------
# Halaman: Hasil Penelitian
# ---------------------------------------------------------------------------


def page_hasil_penelitian() -> None:
    st.title("Hasil Penelitian")
    st.caption(
        "Ringkasan evaluasi Tahap 1–3 dari `data/results/`. "
        "Tidak menampilkan gambar dataset atau log privat."
    )

    summary = _safe_read_csv(DATA_RESULTS_DIR / "1_ringkasan_metrik_inkremental.csv")
    report = _safe_read_csv(DATA_RESULTS_DIR / "6_classification_report.csv")
    bootstrap = _safe_read_csv(DATA_RESULTS_DIR / "10_bootstrap_ci_dan_delta.csv")
    grid = _safe_read_csv(DATA_RESULTS_DIR / "13_grid_konfigurasi_metrik.csv")

    if all(d is None for d in (summary, report, bootstrap, grid)):
        st.info("File hasil penelitian tidak ditemukan di `data/results/`. Halaman ini opsional.")
        return

    tab_summary, tab_report, tab_ci, tab_grid, tab_fig = st.tabs(
        ["Ringkasan", "Classification report", "CI95 & delta", "Grid eksploratif", "Visualisasi"]
    )

    with tab_summary:
        if summary is None:
            st.info("File ringkasan tidak tersedia.")
        else:
            cols = _select_existing(
                summary,
                [
                    "stage",
                    "accuracy",
                    "macro_precision",
                    "macro_recall",
                    "macro_f1",
                    "weighted_f1",
                    "delta_accuracy_pp_vs_tahap1",
                    "delta_macro_f1_pp_vs_tahap1",
                ],
            )
            rename = {
                "stage": "Tahap",
                "accuracy": "Accuracy (%)",
                "macro_precision": "Macro precision (%)",
                "macro_recall": "Macro recall (%)",
                "macro_f1": "Macro F1 (%)",
                "weighted_f1": "Weighted F1 (%)",
                "delta_accuracy_pp_vs_tahap1": "Δ accuracy vs T1 (pp)",
                "delta_macro_f1_pp_vs_tahap1": "Δ macro F1 vs T1 (pp)",
            }
            _show_table(summary[cols], rename=rename)
            st.caption("Sumber: `1_ringkasan_metrik_inkremental.csv`.")

    with tab_report:
        if report is None:
            st.info("File classification report tidak tersedia.")
        else:
            cols = _select_existing(
                report, ["stage", "class", "precision", "recall", "f1_score", "support"]
            )
            rename = {
                "stage": "Tahap",
                "class": "Kelas",
                "precision": "Precision (%)",
                "recall": "Recall (%)",
                "f1_score": "F1 (%)",
                "support": "Support",
            }
            _show_table(report[cols], rename=rename, formats={"Support": "%d"})
            st.caption(
                "Sumber: `6_classification_report.csv`. Tahap 3: 15/31 katinting diprediksi koli-koli."
            )

    with tab_ci:
        if bootstrap is None:
            st.info("File CI95 & delta tidak tersedia.")
        else:
            cols = _select_existing(
                bootstrap,
                [
                    "stage",
                    "metric",
                    "value_pct",
                    "ci95_low",
                    "ci95_high",
                    "jenis",
                    "comparison",
                    "delta_pp",
                    "ci_includes_zero",
                ],
            )
            rename = {
                "stage": "Tahap",
                "metric": "Metrik",
                "value_pct": "Nilai (%)",
                "ci95_low": "CI95 bawah (%)",
                "ci95_high": "CI95 atas (%)",
                "jenis": "Jenis",
                "comparison": "Perbandingan",
                "delta_pp": "Delta (pp)",
                "ci_includes_zero": "CI mencakup 0",
            }
            _show_table(bootstrap[cols], rename=rename)
            st.caption(
                "Sumber: `10_bootstrap_ci_dan_delta.csv`. CI95 adalah bootstrap pada 93 gambar penelitian."
            )

    with tab_grid:
        if grid is None:
            st.info("File grid eksploratif tidak tersedia.")
        else:
            st.warning(
                "Grid bersifat EKSPLORATIF: tanpa seleksi model/tuning, perbandingan ganda "
                "tidak dikoreksi. Jangan dipakai untuk mengklaim model mana yang lebih baik."
            )
            cols = _select_existing(
                grid,
                [
                    "model",
                    "view",
                    "prompt_stage",
                    "accuracy_pct",
                    "accuracy_ci_low",
                    "accuracy_ci_high",
                    "macro_f1_pct",
                    "macro_f1_ci_low",
                    "macro_f1_ci_high",
                ],
            )
            rename = {
                "model": "Model",
                "view": "Pra-pemrosesan",
                "prompt_stage": "Tahap prompt",
                "accuracy_pct": "Accuracy (%)",
                "accuracy_ci_low": "CI95 bawah (%)",
                "accuracy_ci_high": "CI95 atas (%)",
                "macro_f1_pct": "Macro F1 (%)",
                "macro_f1_ci_low": "CI95 F1 bawah (%)",
                "macro_f1_ci_high": "CI95 F1 atas (%)",
            }
            _show_table(grid[cols], rename=rename)
            st.caption(
                f"Sumber: `13_grid_konfigurasi_metrik.csv` ({len(grid)} baris konfigurasi eksploratif)."
            )

    with tab_fig:
        c1, c2 = st.columns(2, gap="large")
        fig1 = DATA_RESULTS_DIR / "fig_01_perbandingan_metrik_tahap.png"
        fig2 = DATA_RESULTS_DIR / "fig_02_confusion_matrix_tahap1_2_3.png"
        with c1:
            if fig1.exists():
                st.image(
                    str(fig1),
                    caption="Perbandingan metrik per tahap (fig_01)",
                    width="stretch",
                )
            else:
                st.caption("fig_01 tidak tersedia.")
        with c2:
            if fig2.exists():
                st.image(
                    str(fig2),
                    caption="Confusion matrix Tahap 1–3 (fig_02)",
                    width="stretch",
                )
            else:
                st.caption("fig_02 tidak tersedia.")


# ---------------------------------------------------------------------------
# Halaman: Tentang & Keterbatasan
# ---------------------------------------------------------------------------


def page_tentang(profile_key: str) -> None:
    st.title("Tentang & Keterbatasan")

    col_method, col_result = st.columns([1.15, 1], gap="large")
    with col_method:
        st.subheader("Ringkasan metode")
        st.markdown(
            """
Inferensi **zero-shot** CLIP untuk mengklasifikasikan foto perahu tradisional Sulawesi Tenggara
ke 3 kelas: **katinting**, **bagan**, **koli-koli**. Tidak ada training atau fine-tuning.

**Protokol Tahap 3 (default, direplikasi):**
- Checkpoint: `openai/clip-vit-large-patch14-336` (profil `research`)
- 6 prompt morfologi per kelas (prompt ensembling)
- Multi-Crop TTA 4 view: original, horizontal flip, center-crop 75%, center-crop 55%
- Embedding gambar: `CLIPVisionModelWithProjection` → L2-normalize → mean over views → L2-normalize
- Skor: cosine similarity; softmax(`logit_scale × similarity`) hanya untuk tampilan
            """
        )
    with col_result:
        st.subheader("Hasil penelitian (konteks)")
        st.markdown(
            """
| Tahap | Deskripsi | Accuracy | Macro F1 |
|---|---|---:|---:|
| 1 | Raw local labels | 47,31% | 47,39% |
| 2 | Template prompt dasar | 54,84% | 52,79% |
| 3 | Ensemble 6 prompt morfologi + Multi-Crop TTA (4 view) | 83,87% (CI95 76,34–91,40) | 82,87% (CI95 75,23–89,98) |

Tahap 3 mengubah prompt dan TTA sekaligus, sehingga kenaikan adalah efek kombinasi.
            """
        )

    st.subheader("Keterbatasan (wajib dibaca)")
    st.markdown(
        """
- **Zero-shot, 3 kelas tertutup**: tidak ada deteksi non-perahu atau kelas perahu tak dikenal. Gambar di luar domain tetap dipaksa ke salah satu dari 3 kelas.
- **Generalisasi terbatas**: akurasi 83,87% berasal dari 93 gambar milik peneliti; dataset kecil dan foto berpotensi berkorelasi. Hasil tidak dapat digeneralisasi.
- **Softmax bukan probabilitas terkalibrasi**. Persentil margin hanya konteks deskriptif terhadap distribusi penelitian.
- **Kesalahan yang diketahui**: pada evaluasi penelitian, 15 dari 31 katinting diprediksi sebagai koli-koli (recall katinting 51,61%).
- **Efek gabungan**: Tahap 3 menggabungkan prompt ensembling dan TTA; bukan bukti efek prompt saja.
- **Profil `light` dan grid eksploratif**: profil light ada untuk pertimbangan sumber daya; grid tanpa seleksi/perbandingan ganda tidak dikoreksi dan tidak boleh diklaim lebih baik dari model utama.
        """
    )

    st.subheader("Informasi runtime")
    col_runtime, col_versions = st.columns([1.2, 1], gap="large")
    with col_runtime:
        runtime_df = pd.DataFrame(
            {
                "Item": ["Profil aktif", "Checkpoint aktif", "Python", "Platform", "Commit repo"],
                "Nilai": [
                    profile_key,
                    PROFILES[profile_key].checkpoint,
                    platform.python_version(),
                    platform.platform(),
                    _git_commit(),
                ],
            }
        )
        st.dataframe(runtime_df, hide_index=True, width="stretch")
    with col_versions:
        st.dataframe(_library_versions(), hide_index=True, width="stretch")

    cfg_path = REPO_ROOT / "artifacts" / "7_experiment_configuration.json"
    with st.expander("Konfigurasi eksperimen (provenance, file 7)"):
        if cfg_path.exists():
            try:
                st.json(json.loads(cfg_path.read_text(encoding="utf-8")))
            except Exception:
                st.caption("Gagal membaca `7_experiment_configuration.json`.")
        else:
            st.caption("`7_experiment_configuration.json` tidak ditemukan di `artifacts/`.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🛶", layout="wide")
    profile_key = _render_sidebar()

    has_results = any((DATA_RESULTS_DIR / name).exists() for name in RESULT_FILES)
    pages = [
        st.Page(
            lambda: page_klasifikasi(profile_key),
            title="Klasifikasi",
            icon="🛶",
            url_path="klasifikasi",
            default=True,
        )
    ]
    if has_results:
        pages.append(
            st.Page(
                page_hasil_penelitian,
                title="Hasil Penelitian",
                icon="📊",
                url_path="hasil-penelitian",
            )
        )
    pages.append(
        st.Page(
            lambda: page_tentang(profile_key),
            title="Tentang & Keterbatasan",
            icon="ℹ️",
            url_path="tentang",
        )
    )

    st.navigation(pages).run()


if __name__ == "__main__":
    main()
