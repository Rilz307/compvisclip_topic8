#!/usr/bin/env python3
"""Verifikasi paritas inferensi dengan log notebook (file 2).

Contoh (sesuai spec):
  python scripts/verify_parity.py --data-dir $PRIVATE_DATA_DIR --profile research

Script ini mencocokkan berdasarkan pasangan (true_label dari folder, nama file),
bukan nama file saja. Jika ada nama ganda antar kelas atau gambar tanpa pasangan,
akan diperingatkan. Laporan yang disimpan (--json-out) tidak menyertakan nama file,
hanya indeks/aggregat.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.perahu_clip.config import (
    CLASSES,
    artifact_path_for_profile,
    find_dataset_dir,
    find_log_csv,
    get_profile,
    resolve_private_data_dir,
)
from src.perahu_clip.inference import classify_image
from src.perahu_clip.model import load_vision_model

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic"}


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    s = str(v).strip()
    return s == "" or s.lower() == "nan"


def _to_float(v: Any) -> float | None:
    if _is_missing(v):
        return None
    try:
        x = float(v)
    except Exception:
        return None
    return x if math.isfinite(x) else None


def _basename(p: str) -> str:
    return Path(str(p).replace("\\", "/")).name


def load_log(log_path: Path) -> list[dict[str, Any]]:
    with log_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index_rows(rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        label = str(row.get("true_label") or "").strip().lower()
        name = _basename(row.get("filename") or row.get("filepath") or "")
        if not label or not name:
            continue
        key = (label, name)
        out.setdefault(key, []).append(row)
    return out


def collect_dataset_images(dataset_dir: Path) -> list[tuple[str, Path]]:
    """Kembalikan list (true_label, path) dari dataset_perahu/<kelas>/."""
    items: list[tuple[str, Path]] = []
    for cls in CLASSES:
        cls_dir = dataset_dir / cls
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                items.append((cls, p))
    # stable sort by (class, filename)
    items.sort(key=lambda x: (CLASSES.index(x[0]), x[1].name.lower()))
    return items


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    classes = list(CLASSES)
    n = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = (correct / n * 100.0) if n else None
    per_class = {}
    f1s = []
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[c] = {
            "precision": prec * 100.0,
            "recall": rec * 100.0,
            "f1": f1 * 100.0,
            "support": sum(1 for t in y_true if t == c),
        }
        f1s.append(f1)
    macro_f1 = (sum(f1s) / len(f1s) * 100.0) if f1s else None
    return {"n": n, "accuracy_pct": accuracy, "macro_f1_pct": macro_f1, "per_class": per_class}


def compare_embeddings(npz_from_notebook: Path | None, profile_key: str) -> dict[str, Any] | None:
    """Bandingkan embedding teks dari notebook (.npz) vs hitung ulang lokal (artefak repo)."""
    if npz_from_notebook is None:
        return None
    if not npz_from_notebook.exists():
        return {"status": "missing_notebook_npz", "path": str(npz_from_notebook)}
    local_path = artifact_path_for_profile(profile_key)
    if not local_path.exists():
        return {"status": "missing_local_npz", "path": str(local_path)}
    nb = np.load(npz_from_notebook, allow_pickle=False)
    local = np.load(local_path, allow_pickle=False)
    report: dict[str, Any] = {"status": "compared", "notebook": str(npz_from_notebook), "local": str(local_path), "stages": {}}
    for stage in ("stage1", "stage2", "stage3"):
        if stage not in nb or stage not in local:
            report["stages"][stage] = {"status": "missing_key"}
            continue
        a = nb[stage].astype(np.float32)
        b = local[stage].astype(np.float32)
        if a.shape != b.shape:
            report["stages"][stage] = {"status": "shape_mismatch", "notebook": list(a.shape), "local": list(b.shape)}
            continue
        diff = np.abs(a - b)
        report["stages"][stage] = {
            "status": "ok",
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
        }
    for key in ("classes", "model", "logit_scale"):
        if key in nb and key in local:
            report[f"{key}_equal"] = bool(np.array_equal(nb[key], local[key]))
    return report


def load_reference_metrics(results_dir: Path) -> dict[str, Any]:
    """Baca metrik referensi dari CSV hasil (jika ada) untuk perbandingan."""
    ref: dict[str, Any] = {}
    p = results_dir / "1_ringkasan_metrik_inkremental.csv"
    if p.exists():
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    tahap = int(float(row.get("tahap") or 0))
                except Exception:
                    continue
                ref[f"tahap_{tahap}"] = {
                    "accuracy_pct": _to_float(row.get("accuracy")),
                    "macro_f1_pct": _to_float(row.get("macro_f1")),
                    "source": str(p),
                }
    return ref


def verify(
    data_dir: Path,
    profile_key: str,
    stages: list[int],
    limit: int | None,
    results_dir: Path,
) -> dict[str, Any]:
    profile = get_profile(profile_key)
    report: dict[str, Any] = {
        "profile": profile.key,
        "checkpoint": profile.checkpoint,
        "data_dir": str(data_dir),
        "stages": {},
        "warnings": [],
        "unmatched_count": 0,
        "ambiguous_count": 0,
        "notes": [],
    }

    dataset_dir = find_dataset_dir(data_dir)
    log_path = find_log_csv(data_dir)
    if dataset_dir is None:
        # fallback: maybe data_dir itself is dataset_perahu
        if all((data_dir / c).is_dir() for c in CLASSES):
            dataset_dir = data_dir
    if dataset_dir is None:
        report["error"] = f"Tidak menemukan dataset_perahu/<kelas>/ di dalam {data_dir}"
        return report
    if log_path is None:
        report["error"] = f"Tidak menemukan 2_log_prediksi_lengkap.csv di dalam {data_dir}"
        return report

    report["dataset_dir"] = str(dataset_dir)
    report["log_path"] = str(log_path)

    rows = load_log(log_path)
    by_key = index_rows(rows)
    items = collect_dataset_images(dataset_dir)
    if limit:
        items = items[:limit]

    report["n_images_found"] = len(items)
    report["n_log_rows"] = len(rows)

    # duplicate name detection across classes in dataset
    name_to_labels: dict[str, set[str]] = {}
    for label, p in items:
        name_to_labels.setdefault(p.name, set()).add(label)
    dup_names = {n: sorted(ls) for n, ls in name_to_labels.items() if len(ls) > 1}
    if dup_names:
        report["warnings"].append(
            f"Ada {len(dup_names)} nama file yang muncul di lebih dari satu kelas dataset; pencocokan pakai (label, nama_file)."
        )
        report["duplicate_filenames_across_classes_count"] = len(dup_names)

    # ambiguous log keys
    ambiguous_keys = [k for k, v in by_key.items() if len(v) > 1]
    if ambiguous_keys:
        report["warnings"].append(f"Ada {len(ambiguous_keys)} kunci (label,nama_file) ganda di log.")
        report["ambiguous_count"] = len(ambiguous_keys)

    # load model
    try:
        loaded = load_vision_model(profile)
    except Exception as e:  # noqa: BLE001
        report["error"] = f"Gagal memuat model: {e}"
        return report

    reference = load_reference_metrics(results_dir)
    report["reference_metrics_from_results_csv"] = reference

    for stage in stages:
        stage_report: dict[str, Any] = {
            "n_compared": 0,
            "n_missing_in_log": 0,
            "n_ambiguous": 0,
            "prediction_matches": 0,
            "prediction_total": 0,
            "max_abs_similarity_diff": None,
            "mean_abs_similarity_diff": None,
            "per_class_max_abs_diff": {c: None for c in CLASSES},
            "per_class_mean_abs_diff": {c: None for c in CLASSES},
            "mismatched_indices": [],  # indices in items list (no filenames)
            "errors_count": 0,
        }
        diffs: list[float] = []
        per_class_diffs: dict[str, list[float]] = {c: [] for c in CLASSES}
        y_true: list[str] = []
        y_pred: list[str] = []

        for idx, (true_label, img_path) in enumerate(items):
            key = (true_label, img_path.name)
            matches = by_key.get(key)
            if not matches:
                stage_report["n_missing_in_log"] += 1
                continue
            if len(matches) > 1:
                stage_report["n_ambiguous"] += 1
                continue
            row = matches[0]

            try:
                result = classify_image(img_path, stage=stage, profile_key=profile.key, loaded_model=loaded)
            except Exception as e:  # noqa: BLE001
                stage_report["errors_count"] += 1
                # do not store filename
                continue

            stage_report["n_compared"] += 1
            y_true.append(true_label)
            y_pred.append(result.predicted_class)

            pred_col = f"pred_tahap_{stage}"
            expected_pred = row.get(pred_col)
            if not _is_missing(expected_pred):
                stage_report["prediction_total"] += 1
                if str(expected_pred).strip().lower() == result.predicted_class:
                    stage_report["prediction_matches"] += 1
                else:
                    stage_report["mismatched_indices"].append(idx)

            for c in CLASSES:
                col = f"similarity_tahap_{stage}_{c}"
                expected_sim = _to_float(row.get(col))
                if expected_sim is None:
                    continue
                got = float(result.similarities[c])
                d = abs(got - expected_sim)
                diffs.append(d)
                per_class_diffs[c].append(d)

        if diffs:
            stage_report["max_abs_similarity_diff"] = max(diffs)
            stage_report["mean_abs_similarity_diff"] = sum(diffs) / len(diffs)
        for c in CLASSES:
            if per_class_diffs[c]:
                stage_report["per_class_max_abs_diff"][c] = max(per_class_diffs[c])
                stage_report["per_class_mean_abs_diff"][c] = sum(per_class_diffs[c]) / len(per_class_diffs[c])
        stage_report["prediction_match_rate"] = (
            (stage_report["prediction_matches"] / stage_report["prediction_total"]) if stage_report["prediction_total"] else None
        )
        stage_report["recomputed_metrics_from_app_predictions"] = compute_metrics(y_true, y_pred) if y_true else None

        # compare to reference CSV if available
        ref = reference.get(f"tahap_{stage}")
        if ref and stage_report["recomputed_metrics_from_app_predictions"]:
            m = stage_report["recomputed_metrics_from_app_predictions"]
            stage_report["comparison_to_result_csv"] = {
                "reference_accuracy_pct": ref.get("accuracy_pct"),
                "recomputed_accuracy_pct": m.get("accuracy_pct"),
                "reference_macro_f1_pct": ref.get("macro_f1_pct"),
                "recomputed_macro_f1_pct": m.get("macro_f1_pct"),
            }

        report["stages"][f"tahap_{stage}"] = stage_report
        report["unmatched_count"] += stage_report["n_missing_in_log"]
        report["ambiguous_count"] += stage_report["n_ambiguous"]

    return report


def print_report(report: dict[str, Any]) -> None:
    print("=== VERIFIKASI PARITAS (laporan apa adanya) ===")
    for k in ("profile", "checkpoint", "data_dir", "dataset_dir", "log_path", "n_images_found", "n_log_rows"):
        if k in report:
            print(f"{k}: {report[k]}")
    for w in report.get("warnings", []):
        print(f"WARNING: {w}")
    if report.get("error"):
        print(f"ERROR: {report['error']}")
        return
    ref = report.get("reference_metrics_from_results_csv") or {}
    if ref:
        print(f"reference_metrics_from_results_csv: {json.dumps(ref, ensure_ascii=False)}")
    for stage_name, sr in report.get("stages", {}).items():
        print(f"\n[{stage_name}]")
        print(f"  compared: {sr.get('n_compared')}  missing_in_log: {sr.get('n_missing_in_log')}  ambiguous: {sr.get('n_ambiguous')}  errors: {sr.get('errors_count')}")
        print(f"  prediction_match: {sr.get('prediction_matches')}/{sr.get('prediction_total')} (rate={sr.get('prediction_match_rate')})")
        print(f"  max_abs_similarity_diff: {sr.get('max_abs_similarity_diff')}")
        print(f"  mean_abs_similarity_diff: {sr.get('mean_abs_similarity_diff')}")
        print(f"  per_class_max_abs_diff: {sr.get('per_class_max_abs_diff')}")
        m = sr.get("recomputed_metrics_from_app_predictions")
        if m:
            print(f"  recomputed_accuracy_pct: {m.get('accuracy_pct')}")
            print(f"  recomputed_macro_f1_pct: {m.get('macro_f1_pct')}")
        cmp = sr.get("comparison_to_result_csv")
        if cmp:
            print(f"  comparison_to_result_csv: {json.dumps(cmp, ensure_ascii=False)}")
        mismatched = sr.get("mismatched_indices") or []
        print(f"  mismatched_count: {len(mismatched)} (indices disimpan di JSON, nama file tidak disimpan)")
    print("\nCatatan: script ini melaporkan selisih; tidak menyatakan paritas tercapai/gagal.")
    print("Catatan: pada CPU fp32 vs fp16 Colab, selisih numerik kecil bisa terjadi.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=None, help="Direktori data privat (berisi dataset_perahu/ dan hasil_eksperimen/ atau symlink). Default: PRIVATE_DATA_DIR")
    parser.add_argument("--profile", default="research", choices=["research", "light"])
    parser.add_argument("--stages", default="1,2,3", help="Tahap yang dicek, mis. 1,2,3")
    parser.add_argument("--limit", type=int, default=None, help="Batasi jumlah gambar (uji cepat)")
    parser.add_argument("--compare-embeddings", default=None, help="Path npz embedding dari notebook untuk dibandingkan")
    parser.add_argument("--json-out", default=None, help="Simpan laporan JSON (tanpa nama file) ke path ini")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else resolve_private_data_dir()
    stages = [int(s.strip()) for s in args.stages.split(",") if s.strip()]
    results_dir = REPO_ROOT / "data" / "results"

    report = verify(data_dir=data_dir, profile_key=args.profile, stages=stages, limit=args.limit, results_dir=results_dir)

    if args.compare_embeddings:
        report["embedding_comparison"] = compare_embeddings(Path(args.compare_embeddings), args.profile)
        print("\n=== PERBANDINGAN EMBEDDING TEKS ===")
        print(report["embedding_comparison"])

    print_report(report)

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\nJSON report saved: {out}")


if __name__ == "__main__":
    main()
