# Streamlit Inferensi CLIP Perahu Tradisional Sulawesi Tenggara

Aplikasi Streamlit untuk **inferensi zero-shot** klasifikasi perahu tradisional Sulawesi Tenggara ke 3 kelas:
- `katinting`
- `bagan`
- `koli-koli`

Aplikasi ini mereplikasi **pipeline penelitian Tahap 3** (prompt ensembling morfologi + Multi-Crop TTA 4 view) dari notebook `CLIP_BLIP_Perahu_Sultra_(3).ipynb`. **Tidak ada training/fine-tuning** dan **tidak ada BLIP** di aplikasi.

## Ringkasan hasil penelitian (konteks, bukan klaim generalisasi)

Sumber: `data/results/1_ringkasan_metrik_inkremental.csv`, `6_classification_report.csv`, `10_bootstrap_ci_dan_delta.csv` (salinan dari `hasil_eksperimen/`).

| Tahap | Deskripsi | Accuracy | Macro F1 |
|---|---|---:|---:|
| 1 | Raw local labels | 47,31% | 47,39% |
| 2 | Template prompt dasar | 54,84% | 52,79% |
| 3 | Ensemble 6 prompt morfologi + Multi-Crop TTA (4 view) | 83,87% (CI95 76,34-91,40) | 82,87% (CI95 75,23-89,98) |

Catatan penting:
- Tahap 3 mengubah **dua komponen sekaligus** (prompt ensembling dan TTA), jadi kenaikan adalah efek kombinasi.
- Dataset evaluasi: 93 gambar (31/kelas), milik peneliti; **tidak dapat digeneralisasi**.
- Kesalahan dominan: 15/31 `katinting` diprediksi `koli-koli` pada Tahap 3 (recall katinting 51,61%).

## Struktur repo

```text
.
├── app.py
├── src/perahu_clip/
│   ├── config.py
│   ├── imaging.py
│   ├── model.py
│   ├── inference.py
│   └── reference.py
├── scripts/
│   ├── build_class_embeddings.py
│   ├── build_margin_reference.py
│   ├── verify_parity.py
│   ├── prefetch_model.py
│   └── measure_runtime.py
├── artifacts/                 # artefak kecil (npz embedding teks, margin reference, config)
├── data/results/              # CSV/PNG hasil penelitian (aman untuk repo)
├── data/private/              # PRIVAT (gitignored/symlink) - JANGAN di-commit
├── examples/                  # kosong; contoh demo harus hak penggunaannya jelas
├── tests/
├── .streamlit/config.toml
├── requirements.txt
├── requirements-dev.txt
├── Dockerfile
├── .dockerignore
└── .gitignore
```

## Data privat / workspace Drive

Workspace ini sudah berisi data privat (read-only):
- `dataset_perahu/<kelas>/` (93 gambar)
- `dataset_perahu/hasil_eksperimen/` (CSV/PNG/log notebook)

Di workspace ini, `data/private` adalah symlink ke `dataset_perahu/` (lokal). **Jangan commit isi data privat**.

Aturan:
- Jangan modifikasi/memindahkan data asli.
- Jangan commit/pack ke Docker image: gambar dataset, `2_log_prediksi_lengkap.csv`, path/nama file.
- Aplikasi tidak membundel gambar dataset sebagai contoh demo.

Konfigurasi lokasi data privat:
```bash
export PRIVATE_DATA_DIR=/path/ke/folder/drive   # default: data/private
```

## Setup lokal

Disarankan Python 3.11 atau 3.12 untuk deploy. (Unit test di environment ini dijalankan dengan Python 3.14, tanpa torch/transformers/streamlit terpasang.)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Catatan:
- Bobot model CLIP diunduh dari Hugging Face saat pertama kali dipakai (atau saat prefetch).
- `CLIPProcessor` kadang membutuhkan backend image tertentu; jika ada error terkait image processor/torchvision, pasang `torchvision` yang sesuai versi torch.

## Build artefak embedding teks (wajib sebelum inferensi)

Aplikasi memakai embedding teks kelas yang dihitung offline (sesuai prosedur notebook).

```bash
# Profil utama (penelitian)
python scripts/build_class_embeddings.py --profile research

# Opsional: profil ringan (eksploratif)
python scripts/build_class_embeddings.py --profile light
```

Output: `artifacts/class_text_embeddings_<profile>.npz` berisi `stage1/stage2/stage3/classes/model/logit_scale`.

## (Opsional) Build referensi margin

Membuat referensi persentil margin untuk profil `research` Tahap 3 dari log privat (tanpa menyimpan nama file/path):

```bash
python scripts/build_margin_reference.py
# atau
python scripts/build_margin_reference.py --input "$PRIVATE_DATA_DIR/hasil_eksperimen/2_log_prediksi_lengkap.csv"
```

Output: `artifacts/margin_reference_research.json` (hanya larik margin terurut + metadata).

## Jalankan aplikasi

```bash
streamlit run app.py
```

Environment variable:
- `MODEL_PROFILE=research` (default) atau `light`

## Uji

### Unit test (tanpa model)

```bash
pip install -r requirements-dev.txt
PYTHONPATH=. pytest -q
```

Di environment agent ini (Python 3.14, tanpa torch/transformers/streamlit terpasang): **20 passed, 2 skipped**.

### Uji paritas dengan notebook (butuh model + data privat)

Script ini membandingkan prediksi app vs `2_log_prediksi_lengkap.csv` untuk 93 gambar, berdasarkan pasangan `(true_label dari folder, nama file)`. Laporan JSON tidak menyimpan nama file.

```bash
python scripts/verify_parity.py --data-dir "$PRIVATE_DATA_DIR" --profile research
# opsi cepat
python scripts/verify_parity.py --data-dir "$PRIVATE_DATA_DIR" --profile research --limit 10
# simpan laporan (tanpa nama file)
python scripts/verify_parity.py --data-dir "$PRIVATE_DATA_DIR" --profile research --json-out /tmp/parity_report.json
```

Status verifikasi saat ini: **BELUM DIJALANKAN** di environment ini karena `torch`/`transformers`/bobot model tidak tersedia. Jalankan di mesin yang punya dependensi + akses model, lalu tempelkan ringkasan hasilnya (tanpa nama file).

### Ukur runtime/memori (butuh model)

```bash
python scripts/measure_runtime.py --profile research --image /path/ke/contoh.jpg --repeat 5
python scripts/measure_runtime.py --profile light --image /path/ke/contoh.jpg --repeat 5
```

Status: **BELUM DIUKUR** di environment ini.

## Deploy

### Docker (disarankan untuk kontrol resource)

Dockerfile menggunakan Python 3.11-slim, torch CPU, prefetch bobot saat build, build artefak embedding, user non-root, dan healthcheck.

```bash
docker build -t perahu-clip-streamlit --build-arg PREFETCH_PROFILE=research .
docker run --rm -p 8501:8501 -e MODEL_PROFILE=research perahu-clip-streamlit
```

Catatan:
- Image build akan mengunduh bobot model (butuh internet saat build).
- `.dockerignore` mengecualikan `data/private/`, dataset, log privat, dan notebook.
- Jangan mount `data/private` ke image publik.

### Hugging Face Spaces (Docker Space)

Langkah umum (cek dokumentasi resmi terbaru sebelum deploy):
1. Buat Space baru tipe **Docker**.
2. Upload isi repo (tanpa `data/private`, tanpa dataset/log privat).
3. Pastikan `Dockerfile` ada di root.
4. Set variable `MODEL_PROFILE=research` atau `light` sesuai resource.
5. Pantau log build; build akan download bobot model.

Karena batas RAM/CPU Spaces bisa berubah, **cek dokumentasi resmi HF Spaces** untuk limit hardware terbaru sebelum memilih profil. Jika resource terbatas, gunakan profil `light` atau upgrade hardware.

### Streamlit Community Cloud

Langkah umum (cek dokumentasi resmi terbaru):
1. Push repo ke GitHub (pastikan tidak ada data privat).
2. Di Streamlit Community Cloud, buat app baru dari repo/branch/file `app.py`.
3. Pastikan `requirements.txt` tersedia.
4. Set secret/env `MODEL_PROFILE` bila perlu.

Catatan: model `research` (ViT-L/14-336) bisa berat untuk RAM/CPU terbatas. Jika terjadi OOM/slow start, pertimbangkan profil `light` atau Docker pada environment dengan resource lebih besar. **Jangan asumsikan batas RAM/CPU tanpa cek dokumentasi resmi terbaru.**

## Keterbatasan (wajib)

- Zero-shot dengan 3 kelas tertutup; tidak ada deteksi non-perahu atau kelas tak dikenal.
- Akurasi 83,87% berasal dari 93 gambar milik peneliti dan tidak dapat digeneralisasi; foto bisa berkorelasi.
- Softmax bukan probabilitas terkalibrasi; persentil margin hanya konteks deskriptif.
- Katinting sering diprediksi sebagai koli-koli pada evaluasi penelitian.
- Hasil Tahap 3 adalah efek gabungan prompt ensembling dan TTA.
- Profil `light` dan grid bersifat eksploratif; tidak boleh diklaim lebih baik dari `research`.

## Status verifikasi (jujur)

- Unit tests (tanpa model): **PASS** (20 passed, 2 skipped) di environment agent ini.
- Build margin reference dari log privat: **PASS** (93 baris, output tanpa nama file/path).
- Paritas prediksi vs notebook (93 gambar): **BELUM DIJALANKAN** (torch/transformers/model tidak tersedia di environment agent).
- Pengukuran runtime/memori: **BELUM DIUKUR**.
- Smoke test Streamlit UI end-to-end dengan model: **BELUM DIJALANKAN**.

## Lisensi / hak data

Kode aplikasi ini disiapkan untuk keperluan penelitian/skripsi. Dataset gambar di `dataset_perahu/` bersifat privat dan tidak untuk didistribusikan ulang melalui repo ini.
