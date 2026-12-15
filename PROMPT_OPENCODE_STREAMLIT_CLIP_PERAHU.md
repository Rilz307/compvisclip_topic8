# Prompt OpenCode: Repo Streamlit Inferensi CLIP Perahu Sultra

Disusun dari notebook CLIP_BLIP_Perahu_Sultra yang sudah Anda jalankan. Versi ini sudah memperhitungkan bahwa Anda menyertakan **seluruh folder Drive** (dataset gambar, hasil percobaan, dan notebook) di workspace agent. Isi: peran tiap aset, snippet opsional, prompt siap tempel, dan catatan sebelum menjalankan agent.

## A. Aset yang tersedia di workspace dan peranannya

Inferensi tidak memerlukan bobot hasil latihan karena penelitian ini zero-shot. Yang dibutuhkan hanya checkpoint CLIP dari Hugging Face, prompt, dan parameter, semuanya sudah tertulis di prompt bagian C. Aset yang Anda sertakan dipakai agent untuk verifikasi dan halaman hasil, **bukan** untuk dikemas ke aplikasi:

| Aset di workspace | Dipakai untuk | Boleh masuk repo / image? |
|---|---|---|
| `dataset_perahu/<kelas>/` (93 gambar) | Uji paritas penuh dengan notebook; contoh demo hanya jika Anda yang menunjuk | **Tidak** (privat, kemungkinan ada hak cipta pihak lain) |
| `hasil_eksperimen/2_log_prediksi_lengkap.csv` | Uji paritas dan referensi margin similarity | **Tidak** (berisi path dan nama file); hanya larik margin turunan tanpa nama file yang boleh |
| `hasil_eksperimen/1_`, `6_`, `10_`, `13_` CSV dan `fig_01`, `fig_02` PNG | Halaman Hasil Penelitian; validasi angka di prompt | Boleh (disalin ke `data/results/`) |
| `hasil_eksperimen/7_experiment_configuration.json` | Provenance parameter | Boleh (disalin ke `artifacts/`) |
| `class_text_embeddings_research.npz` (jika Anda membuatnya) | Pembanding silang embedding teks | Boleh |
| Notebook `.ipynb` | Referensi implementasi untuk dibaca; **jangan dijalankan ulang** | Boleh (opsional, untuk provenance) |
| File 3, 4, 5, 8, 9, 11, 12, 14, PNG lain, ZIP | Tidak dipakai (captioning BLIP, audit, analisis) | Tidak perlu |

Catatan privasi: nama file dan path di data Anda memuat informasi pribadi (misalnya nama file WhatsApp dan ponsel) dan sebagian gambar tampaknya berasal dari sumber lain. Karena itu seluruh workspace data diperlakukan privat dan harus tetap di luar git, Docker image, dan UI.

## B. Snippet Colab opsional (embedding teks identik dengan notebook)

**Opsional.** Jalankan di sel baru selama runtime Colab masih hidup dan variabel `T1m`, `T2m`, `T3m` masih ada, lalu sertakan hasilnya di `hasil_eksperimen/`. Jika runtime sudah terputus atau Anda tidak sempat, lewati: script di repo menghitung ulang embedding yang sama dan membandingkannya dengan hasil notebook lewat uji paritas.

```python
np.savez(os.path.join(OUTPUT_DIR, 'class_text_embeddings_research.npz'),
         stage1=T1m.numpy(), stage2=T2m.numpy(), stage3=T3m.numpy(),
         classes=np.array(CLASSES), model=CONFIG['clip_model'], logit_scale=LOGIT_SCALE)
```

## C. Prompt untuk OpenCode (salin semua isi blok di bawah ini)

~~~~markdown
# TUGAS

Anda adalah senior ML engineer sekaligus developer Streamlit. Bangun codebase repo siap-deploy untuk aplikasi Streamlit yang menjalankan **inferensi zero-shot klasifikasi perahu tradisional Sulawesi Tenggara** (katinting, bagan, koli-koli) memakai CLIP, dengan **mereplikasi persis pipeline penelitian Tahap 3**. Bahasa antarmuka: Indonesia.

Aturan integritas (wajib):
- Jangan mengarang hasil, angka, atau klaim. Jangan menyatakan sesuatu sudah diuji jika belum dijalankan.
- Jika lingkungan Anda tidak punya GPU, internet, atau gambar uji, tandai test terkait sebagai skipped dan laporkan apa adanya.
- Jangan mengubah protokol inferensi diam-diam. Setiap penyimpangan (misalnya mode cepat) harus berlabel eksplisit di UI dan README.
- Tidak ada training atau fine-tuning. Tidak ada BLIP di aplikasi ini.

# 0. WORKSPACE YANG SUDAH TERSEDIA

Workspace Anda sudah berisi salinan folder Drive peneliti: folder `dataset_perahu/` dengan subfolder kelas `katinting/`, `bagan/`, `koli-koli/` (93 gambar), folder `hasil_eksperimen/` (file hasil notebook nomor 1 sampai 14 dan PNG), serta notebook `.ipynb` sumber penelitian. **Jangan mengasumsikan lokasi persisnya**: cari dengan `find`, lalu laporkan path yang ditemukan. Ekstensi gambar campuran (jpg, jpeg, png, heic) dan huruf besar/kecil ekstensi bisa bervariasi.

Aturan penanganan data ini:
- Perlakukan semuanya **privat dan read-only**. Jangan memodifikasi, memindahkan, atau menghapus aslinya. Konfigurasikan lokasinya lewat environment variable `PRIVATE_DATA_DIR` (default `data/private`, boleh berupa symlink ke folder aslinya); jangan menyalin gambar ke dalam repo.
- Jangan meng-commit, mengemas ke Docker image, mengunggah, atau menampilkan di UI: gambar dataset, `2_log_prediksi_lengkap.csv`, path, atau nama file. Pastikan `.gitignore` dan `.dockerignore` mengecualikan `data/private` dan lokasi `PRIVATE_DATA_DIR`.
- Yang boleh disalin ke repo hanya turunan kecil: CSV hasil nomor 1, 6, 10, 13 dan PNG `fig_01`, `fig_02` ke `data/results/`; `7_experiment_configuration.json` dan (jika ada) `class_text_embeddings_research.npz` ke `artifacts/`; serta larik margin tanpa nama file.
- Aplikasi **tidak boleh membundel gambar dataset sebagai contoh demo**. Sediakan folder `examples/` kosong dengan README yang meminta peneliti menaruh gambar contoh yang hak penggunaannya jelas.
- Notebook adalah referensi untuk dibaca. Jangan menjalankan ulang sel-selnya (khususnya BLIP dan grid).

Validasi angka sebelum memakainya: baca `1_ringkasan_metrik_inkremental.csv`, `6_classification_report.csv`, dan `10_bootstrap_ci_dan_delta.csv`, lalu bandingkan dengan tabel di bagian 1 prompt ini. Jika ada selisih, **jangan diam-diam memilih satu**: laporkan selisihnya dan gunakan angka dari file hasil sebagai sumber kebenaran untuk halaman Hasil Penelitian dan README. Jika notebook dan prompt berbeda pada detail pipeline, laporkan perbedaannya dan ikuti kode notebook untuk detail yang tidak diatur prompt.

# 1. KONTEKS PENELITIAN (faktual, dari eksekusi notebook)

- Dataset: 93 gambar valid (31 per kelas). Evaluasi zero-shot, tanpa training.
- Checkpoint utama: `openai/clip-vit-large-patch14-336`.
- Hasil pada 93 gambar tersebut:

| Tahap | Deskripsi | Accuracy | Macro F1 |
|---|---|---|---|
| 1 | Raw local labels | 47,31% | 47,39% |
| 2 | Template prompt dasar | 54,84% | 52,79% |
| 3 | Ensemble 6 prompt morfologi + Multi-Crop TTA (4 view) | 83,87% (CI95 76,34 sampai 91,40) | 82,87% (CI95 75,23 sampai 89,98) |

- Tahap 3 mengubah dua komponen sekaligus (prompt ensembling dan TTA), jadi selisihnya adalah efek kombinasi, bukan efek prompt saja.
- Per kelas pada Tahap 3: bagan precision 100% dan recall 100%; katinting precision 100% tetapi recall hanya 51,61% (15 dari 31 katinting diprediksi koli-koli); koli-koli recall 100% tetapi precision 67,39%.
- Grid eksploratif (4 model x 4 pra-pemrosesan x 3 tahap prompt, tanpa seleksi, perbandingan ganda tidak dikoreksi): rata-rata macro F1 per tahap prompt adalah 32,8 / 49,4 / 81,6. Konfigurasi `clip-vit-base-patch16` + TTA 4 view + prompt Tahap 3 menghasilkan accuracy 88,17% (CI95 80,65 sampai 94,62) dan macro F1 88,13%, tetapi CI-nya tumpang tindih dengan model utama sehingga **tidak boleh diklaim lebih baik**.
- Dataset kecil dan foto berpotensi berkorelasi. Hasil tidak dapat digeneralisasi.

# 2. SPESIFIKASI INFERENSI (HARUS IDENTIK DENGAN NOTEBOOK)

## 2.1 Urutan kelas (tetap)
`CLASSES = ['katinting', 'bagan', 'koli-koli']`

## 2.2 Prompt (salin persis)

```python
PROMPTS = {
  1: {  # Tahap 1: raw local labels
    'katinting': ['katinting'],
    'bagan': ['bagan'],
    'koli-koli': ['koli-koli'],
  },
  2: {  # Tahap 2: template dasar
    'katinting': ['a photo of a katinting traditional wooden boat'],
    'bagan': ['a photo of a bagan traditional fishing boat'],
    'koli-koli': ['a photo of a koli-koli traditional wooden canoe'],
  },
  3: {  # Tahap 3: 6 prompt morfologi per kelas
    'koli-koli': [
      'a very small narrow traditional wooden canoe with both ends pointed (double-ended) and no flat stern',
      'a tiny wooden outrigger canoe with bamboo balance poles moored on a stone embankment',
      'a small narrow wooden rowboat with wooden paddles and no engine mount',
      'fishermen sitting inside a very small narrow wooden paddle canoe on open sea water',
      'a compact traditional coastal canoe with slim pointed bow and pointed stern',
      'a small hand-paddled wooden fishing skiff near the shore without a transom',
    ],
    'katinting': [
      'a long slender traditional Indonesian painted wooden boat with a flat square transom stern for mounting an engine',
      'an elongated narrow open-hull wooden plank boat with a flat rear engine mount and no outriggers',
      'a long skinny colorful wooden motorized fishing boat without a roof or cabin',
      'a very long narrow wooden fishing boat resting on a muddy shore at low tide, featuring a flat rear seat and motor bracket',
      'an open long narrow wooden boat with fishing nets inside floating on calm harbor water',
      'a slender Indonesian coastal wooden boat equipped with a small rear outboard motor on a flat stern',
    ],
    'bagan': [
      'a traditional Indonesian lift-net fishing boat with two tall masts and wide bamboo outrigger frames',
      'a fishing vessel with extensive horizontal bamboo lattice wings extending wide over the water',
      'a wooden boat with twin tall poles, dense rigging cables, and wide bamboo net frames on the sea',
      'an Indonesian bagan rambo fishing boat with wide bamboo scaffolding for hanging fishing nets',
      'a large winged bamboo frame structure mounted on a boat hull for night lift-net fishing',
      'a coastal fishing boat surrounded by wide horizontal bamboo poles and suspended nets',
    ],
  },
}
```

## 2.3 Pemuatan dan view gambar (referensi implementasi)

```python
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
register_heif_opener()  # dukung .heic

def load_image(path_or_file):
    with Image.open(path_or_file) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ('RGBA', 'LA') or (im.mode == 'P' and 'transparency' in im.info):
            im = im.convert('RGBA')
            bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
            return Image.alpha_composite(bg, im).convert('RGB')
        return im.convert('RGB')

def center_crop_fraction(img, frac):
    w, h = img.size
    cw, ch = max(1, int(round(w * frac))), max(1, int(round(h * frac)))
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))

def make_tta_views(img):
    return [img, ImageOps.mirror(img),
            center_crop_fraction(img, 0.75), center_crop_fraction(img, 0.55)]
```

Jangan mengecilkan gambar sebelum diproses. `CLIPProcessor` bawaan yang melakukan resize dan crop. Boleh membuat thumbnail hanya untuk tampilan UI.

## 2.4 Embedding gambar

```python
# vision_model: CLIPVisionModelWithProjection (hanya sisi gambar)
px = processor(images=views, return_tensors='pt')['pixel_values'].to(device, dtype=dtype)
emb = F.normalize(vision_model(pixel_values=px).image_embeds.float(), dim=-1)  # [V, d]
I = F.normalize(emb.mean(dim=0, keepdim=True), dim=-1)                         # [1, d]
```

- Tahap 3: V = 4 view (original, hflip, crop 75%, crop 55%). Tahap 1 dan 2: V = 1 (gambar asli saja, tanpa TTA).
- L2 normalization harus eksplisit, float32, dan di-normalisasi ulang setelah rata-rata.

## 2.5 Embedding teks kelas (dihitung offline, lihat bagian 5)

Untuk tiap kelas: tokenisasi semua prompt (`padding=True, truncation=True, max_length=77`), ambil `text_model(...).pooler_output`, proyeksikan dengan `text_projection`, L2-normalize per prompt, rata-ratakan, normalisasi ulang. Susun dengan urutan `CLASSES` menjadi matriks T berukuran [3, d]. Untuk Tahap 1 dan 2 (satu prompt per kelas) prosedurnya sama.

## 2.6 Skor dan keluaran

```python
S = I @ T.T                     # cosine similarity, [1, 3]
P = softmax(logit_scale * S)    # logit_scale = 100.0 (logit_scale.exp() CLIP), sama di semua tahap
pred = argmax(P)                # sama dengan argmax(S)
margin = sorted(S)[-1] - sorted(S)[-2]
```

Simpan `logit_scale` di file artefak, jangan di-hardcode di banyak tempat. Softmax **bukan probabilitas terkalibrasi**; label di UI harus menyebut ini.

## 2.7 Presisi dan eksekusi

- CUDA tersedia: bobot fp16. Selain itu fp32. `model.eval()`, `torch.inference_mode()`, muat model sekali (`st.cache_resource`).
- Notebook berjalan di Colab T4 (fp16). Selisih numerik kecil di CPU fp32 itu wajar; ukur dan laporkan (bagian 7).
- Notebook memakai Python 3.13, torch 2.14, transformers 5.24. Target deploy Python 3.11 atau 3.12. Uji apakah image processor memerlukan `torchvision` dan tambahkan ke requirements jika perlu.

# 3. PROFIL MODEL

| Profil | Checkpoint | Keterangan |
|---|---|---|
| `research` (default) | `openai/clip-vit-large-patch14-336` | Identik dengan hasil penelitian yang dilaporkan |
| `light` | `openai/clip-vit-base-patch16` | Opsi praktis untuk hosting terbatas. Embedding teks harus dihitung ulang untuk model ini (dimensi berbeda). Label di UI: eksploratif, bukan hasil yang divalidasi |

Profil dipilih lewat environment variable `MODEL_PROFILE` dan selector di sidebar. Model `light` tidak boleh disebut lebih baik atau setara secara statistik; cukup tulis bahwa ia dipilih karena pertimbangan sumber daya, dengan angka grid eksploratif dari bagian 1 jika file hasil tersedia.

# 4. STRUKTUR REPO

```
perahu-clip-streamlit/
  app.py                      # entry point Streamlit (multi-page via st.navigation atau folder pages/)
  src/perahu_clip/
    config.py                 # CLASSES, PROMPTS, profil model, parameter TTA, path artefak
    imaging.py                # load_image, center_crop_fraction, make_tta_views
    model.py                  # loader CLIPVisionModelWithProjection + CLIPProcessor, device/dtype
    inference.py              # classify(image, stage, profile) -> hasil terstruktur
    reference.py              # persentil margin terhadap data penelitian (opsional)
  scripts/
    build_class_embeddings.py # hitung embedding teks tahap 1-3 per profil -> artifacts/*.npz
    build_margin_reference.py # dari 2_log_prediksi_lengkap.csv di PRIVATE_DATA_DIR -> artifacts/margin_reference_research.json
    verify_parity.py          # bandingkan dengan log notebook
    prefetch_model.py         # unduh bobot (dipakai Dockerfile)
  artifacts/                  # npz embedding teks, margin_reference_research.json, experiment_configuration.json (jika ada)
  data/results/               # CSV hasil penelitian untuk halaman Hasil (opsional)
  data/private/               # GITIGNORE / symlink ke folder Drive asli (atau PRIVATE_DATA_DIR): dataset, log notebook
  examples/                   # kosong + README; contoh demo hanya dari peneliti
  tests/
  .streamlit/config.toml
  requirements.txt  requirements-dev.txt  Dockerfile  .dockerignore  .gitignore  README.md
```

# 5. SCRIPT DAN ARTEFAK

1. `build_class_embeddings.py --profile research|light`: memuat `CLIPModel` penuh, menghitung matriks T untuk tahap 1, 2, 3 sesuai bagian 2.5, lalu menyimpan `artifacts/class_text_embeddings_<profile>.npz` berisi `stage1`, `stage2`, `stage3`, `classes`, `model`, `logit_scale` (dibaca dari `model.logit_scale.exp()`). Setelah itu aplikasi tidak memuat text encoder.
2. Jika `class_text_embeddings_research.npz` dari Colab tersedia, script `verify_parity.py` harus membandingkannya dengan hasil hitung ulang (selisih maksimum dilaporkan).
3. `build_margin_reference.py`: baca `similarity_tahap_3_<kelas>` dari `2_log_prediksi_lengkap.csv` di `PRIVATE_DATA_DIR`, hitung margin top1 minus top2 per gambar, simpan sebagai larik terurut **tanpa path atau nama file**. Hanya berlaku untuk profil `research` dan Tahap 3.
4. Aplikasi harus berjalan tanpa file opsional (graceful degradation): bagian yang bergantung pada file yang tidak ada disembunyikan, bukan error.

# 6. FITUR APLIKASI

Halaman **Klasifikasi**:
- Unggah gambar (jpg, jpeg, png, heic; batas 25 MB) dan opsi `st.camera_input`.
- Pilihan tahap: Tahap 3 (default), Tahap 2, Tahap 1, dengan penjelasan singkat tiap tahap.
- Tampilkan: kelas prediksi, tabel cosine similarity dan skor softmax per kelas (dipisah, bukan dicampur), margin top1 minus top2, dan bar chart softmax.
- Transparansi: prediksi per view (pada Tahap 3) dan expander pratinjau 4 view hasil crop.
- Jika profil `research` dan Tahap 3: tampilkan persentil margin terhadap 93 gambar penelitian sebagai konteks deskriptif (bukan kalibrasi atau tingkat keyakinan).
- Peringatan permanen: model closed-set. Gambar non-perahu atau perahu jenis lain tetap dipaksa ke salah satu dari tiga kelas. Jika prediksi adalah koli-koli, tampilkan catatan bahwa pada evaluasi penelitian 15 dari 31 katinting diprediksi koli-koli (keterbatasan yang diketahui).
- Opsi **Mode cepat (1 view)** hanya untuk Tahap 3, default mati, berlabel jelas: menyimpang dari protokol penelitian dan hasil dapat berbeda.
- Kunci inferensi (`threading.Lock`) agar penggunaan memori terkendali saat banyak pengguna.
- Unggahan tidak disimpan ke disk dan tidak dicatat di log.

Halaman **Hasil Penelitian** (muncul jika CSV tersedia di `data/results/`): tabel metrik Tahap 1 sampai 3 dengan CI95, confusion matrix, dan ringkasan grid. Grid wajib berlabel eksploratif dengan catatan perbandingan ganda.

Halaman **Tentang dan Keterbatasan**: ringkasan metode, tabel bagian 1, daftar keterbatasan (bagian 9), versi library, nama checkpoint, dan commit repo.

# 7. TEST DAN VERIFIKASI

Buat `pytest`:
- Unit (tanpa model): `make_tta_views` menghasilkan 4 view, ukuran crop 75% dan 55% benar, rasio aspek terjaga, mirror benar; 3 kelas masing-masing 6 prompt pada Tahap 3 dan 1 prompt pada Tahap 1 dan 2; urutan kelas tetap; `load_image` menangani RGBA, P, dan EXIF.
- Artefak: npz memiliki bentuk [3, d], norma tiap baris sekitar 1, urutan kelas sama dengan `CLASSES`.
- Ekuivalensi model (butuh model; skip jika tidak ada): `CLIPVisionModelWithProjection.image_embeds` sama dengan jalur `vision_model` lalu `visual_projection` pada `CLIPModel` (selisih maksimum dilaporkan).
- Paritas (butuh model; skip jika tidak ada): `scripts/verify_parity.py --data-dir $PRIVATE_DATA_DIR` memakai **seluruh 93 gambar** dari `dataset_perahu/<kelas>/`. Cocokkan dengan log notebook berdasarkan pasangan (`true_label` dari nama folder, nama file), bukan nama file saja; peringatkan jika ada nama ganda antar kelas atau gambar tanpa pasangan. Untuk Tahap 1, 2, dan 3 laporkan: persentase kesesuaian prediksi, selisih absolut maksimum dan rata-rata `similarity_tahap_k_<kelas>`, dan daftar gambar yang prediksinya berbeda (hanya indeks, bukan nama file, di keluaran yang tersimpan). Akurasi dan macro F1 yang dihitung ulang dari prediksi aplikasi juga harus dilaporkan dan dibandingkan dengan file hasil. Pada CPU fp32 versus fp16 di Colab, selisih numerik kecil wajar; jelaskan jika ada prediksi yang berbeda. Sediakan opsi `--limit N` untuk uji cepat. Jangan menyatakan paritas tercapai jika script belum dijalankan.
- Ukur dan laporkan waktu per gambar (4 view) dan puncak memori pada CPU, serta GPU jika ada, untuk kedua profil.

# 8. DEPLOY

Sediakan dan dokumentasikan:
1. **Lokal**: `pip install -r requirements.txt`, lalu `streamlit run app.py`. Jelaskan bahwa bobot diunduh dari Hugging Face pada run pertama.
2. **Docker**: `Dockerfile` dengan Python 3.11-slim, torch CPU, `scripts/prefetch_model.py` saat build agar cold start cepat, user non-root, healthcheck, dan `.dockerignore` yang mengecualikan `data/private`.
3. **Hugging Face Spaces (Docker Space)** dan **Streamlit Community Cloud**: tulis langkah deploy. **Periksa dokumentasi resmi terbaru** (web fetch jika tersedia) tentang batas RAM dan CPU sebelum menyatakan model mana yang muat. Jangan mengasumsikan angka batas. Jika profil `research` kemungkinan tidak muat, rekomendasikan profil `light` atau Docker/HF Spaces dengan sumber daya lebih besar, berdasarkan pengukuran memori Anda.

Pin versi library hasil uji di `requirements.txt` dan catat versi Python yang diuji.

# 9. KETERBATASAN YANG HARUS TAMPIL (README dan halaman Tentang)

- Zero-shot dengan 3 kelas tertutup; tidak ada deteksi non-perahu atau kelas tak dikenal.
- Akurasi 83,87% berasal dari 93 gambar milik peneliti dan tidak dapat digeneralisasi; foto bisa berkorelasi.
- Softmax bukan probabilitas terkalibrasi; persentil margin hanya konteks deskriptif.
- Katinting sering diprediksi sebagai koli-koli pada evaluasi penelitian.
- Hasil Tahap 3 adalah efek gabungan prompt ensembling dan TTA.
- Profil `light` dan grid bersifat eksploratif.

# 10. KRITERIA SELESAI DAN LAPORAN AKHIR

Selesai jika: repo mengikuti struktur bagian 4; `pytest` hijau untuk test yang bisa dijalankan dan test lain jelas berstatus skipped beserta alasannya; aplikasi berjalan lokal dan halaman Klasifikasi menghasilkan keluaran untuk gambar contoh; README berisi cara setup, build artefak, uji paritas, deploy, dan keterbatasan.

Laporan akhir Anda harus memuat: daftar file yang dibuat; perintah yang benar-benar dijalankan beserta hasilnya; test yang lolos, gagal, dan di-skip; hasil ukur waktu dan memori (atau pernyataan bahwa tidak bisa diukur); selisih paritas dengan notebook (atau pernyataan bahwa belum diverifikasi); keputusan teknis yang menyimpang dari prompt beserta alasannya.

Jangan: menambahkan BLIP; melatih atau menyetel model; menyimpan unggahan pengguna; meng-commit atau mengemas `data/private`, gambar dataset, log notebook, bobot model, atau token; menjalankan ulang notebook; menyatakan profil `light` lebih baik dari `research`.
~~~~

## D. Catatan sebelum menjalankan agent

1. Pastikan folder Drive dan notebook sudah ada di workspace agent, dan beri tahu agent lokasinya jika tidak di tempat yang lazim (atau biarkan agent mencarinya). Jangan memindahkan file asli.
2. Jika agent tidak punya GPU atau internet, uji paritas dan ukur waktu akan berstatus skipped. Jalankan sendiri `scripts/verify_parity.py` di mesin Anda dan tempelkan ringkasan hasilnya ke README (tanpa nama file).
3. Cek hasil paritas sebelum deploy publik. Jika prediksi berbeda dari log notebook pada beberapa gambar, periksa dulu penyebabnya (presisi fp16 versus fp32, versi library, atau urutan view) sebelum menganggap aplikasi benar.
4. Sebelum mem-push repo, periksa `git status` dan `git ls-files`: tidak boleh ada gambar dataset, log notebook, atau file berisi nama foto. Periksa juga isi Docker image jika Anda membangunnya.
5. Soal hosting: batas sumber daya tiap layanan bisa berubah, jadi cek dokumentasi resminya sendiri sebelum memutuskan profil mana yang dipakai.
