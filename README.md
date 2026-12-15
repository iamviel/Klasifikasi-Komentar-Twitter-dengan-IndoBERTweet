# Klasifikasi emosi dengan IndoBERTweet

Proyek ini membandingkan 12 konfigurasi IndoBERTweet pada dua skenario, data latih asli dan data latih dengan SMOTE. Kedua skenario memakai split yang sama. Model dipilih berdasarkan macro F1 validasi.

- [Tabel validasi 12 konfigurasi](05_evaluation/outputs/run_01/validation/validation_terbaik.csv)
- [Riwayat 150 epoch dari 24 eksperimen](05_evaluation/outputs/run_01/validation/validation_per_epoch.csv)
- [Perbandingan hasil uji](05_evaluation/outputs/run_01/smote/test_comparison.csv)

## Lingkungan Python

Buka folder utama proyek di VS Code. Pilih **IndoBERTweet Mandiri** atau interpreter **venv\Scripts\python.exe** milik folder ini. Notebook pertama menampilkan lokasi Python aktif. Jalankan ulang sel pertamanya untuk memeriksa kernel yang sedang dipakai.

Pada komputer baru, pasang Python 3.13 dan jalankan [SIAPKAN_ENV.cmd](SIAPKAN_ENV.cmd) dari folder utama. Skrip Windows ini menyiapkan `venv`, memasang [pustaka proyek](requirements.txt), dan mendaftarkan kernel Jupyter di dalam `venv`. Pengunduhan pertama memerlukan internet dan ruang beberapa GB. Fine-tuning menggunakan satu GPU NVIDIA dengan dukungan CUDA. Website memakai CPU secara bawaan.

## Berkas penelitian lokal

GitHub memuat kode, notebook tanpa keluaran sel, konfigurasi, berkas pemeriksaan data, serta tiga tabel metrik agregat. Data tweet, prediksi per tweet, pasangan latih, bobot dan lingkungan Python disimpan di komputer peneliti. Untuk membaca kode dan tiga tabel di GitHub, cukup buka tautannya. Untuk menjalankan notebook, siapkan berkas tahap yang diperlukan di dalam proyek.

| Kebutuhan | Lokasi relatif terhadap folder utama |
| --- | --- |
| Enam CSV sumber, pemisah tab | `01_dataset/raw/AngerData.csv`, `FearData.csv`, `JoyData.csv`, `LoveData.csv`, `NeutralData.csv`, dan `SadData.csv` |
| Hasil praproses dan pembagian | `01_dataset/clean_dataset.csv` dan `01_dataset/split/*_original.csv`. [Manifest](01_dataset/split/manifest.json) mencatat hash dan jumlah per kelas. |
| Model awal dan tokenizer | `06_model/backbone/indobertweet-base-uncased/` sesuai revisi di [konfigurasi Original](03_original/config.json) |
| Pasangan SMOTE | `04_smote/prepared/pairs.csv`. Bila belum tersedia, sel SMOTE menyusun pasangan dari train dan memeriksa hasilnya dengan [data audit](04_smote/prepared/data_audit.json). |
| Riwayat, metrik dan prediksi | `03_original/outputs/`, `04_smote/outputs/` dan `05_evaluation/outputs/run_01/` |
| Checkpoint terpilih | `06_model/Original/E12/run_01/` dan `06_model/Smote/E08/run_01/checkpoint-5220/` |
| Berkas eksperimen tambahan | `02_preparation/outputs/eda/`, `additional_experiments/outputs/` dan dua checkpoint seed tambahan di `06_model/Original/E12/` |

Pada salinan penelitian lengkap, pengaturan awal `run_01` membaca hasil tersimpan. Riwayat dapat mencantumkan alamat lama sebagai catatan asal. Kode mencari seluruh masukan melalui folder proyek saat ini. Skrip pemasangan lingkungan tidak melatih model atau menimpa hasil eksperimen.

**Mulai dari [E01 Original](03_original/notebook/E01_lr_1e-5_epoch_3.ipynb) dan [E01 SMOTE](04_smote/notebook/E01_lr_1e-5_epoch_3.ipynb)** untuk membandingkan alurnya. Buka [rekap validasi](05_evaluation/01_validation_comparison.ipynb) untuk langsung melihat hasil 24 eksperimen.

## Urutan membaca

| Tahap | Buka | Yang bisa diperiksa |
|---|---|---|
| 0 | [Cek GPU](02_preparation/00_cek_GPU.ipynb) | Kernel, versi library dan GPU untuk training |
| 1 | [Preprocessing](02_preparation/01_preprocessing.ipynb) | Enam CSV sumber di `01_dataset/raw`, 7.080 tweet, 84 duplikat, 6.996 baris bersih |
| 2 | [Pembagian data](02_preparation/02_data_splitting.ipynb) | Pembagian 70/15/15 dan distribusi pada Tabel 3.4 |
| 3 | [EDA](02_preparation/03_exploratory_data_analysis.ipynb) | Jumlah data tiap kelas, panjang token, dan kebutuhan SMOTE |
| 4 | [Original](03_original/notebook/) | E01–E12 memakai tweet train asli |
| 5 | [SMOTE](04_smote/notebook/) | E01–E12 memakai tambahan contoh sintetis pada train |
| 6 | [Validasi](05_evaluation/01_validation_comparison.ipynb) | Rekap satu tabel, riwayat tiap epoch, dan pilihan terbaik untuk masing-masing metode |
| 7 | [Evaluasi test](05_evaluation/02_test_evaluation.ipynb) | Akurasi, macro F1, F1 tiap kelas, dan confusion matrix |
| 8 | [Analisis kesalahan](05_evaluation/03_error_analysis.ipynb) | Perubahan prediksi untuk tweet yang sama, khususnya Neutral |
| 9 | [Website](07_local_website/README.md) | Jalankan [JALANKAN_WEB.cmd](07_local_website/JALANKAN_WEB.cmd) untuk mencoba E12 Original seed 42 epoch 8 |

Semua notebook mengimpor library dan membuka file sendiri. Setiap notebook bisa dibuka dengan kernel baru selama file data dan hasil tersedia. Jika berpindah eksperimen setelah training, matikan kernel lama supaya memori GPU kembali tersedia.

## Pembagian yang sama untuk kedua metode

`01_dataset/clean_dataset.csv` → [pembagian data](02_preparation/02_data_splitting.ipynb) → `01_dataset/split/`.

| Berkas bersama | Original | SMOTE |
|---|---:|---:|
| `train_original.csv` | 4.897 | 4.897 |
| Tambahan vektor saat training | 0 | 3.455 |
| Total contoh per epoch | 4.897 | 8.352 |
| `validation_original.csv` | 1.049 | 1.049 |
| `test_original.csv` | 1.050 | 1.050 |

Tahap pertama menyisihkan 30% data. Tahap kedua membaginya sama rata untuk validasi dan test. Karena 2.099 adalah bilangan ganjil, test mendapat satu tweet lebih banyak. Kedua tahap memakai stratifikasi berdasarkan label dan `random_state=42`.

Jika isi dan urutan data, prosedur, seed, dan implementasi pembagian sama, hasil pengacakan bisa diulang. Menyimpan satu split bersama lebih mudah diperiksa. Notebook training memeriksa sidik file SHA-256 kedua split yang dipakai. Dua file dengan jumlah baris sama belum tentu berisi tweet yang sama.

Setiap `row_id` muncul tepat satu kali. Audit mencatat tiga teks yang sama antara train dan validasi serta tiga antara train dan test setelah huruf dan spasi diseragamkan. Data uji historis pernah ditinjau selama pengembangan. Hasil uji diperlakukan sebagai evaluasi eksploratif.

## Contoh dari Bab III

- **Halaman 22–24.** Cari `row_id 1368` di bagian Dataset dan Tokenization. ID ini menandai tweet. Kode kelas Fear adalah 1. ID token menunjukkan potongan kata dalam kosakata model.
- **Halaman 26–27.** Di notebook SMOTE, lihat SMOTE pairs, Nearest neighbors, Pair check dan Interpolation. Contoh pasangan 1368 dan 1533 memakai α sekitar 0,681896.
- **Halaman 28–30.** Lihat Parameters, Training arguments, Epoch history dan Model selection. Kedua metode memakai 16 contoh per batch. Satu epoch mencakup 307 langkah untuk Original dan 522 untuk SMOTE.

`04_smote/prepared/pairs.csv` memuat nomor baris asal dan tetangga, kelas, dan α. Pencarian lima tetangga terdekat memakai keluaran pooler awal dari kelas yang sama. Daftar pasangan ini dipakai oleh semua eksperimen SMOTE. Jika file sudah tersedia, ekstraksi awal dan pencarian tetangga dilewati. Saat fine-tuning, `torch.lerp` mencampur dua vektor terkini di dalam model. Tidak ada tweet sintetis di validation atau test.

## Eksperimen

| ID | Learning rate | Epoch | Notebook |
|---|---:|---:|---|
| E01 | 1e-5 | 3 | [Original](03_original/notebook/E01_lr_1e-5_epoch_3.ipynb) · [SMOTE](04_smote/notebook/E01_lr_1e-5_epoch_3.ipynb) |
| E02 | 1e-5 | 5 | [Original](03_original/notebook/E02_lr_1e-5_epoch_5.ipynb) · [SMOTE](04_smote/notebook/E02_lr_1e-5_epoch_5.ipynb) |
| E03 | 1e-5 | 7 | [Original](03_original/notebook/E03_lr_1e-5_epoch_7.ipynb) · [SMOTE](04_smote/notebook/E03_lr_1e-5_epoch_7.ipynb) |
| E04 | 1e-5 | 10 | [Original](03_original/notebook/E04_lr_1e-5_epoch_10.ipynb) · [SMOTE](04_smote/notebook/E04_lr_1e-5_epoch_10.ipynb) |
| E05 | 2e-5 | 3 | [Original](03_original/notebook/E05_lr_2e-5_epoch_3.ipynb) · [SMOTE](04_smote/notebook/E05_lr_2e-5_epoch_3.ipynb) |
| E06 | 2e-5 | 5 | [Original](03_original/notebook/E06_lr_2e-5_epoch_5.ipynb) · [SMOTE](04_smote/notebook/E06_lr_2e-5_epoch_5.ipynb) |
| E07 | 2e-5 | 7 | [Original](03_original/notebook/E07_lr_2e-5_epoch_7.ipynb) · [SMOTE](04_smote/notebook/E07_lr_2e-5_epoch_7.ipynb) |
| E08 | 2e-5 | 10 | [Original](03_original/notebook/E08_lr_2e-5_epoch_10.ipynb) · [SMOTE](04_smote/notebook/E08_lr_2e-5_epoch_10.ipynb) |
| E09 | 3e-5 | 3 | [Original](03_original/notebook/E09_lr_3e-5_epoch_3.ipynb) · [SMOTE](04_smote/notebook/E09_lr_3e-5_epoch_3.ipynb) |
| E10 | 3e-5 | 5 | [Original](03_original/notebook/E10_lr_3e-5_epoch_5.ipynb) · [SMOTE](04_smote/notebook/E10_lr_3e-5_epoch_5.ipynb) |
| E11 | 3e-5 | 7 | [Original](03_original/notebook/E11_lr_3e-5_epoch_7.ipynb) · [SMOTE](04_smote/notebook/E11_lr_3e-5_epoch_7.ipynb) |
| E12 | 3e-5 | 10 | [Original](03_original/notebook/E12_lr_3e-5_epoch_10.ipynb) · [SMOTE](04_smote/notebook/E12_lr_3e-5_epoch_10.ipynb) |

## Membaca hasil

Berkas `config.json` di setiap metode merangkum rancangan. Parameter training ditulis langsung di setiap notebook. Buka bagian Parameters untuk melihat nilainya.

- `outputs/E01/run_01/training_history.csv` berisi perkembangan loss dan metrik validasi.
- `outputs/E01/run_01/validation_predictions.csv` berisi prediksi untuk setiap tweet validasi.
- `outputs/E01/run_01/results.json` berisi parameter dan skor checkpoint terpilih.
- [Tabel per epoch](05_evaluation/outputs/run_01/validation/validation_per_epoch.csv) memuat 150 baris untuk 24 eksperimen.
- [Tabel perbandingan test](05_evaluation/outputs/run_01/smote/test_comparison.csv) memuat hasil dua model pada data uji yang sama.

`run_01` adalah salinan hasil historis. Metadata aslinya tetap disimpan sebagai bukti sehingga beberapa alamat model dan nomor penyimpanan lama di JSON berbeda dari lokasi sekarang. Gunakan ID pada nama folder atau kolom ID di notebook. Pemetaan ID lama ada di `historical_ids` pada `03_original/config.json`. Hasil yang ditampilkan berasal dari prediksi tersimpan dan pemeriksaan ulang metrik, tanpa training baru.

| Metode | ID laporan | Epoch terbaik | Macro F1 validasi | Macro F1 uji |
|---|---|---:|---:|---:|
| Original | [E12](03_original/notebook/E12_lr_3e-5_epoch_10.ipynb) | 8 dari 10 | 81,28% | 78,53% |
| SMOTE | [E08](04_smote/notebook/E08_lr_2e-5_epoch_10.ipynb) | 10 dari 10 | 81,03% | 77,54% |

Pada salinan lokal, model awal dan checkpoint ada di [06_model](06_model/README.md). Untuk eksperimen utama, bobot yang tersedia adalah Original E12 dan SMOTE E08. Dua model E12 seed 43 dan 44 untuk perbandingan tambahan juga disalin. Website menggunakan hasil E12 seed 42 dari evaluasi utama.

## Training baru

1. Buka satu notebook E01–E12. Pakai GPU CUDA dan jalankan dari sel pertama. Untuk melihat hasil lama, tetap gunakan `RUN_TAG = "run_01"` dan `JALANKAN_TRAINING = False`.
2. Untuk training, atur `RUN_TAG = "run_02"` atau nama lain yang belum dipakai pada eksperimen tersebut. Ubah `JALANKAN_TRAINING = True`. Jalankan seluruh sel. Hasil dan bobot baru tersimpan terpisah dari `run_01`.
3. Untuk membandingkan kedua metode, selesaikan 12 konfigurasi per metode dengan nama run yang sama. Setiap run baru menyimpan checkpoint terbaiknya sendiri. Sediakan ruang untuk bobot dan folder kerja.
4. Gunakan nama run itu di ketiga notebook `05_evaluation`. Urutannya validasi, test, lalu analisis kesalahan. Di notebook test, aktifkan `JALANKAN_UJI_BARU` hanya setelah pilihan model tersimpan.

## Tambahan

[EDA lanjutan](additional_experiments/eda_lanjutan.ipynb) dan [perbandingan seed](additional_experiments/ensemble_E12.ipynb) terpisah dari eksperimen utama. Tabel dan gambar EDA lama tersedia di `02_preparation/outputs/eda/` pada salinan lengkap. Untuk menjalankan beberapa eksperimen secara bergantian, ada [skrip opsional](additional_experiments/run_serial.py). Setiap eksperimen memakai kernel tersendiri yang ditutup sebelum berpindah. Contoh perintah PowerShell untuk memeriksa daftar tanpa menjalankan training berikut ini.

```powershell
& '.\venv\Scripts\python.exe' .\additional_experiments\run_serial.py 04_smote run_02
```

Tambahkan `--latih` hanya jika ingin memulai training sungguhan. Notebook dapat digunakan tanpa skrip ini.
