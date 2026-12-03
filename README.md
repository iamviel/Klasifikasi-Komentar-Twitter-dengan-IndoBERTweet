# Klasifikasi Komentar Twitter dengan IndoBERTweet

Fine-tuning IndoBERTweet untuk mengenali Anger, Fear, Joy, Love, Neutral, dan Sad pada komentar Twitter berbahasa Indonesia. Penelitian membandingkan 12 kombinasi learning rate dan jumlah epoch pada data latih asli dan pada data latih yang diseimbangkan dengan SMOTE di ruang representasi. Pemilihan checkpoint menggunakan macro F1 validasi.

## Alur kode

| Langkah | Lokasi | Proses |
| --- | --- | --- |
| 1. Persiapan | [Cek GPU](persiapan/00_cek_GPU.ipynb) · [Preprocessing](persiapan/01_preprocessing.ipynb) | Baca enam file kelas dan hasilkan `dataset/clean_dataset.csv`. |
| 2. Split dan EDA | [Pembagian data](persiapan/pembagian_data.ipynb) · [Analisis data](persiapan/02_analisis_data.ipynb) | Buat split berstratifikasi 70/15/15 dengan seed 42. Kedua skenario memakai 4.897 tweet train, 1.049 validasi, dan 1.050 test yang sama. |
| 3. Eksperimen Original | [Notebook](Original/notebook/) · [Rancangan](Original/experiment_plan.json) | Fine-tuning pada data latih asli. Validasi dilakukan pada setiap akhir epoch. |
| 4. Eksperimen SMOTE | [Notebook](Smote/notebook/) · [Protokol](Smote/protocol.json) | Siapkan pasangan tweet sekelas, lalu interpolasi vektor untuk 3.455 contoh train tambahan. |
| 5. Evaluasi | [Rekap Original](Original/notebook/03_rancangan_dan_rekap.ipynb) · [Rekap perbandingan](analisis/perbandingan/notebook/13_rekap_validation.ipynb) · [Perbandingan test](analisis/perbandingan/notebook/14_evaluasi_test.ipynb) | Pilih konfigurasi melalui validasi. Gunakan test untuk mengukur dua model terpilih. |
| 6. Analisis tambahan | [Kesalahan Neutral](analisis/kesalahan_netral/05_analisis_kesalahan_neutral_E12.ipynb) · [Eksperimen lintas seed](analisis/tambahan_seed/06_ensemble_E12_tiga_seed.ipynb) | Telusuri prediksi per tweet dan perubahan kinerja pada kelas Neutral. |
| 7. Website lokal | [Panduan website](<local website/README.md>) | Klasifikasikan satu atau beberapa komentar melalui teks atau unggahan file. |

[Fungsi baca split](split.py), [urutan label dan hash](artefak.py), serta [pencatatan progres notebook](eksekusi_notebook.py) ada di root proyek. Kode [rekap lintas metode](analisis/perbandingan/rekap.py) membaca hasil Original dan SMOTE di folder masing-masing.

## Menjalankan di Windows

Buka terminal PowerShell dari akar repositori. Proyek menggunakan Python 3.13. Untuk fine-tuning, gunakan GPU NVIDIA yang sesuai dengan PyTorch CUDA 12.8 di requirements. Dashboard menggunakan CPU secara default.

```powershell
py -3.13 -m venv venv
& '.\venv\Scripts\python.exe' -m pip install -r requirements.txt
& '.\venv\Scripts\python.exe' -m ipykernel install --user --name indobert_tuning_gpu --display-name 'IndoBERTweet Tuning (RTX 2050)'
```

Di VS Code pilih kernel **IndoBERTweet Tuning (RTX 2050)**. Kamu juga dapat membuka Jupyter dari [BUKA_NOTEBOOK.ps1](BUKA_NOTEBOOK.ps1).

## Berkas penelitian

GitHub menyimpan kode, notebook, rancangan eksperimen, dan manifest split. Siapkan data, hasil run, dan bobot dari salinan penelitian lokal sebelum membuka sel yang memerlukannya.

| Berkas yang diperlukan | Lokasi di proyek |
| --- | --- |
| Enam file kelas untuk preprocessing | `dataset/AngerData.csv`, `FearData.csv`, `JoyData.csv`, `LoveData.csv`, `NeutralData.csv`, dan `SadData.csv` di folder `dataset/`. Format sumbernya dipisahkan tab. |
| Dataset bersih dan tiga split | `dataset/clean_dataset.csv` serta `train_original.csv`, `validation_original.csv`, dan `test_original.csv` di `dataset/split/`. [Manifest split](dataset/split/manifest.json) memuat SHA-256 setiap CSV. |
| Backbone untuk training baru | `model/backbone/indobertweet-base-uncased/`. Model awalnya `indolem/indobertweet-base-uncased`. Revisi dan hash bobot serta tokenizer tercatat di [protokol SMOTE](Smote/protocol.json). |
| Manifest pasangan SMOTE lokal | `Smote/prepared/pairs.csv` dan `Smote/prepared/data_audit.json`. Untuk persiapan pertama, jalankan kernel GPU atau perintah `python -m Smote prepare` sesuai [panduan SMOTE](Smote/README.md). |
| Hasil training dan evaluasi historis | `Original/outputs/`, `Smote/outputs/`, `analisis/perbandingan/run_01/`, dan `analisis/tambahan_seed/outputs/run_01/`. Salin hasil dengan struktur run yang sama. |
| Model untuk website dan evaluasi | `model/Original/E12/run_01/` untuk website dan model Original terpilih. Checkpoint SMOTE terpilih berada di `model/Smote/E08/run_01/`. |

Jika kamu punya CSV sumber, jalankan preprocessing lalu notebook pembagian data. Pembagian data memeriksa hash sebelum menulis split. Siapkan backbone lokal sebelum fine-tuning. Tiga file acuan, yaitu rancangan Original, protokol SMOTE, dan manifest split, dipakai untuk mencocokkan identitas hasil penelitian.

Untuk menampilkan hasil skripsi yang sudah disalin, gunakan `RUN_TAG = "run_01"` dan `JALANKAN_TRAINING = False`. Untuk melatih ulang di proyek yang sudah berisi hasil historis, pilih tag baru dan aktifkan `JALANKAN_TRAINING`. Setiap run menulis `training_history.csv`, prediksi validasi, dan `results.json`.

Setelah bobot dan hasil lokal tersedia, buka website dengan [JALANKAN_WEB.cmd](<local website/JALANKAN_WEB.cmd>). Dashboard menggunakan checkpoint **Original E12, seed 42, epoch 8**.

## Indeks E01–E12

Kolom terakhir menunjukkan ID pada metadata historis Original. Folder eksperimen mengikuti ID pada kolom pertama.

| ID laporan | Learning rate | Epoch | Notebook | ID historis Original |
| --- | ---: | ---: | --- | --- |
| E01 | 1e-5 | 3 | [Original](Original/notebook/E01_lr_1e-5_epoch_3.ipynb) · [SMOTE](Smote/notebook/E01_lr_1e-5_epoch_3.ipynb) | E01 |
| E02 | 1e-5 | 5 | [Original](Original/notebook/E02_lr_1e-5_epoch_5.ipynb) · [SMOTE](Smote/notebook/E02_lr_1e-5_epoch_5.ipynb) | E02 |
| E03 | 1e-5 | 7 | [Original](Original/notebook/E03_lr_1e-5_epoch_7.ipynb) · [SMOTE](Smote/notebook/E03_lr_1e-5_epoch_7.ipynb) | E03 |
| E04 | 1e-5 | 10 | [Original](Original/notebook/E04_lr_1e-5_epoch_10.ipynb) · [SMOTE](Smote/notebook/E04_lr_1e-5_epoch_10.ipynb) | E10 |
| E05 | 2e-5 | 3 | [Original](Original/notebook/E05_lr_2e-5_epoch_3.ipynb) · [SMOTE](Smote/notebook/E05_lr_2e-5_epoch_3.ipynb) | E04 |
| E06 | 2e-5 | 5 | [Original](Original/notebook/E06_lr_2e-5_epoch_5.ipynb) · [SMOTE](Smote/notebook/E06_lr_2e-5_epoch_5.ipynb) | E05 |
| E07 | 2e-5 | 7 | [Original](Original/notebook/E07_lr_2e-5_epoch_7.ipynb) · [SMOTE](Smote/notebook/E07_lr_2e-5_epoch_7.ipynb) | E06 |
| E08 | 2e-5 | 10 | [Original](Original/notebook/E08_lr_2e-5_epoch_10.ipynb) · [SMOTE](Smote/notebook/E08_lr_2e-5_epoch_10.ipynb) | E11 |
| E09 | 3e-5 | 3 | [Original](Original/notebook/E09_lr_3e-5_epoch_3.ipynb) · [SMOTE](Smote/notebook/E09_lr_3e-5_epoch_3.ipynb) | E07 |
| E10 | 3e-5 | 5 | [Original](Original/notebook/E10_lr_3e-5_epoch_5.ipynb) · [SMOTE](Smote/notebook/E10_lr_3e-5_epoch_5.ipynb) | E08 |
| E11 | 3e-5 | 7 | [Original](Original/notebook/E11_lr_3e-5_epoch_7.ipynb) · [SMOTE](Smote/notebook/E11_lr_3e-5_epoch_7.ipynb) | E09 |
| E12 | 3e-5 | 10 | [Original](Original/notebook/E12_lr_3e-5_epoch_10.ipynb) · [SMOTE](Smote/notebook/E12_lr_3e-5_epoch_10.ipynb) | E12 |
