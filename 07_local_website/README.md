# Klasifikasi Emosi Menggunakan IndoBERTweet

Dashboard lokal untuk klasifikasi komentar Twitter berbahasa Indonesia. Model aktif adalah checkpoint **E12 data asli, seed 42, epoch 8**, dari eksperimen hyperparameter. Model memprediksi enam kelas emosi menggunakan skor softmax tertinggi.

## Menjalankan

Gunakan Python dari `venv` di folder utama. Jika belum tersedia, jalankan [SIAPKAN_ENV.cmd](../SIAPKAN_ENV.cmd). Pastikan checkpoint dan hasil evaluasi berada di proyek ini sesuai [daftar berkas lokal](../README.md#berkas-penelitian-lokal).

Klik dua kali [JALANKAN_WEB.cmd](JALANKAN_WEB.cmd). Browser membuka dashboard di komputer ini. Biarkan terminal terbuka selama menggunakan aplikasi. Tekan `Ctrl+C` di terminal untuk menghentikan server.

Dari terminal PowerShell di akar proyek, jalankan perintah berikut.

```powershell
& '.\venv\Scripts\python.exe' -B '.\07_local_website\app.py' --open
```

Server memakai alamat `127.0.0.1` dan memilih port yang tersedia mulai dari 8765. Alamat aktif tercetak di terminal. Opsi `--port 8766` memilih port tertentu. Inferensi menggunakan CPU secara bawaan. Gunakan `--device cuda` untuk GPU. Bobot dan tokenizer dimuat dari disk saat klasifikasi pertama.

## Input komentar

- **Tulis teks** memisahkan komentar ketika pengguna menekan Enter. Pergantian baris otomatis pada layar dan tanda baca tetap menjadi bagian dari komentar yang sama.
- **TXT** menerima satu komentar untuk setiap pemisah Enter.
- **CSV dan TSV** menerima satu kolom berisi komentar. Judul kolom opsional adalah `komentar`. File tanpa judul langsung dibaca mulai dari komentar pertama. Untuk CSV, apit komentar yang mengandung koma atau pergantian baris dengan tanda petik ganda.
- File dapat menggunakan UTF-8, UTF-8 dengan BOM, atau UTF-16 dengan BOM. Batas per pengiriman adalah 10.000 komentar, 5 MB per file, dan 4.000 karakter per komentar. Komentar yang terlalu panjang atau kosong setelah prapemrosesan ditandai **Dilewati**. Teks yang melampaui 96 token dipotong mengikuti konfigurasi checkpoint. Jumlah token tersedia pada rincian komentar yang dipotong.

## Hasil

Distribusi menampilkan jumlah dan persentase prediksi per emosi. Tabel memuat emosi terprediksi dan keyakinan model, yaitu skor softmax tertinggi. Urutkan berdasarkan keyakinan terendah untuk memilih komentar yang ingin ditinjau. Klik komentar untuk melihat skor keenam emosi dan selisih dua skor teratas dalam poin persentase. Skor ini belum dikalibrasi sebagai peluang prediksi benar.

Akurasi dan F1 penelitian tersedia pada tab **Evaluasi model**. Tab **Klasifikasi** menggunakan komentar yang dimasukkan pengguna.

**Unduh CSV** mengekspor seluruh baris beserta semua kolom sumber, label prediksi, enam skor, status, dan identitas checkpoint. Ekspor mencakup baris di semua halaman dan filter. Skor dalam CSV berskala 0 sampai 1. Teks yang berpotensi dibaca sebagai formula spreadsheet diberi awalan apostrof. Untuk mempertahankan format teks asli secara persis, gunakan **Unduh JSON**. Riwayat sesi menyimpan hingga 20 komentar terakhir di memori halaman. Input dan unggahan diproses di komputer lokal.

## Model dan evaluasi

| Konfigurasi model web | Nilai |
| --- | --- |
| Eksperimen dan seed training | E12, seed 42 |
| Seed pembagian data | 42 |
| Learning rate | 3e-5 |
| Epoch training / checkpoint terpilih | 10 / 8 |
| Macro F1 validasi | 81,28% pada 1.049 komentar |
| Akurasi / Macro F1 uji historis | 77,52% / 78,53% pada 1.050 komentar |
| F1 Netral uji historis | 72,97% |

Model tunggal berada di `06_model/Original/E12/run_01/`. Aplikasi mencocokkan SHA-256 bobot, konfigurasi, dan tokenizer dengan file `hashes.json` di folder model. Konfigurasi serta metrik validasi dibaca dari `03_original/outputs/E12/run_01/results.json`. Metrik uji dihitung dari kolom `prediction` pada `05_evaluation/outputs/run_01/original/test_predictions.csv`.

Tab **Evaluasi model** menampilkan hasil model web. Tabel konfigurasi E01–E12 pada tab yang sama menggunakan seed 42 sesuai grid asli dan SMOTE penuh dalam skripsi. Label seed dicantumkan pada masing-masing bagian.

## Pemeriksaan

Gunakan perintah berikut dari folder utama dengan lingkungan Python proyek yang sudah terpasang. Pengujian membuka server sementara, memeriksa kesesuaian inferensi dengan arsip seed 42, lalu menutup server.

```powershell
& '.\venv\Scripts\python.exe' -B '.\07_local_website\test_app.py'
```
