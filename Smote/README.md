# Eksperimen SMOTE IndoBERTweet

Rangkaian E01–E12 ini menguji penyeimbangan kelas pada train dengan SMOTE di ruang representasi IndoBERTweet.

## Data dan rancangan

Split memakai baris dan urutan yang sama dengan E01–E12 original. Hash 36 CSV split original diverifikasi saat menyusun protokol. Sumber dan pengaturan tercatat di [protocol.json](protocol.json).

| Label | Train asli | Sintetis | Train setelah SMOTE |
| --- | ---: | ---: | ---: |
| Anger | 783 | 609 | 1.392 |
| Fear | 631 | 761 | 1.392 |
| Joy | 875 | 517 | 1.392 |
| Love | 526 | 866 | 1.392 |
| Neutral | 1.392 | 0 | 1.392 |
| Sad | 690 | 702 | 1.392 |
| **Total** | **4.897** | **3.455** | **8.352** |

Validation memakai 1.049 baris asli dan test memakai 1.050 baris asli. Pencarian tetangga dan pembuatan pasangan hanya menggunakan train. Distribusi asli pada evaluasi membantu mengukur performa model dalam kondisi kelas yang masih tidak seimbang. [Pedoman resampling dan data leakage](https://imbalanced-learn.org/stable/common_pitfalls.html)

1. IndoBERTweet pralatih lokal menghasilkan vektor `pooler_output` untuk tiap teks train dengan batas 96 token. Ekstraksi awal berjalan dalam mode evaluasi.
2. Untuk lima kelas di bawah Neutral, pilih baris train dan salah satu dari lima tetangga Euclidean terdekat berlabel sama. Bobot `α` diambil dari distribusi uniform pada `[0, 1)`. Seed 42 mengunci pilihan untuk 12 eksperimen. Formula SMOTE menghasilkan titik pada ruas antara dua vektor. [Chawla dkk., 2002](https://www.jair.org/index.php/jair/article/view/10302)
3. Saat fine-tuning, kedua teks dalam pasangan melewati encoder yang sedang dilatih. Vektor sintetis `h_s = h_a + α(h_b − h_a)` diteruskan ke dropout dan classifier dengan label kelas kedua sumber. Pasangan serta bobot tetap, sedangkan representasinya ikut berubah bersama bobot encoder. Ini adaptasi SMOTE ke representasi internal model teks. Interpolasi diterapkan pada vektor kontinu sebelum classifier. [Verma dkk., 2019, tentang interpolasi representasi internal](https://proceedings.mlr.press/v97/verma19a.html)

Manifest pasangan menyimpan indeks dan row ID kedua sumber, label, serta `alpha`. Audit mencatat distribusi kelas dan hash sumber. Persiapan di RTX 2050 menghasilkan 3.455 pasangan yang telah diperiksa asal dan labelnya. Manifest ini dipakai bersama oleh semua run. Lokasi file lokalnya adalah `prepared/pairs.csv` dan `prepared/data_audit.json`.

Grid mengikuti urutan notebook original. `baseline_storage_id` pada protokol memetakan ID laporan ke ID training yang tercatat pada metadata Original. Folder hasil kedua metode memakai ID laporan yang sama.

| Learning rate | 3 epoch | 5 epoch | 7 epoch | 10 epoch |
| --- | --- | --- | --- | --- |
| `1e-5` | E01 | E02 | E03 | E04 |
| `2e-5` | E05 | E06 | E07 | E08 |
| `3e-5` | E09 | E10 | E11 | E12 |

Setiap run memulai fine-tuning dari backbone pralatih lokal. Batch berisi 16 contoh untuk loss, dengan jumlah teks sumber yang dapat lebih besar ketika batch memuat pasangan sintetis. Pengaturan optimizer, learning rate, jumlah epoch, seed, dan scheduler mengikuti percobaan original. Satu epoch SMOTE meliputi 522 langkah optimizer dibanding 307 langkah pada data original. Perbandingan mengukur dampak protokol SMOTE pada jumlah epoch yang sama, termasuk tambahan langkah dan paparan data.

## Training

### SMOTE penuh E01–E12

Gunakan kernel **IndoBERTweet Tuning (RTX 2050)**. Buka [E01 SMOTE](notebook/E01_lr_1e-5_epoch_3.ipynb) atau konfigurasi E02–E12. Di setiap notebook terdapat pemilihan tetangga, pemeriksaan jadwal pasangan, tabel distribusi train, interpolasi representasi, validasi, dan penyimpanan checkpoint. Run All menampilkan hasil tersimpan. Untuk melatih konfigurasi dengan tag baru, aktifkan JALANKAN_TRAINING atau gunakan antrian berikut. Perintah PowerShell dari akar proyek.

```powershell
& '.\venv\Scripts\python.exe' -B -m Smote prepare
& '.\venv\Scripts\python.exe' -B -u -m Smote.run_serial
& '.\venv\Scripts\python.exe' -B -m Smote summary
```

Antrian membaca hasil run selesai, menjalankan eksperimen berikutnya, dan menutup kernel sebelum berpindah. Setiap epoch menampilkan validation accuracy, macro F1, dan F1 Neutral di terminal. `training_history.csv` diperbarui selama training.

Checkpoint berada di `model/Smote/<ID>/<run>/` dari akar proyek. Folder run menyimpan konfigurasi, metrik, prediksi, dan riwayat validation. Bobot SMOTE yang disimpan adalah pemenang sementara berdasarkan macro F1 validation. Jika skor sama, ID lebih awal dipilih. `weights_pruned.json` mencatat hash bobot yang dikeluarkan.

[Rekap validation](../analisis/perbandingan/notebook/13_rekap_validation.ipynb) membaca hasil tersimpan dan menampilkan dua konfigurasi pilihan. Tabel laporan historis dibaca dari `analisis/perbandingan/run_01/` ketika tersedia di komputer. Gunakan `python -m Smote summary` untuk melihat rekap melalui terminal. [Notebook uji](../analisis/perbandingan/notebook/14_evaluasi_test.ipynb) membaca perbandingan uji tersimpan dan menampilkan perubahan prediksi per teks. Untuk run baru, aktifkan JALANKAN_UJI_BARU setelah 12 konfigurasi selesai dan model pilihan validasi siap. Bila skor sama, ID eksperimen lebih awal dipilih. Evaluasi test membandingkan model SMOTE terpilih dengan hasil test E12 original. Rekap mencakup macro F1, F1 Neutral, precision dan recall Neutral, serta jumlah kesalahan Neutral ke emosi dan sebaliknya.

Test memakai split historis yang pernah digunakan pada evaluasi sebelumnya. Audit mencatat tiga kelompok teks identik antara train dan validation serta tiga antara train dan test. Interpretasikan hasil sebagai evaluasi eksploratif pada split tersebut. Manfaat SMOTE untuk Neutral ditentukan dari metrik hasil training dan evaluasi.
