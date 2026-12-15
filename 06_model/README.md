# Model lokal

| Kegunaan | Lokasi relatif terhadap folder ini |
| --- | --- |
| Backbone dan tokenizer IndoBERTweet | `backbone/indobertweet-base-uncased/` |
| Original E12, seed 42, epoch 8, termasuk model website | `Original/E12/run_01/` |
| SMOTE E08, seed 42, epoch 10 | `Smote/E08/run_01/checkpoint-5220/` |
| Analisis seed tambahan | `Original/E12/ensemble_seed43_01/` dan `Original/E12/ensemble_seed44_01/` |

Bobot model tetap ada di salinan lokal penelitian. [Konfigurasi Original](../03_original/config.json) mencatat revisi backbone. [Audit SMOTE](../04_smote/prepared/data_audit.json) memuat SHA-256 berkas model awal. Untuk inferensi website, simpan checkpoint terpilih lengkap dengan tokenizer, konfigurasi, dan `hashes.json`.

Untuk eksperimen baru, gunakan nama run baru. Notebook menyimpan checkpoint terbaik di subfolder metode dan ID eksperimen. Lokasi relatifnya tercantum dalam `results.json` untuk run itu.
