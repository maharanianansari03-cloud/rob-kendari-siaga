# Peringatan Dini Rob Pesisir Kendari

Peringatan Dini Rob Pesisir Kendari: Siaga Pasang Laut dengan Gradient Boosting, Logistic Regression, dan Forward Chaining Certainty Factor

## Tentang proyek

Sistem ini memprediksi **tingkat siaga rob esok hari** di pesisir Kendari (Normal, Waspada, Siaga) dari data harian tinggi muka laut dan cuaca. Sistem terdiri dari tiga bagian:

1. **Model pembelajaran mesin** (Gradient Boosting dan Logistic Regression) yang dibandingkan dengan baseline persistensi ("besok sama dengan hari ini").
2. **Penalaran berbasis aturan**: 10 aturan IF-THEN dengan forward chaining dan certainty factor (CF) yang menggabungkan keluaran model dengan kondisi hujan, gelombang, dan tekanan udara, lalu menghasilkan status dan rekomendasi tindakan.
3. **Aplikasi Streamlit** untuk mencoba sistem dan mengubah ambang serta nilai CF secara langsung.

Sistem ini adalah **prototipe akademik, bukan peringatan resmi**. Untuk informasi resmi rujuk BMKG dan BPBD.

## Hasil ringkas (data uji 2026)

| Model | Akurasi | Recall Siaga |
| --- | --- | --- |
| Baseline persistensi | 90,1% | 76,7% |
| Gradient Boosting | 92,5% | 70,0% |
| Logistic Regression | 92,5% | 83,3% |

Logistic Regression dipilih sebagai model utama aplikasi karena paling baik mengenali hari Siaga. Data uji hanya memuat 30 hari Siaga, sehingga selisih antarmodel perlu dibaca hati-hati. Penjelasan lengkap ada di paper.

## Struktur berkas

| Berkas | Fungsi |
| --- | --- |
| `ambil_data_rob_kendari.py` | Mengambil data harian dari Open-Meteo |
| `data_rob_kendari_harian.csv` | Data harian 2023 sampai Desember 2026 |
| `README_dataset.md` | Penjelasan dataset (sumber, kolom, lisensi, batasan) |
| `latih_model_rob.py` | Membentuk fitur dan label, melatih dan mengevaluasi dua model |
| `ambang.json`, `data_latih_2023_2025.csv`, `data_uji_2026.csv` | Keluaran pelatihan (ambang kelas dan pembagian data) |
| `hasil_evaluasi.csv`, `confusion_matrix_*.csv` | Hasil evaluasi |
| `hitung_baseline.py` | Menghitung baseline persistensi |
| `aturan_cf.py` | Aturan IF-THEN, forward chaining, dan certainty factor |
| `app_rob.py` | Aplikasi Streamlit |
| `Data_Rob_Rapi.ipynb` | Notebook Colab berisi alur pengolahan data, pemodelan, dan grafik |
| `requirements.txt` | Daftar pustaka Python |

## Cara menjalankan aplikasi

```
pip install -r requirements.txt
streamlit run app_rob.py
```

Aplikasi terbuka di browser pada `http://localhost:8501`. Pilih tanggal dari data uji 2026 atau masukkan kondisi secara manual. Panel samping "Ubah parameter aturan" dapat dipakai untuk mengubah ambang dan nilai CF.

## Mengulang pelatihan

Taruh `data_rob_kendari_harian.csv` dan `latih_model_rob.py` dalam satu folder, lalu jalankan:

```
python latih_model_rob.py
python hitung_baseline.py
```

Data dibagi berdasarkan waktu: latih 2023-2025 dan uji 2026. Ambang Waspada dan Siaga adalah persentil ke-75 dan ke-95 data latih. Model memakai `random_state=42`, sehingga hasilnya dapat diulang.

## Data dan batasan

- Sumber: [Open-Meteo](https://open-meteo.com) (Marine API dan Historical Weather API), lisensi CC BY 4.0. Rincian ada di `README_dataset.md`.
- Data berasal dari model, bukan sensor pasang surut lokal. Tinggi muka laut berasal dari model resolusi sekitar 8 km dan akurasinya di pesisir terbatas.
- Sebagai pembanding, rata-rata bulanan angin dan curah hujan Open-Meteo dibandingkan dengan data Stasiun Meteorologi Maritim Kendari (BMKG); polanya sejalan, tetapi jumlah hujan Open-Meteo cenderung lebih besar.
- Ambang kelas adalah persentil data latih, bukan ambang resmi BMKG, dan hasil belum divalidasi terhadap kejadian rob di lapangan.
