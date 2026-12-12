# Pernyataan Penggunaan AI

Proyek: Peringatan Dini Rob Pesisir Kendari (UAS Kecerdasan Buatan, EEA63032)
Penulis: Maharani Prita Anansari 
NIM: E1E125017
Kelas: D
Mata Kuliah: Kecerdasan Buatan

Penulis menggunakan asisten AI (Claude, Anthropic) selama pengerjaan proyek ini. Dokumen ini menjelaskan bagian mana yang dibantu AI dan bagian mana yang dikerjakan penulis, agar penilaian dapat dilakukan secara transparan.

## Alat yang digunakan

Claude (Anthropic), diakses melalui aplikasi Claude, untuk belajar, mencari ide, menulis draf kode dan naskah, serta membantu mencari referensi.

## Bagian yang dibantu AI

| Bagian | Bentuk bantuan |
| --- | --- |
| Judul dan rancangan sistem | Mengusulkan alternatif judul dan rancangan lima komponen (analisis masalah, model ML, AI klasik, etika dan SDGs, aplikasi) |
| Kode | Menulis draf awal skrip pengambilan data (`ambil_data_rob_kendari.py`), pelatihan dan evaluasi model (`latih_model_rob.py`), perhitungan baseline (`hitung_baseline.py`), aturan IF-THEN dengan forward chaining dan certainty factor (`aturan_cf.py`), aplikasi Streamlit (`app_rob.py`), dan notebook (`Data_Rob_Rapi.ipynb`) |
| Naskah | Menyusun draf awal teks paper dan membantu mencari referensi |
| Penjelasan | Menjelaskan konsep (persentil, validasi silang berurutan waktu, baseline, matriks konfusi, certainty factor) dan membantu menafsirkan hasil |

## Bagian yang dikerjakan penulis

- Menentukan topik, menyetujui judul dengan dosen, dan memilih sumber data.
- Mengunduh, memeriksa, dan mengunggah dataset (termasuk pemeriksaan keaslian data terhadap API Open-Meteo dan perbandingan dengan data Stasiun Meteorologi Maritim Kendari dari Data Online BMKG).
- Menjalankan seluruh kode dan notebook, memeriksa angka hasil terhadap keluaran program, dan mengelola repositori serta riwayat commit.
- Memeriksa dan menyunting naskah, serta memeriksa referensi sebelum dikumpulkan.
- Menyiapkan poster, presentasi, dan demo, serta menjawab pertanyaan tentang kode, model, dan aturan.

## Cara hasil AI diperiksa

- **Angka:** seluruh angka pada paper dicocokkan dengan keluaran program yang dijalankan penulis (`hasil_evaluasi.csv`, `confusion_matrix_*.csv`, dan notebook). Angka baseline dihitung ulang dengan `hitung_baseline.py` dan cocok dengan hasil di Colab.
- **Kode:** penulis menjalankan setiap skrip dan aplikasi, serta menguji aturan dengan masukan baru.
- **Data:** keaslian data diperiksa terhadap API Open-Meteo, dan sebagian variabel dibandingkan dengan data Stasiun Meteorologi Maritim Kendari (Data Online BMKG).
- **Referensi:** setiap referensi dibuka sendiri oleh penulis melalui DOI atau halaman penerbit, dan judul, penulis, tahun, serta volume dicocokkan dengan daftar pustaka. Referensi yang tidak dapat diverifikasi tidak dipakai.

## Tanggung jawab

Penulis bertanggung jawab atas seluruh isi proyek ini, termasuk kode, hasil, dan naskah. Seluruh angka pada paper berasal dari keluaran program yang dijalankan penulis pada data yang tersedia di repositori ini.
