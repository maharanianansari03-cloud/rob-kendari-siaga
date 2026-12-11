# Dataset: Peringatan Dini Rob Pesisir Kendari

Judul: Peringatan Dini Rob Pesisir Kendari: Siaga Pasang Laut dengan Gradient Boosting, Logistic Regression, dan Forward Chaining Certainty Factor

## Isi folder

| Berkas | Keterangan |
| --- | --- |
| data_rob_kendari_harian.csv | Data harian hasil pengambilan dan ringkasan data per jam |
| README_dataset.md | Dokumen ini |

## Sumber dan lisensi

- Open-Meteo Marine Weather API (tinggi muka laut dan gelombang): https://open-meteo.com/en/docs/marine-weather-api
- Open-Meteo Historical Weather API (hujan, angin, tekanan udara; berbasis reanalisis ERA5): https://open-meteo.com/en/docs/historical-weather-api
- Lisensi: Attribution 4.0 International (CC BY 4.0). Sumber wajib dicantumkan: Open-Meteo.com.
- Tanggal pengambilan: 9 Desember 2026.

## Cakupan

- Lokasi: satu titik perairan dekat Teluk Kendari (lintang -3,98; bujur 122,58). Titik ini dipilih otomatis oleh skrip dari empat titik kandidat karena data tinggi muka lautnya terisi paling lengkap (99%).
- Periode: 1 Januari 2023 sampai 2 Desember 2026.
- Jumlah baris: 1432 (satu baris per hari).
- Zona waktu: Asia/Makassar (WITA).

## Kolom

| Kolom | Keterangan | Satuan |
| --- | --- | --- |
| tanggal | Tanggal (WITA) | - |
| muka_laut_maks | Tinggi muka laut maksimum harian | m |
| muka_laut_rata | Tinggi muka laut rata-rata harian | m |
| muka_laut_min | Tinggi muka laut minimum harian | m |
| gelombang_maks | Tinggi gelombang maksimum harian | m |
| hujan_total | Curah hujan total harian | mm |
| angin_maks | Kecepatan angin 10 m maksimum harian | km/jam (satuan bawaan API) |
| tekanan_rata | Tekanan udara permukaan laut rata-rata harian | hPa |

## Batasan data

- Tinggi muka laut berasal dari data model, bukan alat ukur pasang surut lokal. Dokumentasi Open-Meteo menyebut akurasinya terbatas di wilayah pesisir.
- Resolusi data laut kasar dibanding lebar Teluk Kendari, sehingga titik data mewakili perairan sekitar, bukan satu permukiman tertentu.
- Data tidak memuat data pribadi.
- Label tingkat siaga tidak ada di berkas ini. Label dibuat pada tahap pemodelan dari ambang persentil tinggi muka laut.
- Sebanyak 16 dari 1432 hari tidak memiliki nilai tinggi muka laut (data kosong dari sumber); baris tersebut tidak diisi dan dikeluarkan saat pemodelan.