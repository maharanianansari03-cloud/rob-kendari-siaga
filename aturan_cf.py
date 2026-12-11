"""
Komponen AI klasik: penalaran berbasis aturan (IF-THEN) dengan forward chaining
dan certainty factor (CF), untuk peringatan dini rob pesisir Kendari.

Alur singkat:
1. Fakta dasar dibentuk dari kondisi hari ini dan probabilitas keluaran model ML
   (probabilitas model dipakai sebagai CF awal fakta prediksi).
2. Aturan dijalankan berulang (forward chaining): kesimpulan satu aturan dapat menjadi
   premis aturan lain, sampai tidak ada CF yang berubah.
3. CF premis = nilai terkecil dari CF semua premis (konjungsi).
   CF hasil aturan = CF aturan x CF premis.
   Beberapa aturan dengan kesimpulan sama digabung: CF = CF1 + CF2 x (1 - CF1).
4. Keputusan akhir (Normal / Waspada / Siaga) dibaca dari CF kesimpulan level_*.

Semua ambang dan CF di bawah ini dapat diubah (dan diubah juga lewat panel samping aplikasi).
Ambang cuaca adalah ambang lokal untuk prototipe; jelaskan dasar pemilihannya di paper.
"""

PARAM = {
    "hujan_tinggi": 20.0,         # mm/hari (kategori hujan sedang ke atas; verifikasi acuan BMKG di paper)
    "hujan_3hari_tinggi": 50.0,   # mm per 3 hari berturut-turut
    "gelombang_tinggi": 0.8,      # m (relatif terhadap data lokal; maksimum data sekitar 1,1 m)
    "tekanan_rendah": 1008.0,     # hPa (relatif terhadap rata-rata lokal sekitar 1010 hPa)
    "cf_minimum_model": 0.20,     # probabilitas model di bawah ini tidak dianggap fakta
    "batas_siaga": 0.50,          # CF level_siaga minimal untuk status Siaga
    "batas_waspada": 0.40,        # CF level_waspada (atau siaga) minimal untuk status Waspada
}

ATURAN = [
    {"id": "R1", "jika": ["prediksi_siaga"], "maka": "level_siaga", "cf": 0.90,
     "alasan": "Model memprediksi tingkat Siaga untuk besok"},
    {"id": "R2", "jika": ["prediksi_waspada"], "maka": "level_waspada", "cf": 0.80,
     "alasan": "Model memprediksi tingkat Waspada untuk besok"},
    {"id": "R3", "jika": ["muka_laut_siaga_hari_ini", "tren_naik"], "maka": "level_siaga", "cf": 0.70,
     "alasan": "Muka laut sudah di ambang Siaga dan masih naik"},
    {"id": "R4", "jika": ["muka_laut_waspada_hari_ini", "hujan_tinggi"], "maka": "level_siaga", "cf": 0.75,
     "alasan": "Muka laut tinggi bersamaan dengan hujan, genangan sulit surut"},
    {"id": "R5", "jika": ["muka_laut_waspada_hari_ini", "gelombang_tinggi"], "maka": "level_siaga", "cf": 0.60,
     "alasan": "Muka laut tinggi bersamaan dengan gelombang tinggi"},
    {"id": "R6", "jika": ["muka_laut_waspada_hari_ini", "tekanan_rendah"], "maka": "level_waspada", "cf": 0.55,
     "alasan": "Muka laut tinggi dan tekanan udara rendah"},
    {"id": "R7", "jika": ["hujan_akumulatif_tinggi"], "maka": "drainase_jenuh", "cf": 0.70,
     "alasan": "Hujan tiga hari terakhir tinggi, drainase diduga jenuh"},
    {"id": "R8", "jika": ["drainase_jenuh", "level_waspada"], "maka": "level_siaga", "cf": 0.65,
     "alasan": "Drainase jenuh memperburuk status Waspada (aturan berantai)"},
    {"id": "R9", "jika": ["level_siaga"], "maka": "tindakan_siaga", "cf": 0.95,
     "alasan": "Status Siaga memicu rekomendasi tindakan Siaga"},
    {"id": "R10", "jika": ["level_waspada"], "maka": "tindakan_waspada", "cf": 0.90,
     "alasan": "Status Waspada memicu rekomendasi tindakan Waspada"},
]

DESKRIPSI_FAKTA = {
    "prediksi_siaga": "Model memprediksi Siaga besok",
    "prediksi_waspada": "Model memprediksi Waspada besok",
    "muka_laut_siaga_hari_ini": "Muka laut hari ini di ambang Siaga",
    "muka_laut_waspada_hari_ini": "Muka laut hari ini di ambang Waspada",
    "tren_naik": "Muka laut naik dibanding kemarin",
    "hujan_tinggi": "Hujan hari ini tinggi",
    "hujan_akumulatif_tinggi": "Hujan tiga hari terakhir tinggi",
    "gelombang_tinggi": "Gelombang tinggi",
    "tekanan_rendah": "Tekanan udara rendah",
}

TINDAKAN = {
    "Siaga": ("Siaga rob. Warga kawasan pesisir rendah disarankan mengamankan barang dan dokumen "
              "ke tempat yang lebih tinggi, menyiapkan kendaraan, serta memantau informasi BMKG "
              "dan kelurahan. Petugas disarankan menyiagakan pompa dan jalur evakuasi."),
    "Waspada": ("Waspada rob. Pantau tinggi muka laut dan informasi BMKG, hindari memarkir kendaraan "
                "di tepi pantai, dan siapkan barang yang mudah dipindahkan."),
    "Normal": "Kondisi normal. Tidak ada peringatan; tetap pantau informasi resmi BMKG.",
}


def bangun_fakta(f, proba, ambang, param=PARAM):
    """Ubah kondisi hari ini dan probabilitas model menjadi fakta dengan CF."""
    fakta = {}
    if proba["Siaga"] >= param["cf_minimum_model"]:
        fakta["prediksi_siaga"] = proba["Siaga"]
    if proba["Waspada"] >= param["cf_minimum_model"]:
        fakta["prediksi_waspada"] = proba["Waspada"]
    if f["muka_laut_maks"] >= ambang["siaga"]:
        fakta["muka_laut_siaga_hari_ini"] = 1.0
    if f["muka_laut_maks"] >= ambang["waspada"]:
        fakta["muka_laut_waspada_hari_ini"] = 1.0
    if f["muka_laut_maks"] > f["muka_laut_maks_lag1"]:
        fakta["tren_naik"] = 1.0
    if f["hujan_total"] >= param["hujan_tinggi"]:
        fakta["hujan_tinggi"] = 1.0
    if f["hujan_3hari"] >= param["hujan_3hari_tinggi"]:
        fakta["hujan_akumulatif_tinggi"] = 1.0
    if f["gelombang_maks"] >= param["gelombang_tinggi"]:
        fakta["gelombang_tinggi"] = 1.0
    if f["tekanan_rata"] <= param["tekanan_rendah"]:
        fakta["tekanan_rendah"] = 1.0
    return fakta


def gabung_cf(a, b):
    """Gabungkan dua CF positif untuk kesimpulan yang sama."""
    return a + b * (1 - a)


def jalankan(fakta_dasar, aturan=ATURAN, maks_iterasi=10):
    """Forward chaining: ulangi penerapan aturan sampai CF kesimpulan tidak berubah.

    Mengembalikan (kesimpulan_dengan_cf, jejak_aturan_aktif, jumlah_iterasi).
    """
    turunan, jejak = {}, []
    iterasi = 0
    for iterasi in range(1, maks_iterasi + 1):
        semua = {**fakta_dasar, **turunan}
        baru, jejak_iter = {}, []
        for r in aturan:
            if all(k in semua for k in r["jika"]):
                cf_premis = min(semua[k] for k in r["jika"])
                cf_hasil = r["cf"] * cf_premis
                baru[r["maka"]] = gabung_cf(baru.get(r["maka"], 0.0), cf_hasil)
                jejak_iter.append({"aturan": r["id"], "jika": " DAN ".join(r["jika"]),
                                   "maka": r["maka"], "cf_aturan": r["cf"],
                                   "cf_premis": round(cf_premis, 3),
                                   "cf_hasil": round(cf_hasil, 3), "alasan": r["alasan"]})
        berubah = (set(baru) != set(turunan)
                   or any(abs(baru[k] - turunan[k]) > 1e-9 for k in baru))
        turunan, jejak = baru, jejak_iter
        if not berubah:
            break
    return turunan, jejak, iterasi


def keputusan(turunan, param=PARAM):
    """Baca status akhir dari CF level_siaga dan level_waspada.

    Mengembalikan (status, cf, teks_tindakan). Untuk status Normal, CF = 1 - CF peringatan tertinggi.
    """
    s = turunan.get("level_siaga", 0.0)
    w = turunan.get("level_waspada", 0.0)
    if s >= param["batas_siaga"]:
        return "Siaga", s, TINDAKAN["Siaga"]
    if max(s, w) >= param["batas_waspada"]:
        return "Waspada", max(s, w), TINDAKAN["Waspada"]
    return "Normal", 1 - max(s, w), TINDAKAN["Normal"]
