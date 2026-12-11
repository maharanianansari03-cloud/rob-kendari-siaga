"""
Latih dan bandingkan dua model untuk memprediksi tingkat siaga rob BESOK di Kendari.
Pembagian data berdasarkan tahun:
  - Data latih: 2023, 2024, 2025
  - Data uji  : 2026 (tidak pernah dilihat model saat dilatih; dipakai untuk evaluasi dan demo)

Masukan : data_rob_kendari_harian.csv (hasil ambil_data_rob_kendari.py)
Keluaran: hasil_evaluasi.csv, confusion_matrix_*.csv, model_*.joblib, ambang.json,
          data_latih_2023_2025.csv, data_uji_2026.csv

Cara pakai: python latih_model_rob.py
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

NAMA_KELAS = ["Normal", "Waspada", "Siaga"]
PERSENTIL = (0.75, 0.95)          # ambang Waspada dan Siaga (ubah di sini jika perlu)
AKHIR_LATIH = "2025-12-31"        # data latih: sampai tanggal ini
AWAL_UJI = "2026-01-01"           # data uji: mulai tanggal ini

# 1) Baca data
df = pd.read_csv("data_rob_kendari_harian.csv", parse_dates=["tanggal"])
df = df.sort_values("tanggal").set_index("tanggal")
print("Baris awal:", len(df), "| baris tanpa data muka laut:", df["muka_laut_maks"].isna().sum())
print("Rentang tanggal:", df.index.min().date(), "sampai", df.index.max().date())

# 2) Fitur: kondisi hari ini dan hari-hari sebelumnya
fitur = df[["muka_laut_maks", "muka_laut_rata", "gelombang_maks",
            "hujan_total", "angin_maks", "tekanan_rata"]].copy()
fitur["muka_laut_maks_lag1"] = df["muka_laut_maks"].shift(1)
fitur["muka_laut_maks_lag2"] = df["muka_laut_maks"].shift(2)
fitur["hujan_3hari"] = df["hujan_total"].rolling(3).sum()
fitur["tekanan_selisih"] = df["tekanan_rata"].diff()

# 3) Label: kategori siaga BESOK. Ambang dihitung dari data LATIH (2023-2025) saja.
ambang_waspada, ambang_siaga = df.loc[:AKHIR_LATIH, "muka_laut_maks"].quantile(PERSENTIL)


def ke_kelas(x):
    if pd.isna(x):
        return np.nan
    return 2 if x >= ambang_siaga else (1 if x >= ambang_waspada else 0)


target = df["muka_laut_maks"].map(ke_kelas).shift(-1)  # kelas besok

data = fitur.join(target.rename("target")).dropna()
X, y = data.drop(columns="target"), data["target"].astype(int)

# 4) Pisahkan berdasarkan tahun. Baris 31 Des 2025 dibuang karena labelnya (kelas 1 Jan 2026)
#    berasal dari periode uji.
masuk_latih = X.index < pd.Timestamp(AKHIR_LATIH)
masuk_uji = X.index >= pd.Timestamp(AWAL_UJI)
X_lat, y_lat = X[masuk_latih], y[masuk_latih]
X_uji, y_uji = X[masuk_uji], y[masuk_uji]

print(f"Ambang (dari 2023-2025): Waspada >= {ambang_waspada:.3f} m, Siaga >= {ambang_siaga:.3f} m")
print(f"Data latih: {len(X_lat)} hari | per kelas {y_lat.value_counts().sort_index().to_dict()}")
print(f"Data uji  : {len(X_uji)} hari | per kelas {y_uji.value_counts().sort_index().to_dict()}")

with open("ambang.json", "w") as f:
    json.dump({"waspada": float(ambang_waspada), "siaga": float(ambang_siaga),
               "fitur": list(X.columns), "kelas": NAMA_KELAS}, f, indent=2)
X_lat.assign(target=y_lat).to_csv("data_latih_2023_2025.csv")
X_uji.assign(target=y_uji).to_csv("data_uji_2026.csv")


# 5) Dua model
def buat_model():
    return {
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
        ),
    }


def latih(model, nama, X_tr, y_tr):
    if nama == "Gradient Boosting":  # tangani kelas yang jarang
        model.fit(X_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
    else:
        model.fit(X_tr, y_tr)
    return model


def metrik(y_asli, y_pred):
    return {
        "akurasi": accuracy_score(y_asli, y_pred),
        "presisi_makro": precision_score(y_asli, y_pred, average="macro", zero_division=0),
        "recall_makro": recall_score(y_asli, y_pred, average="macro", zero_division=0),
        "f1_makro": f1_score(y_asli, y_pred, average="macro", zero_division=0),
        "recall_siaga": recall_score(y_asli, y_pred, labels=[2], average="macro", zero_division=0),
    }


# 6) Validasi silang berurutan waktu, hanya pada data latih (2023-2025)
tscv = TimeSeriesSplit(n_splits=5)
hasil = []
for nama in buat_model():
    skor = []
    for tr, va in tscv.split(X_lat):
        m = latih(buat_model()[nama], nama, X_lat.iloc[tr], y_lat.iloc[tr])
        skor.append(metrik(y_lat.iloc[va], m.predict(X_lat.iloc[va])))
    rata = pd.DataFrame(skor).mean().to_dict()
    hasil.append({"model": nama, "tahap": "validasi silang 2023-2025 (rata-rata 5 lipatan)", **rata})

# 7) Uji akhir pada data 2026. Model akhir untuk aplikasi juga hanya dilatih pada 2023-2025,
#    jadi data 2026 tetap benar-benar baru saat demo.
for nama in buat_model():
    m = latih(buat_model()[nama], nama, X_lat, y_lat)
    pred = m.predict(X_uji)
    hasil.append({"model": nama, "tahap": "uji akhir 2026", **metrik(y_uji, pred)})
    cm = pd.DataFrame(confusion_matrix(y_uji, pred, labels=[0, 1, 2]),
                      index=[f"asli_{k}" for k in NAMA_KELAS],
                      columns=[f"prediksi_{k}" for k in NAMA_KELAS])
    print(f"\n=== {nama}: confusion matrix (data uji 2026) ===\n{cm}")
    print(classification_report(y_uji, pred, labels=[0, 1, 2], target_names=NAMA_KELAS,
                                zero_division=0))
    cm.to_csv(f"confusion_matrix_{nama.replace(' ', '_')}.csv")
    joblib.dump(m, f"model_{nama.replace(' ', '_')}.joblib")

tabel = pd.DataFrame(hasil).round(3)
tabel.to_csv("hasil_evaluasi.csv", index=False)
print("\n=== Ringkasan evaluasi ===")
print(tabel.to_string(index=False))
print("\nTersimpan: hasil_evaluasi.csv, confusion_matrix_*.csv, model_*.joblib, ambang.json,")
print("           data_latih_2023_2025.csv, data_uji_2026.csv")
