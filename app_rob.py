"""
Aplikasi demo: Peringatan Dini Rob Pesisir Kendari.
Model ML (Logistic Regression) memprediksi tingkat siaga besok, lalu aturan IF-THEN dengan
certainty factor (aturan_cf.py) mengubahnya menjadi status dan rekomendasi tindakan.

Jalankan: streamlit run app_rob.py
Berkas yang dibutuhkan di folder yang sama: aturan_cf.py, ambang.json,
data_latih_2023_2025.csv, data_uji_2026.csv
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import aturan_cf as ac

BASE = Path(__file__).parent
KELAS = ["Normal", "Waspada", "Siaga"]
LABEL = {
    "muka_laut_maks": "Muka laut maks (m)",
    "muka_laut_rata": "Muka laut rata-rata (m)",
    "gelombang_maks": "Gelombang maks (m)",
    "hujan_total": "Hujan hari ini (mm)",
    "angin_maks": "Angin maks (km/jam)",
    "tekanan_rata": "Tekanan rata-rata (hPa)",
    "muka_laut_maks_lag1": "Muka laut maks kemarin (m)",
    "muka_laut_maks_lag2": "Muka laut maks 2 hari lalu (m)",
    "hujan_3hari": "Hujan 3 hari terakhir (mm)",
    "tekanan_selisih": "Selisih tekanan vs kemarin (hPa)",
}

st.set_page_config(page_title="Peringatan Dini Rob Kendari", layout="wide")


@st.cache_resource
def muat():
    """Latih Logistic Regression dari data latih 2023-2025 (cepat, hasilnya sama dengan skrip pelatihan)."""
    ambang = json.loads((BASE / "ambang.json").read_text())
    latih = pd.read_csv(BASE / "data_latih_2023_2025.csv", index_col=0, parse_dates=True)
    uji = pd.read_csv(BASE / "data_uji_2026.csv", index_col=0, parse_dates=True)
    fitur = ambang["fitur"]
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, class_weight="balanced"))
    model.fit(latih[fitur], latih["target"].astype(int))
    return ambang, uji, fitur, model


ambang, uji, FITUR, model = muat()

st.title("Peringatan Dini Rob Pesisir Kendari")
st.caption("Prototipe tugas UAS Kecerdasan Buatan. Bukan peringatan resmi; untuk informasi resmi "
           "rujuk BMKG dan BPBD. Data: Open-Meteo (CC BY 4.0), titik perairan dekat Teluk Kendari.")

# ---------- Panel samping: sumber data dan parameter aturan ----------
mode = st.sidebar.radio("Sumber data", ["Pilih tanggal (data uji 2026)", "Input manual"])
param = dict(ac.PARAM)
aturan = [dict(r) for r in ac.ATURAN]
with st.sidebar.expander("Ubah parameter aturan (untuk demo)"):
    param["hujan_tinggi"] = st.number_input("Hujan tinggi (mm/hari)", value=param["hujan_tinggi"], step=1.0)
    param["hujan_3hari_tinggi"] = st.number_input("Hujan 3 hari tinggi (mm)", value=param["hujan_3hari_tinggi"], step=1.0)
    param["gelombang_tinggi"] = st.number_input("Gelombang tinggi (m)", value=param["gelombang_tinggi"], step=0.05)
    param["tekanan_rendah"] = st.number_input("Tekanan rendah (hPa)", value=param["tekanan_rendah"], step=0.5)
    param["batas_siaga"] = st.number_input("Batas CF Siaga", 0.0, 1.0, param["batas_siaga"], 0.05)
    param["batas_waspada"] = st.number_input("Batas CF Waspada", 0.0, 1.0, param["batas_waspada"], 0.05)
    st.markdown("**CF tiap aturan**")
    for r in aturan:
        r["cf"] = st.number_input(f"CF {r['id']}", 0.0, 1.0, r["cf"], 0.05, key=f"cf_{r['id']}")

# ---------- Masukan kondisi hari ini ----------
asli = None
if mode.startswith("Pilih"):
    tgl = st.date_input("Tanggal hari ini (sistem memprediksi esok hari)",
                        value=uji.index[len(uji) // 2].date(),
                        min_value=uji.index.min().date(), max_value=uji.index.max().date())
    ts = pd.Timestamp(tgl)
    if ts not in uji.index:
        st.warning("Tanggal ini tidak punya data lengkap (data kosong atau baris dibuang). "
                   "Pilih tanggal lain.")
        st.stop()
    baris = uji.loc[ts]
    f = {k: float(baris[k]) for k in FITUR}
    asli = KELAS[int(baris["target"])]
else:
    st.subheader("Masukkan kondisi hari ini")
    contoh = uji.iloc[-1]
    kolom = st.columns(5)
    f = {}
    for i, k in enumerate(FITUR):
        f[k] = kolom[i % 5].number_input(LABEL[k], value=float(contoh[k]), format="%.3f", key=f"in_{k}")

# ---------- Prediksi model ML ----------
x = pd.DataFrame([f])[FITUR]
prob = model.predict_proba(x)[0]
assert list(model.classes_) == [0, 1, 2]
proba = dict(zip(KELAS, [float(v) for v in prob]))

# ---------- Penalaran berbasis aturan ----------
fakta = ac.bangun_fakta(f, proba, ambang, param)
turunan, jejak, iterasi = ac.jalankan(fakta, aturan)
status, cf, tindakan = ac.keputusan(turunan, param)

# ---------- Tampilan ----------
k1, k2, k3 = st.columns([1.2, 1, 1.2])
with k1:
    st.subheader("Kondisi hari ini")
    st.dataframe(pd.DataFrame({"Nilai": {LABEL[k]: round(v, 3) for k, v in f.items()}}))
with k2:
    st.subheader("Prediksi model (besok)")
    st.bar_chart(pd.DataFrame({"Probabilitas": proba}))
    st.caption("Model: Logistic Regression, dilatih pada data 2023-2025.")
with k3:
    st.subheader("Keputusan sistem")
    pesan = f"Status besok: **{status}** (CF {cf:.2f})"
    {"Siaga": st.error, "Waspada": st.warning, "Normal": st.success}[status](pesan)
    st.write(tindakan)
    if asli is not None:
        st.caption(f"Kondisi besok sebenarnya menurut data: {asli}")

st.subheader("Aturan yang aktif")
if jejak:
    st.dataframe(pd.DataFrame(jejak), hide_index=True)
    st.caption(f"Forward chaining selesai dalam {iterasi} iterasi. "
               "Fakta dasar: " + "; ".join(f"{ac.DESKRIPSI_FAKTA.get(k, k)} (CF {v:.2f})"
                                            for k, v in fakta.items()))
else:
    st.info("Tidak ada aturan yang aktif untuk kondisi ini.")
