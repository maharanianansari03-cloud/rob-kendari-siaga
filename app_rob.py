"""
Aplikasi: Peringatan Dini Rob Pesisir Kendari.
1. Analisis masalah   -> tab "Masalah dan data"
2. Model ML           -> tab "Evaluasi model" (Gradient Boosting vs Logistic Regression vs baseline)
3. AI klasik          -> tab "Demo prediksi" dan "Aturan dan CF" (IF-THEN, forward chaining, CF)
4. Etika dan SDGs     -> tab "Etika dan SDGs"
5. Aplikasi sederhana -> halaman ini
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import aturan_cf as ac

BASE = Path(__file__).parent
KELAS = ["Normal", "Waspada", "Siaga"]
WARNA = {"Normal": "46,158,107", "Waspada": "224,161,0", "Siaga": "214,69,69"}  # rgb
NAMA = "Maharani Prita Anansari"
NIM = "E1E125017"
REPO = "https://github.com/maharanianansari03-cloud/rob-kendari-siaga"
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

st.set_page_config(page_title="Peringatan Dini Rob Kendari", page_icon="🌊", layout="wide")

st.markdown(
    """
<style>
.kartu{border-radius:14px;padding:18px 20px;margin-bottom:8px;border:1px solid rgba(128,128,128,.25);
       background:rgba(128,128,128,.07)}
.kartu h4{margin:0 0 6px 0;font-size:1.05rem}
.kartu p{margin:0;opacity:.9}
.angka{font-size:2.2rem;font-weight:800;line-height:1.1}
.kecil{opacity:.75;font-size:.9rem}
.status{border-radius:16px;padding:22px 26px;border:2px solid;margin-bottom:10px}
.status .judul{font-size:.95rem;opacity:.85}
.status .nilai{font-size:2.6rem;font-weight:800;line-height:1.15}
.hero{border-radius:18px;padding:26px 30px;margin-bottom:14px;
      background:linear-gradient(120deg,rgba(27,138,143,.35),rgba(11,60,93,.35));
      border:1px solid rgba(27,138,143,.5)}
.hero h1{margin:0 0 6px 0;font-size:2.3rem}
.hero p{margin:0;opacity:.92;font-size:1.05rem}
</style>
""",
    unsafe_allow_html=True,
)


def kartu(judul, isi, rgb="128,128,128"):
    st.markdown(
        f'<div class="kartu" style="border-left:6px solid rgb({rgb});">'
        f"<h4>{judul}</h4><p>{isi}</p></div>",
        unsafe_allow_html=True,
    )


def kotak_angka(angka, ket):
    st.markdown(
        f'<div class="kartu"><div class="angka">{angka}</div>'
        f'<div class="kecil">{ket}</div></div>',
        unsafe_allow_html=True,
    )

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
    return ambang, latih, uji, fitur, model

def baca_csv(nama, **kw):
    p = BASE / nama
    return pd.read_csv(p, **kw) if p.exists() else None

ambang, latih, uji, FITUR, model = muat()
persen = lambda v: f"{v * 100:.1f}%".replace(".", ",")

# ---------- Baseline persistensi: kelas besok = kelas hari ini (dihitung langsung dari data uji) ----------
def ke_kelas(x):
    return 2 if x >= ambang["siaga"] else (1 if x >= ambang["waspada"] else 0)

y_uji = uji["target"].astype(int)
pred_base = uji["muka_laut_maks"].map(ke_kelas)
baseline = {
    "akurasi": accuracy_score(y_uji, pred_base),
    "presisi_makro": precision_score(y_uji, pred_base, average="macro", zero_division=0),
    "recall_makro": recall_score(y_uji, pred_base, average="macro", zero_division=0),
    "f1_makro": f1_score(y_uji, pred_base, average="macro", zero_division=0),
    "recall_siaga": recall_score(y_uji, pred_base, labels=[2], average="macro", zero_division=0),
}

# ---------- Panel samping ----------
st.sidebar.markdown(f"### Peringatan Dini Rob Kendari\n**{NAMA}**  \nNIM {NIM}  \nTeknik Informatika, Universitas Halu Oleo  \nKecerdasan Buatan")
st.sidebar.markdown(f"[Kode dan data di GitHub]({REPO})")
st.sidebar.divider()
mode = st.sidebar.radio("Sumber data demo", ["Pilih tanggal (data uji 2026)", "Input manual"])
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

# ---------- Judul ----------
st.markdown(
    '<div class="hero"><h1>Peringatan Dini Rob Pesisir Kendari</h1>'
    "<p>Prediksi tingkat siaga rob esok hari dengan Gradient Boosting, Logistic Regression, "
    "dan penalaran berbasis aturan (forward chaining dan certainty factor).</p></div>",
    unsafe_allow_html=True,
)
st.caption("Prototipe tugas UAS Kecerdasan Buatan. Bukan peringatan resmi; untuk informasi resmi "
           "rujuk BMKG dan BPBD. Data: Open-Meteo (CC BY 4.0), titik perairan dekat Teluk Kendari.")

tab_masalah, tab_demo, tab_model, tab_aturan, tab_etika, tab_arsitektur = st.tabs(
    ["1. Masalah dan data", "2. Demo prediksi", "3. Evaluasi model",
     "4. Aturan dan CF", "5. Etika dan SDGs", "6. Arsitektur"])

# =====================================================================================
# 1. MASALAH DAN DATA
# =====================================================================================
with tab_masalah:
    st.subheader("Masalah yang diselesaikan")
    st.write(
        "Kota Kendari berada di tepi Teluk Kendari sehingga rentan terhadap genangan. Rob menjadi "
        "perhatian karena muka laut global terus naik, dan BMKG memperingatkan potensi banjir pesisir "
        "pada 8-22 Juli 2026. Model machine learning sering hanya memberi angka tanpa alasan yang mudah "
        "ditelusuri, sedangkan sistem aturan dapat menjelaskan tetapi tidak belajar dari data. Sistem ini "
        "memadukan keduanya untuk memprediksi tingkat siaga rob esok hari dan menjelaskan alasannya."
    )
    k1, k2 = st.columns(2)
    with k1:
        kartu("Pengguna sistem",
              "Warga pesisir Kendari yang perlu bersiap satu hari sebelumnya, serta petugas kelurahan dan "
              "BPBD yang menyiagakan pompa dan jalur evakuasi.", "27,138,143")
    with k2:
        kartu("Kebutuhan data",
              "Tinggi muka laut, tinggi gelombang, hujan, angin, dan tekanan udara harian di sekitar "
              "Teluk Kendari (Open-Meteo Marine API dan ERA5), tanpa data pribadi.", "27,138,143")

    st.subheader("Data")
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        kotak_angka("1.432", "hari data, 2023 sampai 2 Desember 2026")
    with d2:
        kotak_angka(f"{len(latih):,}".replace(",", "."), "hari latih (2023-2025)")
    with d3:
        kotak_angka(f"{len(uji):,}".replace(",", "."), "hari uji (2026)")
    with d4:
        kotak_angka("10", "fitur: kondisi hari ini dan hari sebelumnya")
    st.caption("Sebagian baris dibuang karena nilai muka laut kosong atau berada di batas pembagian data, "
               "sehingga jumlah hari latih dan uji lebih kecil dari total.")

    st.subheader("Tiga tingkat siaga")
    st.write("Ambang dihitung dari persentil ke-75 dan ke-95 data latih 2023-2025 pada tinggi muka laut maksimum harian.")
    c1, c2, c3 = st.columns(3)
    jml = y_uji.value_counts().sort_index()
    with c1:
        kartu("Normal", f"Muka laut maks &lt; {ambang['waspada']:.3f} m<br>{int(jml.get(0, 0))} hari pada data uji",
              WARNA["Normal"])
    with c2:
        kartu("Waspada", f"{ambang['waspada']:.3f} - {ambang['siaga']:.3f} m<br>{int(jml.get(1, 0))} hari pada data uji",
              WARNA["Waspada"])
    with c3:
        kartu("Siaga", f"Muka laut maks &ge; {ambang['siaga']:.3f} m<br>{int(jml.get(2, 0))} hari pada data uji",
              WARNA["Siaga"])

    st.subheader("Tinggi muka laut maksimum harian")
    seri = pd.concat([latih["muka_laut_maks"], uji["muka_laut_maks"]]).sort_index()
    grafik = pd.DataFrame({
        "Muka laut maks (m)": seri,
        "Ambang Waspada": ambang["waspada"],
        "Ambang Siaga": ambang["siaga"],
    })
    st.line_chart(grafik)
    st.caption("Garis datar adalah ambang Waspada dan Siaga. Data 2026 dipakai sebagai data uji.")

# =====================================================================================
# 2. DEMO PREDIKSI (ML + AI klasik bekerja bersama)
# =====================================================================================
with tab_demo:
    st.subheader("Coba sistem")
    asli = None
    f = None
    if mode.startswith("Pilih"):
        default = pd.Timestamp("2026-06-17")
        if default not in uji.index:
            default = uji.index[len(uji) // 2]
        tgl = st.date_input("Tanggal hari ini (sistem memprediksi esok hari)", value=default.date(),
                            min_value=uji.index.min().date(), max_value=uji.index.max().date())
        ts = pd.Timestamp(tgl)
        if ts not in uji.index:
            st.warning("Tanggal ini tidak punya data lengkap (data kosong atau baris dibuang). "
                       "Pilih tanggal lain.")
        else:
            baris = uji.loc[ts]
            f = {k: float(baris[k]) for k in FITUR}
            asli = KELAS[int(baris["target"])]
    else:
        st.caption("Isi kondisi hari ini. Nilai awal diambil dari data uji terakhir.")
        contoh = uji.iloc[-1]
        kolom = st.columns(5)
        f = {}
        for i, k in enumerate(FITUR):
            f[k] = kolom[i % 5].number_input(LABEL[k], value=float(contoh[k]), format="%.3f", key=f"in_{k}")

    if f is not None:
        # --- Model ML ---
        x = pd.DataFrame([f])[FITUR]
        prob = model.predict_proba(x)[0]
        assert list(model.classes_) == [0, 1, 2]
        proba = dict(zip(KELAS, [float(v) for v in prob]))
        # --- Penalaran berbasis aturan ---
        fakta = ac.bangun_fakta(f, proba, ambang, param)
        turunan, jejak, iterasi = ac.jalankan(fakta, aturan)
        status, cf, tindakan = ac.keputusan(turunan, param)

        a, b = st.columns([1, 1])
        with a:
            rgb = WARNA[status]
            st.markdown(
                f'<div class="status" style="border-color:rgb({rgb});background:rgba({rgb},.15);">'
                f'<div class="judul">Status besok menurut sistem</div>'
                f'<div class="nilai" style="color:rgb({rgb});">{status}</div>'
                f'<div class="judul">Certainty factor (CF) {cf:.2f}</div></div>',
                unsafe_allow_html=True,
            )
            st.write(tindakan)
            if asli is not None:
                cocok = "sesuai" if asli == status else "berbeda"
                st.caption(f"Kondisi besok sebenarnya menurut data: **{asli}** (keputusan sistem {cocok}).")
        with b:
            st.markdown("**Tahap 1. Prediksi model machine learning (Logistic Regression)**")
            for k in KELAS:
                st.progress(min(max(proba[k], 0.0), 1.0), text=f"{k}: {persen(proba[k])}")
            st.caption("Probabilitas ini menjadi CF awal fakta 'model memprediksi ...' pada mesin aturan.")

        st.markdown("**Tahap 2. Penalaran berbasis aturan (forward chaining dan CF)**")
        s_cf = turunan.get("level_siaga", 0.0)
        w_cf = turunan.get("level_waspada", 0.0)
        m1, m2, m3 = st.columns(3)
        m1.metric("CF level Siaga", f"{s_cf:.2f}", f"batas {param['batas_siaga']:.2f}", delta_color="off")
        m2.metric("CF level Waspada", f"{w_cf:.2f}", f"batas {param['batas_waspada']:.2f}", delta_color="off")
        m3.metric("Iterasi forward chaining", f"{iterasi}")
        st.caption(f"Aturan keputusan: Siaga bila CF Siaga >= {param['batas_siaga']:.2f}; Waspada bila CF "
                   f"tertinggi >= {param['batas_waspada']:.2f}; selain itu Normal.")

        st.markdown("**Aturan yang aktif**")
        if jejak:
            tabel = pd.DataFrame(jejak).rename(columns={
                "aturan": "Aturan", "jika": "Jika", "maka": "Maka", "cf_aturan": "CF aturan",
                "cf_premis": "CF premis", "cf_hasil": "CF hasil", "alasan": "Alasan"})
            st.dataframe(tabel, hide_index=True)
        else:
            st.info("Tidak ada aturan yang aktif untuk kondisi ini.")

        c_a, c_b = st.columns(2)
        with c_a:
            with st.expander("Fakta dasar yang dibentuk dari kondisi hari ini"):
                if fakta:
                    st.dataframe(pd.DataFrame(
                        [{"Fakta": ac.DESKRIPSI_FAKTA.get(k, k), "CF": round(v, 2)} for k, v in fakta.items()]),
                        hide_index=True)
                else:
                    st.write("Tidak ada fakta yang terpenuhi.")
        with c_b:
            with st.expander("Kondisi hari ini (masukan model)"):
                st.dataframe(pd.DataFrame({"Nilai": {LABEL[k]: round(v, 3) for k, v in f.items()}}))

# =====================================================================================
# 3. EVALUASI MODEL
# =====================================================================================
with tab_model:
    st.subheader("Perbandingan dua algoritma dan baseline")
    st.write(
        "Dua algoritma, **Gradient Boosting** (gabungan banyak pohon keputusan) dan **Logistic Regression** "
        "(model probabilitas linear), dilatih pada 2023-2025 dan diuji pada 2026. Sebagai pembanding dasar "
        "dipakai **baseline persistensi**, yaitu tebakan sederhana tanpa pembelajaran: status besok sama dengan hari ini."
    )
    hasil = baca_csv("hasil_evaluasi.csv")
    if hasil is not None:
        uji_akhir = hasil[hasil["tahap"].str.startswith("uji")].set_index("model")
        baris = {"Baseline persistensi": baseline}
        for nama in ["Gradient Boosting", "Logistic Regression"]:
            if nama in uji_akhir.index:
                baris[nama] = uji_akhir.loc[nama].to_dict()
        tabel = pd.DataFrame(baris).T[["akurasi", "presisi_makro", "recall_makro", "f1_makro", "recall_siaga"]]
        tampil = tabel.apply(lambda c: c.map(persen)).rename(columns={
            "akurasi": "Akurasi", "presisi_makro": "Presisi makro", "recall_makro": "Recall makro",
            "f1_makro": "F1 makro", "recall_siaga": "Recall Siaga"})
        st.markdown("**Hasil pada data uji 2026**")
        st.dataframe(tampil)
        st.caption("Recall Siaga = persentase hari Siaga yang berhasil dikenali. Logistic Regression dipilih sebagai "
                   "model utama karena paling baik mengenali hari Siaga.")
        st.markdown("**Recall Siaga (%): persentase hari Siaga yang berhasil dikenali**")
        st.bar_chart((tabel[["recall_siaga"]] * 100).rename(columns={"recall_siaga": "Recall Siaga (%)"}))

        cv = hasil[hasil["tahap"].str.startswith("validasi")].set_index("model")
        if len(cv):
            st.markdown("**Validasi silang berurutan waktu (TimeSeriesSplit, 5 lipatan, data 2023-2025)**")
            cv_t = cv[["akurasi", "presisi_makro", "recall_makro", "f1_makro", "recall_siaga"]].apply(lambda c: c.map(persen))
            st.dataframe(cv_t.rename(columns={
                "akurasi": "Akurasi", "presisi_makro": "Presisi makro", "recall_makro": "Recall makro",
                "f1_makro": "F1 makro", "recall_siaga": "Recall Siaga"}))
    else:
        st.info("Berkas hasil_evaluasi.csv tidak ditemukan di folder aplikasi. "
                "Jalankan latih_model_rob.py untuk membuatnya.")

    st.markdown("**Matriks konfusi pada data uji 2026** (baris = kondisi sebenarnya, kolom = prediksi)")
    cm_cols = st.columns(2)
    for kol, nama in zip(cm_cols, ["Gradient Boosting", "Logistic Regression"]):
        with kol:
            st.markdown(f"*{nama}*")
            cm = baca_csv(f"confusion_matrix_{nama.replace(' ', '_')}.csv", index_col=0)
            if cm is None:
                st.info("Berkas matriks konfusi tidak ditemukan.")
                continue
            cm.index = [f"Asli {k}" for k in KELAS]
            cm.columns = [f"Prediksi {k}" for k in KELAS]
            try:
                st.dataframe(cm.style.background_gradient(cmap="Blues"))
            except Exception:
                st.dataframe(cm)
            siaga = cm.iloc[2]
            st.caption(f"Hari Siaga dikenali: {int(siaga.iloc[2])} dari {int(siaga.sum())}.")

# =====================================================================================
# 4. ATURAN DAN CF
# =====================================================================================
with tab_aturan:
    st.subheader("Basis aturan (10 aturan IF-THEN)")
    st.write("Fakta dasar berasal dari kondisi hari ini dan probabilitas model. Aturan dijalankan berulang "
             "(forward chaining) sampai CF tidak berubah, karena kesimpulan satu aturan dapat menjadi premis aturan lain.")
    sebut = lambda k: ac.DESKRIPSI_FAKTA.get(k, k.replace("_", " "))
    tabel_aturan = pd.DataFrame([{
        "Aturan": r["id"],
        "JIKA": " DAN ".join(sebut(k) for k in r["jika"]),
        "MAKA": sebut(r["maka"]),
        "CF": r["cf"],
        "Alasan": r["alasan"]} for r in aturan])
    st.dataframe(tabel_aturan, hide_index=True)

    st.subheader("Rumus certainty factor")
    st.latex(r"CF_{premis} = \min(CF_1, CF_2, \dots)")
    st.latex(r"CF_{hasil} = CF_{aturan} \times CF_{premis}")
    st.latex(r"CF_{gabungan} = CF_1 + CF_2 \times (1 - CF_1)")
    st.write(f"Keputusan: **Siaga** bila CF level Siaga >= {param['batas_siaga']:.2f}; **Waspada** bila CF tertinggi >= "
             f"{param['batas_waspada']:.2f}; selain itu **Normal**.")

    st.subheader("Parameter ambang cuaca saat ini")
    st.dataframe(pd.DataFrame([
        {"Parameter": "Hujan tinggi", "Nilai": f"{param['hujan_tinggi']:.0f} mm/hari"},
        {"Parameter": "Hujan 3 hari tinggi", "Nilai": f"{param['hujan_3hari_tinggi']:.0f} mm"},
        {"Parameter": "Gelombang tinggi", "Nilai": f"{param['gelombang_tinggi']:.2f} m"},
        {"Parameter": "Tekanan rendah", "Nilai": f"{param['tekanan_rendah']:.0f} hPa"},
        {"Parameter": "CF minimum probabilitas model", "Nilai": f"{param['cf_minimum_model']:.2f}"},
    ]), hide_index=True)
    st.caption("Nilai dapat diubah dari panel samping untuk mencoba skenario lain pada tab Demo prediksi.")

# =====================================================================================
# 5. ETIKA DAN SDGs
# =====================================================================================
with tab_etika:
    st.subheader("Analisis etika dan rencana mitigasi")
    cm_lr = baca_csv("confusion_matrix_Logistic_Regression.csv", index_col=0)
    if cm_lr is not None:
        terlewat = int(cm_lr.iloc[2].sum() - cm_lr.iloc[2, 2])
        total_siaga = int(cm_lr.iloc[2].sum())
        teks_risiko = (f"Pada data uji 2026, {terlewat} dari {total_siaga} hari Siaga tidak dikenali sebagai Siaga "
                       "(peringatan terlewat lebih berbahaya daripada alarm berlebih).")
    else:
        teks_risiko = "Peringatan yang terlewat lebih berbahaya daripada alarm berlebih."
    e1, e2, e3 = st.columns(3)
    with e1:
        kartu("Bias data",
              "Muka laut berasal dari model global (resolusi sekitar 8 km), bukan alat ukur pasang surut. "
              "Hujan ERA5 sekitar 1,4 kali total stasiun BMKG, dan kelas Siaga sangat sedikit.<br><br>"
              "<b>Mitigasi:</b> pembobotan kelas, evaluasi memakai recall Siaga, validasi dengan BMKG.", "27,138,143")
    with e2:
        kartu("Risiko salah prediksi", teks_risiko + "<br><br><b>Mitigasi:</b> aturan aktif dan CF ditampilkan "
              "agar keputusan dapat ditelusuri; aplikasi menyatakan bukan peringatan resmi.", "214,69,69")
    with e3:
        kartu("Privasi dan lisensi",
              "Tidak ada data pribadi. Data bersumber dari Open-Meteo (CC BY 4.0), sejalan dengan "
              "UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi.<br><br>"
              "<b>Mitigasi:</b> hanya data cuaca dan laut yang dipakai.", "224,161,0")

    st.subheader("Kaitan dengan SDGs")
    s1, s2 = st.columns(2)
    with s1:
        kartu("SDG 11: Kota dan Permukiman yang Berkelanjutan",
              "Peringatan sehari sebelumnya membantu warga dan petugas mengurangi dampak bencana rob (target 11.5).",
              "253,157,36")
    with s2:
        kartu("SDG 13: Penanganan Perubahan Iklim",
              "Prediksi berbasis data memperkuat kesiapan menghadapi bahaya pesisir akibat kenaikan muka laut "
              "(target 13.1).", "63,126,68")

    st.subheader("Keterbatasan")
    st.markdown(
        "- Data uji hanya memuat sedikit hari Siaga, sehingga angka evaluasi belum stabil.\n"
        "- Data muka laut berasal dari model, bukan pengukuran stasiun pasang surut.\n"
        "- Hanya satu titik perairan dekat Teluk Kendari.\n"
        "- Ambang cuaca pada aturan adalah ambang lokal untuk prototipe.\n"
        "- Sistem adalah prototipe akademik, bukan peringatan resmi."
    )

# =====================================================================================
# 6. ARSITEKTUR
# =====================================================================================
with tab_arsitektur:
    st.subheader("Arsitektur sistem")
    dot = """
    digraph G {
      rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#1B8A8F", fillcolor="#E4F1F2", fontcolor="#0B2A3F"];
      edge [color="#888888", fontname="Helvetica", fontsize=10, fontcolor="#888888"];
      data [label="1. Data\\nOpen-Meteo + ERA5\\n(muka laut, gelombang,\\nhujan, angin, tekanan)"];
      fitur [label="2. Fitur dan label\\n10 fitur harian\\nkelas besok"];
      ml [label="3. Model ML\\nGradient Boosting\\nLogistic Regression\\n(+ baseline)", fillcolor="#DDEBFA"];
      aturan [label="4. Mesin aturan\\n10 aturan IF-THEN\\nforward chaining + CF", fillcolor="#FFF1D6"];
      hasil [label="5. Status dan saran\\nNormal / Waspada / Siaga", fillcolor="#FFF1D6"];
      app [label="6. Aplikasi Streamlit", fillcolor="#EADCF3"];
      data -> fitur -> ml;
      ml -> aturan [label="probabilitas kelas"];
      aturan -> hasil -> app;
    }
    """
    try:
        st.graphviz_chart(dot)
    except Exception:
        gambar = BASE / "diagram_arsitektur.png"
        if gambar.exists():
            st.image(str(gambar))
    st.markdown(
        "1. **Data** harian muka laut, gelombang, hujan, angin, dan tekanan dari Open-Meteo dan ERA5.\n"
        "2. **Fitur dan label:** 10 fitur dari hari ini dan hari-hari sebelumnya; label adalah kelas besok.\n"
        "3. **Model ML:** Gradient Boosting dan Logistic Regression dibandingkan dengan baseline; "
        "Logistic Regression dipakai di aplikasi.\n"
        "4. **Mesin aturan:** probabilitas model dan kondisi cuaca menjadi fakta ber-CF, diproses 10 aturan "
        "dengan forward chaining.\n"
        "5. **Status dan saran:** keputusan akhir beserta rekomendasi tindakan.\n"
        "6. **Aplikasi** menampilkan seluruh alur agar dapat ditelusuri."
    )

st.divider()
st.caption(f"{NAMA} ({NIM}) | Teknik Informatika, Universitas Halu Oleo | Kecerdasan Buatan | "
           f"Kode: {REPO} | "
           "Pernyataan penggunaan AI: lihat PERNYATAAN_PENGGUNAAN_AI.md di repositori.")