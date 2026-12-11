from datetime import date, timedelta

import pandas as pd
import requests

MULAI = "2023-01-01"
AKHIR = (date.today() - timedelta(days=7)).isoformat()  # data arsip tertunda beberapa hari
TZ = "Asia/Makassar"  # WITA

# Titik kandidat di sekitar Teluk Kendari (perkiraan cek di peta).
# Titik darat sering tidak punya data laut, jadi memilih yang paling terisi.
TITIK = [(-3.98, 122.58), (-4.00, 122.65), (-3.90, 122.60), (-4.05, 122.70)]

def ambil(url, lat, lon, variabel):
    r = requests.get(
        url,
        params={
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(variabel),
            "start_date": MULAI,
            "end_date": AKHIR,
            "timezone": TZ,
        },
        timeout=120,
    )
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


# 1) Data laut: pilih titik dengan data tinggi muka laut
terbaik, laut = None, None
for lat, lon in TITIK:
    try:
        d = ambil(
            "https://marine-api.open-meteo.com/v1/marine",
            lat, lon, ["sea_level_height_msl", "wave_height"],
        )
    except Exception as e:
        print(f"Titik {lat},{lon} gagal: {e}")
        continue
    terisi = d["sea_level_height_msl"].notna().mean()
    print(f"Titik {lat},{lon}: tinggi muka laut terisi {terisi:.0%}")
    if laut is None or terisi > laut["sea_level_height_msl"].notna().mean():
        terbaik, laut = (lat, lon), d

if laut is None or laut["sea_level_height_msl"].notna().mean() < 0.5:
    raise SystemExit(
        "Data tinggi muka laut kosong atau kurang dari 50% terisi. "
        "Coba titik lain atau gunakan data BMKG sebagai sumber utama."
    )
print("Titik dipakai:", terbaik)

# 2) Data cuaca: hujan, angin, tekanan (Historical Weather API)
cuaca = ambil(
    "https://archive-api.open-meteo.com/v1/archive",
    terbaik[0], terbaik[1],
    ["precipitation", "wind_speed_10m", "pressure_msl"],
)

# 3) Gabung dan ringkas jadi harian
per_jam = laut.join(cuaca, how="inner")
harian = per_jam.resample("D").agg(
    {
        "sea_level_height_msl": ["max", "mean", "min"],
        "wave_height": "max",
        "precipitation": "sum",
        "wind_speed_10m": "max",
        "pressure_msl": "mean",
    }
)
harian.columns = [
    "muka_laut_maks", "muka_laut_rata", "muka_laut_min",
    "gelombang_maks", "hujan_total", "angin_maks", "tekanan_rata",
]
harian.index.name = "tanggal"

harian.to_csv("data_rob_kendari_harian.csv")
print(harian.describe().T[["count", "mean", "min", "max"]])
print("Tersimpan: data_rob_kendari_harian.csv, baris:", len(harian))