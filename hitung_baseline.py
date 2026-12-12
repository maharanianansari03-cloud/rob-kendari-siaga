"""
Menghitung baseline persistensi pada data uji 2026,
menampilkan matriks konfusi Logistic Regression dari berkas hasil pelatihan.
Jalankan di folder yang sama dengan data_uji_2026.csv, ambang.json, dan
confusion_matrix_Logistic_Regression.csv:   python hitung_baseline.py
"""
import json
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

NAMA = ["Normal", "Waspada", "Siaga"]
amb = json.load(open("ambang.json"))
uji = pd.read_csv("data_uji_2026.csv", index_col=0, parse_dates=True)


def kelas(x):
    return 2 if x >= amb["siaga"] else (1 if x >= amb["waspada"] else 0)


y = uji["target"].astype(int)                 # kelas besok (sebenarnya)
pred = uji["muka_laut_maks"].map(kelas)       # tebakan baseline: kelas hari ini

print("BASELINE PERSISTENSI pada data uji 2026 (%d hari)" % len(uji))
print("Akurasi       : %.3f" % accuracy_score(y, pred))
print("Presisi makro : %.3f" % precision_score(y, pred, average="macro", zero_division=0))
print("Recall makro  : %.3f" % recall_score(y, pred, average="macro", zero_division=0))
print("F1 makro      : %.3f" % f1_score(y, pred, average="macro", zero_division=0))
print("Recall Siaga  : %.3f" % recall_score(y, pred, labels=[2], average="macro", zero_division=0))
print("\nMatriks konfusi baseline (baris = sebenarnya, kolom = prediksi):")
print(pd.DataFrame(confusion_matrix(y, pred, labels=[0, 1, 2]),
                   index=["asli_" + n for n in NAMA], columns=["pred_" + n for n in NAMA]))

print("\nMATRIKS KONFUSI LOGISTIC REGRESSION (dari berkas hasil pelatihan):")
print(pd.read_csv("confusion_matrix_Logistic_Regression.csv", index_col=0))
