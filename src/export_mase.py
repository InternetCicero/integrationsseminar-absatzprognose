"""Fasst die MASE-Werte aller Modelle je Filiale und Fenster in einer Datei zusammen.

Eingabe für den Signifikanztest in regression_promo_wochentag.py.
Ausführen:  python src/export_mase.py
"""
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
FENSTER = ["T5", "T4", "T3", "T2", "T1"]
NAMEN = {"univariat": "Chronos-2", "kovariaten": "Chronos-2 + Kov."}

teile = []
for w in FENSTER:
    for datei, name in (("arima", "ARIMA"), ("arimax", "ARIMAX")):
        d = pd.read_csv(RESULTS / f"{datei}_{w}.csv")
        teile.append(d.assign(Modell=name)[["store", "Modell", "mase"]].assign(Fenster=w))
    d = pd.read_csv(RESULTS / f"chronos2_{w}.csv")
    teile.append(d.assign(Modell=d["variant"].map(NAMEN))[["store", "Modell", "mase"]].assign(Fenster=w))

alle = (pd.concat(teile).dropna(subset=["mase"])
        .rename(columns={"store": "Store", "mase": "MASE"})[["Store", "Fenster", "Modell", "MASE"]])
alle.to_csv(RESULTS / "mase_alle.csv", index=False)
print(alle.groupby(["Modell", "Fenster"])["MASE"].median().unstack()[FENSTER].round(3))
print(f"Gespeichert: {RESULTS / 'mase_alle.csv'}")
