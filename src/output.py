"""Gemeinsames Speichern der Ergebnisse aller Modelle.

Je Lauf entstehen zwei Dateien in results/:
  <modell>_<fenster>.csv             Kennzahlen je Filiale
  <modell>_<fenster>_prognosen.csv   Tagesprognosen je Filiale
Testläufe mit weniger Filialen erhalten den Zusatz _test und
überschreiben daher keine vollständigen Ergebnisse.
"""
from __future__ import annotations

import pandas as pd

from config import WINDOWS
from data import RESULTS, load_panel


def save(res: pd.DataFrame, model: str, window: str, is_test: bool):
    suffix = "_test" if is_test else ""
    sales = load_panel()["sales"]
    start, end = (pd.Timestamp(d) for d in WINDOWS[window])
    dates = sales.index[(sales.index >= start) & (sales.index <= end)]

    if "yhat" in res:
        ok = res[res["yhat"].notna()]
        keys = [k for k in ("variant", "store") if k in ok]
        daily = ok[keys].assign(date=[list(dates)] * len(ok), yhat=ok["yhat"])
        daily = daily.explode(["date", "yhat"], ignore_index=True)
        daily["yhat"] = daily["yhat"].astype(float).round(2)
        daily.to_csv(RESULTS / f"{model}_{window}{suffix}_prognosen.csv", index=False)

    out = RESULTS / f"{model}_{window}{suffix}.csv"
    res.drop(columns="yhat", errors="ignore").to_csv(out, index=False)
    return out
