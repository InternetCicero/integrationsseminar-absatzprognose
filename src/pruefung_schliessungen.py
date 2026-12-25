"""Zählt Nulltage außerhalb gesetzlicher Feiertage in den ausgewählten Filialen.

Solche Tage sind ungeplante Schließungen (z. B. Umbau, Inventur), die keines
der Modelle vorhersehen kann. Nutzt dieselbe Filialauswahl wie
regression_promo_wochentag.py (Sonntage bereits entfernt).

Ausführen:  python src/pruefung_schliessungen.py
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regression_promo_wochentag import FENSTER, lade  # noqa: E402

a = argparse.ArgumentParser()
a.add_argument("--train", default="data/train.csv")
a.add_argument("--store", default="data/store.csv")
a.add_argument("--ohne", type=int, nargs="*", default=[])
a = a.parse_args()

t = lade(a.train, a.store)
t = t[~t["Store"].isin(a.ohne)]
null = t[(t["Sales"] == 0) & (t["Feiertag"] == 0)]
je_filiale = null.groupby("Store").size().sort_values(ascending=False)

print("Filialen gesamt:                  ", t["Store"].nunique())
print("Filialen mit solchen Nulltagen:   ", len(je_filiale))
print("Nulltage außerhalb von Feiertagen:", len(null))
print("davon geschlossen (Open = 0):     ", int((null["Open"] == 0).sum()))
if len(je_filiale):
    print("Höchstwert je Filiale:            ", je_filiale.iloc[0], f"(Filiale {je_filiale.index[0]})")
print(f"Anteil an allen Verkaufstagen:     {100 * len(null) / len(t):.2f} %")

# Wie viele davon fallen in die Testfenster?
starts = [pd.Timestamp(s) for s in FENSTER.values()]
im_test = pd.Series(False, index=null.index)
for s in starts:
    tage = t[t["Date"] >= s].groupby("Store").head(36)  # 36 Verkaufstage je Fenster
    im_test |= null.index.isin(tage.index)
print("davon in Testfenstern:            ", int(im_test.sum()))
for name, s in FENSTER.items():
    tage = t[t["Date"] >= s].groupby("Store").head(36)
    n = int(null.index.isin(tage.index).sum())
    print(f"  {name}: {n}")
