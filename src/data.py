"""Schritt 1: Datenaufbereitung.

Erzeugt je Filiale eine Zeitreihe über die Verkaufstage (ohne Sonntage).
Feiertagsschließungen bleiben als Nullwerte erhalten, damit der Lag
t-6 immer die gleiche Position in der Vorwoche trifft.

Ausführen:  python src/data.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
START, END = pd.Timestamp("2013-01-01"), pd.Timestamp("2015-07-31")


def load_selected_stores() -> list[int]:
    """Filialnummern, die alle vier Kriterien erfüllen (aus filter_stores.py)."""
    return pd.read_csv(RESULTS / "selected_stores.csv")["Store"].tolist()


def load_panel(stores: list[int] | None = None) -> dict[str, pd.DataFrame]:
    """Lädt die Zeitreihen der ausgewählten Filialen.

    Rückgabe: dict mit je einem DataFrame (Index = Datum, Spalten = Store):
      - sales:           Umsatz, 0 an Feiertagsschließungen
      - promo:           Promotion aktiv (0/1)
      - state_holiday:   gesetzlicher Feiertag (0/1)
      - school_holiday:  Schulferien (0/1)
    """
    if stores is None:
        stores = load_selected_stores()

    train = pd.read_csv(
        DATA / "train.csv",
        dtype={"StateHoliday": str},
        parse_dates=["Date"],
    )
    train = train[train["Store"].isin(stores)]
    train = train[train["DayOfWeek"] != 7]          # Sonntage entfernen
    train = train[(train["Date"] >= START) & (train["Date"] <= END)]

    def wide(column: str) -> pd.DataFrame:
        return (
            train.pivot(index="Date", columns="Store", values=column)
            .sort_index()
            .reindex(columns=stores)
        )

    panel = {
        "sales": wide("Sales"),
        "promo": wide("Promo"),
        "state_holiday": wide("StateHoliday").apply(lambda s: s.ne("0").astype(int)),
        "school_holiday": wide("SchoolHoliday").astype(int),
    }
    return panel


if __name__ == "__main__":
    panel = load_panel()
    sales = panel["sales"]
    print(f"Filialen:          {sales.shape[1]}")
    print(f"Verkaufstage:      {sales.shape[0]} (erwartet 808 = 942 Tage minus 134 Sonntage)")
    print(f"Fehlende Werte:    {int(sales.isna().sum().sum())}")
    print(f"Zeitraum:          {sales.index.min().date()} bis {sales.index.max().date()}")
    print(f"Anteil Nullumsatz: {(sales == 0).mean().mean():.3%}")
    print(f"Sonntage enthalten: {(sales.index.dayofweek == 6).sum()} (erwartet 0)")
