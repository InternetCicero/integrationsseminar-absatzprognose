"""Filialauswahl nach den vier methodischen Kriterien.

1. Vollständige Historie: Zeilen für jeden Tag des Betrachtungszeitraums.
2. Sonntags geschlossen: an keinem Sonntag ist die Filiale geöffnet.
3. Ohne Promo2: dauerhafte Coupon-Aktion nicht aktiv.
4. Keine Wettbewerber-Eröffnung im Betrachtungszeitraum.
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
START, END = pd.Timestamp("2013-01-01"), pd.Timestamp("2015-07-31")


def load():
    train = pd.read_csv(DATA / "train.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
    store = pd.read_csv(DATA / "store.csv")
    return train, store


def select_stores(train: pd.DataFrame, store: pd.DataFrame) -> pd.DataFrame:
    n_days = (END - START).days + 1

    # 1. Vollständige Historie
    days_per_store = train.groupby("Store")["Date"].nunique()
    c1 = set(days_per_store[days_per_store == n_days].index)

    # 2. Sonntags geschlossen (DayOfWeek 7 = Sonntag)
    open_sundays = train[(train["DayOfWeek"] == 7) & (train["Open"] == 1)]["Store"].unique()
    c2 = set(train["Store"].unique()) - set(open_sundays)

    # 3. Ohne Promo2
    c3 = set(store.loc[store["Promo2"] == 0, "Store"])

    # 4. Keine Wettbewerber-Eröffnung im Betrachtungszeitraum
    opened = store.dropna(subset=["CompetitionOpenSinceYear", "CompetitionOpenSinceMonth"]).copy()
    opened["open_date"] = pd.to_datetime(
        dict(year=opened["CompetitionOpenSinceYear"].astype(int),
             month=opened["CompetitionOpenSinceMonth"].astype(int), day=1)
    )
    in_period = opened.loc[(opened["open_date"] >= START) & (opened["open_date"] <= END), "Store"]
    c4 = set(store["Store"]) - set(in_period)

    selected = c1 & c2 & c3 & c4
    report = pd.DataFrame({
        "Kriterium": ["1 vollständige Historie", "2 sonntags geschlossen",
                      "3 ohne Promo2", "4 keine Wettbewerber-Eröffnung", "alle vier"],
        "erfüllt": [len(c1), len(c2), len(c3), len(c4), len(selected)],
    })
    print(report.to_string(index=False))
    return pd.DataFrame({"Store": sorted(selected)})


if __name__ == "__main__":
    train, store = load()
    print(f"Filialen gesamt: {store['Store'].nunique()}")
    sel = select_stores(train, store)
    out = DATA.parent / "results" / "selected_stores.csv"
    sel.to_csv(out, index=False)
    print(f"Gespeichert: {out}")
