"""Lineare Regression als zusätzlicher Vergleich zu ARIMAX und Chronos-2 (Rossmann).

Ergänzende Analyse, nachträglich hinzugefügt (siehe docs/entscheidungen.md).

Aufruf im Repo:
    python src/export_mase.py
    python src/regression_promo_wochentag.py --ohne 554 --modelle results/mase_alle.csv
Optional:
    --train, --store      Pfade zu den Rohdaten (Standard: data/)
    --ohne 554            Filiale ausschließen (die ohne ARIMAX-Prognose)
    --modelle datei.csv   eigene Ergebnisse, Spalten: Store,Fenster,Modell,MASE
                          -> gepaarter Wilcoxon-Test mit Holm-Korrektur
Benötigt: numpy, pandas; für den Test zusätzlich scipy.

Modelle (OLS je Filiale, in jedem Fenster nur auf Daten vor Fensterbeginn geschätzt):
    Regression:           Wochentag + Promo + Feiertag + Ferien
    Regression + Inter.:  wie oben, Promotionseffekt je Wochentag verschieden
"""
import argparse
import numpy as np
import pandas as pd

FENSTER = {"T5": "2014-10-01", "T4": "2015-02-14", "T3": "2015-03-28",
           "T2": "2015-05-09", "T1": "2015-06-20"}
H, M = 36, 6  # Prognosetage je Fenster, saisonale Periode


def lade(train, store):
    t = pd.read_csv(train, dtype={"StateHoliday": str}, parse_dates=["Date"])
    s = pd.read_csv(store)
    # 1. lückenlose Historie
    n = t.groupby("Store").size()
    ok = set(n[n == t["Date"].nunique()].index)
    # 2. sonntags geschlossen
    so = t[t["DayOfWeek"] == 7].groupby("Store")["Open"].max()
    ok &= set(so[so == 0].index)
    # 3. keine Teilnahme an Promo2
    ok &= set(s.loc[s["Promo2"] == 0, "Store"])
    # 4. keine dokumentierte Wettbewerbseröffnung im Zeitraum
    ym = s["CompetitionOpenSinceYear"] * 12 + s["CompetitionOpenSinceMonth"]
    ok &= set(s.loc[~ym.between(2013 * 12 + 1, 2015 * 12 + 7), "Store"])
    t = t[t["Store"].isin(ok) & (t["DayOfWeek"] != 7)].copy()
    t["Feiertag"] = (t["StateHoliday"] != "0").astype(int)
    return t.sort_values(["Store", "Date"])


def design(d, interaktion):
    wt = np.column_stack([d["DayOfWeek"] == k for k in range(1, 7)]).astype(float)
    promo = d["Promo"].to_numpy(float)[:, None]
    # Mit Interaktion: ein Promotionseffekt je Wochentag. Samstags gibt es keine
    # Promotion, diese Spalte ist dann 0 und bleibt ohne Wirkung.
    p = wt * promo if interaktion else promo
    return np.hstack([wt, p, d[["Feiertag", "SchoolHoliday"]].to_numpy(float)])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--train", default="data/train.csv")
    a.add_argument("--store", default="data/store.csv")
    a.add_argument("--ohne", type=int, nargs="*", default=[])
    a.add_argument("--modelle")
    a.add_argument("--ausgabe", default="results/regression_je_filiale.csv")
    a = a.parse_args()

    t = lade(a.train, a.store)
    t = t[~t["Store"].isin(a.ohne)]
    print(f"Filialen: {t['Store'].nunique()}")

    zeilen, tagesprognosen = [], []
    for filiale, d in t.groupby("Store"):
        for f, start in FENSTER.items():
            tr = d[d["Date"] < start]
            te = d[d["Date"] >= start].iloc[:H]
            y, z = tr["Sales"].to_numpy(float), te["Sales"].to_numpy(float)
            nenner = np.abs(y[M:] - y[:-M]).mean()
            offen = te["Feiertag"].to_numpy() == 0
            prog = {"Saisonal naiv": np.tile(y[-M:], H // M),
                    "Naiv (12 Tage)": np.tile(y[-2 * M:], H // (2 * M))}
            for name, inter in (("Regression", False), ("Regression + Inter.", True)):
                b = np.linalg.lstsq(design(tr, inter), y, rcond=None)[0]
                prog[name] = design(te, inter) @ b
                tagesprognosen.append(pd.DataFrame({
                    "Fenster": f, "variant": "interaktion" if inter else "ohne",
                    "store": filiale, "date": te["Date"].to_numpy(), "yhat": prog[name].round(2)}))
            for name, p in prog.items():
                e = np.abs(z - p)
                zeilen.append((filiale, f, name, e.mean() / nenner,
                               e[offen].mean() / nenner, e.mean(),
                               100 * (p - z).sum() / z.sum()))
    r = pd.DataFrame(zeilen, columns=["Store", "Fenster", "Modell", "MASE",
                                      "MASE_oF", "MAE", "Bias"])
    r.to_csv(a.ausgabe, index=False)

    # Tagesprognosen im Format der übrigen Modelle, damit evaluate.py sie auswertet
    tp = pd.concat(tagesprognosen)
    for f in FENSTER:
        tp[tp["Fenster"] == f].drop(columns="Fenster").to_csv(
            f"results/regression_{f}_prognosen.csv", index=False)

    # Median über die Filialen je Fenster, danach Mittel über die Fenster
    med = r.groupby(["Modell", "Fenster"])[["MASE", "MASE_oF", "MAE", "Bias"]].median()
    tab = med["MASE"].unstack()[list(FENSTER)]
    tab["Mittel"] = tab.mean(axis=1)
    for spalte, titel in (("MASE_oF", "o. F."), ("MAE", "MAE"), ("Bias", "Bias %")):
        tab[titel] = med[spalte].unstack().mean(axis=1)
    tab = tab.loc[list(prog)]
    print("\n" + tab.round({**{c: 3 for c in tab}, "MAE": 0, "Bias %": 1}).to_string())

    if a.modelle:
        from scipy.stats import wilcoxon
        alle = pd.concat([pd.read_csv(a.modelle)[["Store", "Fenster", "Modell", "MASE"]],
                          r[["Store", "Fenster", "Modell", "MASE"]]])
        w = alle.pivot_table(index="Store", columns="Modell", values="MASE",
                             aggfunc=lambda x: x.mean() if len(x) == len(FENSTER) else np.nan)
        paare = [(m, g) for m in pd.read_csv(a.modelle)["Modell"].unique()
                 for g in ("Regression", "Regression + Inter.")]
        erg = []
        for m, g in paare:
            x = w[[m, g]].dropna()
            diff = x[g] - x[m]  # positiv: das eigene Modell ist besser
            erg.append([m, g, len(x), diff.median(), 100 * (diff > 0).mean(),
                        wilcoxon(diff).pvalue])
        e = pd.DataFrame(erg, columns=["Modell", "Vergleich", "n", "Median-Diff.",
                                       "Modell besser %", "p"]).sort_values("p")
        k = len(e)
        e["p (Holm)"] = np.minimum(1, np.maximum.accumulate(e["p"].to_numpy() * np.arange(k, 0, -1)))
        print("\n" + e.to_string(index=False))


if __name__ == "__main__":
    main()