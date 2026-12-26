"""Schritt 6: Auswertung aller Modelle.

Ausführen:
    python src/evaluate.py         # alle Testfenster T5 bis T1
    python src/evaluate.py T3      # nur ein Fenster

Erzeugt in results/: Kennzahlen, Signifikanztests, Promo-Auswertung und
Robustheitscheck als CSV, dazu LaTeX-Tabelle und Abbildung.

Signifikanz: zweiseitiger Wilcoxon-Vorzeichen-Rang-Test auf den gepaarten
MASE-Differenzen je Filiale (MASE vorher über die Fenster gemittelt),
Holm-Korrektur über die vorab festgelegten Vergleiche.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import seasonal_naive             # noqa: E402
from config import M, WINDOWS                   # noqa: E402
from data import DATA, RESULTS, load_panel      # noqa: E402

TEST_WINDOWS = ["T5", "T4", "T3", "T2", "T1"]
MODELS = ["Saisonal naiv", "ARIMA", "ARIMAX", "Chronos-2", "Chronos-2 + Kov."]
# Ergänzende Analyse, nachträglich hinzugefügt (docs/entscheidungen.md, 25.12.2026).
# Wird nur einbezogen, wenn regression_promo_wochentag.py gelaufen ist.
EXTRA = ["Regression", "Regression + Inter."]
EXTRA_COMPARISONS = [
    ("ARIMAX", "Regression + Inter.", "ergänzend: ARIMAX vs. Regression mit Interaktion"),
    ("Chronos-2 + Kov.", "Regression + Inter.", "ergänzend: Chronos-2 + Kov. vs. Regression mit Interaktion"),
]
# Vorab festgelegt: (A, B, Frage). Differenz = MASE(A) - MASE(B).
COMPARISONS = [
    ("ARIMA", "ARIMAX", "Nutzen Kovariaten, ökonometrisch"),
    ("Chronos-2", "Chronos-2 + Kov.", "Nutzen Kovariaten, Foundation Model"),
    ("ARIMA", "Chronos-2", "Familienvergleich ohne Kovariaten"),
    ("ARIMAX", "Chronos-2 + Kov.", "Familienvergleich mit Kovariaten"),
]


def load_forecasts(windows, panel) -> pd.DataFrame:
    """Alle Tagesprognosen im Langformat, mit Ist-Wert und MASE-Skalierung."""
    sales, frames = panel["sales"], []
    for w in windows:
        start, end = (pd.Timestamp(d) for d in WINDOWS[w])
        train = sales[sales.index < start]
        test = sales[(sales.index >= start) & (sales.index <= end)]
        naive = pd.DataFrame({s: seasonal_naive(train[s].values, len(test)) for s in sales},
                             index=test.index)
        parts = [naive.rename_axis(index="date", columns="store").stack()
                 .rename("yhat").reset_index().assign(model="Saisonal naiv")]
        for file, name in [("arima", "ARIMA"), ("arimax", "ARIMAX"), ("chronos2", None)]:
            path = RESULTS / f"{file}_{w}_prognosen.csv"
            if not path.exists():
                sys.exit(f"Fehlt: {path.name}. Bitte zuerst: python src/{file}.py {w}")
            d = pd.read_csv(path, parse_dates=["date"])
            d["model"] = name or d["variant"].map(
                {"univariat": "Chronos-2", "kovariaten": "Chronos-2 + Kov."})
            parts.append(d[["store", "date", "yhat", "model"]])
        reg = RESULTS / f"regression_{w}_prognosen.csv"
        if reg.exists():
            d = pd.read_csv(reg, parse_dates=["date"])
            d["model"] = d["variant"].map({"ohne": "Regression", "interaktion": "Regression + Inter."})
            parts.append(d[["store", "date", "yhat", "model"]])
        d = pd.concat(parts, ignore_index=True).assign(window=w)
        scale = (train - train.shift(M)).abs().mean()
        d["scale"] = d["store"].map(scale)
        for col, key in [("y", "sales"), ("promo", "promo")]:
            long = (panel[key].loc[test.index].rename_axis(index="date", columns="store")
                    .stack().rename(col).reset_index())
            d = d.merge(long, on=["date", "store"], validate="many_to_one")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    # Fairer Vergleich: nur Filialen, für die jedes Modell jedes Fenster liefert.
    global MODELS
    MODELS = [m for m in MODELS + EXTRA if m in set(df["model"])]
    expected = df.groupby("window")["date"].nunique().sum() * len(MODELS)
    n = df.groupby("store").size()
    dropped = sorted(n[n != expected].index)
    print(f"Filialen im Vergleich: {len(n) - len(dropped)} von {len(n)}"
          + (f", ausgeschlossen: {dropped[:10]}" if dropped else ""))
    df = df[~df["store"].isin(dropped)]
    if df.empty:
        sys.exit("Keine Filiale mit vollständigen Prognosen.")
    df["ae"] = (df["y"] - df["yhat"]).abs()
    df["err"] = df["yhat"] - df["y"]
    return df


def store_metrics(df, by=()) -> pd.DataFrame:
    g = df.groupby([*by, "window", "model", "store"])
    out = g.agg(mae_eur=("ae", "mean"), scale=("scale", "first"),
                err=("err", "sum"), y=("y", "sum")).reset_index()
    out["mase"] = out["mae_eur"] / out["scale"]
    out["bias_pct"] = 100 * out["err"] / out["y"]
    return out.drop(columns=["scale", "err", "y"])


def median_table(m) -> pd.DataFrame:
    """Median über Filialen je Fenster; 'Mittel' = Mittelwert der Fenster."""
    t = m.groupby(["model", "window"])[["mase", "mae_eur", "bias_pct"]].median().unstack("window")
    t = t.reindex(MODELS)
    for k in ["mase", "mae_eur", "bias_pct"]:
        t[(k, "Mittel")] = t[k].mean(axis=1)
    return t


def _holm(p):
    p = np.asarray(p, float)
    order = p.argsort()
    adj = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1)
    return out


def significance(m) -> pd.DataFrame:
    """Vorab festgelegte Vergleiche und, falls vorhanden, ergänzende Vergleiche.

    Die Holm-Korrektur erfolgt getrennt je Gruppe.
    """
    wide = m.groupby(["store", "model"])["mase"].mean().unstack("model")
    groups = [("vorab", COMPARISONS)]
    if set(EXTRA) <= set(wide.columns):
        groups.append(("ergänzend", EXTRA_COMPARISONS))
    frames = []
    for gruppe, comps in groups:
        rows = []
        for a, b, question in comps:
            d = wide[a] - wide[b]
            rows.append({"Gruppe": gruppe, "A": a, "B": b, "Frage": question, "n": len(d),
                         "median_diff_mase": d.median(), "anteil_B_besser": (d > 0).mean(),
                         "p": wilcoxon(d).pvalue})
        g = pd.DataFrame(rows)
        g["p_holm"] = _holm(g["p"])
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def de(x, digits=3, sign=False):
    """Deutsche Zahl für LaTeX; vermeidet '-0,0' bei gerundeter Null."""
    if round(x, digits) == 0:
        x = 0.0
    return f"{x:{'+' if sign and x != 0 else ''}.{digits}f}".replace("-", "$-$").replace(".", "{,}")


def latex_table(t, windows, n) -> str:
    cols = windows + (["Mittel"] if len(windows) > 1 else [])
    last = cols[-1]
    lines = [r"\begin{table}[H]", r"  \centering", r"  \small",
             rf"  \begin{{tabular}}{{@{{}}l{'r' * len(cols)}rr@{{}}}}", r"    \toprule",
             rf"    & \multicolumn{{{len(cols)}}}{{c}}{{MASE}} & MAE (Euro) & Bias (\%) \\",
             "    Modell & " + " & ".join(cols) + rf" & {last} & {last} \\", r"    \midrule"]
    best = {c: t[("mase", c)].idxmin() for c in cols}
    for name in MODELS:
        if name == EXTRA[0]:
            lines += [r"    \midrule",
                      rf"    \multicolumn{{{len(cols) + 3}}}{{@{{}}l}}{{\textit{{Ergänzende Analyse}}}} \\"]
        cells = [rf"\textbf{{{de(t.loc[name, ('mase', c)])}}}" if best[c] == name
                 else de(t.loc[name, ("mase", c)]) for c in cols]
        cells += [f"{t.loc[name, ('mae_eur', last)]:.0f}",
                  de(t.loc[name, ("bias_pct", last)], 1, sign=True)]
        lines.append(f"    {name} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + [
        r"    \bottomrule", r"  \end{tabular}",
        rf"  \caption{{Prognosegüte je Testfenster (Median über {n} Filialen)}}",
        r"  \label{tab:ergebnisse}", r"\end{table}"]) + "\n"


def figure(t, windows, path):
    """Punktdiagramm. Farbe = Modellfamilie, gefüllt = mit Kovariaten."""
    blue, orange, gray = "#257de0", "#f47230", "#7a7974"
    style = {"Saisonal naiv": ("D", gray, gray), "ARIMA": ("o", "white", blue),
             "ARIMAX": ("o", blue, blue), "Chronos-2": ("s", "white", orange),
             "Chronos-2 + Kov.": ("s", orange, orange)}
    if "Regression + Inter." in t.index:
        style["Regression + Inter."] = ("^", blue, blue)
    rows = windows + (["Mittel"] if len(windows) > 1 else [])
    fig, ax = plt.subplots(figsize=(6.3, 0.5 * len(rows) + 1.3))
    for i, w in enumerate(rows):
        v = t[("mase", w)].reindex(list(style))
        ax.plot([v.min(), v.max()], [i, i], color="#d9d8d2", lw=1.5, zorder=1)
        for name, (mk, face, edge) in style.items():
            ax.scatter(v[name], i, marker=mk, s=55, facecolor=face, edgecolor=edge,
                       linewidth=1.6, zorder=3, label=name if i == 0 else None)
    ax.axvline(1, color="#52514e", lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.1f}".replace(".", ","))
    ax.set_xlabel("MASE (Median über Filialen, kleiner ist besser)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3 if len(style) > 5 else 5, frameon=False,
               fontsize=8, handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.88 if len(style) > 5 else 0.93))
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def main(windows, prefix):
    df = load_forecasts(windows, load_panel())
    m = store_metrics(df)
    t, sig = median_table(m), significance(m)
    n = m["store"].nunique()

    promo = (store_metrics(df, by=["promo"]).groupby(["promo", "model", "window"])
             [["mase", "bias_pct"]].median().groupby(["promo", "model"]).mean()
             .unstack("promo").reindex(MODELS))
    info = pd.read_csv(DATA / "store.csv").set_index("Store")["CompetitionOpenSinceYear"]
    m266 = m[m["store"].map(info).notna()]
    robust = pd.DataFrame({
        f"alle ({n})": median_table(m)[("mase", "Mittel")],
        f"mit Angabe ({m266['store'].nunique()})": median_table(m266)[("mase", "Mittel")]})

    pd.set_option("display.width", 200)
    for title, tab in [("MASE je Fenster", t["mase"]), ("MAE in Euro", t["mae_eur"]),
                       ("Bias in %", t["bias_pct"]), ("Signifikanz", sig),
                       ("Ohne (0) und mit (1) Promotion", promo),
                       ("Robustheit: Wettbewerbsangabe, MASE", robust)]:
        print(f"\n== {title} ==\n{tab.round(3).to_string()}")

    t.columns = [f"{a}_{b}" for a, b in t.columns]
    t.to_csv(RESULTS / f"{prefix}_kennzahlen.csv")
    sig.to_csv(RESULTS / f"{prefix}_signifikanz.csv", index=False)
    promo.columns = [f"{a}_promo{b}" for a, b in promo.columns]
    promo.to_csv(RESULTS / f"{prefix}_promo.csv")
    robust.to_csv(RESULTS / f"{prefix}_robustheit.csv")
    t = median_table(m)
    (RESULTS / f"{prefix}_tabelle.tex").write_text(latex_table(t, windows, n), encoding="utf-8")
    figure(t, windows, RESULTS / f"{prefix}_mase")
    print(f"\nGespeichert: results/{prefix}_*")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("window", nargs="?", choices=list(WINDOWS))
    a = parser.parse_args()
    main([a.window] if a.window else TEST_WINDOWS, f"auswertung_{a.window or 'test'}")
