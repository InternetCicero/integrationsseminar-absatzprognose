"""Schritt 2: Saisonal naive Baseline und Auswertung.

Die saisonal naive Prognose übernimmt für jeden Tag der Prognose den
Wert des gleichen Wochentags der letzten Woche. Sie ist der Mindestmaßstab
und zugleich der Nenner des MASE.

Ausführen:  python src/baseline.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import M, WINDOWS            # noqa: E402
from data import load_panel, RESULTS     # noqa: E402
from metrics import mae, bias_pct, mase  # noqa: E402


def seasonal_naive(y_train, h, m=M):
    """Prognose für die nächsten h Verkaufstage."""
    y_train = np.asarray(y_train, float)
    last_season = y_train[-m:]
    reps = int(np.ceil(h / m))
    return np.tile(last_season, reps)[:h]


def evaluate(sales: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (start, end) in WINDOWS.items():
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        for store in sales.columns:
            series = sales[store]
            y_train = series[series.index < start].dropna().values
            y_test = series[(series.index >= start) & (series.index <= end)].values
            if len(y_test) == 0:
                continue
            yhat = seasonal_naive(y_train, len(y_test))
            rows.append({
                "window": name,
                "store": store,
                "n_test": len(y_test),
                "mase": mase(y_train, y_test, yhat, M),
                "mae_eur": mae(y_test, yhat),
                "bias_pct": bias_pct(y_test, yhat),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    panel = load_panel()
    res = evaluate(panel["sales"])
    out = RESULTS / "baseline_metrics.csv"
    res.to_csv(out, index=False)

    print("Auswertung je Testfenster (Median über Filialen):")
    summary = res.groupby("window").agg(
        n_filialen=("store", "nunique"),
        tage=("n_test", "first"),
        mase_median=("mase", "median"),
        mae_median_eur=("mae_eur", "median"),
        bias_median_pct=("bias_pct", "median"),
    ).reindex(list(WINDOWS.keys()))
    print(summary.round(3).to_string())
    print(f"\nGespeichert: {out}")
