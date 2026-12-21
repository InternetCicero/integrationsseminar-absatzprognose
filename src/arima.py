"""Schritt 3: AutoARIMA (univariat) je Filiale.

Modell: AutoARIMA mit saisonaler Periode m=6, Auswahl nach AICc,
trainiert nur auf Daten vor dem Fensterbeginn.

Ausführen:
    python src/arima.py            # Validierungsfenster, alle Filialen
    python src/arima.py T1 5       # Testfenster T1, nur 5 Filialen (Test)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pmdarima as pm
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import M, WINDOWS   # noqa: E402
from data import load_panel                   # noqa: E402
from metrics import mae, bias_pct, mase       # noqa: E402
from output import save                       # noqa: E402


def fit_autoarima(y_train, h):
    """Passt AutoARIMA an und gibt Prognose, Ordnung und AICc zurück."""
    scale = y_train.std()  # ohne Skalierung scheitert die Schätzung numerisch
    model = pm.auto_arima(
        y_train / scale,
        seasonal=True,
        m=M,
        information_criterion="aicc",
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore",
    )
    forecast = np.asarray(model.predict(n_periods=h), float) * scale
    return forecast, model.order, model.seasonal_order, model.aicc()


def run_one_store(window: str, store, y_train, y_test) -> dict:
    """Ein Filial-Lauf. Fehler werden protokolliert, nicht weitergereicht."""
    row = {"window": window, "store": store, "n_test": len(y_test)}
    try:
        yhat, order, s_order, aicc = fit_autoarima(y_train, len(y_test))
        row.update({
            "order": str(order),
            "seasonal_order": str(s_order),
            "aicc": aicc,
            "mase": mase(y_train, y_test, yhat, M),
            "mae_eur": mae(y_test, yhat),
            "bias_pct": bias_pct(y_test, yhat),
            "yhat": list(yhat),
        })
    except Exception as exc:
        row["error"] = str(exc)[:200]
    return row


def run(window: str, n_stores: int | None = None, n_jobs: int = -1) -> pd.DataFrame:
    start, end = (pd.Timestamp(d) for d in WINDOWS[window])
    sales = load_panel()["sales"]
    stores = list(sales.columns)[:n_stores] if n_stores else list(sales.columns)

    jobs = []
    for store in stores:
        series = sales[store]
        y_train = series[series.index < start].dropna().values
        y_test = series[(series.index >= start) & (series.index <= end)].values
        jobs.append((store, y_train, y_test))

    t0 = time.time()
    rows = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(run_one_store)(window, store, y_tr, y_te)
        for store, y_tr, y_te in jobs
    )
    print(f"Laufzeit: {time.time() - t0:.0f} s für {len(stores)} Filialen", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("window", nargs="?", default="VAL", choices=list(WINDOWS))
    parser.add_argument("n", nargs="?", type=int, default=None)
    args = parser.parse_args()

    res = run(args.window, args.n)
    out = save(res, "arima", args.window, is_test=args.n is not None)

    print(f"\nFehler: {res['error'].notna().sum() if 'error' in res else 0}")
    if "order" in res:
        print("\nHäufigste Ordnungen (p,d,q):")
        print(res["order"].value_counts().head(8).to_string())
        print("\nMedian über Filialen:")
        print(res[["mase", "mae_eur", "bias_pct"]].median().round(3).to_string())
    print(f"\nGespeichert: {out}")
