"""Schritt 4: ARIMAX (Regression mit ARIMA-Fehlern) je Filiale.

Kovariaten: Promotion, gesetzlicher Feiertag, Schulferien.
Diese Werte sind im Prognosezeitraum bekannt (Promo-Plan, Kalender).
Ausführen:
    python src/arimax.py            # Validierungsfenster, alle Filialen
    python src/arimax.py T1 2       # Testfenster T1, nur 2 Filialen (Test)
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
from config import M, WINDOWS            # noqa: E402
from data import load_panel              # noqa: E402
from metrics import mae, bias_pct, mase  # noqa: E402
from output import save                  # noqa: E402

COVARIATES = ["promo", "state_holiday", "school_holiday"]


def exog_coefficients(model) -> dict:
    """Liest die Koeffizienten der Kovariaten über ihre Namen aus (x1, x2, ...)."""
    res = model.arima_res_
    params = dict(zip(res.model.param_names, np.asarray(res.params)))
    names = res.model.exog_names
    names = [names] if isinstance(names, str) else list(names)
    names = [n for n in names if n in params and n not in ("intercept", "const")]
    if len(names) != len(COVARIATES):
        raise ValueError(f"Unerwartete Kovariatennamen: {names}")
    return {c: float(params[n]) for c, n in zip(COVARIATES, names)}


def fit_arimax(y_train, X_train, X_test):
    """AutoARIMA mit exogenen Regressoren, Auswahl nach AICc."""
    scale = y_train.std()  # ohne Skalierung scheitert die Schätzung numerisch
    model = pm.auto_arima(
        y_train / scale,
        X=X_train,
        seasonal=True,
        m=M,
        information_criterion="aicc",
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore",
    )
    forecast = np.asarray(model.predict(n_periods=len(X_test), X=X_test), float) * scale
    coef = {k: v * scale for k, v in exog_coefficients(model).items()}  # in Euro
    return forecast, model.order, model.seasonal_order, model.aicc(), coef


def run_one_store(window, store, y_train, y_test, X_train, X_test) -> dict:
    row = {"window": window, "store": store, "n_test": len(y_test)}
    try:
        yhat, order, s_order, aicc, coef = fit_arimax(y_train, X_train, X_test)
        row.update({
            "order": str(order),
            "seasonal_order": str(s_order),
            "aicc": aicc,
            "beta_promo": coef["promo"],
            "beta_state_holiday": coef["state_holiday"],
            "beta_school_holiday": coef["school_holiday"],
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
    panel = load_panel()
    sales = panel["sales"]
    X_all = pd.concat({k: panel[k] for k in COVARIATES}, axis=1)  # Spalten: (Kovariate, Store)
    stores = list(sales.columns)[:n_stores] if n_stores else list(sales.columns)

    jobs = []
    for store in stores:
        series = sales[store]
        train_mask = series.index < start
        test_mask = (series.index >= start) & (series.index <= end)
        y_train = series[train_mask].values
        y_test = series[test_mask].values
        X_train = np.column_stack([X_all[(k, store)][train_mask].values for k in COVARIATES])
        X_test = np.column_stack([X_all[(k, store)][test_mask].values for k in COVARIATES])
        jobs.append((store, y_train, y_test, X_train, X_test))

    t0 = time.time()
    rows = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(run_one_store)(window, *job) for job in jobs
    )
    print(f"Laufzeit: {time.time() - t0:.0f} s für {len(stores)} Filialen", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("window", nargs="?", default="VAL", choices=list(WINDOWS))
    parser.add_argument("n", nargs="?", type=int, default=None)
    args = parser.parse_args()

    res = run(args.window, args.n)
    out = save(res, "arimax", args.window, is_test=args.n is not None)

    print(f"\nFehler: {int(res['error'].notna().sum()) if 'error' in res else 0}")
    if "order" in res:
        print("\nMedian über Filialen:")
        cols = ["mase", "mae_eur", "bias_pct", "beta_promo", "beta_state_holiday", "beta_school_holiday"]
        print(res[[c for c in cols if c in res]].median().round(3).to_string())
    print(f"\nGespeichert: {out}")
