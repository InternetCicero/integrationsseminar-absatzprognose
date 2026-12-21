"""Schritt 5: Chronos-2 im Zero-Shot-Modus, ohne und mit Kovariaten.

Kein Training und kein Feintuning: Das Modell erhält je Filiale nur die
Historie vor dem Fensterbeginn als Kontext. Punktprognose ist der Median
(0,5-Quantil). Jede Filiale wird unabhängig prognostiziert
(cross_learning=False), wie bei ARIMA und ARIMAX.

Ausführen:
    python src/chronos2.py            # Validierungsfenster, alle Filialen
    python src/chronos2.py VAL 5      # nur 5 Filialen (Test)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import M, WINDOWS            # noqa: E402
from data import load_panel              # noqa: E402
from metrics import mae, bias_pct, mase  # noqa: E402
from output import save                  # noqa: E402

MODEL_ID = "amazon/chronos-2"
COVARIATES = ["promo", "state_holiday", "school_holiday"]


def load_pipeline():
    from chronos import Chronos2Pipeline
    return Chronos2Pipeline.from_pretrained(MODEL_ID, device_map="cpu")


def build_inputs(panel, stores, train, test, with_covariates: bool) -> list[dict]:
    inputs = []
    for store in stores:
        item = {"target": panel["sales"][store][train].to_numpy(np.float32)}
        if with_covariates:
            item["past_covariates"] = {
                k: panel[k][store][train].to_numpy(np.float32) for k in COVARIATES}
            item["future_covariates"] = {
                k: panel[k][store][test].to_numpy(np.float32) for k in COVARIATES}
        inputs.append(item)
    return inputs


def run(window: str, n_stores: int | None = None, pipeline=None) -> pd.DataFrame:
    start, end = (pd.Timestamp(d) for d in WINDOWS[window])
    panel = load_panel()
    sales = panel["sales"]
    train = sales.index < start
    test = (sales.index >= start) & (sales.index <= end)
    stores = list(sales.columns)[:n_stores]
    h = int(test.sum())
    pipeline = pipeline or load_pipeline()

    rows = []
    for variant, with_cov in [("univariat", False), ("kovariaten", True)]:
        t0 = time.time()
        quantiles, _ = pipeline.predict_quantiles(
            build_inputs(panel, stores, train, test, with_cov),
            prediction_length=h,
            quantile_levels=[0.5],
            cross_learning=False,
        )
        for store, q in zip(stores, quantiles):
            yhat = np.asarray(q, float).reshape(-1)
            y_train, y_test = sales[store][train].values, sales[store][test].values
            assert len(yhat) == h, f"Unerwartete Prognoselänge {len(yhat)}"
            rows.append({
                "window": window, "variant": variant, "store": store, "n_test": h,
                "mase": mase(y_train, y_test, yhat, M),
                "mae_eur": mae(y_test, yhat),
                "bias_pct": bias_pct(y_test, yhat),
                "yhat": list(yhat),
            })
        print(f"{variant}: {time.time() - t0:.0f} s für {len(stores)} Filialen", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("window", nargs="?", default="VAL", choices=list(WINDOWS))
    parser.add_argument("n", nargs="?", type=int, default=None)
    args = parser.parse_args()

    res = run(args.window, args.n)
    out = save(res, "chronos2", args.window, is_test=args.n is not None)
    print("\nMedian über Filialen:")
    print(res.groupby("variant")[["mase", "mae_eur", "bias_pct"]].median().round(3).to_string())
    print(f"\nGespeichert: {out}")
