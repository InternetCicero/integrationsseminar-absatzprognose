"""Rechnet einzelne Filialen für ein Modell und ein Fenster neu und
ersetzt deren Zeilen in den vorhandenen Ergebnisdateien.

Ausführen:  python src/rerun_store.py arimax T2 554
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WINDOWS            # noqa: E402
from data import RESULTS, load_panel  # noqa: E402
from output import save               # noqa: E402


def main(model: str, window: str, stores: list[int]):
    mod = __import__(model)
    start, end = (pd.Timestamp(d) for d in WINDOWS[window])
    panel = load_panel()
    sales = panel["sales"]
    train = sales.index < start
    test = (sales.index >= start) & (sales.index <= end)

    rows = []
    for store in stores:
        y_tr, y_te = sales[store][train].values, sales[store][test].values
        if model == "arimax":
            X = lambda m: np.column_stack([panel[k][store][m].values for k in mod.COVARIATES])
            row = mod.run_one_store(window, store, y_tr, y_te, X(train), X(test))
        else:
            row = mod.run_one_store(window, store, y_tr, y_te)
        print(store, row.get("error", f"ok, MASE {row.get('mase', float('nan')):.3f}"))
        rows.append(row)
    new = pd.DataFrame(rows)

    old_path = RESULTS / f"{model}_{window}.csv"
    old_daily = RESULTS / f"{model}_{window}_prognosen.csv"
    old = pd.read_csv(old_path)
    daily = pd.read_csv(old_daily) if old_daily.exists() else None

    save(new, model, window, is_test=True)          # schreibt *_test-Dateien
    new_metrics = pd.read_csv(RESULTS / f"{model}_{window}_test.csv")
    merged = pd.concat([old[~old["store"].isin(stores)], new_metrics])
    merged = merged.sort_values("store").reset_index(drop=True)
    merged.to_csv(old_path, index=False)

    new_daily_path = RESULTS / f"{model}_{window}_test_prognosen.csv"
    if new_daily_path.exists():
        new_daily = pd.read_csv(new_daily_path)
        parts = [new_daily] if daily is None else [daily[~daily["store"].isin(stores)], new_daily]
        pd.concat(parts).sort_values(["store", "date"]).to_csv(old_daily, index=False)
        new_daily_path.unlink()
    (RESULTS / f"{model}_{window}_test.csv").unlink()
    n_err = int(merged["error"].notna().sum()) if "error" in merged else 0
    print(f"Aktualisiert: {old_path.name}, verbleibende Fehler: {n_err}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]])
