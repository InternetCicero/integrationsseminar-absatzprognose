# Absatzprognose im Einzelhandel: KI-Foundation-Models vs. ökonometrische Regression

Code zur ergänzenden Fallanalyse der Seminararbeit (Integrationsseminar WI, DHBW Ravensburg).

## Daten

Datensatz: Rossmann Store Sales (Kaggle), https://www.kaggle.com/c/rossmann-store-sales

Die Daten sind nicht im Repository enthalten. Lade `train.csv` und `store.csv` herunter und lege sie in `data/` ab. `test.csv` wird nicht benötigt.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Struktur

- `src/`: Vorverarbeitung, Modelle, Evaluation
- `notebooks/`: Exploration (optional)
- `results/`: Tabellen und Abbildungen, wie in der Arbeit verwendet

## Reproduzierbarkeit

Zufallsseeds sind in den Skripten fixiert. Paketversionen stehen in `requirements.txt`.
