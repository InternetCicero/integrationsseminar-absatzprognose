"""Fehlermaße für die Prognoseauswertung.

Vorzeichen des Bias: positiv = Überschätzung, negativ = Unterschätzung.
"""
import numpy as np


def mae(y, yhat):
    """Mittlerer absoluter Fehler (in Euro)."""
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def bias_pct(y, yhat):
    """Relativer Bias in Prozent: Summe(yhat - y) / Summe(y)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(100 * np.sum(yhat - y) / np.sum(y))


def mase(y_train, y, yhat, m):
    """MASE nach Hyndman & Koehler (2006).

    Skalierung: mittlerer absoluter Fehler der saisonal naiven
    In-Sample-Prognose auf den Trainingsdaten.
    """
    y_train = np.asarray(y_train, float)
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    if scale == 0:
        raise ValueError("Skalierung ist null, Filiale nicht auswertbar")
    return mae(y, yhat) / scale
