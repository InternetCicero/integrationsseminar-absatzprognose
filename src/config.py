"""Zentrale Festlegungen, auf die alle Schritte zugreifen.

Änderungen hier sind Entscheidungen und gehören in docs/entscheidungen.md.
"""
M = 6            # saisonale Periode: Verkaufstage pro Woche
HORIZON_DAYS = 42  # 6 Wochen Kalendertage (= 36 Verkaufstage)

# Validierungsfenster (nur Plausibilitätsprüfung) und Testfenster T4..T1.
# Jedes Fenster wird nur mit Daten vor seinem Startdatum trainiert.
WINDOWS = {
    "VAL": ("2014-10-01", "2014-11-11"),
    "T4":  ("2015-02-14", "2015-03-27"),
    "T3":  ("2015-03-28", "2015-05-08"),
    "T2":  ("2015-05-09", "2015-06-19"),
    "T1":  ("2015-06-20", "2015-07-31"),
}
