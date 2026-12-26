# Entscheidungslog

## 21.12.2026

- **Filialauswahl:** 402 Filialen nach vier Kriterien. Filialen ohne Angabe zum Eröffnungszeitpunkt des Wettbewerbers bleiben enthalten (Annahme). 266 Filialen haben vollständige Angaben.
- **Testaufbau:** vier rollierende Testfenster (T4 bis T1) mit je 42 Kalendertagen, Validierungsfenster 01.10. bis 11.11.2014.
- **Skalierung bei ARIMA und ARIMAX:** Der Umsatz wird je Filiale durch die Standardabweichung der Trainingsdaten geteilt, Prognosen und Koeffizienten werden zurückgerechnet. Grund: Ohne Skalierung scheiterte die Schätzung numerisch. In 18 von 18 Vergleichen (9 Filialen, ARIMA und ARIMAX, Validierungsfenster) war der AICc mit Skalierung niedriger. Die Spalte `aicc` bezieht sich auf die skalierten Daten.
- **Chronos-2:** Zero-Shot, Punktprognose ist der Median, keine Information zwischen Filialen (`cross_learning=False`).
- **Signifikanztest:** Wilcoxon-Vorzeichen-Rang-Test auf gepaarten MASE-Differenzen je Filiale (über die vier Fenster gemittelt), Holm-Korrektur über vier vorab festgelegte Vergleiche: ARIMA/ARIMAX, Chronos-2 ohne/mit Kovariaten, ARIMA/Chronos-2, ARIMAX/Chronos-2 mit Kovariaten. Einschränkung: Filialen teilen Kalender und Aktionen, sind also nicht völlig unabhängig.
- **Funktionstest der Auswertung:** Die Skripte wurden mit 4 bis 12 Filialen auch auf T4 bis T1 technisch getestet. Es wurden daraus keine Modellentscheidungen abgeleitet.

## 23.12.2026

- **Split angepasst:** Das Fenster 01.10. bis 11.11.2014 war als Validierung geplant. Da keine Einstellungen getunt werden (AutoARIMA wählt auf den Trainingsdaten, Chronos-2 zero-shot), ist keine Validierung nötig. Das Fenster wird daher als fünftes Testfenster T5 ausgewertet. Die Entscheidung fiel nach Sicht der Ergebnisse; sie verschlechtert den Vorsprung des besten Modells (Chronos-2 mit Kovariaten, MASE-Mittel 0,26 auf 0,30) und wurde ohne Änderung an Modellen oder Prognosen getroffen.
- **Filiale 554:** ARIMAX in T2 scheitert auf macOS reproduzierbar (numerisch), in der Linux-Umgebung nicht. Die Filiale wird aus allen Vergleichen ausgeschlossen (401 Filialen).

## 25.12.2026

- **Ergänzende Analyse, nachträglich:** Lineare Regression (OLS je Filiale) mit Wochentags-Dummies, Promotion, Feiertag und Schulferien, zusätzlich in einer Variante mit Promotionseffekt je Wochentag (Interaktion). Anlass: Der Promotionseffekt ist nicht an allen Wochentagen gleich, was ARIMAX mit einem einzigen Promotionskoeffizienten nicht abbildet. Die Analyse wurde nach Sicht der Hauptergebnisse ergänzt und ist als solche zu berichten, nicht als Teil des ursprünglichen Designs. Skript: src/regression_promo_wochentag.py, gleiche Filialen (401) und Fenster.
- Erstes Ergebnis (Linux-Umgebung): MASE-Mittel Regression 0,326, Regression mit Interaktion 0,296.
- **Darstellung:** Die Regressionsmodelle erscheinen in Tabelle und Signifikanztest als eigener Block „Ergänzende Analyse“ mit eigener Holm-Korrektur. In der Abbildung wird nur die Regression mit Interaktion gezeigt, weil die Variante ohne Interaktion fast deckungsgleich mit ARIMAX liegt.
