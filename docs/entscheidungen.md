# Entscheidungslog

## 21.12.2026

- **Filialauswahl:** 402 Filialen nach vier Kriterien. Filialen ohne Angabe zum Eröffnungszeitpunkt des Wettbewerbers bleiben enthalten (Annahme). 266 Filialen haben vollständige Angaben.
- **Testaufbau:** vier rollierende Testfenster (T4 bis T1) mit je 42 Kalendertagen, Validierungsfenster 01.10. bis 11.11.2014.
- **Skalierung bei ARIMA und ARIMAX:** Der Umsatz wird je Filiale durch die Standardabweichung der Trainingsdaten geteilt, Prognosen und Koeffizienten werden zurückgerechnet. Grund: Ohne Skalierung scheiterte die Schätzung numerisch. In 18 von 18 Vergleichen (9 Filialen, ARIMA und ARIMAX, Validierungsfenster) war der AICc mit Skalierung niedriger. Die Spalte `aicc` bezieht sich auf die skalierten Daten.
- **Chronos-2:** Zero-Shot, Punktprognose ist der Median, keine Information zwischen Filialen (`cross_learning=False`).
- **Signifikanztest:** Wilcoxon-Vorzeichen-Rang-Test auf gepaarten MASE-Differenzen je Filiale (über die vier Fenster gemittelt), Holm-Korrektur über vier vorab festgelegte Vergleiche: ARIMA/ARIMAX, Chronos-2 ohne/mit Kovariaten, ARIMA/Chronos-2, ARIMAX/Chronos-2 mit Kovariaten. Einschränkung: Filialen teilen Kalender und Aktionen, sind also nicht völlig unabhängig.
- **Funktionstest der Auswertung:** Die Skripte wurden mit 4 bis 12 Filialen auch auf T4 bis T1 technisch getestet. Es wurden daraus keine Modellentscheidungen abgeleitet.
