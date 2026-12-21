#!/bin/sh
# Rechnet alle Modelle für die angegebenen Fenster, z. B.:
#   sh run_windows.sh T4 T3 T2 T1
# Bereits vorhandene Prognosen werden übersprungen, ein Abbruch ist also unkritisch.
for w in "$@"; do
  for model in chronos2 arima arimax; do
    if [ -f "results/${model}_${w}_prognosen.csv" ]; then
      echo "== $model $w: vorhanden, übersprungen"
    else
      echo "== $model $w: Start $(date '+%H:%M')"
      python "src/$model.py" "$w" || echo "== $model $w: FEHLER"
    fi
  done
done
echo "== Fertig $(date '+%H:%M')"
