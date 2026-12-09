"""Zbiera wyniki testów planera „w przód” (pliki test_*.json ze strony „Porównanie z planem”) w jedną tabelę.

Użycie:
    python narzedzia/zbierz_testy.py folder_z_wynikami [--wyjscie testy.csv]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_io import save_csv  # noqa: E402

COLUMNS = {
    "przejazd_data": "data", "trasa_nazwa": "trasa", "czas_docelowy": "cel", "czas_plan_s": "czas plan [s]",
    "czas_rzecz_s": "czas faktyczny [s]", "roznica_plan_proc": "plan wobec faktu [%]", "blad_modelu_proc": "błąd modelu [%]",
    "blad_wykonania_proc": "odstępstwo od planu [%]", "np_plan": "NP plan [W]", "np_rzecz": "NP faktyczne [W]",
    "pokrycie_trasy": "pokrycie trasy", "wiatr": "wiatr", "solo": "solo", "uwagi": "uwagi",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--wyjscie", default="testy_w_przod.csv")
    args = ap.parse_args()
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(args.folder).glob("test_*.json"))]
    if not rows:
        print("Brak plików test_*.json w folderze.")
        return
    df = pd.DataFrame(rows)
    out = df[[c for c in COLUMNS if c in df]].rename(columns=COLUMNS)
    save_csv(out, args.wyjscie)
    ok = df[df.get("solo", True) == True]  # noqa: E712
    print(f"Testów: {len(df)} (solo: {len(ok)})")
    if len(ok):
        print(f"Błąd modelu: średnio |{ok['blad_modelu_proc'].abs().mean():.1f}|%, mediana |{ok['blad_modelu_proc'].abs().median():.1f}|%")
        print(f"Plan wobec faktu: średnio |{ok['roznica_plan_proc'].abs().mean():.1f}|%")
        print(f"Odstępstwo od planu: średnio {ok['blad_wykonania_proc'].mean():+.1f}%")
    print(f"Zapisano {args.wyjscie}")


if __name__ == "__main__":
    main()
