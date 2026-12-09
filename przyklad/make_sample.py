"""Tworzy syntetyczny trening interwałowy (FIT + CSV) do wypróbowania narzędzia.

Uruchom:  python przyklad/make_sample.py
Powstaną: dane/przyklad_interwaly.fit, dane/przyklad_interwaly.csv
Dane są wymyślone (szum + typowa struktura treningu), nie pochodzą z prawdziwego licznika.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# struktura treningu: (czas w s, moc docelowa W, kadencja, opis)
PLAN = [
    (600, (120, 190), 85, "rozgrzewka"),
    *[block for _ in range(5) for block in [(240, 300, 95, "wysiłek intensywny"), (180, 130, 85, "regeneracja")]],
    (900, 190, 88, "jazda spokojna"),
    (480, (160, 100), 80, "regeneracja"),
]
PAUSE_AT_S, PAUSE_LEN_S = 2400, 25  # postój na światłach: brak rekordów w pliku


def build(seed: int = 7) -> tuple[pd.DataFrame, list[tuple[int, int, str]], list[int]]:
    rng = np.random.default_rng(seed)
    power, cadence, truth, laps = [], [], [], []
    t = 0
    for i, (dur, target, cad, label) in enumerate(PLAN):
        base = np.linspace(*target, dur) if isinstance(target, tuple) else np.full(dur, float(target))
        power.append(base + rng.normal(0, 0.06 * base.mean(), dur))
        cadence.append(cad + rng.normal(0, 3, dur))
        truth.append((t, t + dur, label))
        if label == "wysiłek intensywny" and i % 4 == 1:  # kolarz wcisnął „lap” tylko przy niektórych
            laps.append(t)
        t += dur
    p = np.clip(np.concatenate(power), 0, None)
    c = np.clip(np.concatenate(cadence), 0, None)
    hr = 95 + 0.28 * pd.Series(p).ewm(span=40).mean().to_numpy() + rng.normal(0, 1.5, len(p))
    speed = 12 + 0.075 * p + rng.normal(0, 0.6, len(p))
    df = pd.DataFrame({"secs": np.arange(len(p)), "power": p.round(), "cad": c.round(), "hr": hr.round(),
                       "kph": speed.round(1)})
    df["km"] = (df["kph"] / 3600).cumsum().round(4)
    df = df[~df["secs"].between(PAUSE_AT_S, PAUSE_AT_S + PAUSE_LEN_S - 1)]  # pauza = brak próbek
    return df, truth, laps


def write_fit(df: pd.DataFrame, laps: list[int], path: Path) -> None:
    from fit_tool.fit_file_builder import FitFileBuilder
    from fit_tool.profile.messages.file_id_message import FileIdMessage
    from fit_tool.profile.messages.lap_message import LapMessage
    from fit_tool.profile.messages.record_message import RecordMessage
    from fit_tool.profile.profile_type import FileType, Manufacturer

    start_ms = round(dt.datetime(2026, 10, 12, 7, 30, tzinfo=dt.timezone.utc).timestamp()) * 1000
    b = FitFileBuilder(auto_define=True, min_string_size=50)
    m = FileIdMessage()
    m.type = FileType.ACTIVITY
    m.manufacturer = Manufacturer.DEVELOPMENT.value
    m.product = 0
    m.time_created = start_ms
    m.serial_number = 0x1234
    b.add(m)
    records = []
    for row in df.itertuples():
        r = RecordMessage()
        r.timestamp = start_ms + int(row.secs) * 1000
        r.power = int(row.power)
        r.cadence = int(row.cad)
        r.heart_rate = int(row.hr)
        r.speed = row.kph / 3.6
        r.distance = row.km * 1000
        records.append(r)
    b.add_all(records)
    for lap_s in laps:
        lap = LapMessage()
        lap.start_time = start_ms + lap_s * 1000
        lap.timestamp = start_ms + lap_s * 1000
        b.add(lap)
    b.build().to_file(str(path))


def main(out_dir: str = "dane") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, _, laps = build()
    write_fit(df, laps, out / "przyklad_interwaly.fit")
    df.to_csv(out / "przyklad_interwaly.csv", index=False)
    print(f"Zapisano przykładowy trening w {out.resolve()}")


if __name__ == "__main__":
    main(*sys.argv[1:])
